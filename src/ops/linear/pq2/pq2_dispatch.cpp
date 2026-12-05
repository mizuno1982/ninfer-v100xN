#include "ops/linear/pq2/pq2_dispatch.h"

#include "ninfer/ops/residual_add.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

namespace {

// The finite physical PQ2_0 problems of the qwen3.8-27b/pq2-ternary profile. TP1 parents:
// attention query/key/gate/value [14336,5120], attention output [5120,6144], GDN
// query/key/value/z [16384,5120], mlp gate_up [34816,5120], mlp down [5120,17408],
// output head [248320,5120], draft head [131072,5120]. TP2: column shards (row-parallel
// parents halved on N: 7168/8192/17408/124160/65536 rows, full K) and row shards
// (column-parallel parents halved on K: attention output and GDN output at 3072, mlp down
// at 8704). Row bands of a parent go through pq2_project_split under their wrapper's own
// parent gate, so they are not registered here.
struct Pq2Problem {
    std::int32_t n;
    std::int32_t k;
};
constexpr std::array<Pq2Problem, 14> kPq2Problems = {{
    {14336, 5120}, {5120, 6144}, {16384, 5120}, {34816, 5120}, {5120, 17408},
    {248320, 5120}, {131072, 5120},
    {7168, 5120}, {8192, 5120}, {17408, 5120}, {124160, 5120}, {65536, 5120},
    {5120, 3072}, {5120, 8704},
}};

void require_pq2_weight(const Weight& w, const char* what) {
    if (w.qtype != QType::PQ2_0_F16S) {
        throw std::invalid_argument(std::string(what) + ": weight must be PQ2_0_F16S");
    }
    if (w.layout != QuantLayout::Pq2Group128) {
        throw std::invalid_argument(std::string(what) + ": weight must use Pq2Group128");
    }
    if (w.qdata == nullptr || w.scales == nullptr || w.signs == nullptr) {
        throw std::invalid_argument(std::string(what) + ": weight planes must be materialized");
    }
    if (w.n <= 0 || w.k <= 0 || w.k % 128 != 0) {
        throw std::invalid_argument(std::string(what) + ": bad weight shape");
    }
}

void require_pq2_activation(const Tensor& x, std::int32_t k, const char* what) {
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument(std::string(what) + ": x must be contiguous BF16 [K,T]");
    }
    if (x.ne[0] != k || x.ne[1] <= 0) {
        throw std::invalid_argument(std::string(what) + ": x shape disagrees with the weight");
    }
}

void require_pq2_output(const Tensor& out, std::int32_t t, const char* what) {
    if (out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument(std::string(what) + ": out must be contiguous BF16 [N,T]");
    }
    if (out.ne[0] <= 0 || out.ne[1] != t) {
        throw std::invalid_argument(std::string(what) + ": out shape disagrees with x");
    }
}

} // namespace

bool detail::pq2_problem_supported(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    if (n <= 0 || k <= 0 || t <= 0) { return false; }
    bool found = false;
    for (const auto& p : kPq2Problems) { found = found || (p.n == n && p.k == k); }
    if (!found) { return false; }
#ifdef NINFER_VOLTA_BUILD
    return detail::pq2_volta_mma_supported(n, k, t);
#else
    return false;
#endif
}

std::size_t detail::pq2_linear_workspace_bytes(std::int32_t n, std::int32_t k,
                                               std::int32_t min_tokens,
                                               std::int32_t max_tokens) {
    if (n <= 0 || k <= 0 || min_tokens <= 0 || min_tokens > max_tokens) { return 0; }
    // xhat grows with t, so its range maximum sits at max_tokens; the split-K accumulator
    // exists only while the launch fits the CTA budget, which ends by t = 64 for every PQ2
    // problem (smallest n = 3072 -> 96 row CTAs), so scan the interval the way the Q4G64
    // profile does.
    std::size_t capacity = static_cast<std::size_t>(k) * static_cast<std::size_t>(max_tokens) * 2;
#ifdef NINFER_VOLTA_BUILD
    for (int t = std::max(min_tokens, 1); t <= std::min(max_tokens, 64); ++t) {
        capacity = std::max(capacity, static_cast<std::size_t>(k) * static_cast<std::size_t>(t) * 2 +
                                          detail::pq2_volta_mma_workspace_bytes(n, k, t));
    }
#endif
    return capacity;
}

std::size_t detail::pq2_straddle_workspace_bytes(std::int32_t n, std::int32_t k,
                                                 std::int32_t min_tokens,
                                                 std::int32_t max_tokens) {
    if (n <= 0 || k <= 0 || min_tokens <= 0 || min_tokens > max_tokens) { return 0; }
    // Phase 1 (rank-local transpose output k*t bf16 + pre-allgather full input 2k*t bf16) is
    // sequential with phase 2 (transposed full input 2k*t bf16 + rotated fp16 xhat 2k*t +
    // rank 0's residual image n*t bf16 + GEMM accumulator), and 8k + 2n > 6k, so phase 2
    // dominates. The non-split terms grow with t; only the accumulator term needs the scan.
    const std::int32_t parent_k = 2 * k;
    const std::size_t per_token = 2 * static_cast<std::size_t>(2 * parent_k + n);
    std::size_t capacity        = per_token * static_cast<std::size_t>(max_tokens);
#ifdef NINFER_VOLTA_BUILD
    for (int t = std::max(min_tokens, 1); t <= std::min(max_tokens, 64); ++t) {
        capacity = std::max(capacity, per_token * static_cast<std::size_t>(t) +
                                              detail::pq2_volta_mma_workspace_bytes(n, k, t));
    }
#endif
    return capacity;
}

void detail::pq2_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                        WorkspaceArena* workspace, cudaStream_t stream) {
    if (policy != LinearPolicy::A16Only) {
        throw std::invalid_argument("pq2 linear: only the A16Only policy is registered");
    }
    require_pq2_weight(w, "pq2 linear");
    require_pq2_activation(x, w.k, "pq2 linear");
    require_pq2_output(out, x.ne[1], "pq2 linear");
    if (out.ne[0] != w.n) {
        throw std::invalid_argument("pq2 linear: out rows disagree with the weight");
    }
    if (!pq2_problem_supported(out.ne[0], w.k, x.ne[1])) {
        throw std::invalid_argument("pq2 linear: unregistered problem shape");
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("pq2 linear: workspace required");
    }
    const std::int32_t k = w.k;
    const std::int32_t t = x.ne[1];
    auto scope           = workspace->scope();
    auto xhat            = workspace->alloc(DType::FP16, {k, t});
    detail::launch_pq2_hadamard(static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const std::int8_t*>(w.signs), static_cast<__half*>(xhat.data),
                        k, t, stream);
    detail::launch_pq2_volta_mma(static_cast<const __half*>(xhat.data), k, w, out, *workspace, stream);
}

void detail::pq2_project_split(const Tensor& x, const Weight& weight, const Tensor* outputs,
                               int count, bool add, cudaStream_t stream, WorkspaceArena* workspace) {
    if (outputs == nullptr || count <= 0) {
        throw std::invalid_argument("pq2 project split: need at least one output");
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("pq2 project split: workspace required");
    }
    require_pq2_weight(weight, "pq2 project split");
    require_pq2_activation(x, weight.k, "pq2 project split");
    if (weight.k % 1024 != 0) {
        throw std::invalid_argument("pq2 project split: parent K must be a multiple of 1024");
    }
    const std::int32_t k = weight.k;
    const std::int32_t t = x.ne[1];
    auto scope           = workspace->scope();
    auto xhat            = workspace->alloc(DType::FP16, {k, t});
    detail::launch_pq2_hadamard(static_cast<const __nv_bfloat16*>(x.data),
                        static_cast<const std::int8_t*>(weight.signs),
                        static_cast<__half*>(xhat.data), k, t, stream);

    std::int64_t roff = 0;
    for (int r = 0; r < count; ++r) {
        Tensor out = outputs[r];
        require_pq2_output(out, t, "pq2 project split");
        if (roff + out.ne[0] > weight.n) {
            throw std::invalid_argument("pq2 project split: bands exceed the parent rows");
        }
        const std::int32_t n_r = out.ne[0];
        Weight band           = weight;
        band.n                = n_r;
        band.qdata            = static_cast<const char*>(weight.qdata) +
                       roff * (k / 16) * static_cast<std::int64_t>(sizeof(std::uint32_t));
        band.scales =
            static_cast<const char*>(weight.scales) + roff * (k / 128) * static_cast<std::int64_t>(2);
        roff += n_r;
        if (!detail::pq2_volta_mma_supported(n_r, k, t)) {
            throw std::invalid_argument("pq2 project split: unsupported band shape");
        }
        if (add) {
            auto tmp = workspace->alloc(DType::BF16, {n_r, t});
            detail::launch_pq2_volta_mma(static_cast<const __half*>(xhat.data), k, band, tmp, *workspace,
                                 stream);
            residual_add(tmp, out, stream);
        } else {
            detail::launch_pq2_volta_mma(static_cast<const __half*>(xhat.data), k, band, out, *workspace,
                                 stream);
        }
    }
}

} // namespace ninfer::ops