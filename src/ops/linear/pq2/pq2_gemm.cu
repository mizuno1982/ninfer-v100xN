#include "core/arena.h"
#include "core/device.h"
#include "ops/common/volta_mma_splits.h"
#include "ops/linear/pq2/pq2_dispatch.h"
#include "ops/linear/pq2/pq2_hadamard.cuh"
#include "ops/linear/pq2/pq2_volta_mma_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>

namespace ninfer::ops::detail {

#ifdef NINFER_VOLTA_BUILD

namespace {

using S = Pq2VoltaMmaSchedule;

// Narrowing writes through out's real column stride, which need not equal n.
__global__ void pq2_volta_mma_narrow_strided_kernel(const float* __restrict__ partial,
                                                    __nv_bfloat16* __restrict__ out, int n, int t,
                                                    int out_ld) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<std::int64_t>(n) * t) { return; }
    const int col = static_cast<int>(i / n);
    const int row = static_cast<int>(i % n);
    out[static_cast<std::int64_t>(col) * out_ld + row] = __float2bfloat16(partial[i]);
}

// Transposes between the two physical BF16 layouts the mlp/down TP2 route uses: src is
// [k,t] with dimension 0 fastest (physically row-major [t][k]) and dst is [t,k] with
// dimension 0 fastest (physically row-major [k][t]). One thread owns one k index and a
// t chunk; for each fixed t the read and the write both coalesce along k.
__global__ void pq2_transpose_kernel(const __nv_bfloat16* __restrict__ src,
                                     __nv_bfloat16* __restrict__ dst, int k, int t) {
    const int k_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (k_i >= k) { return; }
    const int t0 = blockIdx.y * blockDim.y;
    for (int o = 0; o < blockDim.y; ++o) {
        const int t_i = t0 + o;
        if (t_i < t) {
            dst[static_cast<std::int64_t>(k_i) * t + t_i] =
                src[static_cast<std::int64_t>(t_i) * k + k_i];
        }
    }
}

} // namespace

int pq2_volta_mma_splits(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    return volta_mma_split_count(n, k, t);
}

std::size_t pq2_volta_mma_workspace_bytes(std::int32_t n, std::int32_t k,
                                          std::int32_t t) noexcept {
    if (pq2_volta_mma_splits(n, k, t) == 1) { return 0; }
    return static_cast<std::size_t>(n) * static_cast<std::size_t>(t) * sizeof(float);
}

bool pq2_volta_mma_supported(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    // k % 128 keeps whole scale groups (and code words) inside a split and keeps the fp16
    // activation staging 16-byte aligned. The rotation itself requires k % 1024 == 0 at the
    // level that runs it (the parent K); a band may be any 128-multiple of a rotated K.
    if (k % 128 != 0) { return false; }
    if (n <= 0 || t <= 0) { return false; }
    // Each split needs at least one kKStep run of K to itself.
    if ((k / pq2_volta_mma_splits(n, k, t)) < S::kKStep) { return false; }
    return true;
}

void launch_pq2_hadamard(const __nv_bfloat16* x, const std::int8_t* signs, __half* xhat,
                         std::int32_t k, std::int32_t t, cudaStream_t stream) {
    if (k % 1024 != 0 || t <= 0) {
        throw std::invalid_argument("pq2 hadamard: k must be a positive multiple of 1024");
    }
    const dim3 grid(static_cast<unsigned>(k / 1024), static_cast<unsigned>(t));
    pq2_hadamard_kernel<<<grid, 256, 0, stream>>>(x, signs, xhat, k, t);
    CUDA_CHECK(cudaGetLastError());
}

void launch_pq2_transpose(const __nv_bfloat16* src, __nv_bfloat16* dst, std::int32_t k,
                          std::int32_t t, cudaStream_t stream) {
    if (k <= 0 || t <= 0) {
        throw std::invalid_argument("pq2 transpose: k and t must be positive");
    }
    const dim3 grid(static_cast<unsigned>((k + 127) / 128), static_cast<unsigned>((t + 7) / 8));
    pq2_transpose_kernel<<<grid, dim3(128, 8), 0, stream>>>(src, dst, k, t);
    CUDA_CHECK(cudaGetLastError());
}

// `weight_row_offset` selects a contiguous row band of a parent weight, for ops whose one
// stored parent feeds several outputs (attn_input_proj's query/key/gate/value, GDN's
// query/key/value/z). Row-major with a fixed per-row stride (k/16 code words and k/128
// scales), so this is pointer arithmetic and the kernel itself is untouched. The sign plane
// is never offset: it covers the full parent K that the rotation ran over.
void launch_pq2_volta_mma(const __half* xhat, std::int32_t xhat_ld, const Weight& w, Tensor& out,
                          WorkspaceArena& ws, cudaStream_t stream, std::int32_t weight_row_offset,
                          int splits_override) {
    const std::int32_t n = out.ne[0];
    const std::int32_t k = w.k;
    const std::int32_t t = out.ne[1];
    const std::int32_t out_ld = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
    const int splits = splits_override > 0 ? splits_override : pq2_volta_mma_splits(n, k, t);

    const dim3 grid(static_cast<unsigned>((n + S::kRowsPerCta - 1) / S::kRowsPerCta),
                    static_cast<unsigned>(splits),
                    static_cast<unsigned>((t + S::kTTile - 1) / S::kTTile));
    const std::int64_t roff =
        static_cast<std::int64_t>(weight_row_offset) * (k / 16); // packed code words
    const auto* codes  = static_cast<const std::uint32_t*>(w.qdata) + roff;
    const auto* scales =
        reinterpret_cast<const __half*>(w.scales) + static_cast<std::int64_t>(weight_row_offset) *
                                                        (k / 128);
    auto* out_data = static_cast<__nv_bfloat16*>(out.data);

    if (splits == 1) {
        pq2_volta_mma_gemm_kernel<true><<<grid, S::kThreads, 0, stream>>>(
            codes, scales, xhat, nullptr, out_data, out_ld, n, k, t, xhat_ld, splits);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    auto scope     = ws.scope();
    const DeviceSpan buf = ws.alloc_bytes(pq2_volta_mma_workspace_bytes(n, k, t));
    auto* partial = static_cast<float*>(buf.data);

    // Partials are accumulated with atomicAdd, so the buffer has to start at zero.
    CUDA_CHECK(cudaMemsetAsync(partial, 0, pq2_volta_mma_workspace_bytes(n, k, t), stream));

    pq2_volta_mma_gemm_kernel<false><<<grid, S::kThreads, 0, stream>>>(
        codes, scales, xhat, partial, out_data, out_ld, n, k, t, xhat_ld, splits);
    CUDA_CHECK(cudaGetLastError());

    const std::int64_t count = static_cast<std::int64_t>(n) * t;
    constexpr int kNarrowThreads = 256;
    pq2_volta_mma_narrow_strided_kernel<<<
        static_cast<unsigned>((count + kNarrowThreads - 1) / kNarrowThreads), kNarrowThreads, 0,
        stream>>>(partial, out_data, n, t, out_ld);
    CUDA_CHECK(cudaGetLastError());
}

#endif // NINFER_VOLTA_BUILD

} // namespace ninfer::ops::detail