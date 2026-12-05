#pragma once

// Fused-dequant PQ2_0 ternary x FP16 GEMM on Volta tensor cores (mma.sync.m8n8k4), sm_70 only.
// Sibling of q4_volta_mma_gemm.cuh: same schedule, same split-K pipeline, same epilogue. The two
// operand differences:
//
//  * A arrives pre-rotated. The caller runs signed_hadamard over the FULL parent K (with the
//    1/32 folded in) and hands in the fp16 xhat, so staging is a raw copy -- no BF16->FP16
//    conversion. xhat_ld is the row stride of xhat and may exceed k: the TP2 mlp/down shard
//    rotates the full 17408-K intermediate and GEMMs an 8704-wide band of it.
//  * B decodes 2-bit ternary codes {0,1,2} -> {-1,0,+1} times one fp16 scale per 128-group.
//    Per row per kKStep that is 32 codes = 2 uint32 words, fetched by 16 active lanes
//    (8 rows x 2 words). The decode is exact in fp32: code-1 is exactly -1/0/+1, the product
//    with the fp16 scale rounded to fp32 is exact, and fp16 round-to-nearest of that equals the
//    fp16 multiply by the same scale. The GEMM epilogue is therefore a bare float -> BF16.

#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

struct Pq2VoltaMmaSchedule {
    static constexpr int kWarps      = 4;  // warps per CTA; each owns 8 output rows
    static constexpr int kKStep      = 32; // K elements staged per iteration (double-buffered)
    static constexpr int kTTile      = 32; // rows of the mma A operand
    static constexpr int kXPad       = 8;  // shared row padding (same bank-conflict floor as Q4)
    static constexpr int kRowsPerCta = kWarps * 8;
    static constexpr int kThreads    = kWarps * 32;
};

namespace {
constexpr int kGroupK       = 128; // one fp16 scale per 128 K
constexpr int kCodesPerWord = 16;  // 16 codes (2 bits each) per uint32 word
} // namespace

template <bool kDirect>
__global__ __launch_bounds__(Pq2VoltaMmaSchedule::kThreads, 8) void pq2_volta_mma_gemm_kernel(
    const std::uint32_t* __restrict__ codes, const __half* __restrict__ scales,
    const __half* __restrict__ xhat, float* __restrict__ partial,
    __nv_bfloat16* __restrict__ out, int out_ld, int n, int k, int t, int xhat_ld, int splits) {
    using S = Pq2VoltaMmaSchedule;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int n0   = (static_cast<int>(blockIdx.x) * S::kWarps + warp) * 8;
    const int t0   = static_cast<int>(blockIdx.z) * S::kTTile;
    const int tcnt = min(S::kTTile, t - t0);

    __shared__ __align__(16) __half x_sh[2][S::kTTile][S::kKStep + S::kXPad];
    __shared__ __align__(16) __half w_sh[2][S::kWarps][8][S::kKStep + S::kXPad];

    // Each split owns a kKStep-aligned run of K; the last one absorbs the remainder. k is
    // always a multiple of 128 (one group per scale), so every split boundary stays on a
    // group edge.
    const int chunk  = (k / splits) & ~(S::kKStep - 1);
    const int kstart = static_cast<int>(blockIdx.y) * chunk;
    const int kend   = (static_cast<int>(blockIdx.y) == splits - 1) ? k : kstart + chunk;
    if (kstart >= kend) { return; }

    constexpr int kVecs = S::kKStep / 8;
    struct Carry {
        uint4 xraw;
        std::uint32_t word;
        __half sc;
        bool xactive;
    };
    Carry carry;

    auto prefetch = [&](int kbase, Carry& r) {
        const int idx = static_cast<int>(threadIdx.x);
        r.xactive     = idx < tcnt * kVecs;
        if (r.xactive) {
            const int row = idx / kVecs;
            const int v   = idx % kVecs;
            r.xraw        = *reinterpret_cast<const uint4*>(
                xhat + static_cast<std::int64_t>(t0 + row) * xhat_ld + kbase + v * 8);
        }
        // 8 rows x 2 code words per kKStep: 16 active lanes cover the warp's rows once, the
        // way volta_load_k's I-major-mirrored B fragment needs them. 32 divides 128, so the
        // group scale is constant over one kKStep.
        const int row  = n0 + (lane >> 1);
        const int word = lane & 1;
        r.word         = 0;
        r.sc           = __ushort_as_half(0);
        if (lane < 16 && row < n) {
            r.word = codes[static_cast<std::int64_t>(row) * (k / kCodesPerWord) +
                           kbase / kCodesPerWord + word];
            r.sc   = scales[static_cast<std::int64_t>(row) * (k / kGroupK) + kbase / kGroupK];
        }
    };

    // Exact ternary decode: (code - 1) in {-1, 0, +1}, times the fp32 scale, to fp16.
    auto commit = [&](const Carry& r, int buf) {
        if (r.xactive) {
            const int idx = static_cast<int>(threadIdx.x);
            *reinterpret_cast<uint4*>(&x_sh[buf][idx / kVecs][(idx % kVecs) * 8]) = r.xraw;
        }
        if (lane < 16) {
            const int row  = lane >> 1;
            const int word = lane & 1;
            const float sf = __half2float(r.sc);
            // One word holds 16 consecutive k (lane l = bits 2l..2l+2), so this lane stages 16
            // CONSECUTIVE columns of its row: the shared tile's column order is the k order, the
            // same one the q4 sibling stages (its word w owns columns 8w..8w+8). Pairing the two
            // words' lanes instead -- w0.l0, w1.l0, w0.l1, ... -- permutes k inside every
            // 32-column group and silently contracts the activation against the wrong weights.
            half2 decoded[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c0 = static_cast<int>((r.word >> (4 * j)) & 3u);
                const int c1 = static_cast<int>((r.word >> (4 * j + 2)) & 3u);
                decoded[j] =
                    __halves2half2(__float2half((c0 - 1) * sf), __float2half((c1 - 1) * sf));
            }
            *reinterpret_cast<uint4*>(&w_sh[buf][warp][row][word * kCodesPerWord]) =
                *reinterpret_cast<const uint4*>(decoded);
            *reinterpret_cast<uint4*>(&w_sh[buf][warp][row][word * kCodesPerWord + 8]) =
                *reinterpret_cast<const uint4*>(decoded + 4);
        }
    };

    float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    prefetch(kstart, carry);
    commit(carry, 0);
    int buf = 0;
    for (int kbase = kstart; kbase < kend; kbase += S::kKStep) {
        __syncthreads();
        const int nxt      = kbase + S::kKStep;
        const bool has_next = nxt < kend;
        if (has_next) { prefetch(nxt, carry); }

#pragma unroll
        for (int kk = 0; kk < S::kKStep; kk += 8) {
            half2 a[4], b[4];
            volta_load_qp(a, reinterpret_cast<const half2*>(&x_sh[buf][0][kk]),
                          (S::kKStep + S::kXPad) / 2);
            volta_load_k(b, reinterpret_cast<const half2*>(&w_sh[buf][warp][0][kk]),
                         (S::kKStep + S::kXPad) / 2);
            volta_mma_qk(d, a, b);
        }

        if (has_next) { commit(carry, buf ^ 1); }
        buf ^= 1;
    }

#pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int row_t = volta_d_get_i(l);
        const int col_n = n0 + volta_d_get_j(l);
        if (row_t < tcnt && col_n < n) {
            if constexpr (kDirect) {
                out[static_cast<std::int64_t>(t0 + row_t) * out_ld + col_n] =
                    __float2bfloat16(d[l]);
            } else {
                atomicAdd(&partial[static_cast<std::int64_t>(t0 + row_t) * n + col_n], d[l]);
            }
        }
    }
}

#endif // __CUDA_ARCH__ == 700

} // namespace ninfer::ops::detail