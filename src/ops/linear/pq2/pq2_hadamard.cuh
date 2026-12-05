#pragma once

// Signed Hadamard-1024 activation rotation for the PQ2_0 route, ported from the prism_ternary
// sm_70 reference (vLLM kernels.cu signed_hadamard_kernel) to ninfer's tensor conventions.
//
//   xhat[k, t] = (1/32) * sum_j H[k, j] * signs[j] * x[j, t],   (j, k within one 1024 block)
//
// The 1/32 is folded into the rotation: the downstream fused-dequant GEMM then computes a plain
// xhat @ (code * scale)^T with a bare float -> BF16 epilogue. x is BF16 [K,T] with dimension 0
// fastest (the linear.x convention), signs is the int8 +1/-1 plane of the FULL parent K, and
// xhat is FP16 [K,T] in the caller's arena. The fp16 output range holds for realistic
// activations: the transform amplifies by 32x at most (1024-sum / 32) before any cancellation.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

namespace {
constexpr int kHadamardBlock   = 1024;
constexpr int kHadamardThreads = 256;
} // namespace

__global__ void pq2_hadamard_kernel(const __nv_bfloat16* __restrict__ x,
                                    const std::int8_t* __restrict__ signs,
                                    __half* __restrict__ xhat, int k, int t) {
    __shared__ float buf[kHadamardBlock];
    const int base = blockIdx.x * kHadamardBlock;
    const int idx  = static_cast<int>(threadIdx.x); // 4 values: idx + i * 256
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = idx + i * kHadamardThreads;
        buf[p] = __bfloat162float(x[static_cast<std::int64_t>(blockIdx.y) * k + base + p]) *
                 static_cast<float>(signs[base + p]);
    }
    __syncthreads();
    // 10 butterfly stages: 5 in-warp (stride 1..16 via shfl) + 5 shared (stride 32..512).
    // Strides up to 16 stay inside a lane's xor partner; the bit-s of idx + i*256 equals the
    // bit-s of idx because 256 clears it, so the even/odd test is uniform across the four.
    #pragma unroll
    for (int s = 1; s <= 16; s *= 2) {
        const int mask = ((idx & s) == 0) ? 1 : -1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float mine  = buf[idx + i * kHadamardThreads];
            const float other = __shfl_xor_sync(0xffffffffu, mine, s);
            // The pair is (u, v) with u the bit-s-clear element; the transform keeps u + v at
            // the even element and u - v at the odd one, so the odd lane subtracts the other
            // side FROM its own value -- `mine - other` would give v - u and flip the sign of
            // every odd row of the transform.
            buf[idx + i * kHadamardThreads] = mask > 0 ? mine + other : other - mine;
        }
    }
    // The shared stages read every element of buf, including the ones another warp wrote in the
    // in-warp stages above, so the hand-over needs a barrier of its own.
    __syncthreads();
    #pragma unroll
    for (int s = 32; s <= 512; s *= 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = idx + i * kHadamardThreads;
            if ((p & s) == 0) { // p is the even member of its pair; process each pair once
                const float u = buf[p];
                const float v = buf[p + s];
                buf[p]     = u + v;
                buf[p + s] = u - v;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = idx + i * kHadamardThreads;
        xhat[static_cast<std::int64_t>(blockIdx.y) * k + base + p] =
            __float2half(buf[p] * 0.03125f);
    }
}

#endif // __CUDA_ARCH__ == 700

} // namespace ninfer::ops::detail