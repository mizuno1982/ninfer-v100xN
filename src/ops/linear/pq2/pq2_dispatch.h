#pragma once

// PQ2_0 ternary linear route for sm_70. The math mirrors the prism_ternary sm_70 reference
// (vLLM port, `rotated @ dequantize(weight, scales).T`): a signed Hadamard-1024 rotation of the
// activation over the full parent K, with its 1/32 folded in, followed by a GEMM whose B
// operand decodes 2-bit ternary codes {0,1,2} -> {-1,0,+1} times one fp16 scale per 128-group.
// The GEMM is the repo's fused-dequant Volta mma idiom (q4 family): codes and scales are read
// from global, decoded into shared memory, and fed to mma.sync.m8n8k4 (f32.f16.f16.f32).

#include "ninfer/ops/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

namespace detail {

// Row-band projection of a fused PQ2_0 parent (attention query/key/gate/value, GDN
// query/key/value/z): one signed Hadamard rotation of x shared by every band, then one
// fused-dequant GEMM per destination. Band rows are taken from the top of the parent and
// grow with the destination row counts. `add` accumulates each result into its destination
// (the residual path) instead of overwriting it. All destinations are [N_r, T] contiguous
// BF16 with the same T as x; the parent's sign plane covers the full K.
void pq2_project_split(const Tensor& x, const Weight& weight, const Tensor* outputs, int count,
                       bool add, cudaStream_t stream, WorkspaceArena* workspace);

// Finite physical PQ2_0 problems of the qwen3.8-27b/pq2-ternary profile: the seven TP1
// parents and the seven TP2 shard shapes (column shards of the row-parallel parents and
// row shards of the column-parallel parents). Row bands of a parent go through
// pq2_project_split and are gated by their wrapper, not this registry.
[[nodiscard]] bool pq2_problem_supported(std::int32_t n, std::int32_t k,
                                         std::int32_t t) noexcept;

// Hadamard xhat buffer (k*t fp16) plus the fused-dequant GEMM's fp32 split-K accumulator.
// xhat grows with t; the accumulator exists only while the launch fits the CTA budget, which
// ends by t = 64 for every PQ2 problem (smallest n = 3072 -> 96 row CTAs), so the range
// maximum is the max over t in [min_tokens, min(max_tokens, 64)].
[[nodiscard]] std::size_t pq2_linear_workspace_bytes(std::int32_t n, std::int32_t k,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens);

// Per-rank transient of the mlp/down TP2 straddle route: the rank-local transpose output and
// the pre-allgather full input (phase 1, k*t + 2k*t bf16), then the transposed full input,
// the rotated fp16 xhat, rank 0's residual image and the band GEMM's split-K accumulator
// (phase 2, 2k*t bf16 + 2k*t fp16 + n*t bf16 + accumulator). The phases are sequential, so
// phase 2 dominates; the non-split terms grow with t, so only the accumulator term needs the
// same t-scan as pq2_linear_workspace_bytes.
[[nodiscard]] std::size_t pq2_straddle_workspace_bytes(std::int32_t n, std::int32_t k,
                                                       std::int32_t min_tokens,
                                                       std::int32_t max_tokens);

// x [k,t] BF16 @ (code*scale)^T [n,k] -> out [n,t] BF16 through a pre-rotated fp16 xhat.
// Only the A16Only policy is registered for PQ2_0.
void pq2_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                WorkspaceArena* workspace, cudaStream_t stream);

#ifdef NINFER_VOLTA_BUILD
// signed_hadamard: xhat[k,t] = (1/32) * H_1024 (signs .* x) per 1024 block. x is BF16
// [k,t] (dimension 0 fastest), signs is the int8 +1/-1 plane of length k (the full parent
// K), xhat is FP16 [k,t] in the caller's arena. k must be a multiple of 1024.
void launch_pq2_hadamard(const __nv_bfloat16* x, const std::int8_t* signs, __half* xhat,
                         std::int32_t k, std::int32_t t, cudaStream_t stream);

// Transposes a BF16 matrix between the two physical layouts the mlp/down TP2 route needs:
// src is [k,t] with dimension 0 fastest (physically row-major [t][k]) and dst is [t,k] with
// dimension 0 fastest (physically row-major [k][t]).
void launch_pq2_transpose(const __nv_bfloat16* src, __nv_bfloat16* dst, std::int32_t k,
                          std::int32_t t, cudaStream_t stream);

// Fused-dequant tensor-core GEMM. A is the pre-rotated fp16 xhat with row stride xhat_ld,
// which may exceed k for a TP2 band (the rotation ran over the full parent K); B decodes
// w's 2-bit code plane (k/16 uint32 words per row, packed) and fp16 scale plane (k/128 per
// row). `weight_row_offset` selects a contiguous row band of a parent weight.
void launch_pq2_volta_mma(const __half* xhat, std::int32_t xhat_ld, const Weight& w, Tensor& out,
                          WorkspaceArena& ws, cudaStream_t stream, std::int32_t weight_row_offset = 0,
                          int splits_override = 0);
[[nodiscard]] std::size_t pq2_volta_mma_workspace_bytes(std::int32_t n, std::int32_t k,
                                                        std::int32_t t) noexcept;
[[nodiscard]] bool pq2_volta_mma_supported(std::int32_t n, std::int32_t k,
                                           std::int32_t t) noexcept;
[[nodiscard]] int pq2_volta_mma_splits(std::int32_t n, std::int32_t k, std::int32_t t) noexcept;
#endif

} // namespace detail
} // namespace ninfer::ops