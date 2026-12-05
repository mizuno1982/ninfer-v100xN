// Independent-oracle suite for the PQ2_0 ternary linear route (include/ninfer/ops/linear.h).
//
// THE CONTRACT UNDER TEST. For a PQ2_0 weight the Op is not a plain product with a dequantized
// matrix: it is
//
//   xhat[k,t] = (1/32) * H_1024 (signs .* x)[k,t]   (per 1024-column block, signs from the
//                                                  weight's own sign plane)
//   out[n,t]  = sum_k (code[n,k] - 1) * scale[n, k/128] * xhat[k,t]
//
// where the codes are two-bit {0,1,2} -> {-1,0,+1} packed sixteen to a uint32 word in natural row
// order (word w owns columns 16w..16w+16, lane l is bits 2l..2l+2) and the scale is one binary16
// per 128-column group.
//
// THE ORACLE. The host builds H_1024 from its definition, not from the kernel's butterfly: the
// transform's entry is (-1)^popcount(i&j), so the oracle evaluates
//
//   xhat[i,t] = (1/32) * sum_j (-1)^popcount(i&j) * signs[j] * x[j,t]
//
// in FP64 and rounds the result to binary16, because the route's documented boundary is that the
// rotated activation is materialized as binary16 before the GEMM. The weight is decoded from the
// STORED codes and the STORED binary16 scales (the exact oracle for a codec), and the
// contraction is accumulated in FP64. Nothing in the oracle copies the kernel's staging, its
// butterfly, its split-K reduction tree or its workspace dtype.
//
// WHY THE CRITERION IS WHAT IT IS. The production route rounds the rotated activation to
// binary16 (the oracle rounds it too), multiplies binary16 x binary16 with binary16 inputs and
// FP32 accumulation (the oracle accumulates in FP64), and stores the result as BF16. The
// difference is therefore the FP32 accumulation order plus one BF16 unit roundoff of the output,
// which is the same bound the q4 sibling suite uses for its binary16-weight route.
#include "ninfer/ops/linear.h"

#include "ops/op_check.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include "core/arena.h"
#include "core/device.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
namespace qw = ninfer::test::quantized_weight;

namespace {

constexpr int kHadamardBlock = 1024;
constexpr double kBf16Ulp      = 1.0 / 256.0;

int popcount(unsigned value) { return __builtin_popcount(value); }

// The rotated activation, from the transform's definition, in FP64 with the route's binary16
// boundary applied. `x` is [t][k] (dimension 0 fastest), `signs` has one entry per column.
std::vector<double> rotated_activation(const std::vector<std::uint16_t>& x, std::int32_t k,
                                        std::int32_t t, const std::vector<std::int8_t>& signs) {
    std::vector<double> rotated(static_cast<std::size_t>(t) * k);
    for (int block = 0; block < k / kHadamardBlock; ++block) {
        const int base = block * kHadamardBlock;
        for (int token = 0; token < t; ++token) {
            std::vector<double> v(kHadamardBlock);
            for (int j = 0; j < kHadamardBlock; ++j) {
                v[j] = static_cast<double>(signs[base + j]) *
                       static_cast<double>(bf16_to_f32(
                           x[static_cast<std::size_t>(token) * k + base + j]));
            }
            for (int i = 0; i < kHadamardBlock; ++i) {
                double sum = 0.0;
                for (int j = 0; j < kHadamardBlock; ++j) {
                    sum += (popcount(static_cast<unsigned>(i & j)) & 1) ? -v[j] : v[j];
                }
                rotated[static_cast<std::size_t>(token) * k + base + i] =
                    static_cast<double>(qw::detail::f16_to_f32(
                        qw::detail::f32_to_f16(static_cast<float>(sum / 32.0))));
            }
        }
    }
    return rotated;
}

std::vector<std::uint16_t> make_activation(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(t) * k);
    for (std::int32_t token = 0; token < t; ++token) {
        for (std::int32_t column = 0; column < k; ++column) {
            const auto hash = qw::detail::mix64((static_cast<std::uint64_t>(column) << 32) ^
                                                static_cast<std::uint64_t>(token) ^ seed);
            const float value = static_cast<float>(static_cast<int>((hash >> 40) & 0xffffU) - 32768) /
                                32768.0F;
            result[static_cast<std::size_t>(token) * k + column] = f32_to_bf16(value);
        }
    }
    return result;
}

std::vector<std::int32_t> sampled_rows(std::int32_t n) {
    // The same even spread the q4 sibling suite uses: a handful of rows across the output,
    // never adjacent ones, so a fault that only some rows carry is still seen.
    std::vector<std::int32_t> rows;
    constexpr std::int32_t kSamples = 32;
    for (std::int32_t sample = 0; sample < kSamples; ++sample) {
        const std::int32_t row =
            static_cast<std::int32_t>((static_cast<std::int64_t>(n - 1) * sample) / (kSamples - 1));
        if (row >= 0 && row < n &&
            std::find(rows.begin(), rows.end(), row) == rows.end()) {
            rows.push_back(row);
        }
    }
    return rows;
}

int run_case(std::string_view label, std::int32_t n, std::int32_t k, std::int32_t t,
             std::uint32_t seed) {
    const qw::PackedWeight packed = qw::make_patterned_weight(QType::PQ2_0_F16S, n, k, seed);
    const std::vector<std::uint16_t> activation = make_activation(k, t, seed + 1U);

    DeviceBuffer device_weight(packed.payload.size());
    device_weight.copy_from_host(packed.payload.data(), device_weight.bytes);
    DeviceBuffer device_activation(activation.size() * sizeof(std::uint16_t));
    device_activation.copy_from_host(activation.data(), device_activation.bytes);
    const Weight weight = packed.device_weight(device_weight.p);

    DeviceBuffer device_output(static_cast<std::size_t>(n) * t * sizeof(std::uint16_t));
    device_output.fill(0xff);

    const std::size_t capacity =
        ops::linear_workspace_capacity_bytes(QType::PQ2_0_F16S, n, k, ops::LinearPolicy::A16Only,
                                              t, t);
    DeviceArena workspace(capacity == 0 ? 256 : capacity);

    Tensor input(device_activation.p, DType::BF16, {k, t});
    Tensor output(device_output.p, DType::BF16, {n, t});
    try {
        ops::linear(input, weight, output, ops::LinearPolicy::A16Only, workspace, nullptr);
        cuda_synchronize();
    } catch (const std::exception& error) {
        std::cerr << label << ": unexpected exception: " << error.what() << '\n';
        return 1;
    }

    // The oracle: the rotated activation from the transform's definition, the weight decoded
    // from the stored codes and scales, and the contraction accumulated in FP64. The rows are
    // sampled the way the q4 sibling suite samples them -- the Op's failure modes are inside one
    // row's K axis, so a spread sample of rows covers them.
    const std::vector<std::int32_t> rows = sampled_rows(n);
    const std::vector<double> rotated = rotated_activation(activation, k, t, packed.signs);
    const std::vector<float> decoded = qw::materialize_rows_fp32(packed, rows);
    std::vector<double> reference(static_cast<std::size_t>(rows.size()) * t, 0.0);
    for (std::size_t selected = 0; selected < rows.size(); ++selected) {
        for (int token = 0; token < t; ++token) {
            double sum = 0.0;
            for (int column = 0; column < k; ++column) {
                sum += rotated[static_cast<std::size_t>(token) * k + column] *
                       static_cast<double>(
                           decoded[selected * static_cast<std::size_t>(k) + column]);
            }
            reference[static_cast<std::size_t>(token) * rows.size() + selected] = sum;
        }
    }

    const std::vector<double> produced = from_device_bf16(device_output, device_output.bytes / 2);
    std::vector<double> actual(static_cast<std::size_t>(rows.size()) * t, 0.0);
    for (int token = 0; token < t; ++token) {
        for (std::size_t selected = 0; selected < rows.size(); ++selected) {
            actual[static_cast<std::size_t>(token) * rows.size() + selected] =
                produced[static_cast<std::size_t>(token) * n + rows[selected]];
        }
    }

    const ReductionCriterion criterion{2.0 * kBf16Ulp, 4.0 * kBf16Ulp, 4.0 * kBf16Ulp};
    int failures = verify_reduction(label, actual, reference, criterion);

    // The route must not touch its input or its persistent weight.
    std::vector<std::uint16_t> activation_after(activation.size());
    device_activation.copy_to_host(activation_after.data(), device_activation.bytes);
    if (activation_after != activation) {
        std::cerr << label << ": the linear route modified its activation input\n";
        ++failures;
    }
    std::vector<std::uint8_t> weight_after(packed.payload.size());
    device_weight.copy_to_host(weight_after.data(), device_weight.bytes);
    if (weight_after != packed.payload) {
        std::cerr << label << ": the linear route modified its persistent weight\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cerr << "PQ2 linear: no CUDA device available\n";
        return 77;
    }
    int failures = 0;
    // The registered PQ2_0 parents of the qwen3.8-27b/pq2-ternary profile, at the token counts
    // the text route uses. The 14336x5120 and 5120x17408 shapes are the widest and the
    // row-parallel ones; the 17408-wide one also spans seventeen Hadamard blocks.
    failures += run_case("PQ2 attention qkv", 14336, 5120, 1, 11U);
    failures += run_case("PQ2 mlp down", 5120, 17408, 1, 23U);
    failures += run_case("PQ2 gdn qkvz", 16384, 5120, 1, 37U);
    failures += run_case("PQ2 attention output", 5120, 6144, 8, 41U);
    if (failures != 0) {
        std::cerr << failures << " PQ2 linear case(s) failed\n";
        return 1;
    }
    std::cout << "PQ2 linear: all cases match the independent FP64 oracle\n";
    return 0;
}
