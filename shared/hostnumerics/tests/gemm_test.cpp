// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>

#include <roc/hostnumerics/gemm.hpp>

namespace roc::hostnumerics {
namespace {
// Tutorial: multiply [2, 3] by [3, 2]. The accumulator and output are both
// Float32. The owning form stores contiguous rows, while the existing output
// below stores columns with two extra floats between them.
TEST(Matmul, CompactAndPaddedProducts) {
    const Tensor a =
        Tensor::copyNativeValues<float>(Shape{2, 3}, std::array<float, 6>{1, 2, -1, 3, 0, 4});
    const Tensor b =
        Tensor::copyNativeValues<float>(Shape{3, 2}, std::array<float, 6>{2, -3, 0, 5, 1, 2});
    const MatmulOptions options(ScalarType::Float32);
    const Tensor product = matmul(a, b, ScalarType::Float32, options, GemmBackend::Blocked);

    // Each column starts four floats after the previous one. Only two are logical values.
    std::array<float, 8> initial;
    initial.fill(-99);
    Tensor padded =
        Tensor::copyNativeStorage<float>(Layout(Shape{2, 2}, {1, 4}, 0), std::span<float>(initial));
    matmulInto(a, b, padded, options, GemmBackend::Blocked);
    const std::array<float, 8> expected{1, 10, -99, -99, 5, -1, -99, -99};
    EXPECT_TRUE(
        std::ranges::equal(padded.rawEncodedBackingStorage(), std::as_bytes(std::span(expected))));
    const std::array<float, 4> compact{1, 5, 10, -1};
    EXPECT_TRUE(
        std::ranges::equal(product.rawEncodedBackingStorage(), std::as_bytes(std::span(compact))));
}

TEST(Matmul, RejectsInvalidPoliciesAndStorageBeforeWriting) {
    const std::array<float, 4> original{1, 2, 3, 4};
    const Tensor input = Tensor::copyNativeValues<float>(Shape{2, 2}, original);
    const Tensor output = input.deepCopy();
    MatmulOptions options(ScalarType::Float32);
    constexpr auto backend = GemmBackend::Automatic;
    EXPECT_THROW((void)matmul(input, input, ScalarType::Count, options, backend),
                 std::runtime_error);
    EXPECT_THROW((void)matmul(input, input, input.type(), MatmulOptions(ScalarType::Int8), backend),
                 std::runtime_error);
    EXPECT_THROW(matmulInto(input, input, input, options, backend), std::runtime_error);
    options.preQuantizationScalesB = {output};
    EXPECT_THROW(matmulInto(input, input, output, options, backend), std::runtime_error);
    const auto bytes = std::as_bytes(std::span(original));
    EXPECT_TRUE(std::ranges::equal(input.rawEncodedBackingStorage(), bytes));
    EXPECT_TRUE(std::ranges::equal(output.rawEncodedBackingStorage(), bytes));
}
}  // namespace
}  // namespace roc::hostnumerics
