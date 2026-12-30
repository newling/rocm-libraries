// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <vector>

#include <roc/hostnumerics/tensor.hpp>

namespace roc::hostnumerics {
// Selects operand arithmetic applied after input quantization and before
// multiplication.
enum class MathMode {
    Default,
    XFloat32,  // Truncate Float32 operands to the xfloat32 representation.
};

// Automatic currently uses the built-in blocked implementation.
enum class GemmBackend { Automatic, Blocked };

// Selects when low-precision accumulator types are rounded.
enum class AccumulationRounding {
    TypeDefault,         // Stepwise rounding for F16/BF16 accumulators; full precision otherwise.
    FullPrecision,       // Keeps the host register type through the complete dot product.
    AfterProductAndSum,  // Quantizes every product and accumulated sum.
};

// Numerical and execution policy intrinsic to one matrix multiplication.
struct MatmulOptions {
    explicit MatmulOptions(ScalarType accumulator) : accumulatorType(accumulator) {}

    ScalarType accumulatorType;  // Dot-product arithmetic type.
    AccumulationRounding accumulationRounding = AccumulationRounding::TypeDefault;
    MathMode mathMode = MathMode::Default;  // Operand transform after compute-type quantization.

    // Conjugate each operand and apply its factors in order before converting to
    // its compute type. A complex operand or factor requires a complex accumulator
    // and, when specified, a complex compute type for that operand.
    std::optional<ScalarType> computeTypeA;
    std::optional<ScalarType> computeTypeB;
    std::vector<Tensor> preQuantizationScalesA;  // Ordered factors broadcast to A.
    std::vector<Tensor> preQuantizationScalesB;  // Ordered factors broadcast to B.
    bool conjugateA = false;
    bool conjugateB = false;
};

// Multiply [M, K] by [K, N]. The owning form returns a compact [M, N]
// tensor with the last dimension fastest unless a layout is supplied.
Tensor matmul(const Tensor& a, const Tensor& b, ScalarType outputType, const MatmulOptions& options,
              GemmBackend backend);
Tensor matmul(const Tensor& a, const Tensor& b, ScalarType outputType, const MatmulOptions& options,
              std::optional<Layout> outputLayout, GemmBackend backend);

// Write the complete product into the supplied layout, preserving padding.
// The output must have distinct element offsets and share no storage with inputs or scales.
void matmulInto(const Tensor& a, const Tensor& b, Tensor output, const MatmulOptions& options,
                GemmBackend backend);
}  // namespace roc::hostnumerics
