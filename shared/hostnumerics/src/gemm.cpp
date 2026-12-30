// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "detail/gemm_invocation.hpp"
#include "detail/gemm_operand.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/reference_validation.hpp"
#include "detail/runtime_tensor_io.hpp"

namespace roc::hostnumerics {
namespace {
bool isRuntimeGemmAccumulator(ScalarType type) {
    switch (type) {
        case ScalarType::Float32:
        case ScalarType::Float64:
        case ScalarType::Float16:
        case ScalarType::BFloat16:
        case ScalarType::Int32:
        case ScalarType::ComplexFloat32:
        case ScalarType::ComplexFloat64:
            return true;
        default:
            return false;
    }
}

template <typename Accumulator, typename Tag>
void decodeMatrixBlock(const Tensor& operand, size_t rowBase, size_t columnBase, size_t rows,
                       size_t columns, std::span<Accumulator> destination) {
    const auto storage = operand.rawEncodedBackingStorage();
    const auto offset = operand.layout().offset();
    const auto rowStride = operand.layout().strides()[0];
    const auto columnStride = operand.layout().strides()[1];
    const auto decode = [&](ptrdiff_t logicalOffset) {
        return detail::preparedDecodeScalarKnown<Tag, Accumulator>(storage, logicalOffset);
    };
    // Keep the varying dimension in the inner loop even when it has the larger stride.
    if (columns == 1 ||
        (rows != 1 && detail::strideMagnitude(rowStride) < detail::strideMagnitude(columnStride))) {
        for (size_t column = 0; column < columns; ++column) {
            const ptrdiff_t sourceColumn =
                offset + static_cast<ptrdiff_t>(columnBase + column) * columnStride;
            for (size_t row = 0; row < rows; ++row) {
                const ptrdiff_t sourceOffset =
                    sourceColumn + static_cast<ptrdiff_t>(rowBase + row) * rowStride;
                destination[row * columns + column] = decode(sourceOffset);
            }
        }
        return;
    }
    for (size_t row = 0; row < rows; ++row) {
        const ptrdiff_t sourceRow = offset + static_cast<ptrdiff_t>(rowBase + row) * rowStride;
        for (size_t column = 0; column < columns; ++column) {
            const ptrdiff_t sourceOffset =
                sourceRow + static_cast<ptrdiff_t>(columnBase + column) * columnStride;
            destination[row * columns + column] = decode(sourceOffset);
        }
    }
}
}  // namespace

namespace detail {
template <typename Accumulator>
GemmOperandReader<Accumulator>::GemmOperandReader(const Tensor& operand,
                                                  std::optional<ScalarType> computeType,
                                                  std::span<const Tensor> scales, bool conjugate,
                                                  MathMode mode)
    : m_operand(operand),
      m_decode(visitScalarType(
          operand.type(), []<typename Tag>() { return &decodeMatrixBlock<Accumulator, Tag>; })),
      m_quantize(computeType),
      m_conjugate(conjugate),
      m_realCompute(computeType && !isComplexScalarType(*computeType)),
      m_mode(mode),
      m_transform(conjugate ||
                  requiresGemmOperandTransform(operand.type(), computeType,
                                               nativeScalarType<Accumulator>, scales, mode)) {
    m_scales.reserve(scales.size());
    for (const Tensor& scale : scales) m_scales.emplace_back(scale.broadcastTo(operand.shape()));
}

// Instantiate the matrix decoder for each supported arithmetic type.
template class GemmOperandReader<float>;
template class GemmOperandReader<double>;
template class GemmOperandReader<int32_t>;
template class GemmOperandReader<std::complex<float>>;
template class GemmOperandReader<std::complex<double>>;
}  // namespace detail

void matmulInto(const Tensor& a, const Tensor& b, Tensor output, const MatmulOptions& options,
                GemmBackend backend) {
    detail::executeGemm(detail::GemmInvocation(a, b, std::move(output), options), backend);
}

namespace {
Tensor allocateMatmulOutput(const Tensor& a, const Tensor& b, ScalarType outputType,
                            const std::optional<Layout>& outputLayout) {
    detail::requireRank(a.shape(), 2, "matmul", "A");
    detail::requireRank(b.shape(), 2, "matmul", "B");
    if (a.shape()[1] != b.shape()[0])
        throw std::runtime_error("matmul reduction dimension mismatch.");
    const Shape outputShape{a.shape()[0], b.shape()[1]};
    const Layout layout =
        outputLayout ? *outputLayout : Layout::contiguousLastDimensionFastest(outputShape);
    if (layout.shape() != outputShape)
        throw std::runtime_error("matmul output layout shape mismatch.");
    if (!outputLayout && isConcreteScalarType(outputType) && !scalarTypeInfo(outputType).isPacked())
        return Tensor::allocateUninitialized(outputType, layout);
    return Tensor(outputType, layout);
}
}  // namespace

Tensor matmul(const Tensor& a, const Tensor& b, ScalarType outputType, const MatmulOptions& options,
              GemmBackend backend) {
    return matmul(a, b, outputType, options, std::nullopt, backend);
}

Tensor matmul(const Tensor& a, const Tensor& b, ScalarType outputType, const MatmulOptions& options,
              std::optional<Layout> outputLayout, GemmBackend backend) {
    Tensor output = allocateMatmulOutput(a, b, outputType, outputLayout);
    matmulInto(a, b, output, options, backend);
    return output;
}

detail::GemmSupportInfo detail::queryGemmSupport(const GemmInvocation& problem,
                                                 GemmBackend backend) {
    if (problem.a.shape().rank() != 2) return {.reason = "Reference GEMM A must have rank 2."};
    if (problem.b.shape().rank() != 2) return {.reason = "Reference GEMM B must have rank 2."};
    if (problem.d.shape().rank() != 2) return {.reason = "Reference GEMM output must have rank 2."};

    const size_t m = problem.a.shape()[0];
    const size_t k = problem.a.shape()[1];
    const size_t n = problem.b.shape()[1];
    if (problem.b.shape()[0] != k) return {.reason = "Reference GEMM K dimension mismatch."};
    if (problem.d.shape()[0] != m || problem.d.shape()[1] != n)
        return {.reason = "Reference GEMM output shape mismatch."};
    if (!isRuntimeGemmAccumulator(problem.accumulatorType))
        return {.reason =
                    "Runtime reference GEMM currently supports F16, BF16, F32, F64, I32, C64, and "
                    "C128 accumulators."};
    if (problem.accumulationRounding != AccumulationRounding::TypeDefault &&
        problem.accumulationRounding != AccumulationRounding::AfterProductAndSum &&
        problem.accumulationRounding != AccumulationRounding::FullPrecision)
        return {.reason = "Invalid GEMM accumulation rounding mode."};
    if (problem.accumulationRounding == AccumulationRounding::AfterProductAndSum &&
        problem.accumulatorType != ScalarType::Float16 &&
        problem.accumulatorType != ScalarType::BFloat16)
        return {.reason =
                    "Product-and-sum accumulator rounding currently requires an F16 or BF16 "
                    "accumulator type."};

    const bool complexAccumulator = isComplexScalarType(problem.accumulatorType);
    auto validateOperandType = [&](ScalarType type, const char* name) -> GemmSupportInfo {
        if (!isConcreteScalarType(type) || type == ScalarType::Boolean ||
            type == ScalarType::E4M3 || type == ScalarType::E5M3 || type == ScalarType::E8M0 ||
            type == ScalarType::E8M0Zero)
            return {.reason =
                        std::string("Reference GEMM ") + name + " has an unsupported scalar type."};
        if (!complexAccumulator && isComplexScalarType(type))
            return {.reason =
                        std::string("Reference GEMM real accumulator cannot consume complex ") +
                        name + "."};
        return {.supported = true};
    };
    if (auto result = validateOperandType(problem.a.type(), "A"); !result) return result;
    if (auto result = validateOperandType(problem.b.type(), "B"); !result) return result;
    if (auto result = validateOperandType(problem.d.type(), "output"); !result) return result;
    if (complexAccumulator != isComplexScalarType(problem.d.type()))
        return {.reason = "Reference GEMM complex accumulator/output mismatch."};

    auto validateComputeType = [&](const Tensor& operand,
                                   const std::optional<ScalarType>& computeType,
                                   const char* name) -> GemmSupportInfo {
        if (!computeType) return {.supported = true};
        if (auto result = validateOperandType(*computeType, name); !result) return result;
        if (isComplexScalarType(operand.type()) && !isComplexScalarType(*computeType))
            return {.reason = std::string("Reference GEMM ") + name +
                              " compute-input type has incompatible complexity."};
        return {.supported = true};
    };
    if (auto result = validateComputeType(problem.a, problem.computeTypeA, "A"); !result)
        return result;
    if (auto result = validateComputeType(problem.b, problem.computeTypeB, "B"); !result)
        return result;
    auto validatePreQuantizationScales =
        [&](const Tensor& operand, const std::vector<Tensor>& scales,
            std::optional<ScalarType> computeType, const char* name) -> GemmSupportInfo {
        const bool acceptsComplexScale =
            isComplexScalarType(computeType.value_or(problem.accumulatorType));
        for (const Tensor& scale : scales) {
            if (!canBroadcastTo(scale.shape().dimensions(), operand.shape().dimensions())) {
                return {.reason = std::string("Reference GEMM ") + name +
                                  " is not broadcast-compatible with its operand."};
            }
            if (!acceptsComplexScale && isComplexScalarType(scale.type()))
                return {.reason = std::string("Reference GEMM complex ") + name +
                                  " requires complex operand arithmetic."};
        }
        return {.supported = true};
    };
    if (auto result =
            validatePreQuantizationScales(problem.a, problem.preQuantizationScalesA,
                                          problem.computeTypeA, "A pre-quantization scale");
        !result)
        return result;
    if (auto result =
            validatePreQuantizationScales(problem.b, problem.preQuantizationScalesB,
                                          problem.computeTypeB, "B pre-quantization scale");
        !result)
        return result;

    if (problem.mathMode != MathMode::Default && problem.mathMode != MathMode::XFloat32)
        return {.reason = "Invalid GEMM operand math mode."};
    if (problem.mathMode == MathMode::XFloat32 && problem.accumulatorType != ScalarType::Float32)
        return {.reason = "XFloat32 math mode requires a Float32 accumulator."};

    if (!hasProvablyDistinctElementOffsets(problem.d.layout()))
        return {.reason = "Reference GEMM requires distinct logical destination elements."};

    if (tensorStorageRangesOverlap(problem.d, problem.a) ||
        tensorStorageRangesOverlap(problem.d, problem.b))
        return {.reason = "Reference GEMM destination must not overlap A or B."};

    for (const Tensor& scale : problem.preQuantizationScalesA)
        if (tensorStorageRangesOverlap(problem.d, scale))
            return {.reason =
                        "Reference GEMM destination must not overlap an A pre-quantization scale."};
    for (const Tensor& scale : problem.preQuantizationScalesB)
        if (tensorStorageRangesOverlap(problem.d, scale))
            return {.reason =
                        "Reference GEMM destination must not overlap a B pre-quantization scale."};

    switch (backend) {
        case GemmBackend::Automatic:
        case GemmBackend::Blocked:
            return {.supported = true};
    }
    return {.supported = false, .reason = "Invalid reference GEMM backend."};
}

}  // namespace roc::hostnumerics
