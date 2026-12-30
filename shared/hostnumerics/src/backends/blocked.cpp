// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "detail/checked_arithmetic.hpp"
#include "detail/gemm_invocation.hpp"
#include "detail/gemm_operand.hpp"
#include "detail/threading.hpp"
#include "detail/wrapping_arithmetic.hpp"

namespace roc::hostnumerics {
namespace {
using detail::GemmInvocation;

constexpr size_t outputBlockRows = 64;
constexpr size_t outputBlockColumns = 32;

template <typename T, typename AccumulateProduct>
void accumulateRow(std::span<T> output, std::span<const T> left, std::span<const T> right,
                   const AccumulateProduct& accumulateProduct) {
    const auto update = [&](std::span<T> sums) {
        for (size_t reduction = 0; reduction < left.size(); ++reduction)
            for (size_t column = 0; column < sums.size(); ++column)
                accumulateProduct(sums[column], left[reduction],
                                  right[reduction * sums.size() + column]);
    };
    if (output.size() == outputBlockColumns) {
        // A fixed, non-aliasing row lets the compiler keep the sums in registers across K.
        std::array<T, outputBlockColumns> sums;
        std::copy_n(output.begin(), outputBlockColumns, sums.begin());
        update(sums);
        std::copy(sums.begin(), sums.end(), output.begin());
    } else {
        update(output);
    }
}

template <typename Accumulator, bool QuantizeAccumulator>
void runBlocked(const GemmInvocation& problem) {
    using namespace detail;
    constexpr bool needsExplicitArithmetic =
        QuantizeAccumulator || (std::is_integral_v<Accumulator> && std::is_signed_v<Accumulator>);

    const size_t m = problem.a.shape()[0];
    const size_t k = problem.a.shape()[1];
    const size_t n = problem.b.shape()[1];
    const GemmOperandReader<Accumulator> a(problem.a, problem.computeTypeA,
                                           problem.preQuantizationScalesA, problem.conjugateA,
                                           problem.mathMode);
    const GemmOperandReader<Accumulator> b(problem.b, problem.computeTypeB,
                                           problem.preQuantizationScalesB, problem.conjugateB,
                                           problem.mathMode);
    const RuntimeQuantizer<Accumulator> roundAccumulator(
        QuantizeAccumulator ? std::optional{problem.accumulatorType} : std::nullopt);
    const auto multiply = [&](Accumulator left, Accumulator right) {
        if constexpr (QuantizeAccumulator) return roundAccumulator(wrappingMultiply(left, right));
        return wrappingMultiply(left, right);
    };
    const auto add = [&](Accumulator left, Accumulator right) {
        if constexpr (QuantizeAccumulator) return roundAccumulator(wrappingAdd(left, right));
        return wrappingAdd(left, right);
    };
    const auto accumulateProduct = [&](Accumulator& sum, Accumulator left, Accumulator right) {
        if constexpr (needsExplicitArithmetic)
            sum = add(sum, multiply(left, right));
        else
            sum += left * right;
    };
    const RuntimeMatrixWriter<Accumulator> output(problem.d);

    const auto executeBlock = [&](size_t rowBase, size_t columnBase) {
        const size_t rows = std::min(outputBlockRows, m - rowBase);
        const size_t columns = std::min(outputBlockColumns, n - columnBase);
        const size_t accumulatorElements = rows * columns;
        const size_t maximumReductions = std::min(reductionBlockElements, k);
        // Full rows fit the fixed-width accumulator. For a narrower tail,
        // keep the longer of the two output dimensions contiguous.
        const bool columnMajor = columns < outputBlockColumns && rows > columns;
        const auto tileIndex = [&](size_t row, size_t column) {
            return columnMajor ? column * rows + row : row * columns + column;
        };
        const size_t aBlockElements = columnMajor ? rows : rows * maximumReductions;
        const size_t bBlockElements = maximumReductions * columns;
        // Reuse one buffer per worker so a matrix with many output tiles does not allocate for
        // every tile. OpenMP nested execution is disabled by forEachParallelIndex.
        thread_local std::vector<Accumulator> scratch;
        scratch.resize(accumulatorElements + aBlockElements + bBlockElements);
        std::span<Accumulator> accumulator(scratch.data(), accumulatorElements);
        std::span<Accumulator> aBlock(scratch.data() + accumulatorElements, aBlockElements);
        std::span<Accumulator> bBlock(aBlock.data() + aBlockElements, bBlockElements);
        std::fill(accumulator.begin(), accumulator.end(), Accumulator(0));

        const auto accumulateTile = [&](std::span<Accumulator> destination, size_t reductionBase,
                                        size_t reductions) {
            b.loadBlock(reductionBase, columnBase, reductions, columns, bBlock, multiply);
            if (columnMajor) {
                for (size_t reduction = 0; reduction < reductions; ++reduction) {
                    a.loadBlock(rowBase, reductionBase + reduction, rows, 1, aBlock, multiply);
                    for (size_t column = 0; column < columns; ++column) {
                        const Accumulator bValue = bBlock[reduction * columns + column];
                        for (size_t row = 0; row < rows; ++row)
                            accumulateProduct(destination[column * rows + row], aBlock[row],
                                              bValue);
                    }
                }
                return;
            }
            a.loadBlock(rowBase, reductionBase, rows, reductions, aBlock, multiply);
            for (size_t row = 0; row < rows; ++row)
                accumulateRow<Accumulator>(destination.subspan(row * columns, columns),
                                           aBlock.subspan(row * reductions, reductions), bBlock,
                                           accumulateProduct);
        };

        for (size_t begin = 0; begin < k;) {
            const size_t count = std::min(reductionBlockElements, k - begin);
            accumulateTile(accumulator, begin, count);
            begin += count;
        }

        for (size_t row = 0; row < rows; ++row) {
            for (size_t column = 0; column < columns; ++column) {
                output.store(rowBase + row, columnBase + column,
                             accumulator[tileIndex(row, column)]);
            }
        }
    };

    // Validation proved distinct element offsets. Packed elements can still share a byte.
    const bool parallelOutput = !scalarTypeInfo(problem.d.type()).isPacked();
    const size_t rowBlockCount = detail::ceilDivide(m, outputBlockRows);
    const size_t columnBlockCount = detail::ceilDivide(n, outputBlockColumns);
    const size_t blockCount = rowBlockCount * columnBlockCount;
    const size_t outputElements = problem.d.elementCount();
    detail::forEachParallelIndex(
        blockCount, detail::saturatedProduct(outputElements, k), parallelOutput, 1'000'000,
        [&](size_t block) {
            const size_t rowBase = (block / columnBlockCount) * outputBlockRows;
            const size_t columnBase = (block % columnBlockCount) * outputBlockColumns;
            executeBlock(rowBase, columnBase);
        });
}
}  // namespace

void detail::executeGemm(const GemmInvocation& problem, GemmBackend backend) {
    const GemmSupportInfo support = queryGemmSupport(problem, backend);
    if (!support) throw std::runtime_error(support.reason);

    switch (problem.accumulatorType) {
        case ScalarType::Float16:
        case ScalarType::BFloat16:
            if (problem.accumulationRounding == AccumulationRounding::FullPrecision)
                return runBlocked<float, false>(problem);
            return runBlocked<float, true>(problem);
        case ScalarType::Float32:
            return runBlocked<float, false>(problem);
        case ScalarType::Float64:
            return runBlocked<double, false>(problem);
        case ScalarType::Int32:
            return runBlocked<int32_t, false>(problem);
        case ScalarType::ComplexFloat32:
            return runBlocked<std::complex<float>, false>(problem);
        case ScalarType::ComplexFloat64:
            return runBlocked<std::complex<double>, false>(problem);
        default:
            throw std::runtime_error("Blocked backend accumulator type is unsupported.");
    }
}

}  // namespace roc::hostnumerics
