// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "detail/reference_validation.hpp"

#include <stdexcept>
#include <string>

#include "detail/layout_analysis.hpp"
#include "detail/tensor_storage.hpp"

namespace roc::hostnumerics::detail {
void requireRank(const Shape& shape, size_t rank, std::string_view operation, const char* name) {
    if (shape.rank() != rank)
        throw std::runtime_error(std::string(operation) + " " + name + " must have rank " +
                                 std::to_string(rank) + ".");
}

bool tensorStorageRangesOverlap(const Tensor& left, const Tensor& right) {
    return byteRangesOverlap(left.rawEncodedBackingStorage(), right.rawEncodedBackingStorage());
}

void requireProvablyDistinctDestinationElementOffsets(const Tensor& destination,
                                                      std::string_view operation,
                                                      const char* destinationName) {
    if (!hasProvablyDistinctElementOffsets(destination.layout()))
        throw std::runtime_error(std::string(operation) + " " + destinationName +
                                 " must have distinct logical element offsets.");
}

void rejectOverlappingTensorStorage(const Tensor& destination, const Tensor& input,
                                    const char* message) {
    if (tensorStorageRangesOverlap(destination, input)) throw std::runtime_error(message);
}
}  // namespace roc::hostnumerics::detail
