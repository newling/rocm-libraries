// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <roc/hostnumerics/shape.hpp>
#include <roc/hostnumerics/tensor.hpp>
#include <set>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "detail/index_iteration.hpp"
#include "detail/layout_analysis.hpp"
#include "detail/prepared_scalar_storage.hpp"
#include "detail/tensor_conversion.hpp"
#include "detail/tensor_storage.hpp"

namespace roc::hostnumerics {
// Indices is an IndexRange or a std::set of flat indices.
template <typename Indices>
void Tensor::copySelectedElementsToEncodedStorageImpl(std::span<std::byte> destination,
                                                      const Indices& indices,
                                                      const Permutation& order) const {
    const size_t required = storageBytesForLayout(type(), layout());
    if (destination.size() < required)
        throw std::runtime_error("Tensor copy destination storage is too small.");
    const size_t selectedCount = [&] {
        if constexpr (std::is_same_v<Indices, IndexRange>)
            return indices.count();
        else
            return indices.size();
    }();
    const auto source = rawEncodedBackingStorage().first(required);
    destination = destination.first(required);
    if (selectedCount == 0 || source.data() == destination.data()) {
        detail::validateCoordinateSelection(indices, order, shape().rank(), elementCount());
        return;
    }

    const uint16_t bits = scalarTypeInfo(type()).storageBits;
    const auto forEachBitOffset = [&](auto&& copyElement) {
        shape().forEachCoordinate(indices, order, [&](std::span<const size_t> coordinates) {
            copyElement(detail::preparedBitOffset(
                type(), detail::preparedElementOffset(layout(), coordinates)));
        });
    };
    if (!detail::byteRangesOverlap(source, destination)) {
        forEachBitOffset([&](uint64_t offset) {
            detail::preparedCopyBitRange(source, offset, destination, offset, bits);
        });
        return;
    }

    detail::validateCoordinateSelection(indices, order, shape().rank(), elementCount());
    // Repeated offsets can make the selected encodings larger than the addressed span.
    // Keep their original offsets in scratch when that uses less storage.
    size_t scratchBytes = required;
    if (selectedCount <= std::numeric_limits<uint64_t>::max() / bits) {
        const uint64_t selectedBits = static_cast<uint64_t>(selectedCount) * bits;
        const uint64_t selectedBytes = selectedBits / 8 + (selectedBits % 8 != 0);
        if (selectedBytes < scratchBytes) scratchBytes = static_cast<size_t>(selectedBytes);
    }
    const bool compact = scratchBytes < required;
    std::vector<std::byte> staged(scratchBytes);
    uint64_t stagedOffset = 0;
    forEachBitOffset([&](uint64_t offset) {
        detail::preparedCopyBitRange(source, offset, staged, compact ? stagedOffset : offset, bits);
        if (compact) stagedOffset += bits;
    });
    stagedOffset = 0;
    forEachBitOffset([&](uint64_t offset) {
        detail::preparedCopyBitRange(staged, compact ? stagedOffset : offset, destination, offset,
                                     bits);
        if (compact) stagedOffset += bits;
    });
}

bool detail::byteRangesOverlap(std::span<const std::byte> left, std::span<const std::byte> right) {
    if (left.empty() || right.empty()) return false;
    const auto less = std::less<const std::byte*>{};
    return less(left.data(), right.data() + right.size()) &&
           less(right.data(), left.data() + left.size());
}

detail::Expected<size_t, detail::StorageFailure> detail::getStorageBytesForLayout(
    ScalarType type, const Layout& layout) noexcept {
    if (!isConcreteScalarType(type)) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::InvalidScalarType));
    }
    const auto bounds = layout.getElementBounds();
    if (!bounds) return detail::Unexpected(detail::StorageFailure(bounds.error()));
    if (!*bounds) return 0;
    const auto [lower, upper] = **bounds;
    if (lower < 0) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::BeforeStorageBase));
    }
    const uint64_t bits = scalarTypeInfo(type).storageBits;
    const uint64_t elementCount = static_cast<uint64_t>(upper) + 1;
    if (elementCount > std::numeric_limits<uint64_t>::max() / bits) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::SizeOverflow));
    }
    const uint64_t totalBits = elementCount * bits;
    const uint64_t bytes = totalBits / 8 + static_cast<uint64_t>(totalBits % 8 != 0);
    if (bytes > std::numeric_limits<size_t>::max()) {
        return detail::Unexpected(detail::StorageFailure(detail::StorageError::ByteCountOverflow));
    }
    return static_cast<size_t>(bytes);
}

size_t storageBytesForLayout(ScalarType type, const Layout& layout) {
    const auto result = detail::getStorageBytesForLayout(type, layout);
    if (!result) throw std::runtime_error(std::string(detail::message(result.error())));
    return *result;
}

Tensor::Tensor(ScalarType type, Shape shape)
    : Tensor(type, Layout::contiguousLastDimensionFastest(shape)) {}

Tensor::Tensor(ScalarType type, Layout layout)
    : m_type(type),
      m_layout(std::move(layout)),
      m_storage(allocateZeroInitializedStorage(storageBytesForLayout(m_type, m_layout))) {}

Tensor Tensor::allocateUninitialized(ScalarType type, Layout layout) {
    const size_t bytes = storageBytesForLayout(type, layout);
    if (scalarTypeInfo(type).isPacked())
        throw std::runtime_error(
            "Uninitialized Tensor allocation requires a byte-addressable scalar type.");
    return Tensor(type, std::move(layout), allocateUninitializedStorage(bytes));
}

Tensor Tensor::allocateUninitialized(ScalarType type, Shape shape) {
    return allocateUninitialized(type, Layout::contiguousLastDimensionFastest(shape));
}

Tensor Tensor::copyEncodedBackingStorage(ScalarType type, Layout layout,
                                         std::span<const std::byte> storage) {
    return Tensor(type, std::move(layout),
                  storageFromVector(std::vector<std::byte>(storage.begin(), storage.end())));
}

Tensor Tensor::takeOwnershipOfEncodedBackingStorage(ScalarType type, Layout layout,
                                                    std::vector<std::byte> storage) {
    return Tensor(type, std::move(layout), storageFromVector(std::move(storage)));
}

Tensor Tensor::shareExternalMutableBackingStorage(ScalarType type, Layout layout,
                                                  std::shared_ptr<void> lifetimeAnchor,
                                                  std::span<std::byte> storage) {
    return Tensor(type, std::move(layout), SharedStorage(std::move(lifetimeAnchor), storage));
}

Tensor Tensor::shareStorageWithLayout(Layout layout) const {
    return Tensor(m_type, std::move(layout), m_storage);
}

Tensor Tensor::deepCopy() const {
    return copyEncodedBackingStorage(m_type, m_layout, rawEncodedBackingStorage());
}

void Tensor::copyLogicalElementsToEncodedStorage(std::span<std::byte> destination) const {
    const size_t required = storageBytesForLayout(m_type, m_layout);
    if (destination.size() < required)
        throw std::runtime_error("Tensor copy destination storage is too small.");
    if (detail::byteRangesOverlap(rawEncodedBackingStorage(), destination)) {
        Tensor staged(m_type, m_layout);
        staged.copyLogicalElementsFrom(*this);
        staged.copyLogicalElementsToEncodedStorage(destination);
        return;
    }

    const uint16_t bits = scalarTypeInfo(m_type).storageBits;
    shape().forEachCoordinateLastDimensionFastest(
        IndexRange::all(shape().elementCount()), [&](size_t, std::span<const size_t> indices) {
            const uint64_t offset =
                detail::preparedBitOffset(m_type, detail::preparedElementOffset(layout(), indices));
            detail::preparedCopyBitRange(rawEncodedBackingStorage(), offset, destination, offset,
                                         bits);
        });
}

void Tensor::copySelectedElementsToEncodedStorage(std::span<std::byte> destination,
                                                  const IndexRange& indices,
                                                  const Permutation& order) const {
    copySelectedElementsToEncodedStorageImpl(destination, indices, order);
}

void Tensor::copySelectedElementsToEncodedStorage(std::span<std::byte> destination,
                                                  const std::set<size_t>& indices,
                                                  const Permutation& order) const {
    copySelectedElementsToEncodedStorageImpl(destination, indices, order);
}

Tensor Tensor::copySelectedElements(std::span<const size_t> linearIndices,
                                    const Permutation& indexOrder) const {
    Tensor result(m_type, Shape{linearIndices.size()});
    const uint16_t bits = scalarTypeInfo(m_type).storageBits;
    // The result layout has already validated that all offsets fit ptrdiff_t.
    size_t destinationIndex = 0;
    shape().forEachCoordinate(linearIndices, indexOrder, [&](std::span<const size_t> indices) {
        detail::preparedCopyBitRange(
            rawEncodedBackingStorage(),
            detail::preparedBitOffset(m_type, detail::preparedElementOffset(layout(), indices)),
            result.rawEncodedBackingStorage(),
            detail::preparedBitOffset(m_type, static_cast<ptrdiff_t>(destinationIndex)), bits);
        ++destinationIndex;
    });
    return result;
}

void Tensor::copyLogicalElementsFrom(const Tensor& source) const {
    if (m_type != source.m_type)
        throw std::runtime_error("Tensor copy requires matching scalar types.");
    if (shape() != source.shape())
        throw std::runtime_error("Tensor copy requires matching shapes.");
    const bool sameLayout = layout() == source.layout();
    if (sameLayout && rawEncodedBackingStorage().data() == source.rawEncodedBackingStorage().data())
        return;
    if (!sameLayout && !detail::hasProvablyDistinctElementOffsets(layout()))
        throw std::runtime_error(
            "Tensor copy cannot prove that the destination offsets are distinct.");
    if (detail::byteRangesOverlap(rawEncodedBackingStorage(), source.rawEncodedBackingStorage())) {
        Tensor staged(source.type(), source.layout());
        staged.copyLogicalElementsFrom(source);
        copyLogicalElementsFrom(staged);
        return;
    }
    detail::TensorConversion(source, *this, detail::operationStoreOptions(m_type)).copyAll();
}

Tensor::SharedStorage::SharedStorage(std::shared_ptr<void> lifetimeAnchor,
                                     std::span<std::byte> bytes)
    : lifetimeAnchor(std::move(lifetimeAnchor)), bytes(bytes) {
    if (!this->bytes.empty() && this->lifetimeAnchor.use_count() == 0)
        throw std::runtime_error("Nonempty Tensor storage requires a lifetime anchor.");
}

Tensor::Tensor(ScalarType type, Layout layout, SharedStorage storage)
    : m_type(type), m_layout(std::move(layout)), m_storage(std::move(storage)) {
    validateStorage();
}

Tensor::SharedStorage Tensor::allocateZeroInitializedStorage(size_t bytes) {
    auto owner = std::make_shared<std::vector<std::byte>>(bytes);
    return SharedStorage(owner, std::span<std::byte>(*owner));
}

Tensor::SharedStorage Tensor::allocateUninitializedStorage(size_t bytes) {
    std::shared_ptr<void> owner(new std::byte[bytes], std::default_delete<std::byte[]>());
    return SharedStorage(owner, std::span<std::byte>(static_cast<std::byte*>(owner.get()), bytes));
}

Tensor::SharedStorage Tensor::storageFromVector(std::vector<std::byte> storage) {
    auto owner = std::make_shared<std::vector<std::byte>>(std::move(storage));
    return SharedStorage(owner, std::span<std::byte>(*owner));
}

void Tensor::validateStorage() {
    const size_t required = storageBytesForLayout(m_type, m_layout);
    if (m_storage.bytes.size() < required)
        throw std::runtime_error("Tensor storage is too small for its layout.");
}
}  // namespace roc::hostnumerics
