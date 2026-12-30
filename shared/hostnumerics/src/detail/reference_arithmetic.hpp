// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <complex>

#include <roc/hostnumerics/scalar_storage.hpp>

namespace roc::hostnumerics::detail {
template <typename T>
T conjugateIfNeeded(const T& value, bool conjugate) {
    if constexpr (isComplexScalar<T>)
        return conjugate ? std::conj(value) : value;
    else
        return value;
}
}  // namespace roc::hostnumerics::detail
