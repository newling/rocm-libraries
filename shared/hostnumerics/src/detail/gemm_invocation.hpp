// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <utility>

#include <roc/hostnumerics/gemm.hpp>

namespace roc::hostnumerics::detail {
struct GemmSupportInfo {
    bool supported = false;
    std::string reason;

    explicit operator bool() const {
        return supported;
    }
};

struct GemmInvocation : MatmulOptions {
    GemmInvocation(Tensor aTensor, Tensor bTensor, Tensor dTensor, const MatmulOptions& options)
        : MatmulOptions(options),
          a(std::move(aTensor)),
          b(std::move(bTensor)),
          d(std::move(dTensor)) {}

    Tensor a;
    Tensor b;
    Tensor d;
};

GemmSupportInfo queryGemmSupport(const GemmInvocation& invocation, GemmBackend backend);
void executeGemm(const GemmInvocation& invocation, GemmBackend backend);
}  // namespace roc::hostnumerics::detail
