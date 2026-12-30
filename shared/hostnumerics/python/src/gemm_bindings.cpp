// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <optional>

#include <roc/hostnumerics/gemm.hpp>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace roc::hostnumerics::python_bindings {
void registerGemmBindings(nb::module_& module) {
    nb::enum_<MathMode>(module, "MathMode")
        .value("Default", MathMode::Default)
        .value("XFloat32", MathMode::XFloat32);

    nb::enum_<AccumulationRounding>(module, "AccumulationRounding")
        .value("TypeDefault", AccumulationRounding::TypeDefault)
        .value("FullPrecision", AccumulationRounding::FullPrecision)
        .value("AfterProductAndSum", AccumulationRounding::AfterProductAndSum);

    nb::enum_<GemmBackend>(module, "GemmBackend")
        .value("Automatic", GemmBackend::Automatic)
        .value("Blocked", GemmBackend::Blocked);

    nb::class_<MatmulOptions>(module, "_MatmulOptions")
        .def(nb::init<ScalarType>(), "accumulator_type"_a)
        .def_rw("accumulator_type", &MatmulOptions::accumulatorType)
        .def_rw("accumulation_rounding", &MatmulOptions::accumulationRounding)
        .def_rw("math_mode", &MatmulOptions::mathMode)
        .def_rw("compute_type_a", &MatmulOptions::computeTypeA)
        .def_rw("compute_type_b", &MatmulOptions::computeTypeB)
        .def_rw("pre_quantization_scales_a", &MatmulOptions::preQuantizationScalesA)
        .def_rw("pre_quantization_scales_b", &MatmulOptions::preQuantizationScalesB)
        .def_rw("conjugate_a", &MatmulOptions::conjugateA)
        .def_rw("conjugate_b", &MatmulOptions::conjugateB);

    module.def("_matmul",
               nb::overload_cast<const Tensor&, const Tensor&, ScalarType, const MatmulOptions&,
                                 std::optional<Layout>, GemmBackend>(&matmul),
               "a"_a, "b"_a, "output_type"_a, "options"_a, "output_layout"_a, "backend"_a);
    module.def("_matmul_into", &matmulInto, "a"_a, "b"_a, "output"_a, "options"_a, "backend"_a);
}
}  // namespace roc::hostnumerics::python_bindings
