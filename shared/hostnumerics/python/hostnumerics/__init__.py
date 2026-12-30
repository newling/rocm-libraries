# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from . import _hostnumerics as _native
from ._hostnumerics import (
    AccumulationRounding,
    GemmBackend,
    MathMode,
    E8M0Underflow,
    FloatingOverflow,
    FloatingRounding,
    FloatingSourcePrecision,
    IntegerOverflow,
    IntegerRounding,
    IndexRange,
    prime_index_range,
    Layout,
    Permutation,
    dequantize_blocks,
    MxTensor,
    encode_two_of_four_metadata,
    ScalarCategory,
    ScalarType,
    ScalarTypeInfo,
    Shape,
    ScalarConversionOptions,
    Tensor,
    scalar_type_info,
    max,
    mean,
    sum,
)
from ._hostnumerics import __version__ as __version__
from ._numpy import (
    copy_from_numpy,
    copy_from_numpy_converted,
    decode_to_numpy,
    default_decoded_dtype,
)


def _as_default_vector_broadcast(scale, axis):
    return scale.expand_dims(axis) if len(scale.shape) == 1 else scale


def _pre_quantization_scales(scales, default_axis):
    scales = [] if scales is None else list(scales)
    return [_as_default_vector_broadcast(scale, default_axis) for scale in scales]


def _matmul_options(
    accumulator_type,
    compute_type_a,
    compute_type_b,
    math_mode,
    pre_quantization_scales_a,
    pre_quantization_scales_b,
    accumulation_rounding,
    conjugate_a,
    conjugate_b,
):
    options = _native._MatmulOptions(accumulator_type)
    options.accumulation_rounding = accumulation_rounding
    options.math_mode = math_mode
    options.compute_type_a = compute_type_a
    options.compute_type_b = compute_type_b
    options.pre_quantization_scales_a = _pre_quantization_scales(
        pre_quantization_scales_a, 1
    )
    options.pre_quantization_scales_b = _pre_quantization_scales(
        pre_quantization_scales_b, 0
    )
    options.conjugate_a = conjugate_a
    options.conjugate_b = conjugate_b
    return options


def matmul(
    a,
    b,
    output_type,
    accumulator_type,
    *,
    backend,
    compute_type_a=None,
    compute_type_b=None,
    math_mode=_native.MathMode.Default,
    pre_quantization_scales_a=None,
    pre_quantization_scales_b=None,
    accumulation_rounding=_native.AccumulationRounding.TypeDefault,
    conjugate_a=False,
    conjugate_b=False,
    output_layout=None,
):
    """Return the matrix product of two rank-two tensors.

    The default output layout is compact with the last dimension fastest.
    By default the operands retain their input types and the accumulator
    type determines rounding. Apply factors in order before rounding each
    operand to its compute type. A vector scales rows of a or columns of b.
    """

    options = _matmul_options(
        accumulator_type,
        compute_type_a,
        compute_type_b,
        math_mode,
        pre_quantization_scales_a,
        pre_quantization_scales_b,
        accumulation_rounding,
        conjugate_a,
        conjugate_b,
    )
    return _native._matmul(a, b, output_type, options, output_layout, backend)


def matmul_into(
    a,
    b,
    output,
    accumulator_type,
    *,
    backend,
    compute_type_a=None,
    compute_type_b=None,
    math_mode=_native.MathMode.Default,
    pre_quantization_scales_a=None,
    pre_quantization_scales_b=None,
    accumulation_rounding=_native.AccumulationRounding.TypeDefault,
    conjugate_a=False,
    conjugate_b=False,
):
    """Write the matrix product of two rank-two tensors into output.

    The output must have distinct element offsets and separate storage
    from the inputs and their scales. Padding is preserved.
    """

    options = _matmul_options(
        accumulator_type,
        compute_type_a,
        compute_type_b,
        math_mode,
        pre_quantization_scales_a,
        pre_quantization_scales_b,
        accumulation_rounding,
        conjugate_a,
        conjugate_b,
    )
    return _native._matmul_into(a, b, output, options, backend)


__all__ = [
    "__version__",
    "dequantize_blocks",
    "AccumulationRounding",
    "GemmBackend",
    "MathMode",
    "matmul",
    "matmul_into",
    "ScalarCategory",
    "ScalarType",
    "ScalarTypeInfo",
    "scalar_type_info",
    "max",
    "mean",
    "sum",
    "Permutation",
    "Shape",
    "IndexRange",
    "prime_index_range",
    "Layout",
    "IntegerRounding",
    "IntegerOverflow",
    "FloatingRounding",
    "FloatingSourcePrecision",
    "FloatingOverflow",
    "E8M0Underflow",
    "ScalarConversionOptions",
    "Tensor",
    "MxTensor",
    "encode_two_of_four_metadata",
    "default_decoded_dtype",
    "copy_from_numpy",
    "copy_from_numpy_converted",
    "decode_to_numpy",
]
