# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import unittest

import numpy as np

import hostnumerics as hv

# Conversions in these tests truncate and wrap integers, as a C++ cast does.
CAST = hv.ScalarConversionOptions(
    hv.IntegerRounding.TowardZero, hv.IntegerOverflow.ModuloWrap
)


def quantize_bfloat16(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    least_significant_bit = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + least_significant_bit
    quantized = (rounded & np.uint32(0xFFFF0000)).view(np.float32)
    return quantized[()] if quantized.ndim == 0 else quantized


def wrap_int32(value):
    unsigned = int(value) & 0xFFFFFFFF
    return unsigned if unsigned < 0x80000000 else unsigned - 0x100000000


def stepwise_gemm(left, right, accumulator_type):
    """Round every product and sum in an independently implemented accumulator."""

    if accumulator_type == hv.ScalarType.Float16:

        def quantize(value):
            return value.astype(np.float16).astype(np.float32)

    elif accumulator_type == hv.ScalarType.BFloat16:
        quantize = quantize_bfloat16
    else:
        raise ValueError("stepwise_gemm requires a reduced-precision accumulator")

    result = np.zeros((left.shape[0], right.shape[1]), dtype=np.float32)
    for reduction in range(left.shape[1]):
        products = left[:, reduction, None] * right[reduction, :]
        result = quantize(result + quantize(products))
    return result


def modular_values(rows, columns, row_factor, column_factor, modulus, center, divisor):
    return (
        (
            np.arange(rows)[:, None] * row_factor
            + np.arange(columns)[None, :] * column_factor
        )
        % modulus
        - center
    ).astype(np.float32) / np.float32(divisor)


class MatmulTests(unittest.TestCase):
    def test_empty_output_and_zero_reduction(self):
        for m, n, k in ((0, 4, 3), (2, 0, 3), (2, 4, 0)):
            with self.subTest(m=m, n=n, k=k):
                dtype = hv.ScalarType.Float32
                result = hv.matmul(
                    hv.Tensor(dtype, hv.Shape([m, k])),
                    hv.Tensor(dtype, hv.Shape([k, n])),
                    dtype,
                    dtype,
                    backend=hv.GemmBackend.Automatic,
                )
                np.testing.assert_array_equal(
                    hv.decode_to_numpy(result), np.zeros((m, n), dtype=np.float32)
                )

    def test_broadcast_input_and_reversed_output_with_padding(self):
        left = np.broadcast_to(np.array([[1], [-2], [3]], dtype=np.float64), (3, 3))
        right = np.arange(6, dtype=np.float64).reshape(3, 2)[::-1]
        layout = hv.Layout(hv.Shape([3, 2]), [-1, 5], 3)
        guard = np.full(10, -99.0, dtype=np.float64)
        output = hv.Tensor.from_storage(hv.ScalarType.Float64, layout, guard)
        result = hv.matmul_into(
            hv.copy_from_numpy(left, layout="preserve"),
            hv.copy_from_numpy(right, layout="preserve"),
            output,
            hv.ScalarType.Float64,
            backend=hv.GemmBackend.Blocked,
        )
        self.assertIsNone(result)
        expected = left @ right
        guard[3:0:-1] = expected[:, 0]
        guard[8:5:-1] = expected[:, 1]
        self.assertEqual(output.storage, guard.tobytes())

    def test_parallel_tiles_match_exact_products(self):
        left = np.arange(129 * 131, dtype=np.int32).reshape(129, 131) % 13 - 6
        right = np.arange(131 * 127, dtype=np.int32).reshape(131, 127) % 17 - 8
        for dtype in (hv.ScalarType.Int32, hv.ScalarType.Float32):
            with self.subTest(dtype=dtype):
                product = hv.matmul(
                    hv.copy_from_numpy(left, layout="compact"),
                    hv.copy_from_numpy(right, layout="compact"),
                    dtype,
                    dtype,
                    backend=hv.GemmBackend.Automatic,
                )
                np.testing.assert_array_equal(hv.decode_to_numpy(product), left @ right)

    def test_nonfinite_integer_inputs_and_results(self):
        real = hv.ScalarType.Float32
        integer = hv.ScalarType.Int32
        one = hv.Tensor.from_values(real, [1, 1], [1], CAST)
        for value in (np.nan, np.inf, -np.inf):
            operand = hv.Tensor.from_values(real, [1, 1], [value], CAST)
            # Integer accumulation converts on input. Floating accumulation
            # defers the conversion until the result is stored.
            for accumulator in (integer, real):
                with self.subTest(value=value, accumulator=accumulator):
                    with self.assertRaisesRegex(RuntimeError, "NaN|infinity"):
                        hv.matmul(
                            operand,
                            one,
                            integer,
                            accumulator,
                            backend=hv.GemmBackend.Blocked,
                        )

    def test_int32_accumulation_checks_the_rounded_operand(self):
        integer = hv.ScalarType.Int32
        one = hv.Tensor.from_values(integer, [1, 1], [1], CAST)

        def product(value):
            return hv.matmul(
                hv.Tensor.from_values(integer, [1, 1], [value], CAST),
                one,
                integer,
                integer,
                compute_type_a=hv.ScalarType.Float16,
                backend=hv.GemmBackend.Blocked,
            )

        self.assertEqual(product(65505).values, [65504])
        with self.assertRaisesRegex(RuntimeError, "infinity"):
            product(65520)

    def test_integer_overflow_and_affine_output(self):
        left = np.asarray(
            [
                [2_147_483_647, -2_147_483_648, 123_456_789],
                [-2_000_000_000, 2_000_000_000, -17],
            ],
            dtype=np.int32,
        )
        right = np.asarray([[-3, 5], [7, -11], [12_345, -54_321]], dtype=np.int32)
        product = hv.matmul(
            hv.copy_from_numpy(left, layout="compact"),
            hv.copy_from_numpy(right, layout="compact"),
            hv.ScalarType.Int32,
            hv.ScalarType.Int32,
            backend=hv.GemmBackend.Blocked,
            output_layout=hv.Layout(hv.Shape([2, 2]), [7, 2], 1),
        )
        exact = left.astype(object) @ right.astype(object)
        expected = np.zeros(11, np.int32)
        expected[[1, 3, 8, 10]] = [wrap_int32(x) for x in exact.flat]
        self.assertEqual(product.storage, expected.tobytes())

    def test_packed_nibbles_share_bytes_with_padding(self):
        dtype = hv.ScalarType.Int4
        a = hv.Tensor.from_values(dtype, [1, 1], [3], CAST)
        b = hv.Tensor.from_values(dtype, [1, 3], [-5, 2, 4], CAST)
        output = hv.Tensor.from_storage(
            dtype, hv.Layout(hv.Shape([1, 3]), [6, 2], 1), bytes([0x55] * 3)
        )
        hv.matmul_into(
            a, b, output, hv.ScalarType.Int32, backend=hv.GemmBackend.Blocked
        )
        # The high nibbles hold the saturated values -8, 6 and 7.
        self.assertEqual(output.storage, bytes([0x85, 0x65, 0x75]))

    def test_conjugation_precedes_complex_scaling(self):
        a = np.array([[1 + 2j, 3 - 4j], [-1j, -2]], dtype=np.complex64)
        b = np.array([[1 - 1j, 3], [-1 + 1j, 4]], dtype=np.complex64)
        scales = np.array([2 + 1j, -1j], dtype=np.complex64)
        for conjugate_a, conjugate_b in ((True, False), (False, True), (True, True)):
            with self.subTest(conjugate_a=conjugate_a, conjugate_b=conjugate_b):
                result = hv.matmul(
                    hv.copy_from_numpy(a, layout="compact"),
                    hv.copy_from_numpy(b, layout="compact"),
                    hv.ScalarType.ComplexFloat32,
                    hv.ScalarType.ComplexFloat32,
                    backend=hv.GemmBackend.Blocked,
                    conjugate_a=conjugate_a,
                    conjugate_b=conjugate_b,
                    pre_quantization_scales_a=[
                        hv.copy_from_numpy(scales, layout="compact")
                    ],
                )
                x = (a.conj() if conjugate_a else a) * scales[:, None]
                y = b.conj() if conjugate_b else b
                np.testing.assert_array_equal(hv.decode_to_numpy(result), x @ y)

    def test_complex_scale_requires_complex_compute_type(self):
        real = hv.ScalarType.Float64
        cplx = hv.ScalarType.ComplexFloat64
        operand = hv.Tensor.from_values(real, [1, 1], [2.0], CAST)
        scale = hv.Tensor.from_values(cplx, [1], [3 + 4j], CAST)
        for side in ("a", "b"):
            with self.subTest(side=side):
                output = hv.Tensor.from_values(cplx, [1, 1], [-99j], CAST)

                def run(compute):
                    hv.matmul_into(
                        operand,
                        operand,
                        output,
                        cplx,
                        backend=hv.GemmBackend.Blocked,
                        **{
                            f"compute_type_{side}": compute,
                            f"pre_quantization_scales_{side}": [scale],
                        },
                    )

                with self.assertRaisesRegex(RuntimeError, "complex"):
                    run(real)
                self.assertEqual(output.values, [-99j])
                run(cplx)
                self.assertEqual(output.values, [12 + 16j])

    def test_real_scaling_stays_real_in_a_complex_product(self):
        real = hv.ScalarType.Float64
        cplx = hv.ScalarType.ComplexFloat64
        a = hv.Tensor.from_values(real, [1, 1], [float("inf")], CAST)
        b = hv.Tensor.from_values(cplx, [1, 1], [1 + 1j], CAST)
        scale = hv.Tensor.from_values(real, [], [2.0], CAST)

        result = hv.matmul(
            a,
            b,
            cplx,
            cplx,
            backend=hv.GemmBackend.Blocked,
            compute_type_a=real,
            pre_quantization_scales_a=[scale],
        )
        self.assertEqual(result.values, [complex(float("inf"), float("inf"))])

    def test_stepwise_rounding_across_full_tiles_and_tails(self):
        left = modular_values(65, 67, 3, 5, 13, 6, 7)[::-1, :]
        a = hv.copy_from_numpy(left, layout="preserve")
        for columns in (33, 37):
            right = modular_values(67, columns, 5, 2, 17, 8, 11)[:, ::-1]
            b = hv.copy_from_numpy(right, layout="preserve")
            for accumulator in (hv.ScalarType.Float16, hv.ScalarType.BFloat16):
                with self.subTest(columns=columns, accumulator=accumulator):
                    result = hv.matmul(
                        a,
                        b,
                        hv.ScalarType.Float32,
                        accumulator,
                        backend=hv.GemmBackend.Blocked,
                    )
                    np.testing.assert_array_equal(
                        hv.decode_to_numpy(result),
                        stepwise_gemm(left, right, accumulator),
                    )

    def test_full_precision_defers_rounding(self):
        a = np.full((1, 16), np.float32(0.1), dtype=np.float32)
        b = a.T
        accumulator = hv.ScalarType.BFloat16
        rounded = stepwise_gemm(a, b, accumulator)
        full = np.zeros((1, 1), dtype=np.float32)
        for i in range(16):
            full += a[:, i] * b[i, :]
        self.assertFalse(np.array_equal(rounded, full))
        for policy, expected in (
            (hv.AccumulationRounding.FullPrecision, full),
            (hv.AccumulationRounding.AfterProductAndSum, rounded),
        ):
            product = hv.matmul(
                hv.copy_from_numpy(a, layout="compact"),
                hv.copy_from_numpy(b, layout="compact"),
                hv.ScalarType.Float32,
                accumulator,
                accumulation_rounding=policy,
                backend=hv.GemmBackend.Automatic,
            )
            np.testing.assert_array_equal(hv.decode_to_numpy(product), expected)

    def test_xfloat32_truncates_operand_mantissas(self):
        a = np.asarray([[1.234567, -2.345678]], dtype=np.float32)
        b = np.asarray([[3.456789], [4.567891]], dtype=np.float32)
        observed = hv.matmul(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            math_mode=hv.MathMode.XFloat32,
            backend=hv.GemmBackend.Automatic,
        )

        def xfloat32(values):
            bits = values.view(np.uint32).copy()
            bits &= np.uint32(0xFFFFE000)
            return bits.view(np.float32)

        expected = xfloat32(a) @ xfloat32(b)
        np.testing.assert_array_equal(hv.decode_to_numpy(observed), expected)

    def test_compute_input_quantization_matches_numpy(self):
        a = np.asarray(
            [[1.001, -2.003, 0.3333], [4.007, -0.499, 2.999]],
            dtype=np.float32,
        )
        b = np.asarray(
            [[0.999, -1.001], [2.005, 0.249], [-3.003, 4.004]],
            dtype=np.float32,
        )
        scale_a_row = np.asarray([1.25, 0.75], dtype=np.float32)
        scale_a_reduction = np.asarray([0.5, 1.5, 2.0], dtype=np.float32)
        scale_b_reduction = np.asarray([1.0, 0.75, 1.25], dtype=np.float32)
        scale_b_column = np.asarray([2.0, 0.5], dtype=np.float32)

        scaled_a = np.float32(
            np.float32(a * scale_a_row[:, None]) * scale_a_reduction[None, :]
        )
        scaled_b = np.float32(
            np.float32(b * scale_b_reduction[:, None]) * scale_b_column[None, :]
        )
        quantized_a = scaled_a.astype(np.float16).astype(np.float32)
        quantized_b = quantize_bfloat16(scaled_b)
        expected = quantized_a @ quantized_b
        self.assertFalse(np.array_equal(expected, scaled_a @ scaled_b))

        arguments = dict(
            compute_type_a=hv.ScalarType.Float16,
            compute_type_b=hv.ScalarType.BFloat16,
            pre_quantization_scales_a=[
                hv.copy_from_numpy(scale_a_row, layout="compact"),
                hv.copy_from_numpy(scale_a_reduction[None, :], layout="compact"),
            ],
            pre_quantization_scales_b=[
                hv.copy_from_numpy(scale_b_reduction[:, None], layout="compact"),
                hv.copy_from_numpy(scale_b_column, layout="compact"),
            ],
        )
        observed = hv.matmul(
            hv.copy_from_numpy(a, layout="compact"),
            hv.copy_from_numpy(b, layout="compact"),
            hv.ScalarType.Float32,
            hv.ScalarType.Float32,
            backend=hv.GemmBackend.Blocked,
            **arguments,
        )
        np.testing.assert_array_equal(hv.decode_to_numpy(observed), expected)

    def test_incompatible_options_and_shapes_rejected_before_writing(self):
        fp32 = hv.ScalarType.Float32
        a = hv.Tensor.from_values(fp32, [2, 2], [1, 2, 3, 4], CAST)
        output = a.clone()
        for options in (
            {"compute_type_b": hv.ScalarType.Boolean},
            {"compute_type_a": hv.ScalarType.ComplexFloat32},
            {"pre_quantization_scales_a": [hv.Tensor(fp32, hv.Shape([3]))]},
            {"accumulation_rounding": hv.AccumulationRounding.AfterProductAndSum},
        ):
            with self.subTest(options=options), self.assertRaises(RuntimeError):
                hv.matmul_into(
                    a, a, output, fp32, backend=hv.GemmBackend.Blocked, **options
                )
            self.assertEqual(output.storage, a.storage)
        for layout in (
            hv.Layout(hv.Shape([2, 2]), [1, 1], 0),
            hv.Layout(hv.Shape([2, 1]), [1, 1], 0),
        ):
            with self.subTest(layout=layout), self.assertRaises(RuntimeError):
                hv.matmul(
                    a,
                    a,
                    fp32,
                    fp32,
                    output_layout=layout,
                    backend=hv.GemmBackend.Blocked,
                )
        for shape in ([1], [3, 2]):
            with self.subTest(shape=shape), self.assertRaises(RuntimeError):
                hv.matmul(
                    a,
                    hv.Tensor(fp32, hv.Shape(shape)),
                    fp32,
                    fp32,
                    backend=hv.GemmBackend.Blocked,
                )
