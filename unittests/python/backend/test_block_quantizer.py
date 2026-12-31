# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

import unittest
from importlib import import_module

import numpy as np

import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.ext_test_case import import_or_skip
from onnx_light.onnx import TensorProto
from onnx_light.onnx.inliner import inline_local_functions
from onnx_light.onnx_core.graph_builder import GraphBuilder
from onnx_light.onnx_core.optimization import RewritingProto, apply_rewritings_to_model
from onnx_light.onnx_core.shape_inference import infer_shapes_model

runtime = import_or_skip("onnx_light.onnx_py._onnxpykernels", "runtime")
ReferenceEvaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")
quantization = import_module("onnx_light.onnx_core.quantization")


class TestBlockQuantizer(unittest.TestCase):
    def _quantize_portable(self, w, element_type, block_size, method, importance=None, **options):
        # quantize_weight(portable=True) keeps local functions, and built-in kernels take
        # precedence over them, so inline the bodies to exercise the standard ONNX path.
        model = quantization.make_block_quantizer_model(
            element_type,
            block_size,
            method,
            weight_type=oh.np_dtype_to_tensor_dtype(w.dtype),
            importance_type=(
                None if importance is None else oh.np_dtype_to_tensor_dtype(importance.dtype)
            ),
            portable=True,
            **options,
        )
        model = inline_local_functions(model)
        self.assertFalse(any(node.domain == "ai.rt" for node in model.graph.node))
        feeds = {"W": w} if importance is None else {"W": w, "importance": importance}
        values = ReferenceEvaluator(model).run(None, feeds)
        return tuple(
            onh.from_array(value, name=info.name)
            for value, info in zip(values, model.graph.output)
        )

    def test_portable_fp4_keeps_finite_scale_for_subnormal_double_weights(self):
        w = np.zeros((1, 16), dtype=np.float64)
        method = quantization.BlockQuantizationScaleMethod
        for value, search in (
            (1e-320, method.LEAST_SQUARES),
            (np.nextafter(0.0, 1.0), method.ABSMAX),
        ):
            with self.subTest(value=value, search=search):
                w[0, 0] = value
                q, s = self._quantize_portable(
                    w, TensorProto.FLOAT4E2M1, 16, search, scale_type=TensorProto.FLOAT16
                )
                np.testing.assert_array_equal(onh.to_array(s), np.array([[2.0**-24]], np.float16))
                self.assertEqual(q.raw_data, bytes(8))

    def test_fp4_least_squares_uses_the_exported_codes_at_a_rounding_tie(self):
        w = np.zeros((1, 16), dtype=np.float64)
        w[0, :2] = [6, 0.25000001]
        method = quantization.BlockQuantizationScaleMethod.LEAST_SQUARES
        for portable in (False, True):
            with self.subTest(portable=portable):
                if portable:
                    q, s = self._quantize_portable(w, TensorProto.FLOAT4E2M1, 16, method)
                else:
                    q, s = quantization.quantize_weight(w, TensorProto.FLOAT4E2M1, 16, method)
                np.testing.assert_array_equal(onh.to_array(s), np.array([[1]], np.float32))
                self.assertEqual(q.raw_data, b"\x07" + bytes(7))

    def test_mxfp4_search_ignores_zero_importance_outliers(self):
        w = np.zeros((1, 32), dtype=np.float64)
        w[0, :2] = [1e200, 1]
        importance = np.zeros((1, 32), dtype=np.float64)
        importance[0, 1] = 1
        method = quantization.BlockQuantizationScaleMethod.ABSMAX
        options = dict(scale_type=TensorProto.FLOAT8E8M0, importance=importance)
        for portable in (False, True):
            with self.subTest(portable=portable):
                quantize = self._quantize_portable if portable else quantization.quantize_weight
                q, s = quantize(w, TensorProto.FLOAT4E2M1, 32, method, **options)
                # Scale 0.25 reconstructs the only important value exactly as code 4.
                self.assertEqual(s.raw_data, b"\x7d")
                self.assertEqual(q.raw_data, b"\x67" + bytes(15))

    def test_double_weights_pack_exact_quotient_at_a_rounding_tie(self):
        # In DOUBLE, -0.35000000521540636 / 0.1f + 8 rounds to the tie 4.5, but the
        # exact quotient lies just above it and must round to code 5.
        w = np.zeros((1, 16), dtype=np.float64)
        w[0, :2] = [-0.35000000521540636, 0.7000000104308128]
        method = quantization.BlockQuantizationScaleMethod.ABSMAX
        native = quantization.quantize_weight(w, TensorProto.INT4, 16, method)
        b, s = self._quantize_portable(w, TensorProto.INT4, 16, method)
        for weights, scales in ((native.weights, native.scales), (b, s)):
            np.testing.assert_array_equal(onh.to_array(scales), np.array([[0.1]], np.float32))
            self.assertEqual(weights.raw_data[:1], b"\xf5")

    def test_graph_builder_accepts_single_output_for_symmetric_operators(self):
        model = quantization.make_block_quantizer_model(TensorProto.INT2, 16)
        input_shape = model.graph.input[0].type.tensor_type.shape
        input_shape.dim[0].dim_value = 2
        input_shape.dim[1].dim_value = 17
        rebuilt = GraphBuilder(model).to_onnx()
        self.assertEqual([[*node.output] for node in rebuilt.graph.node], [["scales"], ["B"]])

    def test_shape_inference_recovers_partial_block_geometry(self):
        model = quantization.make_block_quantizer_model(TensorProto.INT2, 16, symmetric=False)
        input_shape = model.graph.input[0].type.tensor_type.shape
        input_shape.dim[0].dim_value = 2
        input_shape.dim[1].dim_value = 35
        for output in model.graph.output:
            output.type.Clear()
        infer_shapes_model(model)
        self.assertEqual(
            [
                (
                    output.type.tensor_type.elem_type,
                    tuple(d.dim_value for d in output.type.tensor_type.shape.dim),
                )
                for output in model.graph.output
            ],
            [
                (TensorProto.UINT8, (2, 3, 4)),
                (TensorProto.FLOAT, (2, 3)),
                (TensorProto.UINT8, (2, 1)),
            ],
        )

    def test_matmul_nbits_matches_existing_profiles(self):
        w = (np.arange(66, dtype=np.float32).reshape(2, 33) - 25.0) / 9
        w[0, :16] = 0
        for element_type, profile in (
            (TensorProto.INT2, quantization.QuantizationFormat.ORT_MATMULNBITS_INT2),
            (TensorProto.INT4, quantization.QuantizationFormat.ORT_MATMULNBITS_INT4),
            (TensorProto.INT8, quantization.QuantizationFormat.ORT_MATMULNBITS_INT8),
        ):
            for symmetric in (True, False):
                with self.subTest(element_type=element_type, symmetric=symmetric):
                    result = quantization.quantize_weight(
                        w, element_type, 16, symmetric=symmetric
                    )
                    self.assertIsInstance(result, quantization.MatMulNBitsInputs)
                    self.assertEqual((result.k, result.n, result.block_size), (33, 2, 16))
                    scales = onh.to_array(result.scales)
                    self.assertEqual(scales[0, 0], 1)
                    plan = quantization.make_matmul_nbits_plan(profile, 33, 2, 16)
                    midpoint = 1 << (result.bits - 1)
                    packed = None if symmetric else onh.to_array(result.zero_points)
                    stride = 8 // result.bits
                    run = plan.run(0)
                    for row, col in np.ndindex(scales.shape):
                        zero = midpoint
                        if packed is not None:
                            zero = (
                                int(packed[row, col // stride]) >> (result.bits * (col % stride))
                            ) & ((1 << result.bits) - 1)
                        i = row * scales.shape[1] + col
                        block = run.block(i)
                        block.scale = float(scales[row, col])
                        block.zero_point = zero
                        run.set_block(i, block)
                    plan.set_run(0, run)
                    expected = quantization.export_matmul_nbits_inputs(
                        quantization.quantize_tensor_proto(onh.from_array(w.T), plan)
                    )
                    self.assertEqual(result.weights.raw_data, expected.weights.raw_data)
                    self.assertEqual(result.scales.raw_data, expected.scales.raw_data)
                    if symmetric:
                        self.assertIsNone(result.zero_points)
                    else:
                        self.assertEqual(
                            result.zero_points.raw_data, expected.zero_points.raw_data
                        )

    def test_kernel_replacement_and_symbolic_dimensions(self):
        model = quantization.make_block_quantizer_model(
            TensorProto.INT4, 16, quantization.BlockQuantizationScaleMethod.EXACT
        )
        ev = ReferenceEvaluator(model)

        def scales(node, weight):
            block = oh.get_attribute_value(
                next(a for a in node.attribute if a.name == "block_size")
            )
            n, k = weight.shape
            return np.full((n, (k + block - 1) // block), 2, dtype=np.float32)

        ev.register_custom_kernel("ai.rt", "BlockQuantizationScales", scales)
        for shape in ((1, 16), (2, 17)):
            w = np.full(shape, 2, dtype=np.float32)
            b, s = ev.run(None, {"W": w})
            np.testing.assert_array_equal(s, 2)
            np.testing.assert_array_equal(b[:, 0], 0x99)
            if shape[1] > 16:
                np.testing.assert_array_equal(b[:, 1, 0], 9)
                np.testing.assert_array_equal(b[:, 1, 1:], 0)
        with self.assertRaisesRegex(TypeError, "BlockQuantizationScaleMethod"):
            quantization.make_block_quantizer_model(TensorProto.INT4, 16, 0)

    def test_native_and_standard_function_layouts(self):
        w = np.linspace(-9, 8, 70, dtype=np.float32).reshape(2, 35)
        for typ, block_size, scale_type, global_scale, symmetric in (
            (TensorProto.UINT4, 16, TensorProto.FLOAT, False, False),
            (TensorProto.FLOAT8E4M3FN, 32, TensorProto.FLOAT8E8M0, False, True),
            (TensorProto.FLOAT4E2M1, 32, TensorProto.FLOAT8E8M0, False, True),
            (TensorProto.FLOAT4E2M1, 16, TensorProto.FLOAT8E4M3FN, True, True),
        ):
            with self.subTest(typ=typ, scale_type=scale_type):
                options = dict(
                    scale_type=scale_type, global_scale=global_scale, symmetric=symmetric
                )
                native = quantization.make_block_quantizer_model(typ, block_size, **options)
                portable = quantization.make_block_quantizer_model(
                    typ, block_size, portable=True, **options
                )
                portable = inline_local_functions(portable)
                self.assertFalse(any(node.domain == "ai.rt" for node in portable.graph.node))
                expected = ReferenceEvaluator(native).run(None, {"W": w})
                actual = ReferenceEvaluator(portable).run(None, {"W": w})
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)

    def test_float_layouts_match_existing_codecs_at_fixed_scales(self):
        def tensor(array):
            return runtime.tensor_from_numpy(
                TensorProto.FLOAT, list(array.shape), array.view(np.uint8).reshape(-1)
            )

        levels = np.array(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32
        )
        w = np.tile(levels, 2).reshape(1, 32)
        q, s = quantization.quantize_weight(
            w, TensorProto.FLOAT4E2M1, 32, scale_type=TensorProto.FLOAT8E8M0
        )
        expected = quantization.export_mxfp4_weights(
            quantization.quantize_mxfp4_weights(tensor(w))
        )
        self.assertEqual(q.raw_data, expected.weight_packed.raw_data())
        self.assertEqual(s.raw_data, expected.weight_scale.raw_data())

        w = np.tile(np.array([0, -0.0, 0.5, -1, 16, -24, 256, -256], np.float32), 4).reshape(
            1, 32
        )
        q, s = quantization.quantize_weight(
            w, TensorProto.FLOAT8E4M3FN, 32, scale_type=TensorProto.FLOAT8E8M0
        )
        expected = quantization.export_mxfp8_weights(
            quantization.quantize_mxfp8_weights(tensor(w))
        )
        self.assertEqual(q.raw_data, expected.weight.raw_data())
        self.assertEqual(s.raw_data, expected.weight_scale.raw_data())

        boundary = np.zeros((1, 16), dtype=np.float32)
        boundary[0, :2] = [0.3, 0.0375]
        for w, first_byte in (((levels * 896).reshape(1, 16), 0x10), (boundary, 0x17)):
            for portable in (False, True):
                with self.subTest(first_byte=first_byte, portable=portable):
                    quantize = (
                        self._quantize_portable if portable else quantization.quantize_weight
                    )
                    q, s, g = quantize(
                        w,
                        TensorProto.FLOAT4E2M1,
                        16,
                        quantization.BlockQuantizationScaleMethod.ABSMAX,
                        scale_type=TensorProto.FLOAT8E4M3FN,
                        global_scale=True,
                    )
                    expected = quantization.export_nvfp4_weights(
                        quantization.quantize_nvfp4_weights(
                            tensor(w),
                            tensor(onh.to_array(s).astype(np.float32)),
                            1.0 / float(onh.to_array(g)),
                        )
                    )
                    self.assertEqual(q.raw_data[0], first_byte)
                    self.assertEqual(q.raw_data, expected.weight_packed.raw_data())
                    self.assertEqual(s.raw_data, expected.weight_scale.raw_data())

    def test_rewriting_materializes_packed_weights_without_scale_search(self):
        w = np.linspace(-3, 5, 64, dtype=np.float32).reshape(2, 32)
        quantizer = quantization.make_block_quantizer_model(TensorProto.INT4, 16, portable=True)
        packed, params = ReferenceEvaluator(quantizer).run(None, {"W": w})
        b, scales = onh.from_array(packed, name="B"), onh.from_array(params, name="scales")
        vi = oh.make_tensor_value_info
        x = vi("X", TensorProto.FLOAT, [1, 32])
        y = vi("Y", TensorProto.FLOAT, [1, 2])
        opset = oh.make_opsetid("", 24)
        base = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node("Transpose", ["W"], ["WT"]),
                    oh.make_node("MatMul", ["X", "WT"], ["Y"]),
                ],
                "base",
                [x],
                [y],
                [onh.from_array(w, name="W")],
            ),
            opset_imports=[opset],
        )

        def constant(name, values, dtype=np.int64):
            return oh.make_node(
                "Constant", [], [name], value=onh.from_array(np.array(values, dtype))
            )

        # Standard ONNX equivalent of symmetric INT4 MatMulNBits.
        inference = [
            constant("last_axis", [-1]),
            constant("powers", [1, 16]),
            constant("base", 16),
            constant("midpoint", 8.0, np.float32),
            constant("block_shape", [2, 2, 16]),
            constant("weight_shape", [2, 32]),
            oh.make_node("Cast", ["B"], ["bytes_i64"], to=TensorProto.INT64),
            oh.make_node("Unsqueeze", ["bytes_i64", "last_axis"], ["lanes"]),
            oh.make_node("Div", ["lanes", "powers"], ["shifted"]),
            oh.make_node("Mod", ["shifted", "base"], ["nibbles"]),
            oh.make_node("Reshape", ["nibbles", "block_shape"], ["codes"]),
            oh.make_node("Cast", ["codes"], ["codes_f32"], to=TensorProto.FLOAT),
            oh.make_node("Sub", ["codes_f32", "midpoint"], ["centered"]),
            oh.make_node("Unsqueeze", ["scales", "last_axis"], ["scales_3d"]),
            oh.make_node("Mul", ["centered", "scales_3d"], ["dq_blocks"]),
            oh.make_node("Reshape", ["dq_blocks", "weight_shape"], ["dq"]),
            oh.make_node("Transpose", ["dq"], ["WT"]),
            oh.make_node("MatMul", ["X", "WT"], ["Y"]),
        ]
        direct = oh.make_model(
            oh.make_graph(inference, "direct", [x], [y], [b, scales]), opset_imports=[opset]
        )
        plan = RewritingProto()
        plan.added_functions.append(
            oh.make_function(
                "local",
                "QuantW",
                ["W", "scales"],
                ["B"],
                list(quantizer.functions[1].node),
                [opset],
            )
        )
        plan.required_opset_imports.append(oh.make_opsetid("local", 1))
        edit = plan.rewrites.add()
        edit.matched_nodes.extend([0, 1])
        edit.removed_initializers.append(0)
        edit.added_initializers.append(scales)
        edit.added_initializer_positions.append(0)
        edit.initializer_calls.append(
            oh.make_node("QuantW", ["W", "scales"], ["B"], domain="local")
        )
        edit.computed_initializer_positions.append(1)
        edit.added_nodes.extend(inference)
        edit.added_nodes_positions.extend(range(len(inference)))
        captured = GraphBuilder(base).capture_rewritings(plan)
        result = apply_rewritings_to_model(base, captured)
        self.assertEqual({init.name for init in result.graph.initializer}, {"B", "scales"})
        self.assertEqual(
            next(init for init in result.graph.initializer if init.name == "B").raw_data,
            b.raw_data,
        )
        feeds = {"X": np.ones((1, 32), dtype=np.float32)}
        np.testing.assert_array_equal(
            ReferenceEvaluator(result).run(None, feeds)[0],
            ReferenceEvaluator(direct).run(None, feeds)[0],
        )


if __name__ == "__main__":
    unittest.main()
