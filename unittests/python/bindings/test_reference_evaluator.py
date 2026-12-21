# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for :class:`onnx_light.onnx.reference.ReferenceEvaluator`.

The evaluator is a thin Python layer on top of the C++ kernels Python
API (``onnx_light.onnx_py._onnxpykernels.runtime``). These tests cover
the numpy ↔ runtime ``Tensor`` round-trip, the supported input shapes
(``ModelProto`` / ``GraphProto`` / ``FunctionProto`` / bytes / path)
and the ``run`` calling convention.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np


from onnx_light.ext_test_case import ExtTestCase, import_or_skip
import onnx_light.onnx as onnxl
import onnx_light.onnx.helper as oh
import onnx_light.onnx.inliner as oi
import onnx_light.onnx.numpy_helper as onh
from onnx_light.onnx_lib import TensorProto, helper, parser
from onnx_light.onnx_core.optimization import (
    CastPattern,
    ConstantFoldingOptions,
    ModelOptimizationOptions,
    PatternOptimization,
    diff_models,
)

# The reference runtime is only available in the full build; skip this module on
# a reduced build (ONNX_LIGHT_BUILD_KERNELS=OFF).
ReferenceEvaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")
runtime = import_or_skip("onnx_light.onnx_py._onnxpykernels", "runtime")

_ABS_ADD_MODEL_SRC = (
    '<ir_version: 10, opset_import: ["" : 18]>\n'
    "agraph (float[3] x, float[3] z) => (float[3] y) {\n"
    "  t = Abs(x)\n"
    "  y = Add(t, z)\n"
    "}\n"
)


_INITIALIZER_MODEL_SRC = (
    '<ir_version: 10, opset_import: ["" : 18]>\n'
    "agraph (float[3] x) => (float[3] y) <float[3] b = {1.0, 2.0, 3.0}>\n"
    "{ y = Add(x, b) }\n"
)

_ABS_MODEL_SRC = (
    '<ir_version: 10, opset_import: ["" : 18]>\n'
    "agraph (float[3] x) => (float[3] y) {\n"
    "  y = Abs(x)\n"
    "}\n"
)


# A ``Constant`` graph output borrows its bytes directly from the model proto's
# attribute when the value tensor stores ``raw_data`` (see
# ``test_constant_output_survives_model_release``).
def _make_raw_data_constant_model():
    value = onh.from_array(np.array([1.0, 2.0, 3.0], dtype=np.float32), name="c")
    assert value.raw_data, "Constant value must use raw_data to exercise the borrowed path."
    node = helper.make_node("Constant", [], ["y"], value=value)
    graph = helper.make_graph(
        [node], "g", [], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])]
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 10
    return model


class TestReferenceEvaluator(ExtTestCase):
    def test_optimize_removes_redundant_cast_without_mutating_model(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[N] x) => (float[N] y) {\n"
            "  casted = Cast <to=1> (x)\n"
            "  y = Abs(casted)\n"
            "}\n"
        )
        original = model.SerializeToString()
        baseline = ReferenceEvaluator(model)
        disabled = ReferenceEvaluator(model, optimize=None)
        optimized = ReferenceEvaluator(model, optimize=True)
        self.assertEqual([n.op_type for n in baseline._graph.node], ["Cast", "Abs"])
        self.assertEqual([n.op_type for n in disabled._graph.node], ["Cast", "Abs"])
        self.assertNotIn("Cast", [n.op_type for n in optimized._graph.node])
        self.assertEqual(model.SerializeToString(), original)
        for x in (
            np.array([-2, 0, 3], dtype=np.float32),
            np.array([4, -5, -6, 7, -8], dtype=np.float32),
        ):
            np.testing.assert_array_equal(
                optimized.run(None, {"x": x})[0], baseline.run(None, {"x": x})[0]
            )
        self.assertEqual(model.SerializeToString(), original)

    def test_optimizes_selected_rewriting(self):
        model = parser.parse_model(_ABS_MODEL_SRC)
        variant = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>'
            "agraph (float[3] x) => (float[3] y)"
            "{ casted = Cast <to=1> (x) y = Neg(casted) }"
        )
        model.add_rewriting("alternate", diff_models(model, variant))
        original = model.SerializeToString()
        selected = ReferenceEvaluator(model, rewriting="alternate")
        self.assertEqual([node.op_type for node in selected._graph.node], ["Cast", "Neg"])
        for options in (True, ModelOptimizationOptions(patterns=[CastPattern()])):
            with self.subTest(options=options):
                evaluator = ReferenceEvaluator(model, rewriting="alternate", optimize=options)
                self.assertEqual(evaluator.rewriting_names, ("alternate",))
                self.assertNotIn("Cast", [node.op_type for node in evaluator._graph.node])
                x = np.array([-2, 0, 3], dtype=np.float32)
                np.testing.assert_array_equal(evaluator.run(None, {"x": x})[0], -x)
        self.assertEqual(model.SerializeToString(), original)

    def test_optimize_accepts_serialized_model_and_path(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[3] x) => (float[3] y) {\n"
            "  casted = Cast <to=1> (x)\n"
            "  y = Abs(casted)\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.onnx")
            onnxl.save(model, path)
            for proto in (model.SerializeToString(), path):
                with self.subTest(proto_type=type(proto).__name__):
                    evaluator = ReferenceEvaluator(proto, optimize=True)
                    self.assertNotIn("Cast", [n.op_type for n in evaluator._graph.node])
                    np.testing.assert_array_equal(
                        evaluator.run(None, {"x": np.array([-1, 2, -3], dtype=np.float32)})[0],
                        [1, 2, 3],
                    )

    def test_optimize_orders_caller_first_local_functions(self):
        inner = helper.make_function(
            "local",
            "Inner",
            ["x"],
            ["y"],
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_operatorsetid("", 18), helper.make_operatorsetid("local", 1)],
        )
        outer = helper.make_function(
            "local",
            "Outer",
            ["x"],
            ["y"],
            [helper.make_node("Inner", ["x"], ["y"], domain="local")],
            [helper.make_operatorsetid("", 18), helper.make_operatorsetid("local", 1)],
        )
        graph = helper.make_graph(
            [helper.make_node("Outer", ["x"], ["y"], domain="local")],
            "g",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])],
        )
        model = helper.make_model(
            graph,
            functions=[outer, inner],
            opset_imports=[
                helper.make_operatorsetid("", 18),
                helper.make_operatorsetid("local", 1),
            ],
        )
        original_function_order = [function.name for function in model.functions]
        options = ModelOptimizationOptions(patterns=[], max_iter=0)

        baseline = ReferenceEvaluator(model, optimize=None)
        optimized = ReferenceEvaluator(model, optimize=options)
        x = np.array([1, -2, 3], dtype=np.float32)
        expected = baseline.run(None, {"x": x})[0]
        np.testing.assert_array_equal(optimized.run(None, {"x": x})[0], expected)
        self.assertEqual(original_function_order, ["Outer", "Inner"])
        self.assertEqual(
            [function.name for function in optimized._model.functions], ["Inner", "Outer"]
        )

    def test_optimize_rejects_invalid_configuration(self):
        model = parser.parse_model(_ABS_MODEL_SRC)
        for value in (False, 0, 1, "yes", []):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(
                    TypeError, "must be None, True, or ModelOptimizationOptions"
                ),
            ):
                ReferenceEvaluator(model, optimize=value)
        function = parser.parse_function(
            '<opset_import: ["" : 18], domain: "local">\nAbsFunction(x) => (y) { y = Abs(x) }'
        )
        for proto in (model.graph, function):
            evaluator = ReferenceEvaluator(proto, optimize=None)
            np.testing.assert_array_equal(
                evaluator.run(None, {"x": np.array([-1, 2, -3], dtype=np.float32)})[0], [1, 2, 3]
            )
            with (
                self.subTest(proto_type=type(proto).__name__),
                self.assertRaisesRegex(TypeError, "requires a ModelProto"),
            ):
                ReferenceEvaluator(proto, optimize=True)
            with (
                self.subTest(proto_type=type(proto).__name__),
                self.assertRaisesRegex(TypeError, "requires a ModelProto"),
            ):
                ReferenceEvaluator(proto, optimize=ModelOptimizationOptions())

    def test_optimize_options_select_patterns_and_iteration_limit(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[3] x) => (float[3] y) {\n"
            "  casted = Cast <to=1> (x)\n"
            "  y = Abs(casted)\n"
            "}\n"
        )
        folding = ConstantFoldingOptions()
        folding.enabled = False
        configurations = (
            (ModelOptimizationOptions(patterns=[], folding_options=folding), True),
            (ModelOptimizationOptions(patterns=["Cast"], max_iter=0), True),
            (ModelOptimizationOptions(patterns=["Cast"], max_iter=3), False),
            (ModelOptimizationOptions(patterns=[CastPattern()]), False),
        )
        x = np.array([-1, 2, -3], dtype=np.float32)
        for options, has_cast in configurations:
            with self.subTest(has_cast=has_cast, max_iter=options.max_iter):
                evaluator = ReferenceEvaluator(model, optimize=options)
                self.assertEqual("Cast" in [n.op_type for n in evaluator._graph.node], has_cast)
                np.testing.assert_array_equal(evaluator.run(None, {"x": x})[0], np.abs(x))

    def test_optimize_options_callback_and_cleanup(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[3] x) => (float[3] y) {\n"
            "  unused = Neg(x)\n"
            "  casted = Cast <to=1> (x)\n"
            "  y = Abs(casted)\n"
            "}\n"
        )
        seen = []

        def reject(graph, match):
            seen.append(match.pattern.name)
            return False

        options = ModelOptimizationOptions(
            patterns=["Cast"],
            callback=reject,
            remove_unused=False,
            move_shape_and_size_nodes=False,
        )
        evaluator = ReferenceEvaluator(model, optimize=options)
        self.assertIn("Cast", seen)
        self.assertEqual([n.op_type for n in evaluator._graph.node], ["Neg", "Cast", "Abs"])
        options.callback = None
        options.remove_unused = True
        evaluator = ReferenceEvaluator(model, optimize=options)
        self.assertNotIn("Cast", [n.op_type for n in evaluator._graph.node])
        self.assertNotIn("Neg", [n.op_type for n in evaluator._graph.node])

        def fail(graph, match):
            raise RuntimeError("callback failed")

        options.callback = fail
        with self.assertRaisesRegex(RuntimeError, "callback failed"):
            ReferenceEvaluator(model, optimize=options)

    def test_optimize_options_folding(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "g () => (float[3,2] y) <float[2,3] weight = {0, 1, 2, 3, 4, 5}> {\n"
            "  a = Transpose <perm = [0, 1]> (weight)\n"
            "  y = Transpose <perm = [1, 0]> (a)\n"
            "}\n"
        )
        folding = ConstantFoldingOptions()
        folding.enabled = False
        retained = ReferenceEvaluator(
            model,
            optimize=ModelOptimizationOptions(
                patterns=["TransposeTranspose"], folding_options=folding
            ),
        )
        folded = ReferenceEvaluator(
            model, optimize=ModelOptimizationOptions(patterns=["TransposeTranspose"])
        )
        self.assertEqual([n.op_type for n in retained._graph.node], ["Transpose"])
        self.assertNotIn("Transpose", [n.op_type for n in folded._graph.node])
        np.testing.assert_array_equal(retained.run(None, {})[0], folded.run(None, {})[0])

    def test_optimize_options_validation(self):
        options = ModelOptimizationOptions(patterns=["Cast"])
        options.patterns = None
        self.assertIsNone(options.patterns)
        with self.assertRaisesRegex(TypeError, "patterns must be a sequence"):
            ModelOptimizationOptions(patterns="Cast")
        with self.assertRaisesRegex(RuntimeError, "not registered"):
            ModelOptimizationOptions(patterns=["not_a_pattern"])
        with self.assertRaisesRegex(TypeError, "callback must be callable"):
            ModelOptimizationOptions(callback=1)
        with self.assertRaisesRegex(ValueError, "max_iter must be at least -1"):
            ReferenceEvaluator(
                parser.parse_model(_ABS_MODEL_SRC), optimize=ModelOptimizationOptions(max_iter=-2)
            )

    def test_optimize_accepts_python_pattern_instance(self):
        class NegNegPattern(PatternOptimization):
            def __init__(self):
                super().__init__(priority=1, name="TestNegNeg")

            def fast_op_type(self):
                return {"Neg"}

            def match(self, graph, node):
                previous = graph.node_before(node.input[0])
                if previous is None or previous.op_type != "Neg":
                    return self.no_match(node, "no preceding Neg")
                return self.result([previous, node], insert_at=node)

            def apply(self, graph, nodes):
                return [helper.make_node("Identity", [nodes[0].input[0]], list(nodes[1].output))]

        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "g (float[3] x) => (float[3] y) { a = Neg(x) y = Neg(a) }"
        )
        options = ModelOptimizationOptions(patterns=[NegNegPattern()])
        gc.collect()
        evaluator = ReferenceEvaluator(model, optimize=options)
        self.assertNotIn("Neg", [node.op_type for node in evaluator._graph.node])
        x = np.array([-1, 2, -3], dtype=np.float32)
        np.testing.assert_array_equal(evaluator.run(None, {"x": x})[0], x)

    def test_optimize_with_initializer_consumption_preserves_source(self):
        model = parser.parse_model(_INITIALIZER_MODEL_SRC)
        original = model.SerializeToString()
        evaluator = ReferenceEvaluator(model, optimize=True, consume_initializers=True)
        x = np.array([3, 4, 5], dtype=np.float32)
        for _ in range(2):
            np.testing.assert_array_equal(evaluator.run(None, {"x": x})[0], [4, 6, 8])
        self.assertEqual(model.SerializeToString(), original)

    def test_optimize_detaches_when_source_initializer_changes(self):
        model = parser.parse_model(_INITIALIZER_MODEL_SRC)
        evaluator = ReferenceEvaluator(model, optimize=ModelOptimizationOptions(patterns=[]))
        data = model.graph.initializer[0].float_data
        data.clear()
        data.extend([10.0, 20.0, 30.0])
        x = np.array([3, 4, 5], dtype=np.float32)
        np.testing.assert_array_equal(evaluator.run(None, {"x": x})[0], [4, 6, 8])
        np.testing.assert_array_equal(
            ReferenceEvaluator(model).run(None, {"x": x})[0], [13, 24, 35]
        )

    def test_optimize_propagates_invalid_graph_error(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[3] x) => (float[3] y) { y = Add(x, missing) }"
        )
        original = model.SerializeToString()
        with self.assertRaisesRegex(ValueError, "unknown value 'missing'"):
            ReferenceEvaluator(model, optimize=True)
        self.assertEqual(model.SerializeToString(), original)

    def test_initializer_consumption_ownership_defaults(self):
        model = parser.parse_model(_ABS_MODEL_SRC)
        self.assertFalse(ReferenceEvaluator(model)._session_options.consume_initializers)
        self.assertFalse(
            ReferenceEvaluator(model.SerializeToString())._session_options.consume_initializers
        )
        self.assertTrue(
            ReferenceEvaluator(
                model, consume_initializers=True
            )._session_options.consume_initializers
        )
        self.assertFalse(
            ReferenceEvaluator(
                model.SerializeToString(), consume_initializers=False
            )._session_options.consume_initializers
        )

    def test_initializer_consumption_rejects_invalid_configuration(self):
        model = parser.parse_model(_ABS_MODEL_SRC)
        for value in (0, "yes", []):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "must be a bool"):
                ReferenceEvaluator(model, consume_initializers=value)
        with self.assertRaisesRegex(TypeError, "requires a ModelProto"):
            ReferenceEvaluator(model.graph, consume_initializers=True)
        with self.assertRaisesRegex(ValueError, "consume_initializers=False"):
            ReferenceEvaluator(model, consume_initializers=True).generate({})

    def test_if_accepts_empty_tensor_output(self):
        branches = []
        for name in ("then", "else"):
            branches.append(
                helper.make_graph(
                    [helper.make_node("Identity", ["x"], [f"{name}_output"])],
                    name,
                    [],
                    [helper.make_tensor_value_info(f"{name}_output", TensorProto.FLOAT, [2, 0])],
                )
            )
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "If",
                        ["condition"],
                        ["output"],
                        then_branch=branches[0],
                        else_branch=branches[1],
                    )
                ],
                "empty_if_output",
                [
                    helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 0]),
                ],
                [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 0])],
            ),
            opset_imports=[helper.make_operatorsetid("", 18)],
        )

        (output,) = ReferenceEvaluator(model).run(
            None, {"condition": np.array(True), "x": np.empty((2, 0), dtype=np.float32)}
        )

        self.assertEqual(output.shape, (2, 0))

    def test_loop_accepts_empty_tensor_output(self):
        body = helper.make_graph(
            [
                helper.make_node("Identity", ["keep_going"], ["condition_out"]),
                helper.make_node("Identity", ["carried"], ["carried_out"]),
            ],
            "body",
            [
                helper.make_tensor_value_info("iteration", TensorProto.INT64, []),
                helper.make_tensor_value_info("keep_going", TensorProto.BOOL, []),
                helper.make_tensor_value_info("carried", TensorProto.FLOAT, [2, 0]),
            ],
            [
                helper.make_tensor_value_info("condition_out", TensorProto.BOOL, []),
                helper.make_tensor_value_info("carried_out", TensorProto.FLOAT, [2, 0]),
            ],
        )
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Loop", ["trip_count", "condition", "x"], ["output"], body=body
                    )
                ],
                "empty_loop_output",
                [
                    helper.make_tensor_value_info("trip_count", TensorProto.INT64, []),
                    helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
                    helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 0]),
                ],
                [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 0])],
            ),
            opset_imports=[helper.make_operatorsetid("", 18)],
        )

        (output,) = ReferenceEvaluator(model).run(
            None,
            {
                "trip_count": np.array(1, dtype=np.int64),
                "condition": np.array(True),
                "x": np.empty((2, 0), dtype=np.float32),
            },
        )

        self.assertEqual(output.shape, (2, 0))

    def test_scan_accepts_empty_tensor_output(self):
        body = helper.make_graph(
            [helper.make_node("Identity", ["current"], ["current_out"])],
            "body",
            [helper.make_tensor_value_info("current", TensorProto.FLOAT, [2, 0])],
            [helper.make_tensor_value_info("current_out", TensorProto.FLOAT, [2, 0])],
        )
        model = helper.make_model(
            helper.make_graph(
                [
                    helper.make_node(
                        "Scan", ["scan_input"], ["output"], body=body, num_scan_inputs=1
                    )
                ],
                "empty_scan_output",
                [helper.make_tensor_value_info("scan_input", TensorProto.FLOAT, [3, 2, 0])],
                [helper.make_tensor_value_info("output", TensorProto.FLOAT, [3, 2, 0])],
            ),
            opset_imports=[helper.make_operatorsetid("", 18)],
        )

        (output,) = ReferenceEvaluator(model).run(
            None, {"scan_input": np.empty((3, 2, 0), dtype=np.float32)}
        )

        self.assertEqual(output.shape, (3, 2, 0))

    def test_cpu_execution_policy_and_resolution(self):
        model = parser.parse_model(_ABS_MODEL_SRC)
        evaluator = ReferenceEvaluator(
            model,
            cpu_execution={
                "num_threads": 2,
                "spin_policy": "park_immediately",
                "affinity_policy": "none",
            },
        )

        self.assertEqual(evaluator.cpu_execution_policy.num_threads, 2)
        self.assertEqual(evaluator.cpu_execution_resolution.effective_threads, 2)
        self.assertEqual(evaluator.cpu_execution_identity.effective_threads, 2)
        self.assertEqual(evaluator.cpu_execution_resolution.diagnostics, [])

    def test_cpu_executor_instance_identity_tracks_sharing(self):
        model = parser.parse_model(_ABS_MODEL_SRC)
        first = ReferenceEvaluator(
            model, cpu_execution={"num_threads": 1, "affinity_policy": "none"}
        )
        compatible = ReferenceEvaluator(
            model, cpu_execution={"num_threads": 1, "affinity_policy": "none"}
        )
        incompatible = ReferenceEvaluator(
            model, cpu_execution={"num_threads": 2, "affinity_policy": "none"}
        )

        self.assertEqual(first.cpu_executor_instance_id, compatible.cpu_executor_instance_id)
        self.assertNotEqual(first.cpu_executor_instance_id, incompatible.cpu_executor_instance_id)

    def test_cpu_execution_policy_rejects_unknown_keys_and_values(self):
        model = parser.parse_model(_ABS_MODEL_SRC)
        with self.assertRaisesRegex(ValueError, "Unknown cpu_execution keys"):
            ReferenceEvaluator(model, cpu_execution={"threads": 2})
        with self.assertRaisesRegex(ValueError, "Unknown CPU spin policy"):
            ReferenceEvaluator(model, cpu_execution={"spin_policy": "forever"})
        with self.assertRaisesRegex(ValueError, "num_threads"):
            ReferenceEvaluator(model, cpu_execution={"num_threads": -1})

    def test_cpu_execution_counters_are_optional(self):
        model = parser.parse_model(_ABS_MODEL_SRC)
        source = np.array([-1.0, 2.0, -3.0], dtype=np.float32)
        disabled = ReferenceEvaluator(
            model, cpu_execution={"num_threads": 1, "affinity_policy": "none"}
        )
        disabled.run(None, {"x": source})
        self.assertEqual(disabled.cpu_execution_counters.dispatches, 0)

        enabled = ReferenceEvaluator(
            model,
            cpu_execution={
                "num_threads": 1,
                "affinity_policy": "none",
                "spin_policy": "park_immediately",
            },
            cpu_execution_counters=True,
        )
        enabled.run(None, {"x": source})
        self.assertGreaterEqual(enabled.cpu_execution_counters.dispatches, 1)

    def test_runtime_tensor_input_remains_zero_copy_and_alive(self):
        """Borrows a runtime Tensor input and retains its Python owner."""
        model = parser.parse_model(_ABS_MODEL_SRC)
        execution_arena = runtime.ExecutionArena(1)
        io_arena = runtime.IOArena(2)
        evaluator = ReferenceEvaluator(model, allocator=execution_arena, io_allocator=io_arena)
        source = np.array([-1.0, 2.0, -3.0], dtype=np.float32)
        tensor = runtime.tensor_from_numpy(
            "ignored", int(TensorProto.FLOAT), [3], source.view(np.uint8)
        )

        (output,) = evaluator.run(None, {"x": tensor})

        self.assertEqual(execution_arena.allocated_count, 0)
        self.assertTrue(evaluator._ctx.get("x").has_borrowed_data())
        np.testing.assert_array_equal(output, np.array([1.0, 2.0, 3.0], dtype=np.float32))

        del tensor
        del source
        gc.collect()
        stored_input = runtime.tensor_to_numpy(evaluator._ctx.get("x")).view(np.float32)
        np.testing.assert_array_equal(stored_input, np.array([-1.0, 2.0, -3.0], dtype=np.float32))

    def test_mixed_numpy_and_runtime_tensor_inputs(self):
        """Accepts NumPy arrays and runtime Tensors in the same feed."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        evaluator = ReferenceEvaluator(model)
        x = np.array([-1.0, 2.0, -3.0], dtype=np.float32)
        x_tensor = runtime.tensor_from_numpy(
            "not-the-feed-name", int(TensorProto.FLOAT), [3], x.view(np.uint8)
        )

        (output,) = evaluator.run(
            None, {"x": x_tensor, "z": np.array([10.0, 20.0, 30.0], dtype=np.float32)}
        )

        np.testing.assert_array_equal(output, np.array([11.0, 22.0, 33.0], dtype=np.float32))

    def test_runtime_tensor_scalar_input(self):
        """Copies a runtime Tensor scalar into scalar-compatible storage."""
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float x) => (float y) { y = Abs(x) }\n"
        )
        evaluator = ReferenceEvaluator(model)
        source = np.array(-2.0, dtype=np.float32)
        tensor = runtime.tensor_from_numpy(
            "x", int(TensorProto.FLOAT), [], source.reshape(1).view(np.uint8)
        )

        (output,) = evaluator.run(None, {"x": tensor})

        self.assertFalse(evaluator._ctx.get("x").has_borrowed_data())
        np.testing.assert_array_equal(output, np.array(2.0, dtype=np.float32))

    def test_gemm_6_beta_and_output_dtype(self):
        for dtype in (np.float16, np.float32, np.float64):
            tensor_type = oh.np_dtype_to_tensor_dtype(np.dtype(dtype))
            for broadcast in (0, 1):
                c_shape = [4] if broadcast else [2, 4]
                for beta in (0.25, 0.0):
                    with self.subTest(dtype=dtype, broadcast=broadcast, beta=beta):
                        node = oh.make_node(
                            "Gemm",
                            ["A", "B", "C"],
                            ["Y"],
                            alpha=0.5,
                            beta=beta,
                            broadcast=broadcast,
                        )
                        inputs = [
                            oh.make_tensor_value_info(name, tensor_type, shape)
                            for name, shape in zip(
                                "ABC", ([2, 3], [3, 4], c_shape if broadcast else [None, None])
                            )
                        ]
                        output = oh.make_tensor_value_info("Y", tensor_type, [2, 4])
                        model = oh.make_model(
                            oh.make_graph([node], "gemm6", inputs, [output]),
                            opset_imports=[oh.make_opsetid("", 6)],
                        )
                        evaluator = ReferenceEvaluator(model)
                        feeds = {
                            "A": np.arange(6, dtype=dtype).reshape(2, 3),
                            "B": np.arange(12, dtype=dtype).reshape(3, 4),
                            "C": np.full(c_shape, 4 if beta else np.nan, dtype=dtype),
                        }
                        (got,) = evaluator.run(None, feeds)
                        expected = np.array([[10, 11.5, 13, 14.5], [28, 34, 40, 46]], dtype=dtype)
                        expected += 4 * beta
                        self.assertEqual(got.dtype, np.dtype(dtype))
                        np.testing.assert_array_equal(got, expected)
                        if not broadcast:
                            feeds["C"] = feeds["C"][:, :1].copy()
                            with self.assertRaisesRegex(ValueError, "broadcast is disabled"):
                                evaluator.run(None, feeds)

    def test_random_like_preserves_shape_and_dtype(self):
        for op, attrs in (
            ("RandomNormalLike", {"mean": 1.5, "scale": 0.25}),
            ("RandomUniformLike", {"low": -2.0, "high": 3.0}),
        ):
            for shape in ([], [0], [2, 4]):
                for dtype, override in (
                    (np.float32, None),
                    (np.float64, None),
                    (np.int64, np.float64),
                ):
                    with self.subTest(op=op, shape=shape, dtype=dtype, override=override):
                        input_type = oh.np_dtype_to_tensor_dtype(np.dtype(dtype))
                        output_type = oh.np_dtype_to_tensor_dtype(np.dtype(override or dtype))
                        options = {} if override is None else {"dtype": output_type}
                        node = oh.make_node(op, ["X"], ["Y"], seed=42.0, **attrs, **options)
                        graph = oh.make_graph(
                            [node],
                            "random_like",
                            [oh.make_tensor_value_info("X", input_type, shape)],
                            [oh.make_tensor_value_info("Y", output_type, shape)],
                        )
                        evaluator = ReferenceEvaluator(
                            oh.make_model(graph, opset_imports=[oh.make_opsetid("", 22)])
                        )
                        (got,) = evaluator.run(None, {"X": np.zeros(shape, dtype=dtype)})
                        self.assertIsInstance(got, np.ndarray)
                        self.assertEqual(got.shape, tuple(shape))
                        self.assertEqual(got.dtype, np.dtype(override or dtype))
                        self.assertTrue(np.isfinite(got).all())
                        if op == "RandomUniformLike":
                            self.assertTrue(((got >= attrs["low"]) & (got < attrs["high"])).all())
                        (repeat,) = evaluator.run(None, {"X": np.ones(shape, dtype=dtype)})
                        np.testing.assert_array_equal(got, repeat)

    def test_inlined_opset_29_stable_math_preserves_small_terms(self):
        for op, x, output_shape, expected in (
            ("Softplus", [-100.0, -20.0, 100.0], [3], np.logaddexp(0.0, [-100.0, -20.0, 100.0])),
            ("Elu", [-1e-17, 0.0, 2.0], [3], [np.expm1(-1e-17), 0.0, 2.0]),
            ("ReduceLogSumExp", [0.0, -50.0], [1], [np.log1p(np.exp(-50.0))]),
        ):
            with self.subTest(op=op):
                graph = oh.make_graph(
                    [oh.make_node(op, ["X"], ["Y"])],
                    "stable_math",
                    [oh.make_tensor_value_info("X", TensorProto.DOUBLE, [len(x)])],
                    [oh.make_tensor_value_info("Y", TensorProto.DOUBLE, output_shape)],
                )
                model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 29)])
                inlined = oi.inline_selected_functions(
                    model, [("", op)], inline_schema_functions=True
                )
                self.assertNotIn(op, [node.op_type for node in inlined.graph.node])
                (got,) = ReferenceEvaluator(inlined).run(None, {"X": np.array(x)})
                self.assertEqual(got.dtype, np.dtype(np.float64))
                np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0)

    def test_arena_retention_applies_to_both_arenas(self):
        """Applies the requested retention policy to the execution and I/O arenas."""
        model = parser.parse_model(_ABS_MODEL_SRC)
        execution_arena = runtime.ExecutionArena(4)
        io_arena = runtime.IOArena(4)
        evaluator = ReferenceEvaluator(
            model,
            allocator=execution_arena,
            io_allocator=io_arena,
            arena_retention="shrink_after_run",
        )
        self.assertEqual(execution_arena.retention_policy, "shrink_after_run")
        self.assertEqual(io_arena.retention_policy, "shrink_after_run")
        (output,) = evaluator.run(None, {"x": np.array([-1.0, 2.0], dtype=np.float32)})
        np.testing.assert_array_equal(output, np.array([1.0, 2.0], dtype=np.float32))

        ReferenceEvaluator(model, allocator=execution_arena, arena_retention=64)
        self.assertEqual(
            (execution_arena.retention_policy, execution_arena.retention_cap), ("fixed", 64)
        )
        with self.assertRaises(TypeError):
            ReferenceEvaluator(model, arena_retention=True)
        with self.assertRaises(TypeError):
            ReferenceEvaluator(
                model, allocator=runtime.SimpleRawBufferAllocator(4), arena_retention=0
            )
        with self.assertRaises(ValueError):
            ReferenceEvaluator(model, arena_retention="auto")

    def test_numpy_input_remains_zero_copy_and_alive(self):
        """Borrows a NumPy input without consuming an ExecutionArena slot."""
        model = parser.parse_model(_ABS_MODEL_SRC)
        execution_arena = runtime.ExecutionArena(1)
        io_arena = runtime.IOArena(2)
        evaluator = ReferenceEvaluator(model, allocator=execution_arena, io_allocator=io_arena)
        source = np.array([-1.0, 99.0, 2.0, 99.0, -3.0], dtype=np.float32)[::2]

        (output,) = evaluator.run(None, {"x": source})

        self.assertEqual(execution_arena.allocated_count, 0)
        self.assertEqual(execution_arena.retained_count, 0)
        np.testing.assert_array_equal(output, np.array([1.0, 2.0, 3.0], dtype=np.float32))

        del source
        gc.collect()
        stored_input = runtime.tensor_to_numpy(evaluator._ctx.get("x")).view(np.float32)
        np.testing.assert_array_equal(stored_input, np.array([-1.0, 2.0, -3.0], dtype=np.float32))

    def test_allocator_output_remains_live_after_context_clear(self):
        """Pins an exported allocator output across ``RuntimeContext.clear``."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        allocator = runtime.SimpleRawBufferAllocator(4)
        evaluator = ReferenceEvaluator(model, allocator=allocator, io_allocator=allocator)

        (output,) = evaluator.run(
            None,
            {
                "x": np.array([-1.0, 2.0, -3.0], dtype=np.float32),
                "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
            },
        )
        self.assertIsNotNone(output.base)

        evaluator._ctx.clear()

        # The exported array retains its allocation independently of the
        # mutable tensor map.
        self.assertEqual(allocator.allocated_count, 1)
        np.testing.assert_array_equal(output, np.array([11.0, 22.0, 33.0], dtype=np.float32))

    def test_allocator_output_remains_live_during_subsequent_run(self):
        """Pins the previous output while a subsequent run produces another."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        allocator = runtime.SimpleRawBufferAllocator(5)
        evaluator = ReferenceEvaluator(model, allocator=allocator, io_allocator=allocator)
        first_feeds = {
            "x": np.array([-1.0, 2.0, -3.0], dtype=np.float32),
            "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
        }
        second_feeds = {
            "x": np.array([-4.0, 5.0, -6.0], dtype=np.float32),
            "z": np.array([40.0, 50.0, 60.0], dtype=np.float32),
        }

        (first,) = evaluator.run(None, first_feeds)
        (second,) = evaluator.run(None, second_feeds)
        evaluator._ctx.clear()

        # Both arrays need distinct live allocations while both remain alive.
        self.assertEqual(allocator.allocated_count, 2)
        np.testing.assert_array_equal(first, np.array([11.0, 22.0, 33.0], dtype=np.float32))
        np.testing.assert_array_equal(second, np.array([44.0, 55.0, 66.0], dtype=np.float32))

    def test_allocator_output_remains_live_after_evaluator_destruction(self):
        """Keeps the exported allocation alive after evaluator destruction."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        allocator = runtime.SimpleRawBufferAllocator(4)
        evaluator = ReferenceEvaluator(model, allocator=allocator, io_allocator=allocator)
        (output,) = evaluator.run(
            None,
            {
                "x": np.array([-1.0, 2.0, -3.0], dtype=np.float32),
                "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
            },
        )

        del evaluator
        gc.collect()

        np.testing.assert_array_equal(output, np.array([11.0, 22.0, 33.0], dtype=np.float32))

    def test_allocator_duplicate_output_request_shares_export(self):
        """Returns the same safe export when an output name is requested twice."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        allocator = runtime.SimpleRawBufferAllocator(4)
        evaluator = ReferenceEvaluator(model, allocator=allocator, io_allocator=allocator)
        first, duplicate = evaluator.run(
            ["y", "y"],
            {
                "x": np.array([-1.0, 2.0, -3.0], dtype=np.float32),
                "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
            },
        )

        self.assertIs(first, duplicate)
        np.testing.assert_array_equal(first, np.array([11.0, 22.0, 33.0], dtype=np.float32))

    def test_default_arenas_route_outputs_to_io_arena(self):
        """Routes default ReferenceEvaluator outputs through an internal IOArena."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        evaluator = ReferenceEvaluator(model)

        (output,) = evaluator.run(
            None,
            {
                "x": np.array([-1.0, 2.0, -3.0], dtype=np.float32),
                "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
            },
        )

        execution_arena = evaluator._ctx.execution_allocator
        io_arena = evaluator._ctx.io_allocator
        self.assertIsInstance(execution_arena, runtime.ExecutionArena)
        self.assertIsInstance(io_arena, runtime.IOArena)
        evaluator._ctx.clear()
        self.assertIs(evaluator._ctx.execution_allocator, execution_arena)
        self.assertIs(evaluator._ctx.io_allocator, io_arena)
        self.assertEqual(execution_arena.allocated_count, 0)
        self.assertGreaterEqual(execution_arena.retained_count, 1)
        self.assertEqual(io_arena.allocated_count, 0)
        self.assertEqual(io_arena.leased_count, 1)
        np.testing.assert_array_equal(output, np.array([11.0, 22.0, 33.0], dtype=np.float32))

        del output
        gc.collect()
        self.assertEqual(io_arena.leased_count, 0)
        self.assertEqual(io_arena.retained_count, 1)

    def test_reference_evaluator_accepts_io_allocator(self):
        """Routes outputs through the caller-provided IOArena."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        execution_arena = runtime.ExecutionArena(4)
        io_arena = runtime.IOArena(4)
        evaluator = ReferenceEvaluator(model, allocator=execution_arena, io_allocator=io_arena)

        (output,) = evaluator.run(
            None,
            {
                "x": np.array([-1.0, 2.0, -3.0], dtype=np.float32),
                "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
            },
        )

        self.assertIs(evaluator._ctx.execution_allocator, execution_arena)
        self.assertIs(evaluator._ctx.io_allocator, io_arena)
        evaluator._ctx.clear()
        self.assertIs(evaluator._ctx.execution_allocator, execution_arena)
        self.assertIs(evaluator._ctx.io_allocator, io_arena)
        self.assertEqual(execution_arena.allocated_count, 0)
        self.assertGreaterEqual(execution_arena.retained_count, 1)
        self.assertEqual(io_arena.allocated_count, 0)
        self.assertEqual(io_arena.leased_count, 1)
        np.testing.assert_array_equal(output, np.array([11.0, 22.0, 33.0], dtype=np.float32))

        del output
        gc.collect()
        self.assertEqual(io_arena.leased_count, 0)
        self.assertEqual(io_arena.retained_count, 1)

    def test_reference_evaluator_accepts_allocator_only(self):
        """Creates a default IOArena when only an execution allocator is provided."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        execution_arena = runtime.ExecutionArena(4)
        evaluator = ReferenceEvaluator(model, allocator=execution_arena)

        (output,) = evaluator.run(
            None,
            {
                "x": np.array([-1.0, 2.0, -3.0], dtype=np.float32),
                "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
            },
        )

        io_arena = evaluator._ctx.io_allocator
        self.assertIs(evaluator._ctx.execution_allocator, execution_arena)
        self.assertIsInstance(io_arena, runtime.IOArena)
        evaluator._ctx.clear()
        self.assertIs(evaluator._ctx.execution_allocator, execution_arena)
        self.assertIs(evaluator._ctx.io_allocator, io_arena)
        self.assertEqual(execution_arena.allocated_count, 0)
        self.assertGreaterEqual(execution_arena.retained_count, 1)
        self.assertEqual(io_arena.allocated_count, 0)
        self.assertEqual(io_arena.leased_count, 1)
        np.testing.assert_array_equal(output, np.array([11.0, 22.0, 33.0], dtype=np.float32))

        del output
        gc.collect()
        self.assertEqual(io_arena.leased_count, 0)
        self.assertEqual(io_arena.retained_count, 1)

    def test_reference_evaluator_accepts_io_allocator_only(self):
        """Creates a default ExecutionArena when only an IOArena is provided."""
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        io_arena = runtime.IOArena(4)
        evaluator = ReferenceEvaluator(model, io_allocator=io_arena)

        (output,) = evaluator.run(
            None,
            {
                "x": np.array([-1.0, 2.0, -3.0], dtype=np.float32),
                "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
            },
        )

        execution_arena = evaluator._ctx.execution_allocator
        self.assertIsInstance(execution_arena, runtime.ExecutionArena)
        self.assertIs(evaluator._ctx.io_allocator, io_arena)
        evaluator._ctx.clear()
        self.assertIs(evaluator._ctx.execution_allocator, execution_arena)
        self.assertIs(evaluator._ctx.io_allocator, io_arena)
        self.assertEqual(execution_arena.allocated_count, 0)
        self.assertGreaterEqual(execution_arena.retained_count, 1)
        self.assertEqual(io_arena.allocated_count, 0)
        self.assertEqual(io_arena.leased_count, 1)
        np.testing.assert_array_equal(output, np.array([11.0, 22.0, 33.0], dtype=np.float32))

        del output
        gc.collect()
        self.assertEqual(io_arena.leased_count, 0)
        self.assertEqual(io_arena.retained_count, 1)

    def test_metadata(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        self.assertEqual(sess.input_names, ["x", "z"])
        self.assertEqual(sess.output_names, ["y"])
        self.assertEqual(sess.opsets, {"": 18})

    def test_run_default_output_names(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        self.assertEqual(sess.used_kernels(), [])
        x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)
        z = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        (y,) = sess.run(None, {"x": x, "z": z})
        np.testing.assert_array_equal(y, np.array([11.0, 22.0, 33.5], dtype=np.float32))
        self.assertEqual(sess.used_kernels(), ["ai.onnx:Abs", "ai.onnx:Add"])

    def test_kernel_usage_recording_api(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        self.assertFalse(sess.kernel_usage_enabled)
        self.assertEqual(sess.get_kernel_usage(), [])

        sess.set_kernel_usage_enabled(True)
        self.assertTrue(sess.kernel_usage_enabled)
        self.assertEqual(sess.get_kernel_usage(), [])

        sess.clear_kernel_usage()
        sess.set_kernel_usage_enabled(False)
        self.assertFalse(sess.kernel_usage_enabled)
        self.assertEqual(sess.get_kernel_usage(), [])

    def test_run_explicit_output_names(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        x = np.array([-4.0, 5.0, -6.0], dtype=np.float32)
        z = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        (y,) = sess.run(["y"], {"x": x, "z": z})
        np.testing.assert_array_equal(y, np.array([5.0, 6.0, 7.0], dtype=np.float32))

    def test_run_intermediate_output(self):
        # ``t`` is an internal node output (not declared in graph.output) but
        # is still observable through the runtime context.
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        x = np.array([-1.0, 1.0, -2.0], dtype=np.float32)
        z = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        (t,) = sess.run(["t"], {"x": x, "z": z})
        np.testing.assert_array_equal(t, np.array([1.0, 1.0, 2.0], dtype=np.float32))

    def test_initializer_supplies_input(self):
        model = parser.parse_model(_INITIALIZER_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        # ``b`` is provided as an initializer, so it must not appear in
        # ``input_names`` -- only ``x`` is required from the caller.
        self.assertEqual(sess.input_names, ["x"])
        (y,) = sess.run(None, {"x": np.array([10.0, 20.0, 30.0], dtype=np.float32)})
        np.testing.assert_array_equal(y, np.array([11.0, 22.0, 33.0], dtype=np.float32))

    def test_constant_output_survives_model_release(self):
        # A ``Constant`` graph output whose value tensor stores ``raw_data``
        # aliases the session's retained literal storage while the graph runs.
        model = _make_raw_data_constant_model()
        sess = ReferenceEvaluator(model)
        (y,) = sess.run(None, {})
        expected = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        np.testing.assert_array_equal(y, expected)
        sess._ctx.clear()
        del sess
        del model
        gc.collect()
        # The array retains its storage, whether the runtime copied it or shared it.
        self.assertTrue(y.flags.owndata or y.base is not None)
        np.testing.assert_array_equal(y, expected)

    def test_scalar_constant_output_survives_context_and_evaluator_release(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph () => (int64 y) {\n"
            "  y = Constant <value_int = 42> ()\n"
            "}\n"
        )
        sess = ReferenceEvaluator(model)
        (y,) = sess.run(None, {})
        self.assertTrue(sess._ctx.get("y").has_borrowed_data())
        sess._ctx.clear()
        del sess
        gc.collect()
        np.testing.assert_array_equal(y, np.array(42, dtype=np.int64))

    def test_construct_from_bytes(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model.SerializeToString())
        self.assertEqual(sess.input_names, ["x", "z"])
        (y,) = sess.run(
            None,
            {
                "x": np.array([0.0, 0.0, 0.0], dtype=np.float32),
                "z": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            },
        )
        np.testing.assert_array_equal(y, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    def test_construct_from_path(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "model.onnx")
            with open(path, "wb") as f:
                f.write(model.SerializeToString())
            sess = ReferenceEvaluator(path)
            (y,) = sess.run(
                None,
                {
                    "x": np.array([-1.0, -1.0, -1.0], dtype=np.float32),
                    "z": np.array([0.0, 0.0, 0.0], dtype=np.float32),
                },
            )
            np.testing.assert_array_equal(y, np.ones(3, dtype=np.float32))

    def test_construct_from_graph(self):
        model = parser.parse_model(_INITIALIZER_MODEL_SRC)
        sess = ReferenceEvaluator(model.graph)
        # Graph-only construction has no opset_import metadata.
        self.assertEqual(sess.opsets, {})
        (y,) = sess.run(None, {"x": np.array([0.0, 0.0, 0.0], dtype=np.float32)})
        np.testing.assert_array_equal(y, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    def test_events_empty_before_run(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        self.assertEqual(sess.events(), [])

    def test_verbose_must_be_non_negative_int(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        with self.assertRaises(TypeError):
            ReferenceEvaluator(model, verbose=1.5)
        with self.assertRaises(ValueError):
            ReferenceEvaluator(model, verbose=-1)

    def test_events_after_run(self):
        # After run, events() should return a non-empty list whose entries
        # have an as_dict() method with the expected keys.
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model, events_enabled=True)
        x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)
        z = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        sess.run(None, {"x": x, "z": z})
        events = sess.events()
        self.assertGreater(len(events), 0)
        for ev in events:
            d = ev.as_dict()
            for key in ("action", "kind", "name", "data_type", "shape"):
                self.assertIn(key, d)

        run_events = [ev for ev in events if ev.action == runtime.RuntimeEventAction.kRunNode]
        self.assertNotEqual(run_events, [])
        for ev in run_events:
            self.assertEqual(ev.cpu_executor_instance_id, sess.cpu_executor_instance_id)
            self.assertEqual(
                ev.cpu_effective_threads, sess.cpu_execution_resolution.effective_threads
            )

    def test_run_node_events_describe_tensors_memory_and_threads(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model, events_enabled=True)
        x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)
        sess.run(None, {"x": x, "z": x})
        abs_event, add_event = [
            ev for ev in sess.events() if ev.action == runtime.RuntimeEventAction.kRunNode
        ]
        self.assertEqual(abs_event.outputs, ["t"])
        self.assertEqual(add_event.input_types, [TensorProto.FLOAT, TensorProto.FLOAT])
        self.assertEqual(add_event.input_shapes, [[3], [3]])
        self.assertEqual(add_event.output_shapes, [[3]])
        self.assertEqual((add_event.input_bytes, add_event.output_bytes), (24, 12))
        # ``t`` lives in the execution arena, unlike the graph output ``y``.
        self.assertGreater(abs_event.allocated_bytes, abs_event.start_allocated_bytes)
        self.assertGreaterEqual(abs_event.reserved_bytes, abs_event.allocated_bytes)
        record = add_event.as_dict()
        self.assertEqual(record["output_shapes"], [[3]])
        self.assertEqual(record["thread_statistics"], add_event.thread_statistics.as_dict())
        self.assertIn("max_observed_threads", record["thread_statistics"])
        self.assertNotIn("thread_statistics", sess.events()[0].as_dict())

    def test_run_node_events_count_string_payloads(self):
        model = parser.parse_model("""
            <ir_version: 10, opset_import: ["" : 18]>
            agraph (string[2] x) => (string[2] y) {
                y = Identity(x)
            }
        """)
        sess = ReferenceEvaluator(model, events_enabled=True)
        sess.run(None, {"x": np.array(["abc", "de"], dtype=object)})
        (event,) = [
            ev for ev in sess.events() if ev.action == runtime.RuntimeEventAction.kRunNode
        ]
        self.assertEqual((event.input_bytes, event.output_bytes), (5, 5))

    def test_verbose_prints_node_progress(self):
        code = f"""
import numpy as np
from onnx_light.onnx_lib import parser
from onnx_light.onnx.reference import ReferenceEvaluator

model = parser.parse_model({ _ABS_ADD_MODEL_SRC!r })
sess = ReferenceEvaluator(model, verbose=1)
sess.run(
    None,
    {{
        "x": np.array([-1.0, 2.0, -3.5], dtype=np.float32),
        "z": np.array([10.0, 20.0, 30.0], dtype=np.float32),
    }},
)
"""
        proc = subprocess.run(
            [sys.executable, "-c", code], check=True, capture_output=True, text=True
        )
        out = proc.stdout
        self.assertIn("[ReferenceEvaluator] #0 Abs(x) -> (t)", out)
        self.assertIn("[ReferenceEvaluator] #1 Add(t, z) -> (y)", out)

    def test_events_contain_intermediate(self):
        # The intermediate tensor ``t = Abs(x)`` must appear in the event log.
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model, events_enabled=True)
        sess.run(None, {"x": np.zeros(3, dtype=np.float32), "z": np.zeros(3, dtype=np.float32)})
        names = [ev.as_dict()["name"] for ev in sess.events()]
        self.assertIn("t", names)

    def test_events_reset_on_new_run(self):
        # Each run() overwrites the stored context, so events() always reflects
        # the most recent execution.
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        x = np.zeros(3, dtype=np.float32)
        z = np.zeros(3, dtype=np.float32)
        sess.run(None, {"x": x, "z": z})
        first_count = len(sess.events())
        sess.run(None, {"x": x, "z": z})
        self.assertEqual(len(sess.events()), first_count)

        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        with self.assertRaises(ValueError) as ctx:
            sess.run(None, {"x": np.zeros(3, dtype=np.float32)})
        self.assertIn("Missing input", str(ctx.exception))
        self.assertIn("z", str(ctx.exception))

    def test_run_reuses_context_across_calls(self):
        # The RuntimeContext is built once in the constructor and reused for
        # every run(). Repeated runs with different inputs must therefore
        # produce independent, correct results (the per-run state is reset).
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        x1 = np.array([-1.0, 2.0, -3.0], dtype=np.float32)
        z1 = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        (y1,) = sess.run(None, {"x": x1, "z": z1})
        self.assertEqualArray(y1, np.abs(x1) + z1)

        x2 = np.array([4.0, -5.0, 6.0], dtype=np.float32)
        z2 = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
        (y2,) = sess.run(None, {"x": x2, "z": z2})
        self.assertEqualArray(y2, np.abs(x2) + z2)

        # Running the first feed again still yields the original result.
        (y1b,) = sess.run(None, {"x": x1, "z": z1})
        self.assertEqualArray(y1b, np.abs(x1) + z1)

    def test_release_intermediates_removes_unused_and_logs_event(self):
        # With release_intermediates=True, the intermediate "t" is removed
        # from the runtime context as soon as the last node that references
        # it (Add) finishes. The graph output "y" is preserved.
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model, events_enabled=True, release_intermediates=True)
        x = np.array([-1.0, 2.0, -3.0], dtype=np.float32)
        z = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        (y,) = sess.run(["y"], {"x": x, "z": z})
        np.testing.assert_array_equal(y, np.array([11.0, 22.0, 33.0], dtype=np.float32))

        actions = [ev.as_dict() for ev in sess.events()]
        removed_names = [d["name"] for d in actions if d["action"] == "remove"]
        self.assertIn("t", removed_names)
        # "y" (graph output) must NOT have been removed.
        self.assertNotIn("y", removed_names)

    def test_release_intermediates_disabled_keeps_intermediates(self):
        # With release_intermediates=False, every intermediate stays observable after the run.
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model, events_enabled=True, release_intermediates=False)
        sess.run(None, {"x": np.zeros(3, dtype=np.float32), "z": np.zeros(3, dtype=np.float32)})
        actions = [ev.as_dict() for ev in sess.events()]
        removed_names = [d["name"] for d in actions if d["action"] == "remove"]
        self.assertEqual(removed_names, [])

    def test_unknown_output_raises(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        with self.assertRaises(RuntimeError):
            sess.run(
                ["nonexistent"],
                {"x": np.zeros(3, dtype=np.float32), "z": np.zeros(3, dtype=np.float32)},
            )

    def test_feed_inputs_must_be_dict(self):
        model = parser.parse_model(_ABS_ADD_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        with self.assertRaises(TypeError):
            sess.run(None, [np.zeros(3, dtype=np.float32)])  # type: ignore[arg-type]

    def test_unsupported_proto_type(self):
        with self.assertRaises(TypeError):
            ReferenceEvaluator(42)  # type: ignore[arg-type]

    def test_multi_dtype_round_trip(self):
        # Exercise the numpy <-> Tensor conversion for several non-float32
        # dtypes by running ``Add`` on each.
        src = (
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "ag (int16[2,3] a0, int16[2,3] a1, uint8[2] b0, uint8[2] b1) => "
            "(int16[2,3] y0, uint8[2] y1) {\n"
            "  y0 = Add(a0, a1)\n"
            "  y1 = Add(b0, b1)\n"
            "}\n"
        )
        model = parser.parse_model(src)
        sess = ReferenceEvaluator(model)
        a0 = np.array([[1, 2, 3], [-1, -2, -3]], dtype=np.int16)
        a1 = np.array([[10, 20, 30], [-10, -20, -30]], dtype=np.int16)
        b0 = np.array([1, 2], dtype=np.uint8)
        b1 = np.array([3, 4], dtype=np.uint8)
        y0, y1 = sess.run(None, {"a0": a0, "a1": a1, "b0": b0, "b1": b1})
        np.testing.assert_array_equal(y0, a0 + a1)
        np.testing.assert_array_equal(y1, b0 + b1)
        self.assertEqual(y0.dtype, np.int16)
        self.assertEqual(y1.dtype, np.uint8)

    def test_dict_vectorizer_int64_float(self):
        # ``ai.onnx.ml::DictVectorizer`` consumes a ``map(int64, float)``
        # graph input. ReferenceEvaluator exposes the original input name
        # in ``input_names`` and accepts a Python ``dict`` under that name.
        model = onnxl.ModelProto()
        model.ir_version = 10
        op = model.opset_import.add()
        op.domain = ""
        op.version = 13
        op_ml = model.opset_import.add()
        op_ml.domain = "ai.onnx.ml"
        op_ml.version = 1
        graph = model.graph
        graph.name = "dv"
        x = graph.input.add()
        x.name = "x"
        mt = x.type.map_type
        mt.key_type = int(onnxl.TensorProto.INT64)
        mt.value_type.tensor_type.elem_type = int(onnxl.TensorProto.FLOAT)
        y = graph.output.add()
        y.name = "y"
        y.type.tensor_type.elem_type = int(onnxl.TensorProto.FLOAT)
        node = graph.node.add()
        node.op_type = "DictVectorizer"
        node.domain = "ai.onnx.ml"
        node.input.append("x")
        node.output.append("y")
        attr = node.attribute.add()
        attr.name = "int64_vocabulary"
        attr.type = onnxl.AttributeProto.INTS
        attr.ints.extend([10, 20, 30])

        sess = ReferenceEvaluator(model)
        # Map-typed inputs are listed under their original graph-input name.
        self.assertEqual(sess.input_names, ["x"])

        # Feed a Python dict under the original input name.
        (out_dict,) = sess.run(None, {"x": {10: 1.5, 30: 2.5}})
        np.testing.assert_array_equal(out_dict, np.array([1.5, 0.0, 2.5], dtype=np.float32))

        # A size-1 numpy object array wrapping the dict is unwrapped too
        # (1-D shape-(1,) variant; see also the 0-D variant below).
        (out_obj,) = sess.run(None, {"x": np.array([{10: 1.5, 30: 2.5}], dtype=object)})
        np.testing.assert_array_equal(out_obj, np.array([1.5, 0.0, 2.5], dtype=np.float32))

        # Regression test for issue #2577: a 0-D numpy object array produced
        # by ``np.asarray(some_dict, dtype=object)`` must also be unwrapped and
        # accepted.
        wrapped_0d = np.asarray({10: 1.5, 30: 2.5}, dtype=object)
        (out_0d,) = sess.run(None, {"x": wrapped_0d})
        np.testing.assert_array_equal(out_0d, np.array([1.5, 0.0, 2.5], dtype=np.float32))

    def test_cast_map_int64_float_dense_dict_feed(self):
        # Regression test for issue #2576: a ``map(int64, float)`` input fed to
        # ``ai.onnx.ml::CastMap`` as a Python ``dict`` under its original name
        # ``x`` must be accepted.
        model = onnxl.ModelProto()
        model.ir_version = 10
        op = model.opset_import.add()
        op.domain = ""
        op.version = 13
        op_ml = model.opset_import.add()
        op_ml.domain = "ai.onnx.ml"
        op_ml.version = 1
        graph = model.graph
        graph.name = "cm"
        x = graph.input.add()
        x.name = "x"
        mt = x.type.map_type
        mt.key_type = int(onnxl.TensorProto.INT64)
        mt.value_type.tensor_type.elem_type = int(onnxl.TensorProto.FLOAT)
        y = graph.output.add()
        y.name = "y"
        y.type.tensor_type.elem_type = int(onnxl.TensorProto.FLOAT)
        node = graph.node.add()
        node.op_type = "CastMap"
        node.domain = "ai.onnx.ml"
        node.input.append("x")
        node.output.append("y")
        cast_to = node.attribute.add()
        cast_to.name = "cast_to"
        cast_to.type = onnxl.AttributeProto.STRING
        cast_to.s = b"TO_FLOAT"
        map_form = node.attribute.add()
        map_form.name = "map_form"
        map_form.type = onnxl.AttributeProto.STRING
        map_form.s = b"DENSE"

        sess = ReferenceEvaluator(model)
        self.assertEqual(sess.input_names, ["x"])
        # Keys are deliberately unsorted; CastMap DENSE sorts them ascending.
        (out,) = sess.run(None, {"x": {2: 2.5, 0: 0.5, 1: 1.5}})
        np.testing.assert_array_equal(out, np.array([0.5, 1.5, 2.5], dtype=np.float32))

    def test_lstm_layout1_matches_layout0(self):
        # Regression test for ``test_cc_lstm_batchwise``: the LSTM kernel
        # itself only implements ``layout=0`` so the dispatch table
        # permutes X / initial_h / initial_c on the way in and Y / Y_h on
        # the way out when ``layout=1`` is requested. Running both
        # layouts on the same logical inputs must produce the same
        # outputs (modulo the axis permutation).
        import onnx_light.onnx.helper as oh
        from onnx_light.onnx import TensorProto

        batch, seq, inp, hid = 2, 3, 4, 5
        rng = np.random.default_rng(0)
        weights = rng.standard_normal((1, 4 * hid, inp), dtype=np.float32) * 0.1
        recur = rng.standard_normal((1, 4 * hid, hid), dtype=np.float32) * 0.1
        x_layout0 = rng.standard_normal((seq, batch, inp), dtype=np.float32)
        x_layout1 = np.transpose(x_layout0, (1, 0, 2)).copy()

        def build_model(layout: int, x_shape: list[int]):
            node = oh.make_node(
                "LSTM", ["X", "W", "R"], ["Y", "Y_h"], hidden_size=hid, layout=layout
            )
            graph = oh.make_graph(
                [node],
                "g",
                [
                    oh.make_tensor_value_info("X", TensorProto.FLOAT, x_shape),
                    oh.make_tensor_value_info("W", TensorProto.FLOAT, [1, 4 * hid, inp]),
                    oh.make_tensor_value_info("R", TensorProto.FLOAT, [1, 4 * hid, hid]),
                ],
                [
                    oh.make_tensor_value_info("Y", TensorProto.FLOAT, None),
                    oh.make_tensor_value_info("Y_h", TensorProto.FLOAT, None),
                ],
            )
            return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 22)])

        sess0 = ReferenceEvaluator(build_model(0, [seq, batch, inp]))
        sess1 = ReferenceEvaluator(build_model(1, [batch, seq, inp]))
        y0, y_h0 = sess0.run(None, {"X": x_layout0, "W": weights, "R": recur})
        y1, y_h1 = sess1.run(None, {"X": x_layout1, "W": weights, "R": recur})

        self.assertEqual(y0.shape, (seq, 1, batch, hid))
        self.assertEqual(y1.shape, (batch, seq, 1, hid))
        self.assertEqual(y_h0.shape, (1, batch, hid))
        self.assertEqual(y_h1.shape, (batch, 1, hid))
        np.testing.assert_allclose(np.transpose(y0, (2, 0, 1, 3)), y1, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.transpose(y_h0, (1, 0, 2)), y_h1, rtol=1e-5, atol=1e-6)

    def test_gru_layout1_matches_layout0(self):
        # Regression test for ``test_cc_gru_batchwise``: the GRU kernel
        # supports both ``layout=0`` and ``layout=1`` (the latter permutes
        # X / initial_h on the way in and Y / Y_h on the way out).
        # Running both layouts on the same logical inputs must produce
        # the same outputs (modulo the axis permutation).
        import onnx_light.onnx.helper as oh
        from onnx_light.onnx import TensorProto

        batch, seq, inp, hid = 2, 3, 4, 5
        rng = np.random.default_rng(0)
        weights = rng.standard_normal((1, 3 * hid, inp), dtype=np.float32) * 0.1
        recur = rng.standard_normal((1, 3 * hid, hid), dtype=np.float32) * 0.1
        x_layout0 = rng.standard_normal((seq, batch, inp), dtype=np.float32)
        x_layout1 = np.transpose(x_layout0, (1, 0, 2)).copy()

        def build_model(layout: int, x_shape: list[int]):
            node = oh.make_node(
                "GRU", ["X", "W", "R"], ["Y", "Y_h"], hidden_size=hid, layout=layout
            )
            graph = oh.make_graph(
                [node],
                "g",
                [
                    oh.make_tensor_value_info("X", TensorProto.FLOAT, x_shape),
                    oh.make_tensor_value_info("W", TensorProto.FLOAT, [1, 3 * hid, inp]),
                    oh.make_tensor_value_info("R", TensorProto.FLOAT, [1, 3 * hid, hid]),
                ],
                [
                    oh.make_tensor_value_info("Y", TensorProto.FLOAT, None),
                    oh.make_tensor_value_info("Y_h", TensorProto.FLOAT, None),
                ],
            )
            return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 22)])

        sess0 = ReferenceEvaluator(build_model(0, [seq, batch, inp]))
        sess1 = ReferenceEvaluator(build_model(1, [batch, seq, inp]))
        y0, y_h0 = sess0.run(None, {"X": x_layout0, "W": weights, "R": recur})
        y1, y_h1 = sess1.run(None, {"X": x_layout1, "W": weights, "R": recur})

        self.assertEqual(y0.shape, (seq, 1, batch, hid))
        self.assertEqual(y1.shape, (batch, seq, 1, hid))
        self.assertEqual(y_h0.shape, (1, batch, hid))
        self.assertEqual(y_h1.shape, (batch, 1, hid))
        np.testing.assert_allclose(np.transpose(y0, (2, 0, 1, 3)), y1, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.transpose(y_h0, (1, 0, 2)), y_h1, rtol=1e-5, atol=1e-6)

    def test_loop_zero_trip_count(self):
        # Regression test for ``test_cc_loop_zero_trip_count``: when ``M = 0``
        # the loop runs zero iterations and the scan output is empty along
        # its leading axis. The kernel has no per-iteration template to seed
        # the dtype/shape from, so ``RunLoopNode`` must patch the empty scan
        # output's dtype/trailing shape from the body's declared output
        # value-info; otherwise the downstream numpy conversion raises
        # ``"The element type in the input tensor is UNDEFINED."``.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_loop_zero_trip_count")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].dtype, outputs[0].dtype)
        self.assertEqual(got[0].shape, outputs[0].shape)
        np.testing.assert_array_equal(got[0], outputs[0])

    def test_flexattention_relative_positional(self):
        # Regression test for ``test_cc_flexattention_relative_positional``:
        # the ``score_mod`` subgraph computes ``q_idx - k_idx`` on INT64
        # index tensors produced by ``Range``/``Reshape``. Earlier
        # versions of :cpp:class:`kernel::Sub` rejected INT64 inputs with
        # ``kernel::Sub only supports FLOAT, INT8, INT16, UINT8, UINT16,
        # UINT32 and UINT64 inputs.``, which broke the FlexAttention path
        # whenever a ``score_mod`` subgraph subtracted query/key indices.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_flexattention_relative_positional")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].dtype, outputs[0].dtype)
        self.assertEqual(got[0].shape, outputs[0].shape)
        np.testing.assert_allclose(got[0], outputs[0], rtol=tc.rtol, atol=tc.atol)

    def test_sequence_erase_pos1_returns_list(self):
        # Regression test for test_cc_sequence_erase_pos1: the graph output
        # is a SequenceType, so ReferenceEvaluator.run() must return a list
        # of numpy arrays rather than raise "Output was not produced".
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_sequence_erase_pos1")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        # Sequence output is a list of numpy arrays.
        self.assertIsInstance(got[0], list)
        # Erasing position 1 from [a, b, c] leaves [a, c], so 2 elements.
        self.assertEqual(len(got[0]), 2)
        # The expected value in the data set is the stacked tensor [a, c].
        expected_stacked = outputs[0]
        np.testing.assert_allclose(got[0][0], expected_stacked[0], rtol=tc.rtol, atol=tc.atol)
        np.testing.assert_allclose(got[0][1], expected_stacked[1], rtol=tc.rtol, atol=tc.atol)

    def test_sequence_erase_default_returns_list(self):
        # Regression test for test_cc_sequence_erase_default: the graph output
        # is a SequenceType, so ReferenceEvaluator.run() must return a list
        # of numpy arrays rather than raise "Output was not produced".
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_sequence_erase_default")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        # Sequence output is a list of numpy arrays.
        self.assertIsInstance(got[0], list)
        # Default erase removes the last element from [a, b, c], leaving [a, b].
        self.assertEqual(len(got[0]), 2)
        # The expected value in the data set is the stacked tensor [a, b].
        expected_stacked = outputs[0]
        np.testing.assert_allclose(got[0][0], expected_stacked[0], rtol=tc.rtol, atol=tc.atol)
        np.testing.assert_allclose(got[0][1], expected_stacked[1], rtol=tc.rtol, atol=tc.atol)

    def test_split_to_sequence_1_returns_list(self):
        # Regression test for test_cc_split_to_sequence_1: the graph output of
        # SplitToSequence is a SequenceType, so ReferenceEvaluator.run() must
        # return a list of numpy arrays rather than raise "Output was not
        # produced". The scalar 'split' input (value 2) splits the [3, 6] data
        # along axis=1 into three [3, 2] chunks.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_split_to_sequence_1")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        # Sequence output is a list of numpy arrays.
        self.assertIsInstance(got[0], list)
        # Splitting [3, 6] by the scalar 2 along axis=1 yields three [3, 2] chunks.
        self.assertEqual(len(got[0]), 3)
        # The expected value in the data set is the sequence [c0, c1, c2].
        expected_chunks = outputs[0]
        self.assertEqual(len(expected_chunks), 3)
        for got_chunk, expected_chunk in zip(got[0], expected_chunks):
            self.assertEqual(got_chunk.shape, (3, 2))
            np.testing.assert_allclose(got_chunk, expected_chunk, rtol=tc.rtol, atol=tc.atol)

    def test_sequence_map_identity_returns_list(self):
        # Regression test for test_cc_sequence_map_identity_float: SequenceMap
        # applies an Identity body to each element of a single input sequence,
        # so ReferenceEvaluator.run() must execute the body subgraph once per
        # element and return the result as a list of numpy arrays.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_sequence_map_identity_float")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        # Sequence output is a list of numpy arrays.
        self.assertIsInstance(got[0], list)
        # Identity over a 3-element sequence yields 3 elements unchanged.
        expected_stacked = outputs[0]
        self.assertEqual(len(got[0]), len(expected_stacked))
        for got_elem, expected_elem in zip(got[0], expected_stacked):
            np.testing.assert_allclose(got_elem, expected_elem, rtol=tc.rtol, atol=tc.atol)

    def test_sequence_map_with_sequence_graph_input(self):
        # Regression test for feeding a ``seq(tensor)`` graph input directly:
        # the SequenceMap node consumes a top-level sequence input ``x`` and the
        # ReferenceEvaluator.run() feed boundary must accept a list mixing
        # NumPy arrays and runtime Tensors via ``put_sequence`` rather than the
        # single-tensor ``set`` path.
        import onnx_light.onnx.helper as oh

        body = oh.make_graph(
            [oh.make_node("Identity", ["elem"], ["out"])],
            "body",
            [oh.make_tensor_value_info("elem", onnxl.TensorProto.FLOAT, None)],
            [oh.make_tensor_value_info("out", onnxl.TensorProto.FLOAT, None)],
        )
        node = oh.make_node("SequenceMap", ["x"], ["y"], body=body)
        graph = oh.make_graph(
            [node],
            "g",
            [oh.make_tensor_sequence_value_info("x", onnxl.TensorProto.FLOAT, None)],
            [oh.make_tensor_sequence_value_info("y", onnxl.TensorProto.FLOAT, None)],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])

        sess = ReferenceEvaluator(model)
        self.assertEqual(sess.input_names, ["x"])
        first = np.array([1.0, 2.0], dtype=np.float32)
        second = np.array([3.0, 4.0, 5.0], dtype=np.float32)
        second_tensor = runtime.tensor_from_numpy(
            "ignored", int(TensorProto.FLOAT), [3], second.view(np.uint8)
        )
        elements = [first, second_tensor]
        expected = [first, second]
        got = sess.run(None, {"x": elements})
        self.assertEqual(len(got), 1)
        self.assertIsInstance(got[0], list)
        self.assertEqual(len(got[0]), len(elements))
        for got_elem, expected_elem in zip(got[0], expected):
            np.testing.assert_allclose(got_elem, expected_elem)

    def test_sequence_input_must_be_list(self):
        # A ``seq(tensor)`` graph input fed as a bare array (instead of a list of
        # arrays) is a caller error and must raise a clear ``TypeError``.
        import onnx_light.onnx.helper as oh

        body = oh.make_graph(
            [oh.make_node("Identity", ["elem"], ["out"])],
            "body",
            [oh.make_tensor_value_info("elem", onnxl.TensorProto.FLOAT, None)],
            [oh.make_tensor_value_info("out", onnxl.TensorProto.FLOAT, None)],
        )
        node = oh.make_node("SequenceMap", ["x"], ["y"], body=body)
        graph = oh.make_graph(
            [node],
            "g",
            [oh.make_tensor_sequence_value_info("x", onnxl.TensorProto.FLOAT, None)],
            [oh.make_tensor_sequence_value_info("y", onnxl.TensorProto.FLOAT, None)],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])
        sess = ReferenceEvaluator(model)
        with self.assertRaises(TypeError):
            sess.run(None, {"x": np.array([1.0, 2.0], dtype=np.float32)})

        # Regression test for test_cc_sequence_map_identity_2_sequences: the
        # SequenceMap node consumes two input sequences and produces two output
        # sequences (y0, y1) through a two-input/two-output Identity body, so
        # ReferenceEvaluator.run() must return one list of numpy arrays per
        # output sequence.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_sequence_map_identity_2_sequences")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 2)
        for got_seq, expected_stacked in zip(got, outputs):
            self.assertIsInstance(got_seq, list)
            self.assertEqual(len(got_seq), len(expected_stacked))
            for got_elem, expected_elem in zip(got_seq, expected_stacked):
                np.testing.assert_allclose(got_elem, expected_elem, rtol=tc.rtol, atol=tc.atol)

    def test_image_decoder_decode_bmp_rgb(self):
        # Regression test for ``test_cc_image_decoder_decode_bmp_rgb``: the
        # ``ImageDecoder`` kernel must decode the BMP bytestream and return
        # the correct ``(32, 32, 3)`` uint8 tensor rather than the empty-matrix
        # fallback ``(0, 0, 3)`` returned by earlier versions of the kernel.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_image_decoder_decode_bmp_rgb")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].dtype, np.uint8)
        self.assertEqual(got[0].shape, (32, 32, 3))
        self.assertEqual(got[0].shape, outputs[0].shape)
        np.testing.assert_array_equal(got[0], outputs[0])

    def _check_image_decoder_jpeg(self, test_name, expected_shape, expected_channels):
        # Regression test for the JPEG variants of ``test_cc_image_decoder_*``:
        # earlier versions of the ``ImageDecoder`` kernel returned the
        # empty-matrix fallback ``(0, 0, C)`` for any non-BMP bytestream.
        # The baseline JFIF decoder must return the correct shape and pixel
        # values that closely match the upstream Pillow reference (small
        # integer rounding differences are tolerated since the reference is
        # produced by libjpeg-turbo).
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case(test_name)
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].dtype, np.uint8)
        self.assertEqual(got[0].shape, expected_shape)
        self.assertEqual(got[0].shape[-1], expected_channels)
        self.assertEqual(got[0].shape, outputs[0].shape)
        diff = np.abs(got[0].astype(np.int32) - outputs[0].astype(np.int32))
        # Allow at most a handful of unit-level differences caused by the
        # integer YCbCr→RGB conversion and chroma upsampling rounding.
        self.assertLessEqual(int(diff.max()), 2)

    def test_image_decoder_decode_jpeg_rgb(self):
        self._check_image_decoder_jpeg("test_cc_image_decoder_decode_jpeg_rgb", (32, 32, 3), 3)

    def test_image_decoder_decode_jpeg_bgr(self):
        self._check_image_decoder_jpeg("test_cc_image_decoder_decode_jpeg_bgr", (32, 32, 3), 3)

    def test_image_decoder_decode_jpeg_grayscale(self):
        self._check_image_decoder_jpeg(
            "test_cc_image_decoder_decode_jpeg_grayscale", (32, 32, 1), 1
        )

    def test_image_decoder_decode_png_rgb(self):
        # Regression test for ``test_cc_image_decoder_decode_png_rgb``: the
        # ``ImageDecoder`` kernel must inflate the PNG bytestream (deflate +
        # PNG filters) and return the correct ``(32, 32, 3)`` uint8 tensor
        # rather than the empty-matrix fallback ``(0, 0, 3)`` returned by
        # earlier versions of the kernel that lacked a PNG decoder.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_image_decoder_decode_png_rgb")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].dtype, np.uint8)
        self.assertEqual(got[0].shape, (32, 32, 3))
        self.assertEqual(got[0].shape, outputs[0].shape)
        np.testing.assert_array_equal(got[0], outputs[0])

    def test_image_decoder_decode_pnm_rgb(self):
        # Regression test for ``test_cc_image_decoder_decode_pnm_rgb``: the
        # ``ImageDecoder`` kernel must decode the binary PPM (``P6``)
        # bytestream and return the correct ``(32, 32, 3)`` uint8 tensor
        # rather than the empty-matrix fallback ``(0, 0, 3)`` returned by
        # earlier versions of the kernel that lacked a PNM decoder.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_image_decoder_decode_pnm_rgb")
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].dtype, np.uint8)
        self.assertEqual(got[0].shape, (32, 32, 3))
        self.assertEqual(got[0].shape, outputs[0].shape)
        np.testing.assert_array_equal(got[0], outputs[0])

    def _check_resize_backend_case(self, test_name):
        # Regression test for the ``Resize`` ``align_corners`` downsample
        # variants: the coordinate transformation uses the integer output
        # dimension so the last output pixel lands on the last input pixel.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case(test_name)
        self.assertIsNotNone(tc)
        inputs, outputs = tc.data_sets[0]
        sess = ReferenceEvaluator(tc.model)
        got = sess.run(None, dict(zip(sess.input_names, inputs)))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].shape, outputs[0].shape)
        np.testing.assert_allclose(got[0], outputs[0], rtol=tc.rtol, atol=tc.atol)

    def test_resize_downsample_scales_linear_align_corners(self):
        self._check_resize_backend_case("test_resize_downsample_scales_linear_align_corners")

    def test_resize_downsample_scales_cubic_align_corners(self):
        self._check_resize_backend_case("test_resize_downsample_scales_cubic_align_corners")

    @staticmethod
    def _tiny_llm_inputs(bfloat16=None):
        # Builds a deterministic set of valid inputs for the ``tiny_llm``
        # decoder. The shape-inference test case ships no ``data_sets``, so
        # the inputs are generated here. ``input_ids`` indexes the 32-row
        # embedding table and the attention mask covers ``seq + past`` keys.
        rng = np.random.RandomState(0)
        batch, seq, past = 1, 3, 2
        float_dtype = np.float32 if bfloat16 is None else bfloat16
        return {
            "input_ids": rng.randint(0, 32, (batch, seq)).astype(np.int64),
            "attention_mask": np.ones((batch, seq + past), dtype=np.int64),
            "past_key": rng.rand(batch, 4, past, 4).astype(float_dtype),
            "past_value": rng.rand(batch, 4, past, 4).astype(float_dtype),
        }

    @staticmethod
    def _model_to_bfloat16(model, bfloat16):
        # Rewrites every FLOAT tensor in ``model`` to BFLOAT16: initializers,
        # ``Constant`` value tensors, ``Cast`` ``to`` attributes and the
        # element types of graph inputs/outputs/value_info. The model is
        # round-tripped through serialization first because the bound
        # ``ModelProto`` cannot be deep-copied.
        FLOAT = int(onnxl.TensorProto.FLOAT)
        BFLOAT16 = int(onnxl.TensorProto.BFLOAT16)
        converted = onnxl.ModelProto()
        converted.ParseFromString(model.SerializeToString())
        graph = converted.graph
        new_initializers = []
        for init in graph.initializer:
            if init.data_type == FLOAT:
                array = onh.to_array(init).astype(bfloat16)
                new_initializers.append(onh.from_array(array, init.name))
            else:
                new_initializers.append(init)
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)
        for value_info in list(graph.input) + list(graph.output) + list(graph.value_info):
            tensor_type = value_info.type.tensor_type
            if tensor_type.elem_type == FLOAT:
                tensor_type.elem_type = BFLOAT16
        for node in graph.node:
            if node.op_type == "Cast":
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == FLOAT:
                        attr.i = BFLOAT16
            elif node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.name == "value" and attr.t.data_type == FLOAT:
                        array = onh.to_array(attr.t).astype(bfloat16)
                        attr.t.CopyFrom(onh.from_array(array))
        return converted

    def test_tiny_llm_float32(self):
        # Runs the ``tiny_llm`` Llama-style decoder end to end in float32 and
        # locks in the output ranks/dtypes (logits and the updated KV cache).
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_shape_inference_tiny_llm")
        self.assertIsNotNone(tc)
        sess = ReferenceEvaluator(tc.model)
        logits, present_key, present_value = sess.run(None, self._tiny_llm_inputs())
        self.assertEqual(logits.dtype, np.float32)
        self.assertEqual(logits.shape, (1, 3, 32))
        self.assertEqual(present_key.shape, (1, 4, 5, 4))
        self.assertEqual(present_value.shape, (1, 4, 5, 4))

    def test_tiny_llm_reuses_runtime_session(self):
        # The evaluator caches and reuses a single RuntimeSession across
        # run() calls (so the per-node kernel resolution done on the session's
        # first Run is not repeated on every call), and repeated runs on the
        # same inputs return bit-identical results.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        tc = get_test_case("test_cc_shape_inference_tiny_llm")
        self.assertIsNotNone(tc)
        sess = ReferenceEvaluator(tc.model)
        inputs = self._tiny_llm_inputs()

        # run() returns zero-copy views over the runtime's tensor buffers,
        # which the allocator reuses on the next run(); copies the first run's
        # outputs so they survive the second run() before comparing.
        first = [np.array(out, copy=True) for out in sess.run(None, inputs)]
        cached_runner = sess._runner

        second = sess.run(None, inputs)
        # The native runner and its internal plan/session are reused.
        self.assertIs(sess._runner, cached_runner)
        for expected, actual in zip(first, second):
            np.testing.assert_array_equal(expected, actual)

        # Companion to ``test_tiny_llm_float32``: the same decoder runs in
        # BFLOAT16 (exercising the half-precision promote/demote paths of
        # RMSNormalization, Attention and the elementwise kernels) and the
        # de-quantized outputs stay close to the float32 reference.
        from onnx_light.onnx_lib.backend.test.case import get_test_case

        bfloat16 = import_or_skip("ml_dtypes", "bfloat16")
        tc = get_test_case("test_cc_shape_inference_tiny_llm")
        self.assertIsNotNone(tc)

        ref = ReferenceEvaluator(tc.model).run(None, self._tiny_llm_inputs())

        model_bf16 = self._model_to_bfloat16(tc.model, bfloat16)
        sess = ReferenceEvaluator(model_bf16)
        got = sess.run(None, self._tiny_llm_inputs(bfloat16))
        self.assertEqual(len(got), 3)
        for tensor in got:
            self.assertEqual(tensor.dtype, bfloat16)
        self.assertEqual(got[0].shape, (1, 3, 32))
        self.assertEqual(got[1].shape, (1, 4, 5, 4))
        self.assertEqual(got[2].shape, (1, 4, 5, 4))
        for expected, actual in zip(ref, got):
            np.testing.assert_allclose(expected, actual.astype(np.float32), rtol=0.05, atol=0.05)

    def test_resize_downsample_scales_linear_antialias(self):
        self._check_resize_backend_case("test_resize_downsample_scales_linear_antialias")

    def test_resize_downsample_scales_cubic_antialias(self):
        self._check_resize_backend_case("test_resize_downsample_scales_cubic_antialias")

    def test_resize_downsample_sizes_linear_antialias(self):
        self._check_resize_backend_case("test_resize_downsample_sizes_linear_antialias")

    def test_resize_downsample_sizes_cubic_antialias(self):
        self._check_resize_backend_case("test_resize_downsample_sizes_cubic_antialias")


class TestReferenceEvaluatorTensorConversion(ExtTestCase):
    """Tests for the runtime ``Tensor`` -> numpy conversion helper, which
    imports standard dtypes through the DLPack exchange protocol."""

    @classmethod
    def setUpClass(cls):
        from onnx_light._reference import _evaluator

        cls._evaluator = _evaluator
        cls._rt = _evaluator._runtime

    def _make_tensor(self, dtype_enum, array):
        tp = onnxl.TensorProto()
        tp.name = "x"
        tp.data_type = int(dtype_enum)
        tp.dims.extend(array.shape)
        tp.raw_data = array.tobytes()
        return self._rt.tensor_from_proto(tp)

    @staticmethod
    def _identity_evaluator(dtype_enum, shape):
        node = helper.make_node("Identity", ["x"], ["y"])
        graph = helper.make_graph(
            [node],
            "native_conversion",
            [helper.make_tensor_value_info("x", dtype_enum, shape)],
            [helper.make_tensor_value_info("y", dtype_enum, shape)],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 25)])
        return ReferenceEvaluator(model)

    def test_native_runner_conversion_types(self):
        ml_dtypes = import_or_skip("ml_dtypes")
        cases = [
            (TensorProto.FLOAT, np.array([1.5, -2.0], dtype=np.float32)),
            (TensorProto.INT64, np.array([1, -2], dtype=np.int64)),
            (TensorProto.COMPLEX64, np.array([1 + 2j, -3j], dtype=np.complex64)),
            (TensorProto.COMPLEX128, np.array([1 - 2j, 4j], dtype=np.complex128)),
            (TensorProto.STRING, np.array(["alpha", "café"], dtype=object)),
            (TensorProto.BFLOAT16, np.array([1.5, -2], dtype=ml_dtypes.bfloat16)),
            (TensorProto.FLOAT8E4M3FN, np.array([1, -2], dtype=ml_dtypes.float8_e4m3fn)),
            (TensorProto.FLOAT8E4M3FNUZ, np.array([1, -2], dtype=ml_dtypes.float8_e4m3fnuz)),
            (TensorProto.FLOAT8E5M2, np.array([1, -2], dtype=ml_dtypes.float8_e5m2)),
            (TensorProto.FLOAT8E5M2FNUZ, np.array([1, -2], dtype=ml_dtypes.float8_e5m2fnuz)),
            (TensorProto.FLOAT8E8M0, np.array([1, 2], dtype=ml_dtypes.float8_e8m0fnu)),
            (TensorProto.INT4, np.array([-8, -1, 0, 7], dtype=ml_dtypes.int4)),
            (TensorProto.UINT4, np.array([0, 1, 8, 15], dtype=ml_dtypes.uint4)),
            (TensorProto.FLOAT4E2M1, np.array([0, 0.5, -1, 6], dtype=ml_dtypes.float4_e2m1fn)),
            (TensorProto.INT2, np.array([-2, -1, 0, 1], dtype=ml_dtypes.int2)),
            (TensorProto.UINT2, np.array([0, 1, 2, 3], dtype=ml_dtypes.uint2)),
        ]
        for dtype_enum, expected in cases:
            with self.subTest(dtype=dtype_enum):
                (actual,) = self._identity_evaluator(dtype_enum, list(expected.shape)).run(
                    None, {"x": expected}
                )
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)

    def test_native_runner_does_not_call_python_numpy_helpers(self):
        ml_dtypes = import_or_skip("ml_dtypes")
        cases = [
            (TensorProto.STRING, np.array(["a", "b"], dtype=object)),
            (TensorProto.INT4, np.array([-8, 7], dtype=ml_dtypes.int4)),
        ]
        with (
            unittest.mock.patch.object(
                self._evaluator.onh,
                "from_array",
                side_effect=AssertionError("Python input helper was called"),
            ),
            unittest.mock.patch.object(
                self._evaluator.onh,
                "to_array",
                side_effect=AssertionError("Python output helper was called"),
            ),
        ):
            for dtype_enum, expected in cases:
                with self.subTest(dtype=dtype_enum):
                    (actual,) = self._identity_evaluator(dtype_enum, list(expected.shape)).run(
                        None, {"x": expected}
                    )
                    np.testing.assert_array_equal(actual, expected)

    def test_dlpack_dtypes_exclude_subbyte_and_string(self):
        # Sub-byte packed types, STRING, and bfloat16/float8 must not be routed
        # through ``numpy.from_dlpack`` (no stock NumPy dtype).
        dlpack = self._evaluator._DLPACK_DTYPES
        self.assertIn(int(onnxl.TensorProto.FLOAT), dlpack)
        self.assertIn(int(onnxl.TensorProto.BOOL), dlpack)
        self.assertNotIn(int(onnxl.TensorProto.STRING), dlpack)
        self.assertNotIn(int(onnxl.TensorProto.BFLOAT16), dlpack)

    def test_dlpack_conversion_is_zero_copy(self):
        # Standard dtypes take the DLPack path: the resulting array shares the
        # tensor's buffer (``base`` is set) and matches shape/dtype/values.
        expected = np.arange(6, dtype=np.float32).reshape(2, 3)
        out = self._evaluator._cpp_tensor_to_numpy(
            self._make_tensor(onnxl.TensorProto.FLOAT, expected)
        )
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (2, 3))
        self.assertIsNotNone(out.base)
        np.testing.assert_array_equal(out, expected)

    def test_dlpack_conversion_various_dtypes(self):
        cases = [
            (onnxl.TensorProto.DOUBLE, np.array([1.5, 2.5], dtype=np.float64)),
            (onnxl.TensorProto.INT64, np.array([[1, 2], [3, 4]], dtype=np.int64)),
            (onnxl.TensorProto.UINT8, np.array([1, 2, 3], dtype=np.uint8)),
            (onnxl.TensorProto.BOOL, np.array([True, False, True])),
        ]
        for dtype_enum, array in cases:
            with self.subTest(dtype=dtype_enum):
                out = self._evaluator._cpp_tensor_to_numpy(self._make_tensor(dtype_enum, array))
                self.assertEqual(out.dtype, array.dtype)
                np.testing.assert_array_equal(out, array)

    def test_numpy_to_cpp_tensor_calls_ascontiguousarray_only_when_needed(self):
        contiguous = np.arange(6, dtype=np.float32).reshape(2, 3)
        non_contiguous = contiguous.T

        with (
            unittest.mock.patch.object(
                self._evaluator.np,
                "ascontiguousarray",
                wraps=self._evaluator.np.ascontiguousarray,
            ) as mocked_contiguous,
            unittest.mock.patch.object(
                self._evaluator._runtime,
                "tensor_from_numpy",
                wraps=self._evaluator._runtime.tensor_from_numpy,
            ) as mocked_from_numpy,
        ):
            self._evaluator._numpy_to_cpp_tensor("x", contiguous, copy=False)
            self.assertEqual(mocked_contiguous.call_count, 0)
            self.assertEqual(mocked_from_numpy.call_args.kwargs.get("copy"), False)
            self._evaluator._numpy_to_cpp_tensor("x", non_contiguous, copy=False)
            self.assertEqual(mocked_contiguous.call_count, 1)
            self.assertEqual(mocked_from_numpy.call_args.kwargs.get("copy"), True)

    def test_numpy_to_cpp_tensor_scalar_input(self):
        scalar = np.array(2, dtype=np.int64)
        with unittest.mock.patch.object(
            self._evaluator._runtime,
            "tensor_from_numpy",
            wraps=self._evaluator._runtime.tensor_from_numpy,
        ) as mocked_from_numpy:
            tensor = self._evaluator._numpy_to_cpp_tensor("x", scalar, copy=False)
        self.assertEqual(mocked_from_numpy.call_args.kwargs.get("copy"), True)
        out = self._evaluator._cpp_tensor_to_numpy(tensor)
        self.assertEqual(out.shape, ())
        self.assertEqual(out.dtype, np.int64)
        self.assertEqual(out.item(), 2)

    def test_bfloat16_uses_ml_dtypes_fallback(self):
        # bfloat16 has no stock NumPy dtype, so it bypasses the DLPack path and
        # is reinterpreted as ``ml_dtypes.bfloat16``.
        ml_dtypes = import_or_skip("ml_dtypes", "bfloat16")
        expected = np.array([1.5, -2.5, 3.0], dtype=ml_dtypes)
        raw = expected.view(np.uint8).ravel()
        t = self._rt.tensor_from_numpy("x", int(onnxl.TensorProto.BFLOAT16), [3], raw)
        out = self._evaluator._cpp_tensor_to_numpy(t)
        self.assertEqual(out.dtype, ml_dtypes)
        np.testing.assert_array_equal(out, expected)

    def test_requested_view_output_survives_the_next_run(self):
        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node("Abs", ["X"], ["t"]),
                    oh.make_node("Identity", ["t"], ["a"]),
                    oh.make_node("Neg", ["a"], ["Y"]),
                ],
                "view",
                [oh.make_tensor_value_info("X", TensorProto.FLOAT, [3])],
                [oh.make_tensor_value_info("Y", TensorProto.FLOAT, [3])],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
        )
        session = ReferenceEvaluator(model)
        (first,) = session.run(["a"], {"X": np.array([-1, -2, -3], dtype=np.float32)})
        session.run(["a"], {"X": np.array([-7, -8, -9], dtype=np.float32)})
        self.assertEqualArray(np.array([1, 2, 3], dtype=np.float32), first)


class TestReferenceEvaluatorCustomKernels(ExtTestCase):
    """Tests for :meth:`ReferenceEvaluator.register_custom_kernel`."""

    _CUSTOM_MODEL_SRC = (
        '<ir_version: 10, opset_import: ["" : 18, "my.domain" : 1]>\n'
        "agraph (float[3] x) => (float[3] y) {\n"
        "  y = my.domain.Square(x)\n"
        "}\n"
    )

    def test_custom_kernel_basic(self):
        model = parser.parse_model(self._CUSTOM_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        sess.register_custom_kernel("my.domain", "Square", lambda node, x: x * x)
        x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)
        (y,) = sess.run(None, {"x": x})
        np.testing.assert_array_equal(y, x * x)

    def test_custom_kernel_called_each_run(self):
        # The custom kernel is dispatched on every run() call; verify by
        # using a stateful counter callable.
        model = parser.parse_model(self._CUSTOM_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        calls = []

        def kernel(node, x):
            calls.append(x.shape)
            return x + 1

        sess.register_custom_kernel("my.domain", "Square", kernel)
        sess.run(None, {"x": np.zeros(3, dtype=np.float32)})
        sess.run(None, {"x": np.zeros(3, dtype=np.float32)})
        self.assertEqual(len(calls), 2)

    def test_custom_kernel_overrides_builtin(self):
        # Registering a custom kernel for an existing built-in op overrides it.
        src = (
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[3] x) => (float[3] y) { y = Abs(x) }\n"
        )
        sess = ReferenceEvaluator(parser.parse_model(src))
        sess.register_custom_kernel("", "Abs", lambda node, x: x + 100.0)
        (y,) = sess.run(None, {"x": np.array([-1.0, 2.0, -3.5], dtype=np.float32)})
        np.testing.assert_array_equal(y, np.array([99.0, 102.0, 96.5], dtype=np.float32))

    def test_custom_kernel_registered_after_run(self):
        # Replacement affects future resolutions, never a prepared session.
        model = parser.parse_model(self._CUSTOM_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)

        sess.register_custom_kernel("my.domain", "Square", lambda node, v: v * v)
        (first,) = sess.run(None, {"x": x})
        np.testing.assert_array_equal(first, x * x)

        sess.register_custom_kernel("my.domain", "Square", lambda node, v: v + 1.0)
        (second,) = sess.run(None, {"x": x})
        np.testing.assert_array_equal(second, x * x)

        fresh = ReferenceEvaluator(model)
        fresh.register_custom_kernel("my.domain", "Square", lambda node, v: v + 1.0)
        (updated,) = fresh.run(None, {"x": x})
        np.testing.assert_array_equal(updated, x + 1.0)

    def test_custom_kernel_shape_changes_keep_resolved_callback(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18, "my.domain" : 1]>'
            "agraph (float[N,20] x) => (float[N,20] y) { y = my.domain.Square(x) }"
        )
        for global_scope in (False, True):
            with self.subTest(global_scope=global_scope):
                sess = ReferenceEvaluator(model)
                seen_nodes = []

                def square(node, x):
                    seen_nodes.append(node)
                    return x * x

                register = (
                    ReferenceEvaluator.register_custom_kernel_global
                    if global_scope
                    else sess.register_custom_kernel
                )
                register("my.domain", "Square", square)
                try:
                    for batch in (1, 100, 10):
                        x = np.full((batch, 20), 2, dtype=np.float32)
                        (y,) = sess.run(None, {"x": x})
                        np.testing.assert_array_equal(y, x * x)
                        register("my.domain", "Square", lambda node, x: x + 10)
                    self.assertEqual(len(seen_nodes), 3)
                    self.assertTrue(all(node is seen_nodes[0] for node in seen_nodes))
                finally:
                    if global_scope:
                        ReferenceEvaluator.unregister_custom_kernel_global("my.domain", "Square")

    def test_custom_kernel_multi_output(self):
        src = (
            '<ir_version: 10, opset_import: ["" : 18, "my.domain" : 1]>\n'
            "agraph (float[3] x) => (float[3] a, float[3] b) {\n"
            "  a, b = my.domain.Split2(x)\n"
            "}\n"
        )
        sess = ReferenceEvaluator(parser.parse_model(src))
        sess.register_custom_kernel("my.domain", "Split2", lambda node, x: (x + 1, x - 1))
        a, b = sess.run(None, {"x": np.array([1.0, 2.0, 3.0], dtype=np.float32)})
        np.testing.assert_array_equal(a, np.array([2.0, 3.0, 4.0], dtype=np.float32))
        np.testing.assert_array_equal(b, np.array([0.0, 1.0, 2.0], dtype=np.float32))

    def test_custom_kernel_reads_attributes(self):
        # The callback receives the NodeProto, so it can inspect attributes.
        src = (
            '<ir_version: 10, opset_import: ["" : 18, "my.domain" : 1]>\n'
            "agraph (float[3] x) => (float[3] y) {\n"
            "  y = my.domain.Scale<factor = 3.0>(x)\n"
            "}\n"
        )
        sess = ReferenceEvaluator(parser.parse_model(src))

        def scale(node, x):
            attr = next(a for a in node.attribute if str(a.name) == "factor")
            return x * float(attr.f)

        sess.register_custom_kernel("my.domain", "Scale", scale)
        (y,) = sess.run(None, {"x": np.array([1.0, 2.0, 3.0], dtype=np.float32)})
        np.testing.assert_array_equal(y, np.array([3.0, 6.0, 9.0], dtype=np.float32))

    def test_custom_kernel_wrong_output_count_raises(self):
        model = parser.parse_model(self._CUSTOM_MODEL_SRC)
        sess = ReferenceEvaluator(model)
        sess.register_custom_kernel("my.domain", "Square", lambda node, x: (x, x))
        with self.assertRaises(ValueError) as ctx:
            sess.run(None, {"x": np.zeros(3, dtype=np.float32)})
        self.assertIn("returned 2 output", str(ctx.exception))

    def test_custom_kernel_chained_with_builtins(self):
        # Mix a custom op with built-in ops in the same graph.
        src = (
            '<ir_version: 10, opset_import: ["" : 18, "my.domain" : 1]>\n'
            "agraph (float[3] x) => (float[3] y) {\n"
            "  t = my.domain.Square(x)\n"
            "  y = Add(t, x)\n"
            "}\n"
        )
        sess = ReferenceEvaluator(parser.parse_model(src))
        sess.register_custom_kernel("my.domain", "Square", lambda node, x: x * x)
        x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        (y,) = sess.run(None, {"x": x})
        np.testing.assert_array_equal(y, x * x + x)


class TestReferenceEvaluatorUnregisterCustomKernels(ExtTestCase):
    """Tests for :meth:`ReferenceEvaluator.unregister_custom_kernel`."""

    def test_unregister_restores_builtin(self):
        # Unregistering restores the original only for future resolutions.
        src = (
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[3] x) => (float[3] y) { y = Abs(x) }\n"
        )
        sess = ReferenceEvaluator(parser.parse_model(src))
        x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)

        sess.register_custom_kernel("", "Abs", lambda node, v: v + 100.0)
        (overridden,) = sess.run(None, {"x": x})
        np.testing.assert_array_equal(overridden, x + 100.0)

        self.assertTrue(sess.unregister_custom_kernel("", "Abs"))
        (retained,) = sess.run(None, {"x": x})
        np.testing.assert_array_equal(retained, x + 100.0)
        fresh = ReferenceEvaluator(parser.parse_model(src))
        (restored,) = fresh.run(None, {"x": x})
        np.testing.assert_array_equal(restored, np.abs(x))

    def test_unregister_returns_false_when_absent(self):
        src = (
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[3] x) => (float[3] y) { y = Abs(x) }\n"
        )
        sess = ReferenceEvaluator(parser.parse_model(src))
        self.assertFalse(sess.unregister_custom_kernel("", "Abs"))
        self.assertFalse(sess.unregister_custom_kernel("my.domain", "Missing"))

    def test_unregister_domain_normalisation(self):
        # The empty domain is normalised to "ai.onnx", so a kernel registered
        # with "" can be unregistered with "ai.onnx" and vice versa.
        src = (
            '<ir_version: 10, opset_import: ["" : 18]>\n'
            "agraph (float[3] x) => (float[3] y) { y = Abs(x) }\n"
        )
        sess = ReferenceEvaluator(parser.parse_model(src))
        sess.register_custom_kernel("", "Abs", lambda node, v: v + 1.0)
        self.assertTrue(sess.unregister_custom_kernel("ai.onnx", "Abs"))
        (restored,) = sess.run(None, {"x": np.array([-1.0, 2.0, -3.5], dtype=np.float32)})
        np.testing.assert_array_equal(restored, np.array([1.0, 2.0, 3.5], dtype=np.float32))

    def test_unregister_removes_user_domain_kernel(self):
        # New resolutions fail after removal; the prepared adapter stays alive.
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18, "my.domain" : 1]>\n'
            "agraph (float[3] x) => (float[3] y) {\n"
            "  y = my.domain.Square(x)\n"
            "}\n"
        )
        sess = ReferenceEvaluator(model)
        sess.register_custom_kernel("my.domain", "Square", lambda node, v: v * v)
        x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)
        (y,) = sess.run(None, {"x": x})
        np.testing.assert_array_equal(y, x * x)

        self.assertTrue(sess.unregister_custom_kernel("my.domain", "Square"))
        (retained,) = sess.run(None, {"x": x})
        np.testing.assert_array_equal(retained, x * x)
        with self.assertRaises(ValueError) as ctx:
            ReferenceEvaluator(model).run(None, {"x": x})
        self.assertIn("unsupported op_type", str(ctx.exception))


class TestReferenceEvaluatorGlobalCustomKernels(ExtTestCase):
    """Tests for :meth:`ReferenceEvaluator.register_custom_kernel_global`."""

    _CUSTOM_MODEL_SRC = (
        '<ir_version: 10, opset_import: ["" : 18, "my.domain" : 1]>\n'
        "agraph (float[3] x) => (float[3] y) {\n"
        "  y = my.domain.Square(x)\n"
        "}\n"
    )

    def test_global_custom_kernel_seen_by_new_evaluator(self):
        # A globally registered kernel is picked up by any evaluator created
        # after the registration, without registering it on that evaluator.
        ReferenceEvaluator.register_custom_kernel_global(
            "my.domain", "Square", lambda node, x: x * x
        )
        try:
            model = parser.parse_model(self._CUSTOM_MODEL_SRC)
            sess = ReferenceEvaluator(model)
            x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)
            (y,) = sess.run(None, {"x": x})
            np.testing.assert_array_equal(y, x * x)
        finally:
            unregistered = ReferenceEvaluator.unregister_custom_kernel_global(
                "my.domain", "Square"
            )
        self.assertTrue(unregistered)
        # A second unregister finds nothing to remove.
        self.assertFalse(
            ReferenceEvaluator.unregister_custom_kernel_global("my.domain", "Square")
        )
        # After unregistering, a fresh evaluator fails on the unknown op again.
        sess2 = ReferenceEvaluator(parser.parse_model(self._CUSTOM_MODEL_SRC))
        with self.assertRaises(ValueError) as ctx:
            sess2.run(None, {"x": np.array([1.0, 2.0, 3.0], dtype=np.float32)})
        self.assertIn("unsupported op_type", str(ctx.exception))

    def test_per_session_kernel_overrides_global(self):
        ReferenceEvaluator.register_custom_kernel_global(
            "my.domain", "Square", lambda node, x: x * x
        )
        try:
            model = parser.parse_model(self._CUSTOM_MODEL_SRC)
            sess = ReferenceEvaluator(model)
            # A per-session registration for the same key wins over the global.
            sess.register_custom_kernel("my.domain", "Square", lambda node, x: x + 1.0)
            x = np.array([-1.0, 2.0, -3.5], dtype=np.float32)
            (y,) = sess.run(None, {"x": x})
            np.testing.assert_array_equal(y, x + 1.0)
        finally:
            unregistered = ReferenceEvaluator.unregister_custom_kernel_global(
                "my.domain", "Square"
            )
        self.assertTrue(unregistered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
