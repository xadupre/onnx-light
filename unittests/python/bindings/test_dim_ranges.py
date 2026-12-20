import unittest

import numpy as np

import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.ext_test_case import ExtTestCase, import_or_skip
from onnx_light.onnx import StringStringEntryProto, TensorProto
from onnx_light.onnx.checker import ValidationError, check_graph, check_model


def _float_info(name, shape):
    return oh.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def _model(graph, **kwargs):
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)], **kwargs)


def _metadata(scope, field, value):
    entry = StringStringEntryProto()
    entry.key = f"onnx_light.dim.{field}"
    entry.value = value
    scope.metadata_props.append(entry)


class TestDimRanges(ExtTestCase):
    def test_metadata(self):
        graph = oh.make_graph(
            [oh.make_node("Identity", ["X"], ["Y"])],
            "identity",
            [_float_info("X", ["n.with.dot"])],
            [_float_info("Y", ["n.with.dot"])],
        )
        self.assertEqual(oh.get_dim_ranges(graph), {})
        oh.set_dim_range(graph, "n.with.dot", min=1, max=64, hint_max=32)
        self.assertEqual(oh.get_dim_ranges(graph), {"n.with.dot": (1, 64, 32)})
        with self.assertRaises(ValueError):
            oh.set_dim_range(graph, "n.with.dot", max=4, hint_max=5)
        self.assertEqual(oh.get_dim_ranges(graph), {"n.with.dot": (1, 64, 32)})
        oh.set_dim_range(graph, "n.with.dot", hint_max=16)
        self.assertEqual(oh.get_dim_ranges(graph), {"n.with.dot": (0, None, 16)})
        check_model(_model(graph))

    def test_invalid_metadata(self):
        for entries in (
            [("min.N", "-1")],
            [("max.N", "6.4")],
            [("max.N", str(2**63))],
            [("max.N", "3"), ("min.N", "4")],
            [("max.N", "3"), ("hint_max.N", "4")],
            [("max.N", "3"), ("max.N", "4")],
            [("max.unknown", "4")],
        ):
            with self.subTest(entries=entries):
                graph = oh.make_graph([], "identity", [_float_info("X", ["N"])], [])
                for field, value in entries:
                    _metadata(graph, field, value)
                with self.assertRaises(ValueError):
                    oh.get_dim_ranges(graph)
                with self.assertRaises(ValidationError):
                    check_graph(graph)
                with self.assertRaises(ValidationError):
                    check_model(_model(graph))

    def test_subgraph_narrowing(self):
        def branch(name):
            return oh.make_graph(
                [oh.make_node("Identity", ["X"], [name])],
                name,
                [],
                [_float_info(name, ["N"])],
                value_info=[_float_info("X", ["N"])],
            )

        def model_with_bound(bound):
            then = branch("short")
            oh.set_dim_range(then, "N", max=bound)
            graph = oh.make_graph(
                [
                    oh.make_node(
                        "If", ["cond"], ["Y"], then_branch=then, else_branch=branch("long")
                    )
                ],
                "branching",
                [
                    oh.make_tensor_value_info("cond", TensorProto.BOOL, []),
                    _float_info("X", ["N"]),
                ],
                [_float_info("Y", ["N"])],
            )
            oh.set_dim_range(graph, "N", min=1, max=8, hint_max=6)
            return _model(graph)

        model = model_with_bound(4)
        check_model(model)
        with self.assertRaisesRegex(ValidationError, "widens"):
            check_model(model_with_bound(9))
        runtime = import_or_skip("onnx_light.onnx_py._onnxpykernels", "runtime")
        session, context = runtime.RuntimeSession(model), runtime.RuntimeContext()
        context.put("X", runtime.tensor_from_proto(onh.from_array(np.ones(6, np.float32))))
        context.put("cond", runtime.tensor_from_proto(onh.from_array(np.array(False))))
        session.run(context)
        context.put("cond", runtime.tensor_from_proto(onh.from_array(np.array(True))))
        with self.assertRaisesRegex(ValueError, "declared range"):
            session.run(context)

    def test_function_scope(self):
        function = oh.make_function(
            "custom",
            "Copy",
            ["A"],
            ["B"],
            [oh.make_node("Identity", ["A"], ["B"])],
            [oh.make_opsetid("", 18)],
            value_info=[_float_info("A", ["N"]), _float_info("B", ["N"])],
        )
        oh.set_dim_range(function, "N", max=4)
        graph = oh.make_graph(
            [oh.make_node("Copy", ["X"], ["Y"], domain="custom")],
            "call",
            [_float_info("X", ["N"])],
            [_float_info("Y", ["N"])],
        )
        oh.set_dim_range(graph, "N", max=2)
        model = oh.make_model(
            graph,
            functions=[function],
            opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("custom", 1)],
        )
        check_model(model)
        from onnx_light.onnx_core.graph_builder import GraphBuilder

        builder = GraphBuilder(model)
        self.assertTrue(builder.shapes.has_less_equal_constraint("N", "2"))
        exported = builder.to_onnx()
        self.assertEqual(oh.get_dim_ranges(exported.graph), {"N": (0, 2, None)})
        self.assertEqual(oh.get_dim_ranges(exported.functions[0]), {"N": (0, 4, None)})
        oh.set_dim_range(model.functions[0], "N", max=1)
        runtime = import_or_skip("onnx_light.onnx_py._onnxpykernels", "runtime")
        session, context = runtime.RuntimeSession(model), runtime.RuntimeContext()
        context.put("X", runtime.tensor_from_proto(onh.from_array(np.ones(2, np.float32))))
        with self.assertRaisesRegex(ValueError, "declared range"):
            session.run(context)

    def test_roundtrip_preserves_ranged_output_and_intermediate(self):
        from onnx_light.onnx_core.graph_builder import GraphBuilder

        for intermediate in (False, True):
            with self.subTest(intermediate=intermediate):
                nodes = [oh.make_node("Identity", ["X"], ["T" if intermediate else "Y"])]
                if intermediate:
                    nodes.append(oh.make_node("ReduceSum", ["T"], ["Y"], keepdims=0))
                output = _float_info("Y", [] if intermediate else ["N"])
                value_info = [_float_info("T", ["N"])] if intermediate else []
                graph = oh.make_graph(
                    nodes, "graph", [_float_info("X", ["M"])], [output], value_info=value_info
                )
                function = oh.make_function(
                    "custom",
                    "Copy",
                    ["X"],
                    ["Y"],
                    nodes,
                    [oh.make_opsetid("", 18)],
                    value_info=[_float_info("X", ["M"]), output, *value_info],
                )
                oh.set_dim_range(graph, "N", max=64)
                oh.set_dim_range(function, "N", max=64)
                model = oh.make_model(
                    graph,
                    functions=[function],
                    opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("custom", 1)],
                )
                for _ in range(2):
                    builder = GraphBuilder(model)
                    annotation = oh.make_tensor_value_info("X", TensorProto.DOUBLE, ["K"])
                    builder.update_input(annotation)
                    builder.get_local_function("Copy", "custom").update_input(annotation)
                    model = builder.to_onnx()
                    check_model(model)
                    self.assertEqual(
                        model.graph.output[0].type.tensor_type.elem_type, TensorProto.DOUBLE
                    )
                    graph_values = model.graph.value_info if intermediate else model.graph.output
                    function_values = model.functions[0].value_info
                    name = "T" if intermediate else "Y"
                    for values in (graph_values, function_values):
                        value = next(value for value in values if value.name == name)
                        self.assertEqual(value.type.tensor_type.shape.dim[0].dim_param, "N")
                        self.assertEqual(value.type.tensor_type.elem_type, TensorProto.DOUBLE)

    def test_refresh_ranged_shape_axes(self):
        from onnx_light.onnx_core.graph_builder import GraphBuilder

        node = oh.make_node("Identity", ["X"], ["Y"])
        output = _float_info("Y", ["N", 3])
        graph = oh.make_graph([node], "g", [_float_info("X", ["M", 3])], [output])
        function = oh.make_function(
            "custom",
            "Copy",
            ["X"],
            ["Y"],
            [node],
            [oh.make_opsetid("", 18)],
            value_info=[_float_info("X", ["M", 3]), output],
        )
        oh.set_dim_range(graph, "N", max=64)
        oh.set_dim_range(function, "N", max=64)
        model = oh.make_model(
            graph,
            functions=[function],
            opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("custom", 1)],
        )
        builder = GraphBuilder(model)
        annotation = oh.make_tensor_value_info("X", TensorProto.DOUBLE, ["M", 4])
        builder.update_input(annotation)
        builder.get_local_function("Copy", "custom").update_input(annotation)
        model = builder.to_onnx()
        check_model(model)
        function_output = next(
            value for value in model.functions[0].value_info if value.name == "Y"
        )
        for value in (model.graph.output[0], function_output):
            tensor = value.type.tensor_type
            self.assertEqual(tensor.elem_type, TensorProto.DOUBLE)
            self.assertEqual(tensor.shape.dim[0].dim_param, "N")
            self.assertEqual(tensor.shape.dim[1].dim_value, 4)
        with self.assertRaisesRegex(ValueError, "rank change"):
            builder.update_input(oh.make_tensor_value_info("X", TensorProto.FLOAT, ["M"]))

    def test_prune_preserves_ranged_annotation(self):
        from onnx_light.onnx_core.graph_builder import GraphBuilder

        graph = oh.make_graph(
            [
                oh.make_node("Identity", ["X"], ["T"]),
                oh.make_node("ReduceSum", ["X"], ["Y"], keepdims=0),
            ],
            "g",
            [_float_info("X", ["M"])],
            [_float_info("Y", [])],
            value_info=[_float_info("T", ["N"])],
        )
        oh.set_dim_range(graph, "N", max=64)
        builder = GraphBuilder(_model(graph))
        self.assertEqual(builder.remove_unused_nodes(), 1)
        model = builder.to_onnx()
        for _ in range(3):
            check_model(model)
            self.assertEqual(oh.get_dim_ranges(model.graph)["N"], (0, 64, None))
            value = next(value for value in model.graph.value_info if value.name == "T")
            self.assertEqual(value.type.tensor_type.shape.dim[0].dim_param, "N")
            model.graph.value_info.append(_float_info("stale", ["unbounded"]))
            builder = GraphBuilder(model)
            self.assertFalse(builder.has_name("T"))
            self.assertFalse(builder.has_shape("T"))
            model = builder.to_onnx()
            self.assertNotIn("stale", [value.name for value in model.graph.value_info])

    def test_refresh_ranged_sequence_outputs(self):
        from onnx_light.onnx_core.graph_builder import GraphBuilder

        for op_type, optional in (
            ("Identity", False),
            ("Identity", True),
            ("SequenceConstruct", False),
        ):
            with self.subTest(op_type=op_type, optional=optional):

                def sequence_info(name, dtype, shape):
                    info = oh.make_tensor_sequence_value_info(name, dtype, shape)
                    if optional:
                        return oh.make_value_info(name, oh.make_optional_type_proto(info.type))
                    return info

                input_info = (
                    oh.make_tensor_value_info if op_type == "SequenceConstruct" else sequence_info
                )
                x = input_info("X", TensorProto.FLOAT, ["M", 5])
                y = sequence_info("Y", TensorProto.FLOAT, ["N", 3])
                node = oh.make_node(op_type, ["X"], ["Y"])
                graph = oh.make_graph([node], "g", [x], [y])
                function = oh.make_function(
                    "custom",
                    "Copy",
                    ["X"],
                    ["Y"],
                    [node],
                    [oh.make_opsetid("", 18)],
                    value_info=[x, y],
                )
                oh.set_dim_range(graph, "N", max=64)
                oh.set_dim_range(function, "N", max=32)
                builder = GraphBuilder(_model(graph, functions=[function]))
                initial = builder.build_graph().output[0].type
                if optional:
                    initial = initial.optional_type.elem_type
                self.assertEqual(
                    initial.sequence_type.elem_type.tensor_type.shape.dim[1].dim_value, 5
                )

                annotation = input_info("X", TensorProto.DOUBLE, ["K", 4])
                builder.update_input(annotation)
                builder.get_local_function("Copy", "custom").update_input(annotation)

                model = builder.to_onnx()
                check_model(model)
                function_output = next(v for v in model.functions[0].value_info if v.name == "Y")
                for value in (model.graph.output[0], function_output):
                    tp = value.type.optional_type.elem_type if optional else value.type
                    tensor = tp.sequence_type.elem_type.tensor_type
                    self.assertEqual(tensor.elem_type, TensorProto.DOUBLE)
                    self.assertEqual(tensor.shape.dim[0].dim_param, "N")
                    self.assertEqual(tensor.shape.dim[1].dim_value, 4)
                self.assertEqual(oh.get_dim_ranges(model.graph), {"N": (0, 64, None)})
                self.assertEqual(oh.get_dim_ranges(model.functions[0]), {"N": (0, 32, None)})

    def test_shape_writeback_preserves_ranged_dimensions(self):
        from onnx_light.onnx_core.shape_inference import infer_shapes_model

        intermediate = _float_info("T", ["N", 3])
        for key, value in (("max", "5"), ("custom", "kept")):
            entry = StringStringEntryProto()
            entry.key = key
            entry.value = value
            intermediate.metadata_props.append(entry)
        graph = oh.make_graph(
            [oh.make_node("Identity", ["X"], ["T"]), oh.make_node("Identity", ["T"], ["Y"])],
            "g",
            [oh.make_tensor_value_info("X", TensorProto.DOUBLE, ["M", 4])],
            [_float_info("Y", ["P", 3])],
            value_info=[intermediate],
        )
        oh.set_dim_range(graph, "N", max=64)
        oh.set_dim_range(graph, "P", max=32)
        model = _model(graph)
        infer_shapes_model(model)
        check_model(model)
        for value, name in ((model.graph.value_info[0], "N"), (model.graph.output[0], "P")):
            tensor = value.type.tensor_type
            self.assertEqual(tensor.elem_type, TensorProto.DOUBLE)
            self.assertEqual(tensor.shape.dim[0].dim_param, name)
            self.assertEqual(tensor.shape.dim[1].dim_value, 4)
        metadata = {entry.key: entry.value for entry in model.graph.value_info[0].metadata_props}
        self.assertNotIn("max", metadata)
        self.assertEqual(metadata["custom"], "kept")

        for op_type, input_info, shapes in (
            ("Identity", oh.make_tensor_sequence_value_info, [["M", 4]]),
            ("SequenceConstruct", oh.make_tensor_value_info, [["M", 4]]),
            ("SequenceConstruct", oh.make_tensor_value_info, [[2, 4], [3, 4]]),
        ):
            with self.subTest(op_type=op_type, shapes=shapes):
                names = [f"X{i}" for i in range(len(shapes))]
                sequence = oh.make_graph(
                    [oh.make_node(op_type, names, ["Y"])],
                    "sequence",
                    [
                        input_info(name, TensorProto.DOUBLE, shape)
                        for name, shape in zip(names, shapes)
                    ],
                    [oh.make_tensor_sequence_value_info("Y", TensorProto.FLOAT, ["N", 3])],
                )
                oh.set_dim_range(sequence, "N", max=64)
                model = _model(sequence)
                infer_shapes_model(model)
                tensor = model.graph.output[0].type.sequence_type.elem_type.tensor_type
                self.assertEqual(tensor.elem_type, TensorProto.DOUBLE)
                self.assertEqual(tensor.shape.dim[0].dim_param, "N")
                self.assertEqual(tensor.shape.dim[1].dim_value, 4)

        incompatible = oh.make_graph(
            [oh.make_node("Identity", ["X"], ["Y"])],
            "incompatible",
            [_float_info("X", ["M"])],
            [oh.make_tensor_sequence_value_info("Y", TensorProto.FLOAT, ["N"])],
        )
        oh.set_dim_range(incompatible, "N", max=64)
        with self.assertRaisesRegex(ValueError, "value type change"):
            infer_shapes_model(_model(incompatible))

    def test_nested_shape_inference_range_scopes(self):
        from onnx_light.onnx_core.shape_inference import infer_shapes_model

        def make_model(op_type, bound):
            if op_type == "Loop":
                body = oh.make_graph(
                    [
                        oh.make_node("Identity", ["cond_in"], ["cond_out"]),
                        oh.make_node("Identity", ["state"], ["state_out"]),
                    ],
                    "body",
                    [
                        oh.make_tensor_value_info("iteration", TensorProto.INT64, []),
                        oh.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
                        _float_info("state", ["N"]),
                    ],
                    [
                        oh.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
                        _float_info("state_out", ["N"]),
                    ],
                )
                inputs = [
                    oh.make_tensor_value_info("trip", TensorProto.INT64, []),
                    oh.make_tensor_value_info("cond", TensorProto.BOOL, []),
                    _float_info("X", ["N"]),
                ]
                node_inputs, node_outputs = ["trip", "cond", "X"], ["Y"]
                outputs = [_float_info("Y", ["N"])]
                kwargs = {}
            elif op_type == "Scan":
                body = oh.make_graph(
                    [
                        oh.make_node("Identity", ["state"], ["state_out"]),
                        oh.make_node("Identity", ["element"], ["element_out"]),
                    ],
                    "body",
                    [_float_info("state", ["N"]), _float_info("element", ["N"])],
                    [_float_info("state_out", ["N"]), _float_info("element_out", ["N"])],
                )
                inputs = [_float_info("X", ["N"]), _float_info("S", [2, "N"])]
                node_inputs, node_outputs = ["X", "S"], ["Y", "Z"]
                outputs = [_float_info("Y", ["N"]), _float_info("Z", [2, "N"])]
                kwargs = {"num_scan_inputs": 1}
            else:
                body = oh.make_graph(
                    [oh.make_node("Identity", ["element"], ["element_out"])],
                    "body",
                    [_float_info("element", ["N"])],
                    [_float_info("element_out", ["N"])],
                )
                inputs = [oh.make_tensor_sequence_value_info("X", TensorProto.FLOAT, ["N"])]
                node_inputs, node_outputs = ["X"], ["Y"]
                outputs = [oh.make_tensor_sequence_value_info("Y", TensorProto.FLOAT, ["N"])]
                kwargs = {}
            oh.set_dim_range(body, "N", max=bound)
            node = oh.make_node(op_type, node_inputs, node_outputs, body=body, **kwargs)
            graph = oh.make_graph([node], "g", inputs, outputs)
            oh.set_dim_range(graph, "N", max=8)
            return _model(graph)

        for op_type in ("Loop", "Scan", "SequenceMap"):
            with self.subTest(op_type=op_type):
                infer_shapes_model(make_model(op_type, 4))
                with self.assertRaisesRegex(ValueError, "widens"):
                    infer_shapes_model(make_model(op_type, 9))

    def test_lora_zero_rank_and_hint_overflow(self):
        graph = oh.make_graph(
            [
                oh.make_node("MatMul", ["X", "A"], ["hidden"]),
                oh.make_node("MatMul", ["hidden", "B"], ["correction"]),
                oh.make_node("Add", ["base", "correction"], ["Y"]),
            ],
            "lora",
            [
                _float_info("X", ["S", 3]),
                _float_info("A", [3, "R"]),
                _float_info("B", ["R", 2]),
                _float_info("base", ["S", 2]),
            ],
            [_float_info("Y", ["S", 2])],
        )
        oh.set_dim_range(graph, "R", max=4)
        oh.set_dim_range(graph, "S", min=1, hint_max=1024)
        runtime = import_or_skip("onnx_light.onnx_py._onnxpykernels", "runtime")
        session, context = runtime.RuntimeSession(_model(graph)), runtime.RuntimeContext()

        def run(length, rank):
            values = {
                "X": np.ones((length, 3), np.float32),
                "A": np.ones((3, rank), np.float32),
                "B": np.ones((rank, 2), np.float32),
                "base": np.ones((length, 2), np.float32),
            }
            for name, value in values.items():
                context.put(name, runtime.tensor_from_proto(onh.from_array(value)))
            session.run(context)
            expected = values["base"] + (values["X"] @ values["A"]) @ values["B"]
            return expected

        for length, rank in ((2, 2), (2, 0), (2, 2), (1024, 2), (1025, 2)):
            with self.subTest(length=length, rank=rank):
                before = context.dim_hint_overflows
                expected = run(length, rank)
                actual = np.frombuffer(context.get("Y").raw_data(), dtype=np.float32)
                np.testing.assert_array_equal(actual.reshape(expected.shape), expected)
                self.assertEqual(context.dim_preallocated_bytes, 1024 * 2 * 4)
                self.assertEqual(context.dim_hint_overflows > before, length > 1024)
        with self.assertRaisesRegex(ValueError, "dimension 'R'"):
            run(2, 5)
        with self.assertRaisesRegex(ValueError, "dimension 'S'"):
            run(0, 2)


if __name__ == "__main__":
    unittest.main()
