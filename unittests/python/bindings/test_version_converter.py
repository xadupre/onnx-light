# source: https://github.com/onnx/onnx/blob/main/onnx/test/version_converter_test.py
from __future__ import annotations

import struct
import unittest

import numpy as np

import onnx_light.onnx as onnxl
import onnx_light.onnx.helper as oh
import onnx_light.onnx.checker as checker
import onnx_light.onnx.version_converter as version_converter
from onnx_light.ext_test_case import ExtTestCase, import_or_skip


class TestVersionConverter(ExtTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from onnx_light.onnx.defs import register_onnx_operator_set_schema

        register_onnx_operator_set_schema()

    def _converted(
        self,
        graph: onnxl.GraphProto,
        initial_version: onnxl.OperatorSetIdProto,
        target_version: int,
    ) -> onnxl.ModelProto:
        """Builds a model, converts it and checks the result."""
        orig_model = oh.make_model(
            graph, producer_name="onnx-test", opset_imports=[initial_version]
        )
        converted_model = version_converter.convert_version(orig_model, target_version)
        checker.check_model(converted_model)
        return converted_model

    @staticmethod
    def _local_function_model(
        function, version, output_shape=(2,), elem_type=onnxl.TensorProto.FLOAT
    ):
        """Builds a model calling a local function."""
        graph = oh.make_graph(
            [
                oh.make_node(
                    function.name,
                    ["x"],
                    ["y"],
                    domain=function.domain,
                    overload=function.overload,
                )
            ],
            "local_function",
            [oh.make_tensor_value_info("x", elem_type, [2])],
            [oh.make_tensor_value_info("y", elem_type, output_shape)],
        )
        return oh.make_model(
            graph,
            opset_imports=[
                oh.make_operatorsetid("", version),
                oh.make_operatorsetid("custom", 1),
            ],
            functions=[function],
        )

    def test_local_functions_preserved(self):
        relu = oh.make_function(
            "custom",
            "MyRelu",
            ["X"],
            ["Y"],
            [oh.make_node("Relu", ["X"], ["Y"])],
            [oh.make_operatorsetid("", 14)],
        )
        wrapper = oh.make_function(
            "custom",
            "Wrapper",
            ["X"],
            ["Y"],
            [oh.make_node("MyRelu", ["X"], ["Y"], domain="custom")],
            [oh.make_operatorsetid("", 17), oh.make_operatorsetid("custom", 1)],
            doc_string="A nested local function.",
            overload="float",
            value_info=[oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])],
        )
        unused = oh.make_function(
            "custom",
            "Unused",
            ["X"],
            ["Y"],
            [oh.make_node("External", ["X"], ["Y"], domain="vendor")],
            [oh.make_operatorsetid("vendor", 2)],
        )
        oh.set_metadata_props(wrapper, {"origin": "local"})
        model = self._local_function_model(wrapper, 17)
        model.functions.extend([relu, unused])
        checker.check_model(model)
        before = model.SerializeToString()
        for target in (16, 17, 18):
            with self.subTest(target=target):
                converted = version_converter.convert_version(model, target)
                checker.check_model(converted)
                self.assertEqual(len(converted.functions), 3)
                self.assertEqual(converted.graph.node[0].op_type, "Wrapper")
                self.assertEqual(converted.graph.node[0].domain, "custom")
                self.assertEqual(converted.graph.node[0].overload, "float")
                actual_wrapper, actual_relu, actual_unused = converted.functions
                self.assertEqual(actual_wrapper.node[0].op_type, "MyRelu")
                expected_wrapper = onnxl.FunctionProto()
                expected_wrapper.CopyFrom(wrapper)
                expected_wrapper.opset_import[0].version = target
                self.assertEqual(
                    actual_wrapper.SerializeToString(), expected_wrapper.SerializeToString()
                )
                self.assertEqual(actual_relu.opset_import[0].version, target)
                self.assertEqual(actual_unused.SerializeToString(), unused.SerializeToString())
                self.assertEqual(model.SerializeToString(), before)

    def test_local_function_body_conversion(self):
        for op_type, source, model_version, target, attributes, output_shape in (
            ("Unsqueeze", 12, 12, 13, {"axes": [0]}, [1, 2]),
            ("Pad", 10, 10, 11, {"pads": [1, 1], "mode": "edge"}, [4]),
            ("ReduceMean", 13, 17, 18, {"axes": [0], "keepdims": 0}, []),
        ):
            with self.subTest(op_type=op_type):
                function = oh.make_function(
                    "custom",
                    "Local",
                    ["X"],
                    ["Y"],
                    [oh.make_node(op_type, ["X"], ["Y"], **attributes)],
                    [oh.make_operatorsetid("", source)],
                )
                model = self._local_function_model(function, model_version, output_shape)
                checker.check_model(model)
                before = model.SerializeToString()
                converted = version_converter.convert_version(model, target)
                checker.check_model(converted, full_check=True)
                self.assertEqual(len(converted.functions), 1)
                actual = converted.functions[0]
                self.assertEqual(actual.opset_import[0].version, target)
                self.assertEqual(actual.node[0].op_type, "Constant")
                self.assertEqual(
                    list(actual.node[0].attribute[0].t.int64_data),
                    attributes.get("axes", attributes.get("pads")),
                )
                self.assertEqual(actual.node[-1].op_type, op_type)
                self.assertEqual(len(actual.node[-1].input), 2)
                self.assertEqual(actual.node[-1].input[1], actual.node[0].output[0])
                self.assertEqual(model.SerializeToString(), before)

    def test_local_function_attribute_references(self):
        node = oh.make_node("LeakyRelu", ["X"], ["Y"])
        reference = oh.make_attribute_ref(
            "alpha", onnxl.AttributeProto.FLOAT, ref_attr_name="slope"
        )
        node.attribute.append(reference)
        function = oh.make_function(
            "custom",
            "Local",
            ["X"],
            ["Y"],
            [node],
            [oh.make_operatorsetid("ai.onnx", 17)],
            attribute_protos=[oh.make_attribute("slope", 0.1)],
        )
        model = self._local_function_model(function, 17)
        checker.check_model(model)
        converted = version_converter.convert_version(model, 18)
        checker.check_model(converted)
        actual = converted.functions[0]
        self.assertEqual(actual.opset_import[0].domain, "ai.onnx")
        self.assertEqual(actual.opset_import[0].version, 18)
        self.assertEqual(
            actual.node[0].attribute[0].SerializeToString(), reference.SerializeToString()
        )
        self.assertEqual(
            actual.attribute_proto[0].SerializeToString(),
            function.attribute_proto[0].SerializeToString(),
        )

    def test_local_function_graph_attribute_defaults_are_converted(self):
        branches = []
        for name in ("then_branch", "else_branch"):
            graph = oh.make_graph(
                [
                    oh.make_node("Identity", ["X"], ["captured"]),
                    oh.make_node("Unsqueeze", ["captured"], ["Y"], axes=[0]),
                ],
                name,
                [],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [1, 2])],
            )
            branches.append(oh.make_attribute(name, graph))
        if_node = oh.make_node("If", ["condition"], ["Y"])
        for name in ("then_branch", "else_branch"):
            if_node.attribute.append(
                oh.make_attribute_ref(name, onnxl.AttributeProto.GRAPH, ref_attr_name=name)
            )
        function = oh.make_function(
            "custom",
            "Local",
            ["condition", "X"],
            ["Y"],
            [if_node],
            [oh.make_operatorsetid("", 12)],
            attributes=["then_branch", "else_branch"],
            attribute_protos=branches,
        )
        graph = oh.make_graph(
            [oh.make_node("Local", ["condition", "x"], ["y"], domain="custom")],
            "local_function",
            [
                oh.make_tensor_value_info("condition", onnxl.TensorProto.BOOL, []),
                oh.make_tensor_value_info("x", onnxl.TensorProto.FLOAT, [2]),
            ],
            [oh.make_tensor_value_info("y", onnxl.TensorProto.FLOAT, [1, 2])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 12), oh.make_operatorsetid("custom", 1)],
            functions=[function],
        )
        checker.check_model(model)
        converted = version_converter.convert_version(model, 13)
        checker.check_model(converted)
        actual = converted.functions[0]
        self.assertEqual(actual.opset_import[0].version, 13)
        for attribute in actual.attribute_proto:
            with self.subTest(attribute=attribute.name):
                self.assertEqual(attribute.g.node[-1].op_type, "Unsqueeze")
                self.assertEqual(len(attribute.g.node[-1].input), 2)
                self.assertNotIn("axes", [item.name for item in attribute.g.node[-1].attribute])
                self.assertIn(
                    attribute.g.node[-1].input[1],
                    [initializer.name for initializer in attribute.g.initializer]
                    + [
                        output
                        for node in attribute.g.node
                        if node.op_type == "Constant"
                        for output in node.output
                    ],
                )

    def test_local_function_preserves_nodes_matching_graph_defaults_carrier(self):
        for with_default in (False, True):
            with self.subTest(with_default=with_default):
                collision = oh.make_node(
                    "FunctionGraphAttributeDefaults",
                    ["X"],
                    ["intermediate"],
                    name="__onnx_light_graph_defaults",
                    domain="onnx_light_internal",
                )
                default = oh.make_attribute(
                    "body",
                    oh.make_graph(
                        [oh.make_node("Unsqueeze", ["X"], ["D"], axes=[0])],
                        "default_body",
                        [],
                        [oh.make_tensor_value_info("D", onnxl.TensorProto.FLOAT, [1, 2])],
                    ),
                )
                function = oh.make_function(
                    "custom",
                    "Local",
                    ["X"],
                    ["Y"],
                    [collision, oh.make_node("Unsqueeze", ["intermediate"], ["Y"], axes=[0])],
                    [
                        oh.make_operatorsetid("", 12),
                        oh.make_operatorsetid("onnx_light_internal", 1),
                    ],
                    attributes=["body"] if with_default else [],
                    attribute_protos=[default] if with_default else [],
                )
                model = self._local_function_model(function, 12, output_shape=[1, 2])
                checker.check_model(model)
                converted = version_converter.convert_version(model, 13)
                checker.check_model(converted)
                actual = converted.functions[0]
                matching_nodes = [
                    node
                    for node in actual.node
                    if node.domain == collision.domain and node.op_type == collision.op_type
                ]
                self.assertEqual(len(matching_nodes), 1)
                self.assertEqual(
                    matching_nodes[0].SerializeToString(), collision.SerializeToString()
                )
                if with_default:
                    unsqueeze = actual.attribute_proto[0].g.node[-1]
                    self.assertEqual(unsqueeze.op_type, "Unsqueeze")
                    self.assertEqual(len(unsqueeze.input), 2)

    def test_local_function_call_graph_attributes_are_converted(self):
        branches = []
        for name in ("then_branch", "else_branch"):
            branches.append(
                oh.make_attribute(
                    name,
                    oh.make_graph(
                        [
                            oh.make_node(
                                "Constant",
                                [],
                                ["constant"],
                                value=oh.make_tensor("value", onnxl.TensorProto.FLOAT, [], [1.0]),
                            ),
                            oh.make_node("Unsqueeze", ["constant"], ["Y"], axes=[0]),
                        ],
                        name,
                        [],
                        [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [1])],
                    ),
                )
            )
        if_node = oh.make_node("If", ["condition"], ["Y"])
        for name in ("then_branch", "else_branch"):
            if_node.attribute.append(
                oh.make_attribute_ref(name, onnxl.AttributeProto.GRAPH, ref_attr_name=name)
            )
        function = oh.make_function(
            "custom",
            "Local",
            ["condition", "X"],
            ["Y"],
            [if_node],
            [oh.make_operatorsetid("", 12)],
            attributes=["then_branch", "else_branch"],
        )
        local_call = oh.make_node("Local", ["condition", "x"], ["y"], domain="custom")
        local_call.attribute.extend(branches)
        graph = oh.make_graph(
            [local_call],
            "local_function",
            [
                oh.make_tensor_value_info("condition", onnxl.TensorProto.BOOL, []),
                oh.make_tensor_value_info("x", onnxl.TensorProto.FLOAT, [2]),
            ],
            [oh.make_tensor_value_info("y", onnxl.TensorProto.FLOAT, [1])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 12), oh.make_operatorsetid("custom", 1)],
            functions=[function],
        )
        checker.check_model(model)
        converted = version_converter.convert_version(model, 13)
        checker.check_model(converted)
        for attribute in converted.graph.node[0].attribute:
            with self.subTest(attribute=attribute.name):
                unsqueeze = attribute.g.node[-1]
                self.assertEqual(unsqueeze.op_type, "Unsqueeze")
                self.assertEqual(len(unsqueeze.input), 2)
                self.assertNotIn("axes", [item.name for item in unsqueeze.attribute])

    def test_type_restriction_accepts_omitted_optional_input_and_sequence_type(self):
        clip = oh.make_graph(
            [oh.make_node("Clip", ["X", "", "max"], ["Y"])],
            "clip",
            [
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2]),
                oh.make_tensor_value_info("max", onnxl.TensorProto.FLOAT, []),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])],
        )
        converted_clip = self._converted(clip, oh.make_operatorsetid("", 12), 11)
        self.assertEqual(converted_clip.graph.node[0].input[1], "")

        tensor_type = oh.make_tensor_type_proto(onnxl.TensorProto.FLOAT, [2])
        for type_name, type_proto in (
            ("sequence", oh.make_sequence_type_proto(tensor_type)),
            ("optional", oh.make_optional_type_proto(tensor_type)),
        ):
            with self.subTest(type_name=type_name):
                identity = oh.make_graph(
                    [oh.make_node("Identity", ["X"], ["Y"])],
                    "identity",
                    [oh.make_value_info("X", type_proto)],
                    [oh.make_value_info("Y", type_proto)],
                )
                converted_identity = self._converted(identity, oh.make_operatorsetid("", 19), 18)
                self.assertEqual(converted_identity.graph.node[0].op_type, "Identity")

        unsupported_type = oh.make_sequence_type_proto(
            oh.make_tensor_type_proto(onnxl.TensorProto.FLOAT8E4M3FN, [2])
        )
        unsupported = oh.make_graph(
            [oh.make_node("Identity", ["X"], ["Y"])],
            "identity",
            [oh.make_value_info("X", unsupported_type)],
            [oh.make_value_info("Y", unsupported_type)],
        )
        unsupported_model = oh.make_model(
            unsupported, opset_imports=[oh.make_operatorsetid("", 19)]
        )
        with self.assertRaisesRegex(RuntimeError, "is unallowed"):
            version_converter.convert_version(unsupported_model, 18)

        unknown_type = oh.make_sequence_type_proto(
            oh.make_tensor_type_proto(onnxl.TensorProto.UNDEFINED, [2])
        )
        unknown = oh.make_graph(
            [oh.make_node("Identity", ["X"], ["Y"])],
            "identity",
            [oh.make_value_info("X", unknown_type)],
            [oh.make_value_info("Y", unknown_type)],
        )
        unknown_model = oh.make_model(unknown, opset_imports=[oh.make_operatorsetid("", 19)])
        with self.assertRaisesRegex(RuntimeError, "must be known"):
            version_converter.convert_version(unknown_model, 18)

    def test_type_restriction_infers_intermediate_types(self):
        for op_type, output_type, attributes, domain in (
            ("Relu", onnxl.TensorProto.FLOAT, {}, ""),
            ("Cast", onnxl.TensorProto.INT64, {"to": onnxl.TensorProto.INT64}, ""),
            ("Relu", onnxl.TensorProto.FLOAT, {}, "ai.onnx"),
        ):
            with self.subTest(op_type=op_type, domain=domain):
                graph = oh.make_graph(
                    [
                        oh.make_node(
                            op_type, ["X"], ["intermediate"], domain=domain, **attributes
                        ),
                        oh.make_node("Identity", ["intermediate"], ["Y"], domain=domain),
                    ],
                    "intermediate_type",
                    [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2])],
                    [oh.make_tensor_value_info("Y", output_type, [2])],
                )
                model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid(domain, 19)])
                checker.check_model(model, full_check=True)
                before = model.SerializeToString()
                converted = version_converter.convert_version(model, 18)
                checker.check_model(converted, full_check=True)
                self.assertEqual(
                    [node.op_type for node in converted.graph.node], [op_type, "Identity"]
                )
                self.assertEqual(model.SerializeToString(), before)

    def test_type_restriction_rejects_inferred_disallowed_intermediate_type(self):
        graph = oh.make_graph(
            [
                oh.make_node("Cast", ["X"], ["A"], to=onnxl.TensorProto.FLOAT8E4M3FN),
                oh.make_node("Identity", ["A"], ["B"]),
                oh.make_node("Cast", ["B"], ["Y"], to=onnxl.TensorProto.FLOAT),
            ],
            "intermediate_float8",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2])],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 19)])
        checker.check_model(model, full_check=True)
        with self.assertRaisesRegex(RuntimeError, "is unallowed"):
            version_converter.convert_version(model, 18)

    def test_type_restriction_uses_types_from_enclosing_scope(self):
        tensor_type = oh.make_tensor_type_proto(onnxl.TensorProto.FLOAT, [2])
        sequence_type = oh.make_sequence_type_proto(tensor_type)
        for source in ("input", "initializer", "intermediate", "sequence"):
            with self.subTest(source=source):
                value_type = sequence_type if source == "sequence" else tensor_type
                captured = "intermediate" if source == "intermediate" else "X"
                branches = [
                    oh.make_graph(
                        [oh.make_node("Identity", [captured], ["branch_output"])],
                        name,
                        [],
                        [oh.make_value_info("branch_output", value_type)],
                    )
                    for name in ("then", "else")
                ]
                nodes = []
                if source == "intermediate":
                    nodes.append(oh.make_node("Relu", ["X"], [captured]))
                nodes.append(
                    oh.make_node(
                        "If",
                        ["condition"],
                        ["Y"],
                        then_branch=branches[0],
                        else_branch=branches[1],
                    )
                )
                inputs = [oh.make_tensor_value_info("condition", onnxl.TensorProto.BOOL, [])]
                initializers = []
                if source == "initializer":
                    initializers.append(
                        oh.make_tensor("X", onnxl.TensorProto.FLOAT, [2], [1.0, 2.0])
                    )
                else:
                    inputs.append(oh.make_value_info("X", value_type))
                graph = oh.make_graph(
                    nodes, "capture", inputs, [oh.make_value_info("Y", value_type)], initializers
                )
                model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 19)])
                checker.check_model(model, full_check=True)
                converted = version_converter.convert_version(model, 18)
                checker.check_model(converted, full_check=True)
                self.assertEqual(converted.graph.node[-1].op_type, "If")

    def test_type_restriction_rejects_disallowed_captured_type(self):
        branches = [
            oh.make_graph(
                [
                    oh.make_node("Identity", ["X"], ["intermediate"]),
                    oh.make_node(
                        "Cast", ["intermediate"], ["branch_output"], to=onnxl.TensorProto.FLOAT
                    ),
                ],
                name,
                [],
                [oh.make_tensor_value_info("branch_output", onnxl.TensorProto.FLOAT, [2])],
            )
            for name in ("then", "else")
        ]
        graph = oh.make_graph(
            [
                oh.make_node(
                    "If", ["condition"], ["Y"], then_branch=branches[0], else_branch=branches[1]
                )
            ],
            "capture_float8",
            [
                oh.make_tensor_value_info("condition", onnxl.TensorProto.BOOL, []),
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT8E4M3FN, [2]),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 19)])
        checker.check_model(model, full_check=True)
        with self.assertRaisesRegex(RuntimeError, "is unallowed"):
            version_converter.convert_version(model, 18)

    def test_type_restriction_rejects_unknown_captured_type(self):
        branches = [
            oh.make_graph(
                [oh.make_node("Identity", ["X"], ["branch_output"])],
                name,
                [],
                [oh.make_tensor_value_info("branch_output", onnxl.TensorProto.FLOAT, [2])],
            )
            for name in ("then", "else")
        ]
        graph = oh.make_graph(
            [
                oh.make_node(
                    "If", ["condition"], ["Y"], then_branch=branches[0], else_branch=branches[1]
                )
            ],
            "unknown_capture",
            [
                oh.make_tensor_value_info("condition", onnxl.TensorProto.BOOL, []),
                oh.make_tensor_value_info("X", onnxl.TensorProto.UNDEFINED, [2]),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 19)])
        with self.assertRaisesRegex(RuntimeError, "must be known"):
            version_converter.convert_version(model, 18)

    def test_type_restriction_uses_nested_function_captures(self):
        def branch(name):
            return oh.make_graph(
                [oh.make_node("Identity", ["X"], ["result"])],
                name,
                [],
                [oh.make_tensor_value_info("result", onnxl.TensorProto.FLOAT, [2])],
            )

        nested_if = oh.make_node(
            "If",
            ["condition"],
            ["result"],
            then_branch=branch("then"),
            else_branch=branch("else"),
        )
        outer_branches = [
            oh.make_graph(
                [nested_if],
                name,
                [],
                [oh.make_tensor_value_info("result", onnxl.TensorProto.FLOAT, [2])],
            )
            for name in ("outer_then", "outer_else")
        ]
        function = oh.make_function(
            "custom",
            "Local",
            ["condition", "X"],
            ["Y"],
            [
                oh.make_node(
                    "If",
                    ["condition"],
                    ["Y"],
                    then_branch=outer_branches[0],
                    else_branch=outer_branches[1],
                )
            ],
            [oh.make_operatorsetid("", 19)],
            value_info=[
                oh.make_tensor_value_info("condition", onnxl.TensorProto.BOOL, []),
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2]),
                oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2]),
            ],
        )
        graph = oh.make_graph(
            [oh.make_node("Local", ["condition", "x"], ["y"], domain="custom")],
            "function_captures",
            [
                oh.make_tensor_value_info("condition", onnxl.TensorProto.BOOL, []),
                oh.make_tensor_value_info("x", onnxl.TensorProto.FLOAT, [2]),
            ],
            [oh.make_tensor_value_info("y", onnxl.TensorProto.FLOAT, [2])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 19), oh.make_operatorsetid("custom", 1)],
            functions=[function],
        )
        checker.check_model(model, full_check=True)
        converted = version_converter.convert_version(model, 18)
        checker.check_model(converted, full_check=True)
        self.assertEqual(converted.functions[0].opset_import[0].version, 18)

    def test_type_restriction_does_not_infer_custom_operator_types(self):
        graph = oh.make_graph(
            [
                oh.make_node("Relu", ["X"], ["intermediate"], domain="vendor"),
                oh.make_node("Identity", ["intermediate"], ["Y"]),
            ],
            "custom_intermediate",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2])],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 19), oh.make_operatorsetid("vendor", 1)],
        )
        with self.assertRaisesRegex(RuntimeError, "must be known"):
            version_converter.convert_version(model, 18)

    def test_local_function_unresolved_type_attribute_remains_unknown(self):
        cast = oh.make_node("Cast", ["X"], ["intermediate"])
        cast.attribute.append(oh.make_attribute_ref("to", onnxl.AttributeProto.INT))
        function = oh.make_function(
            "custom",
            "Local",
            ["X"],
            ["Y"],
            [cast, oh.make_node("Identity", ["intermediate"], ["Y"])],
            [oh.make_operatorsetid("", 19)],
            attributes=["to"],
            value_info=[oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2])],
        )
        model = self._local_function_model(function, 19)
        model.graph.node[0].attribute.append(oh.make_attribute("to", onnxl.TensorProto.FLOAT))
        checker.check_model(model)
        with self.assertRaisesRegex(RuntimeError, "must be known"):
            version_converter.convert_version(model, 18)

    def test_local_function_unresolved_adapter_attribute(self):
        node = oh.make_node("Unsqueeze", ["X"], ["Y"])
        node.attribute.append(oh.make_attribute_ref("axes", onnxl.AttributeProto.INTS))
        function = oh.make_function(
            "custom",
            "Local",
            ["X"],
            ["Y"],
            [node],
            [oh.make_operatorsetid("", 12)],
            attributes=["axes"],
        )
        model = self._local_function_model(function, 12, [1, 2])
        model.graph.node[0].attribute.append(oh.make_attribute("axes", [0]))
        checker.check_model(model)
        before = model.SerializeToString()
        with self.assertRaisesRegex(RuntimeError, "unresolved"):
            version_converter.convert_version(model, 13)
        self.assertEqual(model.SerializeToString(), before)

    def test_local_function_broadcast_requires_known_ranks(self):
        function = oh.make_function(
            "custom",
            "Local",
            ["X", "B"],
            ["Y"],
            [oh.make_node("Add", ["X", "B"], ["Y"], axis=0, broadcast=1)],
            [oh.make_operatorsetid("", 6)],
        )
        graph = oh.make_graph(
            [oh.make_node("Local", ["x", "b"], ["y"], domain="custom")],
            "local_function",
            [
                oh.make_tensor_value_info("x", onnxl.TensorProto.FLOAT, [3, 3]),
                oh.make_tensor_value_info("b", onnxl.TensorProto.FLOAT, [3]),
            ],
            [oh.make_tensor_value_info("y", onnxl.TensorProto.FLOAT, [3, 3])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 6), oh.make_operatorsetid("custom", 1)],
            functions=[function],
        )
        with self.assertRaisesRegex(RuntimeError, "Shape of input"):
            version_converter.convert_version(model, 7)

    def test_local_function_type_dependent_conversion(self):
        for typed in (False, True):
            with self.subTest(typed=typed):
                function = oh.make_function(
                    "custom",
                    "Local",
                    ["X"],
                    ["Y"],
                    [oh.make_node("Flatten", ["X"], ["Y"])],
                    [oh.make_operatorsetid("", 9)],
                    value_info=(
                        [
                            oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2]),
                            oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2, 1]),
                        ]
                        if typed
                        else None
                    ),
                )
                model = self._local_function_model(function, 9, [2, 1])
                checker.check_model(model)
                before = model.SerializeToString()
                if typed:
                    converted = version_converter.convert_version(model, 8)
                    checker.check_model(converted, full_check=True)
                    self.assertEqual(converted.functions[0].opset_import[0].version, 8)
                    self.assertEqual(converted.functions[0].node[0].op_type, "Flatten")
                else:
                    with self.assertRaisesRegex(RuntimeError, "type must be known"):
                        version_converter.convert_version(model, 8)
                self.assertEqual(model.SerializeToString(), before)

    def test_local_function_unknown_types_reject_type_dependent_adapters(self):
        group_normalization = oh.make_function(
            "custom",
            "LocalGroupNormalization",
            ["X", "scale", "bias"],
            ["Y"],
            [oh.make_node("GroupNormalization", ["X", "scale", "bias"], ["Y"], num_groups=1)],
            [oh.make_operatorsetid("", 20)],
        )
        equal = oh.make_function(
            "custom",
            "LocalEqual",
            ["A", "B"],
            ["Y"],
            [oh.make_node("Equal", ["A", "B"], ["Y"])],
            [oh.make_operatorsetid("", 11)],
        )
        for function, source, target, message in (
            (group_normalization, 20, 21, "input type must be known"),
            (equal, 11, 10, "must be known"),
        ):
            with self.subTest(function=function.name):
                graph = oh.make_graph(
                    [oh.make_node(function.name, list(function.input), ["y"], domain="custom")],
                    "local_function",
                    [
                        oh.make_tensor_value_info(name, onnxl.TensorProto.FLOAT, [2])
                        for name in function.input
                    ],
                    [oh.make_tensor_value_info("y", onnxl.TensorProto.FLOAT, [2])],
                )
                model = oh.make_model(
                    graph,
                    opset_imports=[
                        oh.make_operatorsetid("", source),
                        oh.make_operatorsetid("custom", 1),
                    ],
                    functions=[function],
                )
                with self.assertRaisesRegex(RuntimeError, message):
                    version_converter.convert_version(model, target)

        typed_function = oh.make_function(
            "custom",
            "LocalGroupNormalization",
            ["X", "scale", "bias"],
            ["Y"],
            [oh.make_node("GroupNormalization", ["X", "scale", "bias"], ["Y"], num_groups=2)],
            [oh.make_operatorsetid("", 20)],
            value_info=[
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [1, 4, 2]),
                oh.make_tensor_value_info("scale", onnxl.TensorProto.FLOAT, [2]),
                oh.make_tensor_value_info("bias", onnxl.TensorProto.FLOAT, [2]),
                oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [1, 4, 2]),
            ],
        )
        graph = oh.make_graph(
            [oh.make_node(typed_function.name, ["x", "scale", "bias"], ["y"], domain="custom")],
            "local_function",
            [
                oh.make_tensor_value_info("x", onnxl.TensorProto.FLOAT, [1, 4, 2]),
                oh.make_tensor_value_info("scale", onnxl.TensorProto.FLOAT, [2]),
                oh.make_tensor_value_info("bias", onnxl.TensorProto.FLOAT, [2]),
            ],
            [oh.make_tensor_value_info("y", onnxl.TensorProto.FLOAT, [1, 4, 2])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 20), oh.make_operatorsetid("custom", 1)],
            functions=[typed_function],
        )
        converted = version_converter.convert_version(model, 21)
        checker.check_model(converted, full_check=True)
        converted_group_normalization = next(
            node for node in converted.functions[0].node if node.op_type == "GroupNormalization"
        )
        stash_type = next(
            attribute.i
            for attribute in converted_group_normalization.attribute
            if attribute.name == "stash_type"
        )
        self.assertEqual(stash_type, onnxl.TensorProto.FLOAT)

        with self.subTest("converted group parameters"):
            ReferenceEvaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")
            helper_graph = oh.make_graph(
                [
                    node
                    for node in converted.functions[0].node
                    if node.op_type != "GroupNormalization"
                ],
                "group_parameters",
                [
                    oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [1, 4, 2]),
                    oh.make_tensor_value_info("scale", onnxl.TensorProto.FLOAT, [2]),
                    oh.make_tensor_value_info("bias", onnxl.TensorProto.FLOAT, [2]),
                ],
                [
                    oh.make_tensor_value_info(name, onnxl.TensorProto.FLOAT, [4])
                    for name in list(converted_group_normalization.input)[1:3]
                ],
            )
            helper_model = oh.make_model(
                helper_graph, opset_imports=[oh.make_operatorsetid("", 21)]
            )
            scale = np.array([1.25, 2.5], dtype=np.float32)
            bias = np.array([-1.0, 3.0], dtype=np.float32)
            converted_scale, converted_bias = ReferenceEvaluator(helper_model).run(
                None, {"X": np.ones((1, 4, 2), dtype=np.float32), "scale": scale, "bias": bias}
            )
            np.testing.assert_array_equal(converted_scale, np.repeat(scale, 2))
            np.testing.assert_array_equal(converted_bias, np.repeat(bias, 2))

    def test_local_function_unknown_types_reject_specialized_adapters(self):
        cases = (
            ("Cast", 9, 8, onnxl.TensorProto.STRING, onnxl.TensorProto.FLOAT),
            ("ScatterElements", 16, 15, onnxl.TensorProto.BFLOAT16, onnxl.TensorProto.FLOAT),
            ("ScatterND", 16, 15, onnxl.TensorProto.BFLOAT16, onnxl.TensorProto.FLOAT),
            ("ReduceLogSum", 27, 28, onnxl.TensorProto.INT64, onnxl.TensorProto.FLOAT),
            ("ReduceLogSumExp", 27, 28, onnxl.TensorProto.INT64, onnxl.TensorProto.FLOAT),
        )
        for op_type, source, target, incompatible, compatible in cases:
            for annotated, data_type in (
                (False, incompatible),
                (True, incompatible),
                (True, compatible),
            ):
                with self.subTest(op_type=op_type, annotated=annotated, data_type=data_type):
                    inputs = [("X", data_type, [2])]
                    output_type = data_type
                    output_shape = [2]
                    attributes = {}
                    if op_type == "Cast":
                        attributes["to"] = onnxl.TensorProto.FLOAT
                        output_type = onnxl.TensorProto.FLOAT
                    elif op_type.startswith("Scatter"):
                        index_shape = [1, 1] if op_type == "ScatterND" else [1]
                        inputs.extend(
                            [("I", onnxl.TensorProto.INT64, index_shape), ("U", data_type, [1])]
                        )
                    else:
                        attributes["keepdims"] = 0
                        output_shape = []
                    values = [
                        oh.make_tensor_value_info(name, dtype, shape)
                        for name, dtype, shape in inputs
                    ]
                    output = oh.make_tensor_value_info("Y", output_type, output_shape)
                    function = oh.make_function(
                        "custom",
                        "Local",
                        [value.name for value in values],
                        ["Y"],
                        [
                            oh.make_node(
                                op_type, [value.name for value in values], ["Y"], **attributes
                            )
                        ],
                        [oh.make_operatorsetid("", source)],
                        value_info=[*values, output] if annotated else None,
                    )
                    graph = oh.make_graph(
                        [
                            oh.make_node(
                                "Local", [value.name for value in values], ["Y"], domain="custom"
                            )
                        ],
                        "local_function",
                        values,
                        [output],
                    )
                    model = oh.make_model(
                        graph,
                        opset_imports=[
                            oh.make_operatorsetid("", source),
                            oh.make_operatorsetid("custom", 1),
                        ],
                        functions=[function],
                    )
                    before = model.SerializeToString()
                    if not annotated:
                        with self.assertRaisesRegex(RuntimeError, "must be known"):
                            version_converter.convert_version(model, target)
                    elif data_type == incompatible:
                        with self.assertRaises(RuntimeError):
                            version_converter.convert_version(model, target)
                    else:
                        converted = version_converter.convert_version(model, target)
                        checker.check_model(converted)
                        self.assertEqual(converted.functions[0].opset_import[0].version, target)
                    self.assertEqual(model.SerializeToString(), before)

    def test_local_function_sum_downgrade_requires_equal_shapes(self):
        for annotated, shapes, accepted in (
            (False, ([2, 1], [1, 3]), False),
            (True, ([2, 1], [1, 3]), False),
            (True, ([None, 3], [None, 3]), False),
            (True, ([2, 3], [2, 3]), True),
            (True, (["N", 3], ["N", 3]), True),
        ):
            with self.subTest(annotated=annotated, shapes=shapes):
                inputs = [
                    oh.make_tensor_value_info(name, onnxl.TensorProto.FLOAT, shape)
                    for name, shape in zip(("X", "B"), shapes)
                ]
                output_shape = shapes[0] if shapes[0] == shapes[1] else [2, 3]
                output = oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, output_shape)
                function = oh.make_function(
                    "custom",
                    "Local",
                    ["X", "B"],
                    ["Y"],
                    [oh.make_node("Sum", ["X", "B"], ["Y"])],
                    [oh.make_operatorsetid("", 8)],
                    value_info=[*inputs, output] if annotated else None,
                )
                graph = oh.make_graph(
                    [oh.make_node("Local", ["X", "B"], ["Y"], domain="custom")],
                    "local_function",
                    inputs,
                    [output],
                )
                model = oh.make_model(
                    graph,
                    opset_imports=[
                        oh.make_operatorsetid("", 8),
                        oh.make_operatorsetid("custom", 1),
                    ],
                    functions=[function],
                )
                if accepted:
                    converted = version_converter.convert_version(model, 7)
                    checker.check_model(converted)
                else:
                    with self.assertRaises(RuntimeError):
                        version_converter.convert_version(model, 7)

    def test_local_function_sum_downgrade_accepts_same_untyped_input(self):
        function = oh.make_function(
            "custom",
            "Local",
            ["X"],
            ["Y"],
            [oh.make_node("Sum", ["X", "X"], ["Y"])],
            [oh.make_operatorsetid("", 8)],
        )
        converted = version_converter.convert_version(self._local_function_model(function, 8), 7)
        checker.check_model(converted)

    def test_specialized_adapters_reject_missing_required_inputs(self):
        for op_type, source, target, inputs, attributes in (
            ("Cast", 9, 8, [""], {"to": onnxl.TensorProto.FLOAT}),
            ("ScatterElements", 16, 15, ["", "I", "U"], {}),
            ("ScatterND", 16, 15, ["", "I", "U"], {}),
            ("ReduceLogSum", 27, 28, [""], {}),
        ):
            with self.subTest(op_type=op_type):
                graph = oh.make_graph(
                    [oh.make_node(op_type, inputs, ["Y"], **attributes)],
                    "missing_input",
                    [
                        oh.make_tensor_value_info("I", onnxl.TensorProto.INT64, [1]),
                        oh.make_tensor_value_info("U", onnxl.TensorProto.FLOAT, [1]),
                    ],
                    [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [1])],
                )
                model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", source)])
                with self.assertRaisesRegex(RuntimeError, "requires"):
                    version_converter.convert_version(model, target)

    def test_nd_indices_generated_cast_does_not_invent_an_input_type(self):
        graph = oh.make_graph(
            [
                oh.make_node("Opaque", ["indices"], ["unknown"], domain="custom"),
                oh.make_node("GatherND", ["data", "unknown"], ["Y"]),
            ],
            "unknown_indices",
            [
                oh.make_tensor_value_info("data", onnxl.TensorProto.FLOAT, [2, 3]),
                oh.make_tensor_value_info("indices", onnxl.TensorProto.INT32, [1, 1]),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [1, 3])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 29), oh.make_operatorsetid("custom", 1)],
        )
        converted = version_converter.convert_version(model, 13)
        cast = next(node for node in converted.graph.node if node.op_type == "Cast")
        self.assertEqual(list(cast.input), ["unknown"])
        self.assertNotIn("unknown", [value.name for value in converted.graph.value_info])

    def test_existing_cast_with_unknown_input_does_not_skip_type_restrictions(self):
        graph = oh.make_graph(
            [
                oh.make_node("Opaque", ["source"], ["unknown"], domain="custom"),
                oh.make_node("Cast", ["unknown"], ["indices"], to=onnxl.TensorProto.INT64),
                oh.make_node("GatherND", ["data", "indices"], ["Y"]),
            ],
            "unknown_cast",
            [
                oh.make_tensor_value_info("data", onnxl.TensorProto.FLOAT, [2, 3]),
                oh.make_tensor_value_info("source", onnxl.TensorProto.FLOAT6E2M3, [1, 1]),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [1, 3])],
            value_info=[oh.make_tensor_value_info("indices", onnxl.TensorProto.INT64, [1, 1])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 29), oh.make_operatorsetid("custom", 1)],
        )
        with self.assertRaisesRegex(RuntimeError, "must be known"):
            version_converter.convert_version(model, 27)

    def test_local_function_conversion_preserves_converted_type_annotations(self):
        function = oh.make_function(
            "custom",
            "Local",
            ["X"],
            ["Y"],
            [oh.make_node("Flatten", ["X"], ["Y"])],
            [oh.make_operatorsetid("", 9)],
            value_info=[
                oh.make_tensor_value_info("X", onnxl.TensorProto.UINT64, [2]),
                oh.make_tensor_value_info("Y", onnxl.TensorProto.UINT64, [2, 1]),
            ],
        )
        function.value_info[0].doc_string = "input metadata"
        oh.set_metadata_props(function.value_info[0], {"origin": "function"})
        function.value_info.add().name = "stale"
        model = self._local_function_model(
            function, 9, [2, 1], elem_type=onnxl.TensorProto.UINT64
        )

        converted = version_converter.convert_version(model, 8)
        checker.check_model(converted, full_check=True)
        function_value_info = {
            value_info.name: value_info for value_info in converted.functions[0].value_info
        }
        self.assertNotIn("stale", function_value_info)
        self.assertIn("X", function_value_info)
        self.assertEqual(
            function_value_info["X"].type.tensor_type.elem_type, onnxl.TensorProto.UINT64
        )
        self.assertEqual(function_value_info["X"].doc_string, "input metadata")
        self.assertEqual(function_value_info["X"].metadata_props[0].key, "origin")
        self.assertEqual(function_value_info["X"].metadata_props[0].value, "function")
        self.assertTrue(
            any(
                value_info.type.tensor_type.elem_type == onnxl.TensorProto.FLOAT
                for value_info in converted.functions[0].value_info
                if value_info.name not in {"X", "Y"}
            )
        )

        converted_up = version_converter.convert_version(converted, 9)
        converted_again = version_converter.convert_version(converted_up, 8)
        checker.check_model(converted_again, full_check=True)
        self.assertEqual(converted_again.functions[0].opset_import[0].version, 8)

    def test_local_function_container_intermediate_type_round_trip(self):
        tensor_type = oh.make_tensor_type_proto(onnxl.TensorProto.FLOAT, [2])
        for container in (
            oh.make_sequence_type_proto(tensor_type),
            oh.make_optional_type_proto(tensor_type),
        ):
            with self.subTest(type_case=container.WhichOneof("value")):
                values = [oh.make_value_info(name, container) for name in ("X", "S", "Y")]
                values[1].doc_string = "intermediate metadata"
                oh.set_metadata_props(values[1], {"origin": "function"})
                function = oh.make_function(
                    "custom",
                    "Local",
                    ["X"],
                    ["Y"],
                    [
                        oh.make_node("Identity", ["X"], ["S"]),
                        oh.make_node("Identity", ["S"], ["Y"]),
                    ],
                    [oh.make_operatorsetid("", 19)],
                    value_info=values,
                )
                graph = oh.make_graph(
                    [oh.make_node("Local", ["X"], ["Y"], domain="custom")],
                    "local_function",
                    [values[0]],
                    [values[2]],
                )
                model = oh.make_model(
                    graph,
                    opset_imports=[
                        oh.make_operatorsetid("", 19),
                        oh.make_operatorsetid("custom", 1),
                    ],
                    functions=[function],
                )
                converted = version_converter.convert_version(model, 18)
                intermediate = next(
                    value for value in converted.functions[0].value_info if value.name == "S"
                )
                self.assertEqual(
                    intermediate.type.SerializeToString(), container.SerializeToString()
                )
                self.assertEqual(intermediate.doc_string, "intermediate metadata")
                self.assertEqual(intermediate.metadata_props[0].key, "origin")
                self.assertEqual(intermediate.metadata_props[0].value, "function")
                converted = version_converter.convert_version(converted, 19)
                converted = version_converter.convert_version(converted, 18)
                checker.check_model(converted)

    def test_local_function_preserves_metadata_only_live_values(self):
        x = oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2])
        y = oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])
        intermediate = onnxl.ValueInfoProto()
        intermediate.name = "S"
        oh.set_metadata_props(intermediate, {"origin": "function"})
        stale = onnxl.ValueInfoProto()
        stale.name = "stale"
        oh.set_metadata_props(stale, {"origin": "unused"})
        function = oh.make_function(
            "custom",
            "Local",
            ["X"],
            ["Y"],
            [oh.make_node("Identity", ["X"], ["S"]), oh.make_node("Identity", ["S"], ["Y"])],
            [oh.make_operatorsetid("", 18)],
            value_info=[x, intermediate, y, stale],
        )
        model = self._local_function_model(function, 18)
        converted = version_converter.convert_version(model, 19)
        values = {value.name: value for value in converted.functions[0].value_info}
        self.assertNotIn("stale", values)
        self.assertEqual(values["S"].metadata_props[0].key, "origin")
        self.assertEqual(values["S"].metadata_props[0].value, "function")

    # Test 1: Backwards Incompatible Conversion: Reshape: 8 -> 2
    def test_backwards_incompatible(self) -> None:
        def test() -> None:
            nodes = [
                oh.make_node("Add", ["W", "Z"], ["shape"]),
                oh.make_node("Reshape", ["X", "shape"], ["A"]),
                oh.make_node("Add", ["A", "W"], ["Y"]),
            ]
            graph = oh.make_graph(
                nodes,
                "test",
                [
                    oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,)),
                    oh.make_tensor_value_info("W", onnxl.TensorProto.FLOAT, (1,)),
                    oh.make_tensor_value_info("Z", onnxl.TensorProto.FLOAT, (1,)),
                ],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
            )
            self._converted(graph, oh.make_operatorsetid("", 8), 2)

        self.assertRaises(RuntimeError, test)

    @staticmethod
    def _group_normalization_model(
        shape: tuple[int | str | None, ...],
        dtype: int = onnxl.TensorProto.FLOAT,
        stash_type: int | None = None,
        num_groups: int = 2,
    ) -> onnxl.ModelProto:
        """Builds an opset-21 GroupNormalization model."""
        attributes = {"epsilon": 1e-4, "num_groups": num_groups}
        if stash_type is not None:
            attributes["stash_type"] = stash_type
        graph = oh.make_graph(
            [oh.make_node("GroupNormalization", ["X", "scale", "bias"], ["Y"], **attributes)],
            "group_normalization",
            [
                oh.make_tensor_value_info("X", dtype, shape),
                oh.make_tensor_value_info("scale", dtype, [4]),
                oh.make_tensor_value_info("bias", dtype, [4]),
            ],
            [oh.make_tensor_value_info("Y", dtype, shape)],
        )
        return oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 21)])

    def test_group_normalization_21_20_matches_reference(self) -> None:
        onnx = import_or_skip("onnx")
        ReferenceEvaluator = import_or_skip("onnx.reference", "ReferenceEvaluator")
        cases = [
            ((2, 4), onnxl.TensorProto.FLOAT, None, 1e-5),
            ((2, 4, 3, 2, 2), onnxl.TensorProto.FLOAT, onnxl.TensorProto.FLOAT, 1e-5),
            ((2, 4, 3), onnxl.TensorProto.DOUBLE, onnxl.TensorProto.DOUBLE, 1e-12),
            ((2, 4, 3), onnxl.TensorProto.FLOAT16, onnxl.TensorProto.FLOAT16, 2e-3),
            ((2, 4, 3), onnxl.TensorProto.BFLOAT16, None, 1e-2),
            ((2, 4, 3), onnxl.TensorProto.FLOAT16, None, 2e-3),
            ((2, 4, 3), onnxl.TensorProto.DOUBLE, None, 1e-5),
            (("N", 4, "H", "W"), onnxl.TensorProto.FLOAT, None, 1e-5),
            ((None, 4, None), onnxl.TensorProto.FLOAT, None, 1e-5),
        ]
        for shape, dtype, stash_type, tolerance in cases:
            with self.subTest(shape=shape, dtype=dtype, stash_type=stash_type):
                model = self._group_normalization_model(shape, dtype, stash_type)
                converted = version_converter.convert_version(model, 20)
                checker.check_model(converted, full_check=True)
                self.assertEqual(converted.opset_import[0].version, 20)
                op_types = {node.op_type for node in converted.graph.node}
                self.assertNotIn("GroupNormalization", op_types)
                self.assertIn("InstanceNormalization", op_types)

                np_dtype = oh.tensor_dtype_to_np_dtype(dtype)
                runtime_shape = tuple(d if isinstance(d, int) else 2 for d in shape)
                rng = np.random.default_rng(0)
                feeds = {
                    "X": rng.normal(size=runtime_shape).astype(np_dtype),
                    "scale": rng.normal(size=(4,)).astype(np_dtype),
                    "bias": rng.normal(size=(4,)).astype(np_dtype),
                }
                expected = ReferenceEvaluator(
                    onnx.load_model_from_string(model.SerializeToString())
                ).run(None, feeds)[0]
                actual = ReferenceEvaluator(
                    onnx.load_model_from_string(converted.SerializeToString())
                ).run(None, feeds)[0]
                self.assertEqual(actual.dtype, feeds["X"].dtype)
                self.assertEqual(actual.shape, runtime_shape)
                np.testing.assert_allclose(
                    actual.astype(np.float64),
                    expected.astype(np.float64),
                    rtol=tolerance,
                    atol=tolerance,
                )

    def test_group_normalization_21_20_supports_symbolic_dimensions(self) -> None:
        model = self._group_normalization_model(("N", 4, "H", "W"))
        converted = version_converter.convert_version(model, 20)
        checker.check_model(converted, full_check=True)
        self.assertNotIn("GroupNormalization", {node.op_type for node in converted.graph.node})
        self.assertEqual(converted.graph.output[0].name, "Y")
        self.assertEqual(
            [d.dim_param for d in converted.graph.output[0].type.tensor_type.shape.dim],
            ["N", "", "H", "W"],
        )

    def test_group_normalization_21_20_rejects_unsupported_types(self) -> None:
        for dtype, stash_type, message in [
            (
                onnxl.TensorProto.FLOAT,
                onnxl.TensorProto.BFLOAT16,
                r"stash_type .* cannot be represented with InstanceNormalization",
            ),
            (
                onnxl.TensorProto.FLOAT,
                onnxl.TensorProto.INT32,
                r"stash_type .* cannot be represented with InstanceNormalization",
            ),
            (onnxl.TensorProto.INT32, None, r"input type .* is not supported"),
        ]:
            with self.subTest(dtype=dtype, stash_type=stash_type):
                model = self._group_normalization_model((2, 4, 3), dtype, stash_type)
                with self.assertRaisesRegex(RuntimeError, message):
                    version_converter.convert_version(model, 20)

    def test_group_normalization_21_20_rejects_nonpositive_groups(self) -> None:
        for num_groups in (0, -1):
            with self.subTest(num_groups=num_groups):
                model = self._group_normalization_model((2, 4, 3), num_groups=num_groups)
                with self.assertRaisesRegex(RuntimeError, "num_groups must be greater than zero"):
                    version_converter.convert_version(model, 20)

    def test_group_normalization_21_20_rejects_missing_inputs(self) -> None:
        model = self._group_normalization_model((2, 4, 3))
        model.graph.node[0].input.clear()
        model.graph.node[0].input.extend(["X", "scale"])
        with self.assertRaisesRegex(RuntimeError, "must have exactly 3 inputs"):
            version_converter.convert_version(model, 20)

    # Test 2: Backwards Compatible Conversion (No Adaptations): Add: 3 -> 2
    def test_backwards_compatible(self) -> None:
        nodes = [oh.make_node("Add", ["X1", "X2"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (5,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 3), 2)
        assert converted_model.graph.node[0].op_type == "Add"
        assert converted_model.opset_import[0].version == 2

    def test_constant_of_shape_20_19(self) -> None:
        graph = oh.make_graph(
            [oh.make_node("ConstantOfShape", ["shape"], ["output"])],
            "constant_of_shape",
            [oh.make_tensor_value_info("shape", onnxl.TensorProto.INT64, [2])],
            [oh.make_tensor_value_info("output", onnxl.TensorProto.FLOAT, [2, 3])],
        )
        converted = self._converted(graph, oh.make_operatorsetid("", 20), 19)
        self.assertEqual(converted.opset_import[0].version, 19)

    def test_constant_of_shape_20_19_rejects_bfloat16(self) -> None:
        graph = oh.make_graph(
            [
                oh.make_node(
                    "ConstantOfShape",
                    ["shape"],
                    ["output"],
                    value=oh.make_tensor("value", onnxl.TensorProto.BFLOAT16, [1], [0]),
                )
            ],
            "constant_of_shape",
            [oh.make_tensor_value_info("shape", onnxl.TensorProto.INT64, [2])],
            [oh.make_tensor_value_info("output", onnxl.TensorProto.BFLOAT16, [2, 3])],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 20)])
        with self.assertRaises(RuntimeError):
            version_converter.convert_version(model, 19)

    def test_attention_24_to_25(self) -> None:
        node = oh.make_node("Attention", ["Q", "K", "V"], ["Y"])
        graph = oh.make_graph(
            [node],
            "attention",
            [
                oh.make_tensor_value_info("Q", onnxl.TensorProto.FLOAT, (1, 1, 2, 4)),
                oh.make_tensor_value_info("K", onnxl.TensorProto.FLOAT, (1, 1, 2, 4)),
                oh.make_tensor_value_info("V", onnxl.TensorProto.FLOAT, (1, 1, 2, 4)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 1, 2, 4))],
        )
        converted = self._converted(graph, oh.make_operatorsetid("", 24), 25)
        assert converted.opset_import[0].version == 25

    def test_attention_25_to_24_window_conversion(self) -> None:
        def make_graph(window: int) -> onnxl.GraphProto:
            node = oh.make_node(
                "Attention", ["Q", "K", "V"], ["Y"], left_window_size=window, right_window_size=-1
            )
            return oh.make_graph(
                [node],
                "attention",
                [
                    oh.make_tensor_value_info("Q", onnxl.TensorProto.FLOAT, (1, 1, 2, 4)),
                    oh.make_tensor_value_info("K", onnxl.TensorProto.FLOAT, (1, 1, 2, 4)),
                    oh.make_tensor_value_info("V", onnxl.TensorProto.FLOAT, (1, 1, 2, 4)),
                ],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 1, 2, 4))],
            )

        converted = self._converted(make_graph(-1), oh.make_operatorsetid("", 25), 24)
        assert converted.opset_import[0].version == 24
        assert not converted.graph.node[0].attribute
        with self.assertRaisesRegex(RuntimeError, "left_window_size must be -1"):
            self._converted(make_graph(1), oh.make_operatorsetid("", 25), 24)

    # Test 3: Non-Existent Op Conversion: Cos: 8 -> 6
    def test_non_existent_op(self) -> None:
        def test() -> None:
            nodes = [oh.make_node("Cos", ["X"], ["Y"])]
            graph = oh.make_graph(
                nodes,
                "test",
                [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,))],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
            )
            self._converted(graph, oh.make_operatorsetid("", 8), 6)

        self.assertRaises(RuntimeError, test)

    # A graph output that nothing produces must raise ConvertError, not crash.
    # Regression test for a SEGV in graphProtoToGraph when a top-level
    # graph output name was absent from the value map.
    def test_undefined_output(self) -> None:
        def test() -> None:
            nodes = [oh.make_node("Identity", ["X"], ["Y"])]
            # "Z" is listed as a graph output but nothing produces it.
            graph = oh.make_graph(
                nodes,
                "test",
                [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1,))],
                [oh.make_tensor_value_info("Z", onnxl.TensorProto.FLOAT, (1,))],
            )
            self._converted(graph, oh.make_operatorsetid("", 13), 14)

        self.assertRaises(version_converter.ConvertError, test)

    # A node input that nothing produces must raise ConvertError, not crash.
    def test_undefined_input(self) -> None:
        def test() -> None:
            # "W" is consumed but is neither a graph input nor an initializer.
            nodes = [oh.make_node("Add", ["X", "W"], ["Y"])]
            graph = oh.make_graph(
                nodes,
                "test",
                [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1,))],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1,))],
            )
            self._converted(graph, oh.make_operatorsetid("", 13), 14)

        self.assertRaises(version_converter.ConvertError, test)

    def test_rejects_captured_node_without_output(self) -> None:
        """Rejects a malformed Captured node instead of crashing."""
        nested_graph = oh.make_graph(
            [oh.make_node("Captured", ["X"], [], domain="custom")], "nested", [], []
        )
        carrier = oh.make_node("NestedCarrier", ["X"], [], domain="custom", payload=nested_graph)
        graph = oh.make_graph(
            [oh.make_node("Flatten", ["X"], ["Y"]), carrier],
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.INT32, (2, 2))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.INT32, (2, 2))],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 9), oh.make_operatorsetid("custom", 1)],
        )
        checker.check_model(model)

        with self.assertRaisesRegex(
            version_converter.ConvertError, "Captured node must have exactly one output"
        ):
            version_converter.convert_version(model, 8)

    # A nested (subgraph) output that resolves to a value captured from the
    # enclosing scope is handled via a dummy node, not a crash. Exercises the
    # captured-value path of graphProtoToGraph (nested=True).
    def test_nested_captured_output(self) -> None:
        # Each If branch has no nodes and an output ("X") defined only in the
        # enclosing graph, so the branch import hits the captured-value path.
        then_branch = oh.make_graph(
            [], "then", [], [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1,))]
        )
        else_branch = oh.make_graph(
            [], "else", [], [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1,))]
        )
        if_node = oh.make_node(
            "If", ["cond"], ["Y"], then_branch=then_branch, else_branch=else_branch
        )
        graph = oh.make_graph(
            [if_node],
            "test",
            [
                oh.make_tensor_value_info("cond", onnxl.TensorProto.BOOL, (1,)),
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1,))],
        )
        orig_model = oh.make_model(
            graph, producer_name="onnx-test", opset_imports=[oh.make_operatorsetid("", 13)]
        )
        converted = version_converter.convert_version(orig_model, 14)
        assert [o.name for o in converted.graph.output] == ["Y"]

    # Test Add Adapter: 8 -> 5
    def test_add_8_5(self) -> None:
        nodes = [oh.make_node("Add", ["X1", "X2"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (1,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 8), 5)
        assert converted_model.graph.node[0].op_type == "Add"
        assert converted_model.opset_import[0].version == 5

    # Test Add Adapter: 5 -> 8
    def test_add_5_8(self) -> None:
        nodes = [oh.make_node("Add", ["X1", "X2"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (1,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 5), 8)
        assert converted_model.graph.node[0].op_type == "Add"
        assert converted_model.opset_import[0].version == 8

    # Test Add Adapter: 5 -> 8, requiring insertion of an Unsqueeze node
    def test_add_5_8_with_unsqueeze(self) -> None:
        nodes = [oh.make_node("Add", ["X1", "X2"], ["Y"], axis=0, broadcast=1)]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (5, 2)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (5,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 5), 8)
        assert converted_model.graph.node[0].op_type == "Unsqueeze"
        assert converted_model.graph.node[1].op_type == "Add"
        assert converted_model.opset_import[0].version == 8

    # Test Mul Adapter: 8 -> 5
    def test_mul_8_5(self) -> None:
        nodes = [oh.make_node("Mul", ["X1", "X2"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (1,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 8), 5)
        assert converted_model.graph.node[0].op_type == "Mul"
        assert converted_model.opset_import[0].version == 5

    # Test Mul Adapter: 5 -> 8
    def test_mul_5_8(self) -> None:
        nodes = [oh.make_node("Mul", ["X1", "X2"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (1,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 5), 8)
        assert converted_model.graph.node[0].op_type == "Mul"
        assert converted_model.opset_import[0].version == 8

    def test_mul_14_13_float(self) -> None:
        graph = oh.make_graph(
            [oh.make_node("Mul", ["X1", "X2"], ["Y"])],
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (5,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted = self._converted(graph, oh.make_operatorsetid("", 14), 13)
        assert converted.graph.node[0].op_type == "Mul"
        assert converted.graph.output[0].type.tensor_type.elem_type == onnxl.TensorProto.FLOAT
        assert converted.opset_import[0].version == 13

    def test_mul_14_13_rejects_opset14_only_types(self) -> None:
        for data_type in (
            onnxl.TensorProto.UINT8,
            onnxl.TensorProto.INT8,
            onnxl.TensorProto.UINT16,
            onnxl.TensorProto.INT16,
        ):
            with self.subTest(data_type=data_type):
                graph = oh.make_graph(
                    [oh.make_node("Mul", ["X1", "X2"], ["Y"])],
                    "test",
                    [
                        oh.make_tensor_value_info("X1", data_type, (5,)),
                        oh.make_tensor_value_info("X2", data_type, (5,)),
                    ],
                    [oh.make_tensor_value_info("Y", data_type, (5,))],
                )
                with self.assertRaisesRegex(
                    RuntimeError, "operator 'Mul' is unallowed for Opset Version 13"
                ):
                    self._converted(graph, oh.make_operatorsetid("", 14), 13)

    # Test Gemm Adapter: 1 -> 8
    def test_gemm_up(self) -> None:
        nodes = [oh.make_node("Gemm", ["A", "B", "C"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("A", onnxl.TensorProto.FLOAT, (5, 5)),
                oh.make_tensor_value_info("B", onnxl.TensorProto.FLOAT, (5, 5)),
                oh.make_tensor_value_info("C", onnxl.TensorProto.FLOAT, (5, 5)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 1), 8)
        assert converted_model.graph.node[0].op_type == "Gemm"
        assert converted_model.opset_import[0].version == 8

    # Test Gemm Adapter: 8 -> 1
    def test_gemm_down(self) -> None:
        nodes = [oh.make_node("Gemm", ["A", "B", "C"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("A", onnxl.TensorProto.FLOAT, (5, 5)),
                oh.make_tensor_value_info("B", onnxl.TensorProto.FLOAT, (5, 5)),
                oh.make_tensor_value_info("C", onnxl.TensorProto.FLOAT, (5, 5)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 8), 1)
        assert converted_model.graph.node[0].op_type == "Gemm"
        assert converted_model.opset_import[0].version == 1

    def test_gemm_7_6_rejects_1d_input(self) -> None:
        # Regression test: heap-buffer-overflow when B has rank < 2
        def test() -> None:
            nodes = [oh.make_node("Gemm", ["A", "B", "C"], ["Y"])]
            graph = oh.make_graph(
                nodes,
                "test_gemm_7_6_rejects_1d_input",
                [
                    oh.make_tensor_value_info("A", onnxl.TensorProto.FLOAT, (4, 3)),
                    oh.make_tensor_value_info("B", onnxl.TensorProto.FLOAT, (28,)),
                    oh.make_tensor_value_info("C", onnxl.TensorProto.FLOAT, (4,)),
                ],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, None)],
            )
            self._converted(graph, oh.make_operatorsetid("", 7), 6)

        self.assertRaises(RuntimeError, test)

    def test_gemm_6_7_rejects_1d_input(self) -> None:
        # Regression test: heap-buffer-overflow when B has rank < 2 (upward)
        def test() -> None:
            nodes = [oh.make_node("Gemm", ["A", "B", "C"], ["Y"])]
            graph = oh.make_graph(
                nodes,
                "test_gemm_6_7_rejects_1d_input",
                [
                    oh.make_tensor_value_info("A", onnxl.TensorProto.FLOAT, (4, 3)),
                    oh.make_tensor_value_info("B", onnxl.TensorProto.FLOAT, (28,)),
                    oh.make_tensor_value_info("C", onnxl.TensorProto.FLOAT, (4,)),
                ],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, None)],
            )
            self._converted(graph, oh.make_operatorsetid("", 6), 7)

        self.assertRaises(RuntimeError, test)

    def test_gemm_7_6_rejects_1d_A(self) -> None:
        def test() -> None:
            nodes = [oh.make_node("Gemm", ["A", "B", "C"], ["Y"])]
            graph = oh.make_graph(
                nodes,
                "test_gemm_7_6_rejects_1d_A",
                [
                    oh.make_tensor_value_info("A", onnxl.TensorProto.FLOAT, (12,)),
                    oh.make_tensor_value_info("B", onnxl.TensorProto.FLOAT, (3, 4)),
                    oh.make_tensor_value_info("C", onnxl.TensorProto.FLOAT, (4,)),
                ],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, None)],
            )
            self._converted(graph, oh.make_operatorsetid("", 7), 6)

        self.assertRaises(RuntimeError, test)

    def test_gemm_6_7_rejects_1d_A(self) -> None:
        def test() -> None:
            nodes = [oh.make_node("Gemm", ["A", "B", "C"], ["Y"])]
            graph = oh.make_graph(
                nodes,
                "test_gemm_6_7_rejects_1d_A",
                [
                    oh.make_tensor_value_info("A", onnxl.TensorProto.FLOAT, (12,)),
                    oh.make_tensor_value_info("B", onnxl.TensorProto.FLOAT, (3, 4)),
                    oh.make_tensor_value_info("C", onnxl.TensorProto.FLOAT, (4,)),
                ],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, None)],
            )
            self._converted(graph, oh.make_operatorsetid("", 6), 7)

        self.assertRaises(RuntimeError, test)

    # Test Relu Adapter: 5 -> 7
    def test_relu_5_7(self) -> None:
        nodes = [oh.make_node("Relu", ["X"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 5), 7)
        assert converted_model.graph.node[0].op_type == "Relu"
        assert converted_model.opset_import[0].version == 7

    # Test Relu Adapter: 7 -> 5
    def test_relu_7_5(self) -> None:
        nodes = [oh.make_node("Relu", ["X"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 7), 5)
        assert converted_model.graph.node[0].op_type == "Relu"
        assert converted_model.opset_import[0].version == 5

    # Test BatchNormalization Adapter: 8 -> 5
    def test_batch_normalization_8_5(self) -> None:
        nodes = [oh.make_node("BatchNormalization", ["X", "scale", "B", "mean", "var"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("scale", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("B", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("mean", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("var", onnxl.TensorProto.FLOAT, (1,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 8), 5)
        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == 5

    # Test BatchNormalization Adapter: 5 -> 8
    def test_batch_normalization_5_8(self) -> None:
        nodes = [oh.make_node("BatchNormalization", ["X", "scale", "B", "mean", "var"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("scale", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("B", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("mean", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("var", onnxl.TensorProto.FLOAT, (1,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 5), 8)
        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == 8

    # Test Concat Adapter: 3 -> 5
    def test_concat_3_5(self) -> None:
        nodes = [oh.make_node("Concat", ["X1", "X2", "X3", "X4", "X5"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (1, 1)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (1, 1)),
                oh.make_tensor_value_info("X3", onnxl.TensorProto.FLOAT, (1, 1)),
                oh.make_tensor_value_info("X4", onnxl.TensorProto.FLOAT, (1, 1)),
                oh.make_tensor_value_info("X5", onnxl.TensorProto.FLOAT, (1, 1)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 3), 5)
        assert converted_model.graph.node[0].op_type == "Concat"
        assert converted_model.graph.node[0].attribute[0].name == "axis"
        assert converted_model.graph.node[0].attribute[0].i == 1
        assert converted_model.opset_import[0].version == 5
        checker.check_model(converted_model, full_check=True)

    # Test Concat Adapter: 5 -> 3
    def test_concat_5_3(self) -> None:
        nodes = [oh.make_node("Concat", ["X1", "X2", "X3", "X4", "X5"], ["Y"], axis=0)]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("X1", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("X2", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("X3", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("X4", onnxl.TensorProto.FLOAT, (1,)),
                oh.make_tensor_value_info("X5", onnxl.TensorProto.FLOAT, (1,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 5), 3)
        assert converted_model.graph.node[0].op_type == "Concat"
        assert converted_model.opset_import[0].version == 3

    # Test Reshape Adapter: 6 -> 4
    def test_reshape_6_4(self) -> None:
        nodes = [
            oh.make_node(
                "Constant",
                [],
                ["shape"],
                value=oh.make_tensor("", onnxl.TensorProto.INT64, [1], [5]),
            ),
            oh.make_node("Reshape", ["X", "shape"], ["Y"]),
        ]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 6), 4)
        assert converted_model.graph.node[0].op_type == "Reshape"
        assert converted_model.opset_import[0].version == 4

    # Test Reshape Adapter: 4 -> 6
    def test_reshape_4_6(self) -> None:
        nodes = [oh.make_node("Reshape", ["X"], ["Y"], shape=[5])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 4), 6)
        self._assert_reshape_initializer(converted_model, [5])
        assert converted_model.opset_import[0].version == 6

    def _assert_reshape_initializer(self, model: onnxl.ModelProto, shape: list[int]) -> None:
        self.assertEqual(len(model.graph.node), 1)
        self.assertEqual(len(model.graph.initializer), 1)
        node = model.graph.node[0]
        initializer = model.graph.initializer[0]
        self.assertEqual(node.op_type, "Reshape")
        self.assertEqual(len(node.attribute), 0)
        self.assertEqual(list(node.input), ["X", initializer.name])
        self.assertEqual(initializer.data_type, onnxl.TensorProto.INT64)
        self.assertEqual(list(initializer.dims), [len(shape)])
        self.assertEqual(list(initializer.int64_data), shape)
        checker.check_model(model, full_check=True)

    # Test Sum Adapter: 7 -> 8
    def test_sum_7_8(self) -> None:
        nodes = [oh.make_node("Sum", ["data_0", "data_1", "data_2", "data_3", "data_4"], ["sum"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("data_0", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_2", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_3", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_4", onnxl.TensorProto.FLOAT, (5,)),
            ],
            [oh.make_tensor_value_info("sum", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 7), 8)
        assert converted_model.graph.node[0].op_type == "Sum"
        assert converted_model.opset_import[0].version == 8

    # Test Sum Adapter: 5 -> 8
    def test_sum_5_8(self) -> None:
        nodes = [oh.make_node("Sum", ["data_0", "data_1", "data_2", "data_3", "data_4"], ["sum"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("data_0", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_2", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_3", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_4", onnxl.TensorProto.FLOAT, (5,)),
            ],
            [oh.make_tensor_value_info("sum", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 5), 8)
        assert converted_model.graph.node[0].op_type == "Sum"
        assert converted_model.opset_import[0].version == 8

    # Test Sum Adapter: 8 -> 5
    def test_sum_8_5(self) -> None:
        nodes = [oh.make_node("Sum", ["data_0", "data_1", "data_2", "data_3", "data_4"], ["sum"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [
                oh.make_tensor_value_info("data_0", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_2", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_3", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("data_4", onnxl.TensorProto.FLOAT, (5,)),
            ],
            [oh.make_tensor_value_info("sum", onnxl.TensorProto.FLOAT, (5,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 8), 5)
        assert converted_model.graph.node[0].op_type == "Sum"
        assert converted_model.opset_import[0].version == 5

    # Test AveragePool Adapter: 1 -> 8
    def test_averagepool_up(self) -> None:
        nodes = [oh.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[1, 1])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5, 5, 5, 5))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5, 5, 5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 1), 8)
        assert converted_model.graph.node[0].op_type == "AveragePool"
        assert converted_model.opset_import[0].version == 8

    # Test AveragePool Adapter: 8 -> 1
    def test_averagepool_down(self) -> None:
        nodes = [oh.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[1, 1])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5, 5, 5, 5))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5, 5, 5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 8), 1)
        assert converted_model.graph.node[0].op_type == "AveragePool"
        assert converted_model.opset_import[0].version == 1

    # Test Dropout Adapter: 1 -> 8
    def test_dropout_up(self) -> None:
        nodes = [oh.make_node("Dropout", ["data"], ["output"], is_test=1)]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("data", onnxl.TensorProto.FLOAT, (5, 5))],
            [oh.make_tensor_value_info("output", onnxl.TensorProto.FLOAT, (5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 1), 8)
        assert converted_model.graph.node[0].op_type == "Dropout"
        assert converted_model.opset_import[0].version == 8

    # Test Dropout Adapter: 8 -> 1
    def test_dropout_down(self) -> None:
        nodes = [oh.make_node("Dropout", ["data"], ["output"])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("data", onnxl.TensorProto.FLOAT, (5, 5))],
            [oh.make_tensor_value_info("output", onnxl.TensorProto.FLOAT, (5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 8), 1)
        assert converted_model.graph.node[0].op_type == "Dropout"
        assert converted_model.opset_import[0].version == 1

    # Test Max Adapter: 7 -> 8
    def test_max_7_8(self) -> None:
        from_opset = 7
        to_opset = 8
        data_type = onnxl.TensorProto.FLOAT
        data_shape = (2, 3, 4)

        nodes = [oh.make_node("Max", inputs=["X"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_max",
            [oh.make_tensor_value_info("X", data_type, data_shape)],
            [oh.make_tensor_value_info("Y", data_type, data_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Max"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Min Adapter: 7 -> 8
    def test_min_7_8(self) -> None:
        from_opset = 7
        to_opset = 8
        data_type = onnxl.TensorProto.FLOAT
        data_shape = (2, 3, 4)

        nodes = [oh.make_node("Min", inputs=["X"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_min",
            [oh.make_tensor_value_info("X", data_type, data_shape)],
            [oh.make_tensor_value_info("Y", data_type, data_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Min"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Mean Adapter: 7 -> 8
    def test_mean_7_8(self) -> None:
        from_opset = 7
        to_opset = 8
        data_type = onnxl.TensorProto.FLOAT
        data_shape = (3,)

        nodes = [oh.make_node("Mean", inputs=["X"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_mean",
            [oh.make_tensor_value_info("X", data_type, data_shape)],
            [oh.make_tensor_value_info("Y", data_type, data_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Mean"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test MaxPool Adapter: 1 -> 8
    def test_maxpool_up(self) -> None:
        nodes = [oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[1, 1])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5, 5, 5, 5))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5, 5, 5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 1), 8)
        assert converted_model.graph.node[0].op_type == "MaxPool"
        assert converted_model.opset_import[0].version == 8

    # Test Upsample Adapter: 6 -> 7
    def test_upsample_6_7(self) -> None:
        from_opset = 6
        to_opset = 7
        data_type = onnxl.TensorProto.FLOAT

        nodes = [
            oh.make_node(
                "Upsample",
                inputs=["X"],
                outputs=["Y"],
                mode="nearest",
                width_scale=3.0,
                height_scale=2.0,
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_upsample_6_7",
            [oh.make_tensor_value_info("X", data_type, [1, 1, 2, 2])],
            [oh.make_tensor_value_info("Y", data_type, [1, 1, 4, 6])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert len(converted_model.graph.node) == 1
        assert converted_model.graph.node[0].op_type == "Upsample"
        attribute_names = [attr.name for attr in converted_model.graph.node[0].attribute]
        assert "scales" in attribute_names
        assert "width_scale" not in attribute_names
        assert "height_scale" not in attribute_names
        assert converted_model.opset_import[0].version == to_opset

    # Test MaxPool Adapter: 8 -> 1
    def test_maxpool_down(self) -> None:
        nodes = [oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[1, 1])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5, 5, 5, 5))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (5, 5, 5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 8), 1)
        assert converted_model.graph.node[0].op_type == "MaxPool"
        assert converted_model.opset_import[0].version == 1

    # Test BatchNormalization Adapter: 8 -> 9
    def test_batch_normalization_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT
        input_shape = (1, 2, 1, 3)

        nodes = [
            oh.make_node(
                "BatchNormalization", inputs=["x", "s", "bias", "mean", "var"], outputs=["y"]
            )
        ]
        x = oh.make_tensor_value_info("x", data_type, input_shape)
        scale = oh.make_tensor_value_info("s", data_type, [input_shape[1]])
        B = oh.make_tensor_value_info("bias", data_type, [input_shape[1]])
        mean = oh.make_tensor_value_info("mean", data_type, [input_shape[1]])
        var = oh.make_tensor_value_info("var", data_type, [input_shape[1]])
        y = oh.make_tensor_value_info("y", data_type, input_shape)

        graph = oh.make_graph(nodes, "test_batchnormalization_8_9", [x, scale, B, mean, var], [y])
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == to_opset

    # Test BatchNormalization Adapter: 9 -> 8
    def test_batchnormalization_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.FLOAT
        input_shape = (2, 3, 4, 5)

        nodes = [
            oh.make_node(
                "BatchNormalization", inputs=["X", "scale", "B", "mean", "var"], outputs=["Y"]
            )
        ]
        x = oh.make_tensor_value_info("X", data_type, input_shape)
        scale = oh.make_tensor_value_info("scale", data_type, [input_shape[1]])
        B = oh.make_tensor_value_info("B", data_type, [input_shape[1]])
        mean = oh.make_tensor_value_info("mean", data_type, [input_shape[1]])
        var = oh.make_tensor_value_info("var", data_type, [input_shape[1]])
        y = oh.make_tensor_value_info("Y", data_type, input_shape)

        graph = oh.make_graph(nodes, "test_batchnormalization", [x, scale, B, mean, var], [y])
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == to_opset

    # Test Constant Adapter: 8 -> 9
    def test_constant_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT
        output_shape = [2, 3, 4]
        output_value = np.arange(24)

        nodes = [
            oh.make_node(
                "Constant",
                inputs=[],
                outputs=["Y"],
                value=oh.make_tensor("", data_type, output_shape, output_value),
            )
        ]
        graph = oh.make_graph(
            nodes, "test_constant", [], [oh.make_tensor_value_info("Y", data_type, output_shape)]
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Constant Adapter: 9 -> 8
    def test_constant_9_8(self) -> None:
        self._constant_9_8(onnxl.TensorProto.FLOAT)

    def test_constant_9_8_rejects_uint64(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"target opset 8:.*tensor\(uint64\)"):
            self._constant_9_8(onnxl.TensorProto.UINT64)

    def _constant_9_8(self, data_type: int) -> None:
        from_opset = 9
        to_opset = 8
        output_shape = [2, 3, 4]
        output_value = np.arange(24)

        nodes = [
            oh.make_node(
                "Constant",
                inputs=[],
                outputs=["Y"],
                value=oh.make_tensor("", data_type, output_shape, output_value),
            )
        ]
        graph = oh.make_graph(
            nodes, "test_constant", [], [oh.make_tensor_value_info("Y", data_type, output_shape)]
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset
        checker.check_model(converted_model, full_check=True)

    # Test Flatten Adapter: 8 -> 9
    def test_flatten_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT

        nodes = [oh.make_node("Flatten", inputs=["X"], outputs=["Y"], axis=1)]
        graph = oh.make_graph(
            nodes,
            "test_flatten",
            [oh.make_tensor_value_info("X", data_type, [2, 3, 4])],
            [oh.make_tensor_value_info("Y", data_type, [2, 12])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Flatten"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Flatten Adapter: 9 -> 8
    def test_flatten_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.UINT64

        nodes = [oh.make_node("Flatten", inputs=["X"], outputs=["Y"], axis=1)]
        graph = oh.make_graph(
            nodes,
            "test_flatten",
            [oh.make_tensor_value_info("X", data_type, [2, 3, 4])],
            [oh.make_tensor_value_info("Y", data_type, [2, 12])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[1].op_type == "Flatten"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test PRelu Adapter: 8 -> 9
    def test_prelu_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT
        input_shape = [2, 3, 4]

        nodes = [oh.make_node("PRelu", inputs=["X", "Slope"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_prelu",
            [
                oh.make_tensor_value_info("X", data_type, input_shape),
                oh.make_tensor_value_info("Slope", data_type, input_shape),
            ],
            [oh.make_tensor_value_info("Y", data_type, input_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "PRelu"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test PRelu Adapter: 9 -> 8
    def test_prelu_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.UINT64
        input_shape = [2, 3, 4]

        nodes = [oh.make_node("PRelu", inputs=["X", "Slope"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_prelu",
            [
                oh.make_tensor_value_info("X", data_type, input_shape),
                oh.make_tensor_value_info("Slope", data_type, input_shape),
            ],
            [oh.make_tensor_value_info("Y", data_type, input_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[2].op_type == "PRelu"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Greater Adapter: 8 -> 9
    def test_greater_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT
        input_shape = [2, 3, 4]

        nodes = [oh.make_node("Greater", inputs=["X1", "X2"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_greater",
            [
                oh.make_tensor_value_info("X1", data_type, input_shape),
                oh.make_tensor_value_info("X2", data_type, input_shape),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.BOOL, input_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Greater"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type == onnxl.TensorProto.BOOL
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test Greater Adapter: 9 -> 8
    def test_greater_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.UINT64
        input_shape = [2, 3, 4]

        nodes = [oh.make_node("Greater", inputs=["X1", "X2"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_greater",
            [
                oh.make_tensor_value_info("X1", data_type, input_shape),
                oh.make_tensor_value_info("X2", data_type, input_shape),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.BOOL, input_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[2].op_type == "Greater"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type == onnxl.TensorProto.BOOL
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test Less Adapter: 8 -> 9
    def test_less_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT
        input_shape = [2, 3, 4]

        nodes = [oh.make_node("Less", inputs=["X1", "X2"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_less",
            [
                oh.make_tensor_value_info("X1", data_type, input_shape),
                oh.make_tensor_value_info("X2", data_type, input_shape),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.BOOL, input_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Less"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type == onnxl.TensorProto.BOOL
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test Less Adapter: 9 -> 8
    def test_less_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.UINT64
        input_shape = [2, 3, 4]

        nodes = [oh.make_node("Less", inputs=["X1", "X2"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_less",
            [
                oh.make_tensor_value_info("X1", data_type, input_shape),
                oh.make_tensor_value_info("X2", data_type, input_shape),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.BOOL, input_shape)],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[2].op_type == "Less"
        assert (
            converted_model.graph.output[0].type.tensor_type.elem_type == onnxl.TensorProto.BOOL
        )
        assert converted_model.opset_import[0].version == to_opset

    # Test MatMul Adapter: 8 -> 9
    def test_matmul_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT

        nodes = [oh.make_node("MatMul", inputs=["X1", "X2"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_matmul",
            [
                oh.make_tensor_value_info("X1", data_type, [3, 4]),
                oh.make_tensor_value_info("X2", data_type, [4, 3]),
            ],
            [oh.make_tensor_value_info("Y", data_type, [3, 3])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "MatMul"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test MatMul Adapter: 9 -> 8
    def test_matmul_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.UINT64

        nodes = [oh.make_node("MatMul", inputs=["X1", "X2"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_matmul",
            [
                oh.make_tensor_value_info("X1", data_type, [3, 4]),
                oh.make_tensor_value_info("X2", data_type, [4, 3]),
            ],
            [oh.make_tensor_value_info("Y", data_type, [3, 3])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[2].op_type == "MatMul"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Gemm Adapter: 8 -> 9
    def test_gemm_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT

        nodes = [oh.make_node("Gemm", inputs=["X1", "X2", "X3"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_gemm",
            [
                oh.make_tensor_value_info("X1", data_type, [3, 4]),
                oh.make_tensor_value_info("X2", data_type, [4, 3]),
                oh.make_tensor_value_info("X3", data_type, [3, 3]),
            ],
            [oh.make_tensor_value_info("Y", data_type, [3, 3])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Gemm"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Gemm Adapter: 9 -> 8
    def test_gemm_9_8(self) -> None:
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.UINT64

        nodes = [oh.make_node("Gemm", inputs=["X1", "X2", "X3"], outputs=["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_gemm",
            [
                oh.make_tensor_value_info("X1", data_type, [3, 4]),
                oh.make_tensor_value_info("X2", data_type, [4, 3]),
                oh.make_tensor_value_info("X3", data_type, [3, 3]),
            ],
            [oh.make_tensor_value_info("Y", data_type, [3, 3])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[3].op_type == "Gemm"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type
        assert converted_model.opset_import[0].version == to_opset

    # Test Upsample Adapter: 8 -> 9
    def test_upsample_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT

        nodes = [
            oh.make_node(
                "Upsample",
                inputs=["X"],
                outputs=["Y"],
                mode="nearest",
                scales=[1.0, 1.0, 2.0, 3.0],
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_upsample_8_9",
            [oh.make_tensor_value_info("X", data_type, [1, 1, 2, 2])],
            [oh.make_tensor_value_info("Y", data_type, [1, 1, 4, 6])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert len(converted_model.graph.node) == 2
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.node[1].op_type == "Upsample"
        assert len(converted_model.graph.node[1].attribute) == 1
        assert converted_model.graph.node[1].attribute[0].name == "mode"
        assert converted_model.opset_import[0].version == to_opset

    def helper_upsample_with_initializer(
        self, raw_scale: bool = False, scale_name: str = "Scales"
    ) -> None:
        """Tests Upsample Adapter 9 -> 8 with an initializer."""
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.FLOAT

        nodes = [
            oh.make_node("Upsample", inputs=["X", scale_name], outputs=["Y"], mode="nearest")
        ]
        scale_value = [1.0, 1.0, 2.0, 3.0]
        scale_tensor = oh.make_tensor(
            scale_name,
            onnxl.TensorProto.FLOAT,
            [4],
            bytes(struct.pack("4f", *scale_value)) if raw_scale else scale_value,
            raw_scale,
        )
        graph = oh.make_graph(
            nodes,
            "test_upsample",
            [oh.make_tensor_value_info("X", data_type, [1, 1, 2, 2])],
            [oh.make_tensor_value_info("Y", data_type, [1, 1, 4, 6])],
            [scale_tensor],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Upsample"
        assert len(converted_model.graph.initializer) == 0
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "scales"
        assert converted_model.opset_import[0].version == to_opset

    def helper_upsample_with_constant(self, raw_scale: bool = False) -> None:
        """Helper for Upsample Adapter: 9 -> 8 with constant node."""
        from_opset = 9
        to_opset = 8
        data_type = onnxl.TensorProto.FLOAT

        scale_value = [1.0, 1.0, 2.0, 3.0]
        scale_tensor = oh.make_tensor(
            "const_value",
            onnxl.TensorProto.FLOAT,
            [4],
            bytes(struct.pack("4f", *scale_value)) if raw_scale else scale_value,
            raw_scale,
        )
        nodes = [
            oh.make_node("Constant", inputs=[], outputs=["Constant_Output"], value=scale_tensor),
            oh.make_node(
                "Upsample", inputs=["X", "Constant_Output"], outputs=["Y"], mode="nearest"
            ),
        ]
        graph = oh.make_graph(
            nodes,
            "test_upsample",
            [oh.make_tensor_value_info("X", data_type, [1, 1, 2, 2])],
            [oh.make_tensor_value_info("Y", data_type, [1, 1, 4, 6])],
            value_info=[oh.make_tensor_value_info("Constant_Output", data_type, [4])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert len(converted_model.graph.node) == 1
        assert converted_model.graph.node[0].op_type == "Upsample"
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "scales"
        assert converted_model.opset_import[0].version == to_opset

    # Test Upsample Adapter: 9 -> 8 with constant node
    def test_upsample_with_constant_node_9_8(self) -> None:
        self.helper_upsample_with_constant(raw_scale=False)

    # Test Upsample Adapter: 9 -> 8 with initializer
    def test_upsample_with_initializer_9_8(self) -> None:
        self.helper_upsample_with_initializer(raw_scale=False)

    def test_upsample_with_long_initializer_name_9_8(self) -> None:
        self.helper_upsample_with_initializer(
            raw_scale=False, scale_name="scale_initializer_name_longer_than_sso"
        )

    # Test Upsample Adapter: 9 -> 8 with raw constant
    def test_upsample_with_raw_constant_node_9_8(self) -> None:
        self.helper_upsample_with_constant(raw_scale=True)

    # Test Upsample Adapter: 9 -> 8 with raw initializer
    def test_upsample_with_raw_initializer_9_8(self) -> None:
        self.helper_upsample_with_initializer(raw_scale=True)

    # Test Scan Adapter: 8 -> 9
    def test_scan_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type = onnxl.TensorProto.FLOAT

        node1 = oh.make_node("Add", inputs=["sum_in", "next"], outputs=["sum_out"])
        node2 = oh.make_node("Identity", inputs=["sum_out"], outputs=["scan_out"])
        g = oh.make_graph(
            [node1, node2],
            "scan_body",
            [
                oh.make_tensor_value_info("sum_in", data_type, [2]),
                oh.make_tensor_value_info("next", data_type, [2]),
            ],
            [
                oh.make_tensor_value_info("sum_out", data_type, [2]),
                oh.make_tensor_value_info("scan_out", data_type, [2]),
            ],
        )
        no_sequence_lens = ""
        nodes = [
            oh.make_node(
                "Scan",
                inputs=[no_sequence_lens, "initial", "x"],
                outputs=["y", "z"],
                body=g,
                num_scan_inputs=1,
            )
        ]
        initial = oh.make_tensor_value_info("initial", data_type, [1, 2])
        x = oh.make_tensor_value_info("x", data_type, [1, 3, 2])
        y = oh.make_tensor_value_info("y", data_type, [1, 2])
        z = oh.make_tensor_value_info("z", data_type, [1, 3, 2])

        graph = oh.make_graph(nodes, "test_scan_8_9", [initial, x], [y, z])
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Scan"
        assert converted_model.opset_import[0].version == to_opset

    def test_scan_8_9_rejects_no_inputs(self) -> None:
        def test() -> None:
            nodes = [
                oh.make_node(
                    "Scan", inputs=[], outputs=["y"], body=oh.make_graph([], "body", [], [])
                )
            ]
            graph = oh.make_graph(
                nodes,
                "test_scan_no_inputs",
                [],
                [oh.make_tensor_value_info("y", onnxl.TensorProto.FLOAT, None)],
            )
            model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 8)])
            version_converter.convert_version(model, 9)

        self.assertRaises(RuntimeError, test)

    def test_scan_8_9_preserves_unshaped_input(self) -> None:
        """Scan 8 -> 9 removes the batch axis from each input.

        An input whose shape is unknown must still be kept, and will be
        unedited (the shape is unknown with or without batch axis). Only the
        sequence_lens input should be removed.
        """
        data_type = onnxl.TensorProto.FLOAT
        body = oh.make_graph(
            [
                oh.make_node("Add", ["sum_in", "next_in"], ["sum_out"]),
                oh.make_node("Identity", ["sum_out"], ["scan_out"]),
            ],
            "scan_body",
            [
                oh.make_tensor_value_info("sum_in", data_type, [2]),
                oh.make_tensor_value_info("next_in", data_type, [2]),
            ],
            [
                oh.make_tensor_value_info("sum_out", data_type, [2]),
                oh.make_tensor_value_info("scan_out", data_type, [2]),
            ],
        )
        # A custom op produces `x` with no inferable shape, so it reaches the
        # Scan 8 -> 9 with no shape.
        my_op = oh.make_node("MyOp", ["raw"], ["x"], domain="my.domain")
        scan = oh.make_node(
            "Scan", ["", "initial", "x"], ["y", "z"], body=body, num_scan_inputs=1
        )
        graph = oh.make_graph(
            [my_op, scan],
            "test_scan_8_9_unshaped_input",
            [
                oh.make_tensor_value_info("initial", data_type, [1, 2]),
                oh.make_tensor_value_info("raw", data_type, [1, 3, 2]),
            ],
            [
                oh.make_tensor_value_info("y", data_type, [1, 2]),
                oh.make_tensor_value_info("z", data_type, [1, 3, 2]),
            ],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 8), oh.make_operatorsetid("my.domain", 1)],
        )
        checker.check_model(model)

        converted = version_converter.convert_version(model, 9)
        checker.check_model(converted, full_check=True)

        scan_node = next(n for n in converted.graph.node if n.op_type == "Scan")
        # The empty sequence_lens is removed, but the unshaped scan input is kept.
        assert list(scan_node.input) == ["initial", "x"]

    def test_scan_9_8_with_valid_node(self) -> None:
        data_type = onnxl.TensorProto.FLOAT
        node1 = oh.make_node("Add", inputs=["sum_in", "next"], outputs=["sum_out"])
        node2 = oh.make_node("Identity", inputs=["sum_out"], outputs=["scan_out"])
        body = oh.make_graph(
            [node1, node2],
            "scan_body",
            [
                oh.make_tensor_value_info("sum_in", data_type, [2]),
                oh.make_tensor_value_info("next", data_type, [2]),
            ],
            [
                oh.make_tensor_value_info("sum_out", data_type, [2]),
                oh.make_tensor_value_info("scan_out", data_type, [2]),
            ],
        )
        nodes = [
            oh.make_node(
                "Scan", inputs=["initial", "x"], outputs=["y", "z"], body=body, num_scan_inputs=1
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_scan_9_8",
            [
                oh.make_tensor_value_info("initial", data_type, [2]),
                oh.make_tensor_value_info("x", data_type, [3, 2]),
            ],
            [
                oh.make_tensor_value_info("y", data_type, [2]),
                oh.make_tensor_value_info("z", data_type, [3, 2]),
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 9), 8)
        assert converted_model.graph.node[0].op_type == "Scan"
        assert converted_model.opset_import[0].version == 8

    def test_convert_version_ai_onnx_domain_spelling_preserves_custom_domain(self) -> None:
        node = oh.make_node("Add", inputs=["X", "Y"], outputs=["Z"])
        graph = oh.make_graph(
            [node],
            "test_default_domain_ai_onnx_spelling",
            [
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [1]),
                oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [1]),
            ],
            [oh.make_tensor_value_info("Z", onnxl.TensorProto.FLOAT, [1])],
        )
        model = oh.make_model(
            graph,
            opset_imports=[
                oh.make_operatorsetid("ai.onnx", 9),
                oh.make_operatorsetid("custom.domain", 1),
            ],
        )
        converted_model = version_converter.convert_version(model, 8)
        checker.check_model(converted_model)

        opset_by_domain = {opset.domain: opset.version for opset in converted_model.opset_import}
        assert opset_by_domain["ai.onnx"] == 8
        assert opset_by_domain["custom.domain"] == 1

    def _resize_18_17_converted(
        self,
        *,
        use_sizes: bool = True,
        antialias: int | None = None,
        keep_aspect_ratio_policy: str | None = None,
        axes: list[int] | None = None,
    ) -> onnxl.ModelProto:
        attributes: dict[str, object] = {
            "mode": "nearest",
            "coordinate_transformation_mode": "asymmetric",
            "nearest_mode": "floor",
        }
        if antialias is not None:
            attributes["antialias"] = antialias
        if keep_aspect_ratio_policy is not None:
            attributes["keep_aspect_ratio_policy"] = keep_aspect_ratio_policy
        if axes is not None:
            attributes["axes"] = axes

        parameter_shape = (len(axes),) if axes is not None else (4,)
        if use_sizes:
            resize_inputs = ["X", "", "", "resize_parameter"]
            parameter_type = onnxl.TensorProto.INT64
        else:
            resize_inputs = ["X", "", "resize_parameter"]
            parameter_type = onnxl.TensorProto.FLOAT

        graph = oh.make_graph(
            [oh.make_node("Resize", resize_inputs, ["Y"], **attributes)],
            "test_resize_18_17",
            [
                oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 1, 2, 2)),
                oh.make_tensor_value_info("resize_parameter", parameter_type, parameter_shape),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 1, 4, 4))],
        )
        return self._converted(graph, oh.make_operatorsetid("", 18), 17)

    def test_resize_18_17_converts_scales(self) -> None:
        converted = self._resize_18_17_converted(use_sizes=False)
        resize = converted.graph.node[0]
        assert converted.opset_import[0].version == 17
        assert resize.op_type == "Resize"
        assert list(resize.input) == ["X", "", "resize_parameter"]

    def test_resize_18_17_converts_sizes(self) -> None:
        converted = self._resize_18_17_converted(use_sizes=True)
        resize = converted.graph.node[0]
        assert converted.opset_import[0].version == 17
        assert resize.op_type == "Resize"
        assert list(resize.input) == ["X", "", "", "resize_parameter"]

    def test_resize_18_17_removes_default_attributes(self) -> None:
        converted = self._resize_18_17_converted(antialias=0, keep_aspect_ratio_policy="stretch")
        attributes = {
            attribute.name: attribute for attribute in converted.graph.node[0].attribute
        }
        self.assertNotIn("antialias", attributes)
        self.assertNotIn("keep_aspect_ratio_policy", attributes)
        assert attributes["mode"].s == b"nearest"
        assert attributes["coordinate_transformation_mode"].s == b"asymmetric"
        assert attributes["nearest_mode"].s == b"floor"

    def test_resize_18_17_rejects_antialias(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "antialias=1"):
            self._resize_18_17_converted(antialias=1)

    def test_resize_18_17_rejects_aspect_ratio_policy(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "keep_aspect_ratio_policy"):
            self._resize_18_17_converted(keep_aspect_ratio_policy="not_larger")

    def test_resize_18_17_rejects_axes(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "axes"):
            self._resize_18_17_converted(axes=[2, 3])

    # Test Cast Adapter: 8 -> 9
    def test_cast_8_9(self) -> None:
        from_opset = 8
        to_opset = 9
        data_type_from = onnxl.TensorProto.FLOAT
        data_type_to = onnxl.TensorProto.UINT32

        nodes = [oh.make_node("Cast", inputs=["X"], outputs=["Y"], to=onnxl.TensorProto.UINT32)]
        graph = oh.make_graph(
            nodes,
            "test_cast",
            [oh.make_tensor_value_info("X", data_type_from, [2, 3])],
            [oh.make_tensor_value_info("Y", data_type_to, [2, 3])],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "Cast"
        assert converted_model.graph.output[0].type.tensor_type.elem_type == data_type_to
        assert converted_model.opset_import[0].version == to_opset

    # Test Split Adapter: 13 -> 12
    def test_split_13_12(self) -> None:
        nodes = [
            oh.make_node(
                "Constant",
                [],
                ["split"],
                value=oh.make_tensor("", onnxl.TensorProto.INT64, [2], [2, 3]),
            ),
            oh.make_node("Split", ["X", "split"], ["Y1", "Y2"]),
        ]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,))],
            [
                oh.make_tensor_value_info("Y1", onnxl.TensorProto.FLOAT, (2,)),
                oh.make_tensor_value_info("Y2", onnxl.TensorProto.FLOAT, (3,)),
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 13), 12)
        assert converted_model.graph.node[0].op_type == "Split"
        assert converted_model.opset_import[0].version == 12

    def test_split_with_optional_input(self) -> None:
        nodes = [oh.make_node("Split", ["X"], ["Y1", "Y2"], axis=1)]
        graph = oh.make_graph(
            nodes,
            "test_split_optional_input",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (6,))],
            [
                oh.make_tensor_value_info("Y1", onnxl.TensorProto.FLOAT, (3,)),
                oh.make_tensor_value_info("Y2", onnxl.TensorProto.FLOAT, (3,)),
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 12), 18)
        assert converted_model.graph.node[0].op_type == "Split"
        assert converted_model.opset_import[0].version == 18
        assert len(converted_model.graph.node[0].output) == 2

    # Test Split Adapter: 12 -> 13
    def test_split_12_13(self) -> None:
        nodes = [oh.make_node("Split", ["X"], ["Y1", "Y2"], split=[2, 3])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5,))],
            [
                oh.make_tensor_value_info("Y1", onnxl.TensorProto.FLOAT, (2,)),
                oh.make_tensor_value_info("Y2", onnxl.TensorProto.FLOAT, (3,)),
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 12), 13)
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.node[1].op_type == "Split"
        assert converted_model.opset_import[0].version == 13

    # Test Split Adapter: 13 -> 12 with optional split input
    def test_split_13_12_optional_input(self) -> None:
        nodes = [oh.make_node("Split", ["X"], ["Y1", "Y2"], axis=0)]
        graph = oh.make_graph(
            nodes,
            "test_split_13_12_optional",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (10,))],
            [
                oh.make_tensor_value_info("Y1", onnxl.TensorProto.FLOAT, (5,)),
                oh.make_tensor_value_info("Y2", onnxl.TensorProto.FLOAT, (5,)),
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 13), 12)
        assert converted_model.graph.node[0].op_type == "Split"
        assert converted_model.opset_import[0].version == 12

    # Test AxesInputToAttribute Adapter: 13 -> 12
    def test_axes_input_to_attr_13_12(self) -> None:
        nodes = [
            oh.make_node(
                "Constant",
                [],
                ["axes"],
                value=oh.make_tensor("", onnxl.TensorProto.INT64, [1], [0]),
            ),
            oh.make_node("ReduceSum", ["X", "axes"], ["Y"]),
        ]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5, 5))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 13), 12)
        assert converted_model.graph.node[0].op_type == "ReduceSum"
        assert converted_model.opset_import[0].version == 12

    def test_reduce_downgrade_noop_with_empty_axes(self) -> None:
        reductions = [
            ("ReduceSum", 13, 12),
            ("ReduceL1", 18, 17),
            ("ReduceL2", 18, 17),
            ("ReduceLogSum", 18, 17),
            ("ReduceLogSumExp", 18, 17),
            ("ReduceMax", 18, 13),
            ("ReduceMean", 18, 17),
            ("ReduceMin", 18, 17),
            ("ReduceProd", 18, 17),
            ("ReduceSumSquare", 18, 17),
        ]
        for op_type, from_opset, to_opset in reductions:
            for axes_source in ("absent", "undefined", "initializer", "constant"):
                for axes in ([], [1]):
                    if axes_source in ("absent", "undefined") and axes:
                        continue
                    for noop in (0, 1):
                        with self.subTest(
                            op_type=op_type, axes_source=axes_source, axes=axes, noop=noop
                        ):
                            inputs = ["X"]
                            nodes = []
                            initializers = []
                            if axes_source == "undefined":
                                inputs.append("")
                            elif axes_source in ("initializer", "constant"):
                                inputs.append("axes")
                                tensor = oh.make_tensor(
                                    "axes", onnxl.TensorProto.INT64, [len(axes)], axes
                                )
                                if axes_source == "initializer":
                                    initializers.append(tensor)
                                else:
                                    nodes.append(
                                        oh.make_node("Constant", [], ["axes"], value=tensor)
                                    )
                            nodes.append(
                                oh.make_node(
                                    op_type, inputs, ["Y"], keepdims=1, noop_with_empty_axes=noop
                                )
                            )
                            graph = oh.make_graph(
                                nodes,
                                "test",
                                [
                                    oh.make_tensor_value_info(
                                        "X", onnxl.TensorProto.FLOAT, (2, 3, 4)
                                    )
                                ],
                                [
                                    oh.make_tensor_value_info(
                                        "Y",
                                        onnxl.TensorProto.FLOAT,
                                        (2, 1, 4) if axes else ((2, 3, 4) if noop else (1, 1, 1)),
                                    )
                                ],
                                initializers,
                            )
                            if noop == 1 and not axes:
                                with self.assertRaisesRegex(RuntimeError, "noop_with_empty_axes"):
                                    self._converted(
                                        graph, oh.make_operatorsetid("", from_opset), to_opset
                                    )
                            else:
                                converted = self._converted(
                                    graph, oh.make_operatorsetid("", from_opset), to_opset
                                )
                                node = converted.graph.node[0]
                                self.assertEqual(node.op_type, op_type)
                                self.assertEqual(list(node.input), ["X"])
                                attributes = {a.name: a for a in node.attribute}
                                self.assertNotIn("noop_with_empty_axes", attributes)
                                self.assertEqual(attributes["keepdims"].i, 1)
                                if axes_source in ("initializer", "constant"):
                                    self.assertEqual(list(attributes["axes"].ints), axes)
                                else:
                                    self.assertNotIn("axes", attributes)

    # Test AxesAttributeToInput Adapter: 12 -> 13
    def test_axes_attr_to_input_12_13(self) -> None:
        nodes = [oh.make_node("ReduceSum", ["X"], ["Y"], axes=[0])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5, 5))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 12), 13)
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.opset_import[0].version == 13

    # Test AxesInputToAttribute Adapter: 13 -> 11 with optional axes input
    def test_squeeze_13_11_optional_axes(self) -> None:
        nodes = [oh.make_node("Squeeze", ["X"], ["Y"])]
        graph = oh.make_graph(
            nodes,
            "test_squeeze_13_11_optional",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 10, 1))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (10,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 13), 11)
        assert converted_model.graph.node[0].op_type == "Squeeze"
        assert converted_model.opset_import[0].version == 11

    # Test Reshape Adapter: 4 -> 5 with shape attribute becoming input
    def test_reshape_4_5_optional_shape(self) -> None:
        nodes = [oh.make_node("Reshape", ["X"], ["Y"], shape=[2, 5])]
        graph = oh.make_graph(
            nodes,
            "test_reshape_4_5",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (10,))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (2, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 4), 5)
        self._assert_reshape_initializer(converted_model, [2, 5])
        assert converted_model.opset_import[0].version == 5

    # Test Resize Adapter: 10 -> 11
    def test_resize_10_11_bounds_check(self) -> None:
        nodes = [
            oh.make_node(
                "Constant",
                [],
                ["scales"],
                value=oh.make_tensor("", onnxl.TensorProto.FLOAT, [4], [1.0, 1.0, 2.0, 2.0]),
            ),
            oh.make_node("Resize", ["X", "scales"], ["Y"], mode="nearest"),
        ]
        graph = oh.make_graph(
            nodes,
            "test_resize_10_11",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 1, 2, 2))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 1, 4, 4))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 10), 11)
        assert converted_model.opset_import[0].version == 11

    # Test Scatter Adapter: 10 -> 11
    def test_scatter_10_11_bounds_check(self) -> None:
        nodes = [oh.make_node("Scatter", ["data", "indices", "updates"], ["Y"], axis=0)]
        graph = oh.make_graph(
            nodes,
            "test_scatter_10_11",
            [
                oh.make_tensor_value_info("data", onnxl.TensorProto.FLOAT, (3,)),
                oh.make_tensor_value_info("indices", onnxl.TensorProto.INT64, (2,)),
                oh.make_tensor_value_info("updates", onnxl.TensorProto.FLOAT, (2,)),
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (3,))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 10), 11)
        assert converted_model.graph.node[0].op_type == "ScatterElements"
        assert converted_model.opset_import[0].version == 11

    # Test Slice Adapter: 9 -> 10
    def test_slice_9_10(self) -> None:
        nodes = [oh.make_node("Slice", ["X"], ["Y"], axes=[0, 1], starts=[0, 0], ends=[3, 10])]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (20, 10, 5))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (3, 10, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 9), 10)
        assert converted_model.graph.node[0].op_type == "Constant"
        assert converted_model.graph.node[1].op_type == "Constant"
        assert converted_model.graph.node[2].op_type == "Constant"
        assert converted_model.graph.node[3].op_type == "Slice"
        assert converted_model.opset_import[0].version == 10
        assert len(converted_model.graph.node[3].input) == 4
        assert len(converted_model.graph.node[3].attribute) == 0

    # Test RNN Adapter: 13 -> 14
    def test_rnn_13_14(self) -> None:
        from_opset = 13
        to_opset = 14
        data_type = onnxl.TensorProto.FLOAT
        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            oh.make_node(
                "RNN", inputs=["X", "W", "R"], outputs=["", "Y_h"], hidden_size=hidden_size
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_rnn",
            [
                oh.make_tensor_value_info("X", data_type, [seq_length, batch_size, input_size]),
                oh.make_tensor_value_info(
                    "W", data_type, [num_directions, hidden_size, input_size]
                ),
                oh.make_tensor_value_info(
                    "R", data_type, [num_directions, hidden_size, hidden_size]
                ),
                oh.make_tensor_value_info("B", data_type, [num_directions, 2 * hidden_size]),
            ],
            [
                oh.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "RNN"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "layout"

    # Test GRU Adapter: 13 -> 14
    def test_gru_13_14(self) -> None:
        from_opset = 13
        to_opset = 14
        data_type = onnxl.TensorProto.FLOAT
        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            oh.make_node(
                "GRU", inputs=["X", "W", "R"], outputs=["", "Y_h"], hidden_size=hidden_size
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_gru",
            [
                oh.make_tensor_value_info("X", data_type, [seq_length, batch_size, input_size]),
                oh.make_tensor_value_info(
                    "W", data_type, [num_directions, 3 * hidden_size, input_size]
                ),
                oh.make_tensor_value_info(
                    "R", data_type, [num_directions, 3 * hidden_size, hidden_size]
                ),
                oh.make_tensor_value_info("B", data_type, [num_directions, 6 * hidden_size]),
            ],
            [
                oh.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "GRU"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "layout"

    # Test LSTM Adapter: 13 -> 14
    def test_lstm_13_14(self) -> None:
        from_opset = 13
        to_opset = 14
        data_type = onnxl.TensorProto.FLOAT
        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            oh.make_node(
                "LSTM", inputs=["X", "W", "R"], outputs=["", "Y_h"], hidden_size=hidden_size
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_lstm",
            [
                oh.make_tensor_value_info("X", data_type, [seq_length, batch_size, input_size]),
                oh.make_tensor_value_info(
                    "W", data_type, [num_directions, 4 * hidden_size, input_size]
                ),
                oh.make_tensor_value_info(
                    "R", data_type, [num_directions, 4 * hidden_size, hidden_size]
                ),
                oh.make_tensor_value_info("B", data_type, [num_directions, 8 * hidden_size]),
            ],
            [
                oh.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "LSTM"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 2
        assert converted_model.graph.node[0].attribute[1].name == "layout"

    # Test RNN Adapter: 14 -> 13
    def test_rnn_14_13(self) -> None:
        from_opset = 14
        to_opset = 13
        data_type = onnxl.TensorProto.FLOAT
        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            oh.make_node(
                "RNN",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
                layout=0,
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_rnn",
            [
                oh.make_tensor_value_info("X", data_type, [seq_length, batch_size, input_size]),
                oh.make_tensor_value_info(
                    "W", data_type, [num_directions, hidden_size, input_size]
                ),
                oh.make_tensor_value_info(
                    "R", data_type, [num_directions, hidden_size, hidden_size]
                ),
                oh.make_tensor_value_info("B", data_type, [num_directions, 2 * hidden_size]),
            ],
            [
                oh.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "RNN"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 1

    # Test GRU Adapter: 14 -> 13
    def test_gru_14_13(self) -> None:
        from_opset = 14
        to_opset = 13
        data_type = onnxl.TensorProto.FLOAT
        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            oh.make_node(
                "GRU",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
                layout=0,
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_gru",
            [
                oh.make_tensor_value_info("X", data_type, [seq_length, batch_size, input_size]),
                oh.make_tensor_value_info(
                    "W", data_type, [num_directions, 3 * hidden_size, input_size]
                ),
                oh.make_tensor_value_info(
                    "R", data_type, [num_directions, 3 * hidden_size, hidden_size]
                ),
                oh.make_tensor_value_info("B", data_type, [num_directions, 6 * hidden_size]),
            ],
            [
                oh.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "GRU"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 1

    # Test LSTM Adapter: 14 -> 13
    def test_lstm_14_13(self) -> None:
        from_opset = 14
        to_opset = 13
        data_type = onnxl.TensorProto.FLOAT
        seq_length = 1
        batch_size = 2
        input_size = 3
        num_directions = 1
        hidden_size = 5

        nodes = [
            oh.make_node(
                "LSTM",
                inputs=["X", "W", "R"],
                outputs=["", "Y_h"],
                hidden_size=hidden_size,
                layout=0,
            )
        ]
        graph = oh.make_graph(
            nodes,
            "test_lstm",
            [
                oh.make_tensor_value_info("X", data_type, [seq_length, batch_size, input_size]),
                oh.make_tensor_value_info(
                    "W", data_type, [num_directions, 4 * hidden_size, input_size]
                ),
                oh.make_tensor_value_info(
                    "R", data_type, [num_directions, 4 * hidden_size, hidden_size]
                ),
                oh.make_tensor_value_info("B", data_type, [num_directions, 8 * hidden_size]),
            ],
            [
                oh.make_tensor_value_info(
                    "Y_h", data_type, [num_directions, batch_size, hidden_size]
                )
            ],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted_model.graph.node[0].op_type == "LSTM"
        assert converted_model.opset_import[0].version == to_opset
        assert len(converted_model.graph.node[0].attribute) == 1

    # Test Pad Adapter: 10 -> 11
    def test_pad_10_11(self) -> None:
        pads = (0, 1, 2, 0, 2, 1)
        nodes = [oh.make_node("Pad", ["X"], ["Y"], pads=pads)]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 2, 2))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 10), 11)
        assert converted_model.graph.node[1].op_type == "Pad"
        assert converted_model.opset_import[0].version == 11

    def test_pad_with_value_10_11(self) -> None:
        pads = (0, 1, 2, 0, 2, 1)
        nodes = [oh.make_node("Pad", ["X"], ["Y"], pads=pads, value=1.0)]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 2, 2))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 5, 5))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 10), 11)
        assert converted_model.graph.node[1].op_type == "Pad"
        assert converted_model.opset_import[0].version == 11

    # Test that subgraphs are converted
    def test_if_subgraph_10_11(self) -> None:
        from_opset = 10
        to_opset = 11
        data_type = onnxl.TensorProto.FLOAT
        data_shape = [2]

        subg1_node = [
            oh.make_node("Clip", inputs=["sub_in"], outputs=["sub_out"], min=2.0, max=3.0)
        ]
        subg1 = oh.make_graph(
            subg1_node,
            "then_g",
            [oh.make_tensor_value_info("sub_in", data_type, data_shape)],
            [oh.make_tensor_value_info("sub_out", data_type, data_shape)],
        )

        subg2_node = [
            oh.make_node("Clip", inputs=["sub_in"], outputs=["sub_out"], min=2.0, max=3.0)
        ]
        subg2 = oh.make_graph(
            subg2_node,
            "then_g",
            [oh.make_tensor_value_info("sub_in", data_type, data_shape)],
            [oh.make_tensor_value_info("sub_out", data_type, data_shape)],
        )

        node = [
            oh.make_node(
                "If", inputs=["cond"], outputs=["out"], then_branch=subg1, else_branch=subg2
            )
        ]
        init = [oh.make_tensor("sub_in", data_type, data_shape, [4.0, 5.0])]
        graph = oh.make_graph(
            node,
            "test_subgraphs",
            [oh.make_tensor_value_info("cond", onnxl.TensorProto.BOOL, [])],
            [oh.make_tensor_value_info("out", data_type, data_shape)],
            init,
        )
        converted = self._converted(graph, oh.make_operatorsetid("", from_opset), to_opset)
        assert converted.graph.node[0].op_type == "If"
        assert converted.opset_import[0].version == to_opset
        assert converted.graph.node[0].attribute[0].g.node[2].op_type == "Clip"
        assert len(converted.graph.node[0].attribute[0].g.node[2].attribute) == 0
        assert converted.graph.node[0].attribute[1].g.node[2].op_type == "Clip"
        assert len(converted.graph.node[0].attribute[1].g.node[2].attribute) == 0

    # Test initializer not in graph input (above IR4)
    def test_initializer_not_in_input_above_ir4(self) -> None:
        nodes = [oh.make_node("BatchNormalization", ["X", "scale", "B", "mean", "var"], ["Y"])]
        scale_tensor = oh.make_tensor("scale", onnxl.TensorProto.FLOAT, [2], [0.55, 0.72])
        b_tensor = oh.make_tensor("B", onnxl.TensorProto.FLOAT, [2], [0.60, 0.54])
        mean_tensor = oh.make_tensor("mean", onnxl.TensorProto.FLOAT, [2], [0.42, 0.65])
        var_tensor = oh.make_tensor("var", onnxl.TensorProto.FLOAT, [2], [0.44, 0.89])

        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 2, 2, 3))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 2, 2, 3))],
            [scale_tensor, b_tensor, mean_tensor, var_tensor],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 11), 12)
        assert converted_model.graph.node[0].op_type == "BatchNormalization"
        assert converted_model.opset_import[0].version == 12

    def test_softmax_12_13(self) -> None:
        axis = 0
        nodes = [oh.make_node("Softmax", ["X"], ["Y"], axis=axis)]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 2, 3))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 2, 3))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 11), 13)
        assert converted_model.graph.node[0].op_type == "Shape"
        assert converted_model.graph.node[1].op_type == "Flatten"
        assert converted_model.graph.node[1].attribute[0].name == "axis"
        assert converted_model.graph.node[1].attribute[0].i == axis
        assert converted_model.graph.node[2].op_type == "Softmax"
        assert converted_model.graph.node[2].attribute[0].name == "axis"
        assert converted_model.graph.node[2].attribute[0].i == -1
        assert converted_model.graph.node[3].op_type == "Reshape"
        assert converted_model.opset_import[0].version == 13

    def test_softmax_13_12(self) -> None:
        axis = -1
        nodes = [oh.make_node("Softmax", ["X"], ["Y"], axis=axis)]
        graph = oh.make_graph(
            nodes,
            "test",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 2, 3))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 2, 3))],
        )
        converted_model = self._converted(graph, oh.make_operatorsetid("", 13), 12)
        assert converted_model.graph.node[0].op_type == "Softmax"
        assert converted_model.graph.node[0].attribute[0].name == "axis"
        assert converted_model.graph.node[0].attribute[0].i == 2
        assert converted_model.opset_import[0].version == 12

    def test_softmax_13_12_rejects_reshape_without_output(self) -> None:
        graph = oh.make_graph(
            [
                oh.make_node("Softmax", ["X"], ["Y"], axis=-1),
                oh.make_node("Reshape", ["Y"], [], domain="local.test"),
            ],
            "test_softmax_13_12_rejects_reshape_without_output",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (1, 2))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 2))],
        )
        model = oh.make_model(
            graph,
            opset_imports=[oh.make_operatorsetid("", 13), oh.make_operatorsetid("local.test", 1)],
        )
        checker.check_model(model)

        with self.assertRaisesRegex(RuntimeError, "Reshape node must have at least 1 output"):
            version_converter.convert_version(model, 12)

    # Test rejects_missing_required_inputs (expanded from parameterized)
    def test_rejects_missing_required_inputs_cast_9_8(self) -> None:
        def test() -> None:
            nodes = [oh.make_node("Cast", [], ["Y"], to=onnxl.TensorProto.FLOAT)]
            graph = oh.make_graph(
                nodes,
                "test_cast_9_8_rejects_missing_input",
                [],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1,))],
            )
            self._converted(graph, oh.make_operatorsetid("", 9), 8)

        self.assertRaises(RuntimeError, test)

    def test_rejects_missing_required_inputs_softmax_12_13(self) -> None:
        def test() -> None:
            nodes = [oh.make_node("Softmax", [], ["Y"], axis=1)]
            graph = oh.make_graph(
                nodes,
                "test_softmax_12_13_rejects_missing_input",
                [],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1,))],
            )
            self._converted(graph, oh.make_operatorsetid("", 12), 13)

        self.assertRaises(RuntimeError, test)

    def test_rejects_missing_required_inputs_upsample_9_10(self) -> None:
        def test() -> None:
            nodes = [oh.make_node("Upsample", [], ["Y"], mode="nearest")]
            graph = oh.make_graph(
                nodes,
                "test_upsample_9_10_rejects_missing_input",
                [],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 1, 2, 2))],
            )
            self._converted(graph, oh.make_operatorsetid("", 9), 10)

        self.assertRaises(RuntimeError, test)

    # Where 16 -> 15
    def test_where_16_15_success(self) -> None:
        nodes = [oh.make_node("Where", ["cond", "x", "y"], ["out"])]
        graph = oh.make_graph(
            nodes,
            "where",
            [
                oh.make_tensor_value_info("cond", onnxl.TensorProto.BOOL, (2, 3)),
                oh.make_tensor_value_info("x", onnxl.TensorProto.FLOAT, (2, 3)),
                oh.make_tensor_value_info("y", onnxl.TensorProto.FLOAT, (2, 3)),
            ],
            [oh.make_tensor_value_info("out", onnxl.TensorProto.FLOAT, (2, 3))],
        )
        converted = self._converted(graph, oh.make_operatorsetid("", 16), 15)
        assert converted.opset_import[0].version == 15

    def test_where_bfloat16_16_15_fails(self) -> None:
        def test() -> None:
            nodes = [oh.make_node("Where", ["cond", "x", "y"], ["out"])]
            graph = oh.make_graph(
                nodes,
                "where_bf16",
                [
                    oh.make_tensor_value_info("cond", onnxl.TensorProto.BOOL, (2, 3)),
                    oh.make_tensor_value_info("x", onnxl.TensorProto.BFLOAT16, (2, 3)),
                    oh.make_tensor_value_info("y", onnxl.TensorProto.BFLOAT16, (2, 3)),
                ],
                [oh.make_tensor_value_info("out", onnxl.TensorProto.BFLOAT16, (2, 3))],
            )
            self._converted(graph, oh.make_operatorsetid("", 16), 15)

        self.assertRaises(RuntimeError, test)

    def _make_scatter_graph(
        self, op_name: str, dtype: int = onnxl.TensorProto.FLOAT, reduction: str | None = None
    ) -> onnxl.GraphProto:
        """Builds a graph for ScatterElements or ScatterND with standard test shapes."""
        scatter_graph_config = {
            "ScatterElements": ((2, 3), (2, 3), (2, 3), {"axis": 0}),
            "ScatterND": ((4, 5), (2, 1), (2, 5), {}),
        }
        data_s, indices_s, updates_s, attrs = scatter_graph_config[op_name]
        attrs = dict(attrs)
        if reduction is not None:
            attrs["reduction"] = reduction
        nodes = [oh.make_node(op_name, ["data", "indices", "updates"], ["out"], **attrs)]
        return oh.make_graph(
            nodes,
            op_name.lower(),
            [
                oh.make_tensor_value_info("data", dtype, data_s),
                oh.make_tensor_value_info("indices", onnxl.TensorProto.INT64, indices_s),
                oh.make_tensor_value_info("updates", dtype, updates_s),
            ],
            [oh.make_tensor_value_info("out", dtype, data_s)],
        )

    # Scatter 16 -> 15: FLOAT with "none" reduction succeeds
    def test_scatter_elements_16_15_success(self) -> None:
        graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT, "none")
        converted = self._converted(graph, oh.make_operatorsetid("", 16), 15)
        assert converted.opset_import[0].version == 15

    def test_scatter_nd_16_15_success(self) -> None:
        graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT, "none")
        converted = self._converted(graph, oh.make_operatorsetid("", 16), 15)
        assert converted.opset_import[0].version == 15

    # Scatter 16 -> 15: bfloat16 fails
    def test_scatter_elements_16_15_bfloat16_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.BFLOAT16)
            self._converted(graph, oh.make_operatorsetid("", 16), 15)

        self.assertRaises(RuntimeError, test)

    def test_scatter_nd_16_15_bfloat16_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.BFLOAT16)
            self._converted(graph, oh.make_operatorsetid("", 16), 15)

        self.assertRaises(RuntimeError, test)

    # Scatter 16 -> 15: reduction "add" / "mul" fails
    def test_scatter_elements_16_15_reduction_add_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT, "add")
            self._converted(graph, oh.make_operatorsetid("", 16), 15)

        self.assertRaises(RuntimeError, test)

    def test_scatter_elements_16_15_reduction_mul_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT, "mul")
            self._converted(graph, oh.make_operatorsetid("", 16), 15)

        self.assertRaises(RuntimeError, test)

    def test_scatter_nd_16_15_reduction_add_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT, "add")
            self._converted(graph, oh.make_operatorsetid("", 16), 15)

        self.assertRaises(RuntimeError, test)

    def test_scatter_nd_16_15_reduction_mul_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT, "mul")
            self._converted(graph, oh.make_operatorsetid("", 16), 15)

        self.assertRaises(RuntimeError, test)

    # Scatter 18 -> 17: reduction "max" / "min" fails
    def test_scatter_elements_18_17_reduction_max_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT, "max")
            self._converted(graph, oh.make_operatorsetid("", 18), 17)

        self.assertRaises(RuntimeError, test)

    def test_scatter_elements_18_17_reduction_min_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT, "min")
            self._converted(graph, oh.make_operatorsetid("", 18), 17)

        self.assertRaises(RuntimeError, test)

    def test_scatter_nd_18_17_reduction_max_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT, "max")
            self._converted(graph, oh.make_operatorsetid("", 18), 17)

        self.assertRaises(RuntimeError, test)

    def test_scatter_nd_18_17_reduction_min_fails(self) -> None:
        def test() -> None:
            graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT, "min")
            self._converted(graph, oh.make_operatorsetid("", 18), 17)

        self.assertRaises(RuntimeError, test)

    # Scatter 18 -> 17: allowed reductions succeed
    def test_scatter_elements_18_17_no_reduction_success(self) -> None:
        graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT)
        converted = self._converted(graph, oh.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    def test_scatter_elements_18_17_none_reduction_success(self) -> None:
        graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT, "none")
        converted = self._converted(graph, oh.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    def test_scatter_elements_18_17_add_reduction_success(self) -> None:
        graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT, "add")
        converted = self._converted(graph, oh.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    def test_scatter_elements_18_17_mul_reduction_success(self) -> None:
        graph = self._make_scatter_graph("ScatterElements", onnxl.TensorProto.FLOAT, "mul")
        converted = self._converted(graph, oh.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    def test_scatter_nd_18_17_no_reduction_success(self) -> None:
        graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT)
        converted = self._converted(graph, oh.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    def test_scatter_nd_18_17_none_reduction_success(self) -> None:
        graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT, "none")
        converted = self._converted(graph, oh.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    def test_scatter_nd_18_17_add_reduction_success(self) -> None:
        graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT, "add")
        converted = self._converted(graph, oh.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    def test_scatter_nd_18_17_mul_reduction_success(self) -> None:
        graph = self._make_scatter_graph("ScatterND", onnxl.TensorProto.FLOAT, "mul")
        converted = self._converted(graph, oh.make_operatorsetid("", 18), 17)
        checker.check_model(converted)

    # raw_data INT64 initializers + dims/raw byte-length mismatch guard
    def test_split_13_12_raw_data_initializer(self) -> None:
        split_init = oh.make_tensor(
            "split", onnxl.TensorProto.INT64, [2], np.array([1, 3], dtype=np.int64), raw=True
        )
        graph = oh.make_graph(
            [oh.make_node("Split", ["X", "split"], ["Y0", "Y1"], axis=0)],
            "g",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (4, 2))],
            [
                oh.make_tensor_value_info("Y0", onnxl.TensorProto.FLOAT, (1, 2)),
                oh.make_tensor_value_info("Y1", onnxl.TensorProto.FLOAT, (3, 2)),
            ],
            initializer=[split_init],
        )
        converted = self._converted(graph, oh.make_operatorsetid("", 13), 12)
        attr = next(a for a in converted.graph.node[0].attribute if a.name == "split")
        assert list(attr.ints) == [1, 3]

    def test_reshape_5_4_raw_data_initializer(self) -> None:
        shape_init = oh.make_tensor(
            "shape", onnxl.TensorProto.INT64, [2], np.array([2, 5], dtype=np.int64), raw=True
        )
        graph = oh.make_graph(
            [oh.make_node("Reshape", ["X", "shape"], ["Y"])],
            "g",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (10,))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (2, 5))],
            initializer=[shape_init],
        )
        converted = self._converted(graph, oh.make_operatorsetid("", 5), 4)
        reshape = next(n for n in converted.graph.node if n.op_type == "Reshape")
        attr = next(a for a in reshape.attribute if a.name == "shape")
        assert list(attr.ints) == [2, 5]

    def test_axes_input_to_attr_13_12_raw_data(self) -> None:
        axes_init = oh.make_tensor(
            "axes", onnxl.TensorProto.INT64, [1], np.array([0], dtype=np.int64), raw=True
        )
        graph = oh.make_graph(
            [oh.make_node("ReduceSum", ["X", "axes"], ["Y"])],
            "g",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (5, 5))],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, (1, 5))],
            initializer=[axes_init],
        )
        converted = self._converted(graph, oh.make_operatorsetid("", 13), 12)
        attr = next(a for a in converted.graph.node[0].attribute if a.name == "axes")
        assert list(attr.ints) == [0]

    def test_split_13_12_raw_data_dims_mismatch_rejected(self) -> None:
        # dims=[2] vs 8-byte raw_data fed via a Constant node; old code OOB-read.
        split_value = onnxl.TensorProto()
        split_value.data_type = onnxl.TensorProto.INT64
        split_value.dims.extend([2])
        split_value.raw_data = struct.pack("<q", 1)
        graph = oh.make_graph(
            [
                oh.make_node("Constant", [], ["split"], value=split_value),
                oh.make_node("Split", ["X", "split"], ["Y0", "Y1"], axis=0),
            ],
            "g",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (4, 2))],
            [
                oh.make_tensor_value_info("Y0", onnxl.TensorProto.FLOAT, (1, 2)),
                oh.make_tensor_value_info("Y1", onnxl.TensorProto.FLOAT, (3, 2)),
            ],
        )
        # Bypass checker to exercise the converter guard directly.
        model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 13)])
        with self.assertRaises(RuntimeError):
            version_converter.convert_version(model, 12)

    def test_split_13_12_raw_data_constant_node(self) -> None:
        split_value = oh.make_tensor(
            "", onnxl.TensorProto.INT64, [2], np.array([1, 3], dtype=np.int64), raw=True
        )
        graph = oh.make_graph(
            [
                oh.make_node("Constant", [], ["split"], value=split_value),
                oh.make_node("Split", ["X", "split"], ["Y0", "Y1"], axis=0),
            ],
            "g",
            [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, (4, 2))],
            [
                oh.make_tensor_value_info("Y0", onnxl.TensorProto.FLOAT, (1, 2)),
                oh.make_tensor_value_info("Y1", onnxl.TensorProto.FLOAT, (3, 2)),
            ],
        )
        converted = self._converted(graph, oh.make_operatorsetid("", 13), 12)
        split = next(n for n in converted.graph.node if n.op_type == "Split")
        attr = next(a for a in split.attribute if a.name == "split")
        assert list(attr.ints) == [1, 3]


if __name__ == "__main__":
    unittest.main(verbosity=2)
