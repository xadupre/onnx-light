# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests the serialization, the validation and the construction of views and charts."""

import unittest

import numpy

from onnx_light import onnx
import onnx_light.onnx.checker as checker
from onnx_light.ext_test_case import ExtTestCase, import_or_skip
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.onnx_core.graph_builder import GraphBuilder
from onnx_light.onnx_proto import verify


def make_view(name="table"):
    """Returns a table with two FLOAT columns referring to initializer ``values``."""
    view = onnx.ViewProto()
    view.name = name
    view.num_rows = 3
    view.column_order = ["b", "a"]
    block = view.blocks.add()
    block.column_names = ["a", "b"]
    block.type.CopyFrom(oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, [2, 3]))
    block.initializer = "values"
    return view


def make_values():
    """Returns the initializer holding the columns of ``make_view``."""
    return onh.from_array(numpy.arange(6, dtype=numpy.float32).reshape(2, 3), name="values")


def make_model():
    """Returns a model with one view and the initializer it refers to."""
    model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Neg", ["values"], ["y"])],
            "views",
            [],
            [oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 3])],
            [make_values()],
        ),
        opset_imports=[oh.make_opsetid("", 18)],
        ir_version=10,
    )
    model.graph.extended_initializer.add().view.CopyFrom(make_view())
    return model


class TestViewProto(ExtTestCase):
    def test_round_trip(self):
        model = make_model()
        loaded = onnx.ModelProto()
        loaded.ParseFromString(model.SerializeToString())
        entry = loaded.graph.extended_initializer[0]
        self.assertEqual(entry.WhichOneof("value"), "view")
        self.assertEqual(entry.view.name, "table")
        self.assertEqual(entry.view.num_rows, 3)
        self.assertEqual(list(entry.view.column_order), ["b", "a"])
        block = entry.view.blocks[0]
        self.assertEqual(list(block.column_names), ["a", "b"])
        self.assertEqual(block.WhichOneof("data"), "initializer")
        block.tensor = make_values()
        self.assertEqual(block.WhichOneof("data"), "tensor")
        self.assertFalse(block.has_initializer())

    def test_verify(self):
        view = make_view()
        verify.verify_view(view)
        model = make_model()
        verify.verify_view(view, model)
        verify.verify_model(model)
        checker.check_model(model)
        view.blocks[0].initializer = "missing"
        verify.verify_view(view)
        with self.assertRaisesRegex(ValueError, "missing"):
            verify.verify_view(view, model)
        chart = onnx.ChartProto()
        chart.view.CopyFrom(make_view())
        with self.assertRaisesRegex(ValueError, "type"):
            verify.verify_chart(chart)
        chart.type = "bar"
        verify.verify_chart(chart, model)

    def test_checker_rejects_unknown_initializer(self):
        model = make_model()
        model.graph.extended_initializer[0].view.blocks[0].initializer = "missing"
        with self.assertRaisesRegex(checker.ValidationError, "missing"):
            checker.check_model(model)

    def test_graph_builder(self):
        builder = GraphBuilder("views")
        builder.make_initializer(make_values())
        self.assertEqual(builder.make_view_initializer(make_view()), "table")
        chart = onnx.ChartProto()
        chart.name = "plot"
        chart.type = "bar"
        chart.view.CopyFrom(make_view(""))
        self.assertEqual(builder.make_chart_initializer(chart), "plot")
        self.assertEqual(
            [entry.WhichOneof("value") for entry in builder.extended_initializers()],
            ["view", "chart"],
        )

    def test_graph_builder_refines_partial_view_declarations(self):
        # The backend test cases are missing from a reduced build (ONNX_LIGHT_BUILD_KERNELS=OFF).
        collect_test_cases_by_name = import_or_skip(
            "onnx_light.onnx.backend", "collect_test_cases_by_name"
        )
        cases = collect_test_cases_by_name("test_cc_frame_")
        self.assertEqual(len(cases), 14)
        refined = 0
        for case in cases:
            with self.subTest(name=case.name):
                # W only declares its number of rows, inference adds the blocks.
                builder = GraphBuilder(case.model)
                if builder.shapes.has_type("W"):
                    refined += len(builder.shapes.get_type("W").view_type.blocks) > 0
        self.assertEqual(refined, 11)

    def test_reference_evaluator_checks_declared_view_inputs(self):
        ReferenceEvaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")

        def make_input(name):
            info = onnx.ValueInfoProto()
            info.name = name
            info.type.view_type.num_rows.dim_param = "N"
            block = info.type.view_type.blocks.add()
            block.column_names = ["a"]
            block.type.CopyFrom(oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, None))
            return info

        def make_feed(rows, dtype):
            view = onnx.ViewProto()
            view.num_rows = rows
            block = view.blocks.add()
            block.column_names = ["a"]
            block.type.CopyFrom(oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, None))
            block.tensor = onh.from_array(numpy.arange(rows, dtype=dtype).reshape(1, rows))
            return view

        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node("FrameShape", ["V"], ["S"], domain="frame.onnx"),
                    oh.make_node("FrameShape", ["U"], ["T"], domain="frame.onnx"),
                ],
                "views",
                [make_input("V"), make_input("U")],
                [
                    oh.make_tensor_value_info("S", onnx.TensorProto.INT64, [3]),
                    oh.make_tensor_value_info("T", onnx.TensorProto.INT64, [3]),
                ],
            ),
            opset_imports=[oh.make_opsetid("frame.onnx", 1)],
            ir_version=10,
        )
        ref = ReferenceEvaluator(model)
        got = ref.run(None, {"V": make_feed(3, numpy.float32), "U": make_feed(3, numpy.float32)})
        self.assertEqual(got[0][0], 3)
        with self.assertRaisesRegex(ValueError, "type of the block"):
            ref.run(None, {"V": make_feed(3, numpy.int64), "U": make_feed(3, numpy.float32)})
        with self.assertRaisesRegex(ValueError, "symbolic dimension 'N'"):
            ref.run(None, {"V": make_feed(3, numpy.float32), "U": make_feed(5, numpy.float32)})

        # A tensor input shares the symbol N with the views, whatever the order of the feeds.
        mixed = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node("FrameShape", ["V"], ["S"], domain="frame.onnx"),
                    oh.make_node("Identity", ["X"], ["Y"]),
                ],
                "mixed",
                [oh.make_tensor_value_info("X", onnx.TensorProto.FLOAT, ["N"]), make_input("V")],
                [
                    oh.make_tensor_value_info("S", onnx.TensorProto.INT64, [3]),
                    oh.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, ["N"]),
                ],
            ),
            opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("frame.onnx", 1)],
            ir_version=10,
        )
        ref = ReferenceEvaluator(mixed)
        x = numpy.arange(3, dtype=numpy.float32)
        got = ref.run(None, {"X": x, "V": make_feed(3, numpy.float32)})
        self.assertEqual(got[0][0], 3)
        for feeds in (
            {"X": x, "V": make_feed(5, numpy.float32)},
            {"V": make_feed(5, numpy.float32), "X": x},
        ):
            with self.assertRaisesRegex(ValueError, "symbolic dimension 'N'"):
                ref.run(None, feeds)

    def test_reference_evaluator_rejects_views_for_tensor_inputs(self):
        ReferenceEvaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("Identity", ["X"], ["Y"])],
                "identity",
                [oh.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [3])],
                [oh.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [3])],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
            ir_version=10,
        )
        view = onnx.ViewProto()
        view.num_rows = 3
        block = view.blocks.add()
        block.column_names = ["a"]
        block.type.CopyFrom(oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, None))
        block.tensor = onh.from_array(numpy.arange(3, dtype=numpy.float32).reshape(1, 3))
        with self.assertRaisesRegex(ValueError, "not declared as a view"):
            ReferenceEvaluator(model).run(None, {"X": view})

    def test_reference_evaluator_returns_charts(self):
        ReferenceEvaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")

        def make_info(name, kind):
            info = onnx.ValueInfoProto()
            info.name = name
            if kind == "view":
                info.type.view_type.num_rows.dim_param = "N"
            else:
                info.type.chart_type.type = "hist"
            return info

        def make_chart_model(column):
            node = oh.make_node(
                "FrameGraph",
                ["V"],
                ["C"],
                domain="frame.onnx",
                type="hist",
                metadata_keys=["x", "bins"],
                metadata_values=[column, "4"],
            )
            return oh.make_model(
                oh.make_graph(
                    [node], "chart", [make_info("V", "view")], [make_info("C", "chart")]
                ),
                opset_imports=[oh.make_opsetid("frame.onnx", 1)],
                ir_version=10,
            )

        model = make_chart_model("a")
        view = onnx.ViewProto()
        view.num_rows = 3
        block = view.blocks.add()
        block.column_names = ["a"]
        block.type.CopyFrom(oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, None))
        block.tensor = onh.from_array(numpy.arange(3, dtype=numpy.float32).reshape(1, 3))
        chart = ReferenceEvaluator(model).run(None, {"V": view})[0]
        self.assertIsInstance(chart, onnx.ChartProto)
        self.assertEqual(chart.type, "hist")
        self.assertEqual(chart.view.num_rows, 3)
        self.assertEqual(
            [(p.key, p.value) for p in chart.metadata_props], [("x", "a"), ("bins", "4")]
        )
        loaded = onnx.TypeProto()
        loaded.ParseFromString(model.graph.output[0].type.SerializeToString())
        self.assertEqual(loaded.WhichOneof("value"), "chart_type")

        with self.assertRaisesRegex(ValueError, "unknown column 'z'"):
            ReferenceEvaluator(make_chart_model("z")).run(None, {"V": view})


if __name__ == "__main__":
    unittest.main()
