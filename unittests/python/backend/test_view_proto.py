# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests the serialization, the validation and the construction of views and charts."""

import unittest

import numpy

from onnx_light import onnx
import onnx_light.onnx.checker as checker
from onnx_light.ext_test_case import ExtTestCase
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
        block.tensor.CopyFrom(make_values())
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


if __name__ == "__main__":
    unittest.main()
