# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests ``onnx_light.diagnose`` and ``python -m onnx_light diagnostic``."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy

import onnx_light
import onnx_light.onnx as onnxl
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.__main__ import main
from onnx_light.ext_test_case import ExtTestCase, import_or_skip

import_or_skip("onnx_light.onnx_core.optimization", "diagnose")

FLOAT = onnxl.TensorProto.FLOAT


def _float_model(nodes, inputs, outputs, shape=(2, 2)):
    def value_info(names):
        return [oh.make_tensor_value_info(name, FLOAT, list(shape)) for name in names]

    graph = oh.make_graph(nodes, "g", value_info(inputs), value_info(outputs))
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])


def _model(duplicated: bool) -> onnxl.ModelProto:
    weight = numpy.array([[1, 2], [3, 4]], dtype=numpy.float32)
    initializers = [onh.from_array(weight, "w1")]
    nodes = [oh.make_node("Add", ["x", "w1"], ["a"])]
    outputs = ["a"]
    if duplicated:
        initializers.append(onh.from_array(weight, "w2"))
        nodes.append(oh.make_node("Add", ["x", "w1"], ["b"]))
        outputs.append("b")
    graph = oh.make_graph(
        nodes,
        "g",
        [oh.make_tensor_value_info("x", FLOAT, [2, 2])],
        [oh.make_tensor_value_info(name, FLOAT, [2, 2]) for name in outputs],
        initializer=initializers,
    )
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])


class TestDiagnose(ExtTestCase):
    def _run(self, model, *arguments):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.onnx")
            onnxl.save(model, path)
            out = io.StringIO()
            code = 0
            with contextlib.redirect_stdout(out):
                try:
                    main(["diagnostic", path, *arguments])
                except SystemExit as exc:
                    code = exc.code
            return code, out.getvalue()

    def test_api(self):
        report = onnx_light.diagnose(_model(True), checks=["duplicate.*"])
        checks = {d.check for d in report.diagnostics}
        self.assertIn("duplicate.initializer", checks)
        self.assertIn("duplicate.node", checks)
        self.assertEqual(json.loads(report.to_json())["schema_version"], 1)
        self.assertIn("duplicate.initializer", report.to_text())
        self.assertIn("duplicate.initializer", report.to_markdown())

    def test_clean_model(self):
        report = onnx_light.diagnose(_model(False), checks=["duplicate.*"])
        self.assertEqual(len(report.diagnostics), 0)

    def test_formats(self):
        for fmt in ("text", "json", "markdown", "html"):
            code, output = self._run(_model(True), "--format", fmt, "--patterns", "none")
            self.assertEqual(code, 0)
            self.assertIn("duplicate.initializer", output)
        code, output = self._run(_model(True), "--format", "json")
        self.assertEqual(json.loads(output)["schema_version"], 1)

    def test_filters(self):
        _, output = self._run(
            _model(True), "--format", "json", "--check", "duplicate.initializer"
        )
        checks = {d["check"] for d in json.loads(output)["diagnostics"]}
        self.assertEqual(checks, {"duplicate.initializer"})
        _, output = self._run(_model(True), "--format", "json", "--skip-check", "duplicate.*")
        checks = {d["check"] for d in json.loads(output)["diagnostics"]}
        self.assertNotIn("duplicate.initializer", checks)

    def test_fail_on(self):
        code, _ = self._run(_model(True), "--check", "duplicate.*", "--fail-on", "warning")
        self.assertEqual(code, 1)
        code, _ = self._run(_model(False), "--check", "duplicate.*", "--fail-on", "warning")
        self.assertEqual(code, 0)

    def test_usage_error(self):
        code, _ = self._run(_model(True), "--check", "no.such.check")
        self.assertEqual(code, 2)
        code, _ = self._run(_model(True), "--dims", "batch")
        self.assertEqual(code, 2)
        for option in ("--check", "--skip-check"):
            for name in ("duplicate.?ode", "duplicate.[n]ode"):
                with self.subTest(option=option, name=name):
                    code, _ = self._run(_model(True), option, name)
                    self.assertEqual(code, 2)

    def test_invalid_graph_with_content_only_check(self):
        model = _float_model([oh.make_node("Identity", ["missing"], ["y"])], ["x"], ["y"])
        code, _ = self._run(model, "--check", "duplicate.initializer", "--patterns", "none")
        self.assertEqual(code, 2)

    def test_gains_are_separate_for_overlapping_actions(self):
        report = onnx_light.diagnose(
            _model(True), checks=["duplicate.initializer", "dead.initializer"]
        )
        data = json.loads(report.to_json())
        self.assertNotIn("gains", data["summary"])
        self.assertFalse(data["summary"]["gains_are_additive"])
        self.assertEqual(
            {action["check"]: action["gain"]["bytes"] for action in data["actions"]},
            {"duplicate.initializer": 16, "dead.initializer": 16},
        )

    def test_duplicate_node_respects_input_boundaries_and_overloads(self):
        nodes = [
            oh.make_node("Add", ["a|b", "c"], ["y1"]),
            oh.make_node("Add", ["a", "b|c"], ["y2"]),
            oh.make_node("F", ["a"], ["y3"], domain="local", overload="first"),
            oh.make_node("F", ["a"], ["y4"], domain="local", overload="second"),
            oh.make_node("Add", ["a|b", "c"], ["y5"]),
        ]
        model = _float_model(nodes, ["a", "a|b", "b|c", "c"], [f"y{i}" for i in range(1, 6)])
        report = onnx_light.diagnose(model, checks=["duplicate.node"])
        self.assertEqual([list(d.values) for d in report.diagnostics], [["y5"]])

    def test_view_checks_honor_encoded_shape_tags_and_reject_alias_donors(self):
        nodes = [
            oh.make_node("Abs", ["x"], ["r;oot"]),
            oh.make_node("Identity", ["r;oot"], ["v"]),
            oh.make_node("Add", ["r;oot", "v"], ["y"]),
            oh.make_node("Neg", ["v"], ["z"]),
        ]
        for node in nodes[2:]:
            oh.set_metadata_props(node, {"onnx_light.inplace_reuse": "0:0:equal"})

        def diagnose(graph_nodes, outputs):
            model = _float_model(graph_nodes, ["x"], outputs)
            return onnx_light.diagnose(
                model, checks=["view.inplace_conflict", "duplicate.metadata"]
            ).diagnostics

        for last, output in [(nodes[2], "y"), (nodes[3], "z")]:
            result = diagnose([*nodes[:2], last], [output])
            self.assertEqual(len(result), 1)
            self.assertIn("reordering cannot resolve", result[0].suggestion)
        oh.set_metadata_props(
            nodes[1],
            {
                "onnx_light.lifetime_names_encoding": "percent",
                "onnx_light.release_after": "r%3Boot",
                "onnx_light.release_after_shape_tag": "r%3Boot",
            },
        )
        self.assertEqual(len(diagnose(nodes, ["y", "z"])), 0)

    def test_view_byte_estimates_do_not_overflow(self):
        nodes = [oh.make_node("Abs", ["x"], ["a"]), oh.make_node("Identity", ["a"], ["y"])]
        for shape, expected in [([2, 2], 16), ([2**32, 2**32], 0), ([2**62], 0)]:
            with self.subTest(shape=shape):
                report = onnx_light.diagnose(
                    _float_model(nodes, ["x"], ["y"], shape), checks=["view.forced_copy"]
                )
                self.assertEqual([d.gain_bytes for d in report.diagnostics], [expected])

    def test_pattern_inspection_counts_overlapping_matches_on_input(self):
        nodes = [
            oh.make_node("Transpose", [i], [o], perm=[1, 0])
            for i, o in zip(("x", "a", "b"), ("a", "b", "y"))
        ]
        model = _float_model(nodes, ["x"], ["y"])
        report = onnx_light.diagnose(model, patterns=["TransposeTranspose"], checks=["pattern.*"])
        self.assertEqual(
            [d.matches for d in report.diagnostics if d.check == "pattern.applicable"], [2]
        )
        self.assertTrue(any(d.check == "pattern.near_miss" for d in report.diagnostics))

    def test_function_subgraph_is_diagnosed(self):
        body = oh.make_graph(
            [oh.make_node("Identity", ["x"], ["b"])],
            "body",
            [],
            [oh.make_tensor_value_info("b", FLOAT, [2, 2])],
            initializer=[oh.make_tensor("unused", FLOAT, [1], [1.0])],
        )
        function = oh.make_function(
            "local",
            "F",
            ["cond", "x"],
            ["y"],
            [oh.make_node("If", ["cond"], ["y"], then_branch=body, else_branch=body)],
            [oh.make_opsetid("", 18)],
        )
        model = _model(False)
        model.functions.append(function)
        report = onnx_light.diagnose(model, checks=["dead.initializer"])
        data = json.loads(report.to_json())
        self.assertEqual(data["model"]["subgraphs"], 2)
        self.assertEqual(data["model"]["nodes"], 4)
        self.assertEqual(data["model"]["initializers"], 3)
        paths = {tuple(d.graph_path) for d in report.diagnostics}
        self.assertEqual(
            paths, {("function:local::F", f"If#0.{branch}_branch") for branch in ("then", "else")}
        )

    def test_optimize_diff_respects_pattern_selection(self):
        branch = oh.make_graph(
            [oh.make_node("Abs", ["x"], ["b"])],
            "branch",
            [],
            [oh.make_tensor_value_info("b", FLOAT, [2, 2])],
        )
        model = _float_model(
            [oh.make_node("If", ["cond"], ["y"], then_branch=branch, else_branch=branch)],
            ["x"],
            ["y"],
        )
        model.graph.input.append(oh.make_tensor_value_info("cond", onnxl.TensorProto.BOOL, []))
        for pattern, expected in (("none", 0), ("IfIdenticalBranches", 1)):
            with self.subTest(pattern=pattern):
                code, output = self._run(
                    model,
                    "--format",
                    "json",
                    "--optimize",
                    "--check",
                    "duplicate.subgraph",
                    "--patterns",
                    pattern,
                )
                self.assertEqual(code, 0)
                self.assertEqual(len(json.loads(output)["optimize"]["fixed"]), expected)

    def test_optimize_diff(self):
        _, output = self._run(
            _model(True), "--format", "json", "--optimize", "--check", "duplicate.*"
        )
        diff = json.loads(output)["optimize"]
        self.assertEqual(set(diff), {"fixed", "remaining", "new"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
