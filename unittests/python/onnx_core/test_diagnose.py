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

    def test_optimize_diff(self):
        _, output = self._run(
            _model(True), "--format", "json", "--optimize", "--check", "duplicate.*"
        )
        diff = json.loads(output)["optimize"]
        self.assertEqual(set(diff), {"fixed", "remaining", "new"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
