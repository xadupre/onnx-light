# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests for elementwise kernels accepting every dtype allowed by the ONNX specification."""

from __future__ import annotations

import unittest

import numpy as np

from onnx_light.ext_test_case import ExtTestCase, import_or_skip
import onnx_light.onnx.helper as oh
from onnx_light.onnx_lib import TensorProto

ReferenceEvaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")


def _run(op_type, *inputs, **attributes):
    names = [f"X{i}" for i in range(len(inputs))]
    model = oh.make_model(
        oh.make_graph(
            [oh.make_node(op_type, names, ["Y"], **attributes)],
            "g",
            [
                oh.make_tensor_value_info(n, oh.np_dtype_to_tensor_dtype(x.dtype), None)
                for n, x in zip(names, inputs)
            ],
            [oh.make_tensor_value_info("Y", TensorProto.UNDEFINED, None)],
        ),
        opset_imports=[oh.make_opsetid("", 22)],
    )
    return ReferenceEvaluator(model).run(None, dict(zip(names, inputs)))[0]


class TestElementwiseDtypes(ExtTestCase):
    def test_cos_sin_double(self):
        x = np.array([1e-9 + 1.0, 2.5, -3.0], dtype=np.float64)
        for op, fn in (("Cos", np.cos), ("Sin", np.sin)):
            y = _run(op, x)
            self.assertEqual(y.dtype, np.float64)
            self.assertEqualArray(fn(x), y, atol=1e-15)

    def test_pow_double(self):
        x = np.array([1.0000000001, 2.0, 3.0], dtype=np.float64)
        y = _run("Pow", x, np.array([2.0, 0.5, 3.0], dtype=np.float64))
        self.assertEqual(y.dtype, np.float64)
        self.assertEqualArray(x ** np.array([2.0, 0.5, 3.0]), y, atol=1e-15)
        y = _run("Pow", x, np.array([2, 3, 1], dtype=np.int64))
        self.assertEqualArray(x ** np.array([2, 3, 1]), y, atol=1e-15)

    def test_pow_mixed_dtypes(self):
        x = np.array([4.0, 9.0], dtype=np.float64)
        y = _run("Pow", x, np.array([0.5, 0.5], dtype=np.float16))
        self.assertEqual(y.dtype, np.float64)
        self.assertEqualArray(np.array([2.0, 3.0]), y)
        y = _run("Pow", np.array([-1.0], dtype=np.float32), np.array([16777217.0]))
        self.assertEqual(y.dtype, np.float32)
        self.assertEqualArray(np.array([-1.0], dtype=np.float32), y)

    def test_hardsigmoid_float16(self):
        x = np.array([-10, -1, 0.1, 1, 10], dtype=np.float16)
        y = _run("HardSigmoid", x)
        self.assertEqual(y.dtype, np.float16)
        expected = np.clip(0.2 * x.astype(np.float64) + 0.5, 0, 1).astype(np.float16)
        self.assertEqualArray(expected, y, atol=1e-3)

    def test_hardsigmoid_double(self):
        # ONNX stores alpha as a float32 attribute; the kernel promotes it to double.
        alpha = float(np.float32(0.2))
        x = np.array([-10, -1, 0.1, 1.2345678901234567, 10], dtype=np.float64)
        y = _run("HardSigmoid", x)
        self.assertEqual(y.dtype, np.float64)
        expected = np.clip(alpha * x + 0.5, 0, 1)
        self.assertEqualArray(expected, y, atol=1e-15)

    def test_nonzero_float16(self):
        x = np.array([[0, 1], [-0.0, 2]], dtype=np.float16)
        y = _run("NonZero", x)
        self.assertEqualArray(np.array(np.nonzero(x), dtype=np.int64), y)

    def test_max_min_float16(self):
        a = np.array([1, 5, 3], dtype=np.float16)
        b = np.array([4, 2, 3], dtype=np.float16)
        self.assertEqualArray(np.maximum(a, b), _run("Max", a, b))
        self.assertEqualArray(np.minimum(a, b), _run("Min", a, b))


if __name__ == "__main__":
    unittest.main(verbosity=2)
