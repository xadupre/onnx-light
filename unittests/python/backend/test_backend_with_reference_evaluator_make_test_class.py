# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Backend tests that exercise :class:`onnx_light.onnx.reference.ReferenceEvaluator`
against every backend test case.

This is the Python counterpart of
``test_backend_with_optim_shape_inference.py``: it walks the same backend
test registry produced by :func:`onnx_light.backend.test.case.make_test_class`
and validates that :class:`ReferenceEvaluator` reproduces the expected
outputs without discrepancies.

The evaluator wraps the
``RuntimeSession`` / ``ExecutionPlan`` execution machinery exposed by
:mod:`onnx_light.onnx_py._onnxpykernels`, so the
coverage here is a superset of ``test_backend_with_run_model.py`` (which
only exercises single-node graphs) and a useful cross-check of the Python
``ReferenceEvaluator`` facade against the upstream expected outputs.
"""

from __future__ import annotations

import unittest

import numpy as np

from onnx_light.ext_test_case import import_or_skip

import onnx_light.onnx as onnxl
import onnx_light.onnx.helper as oh

# The kernels runtime and backend test registries are only available in the
# full build; skip this module on a reduced build (ONNX_LIGHT_BUILD_KERNELS=OFF).
_backend_case = import_or_skip("onnx_light.onnx_lib.backend.test.case")
make_test_class = _backend_case.make_test_class
ReferenceEvaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")


def reference_evaluator_backend(model: onnxl.ModelProto, *inputs: np.ndarray) -> list[np.ndarray]:
    """Runs ``model`` through :class:`ReferenceEvaluator`.

    Mirrors the signature expected by :func:`make_test_class` (the same as
    ``onnxruntime_backend`` in ``test_backend_with_onnxruntime.py``):
    positional ``inputs`` are wired to the model's declared graph inputs by
    name and the outputs are returned as numpy arrays in graph-output order.
    """
    sess = ReferenceEvaluator(model)
    feed = dict(zip(sess.input_names, inputs))
    return sess.run(None, feed)


TestReferenceEvaluatorBackend = make_test_class(
    reference_evaluator_backend,
    exclude_regex=[
        "image_decoder_decode_jpeg_bgr",
        "image_decoder_decode_jpeg_grayscale",
        "image_decoder_decode_jpeg_rgb",
    ],
)


class TestReferenceEvaluatorTemporalInput(unittest.TestCase):
    def test_declared_temporal_input_keeps_its_type(self):
        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node(
                        "Cast", ["X"], ["Y"], domain="ai.time", to=onnxl.TensorProto.INT64
                    )
                ],
                "temporal_input",
                [oh.make_tensor_value_info("X", onnxl.TensorProto.TIMESTAMP, [2])],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.INT64, [2])],
            ),
            opset_imports=[oh.make_opsetid("ai.time", 1)],
        )
        values = np.array([1, 2], dtype=np.int64)

        output = ReferenceEvaluator(model).run(None, {"X": values})[0]

        np.testing.assert_array_equal(output, values)

    def test_temporal_sequence_element_type(self):
        for dtype, op in (
            (onnxl.TensorProto.DURATION, "ReduceSum"),
            (onnxl.TensorProto.TIMESTAMP, "ReduceMax"),
        ):
            with self.subTest(dtype=dtype):
                graph = oh.make_graph(
                    [
                        oh.make_node("SequenceAt", ["X", "index"], ["element"]),
                        oh.make_node(op, ["element"], ["Y"], domain="ai.time", keepdims=0),
                    ],
                    "temporal_sequence",
                    [oh.make_tensor_sequence_value_info("X", dtype, [2])],
                    [oh.make_tensor_value_info("Y", dtype, [])],
                    initializer=[oh.make_tensor("index", onnxl.TensorProto.INT64, [], [0])],
                )
                model = oh.make_model(
                    graph, opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("ai.time", 1)]
                )
                evaluator = ReferenceEvaluator(model)
                result = evaluator.run(None, {"X": [np.array([3, 5], dtype=np.int64)]})[0]
                np.testing.assert_array_equal(result, np.array(8 if op == "ReduceSum" else 5))
                with self.assertRaisesRegex(ValueError, "requires INT64"):
                    evaluator.run(None, {"X": [np.array([3, 5], dtype=np.float64)]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
