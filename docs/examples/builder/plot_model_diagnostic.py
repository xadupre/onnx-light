"""
.. _l-example-plot-model-diagnostic:

Finding optimization opportunities in an ONNX model
===================================================

Use :func:`onnx_light.diagnose` to inspect a model before optimizing it.
This example finds a duplicate initializer and a pair of transposes
that can be combined, then diagnoses an optimized copy to see which
findings remain. The same workflow is available through the
:doc:`/api/command_lines/diagnostic` command.
"""

import onnx_light
import onnx_light.onnx.helper as oh
from onnx_light.onnx import TensorProto
from onnx_light.onnx_core.optimization import ModelOptimizationOptions, optimize_model

########################################
# Build a model with redundant work
# +++++++++++++++++++++++++++++++++
#
# Both initializers contain the same values. Only one is used, and the two
# consecutive transposes cancel one another.

weights = [
    oh.make_tensor(name, TensorProto.FLOAT, [2, 2], [1.0, 2.0, 3.0, 4.0])
    for name in ("weight", "weight_copy")
]
nodes = [
    oh.make_node("Add", ["x", "weight"], ["a"]),
    oh.make_node("Transpose", ["a"], ["t"], perm=[1, 0]),
    oh.make_node("Transpose", ["t"], ["y"], perm=[1, 0]),
]
graph = oh.make_graph(
    nodes,
    "redundant_model",
    [oh.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
    [oh.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
    initializer=weights,
)
model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)])

########################################
# Inspect the original model
# ++++++++++++++++++++++++++
#
# Select specific checks to focus the report. Pattern inspection counts
# matches without applying rewrites; the report can also be exported as JSON
# with ``report.to_json()``.

checks = ["duplicate.initializer", "pattern.applicable"]
patterns = ["TransposeTranspose"]
before = onnx_light.diagnose(model, checks=checks, patterns=patterns)
print(before.to_text())

########################################
# Diagnose an optimized copy
# ++++++++++++++++++++++++++
#
# Use the same pattern selection for the optimizer and the two reports.
# The optimizer combines the transposes and removes the unused initializer.

optimized = optimize_model(model, ModelOptimizationOptions(patterns=patterns))
after = onnx_light.diagnose(optimized, checks=checks, patterns=patterns)
print(f"Findings before optimization: {len(before.diagnostics)}")
print(f"Findings after optimization: {len(after.diagnostics)}")
