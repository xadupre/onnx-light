operator_sets_time.h
====================

The ``ai.time`` opset (version 1) describes timestamp and duration tensors using
ordinary ``INT64`` storage. Set ``TypeProto.denotation`` to ``ai.time.timestamp``
for nanoseconds since the Unix epoch (UTC), or to ``ai.time.duration`` for
elapsed nanoseconds. Use ``ai.time::Cast`` to add or remove these annotations.

These operators are available as lightweight schemas only. This opset does not
register execution kernels or shape inference, and does not change standard
ONNX operators or tensor element types.

.. doxygenfile:: operator_sets_time.h
   :project: onnx-light
