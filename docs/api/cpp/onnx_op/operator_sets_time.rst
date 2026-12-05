operator_sets_time.h
====================

The ``ai.time`` opset (version 1) uses onnx-light's non-standard TensorProto
element types ``TIMESTAMP`` (1001) and ``DURATION`` (1002). Both use signed
64-bit nanoseconds: timestamps are measured from the Unix epoch in UTC and
durations are elapsed time. They can be stored in ``int64_data`` or raw data.
They are not portable to standard ONNX implementations that do not support
these extension types.

``ai.time::Cast`` accepts an integer ``to`` attribute and preserves nanosecond
counts between INT64, TIMESTAMP, and DURATION without changing their units.
Arithmetic checks for overflow and division by zero; division and means
truncate towards zero. Reduction axes are optional INT64 inputs and use
``keepdims`` and ``noop_with_empty_axes``.

.. doxygenfile:: operator_sets_time.h
   :project: onnx-light
