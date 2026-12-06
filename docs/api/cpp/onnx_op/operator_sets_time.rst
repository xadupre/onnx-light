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
Integer arithmetic checks for overflow and division by zero; integer division
and means truncate towards zero. Reduction axes are optional INT64 inputs and use
``keepdims`` and ``noop_with_empty_axes``.

Binary arithmetic supports the following complete type matrix. Each cell lists
the result of ``Add / Sub / Mul / Div``, in that order; ``-`` means invalid.
All combinations involving another input type are invalid.

.. list-table::
   :header-rows: 1

   * - Left / right
     - TIMESTAMP
     - DURATION
     - INT64
     - FLOAT
     - DOUBLE
   * - TIMESTAMP
     - ``- / DURATION / - / -``
     - ``TIMESTAMP / TIMESTAMP / - / -``
     - ``- / - / - / -``
     - ``- / - / - / -``
     - ``- / - / - / -``
   * - DURATION
     - ``TIMESTAMP / - / - / -``
     - ``DURATION / DURATION / - / FLOAT``
     - ``- / - / DURATION / DURATION``
     - ``- / - / DURATION / DURATION``
     - ``- / - / DURATION / DURATION``
   * - INT64
     - ``- / - / - / -``
     - ``- / - / DURATION / -``
     - ``- / - / - / -``
     - ``- / - / - / -``
     - ``- / - / - / -``
   * - FLOAT
     - ``- / - / - / -``
     - ``- / - / DURATION / -``
     - ``- / - / - / -``
     - ``- / - / - / -``
     - ``- / - / - / -``
   * - DOUBLE
     - ``- / - / - / -``
     - ``- / - / DURATION / -``
     - ``- / - / - / -``
     - ``- / - / - / -``
     - ``- / - / - / -``

The integer ``to`` attribute is optional for every binary operator. Temporal
results default to their natural type; an explicit ``to`` must match that type
(use Cast for reinterpretation). A duration divided by a duration is a
dimensionless ratio: it defaults to FLOAT, and ``to`` may select FLOAT, DOUBLE,
or INT64. Zero divisors are rejected for all result types.

For FLOAT or DOUBLE scale factors, multiplication and division use
double-precision arithmetic and truncate toward zero to whole nanoseconds.
Factors must be finite. Large durations can lose low-order nanosecond precision;
scaling by 1 or -1 preserves the exact integer value when representable.

ReduceMin, ReduceMax, and ReduceMean preserve TIMESTAMP or DURATION;
ReduceSum accepts only DURATION.

The following table shows the result type of Cast for each input type and
``to`` attribute; ``-`` means invalid. The nine valid conversions preserve
the signed nanosecond count unchanged.

.. list-table::
   :header-rows: 1

   * - Input / ``to``
     - TIMESTAMP
     - DURATION
     - INT64
     - FLOAT
     - DOUBLE
   * - TIMESTAMP
     - TIMESTAMP
     - DURATION
     - INT64
     - ``-``
     - ``-``
   * - DURATION
     - TIMESTAMP
     - DURATION
     - INT64
     - ``-``
     - ``-``
   * - INT64
     - TIMESTAMP
     - DURATION
     - INT64
     - ``-``
     - ``-``
   * - FLOAT
     - ``-``
     - ``-``
     - ``-``
     - ``-``
     - ``-``
   * - DOUBLE
     - ``-``
     - ``-``
     - ``-``
     - ``-``
     - ``-``

.. doxygenfile:: operator_sets_time.h
   :project: onnx-light
