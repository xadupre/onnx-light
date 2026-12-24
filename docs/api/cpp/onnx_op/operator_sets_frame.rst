operator_sets_frame.h
=====================

The ``frame.onnx`` opset (version 1) holds operators on views
(:doc:`/api/protos/view_proto`): ``FrameShape`` returns the int64 tensor
``[rows, columns, blocks]``, ``FrameConcat`` concatenates views and tensors along
columns (``axis=1``, the default) or rows (``axis=0``), ``FrameSlice`` slices
rows or logical columns and ``FrameGather`` selects them by index. Views are
typed with ``TypeProto.view_type``; shape inference propagates the number of
rows, the block schemas and the column order. ``FrameGraph`` builds a chart
(:doc:`/api/protos/chart_proto`) drawing a view; its attribute ``type`` names
the kind of chart and ``metadata_keys``/``metadata_values`` its options. Types
``hist`` (column ``x``, positive integer ``bins``) and ``xy`` (columns ``x`` and
``y``) are checked. Charts are typed with ``TypeProto.chart_type``.

``FrameSQL`` queries one of its inputs, named by ``table_names``, with a SQL
query. The supported subset is ``SELECT * | c1, c2 FROM t [WHERE <condition>]
[ORDER BY c [ASC|DESC], ...] [LIMIT n] [OFFSET m]`` with an optional final
``;``. A condition combines comparisons (``=``, ``<>``, ``!=``, ``<``, ``<=``,
``>``, ``>=``) between columns and literals (numbers, single-quoted strings,
``TRUE``, ``FALSE``) and ``c IS [NOT] NULL`` with ``AND``, ``OR``, ``NOT`` and
parentheses. ``WHERE`` and ``ORDER BY`` may use columns which are not selected.
Numbers compare with numbers (floats, integers, booleans, timestamps and
durations) and strings with strings, dictionary-encoded or not. Missing values
(masked cells and ``NaN``) follow SQL three-valued logic: a comparison with a
missing value is unknown and the row is dropped. The sort is stable, missing
values come last in ascending order and first in descending order. Integers
compare exactly, integer literals outside the ranges of ``INT64`` and
``UINT64`` raise an error. Keywords are case-insensitive, identifiers are words
or double-quoted strings. Only ``SELECT`` and ``FROM`` are reserved in the
selected columns and the table name; the other keywords must be quoted to name
a column in ``WHERE`` or ``ORDER BY``. Any other syntax (``GROUP BY``,
``JOIN``, expressions, aliases) raises an error during shape inference and at
runtime. The output holds the selected columns in query order, like
``FrameGather`` along columns. With row clauses, encoded blocks are decoded and
the output blocks are dense. Shape inference keeps the number of rows for
``ORDER BY``, computes it for ``LIMIT``/``OFFSET`` and makes it symbolic after
``WHERE``, unless ``OFFSET`` skips every known input row.

.. doxygenfile:: operator_sets_frame.h
   :project: onnx-light
