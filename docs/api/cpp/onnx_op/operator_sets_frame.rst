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

``FrameSQL`` selects columns of one of its inputs, named by ``table_names``,
with a SQL query. Only ``SELECT * FROM t`` and ``SELECT c1, c2 FROM t`` (with an
optional final ``;``) are supported: keywords are case-insensitive, identifiers
are words or double-quoted strings. Any other syntax (``WHERE``, ``GROUP BY``,
``ORDER BY``, ``LIMIT``, ``JOIN``, expressions, aliases) raises an error during
shape inference and at runtime. The output holds the selected columns in query
order, like ``FrameGather`` along columns.

.. doxygenfile:: operator_sets_frame.h
   :project: onnx-light
