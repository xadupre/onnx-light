.. _l-design-frames:

Frames: views, charts and the frame.onnx domain
===============================================

onnx-light can store tables in a model and process them in a graph. A table is
a ``ViewProto``, a chart drawing a table is a ``ChartProto``, and the operators
of the ``frame.onnx`` domain build, inspect, slice, query and plot views. This
page explains the choices behind these types and operators. The field-level
reference is in :doc:`/api/protos/view_proto` and :doc:`/api/protos/chart_proto`.
The operators are described in :doc:`/api/cpp/onnx_op/operator_sets_frame`.

Why first-class types
---------------------

A table could be stored as a ``TypeProto.Opaque`` value with a hidden
``(domain, name)`` convention. Then the checker could not validate it, shape
inference could not follow its columns, and every producer would need its own
serialization. ``ViewProto`` and ``ChartProto`` are instead regular messages:
they are serialized like any other proto, verified by the checker, exposed to
Python, and typed in graphs with ``TypeProto.view_type`` and
``TypeProto.chart_type``.

The first consumer is `data-cube <https://github.com/xadupre/data-cube>`_. A
view must hold a data-cube ``Table``, a ``DataCube`` (a table with column roles)
or a pivot ``Frame`` without loss and without copying the column data. The
layout below follows the data-cube storage for that reason.

Blocks of columns
-----------------

A view is an ordered list of blocks sharing the same number of rows. A block is
a group of columns of the same type, stored column-major: its data is a matrix
of shape ``[number of columns, number of rows]``, and each row of the matrix is
one column of the table. This is the layout of data-cube's ``ColumnBlock`` and
of Arrow, where the values of a column are contiguous.

Grouping columns by type lets a writer store a large table in a few large
blocks. The logical order of the columns does not have to follow the blocks:
``column_order`` gives it when it differs, so a writer never splits or copies a
block to reorder columns. Two adjacent blocks may have the same type, for
example when their data comes from different initializers.

The data of a block is one of:

* a reference to a graph initializer, dense or encoded. Nothing is copied, and
  large tables can stay in external data;
* an embedded ``TensorProto`` or ``EncodedValueProto``, for views produced at
  runtime;
* nothing, when the view only describes a schema.

Types and missing values
------------------------

The type of a block is the logical type seen by the operators: a ``tensor_type``
with the decoded element type, or a ``struct_type``. How the data is encoded,
quantized for example, is a storage detail of that data. Dates and durations
use the ``TIMESTAMP`` and ``DURATION`` element types, signed 64-bit nanoseconds,
like data-cube. There is no type for arbitrary objects: a column mixing types
must be normalized before it can be stored.

Missing values are marked by an optional ``validity`` mask with the shape of the
data, where 0 means missing. A floating-point ``NaN`` is also missing. Integer,
boolean and temporal columns need the mask to express missing values.

Strings are stored either as a ``STRING`` tensor or dictionary-encoded: the data
holds ``INT32`` codes (``-1`` is missing) and ``dictionary`` holds the distinct
strings. This is data-cube's string storage, much smaller for repeated keys.

Pivot frames and metadata
-------------------------

A pivot frame has a multi-level index on both axes. ``index_columns`` names the
columns forming the row index. ``column_index`` is itself a view describing the
column labels: one row per data column and one column per level. Producer
information goes into ``metadata_props``; data-cube stores the cube roles there
under the ``data_cube.`` prefix.

Charts
------

A ``ChartProto`` holds the view it draws, a chart ``type`` and its options in
``metadata_props``. The set of chart types is open. onnx-light describes a chart
but does not render it: drawing is left to the consumer. ``FrameGraph`` checks
the options of the ``hist`` and ``xy`` charts.

Typing in graphs
----------------

``ViewTypeProto`` declares the type of a view value: an optional number of rows,
possibly symbolic, the schemas of its blocks without data, and its column order.
A view type without blocks accepts any columns. Declared and inferred view
types are compared column by column, so the grouping of columns into blocks does
not matter. Shape inference propagates the number of rows and the columns
through every ``frame.onnx`` operator. When it is known, it computes the number
of rows exactly, otherwise it makes it symbolic, for example after a ``WHERE``.
``ChartTypeProto`` declares a chart value with its type and the type of its view.

Operators
---------

The ``frame.onnx`` domain, opset 1, contains six operators:

.. list-table::
   :header-rows: 1

   * - Operator
     - Role
   * - ``FrameShape``
     - returns ``[rows, columns, blocks]``
   * - ``FrameConcat``
     - appends blocks (``axis=1``) or rows (``axis=0``) of views and tensors;
       dictionaries are merged and codes remapped
   * - ``FrameSlice``
     - slices rows or logical columns, with ``Slice`` semantics
   * - ``FrameGather``
     - selects rows or logical columns by index, with ``Gather`` semantics
   * - ``FrameGraph``
     - builds a chart drawing a view
   * - ``FrameSQL``
     - queries a view with a small SQL subset

Column selections keep the blocks: the selected columns of a block stay in one
block, and an encoded block is kept as long as all its columns are selected in
order. Validity masks and dictionaries follow the selected rows and columns.

A deliberately small SQL subset
-------------------------------

onnx-light is a lightweight runtime, so ``FrameSQL`` supports only a small,
documented subset: ``SELECT`` of columns, ``WHERE``, ``ORDER BY``, ``LIMIT`` and
``OFFSET``. Conditions combine comparisons and ``IS [NOT] NULL`` with ``AND``,
``OR`` and ``NOT``, and missing values follow SQL three-valued logic. The query
is parsed during shape inference, so unsupported syntax or an unknown column
fails before the model runs whenever the schema is known.

Expressions, aliases, ``GROUP BY`` with aggregates and ``JOIN`` are not part of
onnx-light: full SQL support belongs in an extension. ``FrameSQL`` already
accepts several views named by ``table_names``, but a query reads only one of
them, so an extension can add joins without changing the signature. No external
SQL engine is used.

Views at runtime
----------------

A view is a runtime value like a tensor. Before the first node runs, the session
replaces the initializer references of a view initializer with inline data. This
copy is done once, and the resolved view is kept across runs. Operators return
views whose blocks hold their data inline. Row selections by ``FrameSlice`` and
``FrameGather`` need dense blocks. ``FrameSQL`` decodes encoded blocks when the
query has row clauses, and its output blocks are then dense.

Where the code lives
--------------------

* Protos and verification: ``onnx_proto/include/onnx_proto/onnx.h`` and the
  checker (:func:`onnx_light.onnx_proto.verify.verify_view`,
  :func:`onnx_light.onnx_proto.verify.verify_chart`).
* Schemas: ``onnx_light/onnx_op/operator_sets_frame.cc``, and the rules shared by
  schemas, shape inference and kernels, including the SQL parser, in
  ``onnx_light/onnx_core/light_op_schema/frame_rules.h``.
* Shape inference: ``onnx_light/onnx_extensions/shapes/shapes/frame``.
* CPU kernels: ``onnx_light/onnx_extensions/kernels/kernels/frame``.
* Backend test cases: ``onnx_light/onnx_extensions/backend_test/cases/frame``.
