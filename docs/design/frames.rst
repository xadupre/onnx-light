.. _l-design-frames:

Frames: views, charts and the frame.onnx domain
===============================================

Tables and charts are first-class protos so the checker can validate them,
shape inference can track their schemas, and models can serialize them without
an opaque-type convention. The field reference is in
:doc:`/api/protos/view_proto` and :doc:`/api/protos/chart_proto`; the operators
are in :doc:`/api/cpp/onnx_op/operator_sets_frame`.

Proto relationships
-------------------

``ViewProto`` stores a table as typed column blocks. ``ViewTypeProto`` carries
its schema in graph values; ``ChartProto`` stores a view and chart options, and
``ChartTypeProto`` describes chart values in graphs.

.. mermaid::

   flowchart TB
     M[ModelProto] --> G[GraphProto]
     G --> EI[ExtendedInitializerProto]
     EI --> V[ViewProto]
     V --> B[ViewBlockProto]
     G --> N[FrameSQL / FrameGraph nodes]
     G --> VI[ValueInfoProto]
     VI --> T[TypeProto]
     T --> VT[ViewTypeProto]
     T --> CT[ChartTypeProto]
     CT --> CVT[ViewTypeProto]
     C[ChartProto] --> CV[view: ViewProto]

Blocks group columns of the same type and store data column-major as a matrix
of shape ``[columns, rows]``. A block can reference an initializer, contain
inline tensor data, or declare only a schema. ``column_order`` preserves logical
table order independently of block grouping. This layout avoids copying the
column data used by data-cube and keeps each column contiguous.

Block types describe logical values, not their storage encoding. Missing values
use an optional validity mask (zero means missing); floating-point ``NaN`` is
also missing. Strings may use an ``INT32`` dictionary encoding, with ``-1`` for
missing values. Views also represent pivot frames: ``index_columns`` and
``column_index`` describe their row and multi-level column indexes.

Selecting rows and drawing a chart
----------------------------------

This graph filters a ``sales`` view, then describes an XY chart of the selected
columns. ``FrameSQL`` returns another view; ``FrameGraph`` returns a
``ChartProto``. The chart is described, not rendered: its consumer draws it.

.. mermaid::

   flowchart LR
     S[sales: ViewProto] --> Q[FrameSQL<br/>SELECT time, revenue FROM sales<br/>WHERE revenue &gt; 0]
     Q --> F[filtered: ViewProto]
     F --> X[FrameGraph<br/>type = xy<br/>x = time, y = revenue]
     X --> C[ChartProto<br/>type = xy, view = filtered]

The corresponding nodes use ``table_names=["sales"]`` for ``FrameSQL`` and
``metadata_keys=["x", "y"]``, ``metadata_values=["time", "revenue"]`` for
``FrameGraph``. Shape inference propagates view schemas and row counts; a
filter gives the output a symbolic row count when the exact count is unknown.

Design boundaries
-----------------

``frame.onnx`` opset 1 provides ``FrameShape``, ``FrameConcat``, ``FrameSlice``,
``FrameGather``, ``FrameSQL`` and ``FrameGraph``. Selection preserves block
grouping where possible and carries validity masks and dictionaries along.
Runtime row selection materializes dense blocks. Row selection with ``FrameSlice``
or ``FrameGather`` requires dense input blocks; ``FrameSQL`` row clauses can
decode encoded blocks. Initializers referenced by a view are resolved once
before execution.

``FrameSQL`` intentionally supports a small query subset—column ``SELECT``,
``WHERE``, ``ORDER BY``, ``LIMIT`` and ``OFFSET``—rather than full SQL. It is
validated during shape inference when the schema is known; joins, expressions
and aggregates belong in an extension.
