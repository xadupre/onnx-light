==========
ChartProto
==========

A chart: the :doc:`view_proto` it draws, its ``type`` and its options in
``metadata_props``. ``type`` is a nonempty string such as ``line`` or ``bar``; the
set of values is open. A chart is stored in a graph through the
``ExtendedInitializerProto.chart`` alternative, or used alone.

The view of a chart follows the rules of any view, but its name is optional.
:func:`onnx_light.onnx_proto.verify.verify_chart` validates a chart.

Charts at runtime
=================

The operator ``FrameGraph`` of the ``frame.onnx`` domain returns a chart drawing
its input view. ``TypeProto.chart_type`` (a ``ChartTypeProto``) declares the
type of a chart value: its ``type``, empty if unknown, and the
``ViewTypeProto`` of its view, unset if unknown. Like views, charts cannot be
persistent. The reference evaluator returns chart outputs as ``ChartProto``.

.. autoclass:: onnx_light.onnx.ChartTypeProto
    :members:

.. autoclass:: onnx_light.onnx.ChartProto
    :members:
