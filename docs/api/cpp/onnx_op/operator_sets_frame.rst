operator_sets_frame.h
=====================

The ``frame.onnx`` opset (version 1) holds structural operators on views
(:doc:`/api/protos/view_proto`): ``FrameShape`` returns the int64 tensor
``[rows, columns, blocks]``, ``FrameConcat`` concatenates views and tensors along
columns (``axis=1``, the default) or rows (``axis=0``), ``FrameSlice`` slices
rows or logical columns and ``FrameGather`` selects them by index. Views are
typed with ``TypeProto.view_type``; shape inference propagates the number of
rows, the block schemas and the column order.

.. doxygenfile:: operator_sets_frame.h
   :project: onnx-light
