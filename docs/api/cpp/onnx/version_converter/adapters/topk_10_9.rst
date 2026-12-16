topk_10_9.h
===========

Converts an inline constant TopK ``K`` input to the opset-9 ``k`` attribute.
The adapter preserves shared values and graph outputs and rejects dynamic or
malformed ``K`` inputs.

.. doxygenfile:: topk_10_9.h
   :project: onnx-light
