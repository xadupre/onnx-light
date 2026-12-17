onnx_light.onnx.helper
======================

Model lineage
-------------

``onnx.lineage`` is an optional entry in ``ModelProto.metadata_props``.
It records the tools that processed the model as a JSON array, oldest first.
Each entry requires non-empty strings for ``tool``, ``version``, and ``action``.
An entry can also include a ``details`` JSON object, a ``timestamp`` string
(preferably ISO 8601 in UTC), and an ``input_sha256`` digest (64 lowercase
hexadecimal digits). Do not include local paths, user names, host names, or
other identifying information. Omit timestamps for reproducible output.

.. code-block:: python

    import onnx_light.onnx.helper as oh

    oh.append_model_lineage(model, "example-exporter", "1.0", "export")
    oh.append_model_lineage(
        model, "example-optimizer", "2.0", "optimize", details={"fold_constants": True}
    )
    history = oh.get_model_lineage(model)

Appending keeps earlier entries and unrelated metadata. By default, it also
updates ``producer_name`` and ``producer_version``; pass ``set_producer=False``
to keep them unchanged. Both helpers raise ``ValueError`` for malformed
lineage, without changing the model. The checker does not interpret lineage
values, although regular metadata rules such as key uniqueness still apply.

.. automodule:: onnx_light.onnx.helper
    :members:
    :imported-members:
