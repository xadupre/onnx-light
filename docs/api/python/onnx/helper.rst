onnx_light.onnx.helper
======================

Symbolic dimension ranges
-------------------------

Use ``set_dim_range(graph, "seq", min=1, hint_max=2048)`` to declare a
nonzero sequence length and an advisory maximum. Use ``max`` for a hard
upper bound. The default lower bound is zero; an omitted upper bound is
unbounded. The name must appear verbatim as a ``dim_param`` in the scope.
``get_dim_ranges`` reports local declarations as ``(min, max, hint_max)``
tuples. These helpers also accept ``FunctionProto`` with its own dimension
names, declared in the function's ``value_info``. Nested graphs inherit
enclosing bounds and may narrow them.

Shape inference preserves range-bearing dimension annotations while updating
other dimensions and element types. If inference changes the rank of an
annotated tensor, it raises an error rather than assigning a range to the
wrong axis.

Hard bounds are checked at runtime even when general shape checking is
disabled. Advisory maxima never change valid shapes or results. The CPU
runtime can use them to warm reusable buffers when enough shape information
is available. A larger invocation uses the normal allocator;
``RuntimeContext.dim_hint_overflows`` counts tensor axes that exceeded their
hints, and ``RuntimeContext.dim_preallocated_bytes`` reports the largest
buffer warmed by dimension-based planning.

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
