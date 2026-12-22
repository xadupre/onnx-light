==========
GraphProto
==========

Extended initializers
=====================

``extended_initializer`` (extension field 1000) is a repeated
:doc:`extended_initializer_proto`. Each entry selects an
``EncodedValueProto``, a ``PagedCacheProto``, a ``ViewProto`` or a
``ChartProto`` through its ``value`` oneof.
Payload names must be nonempty and unique across all initializer categories.
The standard ONNX ``initializer`` and ``sparse_initializer`` fields are unchanged.

This format replaces the former separate ``encoded_initializer`` (1000) and
``paged_cache_initializer`` (1002) extensions. Existing files using those
extensions must be regenerated; their old wire format is not supported.
Standard ONNX readers still understand the standard fields, but cannot execute
graphs that depend on these onnx-light extension payloads.

``GraphBuilder.extended_initializers()`` returns the unified collection in
declaration order. ``make_encoded_initializer``,
``make_paged_cache_initializer``, ``make_view_initializer`` and
``make_chart_initializer`` are the typed construction methods.

.. autoclass:: onnx_light.onnx.GraphProto
    :members:

Persistent bindings
===================

``GraphProto.persistent_bindings`` (extension field 1001) declares root-graph
output-to-input feedback. It stores wiring only, never state contents or owners.
``PersistentBindingProto`` uses only ``input_name`` (field 1) and ``output_name``
(field 2). They select whole graph values by exact name. Dots and backslashes
are literal characters, not field-path syntax. An input is entirely persistent
or entirely supplied by current feeds. Former field-path wire fields 3 and 4
are rejected on load rather than silently changing partial persistence to whole
persistence.

Validation resolves catalogue references and requires compatible tensor,
sequence or structure declarations. Root sequences containing dense tensors
are bridged to the standard runtime sequence store, so standard sequence
operators can consume and produce persistent values. Sequences containing
encoded elements stay in the recursive runtime-value store for compatible
consumers. Nested sequences remain part of their enclosing structured runtime
value. Tensor ranks are compared when both are known, and dimensions when both
are concrete; symbolic dimensions and unknown ranks are accepted. Byte-encoded
values still require fixed geometry under the encoded layout validators.
Catalogue identities must agree for whole referenced formats. Whole structures
include all dynamic fields and their declared constants.
String tensors cannot be persistent, either directly or as nested fields or
constants of a selected structure or encoded layout. This restriction follows
catalogue references and does not affect ordinary nonpersistent string values.
Duplicate input selections and duplicate output selections are rejected; names
such as ``state`` and ``state.cache`` are distinct graph values.
Declarations in control-flow subgraphs are not supported.

``GraphBuilder.make_persistent_binding(binding)`` appends a declaration;
``persistent_bindings()`` returns a copy. Graph/model imports and exports retain
the declarations. Existing optimization passes preserve declared IO names;
the builder has no public operation for renaming graph IO. Renaming or removing
an IO by directly editing a proto is not an automatic binding rewrite: callers
must also update the affected declarations. Export rejects dangling names
rather than dropping declarations. Standard ONNX, ORT and function
exports reject persistence semantics.

.. autoclass:: onnx_light.onnx.PersistentBindingProto
    :members:
