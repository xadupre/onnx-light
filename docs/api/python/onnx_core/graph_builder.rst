onnx_light.onnx_core.graph_builder
==================================

Full builds load the compiled kernel registry when this module is imported,
so constant folding does not depend on importing ``ReferenceEvaluator`` first.
Reduced builds without the kernels extension still support graph authoring.
Required shape constant folding in such builds raises an error identifying the
missing operator kernel; importing the builder does not suppress extension
loading failures when the extension is present.

Use ``reserve_name(name)`` or ``reserve_names(names)`` to exclude exact names
from ``unique_name()`` without defining graph values. For example, reserve
names from a source graph before generating temporary names during conversion.
Reservations are idempotent and do not prevent explicit definitions.
``unique_name(prefix, reserve_only=True)`` also leaves the generated name
available for an explicit input, initializer, or node output. By default,
``unique_name()`` marks the name as used immediately.

``push_name_prefix(prefix)`` and ``pop_name_prefix()`` scope generated names
on the current builder. Nested prefixes join with ``__`` and also apply to
automatically named node outputs. Explicit names are unchanged. Use
``try``/``finally`` to restore each scope::

    builder.push_name_prefix("encoder")
    try:
        temporary = builder.unique_name("hidden", reserve_only=True)
    finally:
        builder.pop_name_prefix()

``GraphBuilder.to_onnx()`` returns a ``ModelProto`` by default. To export another
proto type, use the ``ProtoKind`` enum instead of a string::

    from onnx_light.onnx_core.graph_builder import GraphBuilder, ProtoKind

    builder = GraphBuilder("g")
    model = builder.to_onnx()
    graph = builder.to_onnx(ProtoKind.kGraph)
    function = builder.to_onnx(ProtoKind.kFunction, domain="custom")

``ProtoKind.kModel`` explicitly selects a model. The ``ir_version`` argument
applies to models, and ``domain`` applies to functions. String selectors such as
``"model"``, ``"graph"`` and ``"function"`` are no longer accepted.

``builder.local_functions`` is a live sequence of child builders.
``builder.local_function_keys()`` lists their ``(domain, name, overload)``
identities in declaration order without exporting any function bodies. To
retrieve just one child builder, use
``builder.get_local_function(name, domain, overload="")``. This matches an
exact identity in the sequence, raises ``KeyError`` for a missing entry, and
does not export the containing model. If you need a ``FunctionProto``,
call ``function.to_function(domain=function.domain)`` on the returned builder.

The keyword-only ``optimize`` option selects an optimization/export workflow::

    from onnx_light.onnx_core.graph_builder import OptimizationMode

    canonical = builder.to_onnx()
    materialized = builder.to_onnx(optimize=OptimizationMode.kOptimize)
    bundled = builder.to_onnx(optimize=OptimizationMode.kRewritings)
    replayed = GraphBuilder(bundled).apply_rewritings("optimized").to_standard_model()

``OptimizationMode.kNone`` is the default and preserves the existing export
behavior. ``OptimizationMode.kOptimize`` optimizes a copy with the global and
builder-local pattern registrations and returns the optimized result without
rewrite plans. Model exports use ``to_standard_model`` and reject constructs that
standard ONNX cannot represent.
Graph and function exports also accept ``OptimizationMode.kOptimize``.
Function export represents dense initializers as leading ``Constant`` nodes,
including initializers introduced by optimization, without changing the source
builder. Tensor payloads and external-data descriptors are preserved. This
requires a default-domain opset import. Overridable input defaults and extended
initializers cannot be represented this way and are rejected explicitly.

``OptimizationMode.kRewritings`` returns the finalized, non-optimized canonical
model with the captured plan in ``ModelProto.rewritings["optimized"]``. This mode requires
``ProtoKind.kModel``; graphs and functions cannot contain the map. Other attached
plans are retained, but an existing ``"optimized"`` key is an error rather than
being overwritten. Loading a bundle does not execute its plan.
The option accepts only ``OptimizationMode`` members, not booleans, integers,
strings, or members of another enum.

Both optimization modes preserve the source builder's graph and registrations
after ordinary export finalization. The working copy retains each scope's
device, including subgraphs with a different target from their parent and
exported local functions. Both modes keep a canonical copy rather than trying
to invert destructive edits. Builder-local Python patterns remain live
callbacks during capture; only their resulting proto records are serialized.

Load external weights with ``onnx_light.onnx.load(path, load_external_data=True)``
before optimization. Save either exported model with the existing
``onnx_light.onnx.save(..., save_as_external_data=True)`` to write its weights
beside the new model instead of retaining references to the old directory.
Deferred loading through ``load_external_data_for_model`` and streaming
alignment also cover function defaults and rewrite payloads, including tensors
in repeated tensor and graph attributes.
See :ref:`l-example-plot-pattern-replay` for a save/load/replay example.

Per-value device placement
--------------------------

Use ``builder.set_device(name, index)`` to override placement for a named
value, independently of the graph-wide ``builder.device`` target. The index
is the integer ``-1`` for CPU or an integer from ``0`` through ``8191`` for
GPU. Strings such as ``"CPU"``, ``"GPU0"`` and ``"0"`` are not accepted.
``builder.has_device(name)`` tests whether a placement is known;
``builder.get_device(name)`` returns the integer or raises ``KeyError`` if it
is unknown. Use the integer ``-2`` to clear an explicit placement.

An ordinary node inherits a placement when at least one of its inputs has a
known placement and all known input placements agree. Standard ONNX ``Shape``
and ``Size`` infer CPU placement because the native kernels produce host
outputs. An explicit output placement takes precedence. Captured values
inherit their enclosing scope's placement unless overridden locally. These
placements do not place runtime tensors or change the execution target, and
are not serialized into ONNX. Native rewrite copies preserve placements for
surviving values.

Converters that manage their own propagation can instead use
``set_device_annotation(name, index)``, ``has_device_annotation(name)``, and
``get_device_annotation(name)``. These methods use the same integer device
indices and likewise reject device strings. They read and write only explicit
annotations in the current builder scope. They neither inherit annotations
from parent scopes nor read inferred placements.
Setting ``-2`` clears the annotation; the getter then raises ``KeyError``.
Annotations do not affect active placement or native rewrites, and are not
carried into placement copies or serialized into ONNX.

Builder-local operator registries
---------------------------------

``OperatorRegistry`` supplies local schemas and shape-inference callbacks without
changing process-wide registrations::

    from onnx_light.onnx_core.graph_builder import GraphBuilder, OperatorRegistry

    def infer_custom(ctx, node):
        ctx.set(str(node.output[0]), ctx.get(str(node.input[0])))

    registry = OperatorRegistry()
    registry.register_shape_inference("custom", "CustomOp", infer_custom)
    builder = GraphBuilder(
        "g", opsets={"": 18, "custom": 1}, local_registry=registry
    )

``registry.register_schema(schema)`` adds or replaces a
``LightOpSchema`` identified by domain, name and version. Schema lookup chooses
the newest applicable local schema before consulting the configured global
provider. A local history containing only newer versions falls back to a
compatible global schema; if neither applies, it raises instead of bypassing
validation. Global-only histories with no applicable version also raise before
node creation. The compact ``builder.op`` API uses the same lookup.

Shape resolution prioritizes model-local functions, then local callbacks,
then global inference. A local callback failure propagates without retrying
the global implementation. Callbacks receive the current ``ShapesContext``
and node, so they can inspect the selected opset.

Builders snapshot the input registry before importing any nodes. To register a
callback after construction, use
``builder.shapes.set_custom_shape_inference_function(domain, op_type, callback)``.
New subgraphs, local functions, optimization copies and replay/undo copies inherit
the source builder's current callbacks. Changing callbacks does not update
already-created nested builders or retroactively infer existing nodes.

``builder.local_registry()`` returns an independent snapshot of the builder's
schemas and current callbacks, including those registered directly on its shape
context. For a model re-import, use
``GraphBuilder(model, local_registry=builder.local_registry())`` to install the
callbacks before inference. Registrations are not serialized into ONNX.
Callback captures retain ordinary Python callable / C++ ``std::function``
ownership semantics. The standalone ONNX checker keeps its own schema registry
and is not modified by these builder-local registrations.

.. automodule:: onnx_light.onnx_core.graph_builder
    :members:
    :imported-members:
