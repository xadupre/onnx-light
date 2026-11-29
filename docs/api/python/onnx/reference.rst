onnx_light.onnx.reference
=========================

Optional graph optimization
---------------------------

``ReferenceEvaluator(model, optimize=True)`` optimizes a private model in C++
once during construction before runtime preparation. The default
``optimize=None`` preserves the supplied graph. Optimization accepts a
``ModelProto``, serialized model bytes, or a model path; standalone
``GraphProto`` and ``FunctionProto`` inputs are rejected. Errors propagate
rather than falling back to the unoptimized graph. ``False`` is not accepted;
use ``None`` to leave the graph unchanged.

.. code-block:: python

    from onnx_light.onnx.reference import ReferenceEvaluator
    from onnx_light.onnx_core.optimization import ModelOptimizationOptions

    options = ModelOptimizationOptions(
        patterns=["Cast", "TransposeTranspose"],
        max_iter=10,
        remove_unused=True,
        parallel=False,
    )
    evaluator = ReferenceEvaluator(model, optimize=options)
    outputs = evaluator.run(None, feeds)

``ModelOptimizationOptions`` also accepts ``folding_options``
(:class:`~onnx_light.onnx_core.graph_builder.ConstantFoldingOptions`),
``callback``, ``canonicalize`` and ``move_shape_and_size_nodes``. ``patterns``
may contain registered names or pattern instances; ``None`` selects the native
device-independent defaults and an empty list selects none. Cleanup passes
still run when patterns are disabled. The callback has the same
``(graph, match)`` contract as ``GraphGraph.optimize``.

The caller's model is unchanged. Eligible tensor payloads, including typed and
raw weights, are shared with copy-on-write rather than duplicated. Borrowed
storage without an owner and actively exported storage are copied for safety.
The source must not be modified concurrently during optimization; mutable
payload pointers acquired before sharing must be reacquired afterward.
With ``consume_initializers=True``, consumption applies to the private
optimized model, not to the supplied model. Removed intermediate values cannot
be requested through ``run``. Custom kernels registered after construction
apply only to operators that remain; optimization assumes standard ONNX
semantics for standard operators. ``MixedReferenceEvaluator`` accepts the
same option.

Mixed native and NumPy evaluation
---------------------------------

Use :class:`~onnx_light.onnx.reference.MixedReferenceEvaluator` when
the native ``Gemm``, ``MatMul``, ``Conv``, or ``Attention`` kernels are
too slow for a model. It has the same constructor and ``run`` API as
:class:`~onnx_light.onnx.reference.ReferenceEvaluator`, but automatically
registers NumPy implementations for these four operators in each session.
Other operators continue to use native kernels. Performance varies with
the model, tensor sizes, and the cost of crossing the NumPy/native boundary.

.. code-block:: python

    from onnx_light.onnx.reference import MixedReferenceEvaluator

    outputs = MixedReferenceEvaluator(model).run(None, feeds)

Native dtype behavior
---------------------

The compiled runtime preserves UTF-8 string initializers across repeated
evaluations, including inputs passed to custom callbacks. Explicit feeds may
override initializers for one evaluation without modifying the model or its
cached defaults. ``Compress`` supports string tensors, including empty results.

``Less`` compares ``DOUBLE`` inputs without narrowing. ``ReduceMin`` and
``ReduceMax`` retain numeric input types (and support ``BOOL``), while
``ReduceMean`` supports ``FLOAT``, ``DOUBLE``, ``FLOAT16`` and ``BFLOAT16``.
Half-precision reductions accumulate in float32; double reductions retain
float64 precision. Reductions propagate NaNs. Empty extrema reductions use
positive/negative infinity for floating-point inputs and the corresponding
integer or boolean identity; empty floating-point means produce NaN.
Axes attributes, axes inputs, ``keepdims`` and ``noop_with_empty_axes`` retain
their ONNX semantics.

``LogSoftmax`` supports ``FLOAT``, ``DOUBLE`` and ``FLOAT16`` with stable
maximum-subtracted exponentiation and float32 half-precision accumulation.
Before opset 13 it flattens the dimensions starting at ``axis`` (default 1);
from opset 13 it reduces only that axis (default -1).
``Where`` supports float16 selection without changing the selected bits,
including signed zero, and broadcasts empty dimensions.

.. automodule:: onnx_light.onnx.reference
    :members:
    :imported-members:
