runtime
=======

The ``runtime`` sub-namespace of ``onnx_core`` (``core::runtime``) hosts the
generic execution engine: the runtime value types
(:cpp:struct:`Tensor`, :cpp:struct:`Sequence`, :cpp:struct:`Map`,
:cpp:struct:`RuntimeValue` for structured/encoded edges),
:cpp:class:`RuntimeContext`, the node/graph/function/model traversal
(:cpp:func:`RunNode`, :cpp:func:`RunNodes`, :cpp:func:`RunGraph`,
:cpp:func:`RunFunction`, :cpp:func:`RunModel`),
random-number helpers, and low-level cast/promotion helpers shared by many
kernels.

``onnx_core`` never depends on ``onnx_kernels``, so the kernel dispatch
table starts out empty: it is a mutable registry
(:cpp:func:`RegisterKernelFn`) that ``onnx_kernels`` populates with its
per-operator trampolines (see :doc:`../../onnx_extensions/kernels/kernel_dispatch_table`)
via :cpp:func:`onnx_light::onnx_kernels::RegisterKernelFunctions`. Any
consumer of the runtime (Python bindings, tests, examples, ...) must call
that function once before using :cpp:func:`RunNode` / :cpp:func:`RunModel`
or any other entry point that dispatches to a registered kernel.

Control-flow operators (``If``, ``Loop``, ``Scan``) are the one exception
to "all kernels live in ``onnx_kernels``": since running their subgraphs
recursively calls :cpp:func:`RunGraph`, which must live in ``onnx_core``,
their kernel classes live here too, under ``runtime/controlflow``, to avoid
a dependency from ``onnx_core`` back onto ``onnx_kernels``.

.. toctree::
    :maxdepth: 1

    simple_tensor
    raw_buffer
    arena_retention
    device_arena
    simple_sequence
    simple_map
    runtime_context
    kernel_context
    value_store
    runtime_parameters
    run_nodes
    runtime_session
    runtime_session_loader
    task_completion
    generation
    persistent_value_state
    persistent_value
    runtime_value
    quantization
    gguf
    kernel_dispatch_table
    cpu_executor
    cpu_execution_policy
    parallel_region_collector
    kernel_tuning
    kernel_tuning_cache
    kernel_tuning_parameters
    calibration_profile_store
    parallel_for
    tensor_compare
    tensor_statistics
    node_helpers
    temporary_buffer
    random
    cast_float8
    cast_helper
    cast_sub_byte
    elementwise_helpers
    float16_promote
    controlflow/index
