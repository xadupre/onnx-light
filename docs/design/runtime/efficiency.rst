.. _l-design-runtime-efficiency:

Runtime efficiency mechanisms
=============================

This page lists the mechanisms that keep the onnx-light runtime cheap, grouped
by the cost they remove. Each entry gives its status (*implemented*,
*partial*, *planned*), where it lives, the onnxruntime (ORT) equivalent, and a
link to the detailed page. ORT file names are taken from the onnxruntime
source tree and were not re-verified against a local checkout when this page
was written.

Overview
--------

.. list-table::
    :header-rows: 1
    :widths: 22 10 28 22 18

    * - Mechanism
      - Status
      - onnx-light location
      - onnxruntime equivalent
      - Details
    * - Plan built once, stable ``uint32_t`` value slots
      - implemented
      - ``ExecutionPlan``, ``RuntimeSession``, ``RuntimeContext``
      - ``SessionState`` / ``OrtValueNameIdxMap`` indices
      - :ref:`l-design-runtime`
    * - Kernels resolved, prepared and cached once per session
      - implemented
      - ``RuntimeSession``, ``KernelDispatchTable``
      - kernels created in ``SessionState::FinalizeSessionState``
      - :ref:`l-design-runtime`
    * - Last-use release of intermediates
      - implemented
      - ``RuntimeContext``, ``ExecutionPlan``
      - ``AllocationPlanner`` free points
      - :ref:`l-design-runtime`
    * - Graph preparation by ``optimize_model`` and node metadata
      - implemented
      - ``onnx_extensions/patterns``, ``compute/execution_plan.cc``,
        ``compute/inplace_reuse_types.h``
      - graph transformers, ``SequentialPlanner``
      - :ref:`l-design-runtime-efficiency-graph`
    * - Planned in-place reuse
      - implemented
      - ``KernelBase::MayRunInPlace``, ``RuntimeContext::MakeOutputTensor``
      - ``MayInplace`` and the allocation planner
      - :ref:`l-design-runtime-efficiency-inplace`
    * - Arenas, role-based allocation routing, zero-copy outputs
      - implemented
      - ``ExecutionArena``, ``IOArena``, ``DeviceArena``, ``IOLease``
      - ``BFCArena``, pre-allocated output ``OrtValue``
      - :ref:`l-design-arenas`
    * - Arena retention policies
      - implemented
      - ``ArenaRetention``
      - arena shrinkage, ``kSameAsRequested`` strategy
      - :ref:`l-design-arenas`
    * - Per-node overhead reductions
      - implemented
      - ``ExecutionArena``, ``SlotStorage``, ``Tensor``, ``onnx_threads``
      - not applicable
      - :ref:`l-design-runtime-efficiency-overhead`
    * - One-time weight prepacking, initializer retirement
      - implemented
      - ``ValueStore``, ``BoundSlot``, ``consume_initializers``
      - ``PrePack`` and ``SessionState::PrepackConstantInitializedTensors``
      - :ref:`l-design-runtime-loading-prepacking`
    * - Zero-copy ownership when parsing models
      - implemented
      - proto parsing
      - memory-mapped external data (partial)
      - :ref:`l-design-no-copy-ownership`
    * - Single session thread executor
      - implemented
      - ``onnx_threads``, ``CpuExecutor``
      - intra-op thread pool; optional inter-op pool
      - :ref:`l-design-runtime-thread-pools`, :ref:`l-design-threading`
    * - Processor-aware kernel tuning
      - implemented
      - kernel tuning registry, calibration profile store
      - none (fixed heuristics)
      - :ref:`l-design-kernel-tuning`, :ref:`l-design-calibration-profile-store`
    * - Native fp16 CPU kernels
      - partial
      - ``onnx_extensions/kernels``
      - ``InsertCastTransformer``
      - :ref:`l-design-runtime-efficiency-fp16`
    * - Plugin kernels (CPU, CUDA)
      - partial
      - ``onnx-light-cpu``, ``onnx-light-cuda``
      - execution providers
      - :ref:`l-design-runtime-efficiency-plugins`
    * - Generation and KV cache
      - partial
      - ``GenerationState``, pipeline paths
      - onnxruntime-genai
      - :ref:`l-design-runtime-efficiency-generation`

Value storage and dispatch
--------------------------

The execution plan registers every value name once and assigns it a stable
``uint32_t`` slot. Kernels resolve their input and output slots a single time
per context, so replaying the plan never hashes a name. Kernels are selected,
prepared and cached once per session, nested graphs and functions reuse the
same ``RuntimeContext`` without copies, and the CPU executor is leased once
per session. See :ref:`l-design-runtime`.

.. _l-design-runtime-efficiency-graph:

Graph preparation
-----------------

``optimize_model`` applies pattern rewrites such as ``CastCastPattern``
(``onnx_extensions/patterns/canonicalization/cast_pattern.h``), which fuses
redundant Cast chains. It also annotates nodes with metadata consumed by
``ExecutionPlan`` (``compute/inplace_reuse_types.h``,
``compute/execution_plan.cc``):

* ``onnx_light.inplace_reuse``: an input buffer that an output may reuse;
* ``onnx_light.release_after``: values to release right after the node;
* ``onnx_light.not_used_after``: graph inputs and initializers that reach
  their last use at this node but are not released;
* ``onnx_light.release_after_shape_tag``: the subset of released values
  tagged as shapes;
* ``onnx_light.peak_memory``: a concrete scratch-size estimate in bytes.
  A positive estimate adds temporary-buffer actions to the plan. If the
  plan includes any scratch, ``ExecutionPlan::arena_capacity()`` reserves
  one extra slot. Kernels allocate their own workspace at runtime.

.. _l-design-runtime-efficiency-inplace:

Planned in-place reuse
----------------------

A kernel declares which input may be overwritten by which output with
``KernelBase::MayRunInPlace(input_index, output_index)``. When the plan marks a
reuse, ``RuntimeSession`` checks the kernel agrees and
``RuntimeContext::MakeOutputTensor(slot, ...)`` transfers the donor buffer to
the output instead of allocating. The runtime applies ``equal`` reuse actions
only in sequential runs with ``release_intermediates`` enabled. The donor
must be released right after the node, not be retained, and have the same
nonzero byte size as the output. Host reuse requires an owned, unleased
execution-allocator buffer. Device reuse requires an exclusively owned,
non-view allocation from the context's ``DeviceArena``. ORT
expresses the same idea with ``MayInplace`` in the kernel definition and
decides in its allocation planner.

Value storage and allocation
----------------------------

Slot-aware ``MakeOutputTensor`` routes output allocations to the appropriate
arena for each role (intermediate, graph output, device), avoiding promotion
copies. A host output allocated with the wrong allocator may still be copied
into the expected arena.
promotion copy. ``AllocationHandle`` ties a buffer to its arena slot,
``IOLease`` gives zero-copy NumPy outputs, the execution arena capacity is
sized from the plan, and ``ArenaRetention`` (``unbounded``, ``fixed``,
``shrink_after_run``, ``run_peak``, ``frozen``) controls what survives between
runs. See :ref:`l-design-arenas`. Weights are prepacked once (for example the
``B`` operand of ``Gemm``), bound slots are replayed without lookup, and the
original initializer can be retired with ``consume_initializers``. See
:ref:`l-design-runtime-loading-prepacking`.

.. _l-design-runtime-efficiency-overhead:

Per-node overhead reductions
----------------------------

Small costs paid once per node add up on decode workloads with thousands of
tiny kernels. The runtime avoids them with:

* reduced ``ExecutionArena`` bookkeeping allocations through an intrusive LRU
  list and recycled free-bucket map nodes;
* chunked ``SlotStorage`` instead of ``std::deque``;
* inline ``Tensor`` and ``AllocationHandle`` moves;
* a single-lookup device validation and a ``VerifyOutputAllocators`` fast
  path;
* a cached process id in ``onnx_threads``.

Threading
---------

One ``onnx_threads`` executor serves the whole session; kernels do not create
their own pools, which keeps dispatch and join costs low compared with OpenMP
and ORT. See :ref:`l-design-runtime-thread-pools` and :ref:`l-design-threading`.

Tuning
------

Kernel parameters such as ``parallel_minimum_elements`` are tuned per
processor, calibrated, and cached. See :ref:`l-design-kernel-tuning` and
:ref:`l-design-calibration-profile-store`.

.. _l-design-runtime-efficiency-fp16:

fp16 on CPU
-----------

ORT's CPU provider lacks many fp16 kernels. ``InsertCastTransformer``
(``onnxruntime/core/optimizer/insert_cast_transformer.cc``) wraps them in
``InsertedPrecisionFreeCast_*`` nodes and ``RemoveDuplicateCastTransformer``
removes lossless round trips; both run even with optimizations disabled
(``onnxruntime/core/session/inference_session.cc``). onnx-light kernels
accept fp16 inputs where supported, but some built-in CPU kernels, such as
``MatMul``, convert to fp32 and back internally. Profiles charge those
conversions to the operator, not to a separate ``Cast`` node. By contrast,
ORT ``Cast`` times include the inserted casts, and Cast pairs that cancel
vanish in ORT micro-benchmarks, so per-operator totals are not comparable
one-to-one. See :ref:`l-benchmark-methodology`.

.. _l-design-runtime-efficiency-plugins:

Devices and plugin kernels
--------------------------

The plugin kernels (``onnx-light-cpu``, ``onnx-light-cuda``) follow a
slot-aware output allocation contract, parse attributes once per node, cache
broadcast plans, keep small metadata on the stack, and reduce CUDA decode
overhead. See `CPU kernel registration
<https://github.com/xadupre/onnx-light-cpu/blob/e1a3a261247ed54752667de27455ed2c1c4dc6bb/docs/design/registering_kernels.rst>`_
and `CUDA technical details
<https://github.com/xadupre/onnx-light-cuda/blob/87997568b7b8e06f831a22ef83245f6fba9955be/docs/technical_details.rst>`_.

.. _l-design-runtime-efficiency-generation:

Generation
----------

Models with graph-declared persistent bindings feed the key/value (KV) cache
back into the next decode step. Without persistent bindings, single-model
``Generate`` recomputes the full prefix. See the
:doc:`GenerationState and pipeline API </api/cpp/onnx_core/runtime/generation>`.
In the CPU example, eligible caches append into spare contiguous capacity
without copying the existing tokens; the fallback concatenates the old and
new values. See :ref:`l-cpp-contiguous-kv-decode-example`. ORT GenAI's
`past/present buffer sharing option
<https://onnxruntime.ai/docs/genai/howto/past-present-share-buffer.html>`_
lets the previous and updated caches use the same preallocated storage.

Known gaps against onnxruntime
------------------------------

The list below must be refreshed from the latest run of
:ref:`l-cli-benchmark`:

.. code-block:: bash

    python -m onnx_light benchmark --test-model qwen2 --num-hidden-layers 4 \
        --model-dtype float16 --device all --register onnx_light_cuda \
        --register onnx_light_cpu --prefill-length 1024

* ORT fuses attention and normalization patterns in its graph optimizers;
  onnx-light relies on ``optimize_model`` patterns, which cover fewer fusions.
* ORT can assign a previously freed buffer to a later output in its allocation
  plan. onnx-light also reuses freed buffers across nodes, but normally selects
  them from the arena at allocation time. Same-node in-place reuse is a separate
  optimization with the guards described above.
