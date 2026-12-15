2026
====

:Date: 2026-08
:Updated: 2026-12

.. toctree::
    :maxdepth: 1
    :hidden:

    2026-12_rust_c_api
    2026-12_lean_graph_rewrites
    2026-08_kernel_parallelization
    2026-10_kernel_parallelization_completion
    2026-10_guarded_kernel_replay
    2026-10_serialized_graph_rewriting
    2026-10_offline_semantic_documentation_search
    2026-10_native_lora_reinforcement_learning
    2026-08_onnxruntime_fast_model_loading
    2026-08_proto_inheritance
    2026-08_quantization
    2026-08_graph_builder_quantized_tensor
    2026-08_model_loading_bug_fixes
    2026-08_parallel_for_profiling
    2026-08_graph_builder_authoring
    2026-06_lib_onnx
    2026-06_kernels_backend_tests
    2026-06_gradient
    2026-07_onnxruntime_onnx_light
    2026-08_proto_binary_size
    2026-08_processor_aware_kernel_tuning
    2026-08_buffer_reuse_arena
    2026-08_graph_builder_optimization
    2026-08_session_execution_pools
    2026-09_custom_quantized_and_persistent_values

Started
-------

.. list-table::
    :header-rows: 1
    :widths: 35 65
    :class: sphinx-datatable

    * - Plan
      - Remaining work
    * - :ref:`l-next-steps-kernel-parallelization-completion`
      - Migrate every measured payload-scale kernel family to the session
        executor or record a benchmark-backed serial exemption; finish
        ``Gemm`` tuning, ARM64/x86-64 default promotion, and ORT attribution.
    * - :ref:`l-next-steps-model-loading`
      - Implement issue #4612 in an ONNX Runtime fork: retain mapped-payload
        owners in ``SessionState``, use direct reads for ineligible tensors,
        run the four-configuration benchmark, and submit the upstream PR.

Discussion
----------

.. list-table::
    :header-rows: 1
    :widths: 35 65
    :class: sphinx-datatable

    * - Plan
      - Contribution
    * - :ref:`l-next-steps-rust-c-api`
      - Builds a safe Rust binding over a versioned C API for CPU inference,
        then extends it to graph construction, model tools, operators,
        custom kernels, zero-copy tensors, and GPU execution.
    * - :ref:`l-next-steps-lean-graph-rewrites`
      - Specifies graph semantics in Lean and checks concrete optimizer edits,
        starting with a bit-exact proof for composing transposes.
    * - :ref:`l-next-steps-serialized-graph-rewriting`
      - Serializes concrete graph rewrites, bundles alternative model variants,
        and defines canonical, bundled and materialized exports in four PRs.
    * - :ref:`l-next-steps-native-lora-reinforcement-learning`
      - Extends symbolic gradients to native Transformer training, LoRA
        adapters and a bounded REINFORCE agent loop, with numerical and
        checkpoint acceptance gates.
    * - :ref:`l-next-steps-offline-semantic-documentation-search`
      - Separates the reusable offline search engine and tools from onnx-light's
        documentation integration, with a five-PR implementation sequence.
    * - :ref:`l-next-steps-guarded-kernel-replay`
      - Lowers ExecutionPlan into a CapturedExecutionPlan of functions,
        with kernel capture APIs, dynamic dimensions and onnx-light-cpu.

Completed
---------

.. list-table::
    :header-rows: 1
    :widths: 35 65
    :class: sphinx-datatable

    * - Plan
      - Contribution
    * - :ref:`l-next-steps-model-loading-bug-fixes`
      - Makes parsing, external data, and initializer materialization reliable
        before asynchronous work starts.
    * - :ref:`l-next-steps-parallel-for-profiling`
      - Measures work decomposition, utilization, and hardware counters so
        tuning decisions have evidence.
    * - :ref:`l-next-steps-graph-builder-authoring`
      - Supplies reproducible models and workflows used to exercise the
        roadmap.
    * - :ref:`l-next-steps-lib-onnx`
      - Supplies ONNX validation and transformation without ``libprotobuf``.
    * - :ref:`l-next-steps-kernels-backend-tests`
      - Provides the native kernels and correctness corpus required before
        parallel variants are accepted.
    * - :ref:`l-next-steps-gradient`
      - Supports training graphs independently from the runtime roadmap.
    * - :ref:`l-next-steps-ort-onnx-light`
      - Establishes the ONNX Runtime build-time integration extended by the
        optimized startup contract.
    * - :ref:`l-next-steps-proto-binary-size`
      - Keeps the library embedded by ONNX Runtime small.
    * - :ref:`l-next-steps-processor-aware-kernel-tuning`
      - Provides schemas, defaults, calibration, user overrides, immutable
        snapshots, and persistent machine profiles.
    * - :ref:`l-next-steps-buffer-reuse-arena`
      - Supplies ownership-aware reusable storage for startup buffers and
        persistent state.
    * - :ref:`l-next-steps-graph-builder-optimization`
      - Finalizes graph rewrites before live payload selection and ONNX Runtime
        handoff.
    * - :ref:`l-next-steps-session-execution-pools`
      - Supplies the shared executor used by parallel kernels and startup
        tasks.
    * - :ref:`l-next-steps-custom-quantized-persistent-values`
      - Supplies structured and quantized values, graph-declared zero-copy
        feedback, contiguous KV reuse, paged quantized caches, and end-to-end
        decode validation with allocation and copy measurements.

Abandoned
---------

.. list-table::
    :header-rows: 1
    :widths: 35 65
    :class: sphinx-datatable

    * - Plan
      - Status
    * - :ref:`l-next-steps-proto-inheritance`
      - Abandoned; retained for historical reference only, with no implementation
        planned.

Consolidated design references
------------------------------

The following proposals are retained as historical detail and format examples.
Their implementation sequences are superseded by
:ref:`l-next-steps-prepared-values-and-persistent-state`.

* :ref:`l-next-steps-quantization`
* :ref:`l-next-steps-graph-builder-quantized-tensor`
