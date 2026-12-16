.. _l-next-steps-rust-c-api:

C API and Rust bindings for ONNX models
=======================================

:Date: 2026-12

**discussion**

Objective
+++++++++

Make onnx-light's native runtime and graph tools usable from Rust without Python.
Start with a small versioned C ABI and a safe Rust wrapper, rather than wrapping
C++ types directly. The same C header can serve other languages without exposing
the C++ compiler ABI or tying them to the Rust implementation.

The first release runs an ONNX model repeatedly on CPU using named, dense,
contiguous ``FLOAT`` (32-bit) and ``INT64`` inputs and outputs. The C API accepts
serialized ONNX bytes with embedded weights; the Rust API can also read a local
file and pass its bytes to the same entry point. Sessions already dispatch to
the built-in CPU kernels; clients do not need to register them or bind each
one separately. The tensor type restriction applies at the API boundary, not
to values internal to a supported model. External data is not covered by this
roadmap; graph construction and the other runtime APIs below are follow-ups,
not prerequisites for the first release.

Boundary contract
+++++++++++++++++

* **Ownership.** The opaque session owns its parsed ``ModelProto``,
  ``RuntimeContext``, and ``RuntimeSession``, so the immutable model and context
  outlive the session and no pointer into the caller's model bytes is retained.
  Input buffers are read only during a call and copied to native tensors.
  Return an owning result handle with named outputs in graph declaration order.
  The result must remain valid across later runs and after session destruction.
  Free native handles with the matching C API functions; Rust copies outputs
  into Rust-owned storage and drops the native result handle.
* **Tensor layout.** Use explicit dtype codes, concrete dimensions, a data
  pointer, and a byte length. Data is contiguous in row-major order and uses
  native byte order. Rank zero means a scalar; a zero extent means no elements.
  Check nonnegative dimensions, named inputs, supported dtypes, shapes against
  declared constraints, and exact buffer lengths with checked arithmetic before
  copying. The caller must still provide valid, readable memory for any
  declared nonempty span; a C API cannot validate arbitrary pointers.
* **Model loading.** Check model lengths before narrowing to the parser's
  size type. Reject external tensor references, including nested graphs and
  functions, without resolving paths or opening sidecars. Input validation
  does not make model execution a resource sandbox.
* **Failures and reuse.** Translate C++ exceptions into stable status codes
  with an optional owned diagnostic; no exception crosses the ABI and a
  failure never publishes a result handle. Reject input validation failures
  before dispatch so the same session can be used after correction. If
  execution fails after dispatch starts, mark the session unusable rather than
  risk exposing partially updated runtime state.
* **Concurrency.** Callers serialize all access to a C session, including
  destruction. Expose execution as ``Session::run(&mut self, ...)`` in Rust and
  do not implement ``Send`` or ``Sync`` until the native lifetime and
  concurrency contracts support it.

Implementation sequence
+++++++++++++++++++++++

1. **Native API and C example.** Add an opt-in CMake target with a public
   C-compatible header, an explicit ABI version query, and functions to create
   and destroy a session, run named inputs, inspect the result, and release the
   result or diagnostic. Parse bytes with the existing ONNX parser and prepare
   a reusable ``RuntimeSession`` rather than rebuilding the plan on each run.
   Link a small client written in C, using a build with
   ``ONNX_LIGHT_BUILD_PYTHON=OFF`` and kernels enabled, and run a model with
   embedded weights twice through the same session.
2. **Native conformance and failure tests.** Verify that runs use the new
   inputs rather than stale values and that prior results survive both a
   subsequent run and session destruction. Test scalars, empty tensors,
   concrete shapes for dynamic inputs, invalid models and external-data
   references, missing, unknown or duplicate inputs, dtype and shape
   mismatches, and overflowing or incorrect buffer lengths. Check that a valid
   run after an input validation error succeeds, and that an execution failure
   yields no result and prevents reuse. Run the native tests under sanitizers.
3. **Rust binding.** Add a small ``-sys`` crate for the raw declarations and a
   safe crate exposing ``Session``, typed tensor inputs and outputs, and
   ``Result`` errors. Keep FFI and pointer handling internal, use ``Drop`` for
   native owners, and check ABI compatibility before creating a session.
   Start by linking against an explicitly supplied CMake installation. Run
   ``cargo test`` against the real native library, checking output names,
   order, shapes, values, and error mapping. Keep a test showing that outputs
   remain usable after both the input buffers and session are dropped.
4. **Packaging and compatibility.** Document building the native artifact and
   running the Rust example from a clean Linux checkout without Python.
   Add a CI job that installs the native target, compiles the C example against
   the installed header, and builds and tests the Rust crates against that
   artifact. Keep the header and raw bindings in sync and document the ABI
   version and compatibility policy before publishing. Treat macOS, Windows,
   and bundled native binaries as follow-up decisions, not release claims.

First release acceptance criteria
+++++++++++++++++++++++++++++++++

A C client and a safe Rust example can each load the same small model and
execute it twice with different named inputs using one session. Their named
outputs, shapes, dtypes, and values match native C++ execution. Invalid inputs
produce errors rather than partial outputs, output lifetimes are independent of
the session, and a clean Linux build and test use neither Python nor the
nanobind extensions. The existing default C++ and Python builds remain
unchanged.

Extensions after the first release
++++++++++++++++++++++++++++++++++

Deliver these as separate changes with their own C and Rust tests. Add new
entry points without changing the existing session and copy-based tensor
contracts, and document the minimum ABI version required for each extension.

The C++ runtime already exposes two independent, per-session hooks through
``RuntimeSessionOptions``: ``execution_planner`` chooses the static node order
at construction, and ``execution_executor`` schedules prepared kernels at run
time. Neither hook is selected by registering kernels. Steps 11 and 12
propose exposing them through the C ABI after the first release; see
:doc:`/api/cpp/onnx_core/runtime/runtime_session` for the native contract.

5. **Graph construction.** Wrap ``GraphBuilder`` in an opaque builder handle.
   Start with explicit opset imports, typed graph inputs, initializers, node
   creation with typed attributes, and declared outputs. Validate that value
   references belong to the same builder and keep shape inference in the
   native builder. Export ONNX bytes that remain valid after the builder is
   destroyed. Build a model from Rust, export it, and verify that the existing
   session API runs it with the same results as a native C++ fixture.
6. **Model tools.** Expose validation, shape inference, and optimization as
   separate operations on serialized models, using ``check_model``,
   ``InferShapes``, and ``OptimizeModel`` respectively. Do not expose mutable
   protobuf objects or resolve external data. Test that validation rejects an
   invalid graph, shape inference adds the expected annotations, and the
   optimized model both contains the expected rewrite and preserves the
   fixture's outputs when run through the session API.
7. **Single-operator execution.** Accept a domain, operator name, opset,
   attributes, and tensor inputs. Use native dispatch and the existing
   tensor and result contracts, not a C function per kernel. Compare the
   result to an equivalent single-node ONNX model and test that unsupported
   opsets and invalid attributes return errors.
8. **Custom CPU kernels.** Add registration for callbacks in a custom domain
   on one session's runtime context before its first run; leave the global
   registry untouched. Start with synchronous calls and define callback
   threading, call-scoped tensor views, state ownership, and error reporting.
   Do not allow exceptions or Rust unwinding to cross the ABI. Run a small
   Rust-defined operator, verify a second session cannot see the registration,
   and cover callback failure and state destruction.
9. **Zero-copy CPU tensors.** Add a separate opt-in tensor API with explicit
   borrowing or ownership transfer, using DLPack for managed interchange.
   Start with contiguous CPU tensors and preserve the copy-based default.
   Keep owners alive until the last use and do not give borrowed read-only
   inputs to kernels for in-place writes. A rejected transfer leaves ownership
   with the caller; an accepted transfer is released exactly once, even if
   execution fails. Test both cases and verify that supported imports preserve
   the original data address.
10. **GPU execution.** Start with one native GPU backend and require explicit
    device selection and transfers. Report unsupported device or kernel
    combinations instead of silently falling back to CPU. Compare results with
    CPU on a hardware-backed fixture and test device mismatch reporting.
    Extend zero-copy interchange to device buffers only after specifying
    stream synchronization and ownership through completion of GPU work.
11. **Custom planning.** Add a versioned session creation option for a C
    callback that receives read-only, call-scoped node metadata in serialized
    order and writes a permutation of node indices into a runtime-owned
    buffer. The runtime validates the order and derives the execution and
    release actions; do not expose mutable plans or allocator state. Apply
    the callback only to the root graph. Nested graphs and model-local
    functions retain their default order. Test that reordering independent
    nodes preserves results, invalid orders fail session creation with a
    diagnostic, and a separate default session retains serialized order.
12. **Custom execution.** Add a separate, optional per-session callback that
    sees the validated plan in plan order and dispatches ready nodes by plan
    index through a call-scoped opaque handle. Start with synchronous CPU
    dispatch on the calling thread; the runtime still owns kernel resolution,
    prepared kernels, values, and allocation. Reject duplicate, missing, or
    dependency-violating dispatches. Match the native flat-dataflow limits:
    reject control flow, graph-valued attributes, model-local function calls,
    planned in-place reuse, persistent append bindings, and preparations
    that depend on node execution. Do not silently fall back. If no executor
    is selected, replay the plan sequentially, even with a custom planner.
    Test a branched graph with a join, compare with sequential results, and
    verify that dispatch failure yields no result and prevents session reuse.

For both scheduling hooks, specify callback state ownership and cleanup on
failed creation and session destruction. Return status codes instead of
allowing C++ exceptions or Rust panics across the ABI, and do not let callers
retain borrowed views or dispatcher handles beyond the callback. Test callback
failure and cleanup in both languages before exposing safe Rust wrappers.
Defer asynchronous submission until a backend-neutral fence contract defines
producer waits, buffer and workspace lifetimes through completion, and draining
submitted work on failure without losing the original error.
