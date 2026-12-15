.. _l-next-steps-rust-c-api:

C API and Rust bindings for CPU inference
=========================================

:Date: 2026-12

**discussion**

Objective
+++++++++

Make onnx-light's native runtime usable from Rust without Python. Start with a
small versioned C ABI and a safe Rust wrapper, rather than wrapping C++ types
directly. The same C header can serve other languages without exposing the C++
compiler ABI or tying them to the Rust implementation.

The first release runs an ONNX model repeatedly on CPU using named, dense,
contiguous ``FLOAT`` (32-bit) and ``INT64`` inputs and outputs. The C API accepts
serialized ONNX bytes with embedded weights; the Rust API can also read a local
file and pass its bytes to the same entry point. External data, GPU execution,
zero-copy tensors, custom kernel registration, graph construction, and
optimization are out of scope. The tensor type restriction applies at the API
boundary, not to values internal to a supported model.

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

Acceptance criteria
+++++++++++++++++++

A C client and a safe Rust example can each load the same small model and
execute it twice with different named inputs using one session. Their named
outputs, shapes, dtypes, and values match native C++ execution. Invalid inputs
produce errors rather than partial outputs, output lifetimes are independent of
the session, and a clean Linux build and test use neither Python nor the
nanobind extensions. The existing default C++ and Python builds remain
unchanged.
