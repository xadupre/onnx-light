.. _l-cpp-c-api:

C API
=====

``onnx_c_api/onnx_light_c.h`` is a small, versioned C ABI that loads an ONNX
model from bytes and runs it repeatedly on CPU. It is the first step of the
roadmap :doc:`/next_steps/2026/2026-12_rust_c_api` and the surface a future
Rust crate binds to.

Build
-----

The library is opt-in. Configure with ``-DONNX_LIGHT_BUILD_C_API=ON`` (it
requires ``ONNX_LIGHT_BUILD_KERNELS=ON``, the default). It builds the shared
library ``lib_onnx_light_c``, installed and exported as
``onnx_light::lib_onnx_light_c``. A C client only needs:

.. code-block:: cmake

    find_package(onnx_light REQUIRED)
    target_link_libraries(my_app PRIVATE onnx_light::lib_onnx_light_c)

Only a shared library is provided: it is built with hidden visibility and
exports only the ``onnx_light_*`` functions, so a client never sees C++
symbols. By default it depends on the shared onnx-light C++ libraries installed
next to it. With ``-DONNX_LIGHT_BUILD_SHARED_LIBS=OFF`` the static onnx-light
libraries are linked into it and their symbols are hidden
(``--exclude-libs,ALL`` on ELF platforms, an ``onnx_light_*`` export allowlist
on macOS), which makes the library self-contained.

Naming and versioning
---------------------

Functions start with ``onnx_light_``, types with ``OnnxLight`` and macros with
``ONNX_LIGHT_``. ``ONNX_LIGHT_C_API_VERSION`` is the version the client was
compiled against; ``onnx_light_c_api_version()`` returns the version the
library implements. A client should check both are equal.

Scope of version 1
------------------

* The model is parsed from memory; models with external data are rejected
  with ``ONNX_LIGHT_STATUS_UNSUPPORTED`` without opening any file.
* Graph inputs and outputs must be ``FLOAT`` or ``INT64`` tensors. Inputs are
  validated (names, dtype, rank, declared fixed and symbolic dimensions,
  byte length) before execution. An omitted input falls back to its dense
  initializer, whose dimensions also bind the symbolic dimensions; inputs
  backed by sparse or extended initializers are rejected with
  ``ONNX_LIGHT_STATUS_UNSUPPORTED``.
* Outputs are copied into an owned result independent from the session.
* A session is not thread-safe: callers serialize accesses.

Reference
---------

.. doxygenfile:: onnx_c_api/onnx_light_c.h
   :project: onnx-light
