.. _l-c-api-run-model-example:

Standalone C example: run a model through the C API
===================================================

This page documents ``examples/c_api_run_model``
(`view on GitHub <https://github.com/xadupre/onnx-light/tree/main/examples/c_api_run_model>`_),
a self-contained CMake project written in C99 that uses the
:ref:`C API <l-cpp-c-api>` to load an ONNX model from memory and run it twice
with different batch sizes.

The model is embedded as bytes in ``main.c``. It computes
``Y = MatMul(X, W) + B`` and ``I = ArgMax(Y, axis=1, keepdims=0)`` with
``X: float[N, 3]``, ``Y: float[N, 2]`` and ``I: int64[N]``. The program:

* checks that the library implements ``ONNX_LIGHT_C_API_VERSION``,
* creates a session with ``onnx_light_session_create()``,
* runs it with ``N = 2`` then ``N = 3`` through
  ``onnx_light_session_run()``,
* reads both outputs with ``onnx_light_result_output()`` and checks them
  against a reference computed in C,
* releases every handle and diagnostic.

Build and run
-------------

The example links ``onnx_light::lib_onnx_light_c`` from an installed
onnx-light configured with ``-DONNX_LIGHT_BUILD_C_API=ON``. The scripts install
onnx-light locally then build the example:

.. code-block:: bash

    bash examples/c_api_run_model/build.sh
    ./build/c-api-run-model-example/c_api_run_model

On Windows:

.. code-block:: bat

    examples\c_api_run_model\build.bat
    build\c-api-run-model-example\Release\c_api_run_model.exe

The program prints both outputs of each run and ``OK`` when they match the
reference.
