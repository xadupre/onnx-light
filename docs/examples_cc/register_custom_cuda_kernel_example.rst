.. _l-cpp-register-custom-cuda-kernel-example:

Standalone C++ example: register a custom CUDA kernel
====================================================

The project ``examples/register_custom_cuda_kernel``
(`view on GitHub <https://github.com/xadupre/onnx-light/tree/main/examples/register_custom_cuda_kernel>`_)
runs a one-node ONNX graph, ``y = Abs(x)``, with a custom CUDA implementation
of ``Abs`` for ``FLOAT`` tensors.

``main.cc`` registers a :cpp:class:`onnx_light::core::runtime::KernelBase`
factory locally on a :cpp:class:`onnx_light::core::runtime::RuntimeContext`
configured for ``GPU0``. The factory supplies the kernel to
:cpp:class:`onnx_light::core::runtime::RuntimeSession`. The GPU registration is
separate from the built-in CPU ``Abs``; there is no CPU fallback.

The runtime tensors remain in host memory. The custom kernel in ``cuda_abs.cu``
copies the input to device memory, launches a CUDA kernel, then copies the
result back into the runtime's output tensor. This example does not add
GPU-resident tensors or transparent device transfers to the runtime.

Build and run
-------------

Use CMake 4.0 or newer, a C++20 host compiler supported by your CUDA Toolkit,
and an NVIDIA GPU with a compatible driver. The regular onnx-light build does
not require CUDA. From the repository root, install the C++ libraries and
headers to a local prefix:

.. code-block:: bash

    cmake -S . -B build-install \
          -DCMAKE_BUILD_TYPE=Release \
          -DONNX_LIGHT_BUILD_PYTHON=OFF \
          -DCMAKE_INSTALL_PREFIX="$PWD/build-install/prefix"
    cmake --build build-install
    cmake --install build-install

Build and test the standalone example on the GPU:

.. code-block:: bash

    cmake -S examples/register_custom_cuda_kernel -B build-register-custom-cuda-kernel \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_PREFIX_PATH="$PWD/build-install/prefix" \
          -DCMAKE_CUDA_ARCHITECTURES=native
    cmake --build build-register-custom-cuda-kernel
    ctest --test-dir build-register-custom-cuda-kernel --output-on-failure

Set ``CMAKE_CUDA_ARCHITECTURES`` to the target GPU's compute capability
(for example, ``86``) instead of ``native`` to build for a different GPU.
The test itself needs a GPU. It verifies the results for small, multi-block,
and empty tensors and checks that only the non-empty inputs launch the kernel.

For the CPU counterpart, see :ref:`l-cpp-register-custom-kernel-example`.
