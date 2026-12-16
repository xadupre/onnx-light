.. _l-cpp-register-custom-cuda-kernel-example:

Standalone C++ example: register a custom CUDA kernel
=====================================================

The project ``examples/register_custom_cuda_kernel``
(`view on GitHub <https://github.com/xadupre/onnx-light/tree/main/examples/register_custom_cuda_kernel>`_)
runs a two-node ONNX graph, ``y = Abs(Abs(x))``, with a custom CUDA implementation
of ``Abs`` for ``FLOAT`` tensors.

``main.cc`` registers a :cpp:class:`onnx_light::core::runtime::KernelBase`
factory locally on a :cpp:class:`onnx_light::core::runtime::RuntimeContext`
configured for ``GPU0``. The factory supplies the kernel to
:cpp:class:`onnx_light::core::runtime::RuntimeSession`. The GPU registration is
separate from the built-in CPU ``Abs``; there is no CPU fallback.

Inputs, intermediates and outputs are native runtime ``Tensor`` objects whose
payloads stay in VRAM. Input initialization and result verification also execute
on the GPU. There are no host-to-device or device-to-host copies, including in
the test. Only shape/type metadata and CUDA completion/error statuses live on
the host.

Device storage in the runtime
-----------------------------

The core has no CUDA dependency. The runtime allocates device memory only
through a ``DeviceArena`` (``onnx_core/runtime/memory/device_arena.h``); it
cannot allocate outside an arena:

* ``DeviceArena::Allocate`` is not virtual. It reuses the smallest retained
  block that fits and returns released blocks to its free lists instead of the
  backend, so steady-state runs do not call ``cudaMalloc`` or ``cudaFree``.
  A retention cap and ``Trim()`` bound the retained memory.
* A backend derives from ``DeviceArena`` and implements ``AllocateBlock``,
  returning a ``DeviceBlock`` that frees its memory when destroyed. It may also
  implement ``CopyBlock``, a device-to-device copy only used when a device
  tensor is copied; by default, copying such a tensor throws. The example's
  ``CudaArena`` implements ``AllocateBlock`` with ``cudaMalloc``/``cudaFree``
  and ``CopyBlock`` with ``cudaMemcpy``. The model runs without device copies;
  the example explicitly copies one output afterward to test ``ToOwned()``.
  A steady-state run with the same shapes requests no new block.

``Tensor::FromDeviceStorage`` adopts storage with a shared lifetime and validates
the dtype, shape, device and byte count. ``Tensor::device_data()`` explicitly
exposes the opaque device pointer to a backend; ``bytes()``, ``mutable_bytes()``
and typed host accessors such as ``AsFloat()`` reject device tensors instead of
dereferencing VRAM or silently copying it. ``Tensor::device()`` reports physical
residency, not merely the selected kernel's dispatch device.

Pass the arena in ``RuntimeContextOptions::device_arena`` together with
the matching ``device``. ``MakeOutputTensor`` and ``MakeTemporaryTensor`` then
allocate on that device without creating CPU execution or I/O arenas. Publishing
a host tensor or a tensor from another device is rejected. Transfers, if needed
by another application, must be explicit backend operations. Residency checks
also cover tensors inside structures, sequences and maps, even when external
output allocators are allowed.

Owning tensor copies and ``ToOwned()`` perform device-to-device copies through
the arena that owns the storage. Storage adopted from outside an arena cannot be
copied.
``BorrowView()`` retains the same storage without copying it. Moving a tensor
transfers ownership; outputs can outlive the context and allocator object because
the storage keeps its block and arena alive. Profiling records the device and memory counters
but never reads device tensor values.

The example's backend synchronizes each operation before returning, so buffers
can be released safely. An asynchronous backend must provide equivalent stream
ordering and lifetime guarantees. Existing CPU-only control-flow, serialization
and host-value inspection do not gain implicit GPU support: unsupported host
accesses fail. Supporting a graph on a device requires compatible kernels for
its operators. The append-only ``PersistentTensor`` feedback path is currently
host-only and rejects device storage.

The Python counterpart, :ref:`l-example-torch-cuda-custom-kernel`, implements
the kernel with PyTorch. ``Tensor.from_dlpack`` and ``Tensor.__dlpack__`` share
CUDA memory with PyTorch without copying, and ``RuntimeContext`` accepts a
PyTorch-backed ``DeviceArena`` subclass.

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
and empty tensors, checks that only non-empty inputs launch kernels, and checks
that a deep-copied output remains in VRAM and valid after clearing the context.

For the CPU counterpart, see :ref:`l-cpp-register-custom-kernel-example`.
