simple_tensor.h
===============

Explicit storage retention
--------------------------

``std::move(tensor).RetainStorage()`` transfers owned buffers into a read-only
shared view without copying payloads. Existing borrowed owners are reused and
``IOArena`` allocations acquire self-owning leases. Ownerless borrows and
unleased execution-arena allocations are rejected. String tensors cannot be
persistent and are always rejected, even when empty or already owned.

``BorrowView()`` is a const, nonmutating operation: it copies only metadata and
any existing owner token. Without such a token, the source must outlive the
view. The pre-existing ``BorrowStrings`` and ``AsStrings`` APIs remain available
for ordinary, nonpersistent execution; a borrowed string vector must outlive its view.
These APIs never move storage out of a const tensor.

Device-resident tensors
-----------------------

``DeviceStorage`` describes VRAM without introducing a CUDA dependency into the
core. The runtime allocates it only from a :doc:`device_arena`, which reuses
released blocks. ``FromDeviceStorage`` validates and adopts the allocation;
``device()`` reports its physical device and ``device_data()`` exposes an opaque
backend pointer. Host byte and typed accessors reject device memory. Owning
copies and ``ToOwned()`` copy on the same device through the owning arena;
storage adopted from outside an arena cannot be copied. Device ``BorrowView()``
objects retain the shared allocation.

``RuntimeContextOptions::device_arena`` routes output and temporary
allocations to that device without CPU staging. See
:ref:`l-cpp-register-custom-cuda-kernel-example` for a complete CUDA backend
and a graph whose inputs, intermediates, outputs and verification remain on GPU.

.. doxygenfile:: onnx_core/runtime/memory/simple_tensor.h
   :project: onnx-light
