device_arena
============

``DeviceArena`` is the only way the runtime allocates device memory. It keeps
released blocks on free lists, hands the smallest retained block that fits to
the next request and only asks its backend for a new block when none does. A
retention cap bounds the retained capacity by evicting the least-recently-freed
blocks. The shared :doc:`arena_retention` policy chooses that cap, as for the CPU arenas. Backends derive from ``DeviceArena`` and implement ``AllocateBlock`` and,
when device tensors must be copyable, ``CopyBlock``; the non-virtual ``Allocate`` keeps the reuse policy out of their
reach. See :ref:`l-cpp-register-custom-cuda-kernel-example` for a CUDA arena.

.. doxygenfile:: onnx_core/runtime/memory/device_arena.h
   :project: onnx-light
