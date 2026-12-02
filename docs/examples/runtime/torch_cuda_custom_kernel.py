"""
.. _l-example-torch-cuda-custom-kernel:

Custom kernel on PyTorch CUDA tensors kept in GPU memory
========================================================

This is the Python counterpart of the standalone C++ example
:ref:`l-cpp-register-custom-cuda-kernel-example`. It runs ``y = Abs(Abs(x))``
with a custom ``Abs`` kernel implemented with PyTorch. Inputs, intermediates and
outputs stay in GPU memory; no tensor payload is copied to or from the host.

* :class:`RuntimeContext` targets ``GPU0`` with a PyTorch-backed
  :class:`DeviceArena`. Every runtime allocation on the GPU goes through this
  arena, which reuses released blocks. Host tensors are rejected rather than
  transferred.
* ``Tensor.from_dlpack`` wraps a PyTorch CUDA tensor without copying it.
* The kernel exports its input with ``torch.from_dlpack``, allocates its output
  through the runtime and lets ``torch.abs`` write the result in place.
* ``torch.from_dlpack`` exposes the graph output as a CUDA tensor, again without
  copying. Only the boolean result of the final ``torch.equal`` check returns
  to the host.

This example requires PyTorch with CUDA support and an NVIDIA GPU, so it is not
executed while building the documentation.
"""

import torch

from onnx_light.onnx_lib import parser
from onnx_light.onnx_py._onnxpybackend.backend_test import Tensor
from onnx_light.onnx_py._onnxpykernels import runtime

#####################################
# Build the model
# +++++++++++++++

model = parser.parse_model(
    '<ir_version: 10, opset_import: ["" : 18]>'
    "agraph (float[N] x) => (float[N] y) { t = Abs(x) y = Abs(t) }"
)

#####################################
# Create a device arena
# +++++++++++++++++++++
#
# The runtime cannot allocate GPU memory outside an arena. A subclass of
# :class:`DeviceArena` only provides the backend: ``allocate_block`` returns a
# CUDA buffer of at least the requested size. The arena keeps released blocks
# and hands the smallest one that fits to the next request, so
# ``allocate_block`` is only called when no retained block is large enough.

device = torch.device("cuda", 0)


class TorchCudaArena(runtime.DeviceArena):
    def __init__(self):
        super().__init__("GPU0")
        self.allocations = []
        self.copies = 0

    def allocate_block(self, nbytes):
        print(f"  allocate_block: new CUDA block of {nbytes} bytes")
        self.allocations.append(nbytes)
        return torch.empty(nbytes, dtype=torch.uint8, device=device)

    # copy_block is optional and only called when a device tensor is copied,
    # for example into a sequence. It is implemented here only for this
    # example, to print and count copies and show that running this model
    # never copies a device tensor.
    def copy_block(self, destination, source, nbytes):
        print(f"  copy_block: copy of {nbytes} bytes")
        self.copies += 1
        destination[:nbytes].copy_(source[:nbytes])


arena = TorchCudaArena()
context = runtime.RuntimeContext(
    runtime.KernelContext(runtime.default_opset(18)), device="GPU0", device_arena=arena
)

#####################################
# Implement the kernel with PyTorch
# +++++++++++++++++++++++++++++++++
#
# The registration applies to the context's device, so it does not replace the
# built-in CPU ``Abs`` kernel. The kernel requests its output from the runtime
# with ``allocate_device_tensor``. This call never allocates GPU memory itself:
# it takes a block from the context's arena, which only calls
# ``allocate_block`` when no released block fits.

launches = 0


def cuda_abs(node, rt):
    global launches
    source = rt.get(str(node.input[0]))
    # Served by the arena: allocate_block prints a line only for a new block.
    output = rt.allocate_device_tensor(source.data_type, source.shape)
    print(f"  {node.output[0]}: output taken from the arena")
    torch.abs(torch.from_dlpack(source), out=torch.from_dlpack(output))
    rt.put(str(node.output[0]), output)
    launches += 1


context.register_custom_kernel("", "Abs", cuda_abs)

#####################################
# Run the model
# +++++++++++++
#
# The input is generated on the GPU, so its values never exist on the host.
# The model runs three times. The second run still needs one new block because
# the previous ``y`` stays in the context until the new one replaces it. From
# the third run on, every output reuses a released block and
# ``allocate_block`` is no longer called.

x = torch.linspace(-4.0, 4.0, 32769, device=device)
session = runtime.RuntimeSession(model)
for run in range(3):
    print(f"run {run}")
    context.put("x", Tensor.from_dlpack(x, "x"), "input")
    session.run(context)
y = torch.from_dlpack(context.get("y"))

#####################################
# Check the result on the GPU
# +++++++++++++++++++++++++++

assert y.device == device, y.device
assert torch.equal(y, x.abs())
assert launches == 6, launches
assert arena.copies == 0, arena.copies
allocations = arena.allocations
print(
    f"y: {tuple(y.shape)} on {y.device}, blocks allocated: {allocations}, "
    f"device copies: {arena.copies}, retained for reuse: {arena.retained_count}"
)

#####################################
# Release the runtime
# +++++++++++++++++++
#
# The kernel refers to this module's globals, which refer to the context, so
# the context is released explicitly. ``y`` retains its GPU block, which keeps
# the arena alive. Once ``y`` is released, every block is back in the arena and
# ``trim`` returns them to PyTorch.

del session, context
assert torch.equal(y, x.abs())
del y
assert arena.total_allocated_size == 0, arena.total_allocated_size
released = arena.trim()
assert arena.reserved_size == 0, arena.reserved_size
print(f"bytes returned to PyTorch: {released}")
del arena
