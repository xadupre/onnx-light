"""
.. _l-example-torch-cuda-custom-kernel:

Custom kernel on PyTorch CUDA tensors kept in GPU memory
========================================================

This is the Python counterpart of the standalone C++ example
:ref:`l-cpp-register-custom-cuda-kernel-example`. It runs ``y = Abs(Abs(x))``
with a custom ``Abs`` kernel implemented with PyTorch. Inputs, intermediates and
outputs stay in GPU memory; no tensor payload is copied to or from the host.

* :class:`RuntimeContext` targets ``GPU0`` with a PyTorch-backed device
  allocator. Host tensors are rejected rather than transferred.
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
# Create a context whose tensors live on the GPU
# ++++++++++++++++++++++++++++++++++++++++++++++
#
# The allocator receives a byte count and returns a CUDA buffer of exactly that
# size. PyTorch's caching allocator owns the memory; the runtime keeps each
# buffer alive for as long as a tensor uses it.

device = torch.device("cuda", 0)
allocations = []


def allocate(nbytes):
    allocations.append(nbytes)
    return torch.empty(nbytes, dtype=torch.uint8, device=device)


context = runtime.RuntimeContext(
    runtime.KernelContext(runtime.default_opset(18)), device="GPU0", device_allocator=allocate
)

#####################################
# Implement the kernel with PyTorch
# +++++++++++++++++++++++++++++++++
#
# The registration applies to the context's device, so it does not replace the
# built-in CPU ``Abs`` kernel.

launches = 0


def cuda_abs(node, rt):
    global launches
    source = rt.get(str(node.input[0]))
    output = rt.allocate_device_tensor(source.data_type, source.shape)
    torch.abs(torch.from_dlpack(source), out=torch.from_dlpack(output))
    rt.put(str(node.output[0]), output)
    launches += 1


context.register_custom_kernel("", "Abs", cuda_abs)

#####################################
# Run the model
# +++++++++++++
#
# The input is generated on the GPU, so its values never exist on the host.

x = torch.linspace(-4.0, 4.0, 32769, device=device)
context.set("x", Tensor.from_dlpack(x, "x"))
session = runtime.RuntimeSession(model)
session.run(context)
y = torch.from_dlpack(context.get("y"))

#####################################
# Check the result on the GPU
# +++++++++++++++++++++++++++

assert y.device == device, y.device
assert torch.equal(y, x.abs())
assert launches == 2, launches
print(f"y: {tuple(y.shape)} on {y.device}, runtime device allocations: {allocations}")

#####################################
# Release the runtime
# +++++++++++++++++++
#
# The kernel refers to this module's globals, which refer to the context, so
# the context is released explicitly. ``y`` retains its GPU storage.

del session, context
assert torch.equal(y, x.abs())
