"""Tests CUDA tensors shared with PyTorch through DLPack without host copies."""

import gc
import os
import runpy
import unittest

import numpy as np

from onnx_light.ext_test_case import ExtTestCase, import_or_skip
from onnx_light.onnx_lib import parser

runtime = import_or_skip("onnx_light.onnx_py._onnxpykernels", "runtime")
backend_test = import_or_skip("onnx_light.onnx_py._onnxpybackend", "backend_test")

try:
    import torch
except ImportError:
    torch = None

HAS_CUDA = torch is not None and torch.cuda.is_available()
EXAMPLE = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "docs",
    "examples",
    "runtime",
    "torch_cuda_custom_kernel.py",
)


class TestDeviceTensorArguments(ExtTestCase):
    def test_rejects_invalid_device_configuration(self):
        with self.assertRaises(ValueError):
            runtime.RuntimeContext(device="GPU-1")
        with self.assertRaises(ValueError):
            runtime.RuntimeContext(device="CPU", device_allocator=lambda nbytes: None)
        with self.assertRaises(ValueError):
            runtime.RuntimeContext().allocate_device_tensor(1, [1])
        context = runtime.RuntimeContext(device="GPU1", device_allocator=lambda nbytes: None)
        self.assertEqual(context.device, "GPU1")

    def test_from_dlpack_rejects_host_memory(self):
        with self.assertRaises(BufferError):
            backend_test.Tensor.from_dlpack(np.zeros(2, dtype=np.float32))
        with self.assertRaises(TypeError):
            backend_test.Tensor.from_dlpack([1.0])


@unittest.skipUnless(HAS_CUDA, "PyTorch with CUDA is required")
class TestDeviceTensorTorch(ExtTestCase):
    def setUp(self):
        self.device = torch.device("cuda", 0)

    def context(self, allocations=None):
        def allocate(nbytes):
            if allocations is not None:
                allocations.append(nbytes)
            return torch.empty(nbytes, dtype=torch.uint8, device=self.device)

        return runtime.RuntimeContext(
            runtime.KernelContext(runtime.default_opset(18)),
            device="GPU0",
            device_allocator=allocate,
        )

    def test_import_and_export_share_cuda_storage(self):
        x = torch.arange(6, dtype=torch.float32, device=self.device).reshape(2, 3)
        tensor = backend_test.Tensor.from_dlpack(x, "x")
        self.assertEqual(tensor.device, "GPU0")
        self.assertEqual(tensor.shape, [2, 3])
        self.assertEqual(tensor.__dlpack_device__(), (2, 0))
        self.assertIn("device=GPU0", repr(tensor))
        with self.assertRaises(ValueError):
            tensor.raw_data()
        view = torch.from_dlpack(tensor)
        self.assertEqual(view.data_ptr(), x.data_ptr())
        expected = x.clone()
        del x, tensor
        gc.collect()
        self.assertTrue(torch.equal(view, expected))

    def test_import_validates_layout_and_device(self):
        x = torch.arange(6, dtype=torch.float32, device=self.device).reshape(2, 3)
        with self.assertRaises(ValueError):
            backend_test.Tensor.from_dlpack(x.t())
        with self.assertRaises(BufferError):
            backend_test.Tensor.from_dlpack(x.cpu())
        empty = backend_test.Tensor.from_dlpack(torch.empty((0, 3), device=self.device))
        self.assertEqual(torch.from_dlpack(empty).shape, (0, 3))
        sliced = torch.arange(8, dtype=torch.int64, device=self.device)[2:5]
        self.assertTrue(
            torch.equal(torch.from_dlpack(backend_test.Tensor.from_dlpack(sliced)), sliced)
        )

    def test_context_shares_inputs_and_rejects_host_tensors(self):
        allocations = []
        context = self.context(allocations)
        x = torch.ones(4, device=self.device)
        context.set("x", backend_test.Tensor.from_dlpack(x))
        self.assertEqual(torch.from_dlpack(context.get("x")).data_ptr(), x.data_ptr())
        with self.assertRaises(ValueError):
            context.set("host", backend_test.Tensor())
        allocated = context.allocate_device_tensor(1, [3])
        self.assertEqual(allocations, [12])
        self.assertEqual(allocated.device, "GPU0")
        with self.assertRaises(ValueError):
            context.allocate_device_tensor(1, [-1])

    def test_copies_stay_on_the_gpu(self):
        context = self.context()
        x = torch.arange(3, dtype=torch.float32, device=self.device)
        context.put_sequence("s", [backend_test.Tensor.from_dlpack(x)])
        (copy,) = context.get_sequence("s")
        view = torch.from_dlpack(copy)
        self.assertEqual(view.device, self.device)
        self.assertNotEqual(view.data_ptr(), x.data_ptr())
        self.assertTrue(torch.equal(view, x))

    def test_session_keeps_outputs_in_vram(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>'
            "agraph (float[N] x) => (float[N] y) { t = Neg(x) y = Neg(t) }"
        )
        allocations = []
        context = self.context(allocations)

        def neg(node, rt):
            source = rt.get(str(node.input[0]))
            output = rt.allocate_device_tensor(source.data_type, source.shape)
            torch.neg(torch.from_dlpack(source), out=torch.from_dlpack(output))
            rt.put(str(node.output[0]), output)

        context.register_custom_kernel("", "Neg", neg)
        x = torch.linspace(-1, 1, 5, device=self.device)
        context.set("x", backend_test.Tensor.from_dlpack(x))
        runtime.RuntimeSession(model).run(context)
        y = torch.from_dlpack(context.get("y"))
        self.assertEqual(allocations, [20, 20])
        del context
        gc.collect()
        self.assertEqual(y.device, self.device)
        self.assertTrue(torch.equal(y, x))

    def test_example(self):
        namespace = runpy.run_path(EXAMPLE, run_name="__main__")
        self.assertEqual(namespace["launches"], 2)
        self.assertEqual(namespace["allocations"], [32769 * 4, 32769 * 4])


if __name__ == "__main__":
    unittest.main(verbosity=2)
