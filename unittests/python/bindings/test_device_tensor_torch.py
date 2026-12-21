"""Tests CUDA tensors shared with PyTorch through DLPack without host copies."""

import gc
import os
import runpy
import sys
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


class NoneArena(runtime.DeviceArena):
    def allocate_block(self, nbytes):
        return None

    def copy_block(self, destination, source, nbytes):
        pass


class HostArena(runtime.DeviceArena):
    def __init__(self):
        super().__init__("GPU0")

    def allocate_block(self, nbytes):
        return torch.empty(nbytes, dtype=torch.uint8)

    def copy_block(self, destination, source, nbytes):
        pass


class TestDeviceTensorArguments(ExtTestCase):
    def test_rejects_invalid_device_configuration(self):
        with self.assertRaises(ValueError):
            runtime.RuntimeContext(device="GPU-1")
        with self.assertRaises(ValueError):
            NoneArena("CPU")
        with self.assertRaises(ValueError):
            runtime.RuntimeContext(device="CPU", device_arena=NoneArena("GPU0"))
        with self.assertRaises(ValueError):
            runtime.RuntimeContext(device="GPU0", device_arena=NoneArena("GPU1"))
        with self.assertRaises(ValueError):
            runtime.RuntimeContext().allocate_device_tensor(1, [1])
        context = runtime.RuntimeContext(device="GPU1", device_arena=NoneArena("GPU1"))
        self.assertEqual(context.device, "GPU1")
        with self.assertRaises(TypeError):
            context.allocate_device_tensor(1, [1])

    def test_held_size_adds_the_backend_cache(self):
        class PoolArena(NoneArena):
            def backend_cached_size(self):
                return 7

        class FailingArena(NoneArena):
            def backend_cached_size(self):
                raise RuntimeError("no pool")

        self.assertEqual(NoneArena("GPU0").held_size, 0)
        self.assertEqual(PoolArena("GPU0").held_size, 7)
        with self.assertRaises(RuntimeError):
            FailingArena("GPU0").backend_cached_size()
        # held_size never raises: a failing override is reported as unraisable.
        reported = []
        previous = sys.unraisablehook
        sys.unraisablehook = reported.append
        try:
            self.assertEqual(FailingArena("GPU0").held_size, 0)
        finally:
            sys.unraisablehook = previous
        self.assertEqual(len(reported), 1)
        self.assertIsInstance(reported[0].exc_value, RuntimeError)

    def test_from_dlpack_rejects_host_memory(self):
        with self.assertRaises(BufferError):
            backend_test.Tensor.from_dlpack(np.zeros(2, dtype=np.float32))
        with self.assertRaises(TypeError):
            backend_test.Tensor.from_dlpack([1.0])


class TorchArena(runtime.DeviceArena):
    def __init__(self, extra=0):
        super().__init__("GPU0")
        self.allocations = []
        self.extra = extra

    def allocate_block(self, nbytes):
        self.allocations.append(nbytes)
        return torch.empty(nbytes + self.extra, dtype=torch.uint8, device="cuda:0")

    def copy_block(self, destination, source, nbytes):
        destination[:nbytes].copy_(source[:nbytes])


@unittest.skipUnless(HAS_CUDA, "PyTorch with CUDA is required")
class TestDeviceTensorTorch(ExtTestCase):
    def setUp(self):
        self.device = torch.device("cuda", 0)

    def context(self, arena=None):
        return runtime.RuntimeContext(
            runtime.KernelContext(runtime.default_opset(18)),
            device="GPU0",
            device_arena=arena or TorchArena(),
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

    def test_export_rejects_unsafe_requests(self):
        x = torch.arange(4, dtype=torch.float32, device=self.device)
        tensor = backend_test.Tensor.from_dlpack(x)
        with self.assertRaises(BufferError):
            tensor.__dlpack__(copy=True)
        with self.assertRaises(BufferError):
            tensor.__dlpack__(stream=2)
        for stream in (None, 1):
            self.assertEqual(
                torch.from_dlpack(tensor.__dlpack__(stream=stream)).data_ptr(), x.data_ptr()
            )
        with self.assertRaises(BufferError):
            tensor.__dlpack__(stream=-1)
        tensor.shape = [1024]
        with self.assertRaises(ValueError):
            torch.from_dlpack(tensor)
        tensor.shape = [4]
        tensor.data_type = 11  # DOUBLE needs 32 bytes, the storage holds 16.
        with self.assertRaises(ValueError):
            torch.from_dlpack(tensor)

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
        arena = TorchArena()
        context = self.context(arena)
        x = torch.ones(4, device=self.device)
        context.set("x", backend_test.Tensor.from_dlpack(x))
        self.assertEqual(torch.from_dlpack(context.get("x")).data_ptr(), x.data_ptr())
        with self.assertRaises(ValueError):
            context.set("host", backend_test.Tensor())
        allocated = context.allocate_device_tensor(1, [3])
        self.assertEqual(arena.allocations, [12])
        self.assertEqual(allocated.device, "GPU0")
        with self.assertRaises(ValueError):
            context.allocate_device_tensor(1, [-1])

    def test_copies_stay_in_the_arena(self):
        arena = TorchArena()
        context = self.context(arena)
        x = torch.arange(3, dtype=torch.float32, device=self.device)
        with self.assertRaises(ValueError):
            context.put_sequence("s", [backend_test.Tensor.from_dlpack(x)])
        allocated = context.allocate_device_tensor(1, [3])
        torch.from_dlpack(allocated).copy_(x)
        context.put_sequence("s", [allocated])
        (copy,) = context.get_sequence("s")
        view = torch.from_dlpack(copy)
        self.assertEqual(view.device, self.device)
        self.assertNotEqual(view.data_ptr(), torch.from_dlpack(allocated).data_ptr())
        self.assertTrue(torch.equal(view, x))
        # One allocation for the tensor, one per copy: put_sequence and get_sequence.
        self.assertEqual(arena.allocations, [12, 12, 12])

    def test_copies_require_copy_block(self):
        class NoCopyArena(runtime.DeviceArena):
            def allocate_block(self, nbytes):
                return torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")

        context = self.context(NoCopyArena("GPU0"))
        allocated = context.allocate_device_tensor(1, [3])
        with self.assertRaises(ValueError):
            context.put_sequence("s", [allocated])

    def test_arena_reuses_blocks(self):
        arena = TorchArena(extra=4)
        context = self.context(arena)
        first = context.allocate_device_tensor(1, [3])
        pointer = torch.from_dlpack(first).data_ptr()
        del first
        gc.collect()
        self.assertEqual(arena.retained_count, 1)
        self.assertEqual(arena.retained_size, 16)
        second = context.allocate_device_tensor(1, [4])
        self.assertEqual(torch.from_dlpack(second).data_ptr(), pointer)
        self.assertEqual(arena.allocations, [12])
        self.assertEqual(arena.block_allocation_count, 1)
        self.assertEqual(arena.total_allocated_size, 16)
        del second
        gc.collect()
        self.assertEqual(arena.trim(), 16)
        self.assertEqual(arena.reserved_size, 0)

    def test_arena_retention_policies(self):
        arena = TorchArena()
        context = self.context(arena)
        unbounded = 2**64 - 1
        self.assertEqual(arena.retention_policy, "unbounded")
        self.assertEqual(context.device_arena_retention, ("unbounded", unbounded))
        context.set_device_arena_retention("fixed", 64)
        self.assertEqual(arena.retention_policy, "fixed")
        self.assertEqual(arena.retention_cap, 64)
        arena.set_retention_policy("run_peak")
        self.assertEqual(context.device_arena_retention, ("run_peak", unbounded))
        with self.assertRaises(ValueError):
            arena.set_retention_policy("auto")
        with self.assertRaises(ValueError):
            runtime.RuntimeContext().set_device_arena_retention("unbounded")

    def test_shrink_after_run_releases_free_blocks(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>'
            "agraph (float[N] x) => (float[N] y) { t = Neg(x) y = Neg(t) }"
        )
        arena = TorchArena()
        context = self.context(arena)

        def neg(node, rt):
            source = rt.get(str(node.input[0]))
            output = rt.allocate_device_tensor(source.data_type, source.shape)
            torch.neg(torch.from_dlpack(source), out=torch.from_dlpack(output))
            rt.put(str(node.output[0]), output)

        context.register_custom_kernel("", "Neg", neg)
        context.release_intermediates = True
        x = torch.linspace(-1, 1, 5, device=self.device)
        for policy, retained in (("unbounded", 20), ("shrink_after_run", 0)):
            with self.subTest(policy=policy):
                arena.set_retention_policy(policy)
                context.put("x", backend_test.Tensor.from_dlpack(x), "input")
                runtime.RuntimeSession(model).run(context)
                gc.collect()
                self.assertEqual(arena.retained_size, retained)
                self.assertTrue(torch.equal(torch.from_dlpack(context.get("y")), x))

    def test_arena_rejects_invalid_blocks(self):
        class SmallArena(TorchArena):
            def allocate_block(self, nbytes):
                return torch.empty(nbytes - 1, dtype=torch.uint8, device="cuda:0")

        with self.assertRaises(ValueError):
            self.context(SmallArena()).allocate_device_tensor(1, [3])
        with self.assertRaises(BufferError):
            self.context(HostArena()).allocate_device_tensor(1, [3])

    def test_session_keeps_outputs_in_vram(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>'
            "agraph (float[N] x) => (float[N] y) { t = Neg(x) y = Neg(t) }"
        )
        arena = TorchArena()
        context = self.context(arena)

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
        self.assertEqual(arena.allocations, [20, 20])
        context.put("x", backend_test.Tensor.from_dlpack(x), "input")
        runtime.RuntimeSession(model).run(context)
        self.assertEqual(arena.allocations, [20, 20, 20])
        y = torch.from_dlpack(context.get("y"))
        del context
        gc.collect()
        self.assertEqual(y.device, self.device)
        self.assertTrue(torch.equal(y, x))

    def test_example(self):
        namespace = runpy.run_path(EXAMPLE, run_name="__main__")
        self.assertEqual(namespace["launches"], 6)
        self.assertEqual(namespace["allocations"], [32769 * 4] * 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
