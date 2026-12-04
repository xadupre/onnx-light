# Copyright (c) ONNX Project Contributors
# Adapted from https://github.com/onnx/onnx/blob/main/onnx/test/utils_test.py
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import os
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx_light.onnx as onnxl
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.ext_test_case import ExtTestCase
from onnx_light.onnx_lib import checker, utils
from onnx_light.onnx_lib.external_data_helper import set_external_data


class TestUtilityFunctions(ExtTestCase):
    def test_extract_model(self) -> None:
        def create_tensor(name):
            return oh.make_tensor_value_info(name, onnxl.TensorProto.FLOAT, [1, 2])

        A0 = create_tensor("A0")
        A1 = create_tensor("A1")
        B0 = create_tensor("B0")
        B1 = create_tensor("B1")
        B2 = create_tensor("B2")
        C0 = create_tensor("C0")
        C1 = create_tensor("C1")
        D0 = create_tensor("D0")
        L0_0 = oh.make_node("Add", ["A0", "A1"], ["B0"])
        L0_1 = oh.make_node("Sub", ["A0", "A1"], ["B1"])
        L0_2 = oh.make_node("Mul", ["A0", "A1"], ["B2"])
        L1_0 = oh.make_node("Add", ["B0", "B1"], ["C0"])
        L1_1 = oh.make_node("Sub", ["B1", "B2"], ["C1"])
        L2_0 = oh.make_node("Mul", ["C0", "C1"], ["D0"])

        # onnx_light has no whole-model shape inference; supply value_info explicitly
        g0 = oh.make_graph(
            [L0_0, L0_1, L0_2, L1_0, L1_1, L2_0],
            "test",
            [A0, A1],
            [D0],
            value_info=[B0, B1, B2, C0, C1],
        )
        m0 = oh.make_model(g0, producer_name="test")
        tdir = tempfile.mkdtemp()
        p0 = os.path.join(tdir, "original.onnx")
        onnxl.save(m0, p0)

        p1 = os.path.join(tdir, "extracted.onnx")
        input_names = ["B0", "B1", "B2"]
        output_names = ["C0", "C1"]
        utils.extract_model(p0, p1, input_names, output_names)

        m1 = onnxl.load(p1)
        self.assertEqual(str(m1.producer_name), "onnx_light.utils.extract_model")
        self.assertEqual(m1.ir_version, m0.ir_version)
        self.assertEqual(len(m1.opset_import), len(m0.opset_import))
        self.assertEqual(len(m1.graph.node), 2)
        self.assertEqual(len(m1.graph.input), 3)
        self.assertEqual(len(m1.graph.output), 2)
        self.assertEqual(str(m1.graph.input[0].name), "B0")
        self.assertEqual(str(m1.graph.input[1].name), "B1")
        self.assertEqual(str(m1.graph.input[2].name), "B2")
        self.assertEqual(str(m1.graph.output[0].name), "C0")
        self.assertEqual(str(m1.graph.output[1].name), "C1")
        shutil.rmtree(tdir, ignore_errors=True)

    @staticmethod
    def _save_external_model(path: Path) -> np.ndarray:
        weights = np.array([2, 3], dtype=np.float32)
        graph = oh.make_graph(
            [oh.make_node("Add", ["X", "W"], ["Y"])],
            "external_weights",
            [
                oh.make_tensor_value_info(name, onnxl.TensorProto.FLOAT, [2])
                for name in ("X", "Unused")
            ],
            [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])],
            [onh.from_array(weights, "W")],
        )
        onnxl.save(
            oh.make_model(graph),
            path,
            save_as_external_data=True,
            location="weights.bin",
            size_threshold=0,
        )
        return weights

    def test_extract_model_resolves_weights_from_input_directory(self) -> None:
        for check_model in (False, True):
            for decoy in (False, True):
                with (
                    self.subTest(check_model=check_model, decoy=decoy),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    source_dir = Path(tmp) / "source"
                    target_dir = Path(tmp) / "target"
                    source_dir.mkdir()
                    target_dir.mkdir()
                    source = source_dir / "model.onnx"
                    target = target_dir / "model.onnx"
                    expected = self._save_external_model(source)
                    original = source.read_bytes()
                    sidecar = source_dir / "weights.bin"
                    decoy_path = target_dir / sidecar.name
                    if decoy:
                        decoy_bytes = np.full_like(expected, 99).tobytes()
                        decoy_path.write_bytes(decoy_bytes)

                    utils.extract_model(source, target, ["X"], ["Y"], check_model=check_model)

                    extracted = onnxl.load(target)
                    self.assertEqual(len(extracted.graph.input), 1)
                    weight = extracted.graph.initializer[0]
                    self.assertFalse(weight.has_external_data())
                    np.testing.assert_array_equal(onh.to_array(weight), expected)
                    self.assertEqual(source.read_bytes(), original)
                    self.assertEqual(sidecar.read_bytes(), expected.tobytes())
                    if decoy:
                        self.assertEqual(decoy_path.read_bytes(), decoy_bytes)
                    else:
                        self.assertFalse(decoy_path.exists())

    def test_extract_model_resolves_external_tensors_in_subgraphs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "source"
            target_dir = root / "target"
            source_dir.mkdir()
            target_dir.mkdir()
            source = source_dir / "model.onnx"
            target = target_dir / "model.onnx"
            expected = {
                "then_branch": np.array([2, 3], dtype=np.float32),
                "else_branch": np.array([5, 7], dtype=np.float32),
            }
            branches = {}
            for index, (name, values) in enumerate(expected.items()):
                weight = onh.from_array(values, "W")
                set_external_data(
                    weight, "weights.bin", offset=index * values.nbytes, length=values.nbytes
                )
                weight.ClearField("raw_data")
                branches[name] = oh.make_graph(
                    [
                        oh.make_node("Constant", [], ["W"], value=weight),
                        oh.make_node("Add", ["X", "W"], ["result"]),
                    ],
                    name,
                    [],
                    [oh.make_tensor_value_info("result", onnxl.TensorProto.FLOAT, [2])],
                )
            graph = oh.make_graph(
                [oh.make_node("If", ["cond"], ["Y"], **branches)],
                "nested",
                [
                    oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [2]),
                    oh.make_tensor_value_info("cond", onnxl.TensorProto.BOOL, []),
                ],
                [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [2])],
            )
            source.write_bytes(oh.make_model(graph).SerializeToString())
            (source_dir / "weights.bin").write_bytes(
                b"".join(values.tobytes() for values in expected.values())
            )
            (target_dir / "weights.bin").write_bytes(np.full(4, 99, dtype=np.float32).tobytes())

            utils.extract_model(source, target, ["X", "cond"], ["Y"])

            extracted = onnxl.load(target)
            for attr in extracted.graph.node[0].attribute:
                tensor = attr.g.node[0].attribute[0].t
                self.assertFalse(tensor.has_external_data())
                np.testing.assert_array_equal(onh.to_array(tensor), expected[str(attr.name)])

    def test_extract_model_accepts_missing_external_length(self) -> None:
        for check_model in (False, True):
            with self.subTest(check_model=check_model), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "model.onnx"
                target = root / "extracted.onnx"
                expected = self._save_external_model(source)
                model = onnxl.load(source)
                entries = model.graph.initializer[0].external_data
                entries.clear()
                entry = entries.add()
                entry.key = "location"
                entry.value = "weights.bin"
                source.write_bytes(model.SerializeToString())

                utils.extract_model(source, target, ["X"], ["Y"], check_model=check_model)

                tensor = onnxl.load(target).graph.initializer[0]
                np.testing.assert_array_equal(onh.to_array(tensor), expected)

    def test_extract_model_accepts_empty_external_tensor(self) -> None:
        for check_model in (False, True):
            with self.subTest(check_model=check_model), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "model.onnx"
                target = root / "extracted.onnx"
                tensor = onnxl.TensorProto()
                tensor.name = "W"
                tensor.data_type = onnxl.TensorProto.FLOAT
                tensor.dims.append(0)
                tensor.data_location = onnxl.TensorProto.EXTERNAL
                for key, value in (("location", "weights.bin"), ("offset", "0"), ("length", "0")):
                    entry = tensor.external_data.add()
                    entry.key = key
                    entry.value = value
                graph = oh.make_graph(
                    [oh.make_node("Add", ["X", "W"], ["Y"])],
                    "empty",
                    [oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, [0])],
                    [oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, [0])],
                    [tensor],
                )
                source.write_bytes(oh.make_model(graph).SerializeToString())
                (root / "weights.bin").write_bytes(b"")

                utils.extract_model(source, target, ["X"], ["Y"], check_model=check_model)

                extracted = onnxl.load(target).graph.initializer[0]
                np.testing.assert_array_equal(
                    onh.to_array(extracted), np.array([], dtype=np.float32)
                )

    def test_extract_model_rejects_input_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "model.onnx"
            expected = self._save_external_model(source)
            original = source.read_bytes()
            for kind in ("same", "dotdot", "symlink", "hardlink"):
                with self.subTest(kind=kind):
                    if kind == "same":
                        target = source
                    elif kind == "dotdot":
                        target = root / ".." / root.name / source.name
                    else:
                        target = root / f"{kind}.onnx"
                        try:
                            if kind == "symlink":
                                target.symlink_to(source)
                            else:
                                os.link(source, target)
                        except (NotImplementedError, OSError):
                            self.skipTest(f"{kind} unavailable")
                    for check_model in (False, True):
                        with self.subTest(check_model=check_model):
                            with self.assertRaisesRegex(
                                ValueError, "shall not refer to the input model"
                            ):
                                utils.extract_model(
                                    source, target, ["X"], ["Y"], check_model=check_model
                                )
                            self.assertTrue(source.samefile(target))
                            self.assertEqual(source.read_bytes(), original)
                            self.assertEqual(
                                (root / "weights.bin").read_bytes(), expected.tobytes()
                            )

    def test_extract_model_missing_source_weights_preserves_output(self) -> None:
        for check_model in (False, True):
            with self.subTest(check_model=check_model), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source_dir = root / "source"
                target_dir = root / "target"
                source_dir.mkdir()
                target_dir.mkdir()
                source = source_dir / "model.onnx"
                target = target_dir / "model.onnx"
                weights = self._save_external_model(source)
                original = source.read_bytes()
                (source_dir / "weights.bin").unlink()
                decoy = target_dir / "weights.bin"
                decoy_bytes = np.full_like(weights, 99).tobytes()
                decoy.write_bytes(decoy_bytes)
                target.write_bytes(b"previous output")

                with self.assertRaises((RuntimeError, checker.ValidationError)):
                    utils.extract_model(source, target, ["X"], ["Y"], check_model=check_model)

                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(target.read_bytes(), b"previous output")
                self.assertEqual(decoy.read_bytes(), decoy_bytes)

    def test_extract_model_checks_original_external_tensor_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "model.onnx"
            target = root / "extracted.onnx"
            self._save_external_model(source)
            model = onnxl.load(source)
            model.graph.initializer[0].raw_data = np.array([9, 9], dtype=np.float32).tobytes()
            source.write_bytes(model.SerializeToString())
            target.write_bytes(b"previous output")

            with self.assertRaisesRegex(checker.ValidationError, "stored externally"):
                utils.extract_model(source, target, ["X"], ["Y"])

            self.assertEqual(target.read_bytes(), b"previous output")

    def test_extract_model_checks_every_original_external_location(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "model.onnx"
            target = root / "extracted.onnx"
            weights = self._save_external_model(source)
            model = onnxl.load(source)
            entries = model.graph.initializer[0].external_data
            entries.clear()
            for key, value in (
                ("location", "../outside.bin"),
                ("location", "weights.bin"),
                ("length", str(weights.nbytes)),
            ):
                entry = entries.add()
                entry.key = key
                entry.value = value
            source.write_bytes(model.SerializeToString())
            target.write_bytes(b"previous output")

            with self.assertRaises(checker.ValidationError):
                utils.extract_model(source, target, ["X"], ["Y"])

            self.assertEqual(target.read_bytes(), b"previous output")

    def test_extract_model_rejects_invalid_external_ranges(self) -> None:
        for key, value in (
            ("offset", "-1"),
            ("length", "-1"),
            ("offset", "9"),
            ("length", "99999"),
        ):
            for check_model in (False, True):
                with (
                    self.subTest(key=key, value=value, check_model=check_model),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    source = root / "model.onnx"
                    target = root / "extracted.onnx"
                    weights = self._save_external_model(source)
                    model = onnxl.load(source)
                    entries = model.graph.initializer[0].external_data
                    entry = next((entry for entry in entries if entry.key == key), None)
                    if entry is None:
                        entry = entries.add()
                        entry.key = key
                    entry.value = value
                    if key == "offset" and value == "9":
                        next(entry for entry in entries if entry.key == "length").value = "0"
                    source.write_bytes(model.SerializeToString())
                    original = source.read_bytes()
                    target.write_bytes(b"previous output")

                    with self.assertRaisesRegex(
                        (RuntimeError, checker.ValidationError),
                        "non-negative|exceeds|past end|too small",
                    ):
                        utils.extract_model(source, target, ["X"], ["Y"], check_model=check_model)

                    self.assertEqual(source.read_bytes(), original)
                    self.assertEqual((root / "weights.bin").read_bytes(), weights.tobytes())
                    self.assertEqual(target.read_bytes(), b"previous output")

    def test_extract_model_rejects_unsafe_external_locations(self) -> None:
        for kind in ("traversal", "symlink", "hardlink"):
            for check_model in (False, True):
                with (
                    self.subTest(kind=kind, check_model=check_model),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    source_dir = root / "source"
                    source_dir.mkdir()
                    source = source_dir / "model.onnx"
                    target = root / "extracted.onnx"
                    self._save_external_model(source)
                    outside = root / "outside.bin"
                    outside.write_bytes(b"sentinel")
                    weight_path = source_dir / "weights.bin"
                    if kind == "traversal":
                        model = onnxl.load(source)
                        location = next(
                            entry
                            for entry in model.graph.initializer[0].external_data
                            if entry.key == "location"
                        )
                        location.value = "../outside.bin"
                        source.write_bytes(model.SerializeToString())
                    else:
                        weight_path.unlink()
                        try:
                            if kind == "symlink":
                                weight_path.symlink_to(outside)
                            else:
                                os.link(outside, weight_path)
                        except (NotImplementedError, OSError):
                            self.skipTest(f"{kind} unavailable")
                    original = source.read_bytes()
                    target.write_bytes(b"previous output")

                    with self.assertRaises((RuntimeError, checker.ValidationError)):
                        utils.extract_model(source, target, ["X"], ["Y"], check_model=check_model)

                    self.assertEqual(source.read_bytes(), original)
                    self.assertEqual(outside.read_bytes(), b"sentinel")
                    self.assertEqual(target.read_bytes(), b"previous output")

    def test_extract_model_failure_preserves_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            target = Path(tmp) / "extracted.onnx"
            self._save_external_model(source)
            target.write_bytes(b"previous output")
            with self.assertRaisesRegex(ValueError, "not found"):
                utils.extract_model(source, target, ["X"], ["missing"])
            self.assertEqual(target.read_bytes(), b"previous output")
            # The original graph is valid, but the extraction omits the Add node's input X.
            with self.assertRaises(checker.ValidationError):
                utils.extract_model(source, target, ["Unused"], ["Y"])
            self.assertEqual(target.read_bytes(), b"previous output")
            with self.assertRaises(NotImplementedError):
                utils.extract_model(source, target, ["X"], ["Y"], infer_shapes=True)
            self.assertEqual(target.read_bytes(), b"previous output")

    def test_tar_members_filter_rejects_sibling_prefix_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tdir:
            base = os.path.join(tdir, "model")
            os.mkdir(base)
            tar_path = os.path.join(tdir, "payload.tar")

            with tarfile.open(tar_path, "w") as tar:
                payload = b"outside extraction root"
                info = tarfile.TarInfo("../model_evil/pwned.txt")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))

            with (
                tarfile.open(tar_path) as tar,
                self.assertRaisesRegex(RuntimeError, "directory traversal"),
            ):
                utils._tar_members_filter(tar, base)

    def test_extract_model_safe_raises_on_directory_traversal(self) -> None:
        """Tests that safe extraction rejects directory-traversal members."""
        with tempfile.TemporaryDirectory() as tdir:
            base = os.path.join(tdir, "model")
            os.mkdir(base)
            tar_path = os.path.join(tdir, "payload.tar")

            with tarfile.open(tar_path, "w") as tar:
                payload = b"outside extraction root"
                info = tarfile.TarInfo("../model_evil/pwned.txt")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))

            with self.assertRaisesRegex(RuntimeError, "directory traversal"):
                utils._extract_model_safe(tar_path, base)

    def test_extract_model_safe_raises_on_symlink(self) -> None:
        """Tests that safe extraction rejects symbolic-link members."""
        with tempfile.TemporaryDirectory() as tdir:
            base = os.path.join(tdir, "model")
            os.mkdir(base)
            tar_path = os.path.join(tdir, "payload.tar")

            with tarfile.open(tar_path, "w") as tar:
                info = tarfile.TarInfo("linked.txt")
                info.type = tarfile.SYMTYPE
                info.linkname = "../outside.txt"
                tar.addfile(info)

            with self.assertRaisesRegex(RuntimeError, "symbolic links"):
                utils._extract_model_safe(tar_path, base)

    def test_onnx_light_has_no_hub_module(self) -> None:
        """Verifies that onnx_light.onnx does not expose a hub attribute.

        GHSA-hqmj-h5c6-369m: the upstream onnx.hub.load() feature was found to
        silently bypass trust warnings when called with silent=True, and its
        SHA-256 integrity check was ineffective because the manifest lived in
        the same attacker-controlled repository.  The upstream fix was to remove
        the feature entirely.  onnx-light never implemented hub, so this test
        guards against accidentally introducing it in the future.
        """
        self.assertFalse(
            hasattr(onnxl, "hub"),
            "onnx_light.onnx must not expose a 'hub' attribute (see GHSA-hqmj-h5c6-369m).",
        )


if __name__ == "__main__":
    unittest.main()
