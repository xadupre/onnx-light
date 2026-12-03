import contextlib
import os
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from onnx_light.ext_test_case import ExtTestCase
import onnx_light.onnx as onnxl
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.onnx_lib.external_data_helper import (
    convert_model_to_external_data,
    load_external_data_for_model,
    uses_external_data,
)
from onnx_light.onnx.external_data_helper import (
    ExternalDataInfo,
    load_external_data_for_tensor,
    set_external_data,
)
from onnx_light.onnx.numpy_helper import to_array


def _make_model(values: np.ndarray) -> onnxl.ModelProto:
    init = oh.make_tensor(
        "W", onnxl.TensorProto.FLOAT, list(values.shape), values.tobytes(), raw=True
    )
    inp = oh.make_tensor_value_info("X", onnxl.TensorProto.FLOAT, list(values.shape))
    out = oh.make_tensor_value_info("Y", onnxl.TensorProto.FLOAT, list(values.shape))
    node = oh.make_node("Add", ["X", "W"], ["Y"])
    graph = oh.make_graph([node], "g", [inp], [out], [init])
    model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])
    return model


class TestExternalDataHelper(ExtTestCase):
    def test_to_array_requires_explicit_external_base_dir(self):
        values = np.array([3.0, 4.0], dtype=np.float32)
        tensor = onh.from_array(values)
        set_external_data(tensor, "data.bin")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "data.bin").write_bytes(bytes(tensor.raw_data))
            tensor.ClearField("raw_data")
            with contextlib.chdir(tmp):
                with self.assertRaisesRegex(ValueError, "explicit base_dir"):
                    onh.to_array(tensor)
                np.testing.assert_array_equal(onh.to_array(tensor, ""), values)

    def test_external_base_dir_propagates_through_nested_containers(self):
        values = np.array([3.0, 4.0], dtype=np.float32)
        tensor = onh.from_array(values)
        set_external_data(tensor, "data.bin")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "data.bin").write_bytes(bytes(tensor.raw_data))
            tensor.ClearField("raw_data")
            tensors = oh.make_sequence("tensors", onnxl.SequenceProto.TENSOR, [tensor])
            mapping = oh.make_map("map", onnxl.TensorProto.INT64, [7], tensors)
            optional = oh.make_optional("map", onnxl.OptionalProto.MAP, mapping)
            nested = oh.make_optional("nested", onnxl.OptionalProto.OPTIONAL, optional)

            with self.assertRaisesRegex(ValueError, "explicit base_dir"):
                onh.to_optional(nested)
            np.testing.assert_array_equal(onh.to_optional(nested, tmp)[7], values)

    @unittest.skipIf(os.name == "nt", "Symlinks require elevated privileges on Windows")
    def test_auto_load_linked_models(self):
        values = np.arange(64, dtype=np.float32)
        for link_kind in ("symlink", "link"):
            for external in (False, True):
                with (
                    self.subTest(link_kind=link_kind, external=external),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    model_dir = os.path.join(tmp, "model")
                    os.mkdir(model_dir)
                    model_path = os.path.join(model_dir, "linked.onnx")
                    onnxl.save_model(
                        _make_model(values),
                        model_path,
                        save_as_external_data=external,
                        location="weights.bin" if external else None,
                        size_threshold=0,
                    )
                    original = os.path.join(tmp, "original.onnx")
                    os.rename(model_path, original)
                    getattr(os, link_kind)(original, model_path)
                    for options in (
                        {},
                        {"num_threads": 1},
                        {"no_copy": True},
                        {"file_load_mode": "MMAP"},
                        {"num_threads": 2, "min_block_size": 0},
                    ):
                        for path in (model_path, os.path.relpath(model_path)):
                            with self.subTest(options=options, path=path):
                                loaded = onnxl.load(path, load_external_data=True, **options)
                                np.testing.assert_array_equal(
                                    to_array(loaded.graph.initializer[0]), values
                                )

    @unittest.skipIf(os.name == "nt", "Symlinks require elevated privileges on Windows")
    def test_auto_load_validates_model_selected_as_weights_source(self):
        for link_kind, message in (
            ("symlink", "symbolic link"),
            ("link", "multiple hard links"),
            ("rename", None),
        ):
            with self.subTest(link_kind=link_kind), tempfile.TemporaryDirectory() as tmp:
                model = _make_model(np.arange(4, dtype=np.float32))
                tensor = model.graph.initializer[0]
                tensor.raw_data = b""
                tensor.data_location = onnxl.TensorProto.EXTERNAL
                for key, value in (
                    ("location", "linked.onnx"),
                    ("offset", "0"),
                    ("length", "16"),
                ):
                    entry = tensor.external_data.add()
                    entry.key = key
                    entry.value = value
                original = os.path.join(tmp, "original.onnx")
                serialized = model.SerializeToString()
                with open(original, "wb") as f:
                    f.write(serialized)
                model_path = os.path.join(tmp, "linked.onnx")
                getattr(os, link_kind)(original, model_path)
                for options in (
                    {},
                    {"num_threads": 1},
                    {"no_copy": True},
                    {"file_load_mode": "MMAP"},
                    {"num_threads": 2, "min_block_size": 0},
                ):
                    with self.subTest(options=options):
                        if message:
                            with self.assertRaisesRegex(RuntimeError, message):
                                onnxl.load(model_path, load_external_data=True, **options)
                        else:
                            loaded = onnxl.load(model_path, load_external_data=True, **options)
                            self.assertEqual(
                                bytes(loaded.graph.initializer[0].raw_data), serialized[:16]
                            )

    @unittest.skipIf(os.name == "nt", "Symlinks require elevated privileges on Windows")
    def test_auto_load_rejects_unsafe_weights_sources(self):
        values = np.arange(64, dtype=np.float32)
        for source_kind, message in (
            ("symlink", "symbolic link"),
            ("link", "multiple hard links"),
            ("parent_symlink", "outside the model directory"),
        ):
            with self.subTest(source_kind=source_kind), tempfile.TemporaryDirectory() as tmp:
                model_dir = os.path.join(tmp, "model")
                outside_dir = os.path.join(tmp, "outside")
                os.mkdir(model_dir)
                os.mkdir(outside_dir)
                location = "sub/weights.bin" if source_kind == "parent_symlink" else "weights.bin"
                if source_kind == "parent_symlink":
                    os.mkdir(os.path.join(model_dir, "sub"))
                model_path = os.path.join(model_dir, "model.onnx")
                onnxl.save_model(
                    _make_model(values),
                    model_path,
                    save_as_external_data=True,
                    location=location,
                    size_threshold=0,
                )
                source = os.path.join(model_dir, location)
                outside = os.path.join(outside_dir, "weights.bin")
                os.rename(source, outside)
                if source_kind == "parent_symlink":
                    os.rmdir(os.path.dirname(source))
                    os.symlink(outside_dir, os.path.dirname(source))
                else:
                    getattr(os, source_kind)(outside, source)
                for explicit in (False, True):
                    for options in (
                        {},
                        {"num_threads": 1},
                        {"no_copy": True},
                        {"file_load_mode": "MMAP"},
                        {"num_threads": 2, "min_block_size": 0},
                    ):
                        with (
                            self.subTest(explicit=explicit, options=options),
                            self.assertRaisesRegex(RuntimeError, message),
                        ):
                            onnxl.load(
                                model_path,
                                load_external_data=True,
                                location=source if explicit else None,
                                **options,
                            )

    def test_to_array_does_not_mutate_external_tensor(self):
        values = np.arange(64, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            model_path = os.path.join(tmp, "model.onnx")
            onnxl.save_model(
                _make_model(values), model_path, save_as_external_data=True, size_threshold=0
            )
            model = onnxl.load(model_path, load_external_data=False)
            tensor = model.graph.initializer[0]
            self.assertEqual(tensor.data_location, onnxl.TensorProto.EXTERNAL)
            self.assertFalse(tensor.HasField("raw_data"))
            before = tensor.SerializeToString()

            for _ in range(2):
                np.testing.assert_array_equal(to_array(tensor, tmp), values)
                self.assertEqual(tensor.SerializeToString(), before)

            resaved_path = os.path.join(tmp, "resaved.onnx")
            onnxl.save_model(model, resaved_path)
            reloaded = onnxl.load(resaved_path, load_external_data=True)
            np.testing.assert_array_equal(to_array(reloaded.graph.initializer[0]), values)

    def test_external_tensor_read_and_load(self):
        for size in (0, 4):
            values = np.arange(size, dtype=np.float32)
            for length in (None, values.nbytes):
                for raw_data in (b"", b"stale"):
                    with (
                        self.subTest(size=size, length=length, raw_data=raw_data),
                        tempfile.TemporaryDirectory() as tmp,
                    ):
                        with open(os.path.join(tmp, "data.bin"), "wb") as f:
                            f.write(b"PAD" + values.tobytes())
                        tensor = onnxl.TensorProto()
                        tensor.name = "t"
                        tensor.data_type = onnxl.TensorProto.FLOAT
                        tensor.dims.extend([size])
                        tensor.data_location = onnxl.TensorProto.EXTERNAL
                        tensor.raw_data = raw_data
                        entries = [("location", "data.bin"), ("offset", "3")]
                        if length is not None:
                            entries.append(("length", str(length)))
                        for key, value in entries:
                            entry = tensor.external_data.add()
                            entry.key = key
                            entry.value = value
                        before = tensor.SerializeToString()

                        np.testing.assert_array_equal(to_array(tensor, tmp), values)
                        self.assertEqual(tensor.SerializeToString(), before)

                        load_external_data_for_tensor(tensor, tmp)
                        self.assertEqual(bytes(tensor.raw_data), values.tobytes())
                        self.assertEqual(tensor.data_location, onnxl.TensorProto.DEFAULT)
                        self.assertEqual(len(tensor.external_data), 0)
                        np.testing.assert_array_equal(to_array(tensor), values)

    def test_convert_and_load_round_trip(self):
        values = np.arange(64, dtype=np.float32)
        raw = values.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            # Write the raw weight bytes to an external file ourselves and
            # build a model whose initializer references those bytes.  This
            # mimics the state of a model after ``save_model`` has flushed
            # external data to disk.
            ext_name = "weights.bin"
            with open(os.path.join(tmp, ext_name), "wb") as f:
                f.write(raw)

            model = _make_model(values)
            convert_model_to_external_data(
                model, all_tensors_to_one_file=True, location=ext_name, size_threshold=0
            )
            init = model.graph.initializer[0]
            self.assertTrue(uses_external_data(init))
            self.assertTrue(init.has_external_data())
            self.assertEqual(init.data_location, onnxl.TensorProto.EXTERNAL)
            entries = {e.key: e.value for e in init.external_data}
            self.assertEqual(entries["location"], ext_name)

            # After convert, ``raw_data`` is still inline (matches onnx
            # behaviour: the bytes are written by ``save_model`` later).
            self.assertEqual(bytes(init.raw_data), raw)

            # Drop the inline raw_data to simulate ``save_model`` having
            # written it to disk and removed it from the proto.
            init.raw_data = b""
            self.assertFalse(init.raw_data)

            load_external_data_for_model(model, tmp)
            init2 = model.graph.initializer[0]
            self.assertFalse(uses_external_data(init2))
            self.assertEqual(init2.data_location, onnxl.TensorProto.DEFAULT)
            self.assertEqual(len(init2.external_data), 0)
            got = np.frombuffer(init2.raw_data, dtype=np.float32)
            np.testing.assert_array_equal(got, values)

    def test_convert_threshold_skips_small_tensors(self):
        values = np.arange(4, dtype=np.float32)  # 16 bytes
        model = _make_model(values)
        convert_model_to_external_data(model, size_threshold=1024)
        init = model.graph.initializer[0]
        self.assertFalse(uses_external_data(init))

    def test_convert_absolute_location_rejected(self):
        values = np.arange(64, dtype=np.float32)
        model = _make_model(values)
        with self.assertRaises(ValueError):
            convert_model_to_external_data(model, location="/tmp/forbidden.bin")

    def test_convert_existing_location_rejected(self):
        values = np.arange(64, dtype=np.float32)
        model = _make_model(values)
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with open("existing.bin", "wb") as f:
                    f.write(b"x")
                with self.assertRaises(FileExistsError):
                    convert_model_to_external_data(model, location="existing.bin")
            finally:
                os.chdir(cwd)

    def test_convert_per_tensor_file(self):
        values = np.arange(64, dtype=np.float32)
        model = _make_model(values)
        convert_model_to_external_data(model, all_tensors_to_one_file=False, size_threshold=0)
        init = model.graph.initializer[0]
        entries = {e.key: e.value for e in init.external_data}
        self.assertEqual(entries["location"], "W")

    def test_external_data_info_parses_location(self):
        """Tests that ExternalDataInfo parses the location field."""
        tensor = onnxl.TensorProto()
        tensor.name = "test_tensor"
        tensor.data_type = onnxl.TensorProto.FLOAT
        tensor.data_location = onnxl.TensorProto.EXTERNAL
        entry = tensor.external_data.add()
        entry.key = "location"
        entry.value = "weights.bin"

        info = ExternalDataInfo(tensor)
        self.assertEqual(info.location, "weights.bin")
        self.assertIsNone(info.offset)
        self.assertIsNone(info.length)

    def test_external_data_info_parses_offset_and_length(self):
        """Tests that ExternalDataInfo parses offset and length fields."""
        tensor = onnxl.TensorProto()
        tensor.name = "test_tensor"
        tensor.data_type = onnxl.TensorProto.FLOAT
        tensor.data_location = onnxl.TensorProto.EXTERNAL
        entry1 = tensor.external_data.add()
        entry1.key = "location"
        entry1.value = "data.bin"
        entry2 = tensor.external_data.add()
        entry2.key = "offset"
        entry2.value = "1024"
        entry3 = tensor.external_data.add()
        entry3.key = "length"
        entry3.value = "512"

        info = ExternalDataInfo(tensor)
        self.assertEqual(info.location, "data.bin")
        self.assertEqual(info.offset, 1024)
        self.assertEqual(info.length, 512)

    def test_external_data_info_empty_tensor(self):
        """Tests that ExternalDataInfo handles tensors with no external data."""
        tensor = onnxl.TensorProto()
        tensor.name = "inline_tensor"
        tensor.data_type = onnxl.TensorProto.FLOAT

        info = ExternalDataInfo(tensor)
        self.assertEqual(info.location, "")
        self.assertIsNone(info.offset)
        self.assertIsNone(info.length)

    def test_external_data_info_checksum_and_basepath(self):
        """Tests that ExternalDataInfo parses checksum and basepath fields."""
        tensor = onnxl.TensorProto()
        tensor.name = "t"
        tensor.data_type = onnxl.TensorProto.FLOAT
        tensor.data_location = onnxl.TensorProto.EXTERNAL
        for k, v in [("location", "data.bin"), ("checksum", "abc123"), ("basepath", "/some/dir")]:
            entry = tensor.external_data.add()
            entry.key = k
            entry.value = v

        info = ExternalDataInfo(tensor)
        self.assertEqual(info.location, "data.bin")
        self.assertEqual(info.checksum, "abc123")
        self.assertEqual(info.basepath, "/some/dir")

    # ------------------------------------------------------------------
    # Security tests: GHSA-3jf9-582g-jjmq (CVE-2026-34445)
    # ------------------------------------------------------------------

    def test_external_data_info_unknown_key_warns(self):
        """Unknown external data keys must trigger a warning and be ignored."""
        tensor = onnxl.TensorProto()
        tensor.name = "t"
        tensor.data_type = onnxl.TensorProto.FLOAT
        tensor.data_location = onnxl.TensorProto.EXTERNAL
        entry_loc = tensor.external_data.add()
        entry_loc.key = "location"
        entry_loc.value = "data.bin"
        entry_bad = tensor.external_data.add()
        entry_bad.key = "__class__"
        entry_bad.value = "malicious"

        with warnings.catch_warnings(record=True, action="always") as caught:
            info = ExternalDataInfo(tensor)

        self.assertEqual(info.location, "data.bin")
        self.assertIsNone(info.offset)
        self.assertEqual(len(caught), 1)
        self.assertIn("__class__", str(caught[0].message))

    def test_external_data_info_negative_offset_raises(self):
        """ExternalDataInfo must reject a negative offset."""
        tensor = onnxl.TensorProto()
        tensor.name = "t"
        tensor.data_type = onnxl.TensorProto.FLOAT
        tensor.data_location = onnxl.TensorProto.EXTERNAL
        for k, v in [("location", "data.bin"), ("offset", "-1")]:
            entry = tensor.external_data.add()
            entry.key = k
            entry.value = v

        with self.assertRaises(ValueError):
            ExternalDataInfo(tensor)

    def test_external_data_info_negative_length_raises(self):
        """ExternalDataInfo must reject a negative length."""
        tensor = onnxl.TensorProto()
        tensor.name = "t"
        tensor.data_type = onnxl.TensorProto.FLOAT
        tensor.data_location = onnxl.TensorProto.EXTERNAL
        for k, v in [("location", "data.bin"), ("length", "-5")]:
            entry = tensor.external_data.add()
            entry.key = k
            entry.value = v

        with self.assertRaises(ValueError):
            ExternalDataInfo(tensor)

    def test_load_external_data_offset_past_eof_raises(self):
        """_load_external_data_for_tensor must raise when offset > file size."""
        from onnx_light.onnx_proto._numpy_helper import _load_external_data_for_tensor

        values = np.arange(4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            ext_name = "data.bin"
            with open(os.path.join(tmp, ext_name), "wb") as f:
                f.write(values.tobytes())  # 16 bytes

            tensor = onnxl.TensorProto()
            tensor.name = "t"
            tensor.data_type = onnxl.TensorProto.FLOAT
            tensor.data_location = onnxl.TensorProto.EXTERNAL
            for k, v in [("location", ext_name), ("offset", "99999")]:
                entry = tensor.external_data.add()
                entry.key = k
                entry.value = v

            before = tensor.SerializeToString()
            for read in (to_array, _load_external_data_for_tensor):
                with self.assertRaises(ValueError):
                    read(tensor, tmp)
                self.assertEqual(tensor.SerializeToString(), before)

    def test_load_external_data_length_exceeds_available_raises(self):
        """_load_external_data_for_tensor must raise when length > available bytes."""
        from onnx_light.onnx_proto._numpy_helper import _load_external_data_for_tensor

        values = np.arange(4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            ext_name = "data.bin"
            with open(os.path.join(tmp, ext_name), "wb") as f:
                f.write(values.tobytes())  # 16 bytes

            tensor = onnxl.TensorProto()
            tensor.name = "t"
            tensor.data_type = onnxl.TensorProto.FLOAT
            tensor.data_location = onnxl.TensorProto.EXTERNAL
            for k, v in [("location", ext_name), ("offset", "0"), ("length", "99999")]:
                entry = tensor.external_data.add()
                entry.key = k
                entry.value = v

            with self.assertRaises(ValueError):
                _load_external_data_for_tensor(tensor, tmp)

    def test_load_external_data_negative_offset_raises(self):
        """_load_external_data_for_tensor must raise when offset is negative."""
        from onnx_light.onnx_proto._numpy_helper import _load_external_data_for_tensor

        values = np.arange(4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            ext_name = "data.bin"
            with open(os.path.join(tmp, ext_name), "wb") as f:
                f.write(values.tobytes())

            tensor = onnxl.TensorProto()
            tensor.name = "t"
            tensor.data_type = onnxl.TensorProto.FLOAT
            tensor.data_location = onnxl.TensorProto.EXTERNAL
            for k, v in [("location", ext_name), ("offset", "-1")]:
                entry = tensor.external_data.add()
                entry.key = k
                entry.value = v

            with self.assertRaises(ValueError):
                _load_external_data_for_tensor(tensor, tmp)

    def test_load_external_data_negative_length_raises(self):
        """_load_external_data_for_tensor must raise when length is negative."""
        from onnx_light.onnx_proto._numpy_helper import _load_external_data_for_tensor

        values = np.arange(4, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            ext_name = "data.bin"
            with open(os.path.join(tmp, ext_name), "wb") as f:
                f.write(values.tobytes())

            tensor = onnxl.TensorProto()
            tensor.name = "t"
            tensor.data_type = onnxl.TensorProto.FLOAT
            tensor.data_location = onnxl.TensorProto.EXTERNAL
            for k, v in [("location", ext_name), ("length", "-1")]:
                entry = tensor.external_data.add()
                entry.key = k
                entry.value = v

            with self.assertRaises(ValueError):
                _load_external_data_for_tensor(tensor, tmp)

    def test_load_external_data_valid_offset_and_length(self):
        """_load_external_data_for_tensor reads the correct slice when given offset/length."""
        from onnx_light.onnx_proto._numpy_helper import _load_external_data_for_tensor

        values = np.arange(8, dtype=np.float32)  # 32 bytes total
        with tempfile.TemporaryDirectory() as tmp:
            ext_name = "data.bin"
            with open(os.path.join(tmp, ext_name), "wb") as f:
                f.write(values.tobytes())

            # Read only elements [4:8] (16 bytes starting at byte offset 16)
            tensor = onnxl.TensorProto()
            tensor.name = "t"
            tensor.data_type = onnxl.TensorProto.FLOAT
            tensor.data_location = onnxl.TensorProto.EXTERNAL
            for k, v in [("location", ext_name), ("offset", "16"), ("length", "16")]:
                entry = tensor.external_data.add()
                entry.key = k
                entry.value = v

            _load_external_data_for_tensor(tensor, tmp)
            self.assertEqual(tensor.data_location, onnxl.TensorProto.DEFAULT)
            self.assertEqual(len(tensor.external_data), 0)
            got = np.frombuffer(tensor.raw_data, dtype=np.float32)
            np.testing.assert_array_equal(got, values[4:])


if __name__ == "__main__":
    unittest.main(verbosity=2)
