import unittest
from pathlib import Path


class TestVersionConverterAdapterFilenames(unittest.TestCase):
    def test_adapter_header_filenames_are_lowercase(self):
        root = Path(__file__).resolve().parents[2]
        adapters = root / "onnx_light" / "onnx_lib" / "version_converter" / "adapters"
        uppercase = sorted(
            path.name
            for path in adapters.iterdir()
            if path.suffix.lower() == ".h" and path.name != path.name.lower()
        )
        self.assertEqual([], uppercase, "Adapter header filenames must be lowercase.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
