import json
import runpy
import shutil
import tempfile
import unittest
from pathlib import Path


class TestWheelSbom(unittest.TestCase):
    def test_wheel_identity_preserves_inventory(self):
        root = Path(__file__).resolve().parents[2]
        write_wheel_sbom = runpy.run_path(str(root / "cmake" / "wheel_sbom.py"))[
            "write_wheel_sbom"
        ]
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "pyproject.toml").write_text(
                '[project]\nname = "Example_Package"\n', encoding="utf-8"
            )
            template = project / "sbom.cdx.json"
            shutil.copyfile(root / template.name, template)
            original = template.read_text(encoding="utf-8")
            output = project / "wheel.cdx.json"

            write_wheel_sbom(project, "1.02.3.4+local", output)

            expected = json.loads(original)
            expected["metadata"]["component"].update(
                name="Example_Package",
                version="1.2.3.4+local",
                purl="pkg:pypi/example-package@1.2.3.4%2Blocal",
            )
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), expected)
            self.assertEqual(template.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
