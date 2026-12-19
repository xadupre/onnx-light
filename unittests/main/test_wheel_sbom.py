import json
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile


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


class TestCheckWheelSbom(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        self.check_wheel = runpy.run_path(str(root / ".github/scripts/check_wheel_sbom.py"))[
            "check_wheel"
        ]
        self.validator_calls = []
        self.check_wheel.__globals__["subprocess"] = SimpleNamespace(run=self.validate_schema)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.wheel = Path(self.directory.name) / "example.whl"
        self.extracted_sbom = Path(self.directory.name) / "sbom.cdx.json"

    def validate_schema(self, command, *, check):
        self.validator_calls.append((command, check))

    def write_wheel(self, entries):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Duplicate name:", category=UserWarning)
            with ZipFile(self.wheel, "w") as archive:
                for path, content in entries:
                    archive.writestr(path, content)

    def entries(self, component=None):
        if component is None:
            component = {
                "name": "Example_Package",
                "version": "1.2+local",
                "purl": "pkg:pypi/example-package@1.2%2Blocal",
            }
        return [
            ("example.dist-info/METADATA", "Name: Example_Package\nVersion: 1.2+local\n"),
            (
                "example.dist-info/sboms/sbom.cdx.json",
                json.dumps({"metadata": {"component": component}}),
            ),
        ]

    def test_valid_identity_checks_schema(self):
        self.write_wheel(self.entries())
        self.check_wheel(self.wheel, self.extracted_sbom)
        schema = self.check_wheel.__globals__["SCHEMA"]
        self.assertEqual(
            self.validator_calls,
            [
                (
                    [
                        sys.executable,
                        "-m",
                        "check_jsonschema",
                        "--schemafile",
                        schema,
                        "--base-uri",
                        schema,
                        str(self.extracted_sbom),
                    ],
                    True,
                )
            ],
        )

    def test_missing_or_duplicate_entries(self):
        metadata, sbom = self.entries()
        cases = [
            ("missing metadata", [sbom], r"expected exactly one \.dist-info/METADATA"),
            (
                "duplicate metadata",
                [metadata, ("other.dist-info/METADATA", metadata[1]), sbom],
                r"expected exactly one \.dist-info/METADATA",
            ),
            (
                "missing sbom",
                [metadata],
                r"expected exactly one example\.dist-info/sboms/sbom\.cdx\.json",
            ),
            (
                "duplicate sbom",
                [metadata, sbom, sbom],
                r"expected exactly one example\.dist-info/sboms/sbom\.cdx\.json",
            ),
        ]
        for label, entries, message in cases:
            with self.subTest(case=label):
                self.write_wheel(entries)
                with self.assertRaisesRegex(ValueError, message):
                    self.check_wheel(self.wheel, self.extracted_sbom)
                self.assertEqual(self.validator_calls, [])

    def test_mismatched_identity(self):
        component = json.loads(self.entries()[1][1])["metadata"]["component"]
        for field in ("name", "version", "purl"):
            with self.subTest(field=field):
                changed = dict(component)
                changed[field] = "incorrect"
                self.write_wheel(self.entries(changed))
                with self.assertRaisesRegex(ValueError, "expected SBOM identity"):
                    self.check_wheel(self.wheel, self.extracted_sbom)

    def test_schema_failure_propagates(self):
        self.write_wheel(self.entries())
        error = subprocess.CalledProcessError(1, ["check_jsonschema"])

        def fail_schema(command, *, check):
            self.assertTrue(check)
            raise error

        self.check_wheel.__globals__["subprocess"] = SimpleNamespace(run=fail_schema)
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            self.check_wheel(self.wheel, self.extracted_sbom)
        self.assertIs(caught.exception, error)


if __name__ == "__main__":
    unittest.main()
