"""Validates the CycloneDX SBOM embedded in each wheel in a directory."""

import json
import re
import subprocess
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import ZipFile

SCHEMA = (
    "https://raw.githubusercontent.com/CycloneDX/specification/1.7/schema/bom-1.7.schema.json"
)


def check_wheel(wheel: Path, extracted_sbom: Path) -> None:
    """Checks the embedded SBOM schema and compares its identity with METADATA."""
    with ZipFile(wheel) as archive:
        files = archive.namelist()
        metadata_files = [
            path for path in files if re.fullmatch(r"[^/]+\.dist-info/METADATA", path)
        ]
        if len(metadata_files) != 1:
            raise ValueError(f"{wheel.name}: expected exactly one .dist-info/METADATA")
        metadata_path = metadata_files[0]
        sbom_path = f"{metadata_path.rsplit('/', 1)[0]}/sboms/sbom.cdx.json"
        if files.count(sbom_path) != 1:
            raise ValueError(f"{wheel.name}: expected exactly one {sbom_path}")
        metadata = BytesParser(policy=policy.default).parsebytes(archive.read(metadata_path))
        extracted_sbom.write_bytes(archive.read(sbom_path))

    print(f"Checking {wheel.name}", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "check_jsonschema",
            "--schemafile",
            SCHEMA,
            "--base-uri",
            SCHEMA,
            str(extracted_sbom),
        ],
        check=True,
    )
    name, version = metadata["Name"], metadata["Version"]
    if not name or not version:
        raise ValueError(f"{wheel.name}: METADATA lacks Name or Version")
    pypi_name = re.sub(r"[-_.]+", "-", name).lower()
    component = json.loads(extracted_sbom.read_text(encoding="utf-8"))["metadata"]["component"]
    expected = name, version, f"pkg:pypi/{pypi_name}@{quote(version, safe='')}"
    actual = component["name"], component.get("version"), component.get("purl")
    if actual != expected:
        raise ValueError(f"{wheel.name}: expected SBOM identity {expected!r}, got {actual!r}")


if __name__ == "__main__":
    wheels = sorted(Path(sys.argv[1]).glob("*.whl"))
    if not wheels:
        sys.exit(f"No wheels found in {sys.argv[1]}")
    with TemporaryDirectory() as directory:
        for path in wheels:
            check_wheel(path, Path(directory) / "sbom.cdx.json")
