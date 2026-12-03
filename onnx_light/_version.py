"""Reads the package version from the shared native version header."""

import re
from pathlib import Path


def _read_version() -> str:
    """Returns the version from the installed or source-tree header."""
    package = Path(__file__).resolve().parent
    root = package.parent
    if (root / "CMakeLists.txt").is_file() and (root / "onnx_proto").is_dir():
        header = root / "onnx_proto" / "cmake" / "onnx_light_version.h"
    else:
        header = package / "_version.h"

    definitions = [
        line
        for line in header.read_text(encoding="utf-8").splitlines()
        if line.startswith("#define ONNX_LIGHT_VERSION ")
    ]
    if len(definitions) != 1:
        raise ValueError(f"Expected one ONNX_LIGHT_VERSION definition in {header}.")
    match = re.fullmatch(
        r'#define ONNX_LIGHT_VERSION "([0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?)"', definitions[0]
    )
    if match is None:
        raise ValueError(f"Invalid ONNX_LIGHT_VERSION definition in {header}.")
    return match.group(1)


__version__ = _read_version()
