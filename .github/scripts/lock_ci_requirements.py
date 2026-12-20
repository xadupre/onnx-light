"""Regenerates the hashed pip requirements used by GitHub Actions with uv."""

import argparse
from pathlib import Path
import re
import subprocess
import tomllib


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Install the free-threaded interpreter with uv python install 3.13t.",
    )
    parser.add_argument("--upgrade", action="store_true", help="Refresh all pinned versions.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    directory = Path(".github/requirements")
    (root / directory).mkdir(exist_ok=True)
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    build = project["build-system"]["requires"]
    build_by_name = {re.split(r"[^\w.-]", req, maxsplit=1)[0]: req for req in build}
    cmake = "cmake" + project["tool"]["scikit-build"]["cmake"]["version"]
    py312 = ["--python-version", "3.12", "--universal"]
    py313 = ["--python-version", "3.13", "--universal"]
    profiles = [
        ("cmake", [cmake], py312),
        ("ninja", ["ninja"], py312),
        ("build", [cmake, *build], py312),
        (
            "free-threaded",
            ["setuptools", build_by_name["nanobind"], build_by_name["numpy"]],
            ["--python", "3.13t", "--python-platform", "x86_64-manylinux_2_39"],
        ),
        ("dev", [cmake, *build], [*py313, "pyproject.toml", "--extra", "dev"]),
        ("coverage", ["gcovr"], [*py313, "--constraint", str(directory / "dev.txt")]),
        ("docs", [cmake, *build], [*py312, "pyproject.toml", "--extra", "docs"]),
        (
            "kernel-reports",
            [cmake, "nanobind==3.1.0", "numpy==2.5.3", "ml-dtypes==0.6.0", "pytest==9.1.1"],
            py313,
        ),
        ("style", ["black==26.5.1", "ruff==0.16.4"], py312),
        ("clang-format", ["clang-format==22.1.8"], py312),
        ("copilot-build", [build_by_name["nanobind"]], py313),
    ]
    for name, requirements, options in profiles:
        print(f"Locking {name}", flush=True)
        subprocess.run(
            [
                "uv",
                "--no-config",
                "--no-python-downloads",
                "pip",
                "compile",
                "-",
                *options,
                "--default-index",
                "https://pypi.org/simple",
                "--generate-hashes",
                "--only-binary",
                ":all:",
                "--no-annotate",
                "--no-emit-package",
                "onnx-light",
                "--custom-compile-command",
                "python .github/scripts/lock_ci_requirements.py",
                "--output-file",
                str(directory / f"{name}.txt"),
                *(["--upgrade"] if args.upgrade else []),
                "--quiet",
            ],
            cwd=root,
            input="\n".join(requirements) + "\n",
            text=True,
            check=True,
        )


if __name__ == "__main__":
    main()
