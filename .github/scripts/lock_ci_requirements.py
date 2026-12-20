"""Regenerates the hashed pip requirements for jobs outside the Pixi matrix."""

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
    profiles = [
        ("cmake", [cmake], ["--python-version", "3.12", "--universal"]),
        (
            "free-threaded",
            ["setuptools", build_by_name["nanobind"], build_by_name["numpy"]],
            ["--python", "3.13t", "--python-platform", "x86_64-manylinux_2_39"],
        ),
        (
            "kernel-reports",
            [cmake, "nanobind==3.1.0", "numpy==2.5.3", "ml-dtypes==0.6.0", "pytest==9.1.1"],
            ["--python-version", "3.13", "--universal"],
        ),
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
