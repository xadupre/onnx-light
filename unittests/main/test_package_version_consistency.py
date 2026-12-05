import email
import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import onnx_light


class TestPackageVersionConsistency(unittest.TestCase):
    """Checks that package versions derive from the shared version header."""

    root = Path(__file__).resolve().parents[2]

    def _run(self, command, cwd=None, env=None):
        """Runs a command and reports its output on failure."""
        result = subprocess.run(
            command, cwd=cwd, env=env, capture_output=True, text=True, check=False
        )
        self.assertEqual(result.returncode, 0, f"{result.stdout}\n{result.stderr}")
        return result.stdout

    def test_documentation_homepage_displays_release(self):
        """Checks that the homepage displays the release from the package version."""
        homepage = (self.root / "docs" / "index.rst").read_text(encoding="utf-8")
        config = (self.root / "docs" / "conf.py").read_text(encoding="utf-8")

        self.assertIn("\nVersion: |release|\n", homepage)
        self.assertRegex(config, r"(?m)^release\s*=\s*onnx_light\.__version__\s*$")

    def test_latest_changelog_version_matches_package(self):
        """Checks that the latest changelog entry matches the package version."""
        changelog = (self.root / "CHANGELOGS.md").read_text(encoding="utf-8")
        versions = re.findall(r"^## \[([0-9][0-9.]*)\]", changelog, re.MULTILINE)
        self.assertTrue(versions, "No release headings found in CHANGELOGS.md")
        self.assertEqual(versions[0], onnx_light.__version__)

    def test_source_and_installed_package_read_version_header(self):
        """Checks source and installed layouts, including invalid version definitions."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            for installed in (False, True):
                with self.subTest(installed=installed):
                    root = Path(temporary_directory) / str(installed)
                    package = root / "onnx_light"
                    package.mkdir(parents=True)
                    shutil.copyfile(
                        self.root / "onnx_light" / "_version.py", package / "_version.py"
                    )
                    header = (
                        package / "_version.h"
                        if installed
                        else root / "onnx_proto" / "cmake" / "onnx_light_version.h"
                    )
                    header.parent.mkdir(parents=True, exist_ok=True)
                    if not installed:
                        (root / "CMakeLists.txt").write_text("", encoding="utf-8")
                    header.write_text(
                        '#pragma once\n#define ONNX_LIGHT_VERSION "12.34.56"\n', encoding="utf-8"
                    )
                    command = [
                        sys.executable,
                        "-c",
                        "import runpy, sys; print(runpy.run_path(sys.argv[1])['__version__'])",
                        str(package / "_version.py"),
                    ]
                    self.assertEqual(self._run(command, cwd=root).strip(), "12.34.56")

                    header.write_text('#define ONNX_LIGHT_VERSION "invalid"\n', encoding="utf-8")
                    result = subprocess.run(
                        command, cwd=root, capture_output=True, text=True, check=False
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Invalid ONNX_LIGHT_VERSION", result.stderr)

    def test_inplace_header_does_not_override_source_version(self):
        """Checks Python uses the source header after an inplace build."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            package = root / "onnx_light"
            package.mkdir()
            shutil.copyfile(self.root / "onnx_light" / "_version.py", package / "_version.py")
            (root / "CMakeLists.txt").write_text("", encoding="utf-8")
            header = root / "onnx_proto" / "cmake" / "onnx_light_version.h"
            header.parent.mkdir(parents=True)
            (package / "_version.h").write_text(
                '#define ONNX_LIGHT_VERSION "1.2.3"\n', encoding="utf-8"
            )
            for version in ("1.2.3", "4.5.6"):
                header.write_text(f'#define ONNX_LIGHT_VERSION "{version}"\n', encoding="utf-8")
                output = self._run(
                    [
                        sys.executable,
                        "-c",
                        "import runpy, sys; print(runpy.run_path(sys.argv[1])['__version__'])",
                        str(package / "_version.py"),
                    ],
                    cwd=root,
                )
                self.assertEqual(output.strip(), version)

            header.unlink()
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import runpy, sys; runpy.run_path(sys.argv[1])",
                    str(package / "_version.py"),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("onnx_light_version.h", result.stderr)

    def test_installed_package_ignores_neighboring_proto(self):
        """Checks an installed package uses its own header, not a neighboring proto tree."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            package = root / "onnx_light"
            package.mkdir()
            shutil.copyfile(self.root / "onnx_light" / "_version.py", package / "_version.py")
            (package / "_version.h").write_text(
                '#define ONNX_LIGHT_VERSION "1.2.3"\n', encoding="utf-8"
            )
            header = root / "onnx_proto" / "cmake" / "onnx_light_version.h"
            header.parent.mkdir(parents=True)
            header.write_text('#define ONNX_LIGHT_VERSION "4.5.6"\n', encoding="utf-8")
            output = self._run(
                [
                    sys.executable,
                    "-c",
                    "import runpy, sys; print(runpy.run_path(sys.argv[1])['__version__'])",
                    str(package / "_version.py"),
                ],
                cwd=root,
            )
            self.assertEqual(output.strip(), "1.2.3")

    def test_setup_py_reports_package_version(self):
        """Checks the legacy setup command uses the same version as the package."""
        if importlib.util.find_spec("setuptools") is None:
            self.skipTest("setuptools is unavailable")
        output = self._run([sys.executable, "setup.py", "--version"], cwd=self.root)
        self.assertEqual(output.strip().splitlines()[-1], onnx_light.__version__)

    def test_build_backend_reports_package_version(self):
        """Checks PEP 517 metadata uses the shared version."""
        if importlib.util.find_spec("scikit_build_core") is None:
            self.skipTest("scikit-build-core is unavailable")
        with tempfile.TemporaryDirectory() as temporary_directory:
            script = (
                "import sys; from scikit_build_core.build import "
                "prepare_metadata_for_build_wheel; "
                "prepare_metadata_for_build_wheel(sys.argv[1])"
            )
            self._run([sys.executable, "-c", script, temporary_directory], cwd=self.root)
            metadata_files = list(Path(temporary_directory).glob("*.dist-info/METADATA"))
            self.assertEqual(len(metadata_files), 1)
            metadata = email.message_from_string(metadata_files[0].read_text(encoding="utf-8"))
            self.assertEqual(metadata["Version"], onnx_light.__version__)

    def test_build_backend_version_provider_reads_shared_header(self):
        """Checks PEP 517 dynamic version metadata is configured from the shared header."""
        import tomllib

        project = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn("version", project["project"]["dynamic"])
        provider = project["tool"]["scikit-build"]["metadata"]["version"]
        self.assertEqual(provider["provider"], "scikit_build_core.metadata.regex")
        header_path = self.root / provider["input"]
        self.assertEqual(header_path, self.root / "onnx_proto/cmake/onnx_light_version.h")
        match = re.search(
            provider["regex"], header_path.read_text(encoding="utf-8"), flags=re.MULTILINE
        )
        self.assertIsNotNone(match)
        self.assertEqual(match.group("value"), onnx_light.__version__)

    def test_cmake_package_versions_and_standalone_proto(self):
        """Checks full and independent proto CMake package versions."""
        cmake = shutil.which("cmake")
        if cmake is None:
            self.skipTest("cmake is unavailable")

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary = Path(temporary_directory)
            full_build = temporary / "full-build"
            self._run(
                [
                    cmake,
                    "-S",
                    str(self.root),
                    "-B",
                    str(full_build),
                    "-DONNX_LIGHT_BUILD_PYTHON=OFF",
                    "-DONNX_LIGHT_BUILD_TESTS=OFF",
                    "-DONNX_LIGHT_BUILD_KERNELS=OFF",
                    "-DONNX_LIGHT_INSTALL=ON",
                ]
            )
            standalone = temporary / "standalone"
            shutil.copytree(self.root / "onnx_proto", standalone / "onnx_proto")
            shutil.copytree(self.root / "onnx_threads", standalone / "onnx_threads")
            proto_build = temporary / "proto-build"
            self._run([cmake, "-S", str(standalone / "onnx_proto"), "-B", str(proto_build)])

            for path in (
                full_build / "onnx_lightConfigVersion.cmake",
                full_build / "onnxConfigVersion.cmake",
                full_build / "onnx_proto" / "onnx_protoConfigVersion.cmake",
                proto_build / "onnx_protoConfigVersion.cmake",
            ):
                with self.subTest(path=path):
                    content = path.read_text(encoding="utf-8")
                    match = re.search(r'set\(PACKAGE_VERSION "([^"]+)"\)', content)
                    self.assertIsNotNone(match)
                    self.assertEqual(match.group(1), onnx_light.__version__)

    def test_changing_header_reconfigures_cmake_and_cpp_version(self):
        """Checks a version-only edit updates CMake and the native version function."""
        cmake = shutil.which("cmake")
        ctest = shutil.which("ctest")
        if cmake is None or ctest is None:
            self.skipTest("cmake or ctest is unavailable")

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            cmake_dir = root / "onnx_proto" / "cmake"
            cmake_dir.mkdir(parents=True)
            shutil.copyfile(
                self.root / "onnx_proto" / "cmake" / "onnx_light_version.cmake",
                cmake_dir / "onnx_light_version.cmake",
            )
            header = cmake_dir / "onnx_light_version.h"
            header.write_text(
                '#pragma once\n#define ONNX_LIGHT_VERSION "1.2.3"\n', encoding="utf-8"
            )
            (root / "onnx_light").mkdir()
            shutil.copyfile(
                self.root / "onnx_light" / "_version.cc", root / "onnx_light" / "_version.cc"
            )
            (root / "main.cc").write_text(
                "#include <iostream>\n#include <string>\n"
                "namespace onnx_light { const std::string &version(); }\n"
                "int main(int argc, char **argv) {\n"
                "  if (argc != 2) return 1;\n"
                "  const auto &actual = onnx_light::version();\n"
                "  if (actual == argv[1]) return 0;\n"
                '  std::cerr << "Expected " << argv[1] << ", got " << actual << "\\n";\n'
                "  return 1;\n"
                "}\n",
                encoding="utf-8",
            )
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 4.0)\n"
                'include("${CMAKE_CURRENT_SOURCE_DIR}/onnx_proto/cmake/onnx_light_version.cmake")\n'
                "project(VersionTest VERSION ${ONNX_LIGHT_VERSION} LANGUAGES CXX)\n"
                'file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/version.txt" "${PROJECT_VERSION}")\n'
                "add_executable(version_check main.cc onnx_light/_version.cc)\n"
                "enable_testing()\n"
                'add_test(NAME version_check COMMAND version_check "${PROJECT_VERSION}")\n',
                encoding="utf-8",
            )
            build = root / "build"
            self._run([cmake, "-S", str(root), "-B", str(build)])
            for version in ("1.2.3", "9.8.7"):
                if version != "1.2.3":
                    # Leave a gap for build tools with coarse timestamp resolution without
                    # giving the header a future mtime (which can cause clock-skew warnings).
                    time.sleep(2)
                    header.write_text(
                        f'#pragma once\n#define ONNX_LIGHT_VERSION "{version}"\n',
                        encoding="utf-8",
                    )
                self._run([cmake, "--build", str(build), "--config", "Release"])
                self.assertEqual((build / "version.txt").read_text(encoding="utf-8"), version)
                self._run(
                    [ctest, "--test-dir", str(build), "-C", "Release", "--output-on-failure"]
                )

            header.write_text('#define ONNX_LIGHT_VERSION "invalid"\n', encoding="utf-8")
            result = subprocess.run(
                [cmake, "-S", str(root), "-B", str(build)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Invalid ONNX_LIGHT_VERSION", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
