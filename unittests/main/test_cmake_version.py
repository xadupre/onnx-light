import re
import tomllib
import unittest
from pathlib import Path


class TestCMakeVersion(unittest.TestCase):
    root = Path(__file__).resolve().parents[2]

    def assert_cmake_4_in_lock(self, lock):
        requirements = (self.root / ".github/requirements" / lock).read_text(encoding="utf-8")
        version = re.search(r"^cmake==(\d+)\.", requirements, flags=re.MULTILINE)
        self.assertIsNotNone(version)
        self.assertGreaterEqual(int(version[1]), 4)

    def test_build_entry_points_require_cmake_4(self):
        paths = [
            self.root / "CMakeLists.txt",
            *sorted((self.root / "examples").glob("*/CMakeLists.txt")),
            self.root / "onnx_proto/CMakeLists.txt",
            self.root / "onnx_proto/tests/consumer/CMakeLists.txt",
            self.root / "onnx_threads/CMakeLists.txt",
            self.root / "onnx_threads/tests/consumer/CMakeLists.txt",
            self.root / "examples/load_onnx_time/build.sh",
        ]
        for path in paths:
            with self.subTest(path=path):
                content = path.read_text(encoding="utf-8")
                self.assertIn("cmake_minimum_required(VERSION 4.0)", content)

    def test_packaging_requires_cmake_4(self):
        project = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(project["tool"]["scikit-build"]["cmake"]["version"], ">=4.0")
        self.assertIn("cmake>=4.0", project["project"]["optional-dependencies"]["dev"])
        pixi = tomllib.loads((self.root / "pixi.toml").read_text(encoding="utf-8"))
        self.assertEqual(pixi["dependencies"]["cmake"], ">=4.0")
        self.assertEqual(pixi["feature"]["ci-cmake"]["dependencies"]["cmake"], ">=4.0")

    def test_ci_only_builds_with_cmake_4_or_newer(self):
        workflows = self.root / ".github/workflows"
        core = (workflows / "ci_core.yml").read_text(encoding="utf-8")
        matrix = re.search(r"cmake: \[([^\]]+)\]", core)
        self.assertIsNotNone(matrix)
        versions = re.findall(r'"(\d+)\.\d+\.\d+"', matrix[1])
        self.assertTrue(versions)
        self.assertTrue(all(int(major) >= 4 for major in versions))
        for name, environment in (("ci_core.yml", "ci-cmake"), ("clang_tidy.yml", "ci-build")):
            with self.subTest(workflow=name):
                self.assertIn(
                    f"environment: {environment}", (workflows / name).read_text(encoding="utf-8")
                )
        for name, lock in (
            ("build_release_cpp.yml", "cmake.txt"),
            ("kernel_reports.yml", "kernel-reports.txt"),
        ):
            with self.subTest(workflow=name):
                self.assertIn(
                    f"-r .github/requirements/{lock}",
                    (workflows / name).read_text(encoding="utf-8"),
                )
                self.assert_cmake_4_in_lock(lock)
        self.assertIn('"cmake>=4.0"', (workflows / "cq_fuzz.yml").read_text(encoding="utf-8"))

    def test_ci_installs_persistent_cmake_before_package_builds(self):
        workflows = self.root / ".github/workflows"
        action = (workflows.parent / "actions/setup-ci-pixi/action.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("locked: true", action)
        self.assertIn("activate-environment: true", action)
        for name, environment, expected_builds in (
            ("ci_core.yml", "ci-dev", 5),
            ("ci_onnx.yml", "ci-dev", 1),
            ("ci_onnxruntime.yml", "ci-dev", 1),
            ("coverage.yml", "ci-coverage", 1),
            ("cq_asan_ubsan.yml", "ci-dev", 1),
            ("cq_hardening.yml", "ci-dev", 1),
            ("docs.yml", "ci-docs", 1),
        ):
            content = (workflows / name).read_text(encoding="utf-8")
            jobs = re.split(r"^  [\w-]+:\s*$", content, flags=re.MULTILINE)[1:]
            builds_checked = 0
            for job in jobs:
                steps = re.split(r"^      - ", job, flags=re.MULTILINE)[1:]
                cmake_installed = False
                for step in steps:
                    if (
                        "uses: ./.github/actions/setup-ci-pixi" in step
                        and f"environment: {environment}" in step
                    ):
                        cmake_installed = True
                    if "pip install" in step and re.search(r'(?<!\S)-e +"?\.', step):
                        with self.subTest(workflow=name, step=step.splitlines()[0]):
                            self.assertTrue(
                                cmake_installed,
                                "CTest discovery must not depend on pip's temporary CMake.",
                            )
                            self.assertIn("--no-deps", step)
                            self.assertIn("--no-build-isolation", step)
                        builds_checked += 1
            self.assertEqual(builds_checked, expected_builds, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
