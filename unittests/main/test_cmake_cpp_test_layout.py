import json
import re
import subprocess
import tempfile
import unittest

from pathlib import Path


class TestCMakeCppTestLayout(unittest.TestCase):
    @staticmethod
    def _write_gtest_package(directory):
        """Creates a scoped imported-target package for configure-only checks."""
        package = directory / "gtest"
        package.mkdir()
        (package / "GTestConfig.cmake").write_text(
            "add_library(GTest::gtest INTERFACE IMPORTED)\n"
            "add_library(GTest::gtest_main INTERFACE IMPORTED)\n"
            "set_property(TARGET GTest::gtest_main PROPERTY "
            "INTERFACE_LINK_LIBRARIES GTest::gtest)\n",
            encoding="utf-8",
        )
        return package

    def test_installed_gtest_is_visible_to_parent_tests(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            package = self._write_gtest_package(directory)
            result = subprocess.run(
                [
                    "cmake",
                    "-S",
                    str(root),
                    "-B",
                    str(directory / "build"),
                    f"-DGTest_DIR={package}",
                    "-DONNX_LIGHT_BUILD_PYTHON=OFF",
                    "-DONNX_LIGHT_BUILD_KERNELS=OFF",
                    "-DONNX_LIGHT_BUILD_TESTS=ON",
                    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_release_optimization_is_test_only(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            package = self._write_gtest_package(directory)
            build = directory / "build"
            command = [
                "cmake",
                "-S",
                str(root),
                "-B",
                str(build),
                "-G",
                "Ninja",
                f"-DGTest_DIR={package}",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                "-DONNX_LIGHT_BUILD_PYTHON=OFF",
                "-DONNX_LIGHT_BUILD_TESTS=ON",
                "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
            ]

            def optimization_flags(config, level=None):
                result = subprocess.run(
                    [
                        *command,
                        f"-DCMAKE_BUILD_TYPE={config}",
                        *([f"-DONNX_LIGHT_TEST_OPTIMIZATION={level}"] if level else []),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                entries = json.loads(
                    (build / "compile_commands.json").read_text(encoding="utf-8")
                )
                flags = {}
                for entry in entries:
                    target = re.search(
                        r"[/\\]CMakeFiles[/\\]([^/\\]+)\.dir[/\\]", entry["output"]
                    )
                    if target:
                        flags.setdefault(target[1], set()).add(
                            tuple(
                                re.findall(
                                    r"(?<!\S)[-/]O(?:[0-3dsx]|b[0-3]|fast)(?!\S)",
                                    entry["command"],
                                )
                            )
                        )
                return flags

            test_targets = {
                "test_onnx_light",
                "test_kernel_registration",
                "test_pattern_registry_core",
                "test_onnx_proto",
                "test_stream_class_print",
                "test_onnx_dlpack",
                "test_onnx_light_helpers",
                "test_onnx_threads",
            }
            baseline = optimization_flags("Release")
            self.assertLessEqual(
                test_targets | {"lib_onnx_kernels", "lib_onnx_proto"}, baseline.keys()
            )
            msvc = any(
                flag.startswith("/") for flags in baseline["lib_onnx_kernels"] for flag in flags
            )
            for level in ("1", "0"):
                with self.subTest(level=level):
                    if msvc:
                        suffix = ("/O1",) if level == "1" else ("/Od", "/Ob0")
                    else:
                        suffix = (f"-O{level}",)
                    actual = optimization_flags("Release", level)
                    expected = {
                        target: (
                            {flags + suffix for flags in options}
                            if target in test_targets
                            else options
                        )
                        for target, options in baseline.items()
                    }
                    self.assertEqual(actual, expected)
            self.assertEqual(
                optimization_flags("Debug", "0"), optimization_flags("Debug", "DEFAULT")
            )

    def test_windows_proto_runtime_outputs_share_a_directory(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            package = self._write_gtest_package(directory)
            (directory / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 4.0)\n"
                "project(ProtoRuntimeLayout LANGUAGES C CXX)\n"
                "set(WIN32 TRUE)\n"
                "set(ONNX_PROTO_BUILD_SHARED ON)\n"
                "set(ONNX_PROTO_BUILD_TESTS ON)\n"
                "if(CUSTOM_RUNTIME)\n"
                '  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/runtime")\n'
                '  set(expected "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")\n'
                "else()\n"
                '  set(expected "${CMAKE_BINARY_DIR}/proto")\n'
                "endif()\n"
                f'add_subdirectory("{(root / "onnx_proto").as_posix()}" proto)\n'
                "foreach(target IN ITEMS lib_onnx_proto test_onnx_proto "
                "test_stream_class_print test_onnx_dlpack test_onnx_light_helpers "
                "proto_consumer)\n"
                "  get_target_property(output ${target} RUNTIME_OUTPUT_DIRECTORY)\n"
                "  if(NOT output STREQUAL expected)\n"
                '    message(FATAL_ERROR "${target}: ${output} != ${expected}")\n'
                "  endif()\n"
                "endforeach()\n",
                encoding="utf-8",
            )
            for custom in ("OFF", "ON"):
                with self.subTest(custom_runtime=custom):
                    result = subprocess.run(
                        [
                            "cmake",
                            "-S",
                            str(directory),
                            "-B",
                            str(directory / custom),
                            f"-DGTest_DIR={package}",
                            f"-DCUSTOM_RUNTIME={custom}",
                            "-DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=TRUE",
                            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_benchmarks_configure_without_openmp_lookup(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for sentinel in ("FindOpenMP.cmake", "OpenMPConfig.cmake"):
                (directory / sentinel).write_text(
                    'message(FATAL_ERROR "onnx-light must not look for OpenMP")\n',
                    encoding="utf-8",
                )
            for prefer_config in ("OFF", "ON"):
                with self.subTest(prefer_config=prefer_config):
                    result = subprocess.run(
                        [
                            "cmake",
                            "-S",
                            str(root),
                            "-B",
                            str(directory / prefer_config),
                            f"-DCMAKE_MODULE_PATH={directory.as_posix()}",
                            f"-DOpenMP_DIR={directory.as_posix()}",
                            f"-DCMAKE_FIND_PACKAGE_PREFER_CONFIG={prefer_config}",
                            "-DONNX_LIGHT_BUILD_PYTHON=OFF",
                            "-DONNX_LIGHT_BUILD_KERNELS=OFF",
                            "-DONNX_LIGHT_BUILD_TESTS=OFF",
                            "-DONNX_LIGHT_BUILD_BENCHMARKS=ON",
                            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_cpp_test_build_excludes_benchmarks_and_their_dependencies(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            package = self._write_gtest_package(directory)
            for config in ("protobufConfig.cmake", "ONNXConfig.cmake", "FindProtobuf.cmake"):
                (directory / config).write_text(
                    'message(FATAL_ERROR "Test build searched for a benchmark dependency")\n',
                    encoding="utf-8",
                )
            (directory / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 4.0)\n"
                "project(TestOnlyBuild LANGUAGES CXX)\n"
                f'add_subdirectory("{root.as_posix()}" onnx-light)\n'
                "get_target_property(excluded bench_load_file EXCLUDE_FROM_ALL)\n"
                "if(NOT excluded)\n"
                '  message(FATAL_ERROR "Test build includes the benchmark by default")\n'
                "endif()\n",
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    "cmake",
                    "-S",
                    str(directory),
                    "-B",
                    str(directory / "build"),
                    f"-DGTest_DIR={package}",
                    f"-Dprotobuf_DIR={directory}",
                    f"-DONNX_DIR={directory}",
                    f"-DCMAKE_MODULE_PATH={directory.as_posix()}",
                    "-DONNX_LIGHT_BUILD_PYTHON=OFF",
                    "-DONNX_LIGHT_BUILD_KERNELS=OFF",
                    "-DONNX_LIGHT_BUILD_TESTS=ON",
                    "-DONNX_LIGHT_BUILD_BENCHMARKS=OFF",
                    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_helper_test_belongs_to_standalone_proto_project(self):
        root = Path(__file__).resolve().parents[2]
        content = (root / "CMakeLists.txt").read_text(encoding="utf-8")
        proto_tests = (root / "onnx_proto/tests/CMakeLists.txt").read_text(encoding="utf-8")

        self.assertIn("set(ONNX_PROTO_BUILD_TESTS ${ONNX_LIGHT_BUILD_TESTS})", content)
        self.assertIn(
            "target_link_libraries(test_onnx_light_helpers PRIVATE lib_onnx_proto)", proto_tests
        )
        self.assertNotIn("unittests/cc/onnx_proto", content)
        self.assertNotIn("unittests/cpp-exe/test_onnx_light_helpers.cc", content)
        self.assertTrue((root / "onnx_proto/tests/test_onnx_light_helpers.cc").exists())
        self.assertFalse((root / "unittests" / "cpp-exe").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
