# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests the model optimization command."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy

from onnx_light.__main__ import _optimization_patterns, main
from onnx_light.ext_test_case import ExtTestCase, import_or_skip
from onnx_light.onnx import PipelineProto, TensorProto, load, save
import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh

_NOT_NOT_TEXT = """
<opset_import: ["": 18], domain: "patterns">
DoubleNot (x) => (y) {
    middle = Not(x)
    y = Not(middle)
}
"""
_IDENTITY_TEXT = """
<opset_import: ["": 18], domain: "patterns">
KeepInput (x) => (y) {
    y = Identity(x)
}
"""
_TRANSPOSE_TEXT = """
<opset_import: ["": 18], domain: "patterns">
DoubleTranspose (x) => (y) {
    middle = Transpose <perm: ints = [1, 0]> (x)
    y = Transpose <perm: ints = [1, 0]> (middle)
}
"""


def _make_model():
    """Builds independent double-negation and double-transpose paths."""
    return oh.make_model(
        oh.make_graph(
            [
                oh.make_node("Not", ["X"], ["n"]),
                oh.make_node("Not", ["n"], ["Y"]),
                oh.make_node("Transpose", ["X"], ["t"], perm=[1, 0]),
                oh.make_node("Transpose", ["t"], ["Z"], perm=[1, 0]),
            ],
            "g",
            [oh.make_tensor_value_info("X", TensorProto.BOOL, [2, 3])],
            [
                oh.make_tensor_value_info("Y", TensorProto.BOOL, [2, 3]),
                oh.make_tensor_value_info("Z", TensorProto.BOOL, [2, 3]),
            ],
        ),
        opset_imports=[oh.make_opsetid("", 18)],
    )


class TestMainOptimize(ExtTestCase):
    def test_inline_local_functions_removes_function_constants(self):
        from onnx_light.onnx.checker import check_model
        from onnx_light.onnx.parser import parse_model

        evaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")
        model = parse_model("""
            <ir_version: 8, opset_import: ["" : 18, "local" : 1]>
            g (float[1] X) => (float[1] Y, float[1] C) {
                Y, C = local.AddConstant(X)
            }
            <opset_import: ["" : 18], domain: "local">
            AddConstant (x) => (y, c) {
                c = Constant <value_floats: floats = [2.0]> ()
                y = Add(x, c)
            }
        """)
        feeds = {"X": numpy.array([3], dtype=numpy.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            save(model, source)
            for inline in (False, True):
                with self.subTest(inline=inline):
                    output = Path(tmp) / f"optimized-{inline}.onnx"
                    args = [
                        "optimize",
                        str(source),
                        "-o",
                        str(output),
                        "--patterns",
                        "ConstantToInitializer",
                    ]
                    if inline:
                        args.append("--inline-local-functions")
                    main(args)
                    result = load(output)
                    check_model(result)
                    local_functions = {f.name: f for f in result.functions if f.domain == "local"}
                    if inline:
                        self.assertFalse(local_functions)
                        self.assertEqual([n.op_type for n in result.graph.node], ["Add"])
                        self.assertIn("C", [i.name for i in result.graph.initializer])
                        self.assertNotIn(
                            "Constant", [n.op_type for f in result.functions for n in f.node]
                        )
                    else:
                        self.assertIn(
                            "Constant", [n.op_type for n in local_functions["AddConstant"].node]
                        )
                    for expected, actual in zip(
                        evaluator(model).run(None, feeds), evaluator(result).run(None, feeds)
                    ):
                        self.assertEqualArray(expected, actual)

    def test_inline_local_functions_rejects_opset_mismatch(self):
        from onnx_light.onnx.parser import parse_model

        model = parse_model("""
            <ir_version: 8, opset_import: ["" : 18, "local" : 1]>
            g (float[1] X) => (float[1] Y) { Y = local.Keep(X) }
            <opset_import: ["" : 17], domain: "local">
            Keep (x) => (y) { y = Identity(x) }
        """)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            save(model, source)
            with self.assertRaisesRegex(ValueError, "incompatible opsets: local::Keep"):
                main(["optimize", str(source), "-o", str(output), "--inline-local-functions"])
            self.assertFalse(output.exists())

    def test_text_function_pattern_preserves_selection_and_execution(self):
        from onnx_light.onnx.checker import check_model
        from onnx_light.onnx_core.optimization import registered_pattern_names

        evaluator = import_or_skip("onnx_light.onnx.reference", "ReferenceEvaluator")
        registered = registered_pattern_names()
        for selection in (None, "L1"):
            for as_function in (False, True):
                with (
                    self.subTest(selection=selection, as_function=as_function),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    source = Path(tmp) / "model.onnx"
                    output = Path(tmp) / "optimized.onnx"
                    report = Path(tmp) / "report.txt"
                    model = _make_model()
                    save(model, source)
                    before = source.read_bytes()
                    args = [
                        "optimize",
                        str(source),
                        "-o",
                        str(output),
                        "--function-pattern",
                        _NOT_NOT_TEXT,
                        _IDENTITY_TEXT,
                        "--report",
                        str(report),
                    ]
                    if selection is not None:
                        args += ["--patterns", selection]
                    if as_function:
                        args += ["--function-pattern-as-function"]
                    main(args)
                    self.assertRegex(
                        report.read_text(encoding="utf-8"),
                        r"CommandLineFunctionPattern_0\(attempts=\d+, matches=1,",
                    )
                    result = load(output)
                    check_model(result)
                    operators = [node.op_type for node in result.graph.node]
                    self.assertNotIn("Not", operators)
                    self.assertEqual(operators.count("Transpose"), 0 if selection is None else 2)
                    self.assertEqual(len(result.functions), int(as_function))
                    if as_function:
                        self.assertIn("KeepInput", operators)
                        self.assertEqual(result.functions[0].domain, "patterns")
                    feeds = {"X": numpy.array([[True, False, True], [False, True, False]])}
                    for expected, actual in zip(
                        evaluator(model).run(None, feeds), evaluator(result).run(None, feeds)
                    ):
                        self.assertEqualArray(expected, actual)
                    self.assertEqual(source.read_bytes(), before)
                    self.assertEqual(registered_pattern_names(), registered)

    def test_multiple_text_function_patterns_in_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            save(_make_model(), source)
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "onnx_light",
                    "optimize",
                    str(source),
                    "-o",
                    str(output),
                    "--patterns",
                    "L1",
                    "--function-pattern",
                    _NOT_NOT_TEXT,
                    _IDENTITY_TEXT,
                    "--function-pattern",
                    _TRANSPOSE_TEXT,
                    _IDENTITY_TEXT.replace("KeepInput", "KeepTransposeInput"),
                    "--function-pattern-as-function",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = load(output)
            self.assertEqual(
                [node.op_type for node in result.graph.node], ["KeepInput", "KeepTransposeInput"]
            )
            self.assertEqual(len(result.functions), 2)

    def test_invalid_text_function_patterns_are_rejected_before_model_io(self):
        for options, message in (
            (["--function-pattern", "invalid", _IDENTITY_TEXT], "Failed to parse function"),
            (["--function-pattern", _NOT_NOT_TEXT, "invalid"], "Failed to parse function"),
            (
                [
                    "--function-pattern",
                    _NOT_NOT_TEXT,
                    _IDENTITY_TEXT.replace("(x)", "(x, extra)"),
                ],
                "arities",
            ),
            (["--function-pattern-as-function"], "requires --function-pattern"),
        ):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "optimized.onnx"
                with self.assertRaisesRegex(ValueError, message):
                    main(
                        ["optimize", str(Path(tmp) / "missing.onnx"), "-o", str(output), *options]
                    )
                self.assertFalse(output.exists())

    def test_text_function_patterns_protect_external_locations(self):
        replacement = """
        <opset_import: ["": 18], domain: "patterns">
        ExternalConstant (x) => (y) {
            y = Constant <value: tensor = float[256] payload
                ["location": "optimized.onnx", "length": "1024"]> ()
        }
        """
        for location in ("optimized.onnx", "report.txt"):
            for as_function in (False, True):
                with (
                    self.subTest(location=location, as_function=as_function),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    source = Path(tmp) / "model.onnx"
                    output = Path(tmp) / "optimized.onnx"
                    report = Path(tmp) / "report.txt"
                    save(_make_model(), source)
                    args = [
                        "optimize",
                        str(source),
                        "-o",
                        str(output),
                        "--function-pattern",
                        _NOT_NOT_TEXT,
                        replacement.replace("optimized.onnx", location),
                        "--report",
                        str(report),
                    ]
                    if as_function:
                        args += ["--function-pattern-as-function"]
                    with self.assertRaisesRegex(ValueError, "external-data location"):
                        main(args)
                    self.assertFalse(output.exists())
                    self.assertFalse(report.exists())

    def test_registered_custom_pattern(self):
        from onnx_light.onnx_core.optimization import (
            PatternOptimization,
            register_pattern,
            register_pattern_set,
            unregister_pattern,
            unregister_pattern_set,
        )

        class CustomNotNot(PatternOptimization):
            def __init__(self):
                super().__init__(priority=1, name="CustomNotNot")
                self.destination: Path | None = None

            def fast_op_type(self):
                return {"Not"}

            def match(self, graph, node):
                previous = graph.node_before(node.input[0])
                if previous is None or previous.op_type != "Not":
                    return self.no_match(node, "no preceding Not")
                return self.result([previous, node], insert_at=node)

            def apply(self, graph, nodes):
                del graph
                if self.destination is not None:
                    self.destination.write_bytes(b"concurrently created output")
                return [oh.make_node("Identity", [nodes[0].input[0]], list(nodes[1].output))]

        pattern = CustomNotNot()
        register_pattern(pattern)
        self.addCleanup(unregister_pattern, "CustomNotNot")
        self.assertIn("CustomNotNot", _optimization_patterns("all"))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "all.onnx"
            save(_make_model(), source)
            main(["optimize", str(source), "-o", str(output), "--patterns", "all"])
            self.assertNotIn("Not", [node.op_type for node in load(output).graph.node])
        register_pattern_set("CustomOptimizeGroup", ["CustomNotNot"])
        self.addCleanup(unregister_pattern_set, "CustomOptimizeGroup")
        for selection in ("CustomNotNot", "CustomOptimizeGroup", "L1,CustomNotNot"):
            with self.subTest(patterns=selection), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "model.onnx"
                output = Path(tmp) / "optimized.onnx"
                save(_make_model(), source)
                main(["optimize", str(source), "-o", str(output), "--patterns", selection])
                self.assertNotIn("Not", [node.op_type for node in load(output).graph.node])

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "raced.onnx"
            save(_make_model(), source)
            pattern.destination = output
            with self.assertRaises(FileExistsError):
                main(["optimize", str(source), "-o", str(output), "--patterns", "CustomNotNot"])
            self.assertEqual(output.read_bytes(), b"concurrently created output")
            self.assertEqual(
                sorted(path.name for path in Path(tmp).iterdir()), ["model.onnx", "raced.onnx"]
            )

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            report = Path(tmp) / "report.txt"
            save(_make_model(), source)
            pattern.destination = report
            with self.assertRaises(FileExistsError):
                main(
                    [
                        "optimize",
                        str(source),
                        "-o",
                        str(output),
                        "--patterns",
                        "CustomNotNot",
                        "--report",
                        str(report),
                    ]
                )
            self.assertEqual(report.read_bytes(), b"concurrently created output")
            self.assertNotIn("Not", [node.op_type for node in load(output).graph.node])
            self.assertEqual(
                sorted(path.name for path in Path(tmp).iterdir()),
                ["model.onnx", "optimized.onnx", "report.txt"],
            )

        unregister_pattern("CustomNotNot")
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "Unregistered.*CustomNotNot"),
        ):
            main(
                [
                    "optimize",
                    str(Path(tmp) / "missing.onnx"),
                    "-o",
                    str(Path(tmp) / "out.onnx"),
                    "--patterns",
                    "CustomOptimizeGroup",
                ]
            )

    def test_invalid_group_members_are_rejected_before_model_io(self):
        from onnx_light.onnx_core.optimization import register_pattern_set, unregister_pattern_set

        register_pattern_set("BrokenOptimizeGroup", ["NotNot", "MissingOptimizePattern"])
        self.addCleanup(unregister_pattern_set, "BrokenOptimizeGroup")
        for selection in ("BrokenOptimizeGroup", "all"):
            with (
                self.subTest(patterns=selection),
                tempfile.TemporaryDirectory() as tmp,
                self.assertRaisesRegex(ValueError, "Unregistered.*MissingOptimizePattern"),
            ):
                main(
                    [
                        "optimize",
                        str(Path(tmp) / "missing.onnx"),
                        "-o",
                        str(Path(tmp) / "out.onnx"),
                        "--patterns",
                        selection,
                    ]
                )

    def test_default_and_explicit_patterns(self):
        for selection, expected in (
            (None, (0, 0)),
            ("L1", (2, 2)),
            ("L1,L2", (0, 0)),
            ("NotNot", (0, 2)),
            ("TransposeTranspose", (2, 0)),
            (" NotNot, TransposeTranspose,NotNot ", (0, 0)),
            ("L1,NotNot", (0, 2)),
        ):
            with self.subTest(patterns=selection), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "model.onnx"
                output = Path(tmp) / "optimized.onnx"
                save(_make_model(), source)
                before = source.read_bytes()
                args = ["optimize", str(source), "-o", str(output)]
                if selection is not None:
                    args += ["--patterns", selection]
                main(args)
                result = load(output)
                operators = [node.op_type for node in result.graph.node]
                self.assertEqual((operators.count("Not"), operators.count("Transpose")), expected)
                self.assertEqual([value.name for value in result.graph.output], ["Y", "Z"])
                self.assertEqual(source.read_bytes(), before)

    def test_optimization_report(self):
        for selection, matches in (("NotNot", 1), ("L1", 0)):
            with self.subTest(patterns=selection), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "model.onnx"
                output = Path(tmp) / "optimized.onnx"
                directory = Path(tmp) / "reports"
                directory.mkdir()
                report = directory / "optimization.txt"
                save(_make_model(), source)
                before = source.read_bytes()
                main(
                    [
                        "optimize",
                        str(source),
                        "-o",
                        str(output),
                        "--patterns",
                        selection,
                        "--report",
                        str(report),
                    ]
                )
                text = report.read_text(encoding="utf-8")
                self.assertIn("OptimizationReport(iterations=", text)
                self.assertIn(f"rewrites={matches}", text)
                self.assertIn("total_time_ns=", text)
                self.assertIn("phases={matching:", text)
                self.assertIn("patterns=[", text)
                self.assertIn("subgraphs=[", text)
                if matches:
                    self.assertRegex(text, r"NotNot\(attempts=\d+, matches=1,")
                self.assertTrue(text.endswith("\n"))
                self.assertEqual(source.read_bytes(), before)
                self.assertEqual(
                    [node.op_type for node in load(output).graph.node].count("Not"),
                    0 if matches else 2,
                )
                self.assertEqual(list(directory.iterdir()), [report])

    def test_invalid_report_destinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            existing = Path(tmp) / "report.txt"
            existing.write_bytes(b"existing report")
            save(_make_model(), source)
            before = source.read_bytes()
            destinations = [
                (source, FileExistsError),
                (existing, FileExistsError),
                (Path(tmp), FileExistsError),
                (output, ValueError),
                (Path(tmp) / "missing" / "report.txt", FileNotFoundError),
            ]
            if os.name != "nt":
                for name, target in (("link.txt", existing), ("dangling.txt", "absent.txt")):
                    link = Path(tmp) / name
                    link.symlink_to(target)
                    destinations.append((link, FileExistsError))
            for report, error in destinations:
                with self.subTest(report=report), self.assertRaises(error):
                    main(["optimize", str(source), "-o", str(output), "--report", str(report)])
                self.assertFalse(output.exists())
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(existing.read_bytes(), b"existing report")

    def test_report_cannot_replace_missing_external_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            report = Path(tmp) / "missing.bin"
            model = _make_model()
            model.graph.initializer.append(
                oh.make_tensor(
                    "W",
                    TensorProto.FLOAT,
                    [256],
                    external_data={"location": report.name, "length": "1024"},
                )
            )
            save(model, source)
            with self.assertRaisesRegex(ValueError, "external-data location"):
                main(["optimize", str(source), "-o", str(output), "--report", str(report)])
            self.assertFalse(output.exists())
            self.assertFalse(report.exists())

    def test_report_directory_symlink_cannot_be_retargeted_during_optimization(self):
        if os.name == "nt":
            self.skipTest("Directory symlinks are not available on Windows.")

        from onnx_light.onnx_core.optimization import (
            PatternOptimization,
            register_pattern,
            unregister_pattern,
        )

        with tempfile.TemporaryDirectory() as tmp:
            model_directory = Path(tmp)
            source = model_directory / "model.onnx"
            output = model_directory / "optimized.onnx"
            report_directory = model_directory / "reports"
            report_directory.mkdir()
            report_link = model_directory / "reports-link"
            report_link.symlink_to(report_directory, target_is_directory=True)
            report = report_link / "missing.bin"
            model = _make_model()
            model.graph.initializer.append(
                oh.make_tensor(
                    "W",
                    TensorProto.FLOAT,
                    [256],
                    external_data={"location": "missing.bin", "length": "1024"},
                )
            )
            save(model, source)

            class RetargetReportDirectory(PatternOptimization):
                def __init__(self):
                    super().__init__(priority=1, name="RetargetReportDirectory")

                def fast_op_type(self):
                    return {"Not"}

                def match(self, graph, node):
                    previous = graph.node_before(node.input[0])
                    if previous is None or previous.op_type != "Not":
                        return self.no_match(node, "no preceding Not")
                    return self.result([previous, node], insert_at=node)

                def apply(self, graph, nodes):
                    del graph
                    report_link.unlink()
                    report_link.symlink_to(model_directory, target_is_directory=True)
                    return [oh.make_node("Identity", [nodes[0].input[0]], list(nodes[1].output))]

            pattern = RetargetReportDirectory()
            register_pattern(pattern)
            self.addCleanup(unregister_pattern, pattern.name)

            main(
                [
                    "optimize",
                    str(source),
                    "-o",
                    str(output),
                    "--patterns",
                    pattern.name,
                    "--report",
                    str(report),
                ]
            )

            self.assertTrue(output.exists())
            self.assertTrue((report_directory / report.name).exists())
            self.assertFalse(model_directory.joinpath(report.name).exists())

    def test_external_weights_are_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            weights = Path(tmp) / "weights.bin"
            values = numpy.arange(256, dtype=numpy.float32).reshape(16, 16)
            model = oh.make_model(
                oh.make_graph(
                    [
                        oh.make_node("Transpose", ["X"], ["t"], perm=[1, 0]),
                        oh.make_node("Transpose", ["t"], ["r"], perm=[1, 0]),
                        oh.make_node("MatMul", ["r", "W"], ["Y"]),
                    ],
                    "g",
                    [oh.make_tensor_value_info("X", TensorProto.FLOAT, [1, 16])],
                    [oh.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 16])],
                    initializer=[onh.from_array(values, name="W")],
                ),
                opset_imports=[oh.make_opsetid("", 18)],
            )
            save(
                model, source, save_as_external_data=True, location=str(weights), size_threshold=0
            )
            before = weights.read_bytes()
            metadata = [
                (entry.key, entry.value)
                for entry in load(source, load_external_data=False)
                .graph.initializer[0]
                .external_data
            ]
            parked = Path(tmp) / "parked.bin"
            weights.rename(parked)
            main(["optimize", str(source), "-o", str(output)])
            self.assertFalse(weights.exists())
            parked.rename(weights)
            result = load(output, load_external_data=False)
            operators = [node.op_type for node in result.graph.node]
            self.assertNotIn("Transpose", operators)
            self.assertEqual(operators.count("MatMul"), 1)
            tensor = result.graph.initializer[0]
            self.assertEqual(tensor.data_location, TensorProto.EXTERNAL)
            self.assertEqual(
                [(entry.key, entry.value) for entry in tensor.external_data], metadata
            )
            self.assertEqual(weights.read_bytes(), before)
            self.assertEqual(
                {path.name for path in Path(tmp).iterdir()},
                {"model.onnx", "optimized.onnx", "weights.bin"},
            )
            loaded = load(output, load_external_data=True)
            self.assertEqualArray(onh.to_array(loaded.graph.initializer[0]), values)

    def test_optimized_model_preserves_outputs(self):
        import_or_skip("onnx_light.onnx_py._onnxpykernels")
        from onnx_light.onnx.reference import ReferenceEvaluator

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            model = _make_model()
            save(model, source)
            main(["optimize", str(source), "-o", str(output)])
            feeds = {"X": numpy.array([[True, False, True], [False, True, False]])}
            expected = ReferenceEvaluator(model).run(None, feeds)
            actual = ReferenceEvaluator(load(output)).run(None, feeds)
            for left, right in zip(expected, actual):
                self.assertEqualArray(left, right)

    def test_inline_weights_are_preserved(self):
        for dtype, raw in ((numpy.float32, True), (numpy.float32, False), (numpy.float64, False)):
            with self.subTest(dtype=dtype, raw=raw), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "model.onnx"
                output = Path(tmp) / "optimized.onnx"
                values = numpy.arange(512 * 512, dtype=dtype).reshape(512, 512)
                tensor_type = TensorProto.FLOAT if dtype == numpy.float32 else TensorProto.DOUBLE
                weight = (
                    onh.from_array(values, name="W")
                    if raw
                    else oh.make_tensor("W", tensor_type, values.shape, values.ravel().tolist())
                )
                model = oh.make_model(
                    oh.make_graph(
                        [oh.make_node("MatMul", ["X", "W"], ["Y"])],
                        "g",
                        [oh.make_tensor_value_info("X", tensor_type, [1, 512])],
                        [oh.make_tensor_value_info("Y", tensor_type, [1, 512])],
                        initializer=[weight],
                    ),
                    opset_imports=[oh.make_opsetid("", 18)],
                )
                save(model, source)
                main(["optimize", str(source), "-o", str(output)])
                result = load(output)
                self.assertEqualArray(onh.to_array(result.graph.initializer[0]), values)

    def test_rejects_training_info_without_creating_output(self):
        for suffix in (".onnx", ".textproto"):
            for before_model in (False, True):
                with (
                    self.subTest(suffix=suffix, before_model=before_model),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    source = Path(tmp) / f"model{suffix}"
                    output = Path(tmp) / "optimized.onnx"
                    save(_make_model(), source)
                    training = (
                        b"\xa2\x01\x04\x0a\x00\x12\x00"
                        if suffix == ".onnx"
                        else b"training_info { initialization {} algorithm {} }\n"
                    )
                    original = source.read_bytes()
                    original = training + original if before_model else original + training
                    source.write_bytes(original)
                    with self.assertRaisesRegex(ValueError, "training_info"):
                        main(["optimize", str(source), "-o", str(output)])
                    self.assertFalse(output.exists())
                    self.assertEqual(source.read_bytes(), original)

    def test_training_info_text_inside_payloads_is_not_a_training_graph(self):
        for suffix in (".onnx", ".textproto"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / f"model{suffix}"
                output = Path(tmp) / "optimized.onnx"
                model = _make_model()
                model.doc_string = "training_info { initialization {} }"
                model.graph.name = "training_info"
                save(model, source)
                main(["optimize", str(source), "-o", str(output)])
                self.assertEqual(load(output).doc_string, model.doc_string)

    def test_malformed_binary_headers_do_not_create_output(self):
        for payload in (b"\x00", b"\x3a\xff" * 10, b"\x3a\x80", b"\x3a\x08short"):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "model.onnx"
                output = Path(tmp) / "optimized.onnx"
                source.write_bytes(payload)
                with self.assertRaisesRegex(ValueError, "Malformed ONNX"):
                    main(["optimize", str(source), "-o", str(output)])
                self.assertFalse(output.exists())

    def test_malformed_text_cannot_hide_training_info(self):
        for prefix in ("bogus: ] ", "bogus: { bogus: ] ", "bogus: { "):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "model.textproto"
                output = Path(tmp) / "optimized.onnx"
                save(_make_model(), source)
                with source.open("a", encoding="utf-8") as stream:
                    stream.write(prefix + "training_info {}")
                with self.assertRaisesRegex(ValueError, "Malformed ONNX textproto"):
                    main(["optimize", str(source), "-o", str(output)])
                self.assertFalse(output.exists())

    @unittest.skipIf(os.name == "nt", "Requires POSIX file-size resource limits.")
    def test_failed_serialization_leaves_no_output_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            save(_make_model(), source)
            original = source.read_bytes()
            failed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import resource, signal, sys\n"
                        "from onnx_light.__main__ import main\n"
                        "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
                        "resource.setrlimit(resource.RLIMIT_FSIZE, (32, 32))\n"
                        "main(['optimize', sys.argv[1], '-o', sys.argv[2]])\n"
                    ),
                    str(source),
                    str(output),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("FdWriteStream: failed to write", failed.stderr)
            self.assertEqual([path.name for path in Path(tmp).iterdir()], ["model.onnx"])
            self.assertEqual(source.read_bytes(), original)
            main(["optimize", str(source), "-o", str(output)])
            self.assertNotIn("Not", [node.op_type for node in load(output).graph.node])

    def test_missing_external_location_cannot_be_used_as_output(self):
        for nested in (False, True):
            with self.subTest(nested=nested), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "model.onnx"
                output = Path(tmp) / "missing.bin"
                value = oh.make_tensor(
                    "W",
                    TensorProto.FLOAT,
                    [256],
                    external_data={
                        "location": f"./{output.name}" if nested else output.name,
                        "length": "1024",
                    },
                )
                branch = oh.make_graph(
                    [],
                    "branch",
                    [],
                    [oh.make_tensor_value_info("W", TensorProto.FLOAT, [256])],
                    initializer=[value],
                )
                if nested:
                    model = oh.make_model(
                        oh.make_graph(
                            [
                                oh.make_node(
                                    "If",
                                    ["condition"],
                                    ["Y"],
                                    then_branch=branch,
                                    else_branch=branch,
                                )
                            ],
                            "g",
                            [oh.make_tensor_value_info("condition", TensorProto.BOOL, [])],
                            [oh.make_tensor_value_info("Y", TensorProto.FLOAT, [256])],
                        ),
                        opset_imports=[oh.make_opsetid("", 18)],
                    )
                else:
                    model = oh.make_model(branch, opset_imports=[oh.make_opsetid("", 18)])
                save(model, source)
                before = source.read_bytes()
                with self.assertRaisesRegex(ValueError, "external-data location"):
                    main(["optimize", str(source), "-o", str(output)])
                self.assertFalse(output.exists())
                self.assertEqual(source.read_bytes(), before)

    def test_rejects_non_binary_output_suffixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            save(_make_model(), source)
            for suffix in (".textproto", ".pipeline", ".pipe-onnx"):
                output = Path(tmp) / f"optimized{suffix}"
                with (
                    self.subTest(suffix=suffix),
                    self.assertRaisesRegex(ValueError, "binary ONNX"),
                ):
                    main(["optimize", str(source), "-o", str(output)])
                self.assertFalse(output.exists())

    def test_small_external_shapes_in_binary_and_text_models(self):
        for suffix in (".onnx", ".textproto"):
            for length_key in (None, "length", "size"):
                with (
                    self.subTest(suffix=suffix, length_key=length_key),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    source = Path(tmp) / f"model{suffix}"
                    output = Path(tmp) / "optimized.onnx"
                    shape_path = Path(tmp) / "shape.bin"
                    shape_path.write_bytes(
                        b"skip"
                        + numpy.array([3, 2], dtype=numpy.int64).tobytes()
                        + b"trailing weights" * 1000
                    )
                    metadata = {"location": shape_path.name, "offset": "4"}
                    if length_key is not None:
                        metadata[length_key] = "16"
                    model = oh.make_model(
                        oh.make_graph(
                            [oh.make_node("Reshape", ["X", "shape"], ["Y"])],
                            "g",
                            [oh.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
                            [
                                oh.make_tensor_value_info("Y", TensorProto.FLOAT, None),
                                oh.make_tensor_value_info("W", TensorProto.FLOAT, [256]),
                            ],
                            initializer=[
                                oh.make_tensor(
                                    "shape", TensorProto.INT64, [2], external_data=metadata
                                ),
                                oh.make_tensor(
                                    "W",
                                    TensorProto.FLOAT,
                                    [256],
                                    external_data={
                                        "location": "missing-large.bin",
                                        "length": "1024",
                                    },
                                ),
                            ],
                        ),
                        opset_imports=[oh.make_opsetid("", 18)],
                    )
                    save(model, source)
                    main(["optimize", str(source), "-o", str(output)])
                    result = load(output)
                    self.assertEqual(
                        [
                            dim.dim_value
                            for dim in result.graph.output[0].type.tensor_type.shape.dim
                        ],
                        [3, 2],
                    )
                    tensors = {tensor.name: tensor for tensor in result.graph.initializer}
                    self.assertEqual(tensors["W"].data_location, TensorProto.EXTERNAL)
                    self.assertFalse((Path(tmp) / "missing-large.bin").exists())

    def test_small_external_read_failure_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            shape = oh.make_tensor(
                "shape",
                TensorProto.INT64,
                [2],
                external_data={"location": "shape.bin", "length": "16"},
            )
            model = oh.make_model(
                oh.make_graph(
                    [oh.make_node("Reshape", ["X", "shape"], ["Y"])],
                    "g",
                    [oh.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
                    [oh.make_tensor_value_info("Y", TensorProto.FLOAT, None)],
                    initializer=[shape],
                ),
                opset_imports=[oh.make_opsetid("", 18)],
            )
            (Path(tmp) / "shape.bin").write_bytes(b"short")
            for overrides, error in (
                ({}, RuntimeError),
                ({"offset": "-1"}, ValueError),
                ({"length": "32"}, ValueError),
            ):
                with self.subTest(metadata=overrides):
                    tensor = model.graph.initializer[0]
                    tensor.external_data.clear()
                    for key, value in {
                        "location": "shape.bin",
                        "length": "16",
                        **overrides,
                    }.items():
                        entry = tensor.external_data.add()
                        entry.key, entry.value = key, value
                    save(model, source)
                    with self.assertRaises(error):
                        main(["optimize", str(source), "-o", str(output)])
                    self.assertFalse(output.exists())

    def test_unloaded_external_weights_do_not_block_rewrites(self):
        import_or_skip("onnx_light.onnx_py._onnxpykernels")
        from onnx_light.onnx.reference import ReferenceEvaluator

        for constant_node in (False, True):
            with self.subTest(constant_node=constant_node), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "model.onnx"
                output = Path(tmp) / "optimized.onnx"
                weight = oh.make_tensor(
                    "W",
                    TensorProto.FLOAT,
                    [16, 16],
                    external_data={"location": "missing.bin", "offset": "0", "length": "1024"},
                )
                nodes = (
                    [oh.make_node("Constant", [], ["W"], value=weight)] if constant_node else []
                )
                nodes += [
                    oh.make_node("Transpose", ["W"], ["t"], perm=[0, 1]),
                    oh.make_node("Transpose", ["t"], ["r"], perm=[1, 0]),
                    oh.make_node("Add", ["X", "r"], ["Y"]),
                ]
                model = oh.make_model(
                    oh.make_graph(
                        nodes,
                        "g",
                        [oh.make_tensor_value_info("X", TensorProto.FLOAT, [16, 16])],
                        [oh.make_tensor_value_info("Y", TensorProto.FLOAT, [16, 16])],
                        initializer=[] if constant_node else [weight],
                    ),
                    opset_imports=[oh.make_opsetid("", 18)],
                )
                save(model, source)
                main(["optimize", str(source), "-o", str(output)])
                result = load(output)
                self.assertEqual(
                    [node.op_type for node in result.graph.node].count("Transpose"), 1
                )
                tensor = (
                    next(node for node in result.graph.node if node.op_type == "Constant")
                    .attribute[0]
                    .t
                    if constant_node
                    else result.graph.initializer[0]
                )
                self.assertEqual(tensor.data_location, TensorProto.EXTERNAL)
                self.assertFalse((Path(tmp) / "missing.bin").exists())
                values = numpy.arange(256, dtype=numpy.float32).reshape(16, 16)
                (Path(tmp) / "missing.bin").write_bytes(values.tobytes())
                feeds = {"X": numpy.ones((16, 16), dtype=numpy.float32)}
                actual = ReferenceEvaluator(load(output, load_external_data=True)).run(
                    None, feeds
                )
                self.assertEqualArray(actual[0], feeds["X"] + values.T)

    def test_invalid_selection_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            output = Path(tmp) / "optimized.onnx"
            save(_make_model(), source)
            for selection in ("", "NotNot,", ",L1", "L1,,L2", "NoSuchPattern", "Not.*"):
                with self.subTest(patterns=selection), self.assertRaises(ValueError):
                    main(["optimize", str(source), "-o", str(output), "--patterns", selection])
                self.assertFalse(output.exists())

    def test_output_must_be_in_same_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            other = Path(tmp) / "other"
            other.mkdir()
            save(_make_model(), source)
            output = other / "optimized.onnx"
            with self.assertRaisesRegex(ValueError, "same directory"):
                main(["optimize", str(source), "-o", str(output)])
            self.assertFalse(output.exists())
            if os.name != "nt":
                link = Path(tmp) / "linked"
                link.symlink_to(other, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "same directory"):
                    main(["optimize", str(source), "-o", str(link / "optimized.onnx")])
                self.assertFalse(output.exists())

    def test_existing_outputs_and_links_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.onnx"
            save(_make_model(), source)
            original = source.read_bytes()
            output = Path(tmp) / "weights.bin"
            output.write_bytes(b"existing weights")
            for path in (source, output):
                with self.subTest(path=path), self.assertRaises(FileExistsError):
                    main(["optimize", str(source), "-o", str(path)])
            if os.name != "nt":
                link = Path(tmp) / "link.onnx"
                link.symlink_to(output)
                with self.assertRaises(FileExistsError):
                    main(["optimize", str(source), "-o", str(link)])
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(output.read_bytes(), b"existing weights")

    def test_missing_input_and_required_output(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            main(["optimize", str(Path(tmp) / "missing.onnx"), "-o", str(Path(tmp) / "out.onnx")])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(["optimize", "model.onnx"])

    def test_rejects_pipeline_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "model.pipeline"
            output = Path(tmp) / "optimized.onnx"
            save(PipelineProto(prefill=_make_model()), source)
            with self.assertRaisesRegex(ValueError, "not a pipeline"):
                main(["optimize", str(source), "-o", str(output)])
            self.assertFalse(output.exists())

    def test_verbose(self):
        for directory in ("plain", r"windows\path"):
            with self.subTest(directory=directory), tempfile.TemporaryDirectory() as tmp:
                workdir = Path(tmp) / directory
                workdir.mkdir(parents=True)
                source = workdir / "model.onnx"
                output = workdir / "optimized.onnx"
                save(_make_model(), source)
                text = StringIO()
                with redirect_stdout(text):
                    main(["optimize", str(source), "-o", str(output), "--verbose"])
                self.assertIn("[optimize] optimize", text.getvalue())
                self.assertIn(repr(str(output)), text.getvalue())


if __name__ == "__main__":
    unittest.main()
