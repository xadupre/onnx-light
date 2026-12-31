# SPDX-License-Identifier: Apache-2.0
"""Tests for the unified LLM benchmark CLI."""

from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy
from openpyxl import load_workbook

import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.__main__ import _build_parser, main
from onnx_light.ext_test_case import import_or_skip
from onnx_light.onnx import ModelProto, PipelineProto, TensorProto, load, save
import onnx_light.tools._profile_report as profile_report
from onnx_light.tools._profile_report import (
    chart_path,
    _sheet_name,
    iter_trace,
    iteration_starts,
    load_trace,
    memory_curve,
    run_end,
    run_kinds,
    write_profile_report,
)
from onnx_light.tools.benchmark_model import (
    _GenerationRunner,
    _Profile,
    _StepRunner,
    _Variant,
    _cuda_pipeline_runner,
    _genai_directory,
    _measure_variant,
    _model_info,
    _scenarios,
    _second_prompt,
    profile_benchmark,
)


def _require_native_runtime():
    return import_or_skip("onnx_light.onnx_py._onnxpykernels", "runtime")


def _make_model(path, dtype=numpy.float32, *, weights="weights.bin", token_shift=1):
    fp_type = oh.np_dtype_to_tensor_dtype(numpy.dtype(dtype))
    inputs = [
        oh.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "sequence"]),
        oh.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, "total"]),
        oh.make_tensor_value_info("position_ids", TensorProto.INT64, [1, "sequence"]),
    ]
    outputs = [oh.make_tensor_value_info("logits", fp_type, [1, "sequence", 4])]
    nodes = [
        oh.make_node("Gather", ["embedding", "input_ids"], ["hidden"]),
        oh.make_node("MatMul", ["hidden", "weight"], ["logits"]),
        oh.make_node("Unsqueeze", ["hidden", "axes"], ["cache"]),
    ]
    for kind in ("key", "value"):
        past, present = f"past_key_values.0.{kind}", f"present.0.{kind}"
        inputs.append(oh.make_tensor_value_info(past, fp_type, [1, 1, "past", 4]))
        outputs.append(oh.make_tensor_value_info(present, fp_type, [1, 1, "total", 4]))
        nodes.append(oh.make_node("Concat", [past, "cache"], [present], axis=2))
    graph = oh.make_graph(
        nodes,
        "benchmark-test",
        inputs,
        outputs,
        [
            onh.from_array(numpy.eye(4, dtype=dtype), "embedding"),
            onh.from_array(numpy.roll(numpy.eye(4, dtype=dtype), token_shift, axis=1), "weight"),
            onh.from_array(numpy.array([1], dtype=numpy.int64), "axes"),
        ],
    )
    binding = graph.persistent_bindings.add()
    binding.input_name = "past_key_values.0.key"
    binding.output_name = "present.0.key"
    save(
        oh.make_model(graph, opset_imports=[oh.make_opsetid("", 18)], ir_version=10),
        str(path),
        save_as_external_data=True,
        location=weights,
        size_threshold=16,
    )


class TestBenchmarkModel(unittest.TestCase):
    def test_model_info_accepts_image_features(self):
        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            _make_model(model)
            proto = load(str(model))
            proto.graph.input.append(
                oh.make_tensor_value_info("image_features", TensorProto.FLOAT, [1, "images", 8])
            )
            save(proto, str(model))
            info = _model_info(model)
            self.assertEqual(info.constants, {"image_features": ((1, 0, 8), TensorProto.FLOAT)})

    def _cross_attention_info(self, shape, dtype=TensorProto.FLOAT):
        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            _make_model(model)
            proto = load(str(model))
            for kind in ("key", "value"):
                proto.graph.input.append(
                    oh.make_tensor_value_info(f"cross_key_values.0.{kind}", dtype, shape)
                )
            save(proto, str(model))
            return _model_info(model)

    def test_model_info_accepts_cross_key_values(self):
        for frames, expected in (("frames", 1500), (7, 7), (0, 0)):
            with self.subTest(frames=frames):
                info = self._cross_attention_info([1, 2, frames, 4])
                constant = ((1, 2, expected, 4), TensorProto.FLOAT)
                self.assertEqual(
                    info.constants,
                    {"cross_key_values.0.key": constant, "cross_key_values.0.value": constant},
                )

    def test_model_info_rejects_invalid_cross_key_values(self):
        for shape, dtype, message in (
            ([1, 2, 4], TensorProto.FLOAT, "rank-four floating-point"),
            ([1, 2, "frames", 4], TensorProto.INT64, "rank-four floating-point"),
            ([1, "heads", "frames", 4], TensorProto.FLOAT, "static positive head"),
            ([1, 2, "frames", 0], TensorProto.FLOAT, "static positive head"),
            ([1, 2, -1, 4], TensorProto.FLOAT, "negative number of encoder frames"),
        ):
            with (
                self.subTest(shape=shape, dtype=dtype),
                self.assertRaisesRegex(ValueError, message),
            ):
                self._cross_attention_info(shape, dtype)

    def test_step_runner_reuses_zero_constants(self):
        info = self._cross_attention_info([1, 2, "frames", 4])
        seen = []

        def step(feeds, cache):
            seen.append({name: feeds[name] for name in info.constants})
            logits = numpy.zeros((1, feeds["input_ids"].shape[1], 4), dtype=numpy.float32)
            return [logits, *(numpy.zeros((1, 1, 1, 4)) for _ in info.caches)]

        _StepRunner(info, step).run(numpy.array([[1, 2]], dtype=numpy.int64), 3)
        self.assertEqual(len(seen), 3)
        for name in info.constants:
            self.assertEqual(seen[0][name].shape, (1, 2, 1500, 4))
            self.assertFalse(seen[0][name].any())
            self.assertTrue(all(feeds[name] is seen[0][name] for feeds in seen))

    def test_profile_gallery_does_not_run_on_spawn_reimport(self):
        source = (
            Path(__file__).resolve().parents[2]
            / "docs/examples/runtime/plot_benchmark_profile.py"
        )
        child = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import runpy, sys; runpy.run_path(sys.argv[1], run_name='__mp_main__')",
                str(source),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertEqual(child.stdout, "")
        self.assertEqual(child.stderr, "")

    def test_profile_benchmark_rejects_invalid_numbers_before_export(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "model-cache"
            for name, value in (
                ("prefill_length", 0),
                ("new_tokens", 1),
                ("second_prompt_length", 0),
                ("threads", 0),
                ("warmup", -1),
                ("repeat", 0),
                ("repeat", 1.5),
                ("num_hidden_layers", 0),
                ("num_hidden_layers", -2),
                ("verbose", -1),
            ):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        profile_benchmark(
                            Path(directory) / "profile", model_cache=cache, **{name: value}
                        )
                    self.assertFalse(cache.exists())

    def test_examples_cover_all_scenarios(self):
        help_text = (
            _build_parser()._subparsers._group_actions[0].choices["benchmark"].format_help()
        )
        examples = help_text.replace(" \\\n      ", " ")
        scenarios = {
            ("forward", "cpu"),
            ("forward", "cuda"),
            ("generate", "cpu"),
            ("generate", "cuda"),
            ("second-prompt", "cpu"),
            ("second-prompt", "cuda"),
        }
        self.assertEqual(set(_scenarios("all", "all")), scenarios)
        for mode, device in scenarios | {("all", "all"), ("forward", "all")}:
            self.assertIn(
                f"python -m onnx_light benchmark --test-model qwen2 --mode {mode} "
                f"--device {device}",
                examples,
            )
        self.assertIn("--register onnx_light_cpu --register onnx_light_cuda", help_text)
        self.assertIn("--no-pretrained --model-dtype float32 --num-hidden-layers 4", help_text)
        self.assertIn("python -m yobx export qwen-checkpoint", help_text)
        self.assertIn("python -m onnx_light pipeline-export qwen.pipeline", help_text)
        self.assertIn("offline Qwen2, two decoder layers", help_text)
        self.assertIn("--test-model qwen3 --no-compare  # 1 layer", help_text)
        self.assertIn("--prefill-length 1024 --profile profiles/qwen2", examples)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "transformers", "yobx")),
        "Offline exports require torch, transformers and yobx",
    )
    def test_offline_qwen_exports_report_default_and_overridden_depth(self):
        _require_native_runtime()
        for model, extra, layers, opset in (
            ("qwen2", [], 2, 18),
            ("qwen3", [], 1, 18),
            ("qwen2", ["--num-hidden-layers", "3"], 3, 18),
            ("qwen2", ["--model-opset", "24"], 2, 24),
        ):
            with self.subTest(model=model, layers=layers), TemporaryDirectory() as workdir:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "onnx_light",
                        "benchmark",
                        "--test-model",
                        model,
                        *extra,
                        "--model-cache",
                        workdir,
                        "--prompt-length",
                        "3",
                        "--new-tokens",
                        "2",
                        "--threads",
                        "1",
                        "--repeat",
                        "1",
                        "--warmup",
                        "0",
                        "--no-compare",
                    ],
                    env={**os.environ, "HF_HUB_OFFLINE": "1"},
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f"generate: {layers} decoder layer", result.stdout)
                self.assertRegex(result.stdout, r"onnx-light-cpu\s+pipeline\s+")
                exported = load(
                    str(
                        Path(workdir)
                        / "unit-test-models"
                        / model
                        / f"random-{layers}layers-float32-standard-opset{opset}"
                        / "model.onnx"
                    ),
                    load_external_data=False,
                )
                versions = {op.domain: op.version for op in exported.opset_import}
                self.assertEqual(versions[""], opset)
                op_types = {node.op_type for node in exported.graph.node}
                self.assertEqual("Attention" in op_types, opset >= 23)

    def test_model_opset_rejects_versions_below_18(self):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "onnx_light",
                "benchmark",
                "--test-model",
                "qwen2",
                "--model-opset",
                "17",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--model-opset must be at least 18", result.stderr)

    def test_test_model_rejects_other_sources_and_pretrained_weights(self):
        for extra in (["model.onnx"], ["--model-id", "Qwen/model"], ["--pretrained"]):
            with self.subTest(extra=extra):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "onnx_light",
                        "benchmark",
                        "--test-model",
                        "qwen2",
                        *extra,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(
                    "not allowed" if "--pretrained" not in extra else "not supported",
                    result.stderr,
                )

    def test_cpu_modes_cached_model_and_worker_registration(self):
        _require_native_runtime()
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "Tiny" / "random-4layers-float32-standard-opset18" / "model.onnx"
            model.parent.mkdir(parents=True)
            _make_model(model)
            original = {path.name: path.read_bytes() for path in model.parent.iterdir()}
            (root / "benchmark_test_registration.py").write_text(
                "import os\n"
                "def register_kernels():\n"
                "    with open(os.environ['BENCHMARK_TEST_MARKER'], 'a') as marker:\n"
                "        marker.write(f'{os.getpid()}\\n')\n",
                encoding="utf-8",
            )
            marker = root / "registrations"
            report = root / "benchmark.csv"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "onnx_light",
                    "benchmark",
                    "--model-id",
                    "Tiny",
                    "--num-hidden-layers",
                    "4",
                    "--no-pretrained",
                    "--model-cache",
                    str(root),
                    "--device",
                    "cpu",
                    "--prefill-length",
                    "3",
                    "--new-tokens",
                    "3",
                    "--second-prompt-length",
                    "2",
                    "--threads",
                    "1",
                    "2",
                    "--repeat",
                    "2",
                    "--warmup",
                    "1",
                    "--quiet",
                    "--no-compare",
                    "--output",
                    str(report),
                    "--register",
                    "benchmark_test_registration",
                ],
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join(
                        filter(None, [workdir, os.environ.get("PYTHONPATH")])
                    ),
                    "BENCHMARK_TEST_MARKER": str(marker),
                },
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertTrue(result.stdout.startswith("Benchmark summary:"))
            self.assertIn("repeat=2 warmup=1", result.stdout)
            first_turn, second_turn = result.stdout.split("\nsecond-prompt:", 1)
            self.assertEqual(first_turn.count("input_ids: [1, 3] -> [1, 1]"), 2)
            self.assertEqual(first_turn.count("attention_mask: [1, 3] -> [1, 4]"), 2)
            self.assertEqual(first_turn.count("position_ids: [1, 3] -> [1, 1]"), 2)
            self.assertEqual(
                first_turn.count(
                    "KV cache (2 inputs, e.g. past_key_values.0.key): "
                    "[1, 1, 0, 4] -> [1, 1, 3, 4]"
                ),
                2,
            )
            # The timed turn evaluates the pending token and the 2-token second prompt
            # on top of the 3 prompt tokens and the 2 tokens decoded before it.
            self.assertIn("input_ids: [1, 3] -> [1, 1]", second_turn)
            self.assertIn("attention_mask: [1, 8] -> [1, 9]", second_turn)
            self.assertIn("position_ids: [1, 3] -> [1, 1]", second_turn)
            self.assertIn(
                "KV cache (2 inputs, e.g. past_key_values.0.key): [1, 1, 5, 4] -> [1, 1, 8, 4]",
                second_turn,
            )
            self.assertEqual(result.stdout.count("\nforward:"), 1)
            self.assertEqual(result.stdout.count("\ngenerate:"), 1)
            self.assertEqual(result.stdout.count("\nsecond-prompt:"), 1)
            self.assertIn(
                "3 untimed new tokens, then a 2-token second prompt and 3 new tokens; "
                "prefill evaluates the pending token and the second prompt with 5 cached tokens",
                result.stdout,
            )
            self.assertIn("forward: 1 decoder layer, full-prompt prefill", result.stdout)
            self.assertIn("3 new tokens per run (1 from prefill + 2 from decode)", result.stdout)
            self.assertRegex(result.stdout, r"onnx-light-cpu\s+pipeline\s+")
            self.assertNotIn("Validation warning", result.stdout)
            self.assertEqual(result.stderr, "")
            self.assertEqual(len(set(marker.read_text().splitlines())), 10)
            self.assertEqual(
                {name: (model.parent / name).read_bytes() for name in original}, original
            )
            with report.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertCountEqual(
                [
                    (row["mode"], row["device"], row["backend"], row["runner"], row["threads"])
                    for row in rows
                ],
                [
                    (mode, "cpu", "onnx-light-cpu", runner, threads)
                    for mode, runner in (
                        ("forward", "step"),
                        ("generate", "generation-state"),
                        ("generate", "pipeline"),
                        ("second-prompt", "generation-state"),
                        ("second-prompt", "pipeline"),
                    )
                    for threads in ("1", "2")
                ],
            )
            for row in rows:
                self.assertEqual(
                    {
                        name: row[name]
                        for name in (
                            "model",
                            "layers",
                            "opset",
                            "kv_heads",
                            "head_dim",
                            "cache_dtype",
                        )
                    },
                    {
                        "model": "Tiny",
                        "layers": "1",
                        "opset": "18",
                        "kv_heads": "1",
                        "head_dim": "4",
                        "cache_dtype": "float",
                    },
                )
                self.assertEqual(row["status"], "completed")
                self.assertGreater(float(row["prefill_ms"]), 0)
                self.assertGreater(float(row["decode_ms_per_token"]), 0)
                self.assertEqual(row["prefill_speedup"], "")
                if row["runner"] == "pipeline":
                    self.assertEqual(row["comparison_backend"], "onnx-light-cpu")
                    self.assertEqual(row["comparison_runner"], "generation-state")
                    self.assertEqual(row["tokens_match"], "True")
                self.assertEqual(
                    (row["new_tokens"], row["second_prompt_length"]),
                    {"forward": ("2", ""), "generate": ("3", ""), "second-prompt": ("6", "2")}[
                        row["mode"]
                    ],
                )
                self.assertEqual(row["repeat"], "2")
                self.assertEqual(row["warmup"], "1")
                prefill = json.loads(row["prefill_input_shapes"])
                decode = json.loads(row["first_decode_input_shapes"])
                cached, mask, decode_cached = (
                    (5, 8, 8) if row["mode"] == "second-prompt" else (0, 3, 3)
                )
                self.assertEqual(prefill["input_ids"], [1, 3])
                self.assertEqual(prefill["attention_mask"], [1, mask])
                self.assertEqual(prefill["past_key_values.0.value"], [1, 1, cached, 4])
                self.assertEqual(decode["input_ids"], [1, 1])
                self.assertEqual(decode["attention_mask"], [1, decode_cached + 1])
                self.assertEqual(decode["past_key_values.0.value"], [1, 1, decode_cached, 4])

    def test_default_threads_match_runtime_policy(self):
        runtime = _require_native_runtime()
        expected = runtime.resolve_cpu_execution_policy(
            runtime.CpuExecutionPolicy()
        ).effective_threads
        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            report = model.with_suffix(".csv")
            _make_model(model)
            with redirect_stdout(StringIO()) as stdout:
                main(
                    [
                        "benchmark",
                        str(model),
                        "--mode",
                        "forward",
                        "--prefill-length",
                        "3",
                        "--repeat",
                        "1",
                        "--warmup",
                        "0",
                        "--quiet",
                        "--no-compare",
                        "--output",
                        str(report),
                    ]
                )
            self.assertIn(f"{expected:7} onnx-light-cpu", stdout.getvalue())
            with report.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["threads"] for row in rows], [str(expected)])

    def test_profile_writes_one_trace_per_experiment(self):
        _require_native_runtime()
        compare = importlib.util.find_spec("onnxruntime") is not None
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "model.onnx"
            report = root / "benchmark.csv"
            _make_model(model)
            prefix = root / "profiles" / "tiny"
            with redirect_stdout(StringIO()):
                main(
                    [
                        "benchmark",
                        str(model),
                        "--prefill-length",
                        "3",
                        "--new-tokens",
                        "3",
                        "--threads",
                        "1",
                        "--repeat",
                        "2",
                        "--warmup",
                        "1",
                        "--quiet",
                        "--profile",
                        str(prefix),
                        "--output",
                        str(report),
                        *([] if compare else ["--no-compare"]),
                    ]
                )
            with report.open(encoding="utf-8", newline="") as stream:
                rows = [row for row in csv.DictReader(stream) if row["status"] == "completed"]
            self.assertGreaterEqual(len(rows), 3)
            expected = {
                prefix.with_name(
                    f"tiny-{row['mode']}-cpu-{row['backend']}-{row['runner']}-t1.json"
                )
                for row in rows
            }
            self.assertEqual({Path(row["profile"]) for row in rows}, expected)
            experiments = sorted({(row["mode"], row["threads"]) for row in rows})
            charts = (
                {chart_path(prefix, mode, "cpu", threads) for mode, threads in experiments}
                if importlib.util.find_spec("matplotlib")
                else set()
            )
            workbook = prefix.with_name("tiny.xlsx")
            self.assertEqual(set(prefix.parent.iterdir()), expected | {workbook} | charts)
            for chart in charts:
                self.assertEqual(chart.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            sheets = load_workbook(workbook).worksheets
            self.assertEqual([sheet.title for sheet in sheets[:1]], ["profiles"])
            self.assertEqual(len(sheets), 1 + len(rows))
            self.assertFalse(any(sheet._charts or sheet._images for sheet in sheets))
            for row in rows:
                trace = load_trace(Path(row["profile"]))
                starts = iteration_starts(trace, int(row["new_tokens"]))
                kinds = run_kinds(starts, int(row["warmup"]), int(row["repeat"]))
                self.assertEqual([kind for _, kind in kinds], ["warmup", "repeat", "repeat"])
                # The end line follows every node of the last run.
                end = run_end(trace)
                self.assertIsNotNone(end)
                for event in trace:
                    if event["cat"] == "Node":
                        self.assertLessEqual(event["ts"] + event["dur"], end)
            for row in rows:
                text = Path(row["profile"]).read_text(encoding="utf-8")
                trace = json.loads(text)
                lines = text.strip().splitlines()
                self.assertEqual((lines[0], lines[-1], len(lines)), ("[", "]", len(trace) + 2))
                nodes = [event for event in trace if event["cat"] == "Node"]
                self.assertTrue(nodes)
                self.assertTrue(all(event["ph"] == "X" for event in trace))
                if row["backend"].startswith("onnxruntime"):
                    continue
                runs = [event["name"] for event in trace if event["cat"] == "Session"]
                self.assertEqual(runs, ["warmup 0", "repeat 0", "repeat 1"])
                # 5 nodes per step, 2 or 3 steps per run and 3 runs.
                self.assertEqual(len(nodes), 5 * int(row["new_tokens"]) * 3)
                self.assertEqual(nodes[0]["args"]["op_name"], "Gather")
                self.assertEqual(nodes[0]["args"]["provider"], "onnx-light-cpu")
                self.assertGreater(
                    max(node["args"]["mem_allocator_in_use_peak"] for node in nodes), 0
                )
                # Graph outputs live in the I/O arena, counted by the arena-wide total.
                self.assertTrue(
                    all(
                        node["args"]["mem_bytes_in_use"]
                        >= node["args"]["mem_allocator_bytes_in_use"]
                        for node in nodes
                    )
                )
                # The evaluator supplies its own I/O arena; the node writing the
                # logits must still count them outside the execution allocator.
                logits = [node["args"] for node in nodes if node["args"]["outputs"] == ["logits"]]
                self.assertTrue(logits)
                for args in logits:
                    self.assertGreaterEqual(
                        args["mem_bytes_in_use"] - args["mem_allocator_bytes_in_use"],
                        args["output_size"],
                    )
                    self.assertGreaterEqual(args["mem_arena_held"], args["mem_bytes_in_use"])
                gather = nodes[0]["args"]
                self.assertEqual(gather["input_type_shape"][1], {"int64": [1, 3]})
                self.assertEqual(gather["output_type_shape"], [{"float": [1, 3, 4]}])
                self.assertEqual(gather["output_size"], 48)
                self.assertIn("max_observed_threads", gather["thread_scheduling_stats"])

    def test_profile_rejects_model_weights_and_directories_before_running(self):
        _require_native_runtime()
        trace = "tiny-forward-cpu-onnx-light-cpu-step-t1.json"
        for weights, directory in ((trace, False), ("weights.bin", True)):
            with self.subTest(directory=directory), TemporaryDirectory() as workdir:
                root = Path(workdir)
                model = root / "model.onnx"
                _make_model(model, weights=weights)
                if directory:
                    (root / trace).mkdir()
                original = (root / weights).read_bytes()
                with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                    main(
                        [
                            "benchmark",
                            str(model),
                            "--mode",
                            "forward",
                            "--threads",
                            "1",
                            "--no-compare",
                            "--quiet",
                            "--profile",
                            str(root / "tiny"),
                        ]
                    )
                expected = "is a directory" if directory else "must not overwrite the model"
                self.assertIn(expected, stderr.getvalue())
                self.assertEqual((root / weights).read_bytes(), original)

    def test_output_must_not_overwrite_the_profile_workbook(self):
        _require_native_runtime()
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "model.onnx"
            _make_model(model)
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                main(
                    [
                        "benchmark",
                        str(model),
                        "--mode",
                        "forward",
                        "--threads",
                        "1",
                        "--no-compare",
                        "--quiet",
                        "--profile",
                        str(root / "tiny"),
                        "--output",
                        str(root / "tiny.xlsx"),
                    ]
                )
            self.assertIn("--output must not overwrite the profile workbook", stderr.getvalue())
            self.assertFalse((root / "tiny.xlsx").exists())

    def test_iter_trace_streams_records_across_chunks(self):
        records = [
            {"cat": "Node", "name": "n" * 40, "ts": i, "args": {"k": [i, "]"]}} for i in range(5)
        ]
        with TemporaryDirectory() as workdir:
            path = Path(workdir) / "trace.json"
            path.write_text(
                "[\n" + ",\n".join(json.dumps(record) for record in records) + "\n]\n",
                encoding="utf-8",
            )
            # Chunks shorter than a record force records to span several reads.
            self.assertEqual(list(iter_trace(path, chunk_size=7)), records)
            self.assertEqual(list(iter_trace(path)), records)
            path.write_text("[]", encoding="utf-8")
            self.assertEqual(list(iter_trace(path, chunk_size=1)), [])
            for text in ("[" + json.dumps(records[0]), '{"cat": "Node"}', "[{bad}]"):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        list(iter_trace(path, chunk_size=4))

    def test_profile_report_splits_long_profiles(self):
        trace = [
            {"cat": "Node", "name": str(i), "ts": i, "dur": 1, "tid": 0, "args": {"a": i}}
            for i in range(5)
        ]
        row = {
            "mode": "forward",
            "device": "cpu",
            "backend": "onnx-light-cpu",
            "runner": "step",
            "threads": 1,
            "warmup": 0,
            "repeat": 1,
            "new_tokens": 1,
        }
        limit = profile_report._MAX_SHEET_ROWS
        with TemporaryDirectory() as workdir:
            profile = Path(workdir) / "trace.json"
            profile.write_text(json.dumps(trace), encoding="utf-8")
            profile_report._MAX_SHEET_ROWS = 2
            try:
                written = write_profile_report(
                    Path(workdir) / "tiny", [{**row, "profile": str(profile)}]
                )
            finally:
                profile_report._MAX_SHEET_ROWS = limit
            sheets = load_workbook(written[0]).worksheets
            self.assertEqual(
                [sheet.title for sheet in sheets],
                ["profiles", *(f"forward-cpu-ol-step-t1{suffix}" for suffix in ("", "-2", "-3"))],
            )
            parts = [list(sheet.values) for sheet in sheets[1:]]
            for part in parts:
                self.assertEqual(part[0], ("cat", "name", "ts", "dur", "tid", "a"))
            self.assertEqual(
                [values[2] for part in parts for values in part[1:]], [0, 1, 2, 3, 4]
            )

    def test_profile_sheet_names(self):
        row = {
            "mode": "generate",
            "device": "cuda",
            "backend": "onnxruntime-genai",
            "runner": "generation-state",
            "threads": 128,
        }
        self.assertEqual(_sheet_name(row), "generate-cuda-genai-state-t128")
        self.assertEqual(_sheet_name(row, 12), "generate-cuda-genai-state-t1-12")

    def test_memory_curve_places_onnx_light_samples_at_node_end(self):
        def node(ts, dur, used):
            return {"cat": "Node", "ts": ts, "dur": dur, "args": {"mem_bytes_in_use": used}}

        # A Loop node ends after its body node, which recorded memory first.
        nodes = [node(0, 10, 3 * 2**20), node(2, 3, 2**20)]
        session = {"cat": "Session", "name": "repeat 0", "ts": 0, "dur": 10}
        self.assertEqual(
            [point[:2] for point in memory_curve([session, *nodes], 0)],
            [(0.005, 1.0), (0.01, 3.0)],
        )
        self.assertEqual(
            [point[:2] for point in memory_curve(nodes, 0)],
            [(0.0, 3.0), (0.002, 1.0), (0.01, 1.0)],
        )

    def test_profile_prefix_must_not_be_a_directory(self):
        with TemporaryDirectory() as workdir:
            for value in (workdir, f"{workdir}/profiles/"):
                with self.subTest(value=value), redirect_stderr(StringIO()) as stderr:
                    with self.assertRaises(SystemExit):
                        _build_parser().parse_args(["benchmark", "--profile", value])
                    self.assertIn("expected a file name prefix", stderr.getvalue())

    def test_profile_staging_leaves_no_directory_behind(self):
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            path = root / "trace.json"
            self.assertEqual(json.loads(_Profile(path, root, "cpu").save().read_text()), [])
            path.unlink()
            # A destination turned into a directory makes the publication fail.
            path.mkdir()
            with self.assertRaises(OSError):
                _Profile(path, root, "cpu").save()
            self.assertEqual(list(root.iterdir()), [path])

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime"), "onnxruntime is not available")
    def test_excel_report_includes_baseline_and_numeric_speedups(self):
        _require_native_runtime()

        with TemporaryDirectory() as workdir:
            root = Path(workdir).resolve()
            model = root / "model.onnx"
            report = root / "benchmark.xlsx"
            _make_model(model)
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "onnx_light",
                    "benchmark",
                    model.name,
                    "--mode",
                    "forward",
                    "--threads",
                    "1",
                    "--prompt-length",
                    "3",
                    "--repeat",
                    "1",
                    "--warmup",
                    "0",
                    "--quiet",
                    "--output",
                    report.name,
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Speedup (onnxruntime [step] / onnx-light-cpu [step])", result.stdout)
            self.assertEqual(result.stdout.splitlines()[-1], f"benchmark: wrote {report}")
            workbook = load_workbook(report, read_only=True)
            try:
                rows = workbook["benchmark"].values
                columns = next(rows)
                records = [dict(zip(columns, row, strict=True)) for row in rows]
            finally:
                workbook.close()
            self.assertEqual(
                [row["backend"] for row in records], ["onnxruntime", "onnx-light-cpu"]
            )
            baseline, native = records
            self.assertEqual(native["comparison_backend"], "onnxruntime")
            self.assertIs(native["tokens_match"], True)
            for phase, latency in (("prefill", "prefill_ms"), ("decode", "decode_ms_per_token")):
                self.assertIsNone(baseline[f"{phase}_speedup"])
                self.assertAlmostEqual(
                    native[f"{phase}_speedup"], baseline[latency] / native[latency]
                )

    def test_report_rejects_invalid_destination_before_loading_model(self):
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            directory = root / "directory.xlsx"
            directory.mkdir()
            for report, reason in (
                (directory, "destination is a directory"),
                (root / "missing" / "benchmark.csv", "parent directory must exist"),
            ):
                with self.subTest(report=report):
                    with (
                        redirect_stderr(StringIO()) as stderr,
                        redirect_stdout(StringIO()) as stdout,
                        self.assertRaises(SystemExit) as exc,
                    ):
                        main(
                            [
                                "benchmark",
                                str(root / "missing.onnx"),
                                "--quiet",
                                "-o",
                                str(report),
                            ]
                        )
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("--output", stderr.getvalue())
                    self.assertIn(str(report), stderr.getvalue())
                    self.assertIn(reason, stderr.getvalue())
                    self.assertEqual(stdout.getvalue(), "")

    def test_cuda_options_are_validated_before_loading_model(self):
        for options, message in (
            (["--device", "cpu", "--no-optimize-cuda"], "CUDA options require"),
            (
                ["--arena-retention", "run_peak", "--arena-retention-mib", "1"],
                "not allowed with argument",
            ),
            (["--device", "cpu", "--last-token-logits"], "CUDA options require"),
            (
                ["--device", "cuda", "--no-optimize-cuda", "--last-token-logits"],
                "--last-token-logits cannot be combined with --no-optimize-cuda",
            ),
        ):
            with self.subTest(options=options):
                with (
                    redirect_stderr(StringIO()) as stderr,
                    redirect_stdout(StringIO()),
                    self.assertRaises(SystemExit) as exc,
                ):
                    main(["benchmark", "missing.onnx", "--quiet", *options])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(message, stderr.getvalue())

    def test_frozen_arena_requires_warmup_before_loading_model(self):
        for device in ("cpu", "cuda"):
            with (
                self.subTest(device=device),
                redirect_stderr(StringIO()) as stderr,
                self.assertRaises(SystemExit) as exc,
            ):
                main(
                    [
                        "benchmark",
                        "missing.onnx",
                        "--device",
                        device,
                        "--arena-retention",
                        "frozen",
                        "--warmup",
                        "0",
                        "--quiet",
                    ]
                )
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("frozen requires --warmup of at least 1", stderr.getvalue())

    def test_frozen_cpu_benchmarks_reuse_the_warmed_arenas(self):
        _require_native_runtime()
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "model.onnx"
            _make_model(model, token_shift=2)
            info = _model_info(model)
            args = _build_parser().parse_args(
                [
                    "benchmark",
                    str(model),
                    "--arena-retention",
                    "frozen",
                    "--prompt-length",
                    "1",
                    "--new-tokens",
                    "3",
                    "--second-prompt-length",
                    "2",
                    "--warmup",
                    "2",
                    "--repeat",
                    "2",
                    "--quiet",
                ]
            )
            # The model selects the input token shifted by 2, so the second turn
            # starts from the last token of the second prompt.
            last = int(_second_prompt(info.vocab_size, 2)[0, -1])
            second_turn = [(last + 2) % 4, last, (last + 2) % 4]
            for mode, runner, tokens in (
                ("forward", "step", [2, 0]),
                ("generate", "generation-state", [2, 0, 2]),
                ("generate", "pipeline", [2, 0, 2]),
                ("second-prompt", "generation-state", [2, 0, 2, *second_turn]),
                ("second-prompt", "pipeline", [2, 0, 2, *second_turn]),
            ):
                with self.subTest(mode=mode, runner=runner):
                    result = _measure_variant(
                        _Variant("onnx-light-cpu", runner),
                        mode,
                        "cpu",
                        model,
                        info,
                        root,
                        1,
                        args,
                    )
                    self.assertEqual(result["tokens"], tokens)

    @unittest.skipUnless(os.name == "posix", "Requires POSIX directory permissions")
    def test_report_write_error_names_destination_and_exits_nonzero(self):
        _require_native_runtime()
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "model.onnx"
            _make_model(model)
            output_dir = root / "reports"
            output_dir.mkdir()
            report = output_dir / "benchmark.xlsx"
            output_dir.chmod(0o555)
            try:
                if os.access(output_dir, os.W_OK):
                    self.skipTest("Directory is writable despite its permissions")
                with (
                    redirect_stderr(StringIO()) as stderr,
                    redirect_stdout(StringIO()) as stdout,
                    self.assertRaises(SystemExit) as exc,
                ):
                    main(
                        [
                            "benchmark",
                            str(model),
                            "--mode",
                            "forward",
                            "--threads",
                            "1",
                            "--repeat",
                            "1",
                            "--warmup",
                            "0",
                            "--quiet",
                            "--no-compare",
                            "--output",
                            str(report),
                        ]
                    )
                self.assertEqual(exc.exception.code, 1)
                self.assertIn(f"could not write --output {report}", stderr.getvalue())
                self.assertNotIn("benchmark: wrote", stdout.getvalue())
                self.assertFalse(report.exists())
            finally:
                output_dir.chmod(0o755)

    def test_report_rejects_invalid_extension_and_model_weight_destination(self):
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
            main(["benchmark", "missing.onnx", "--output", "benchmark.txt"])
        self.assertIn("output filename ending in .csv or .xlsx", stderr.getvalue())
        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            weights = model.with_name("weights.csv")
            _make_model(model, weights=weights.name)
            original = weights.read_bytes()
            with (
                redirect_stderr(StringIO()) as stderr,
                redirect_stdout(StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(["benchmark", str(model), "--output", str(weights), "--quiet"])
            self.assertIn(
                "must not overwrite the model or its external weights", stderr.getvalue()
            )
            self.assertEqual(weights.read_bytes(), original)

    def test_cpu_baselines_generate_the_same_tokens(self):
        _require_native_runtime()
        for mode, reference_variant, native_runner, package in (
            ("forward", _Variant("onnxruntime", "step"), "step", "onnxruntime"),
            (
                "generate",
                _Variant("onnxruntime-genai", "generator"),
                "generation-state",
                "onnxruntime_genai",
            ),
            (
                "second-prompt",
                _Variant("onnxruntime-genai", "generator"),
                "generation-state",
                "onnxruntime_genai",
            ),
        ):
            if importlib.util.find_spec(package) is None:
                continue
            with self.subTest(mode=mode), TemporaryDirectory() as workdir:
                root = Path(workdir)
                model = root / "model.onnx"
                _make_model(model, token_shift=2)
                info = _model_info(model)
                args = _build_parser().parse_args(
                    [
                        "benchmark",
                        str(model),
                        "--prompt-length",
                        "1",
                        "--repeat",
                        "1",
                        "--warmup",
                        "0",
                        "--new-tokens",
                        "3",
                        "--second-prompt-length",
                        "2",
                        "--quiet",
                    ]
                )
                reference = _measure_variant(
                    reference_variant, mode, "cpu", model, info, root, 1, args
                )
                native = _measure_variant(
                    _Variant("onnx-light-cpu", native_runner),
                    mode,
                    "cpu",
                    model,
                    info,
                    root,
                    1,
                    args,
                )
                self.assertNotIn("unsupported", reference)
                # The model selects the input token shifted by 2, so the second turn
                # starts from the last token of the second prompt.
                last = int(_second_prompt(info.vocab_size, 2)[0, -1])
                expected = {
                    "forward": [2, 0],
                    "generate": [2, 0, 2],
                    "second-prompt": [2, 0, 2, (last + 2) % 4, last, (last + 2) % 4],
                }[mode]
                self.assertEqual(native["tokens"], expected)
                self.assertEqual(native["tokens"], reference["tokens"])

    def _require_torch_cuda(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch is not available")
        import torch

        if not torch.cuda.is_available():
            self.skipTest("PyTorch has no CUDA device")
        return torch

    def _require_cuda(self):
        _require_native_runtime()
        if importlib.util.find_spec("onnx_light_cuda") is None:
            self.skipTest("onnx-light-cuda is not available")
        import onnx_light_cuda

        if not onnx_light_cuda.device_count():
            self.skipTest("No CUDA device is available")
        self._require_torch_cuda()
        return onnx_light_cuda

    def test_cuda_forward_and_generate(self):
        self._require_cuda()
        with TemporaryDirectory() as workdir:
            model = Path(workdir) / "model.onnx"
            report = model.with_suffix(".csv")
            _make_model(model)
            with redirect_stdout(StringIO()) as stdout:
                main(
                    [
                        "benchmark",
                        str(model),
                        "--device",
                        "all",
                        "--register",
                        "onnx_light_cuda",
                        "--threads",
                        "1",
                        "--repeat",
                        "1",
                        "--warmup",
                        "1",
                        "--prompt-length",
                        "3",
                        "--new-tokens",
                        "3",
                        "--second-prompt-length",
                        "2",
                        "--no-compare",
                        "--quiet",
                        "--output",
                        str(report),
                    ]
                )
            text = stdout.getvalue()
            forward, generate = text.split("\ngenerate:", 1)
            generate, second = generate.split("\nsecond-prompt:", 1)
            self.assertEqual(forward.count("\nforward:"), 1)
            self.assertIn("full-prompt prefill + one single-token decode pass", forward)
            self.assertNotIn("new tokens per run", forward)
            self.assertIn("3 new tokens per run (1 from prefill + 2 from decode)", generate)
            self.assertIn("Decode (ms/token)", forward)
            self.assertIn("Decode (ms/token)", generate)
            for device in ("cpu", "cuda"):
                self.assertRegex(forward, rf"(?m)^{device}\s+1\s+onnx-light-{device}\s+step\b")
                for section in (generate, second):
                    self.assertRegex(
                        section, rf"(?m)^{device}\s+1\s+onnx-light-{device}\s+pipeline\b"
                    )
            self.assertIn("then a 2-token second prompt and 3 new tokens", second)
            with report.open(encoding="utf-8", newline="") as stream:
                records = list(csv.DictReader(stream))
            self.assertCountEqual(
                [(row["mode"], row["device"], row["backend"], row["runner"]) for row in records],
                [
                    ("forward", "cpu", "onnx-light-cpu", "step"),
                    ("forward", "cuda", "onnx-light-cuda", "step"),
                    ("generate", "cpu", "onnx-light-cpu", "generation-state"),
                    ("generate", "cpu", "onnx-light-cpu", "pipeline"),
                    ("generate", "cuda", "onnx-light-cuda", "step"),
                    ("generate", "cuda", "onnx-light-cuda", "pipeline"),
                    ("second-prompt", "cpu", "onnx-light-cpu", "generation-state"),
                    ("second-prompt", "cpu", "onnx-light-cpu", "pipeline"),
                    ("second-prompt", "cuda", "onnx-light-cuda", "step"),
                    ("second-prompt", "cuda", "onnx-light-cuda", "pipeline"),
                ],
            )
            for mode, new_tokens, second_length in (
                ("generate", "3", ""),
                ("second-prompt", "6", "2"),
            ):
                pipeline = next(
                    row
                    for row in records
                    if row["mode"] == mode
                    and row["device"] == "cuda"
                    and row["runner"] == "pipeline"
                )
                self.assertEqual(pipeline["new_tokens"], new_tokens)
                self.assertEqual(pipeline["second_prompt_length"], second_length)
                self.assertEqual(pipeline["comparison_runner"], "step")
                self.assertEqual(pipeline["tokens_match"], "True")
                self.assertEqual(pipeline["status"], "completed")

    def test_cuda_pipeline_uses_its_decode_stage_when_present(self):
        self._require_cuda().register_kernels()
        import torch

        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            prefill, decode = root / "prefill.onnx", root / "decode.onnx"
            _make_model(prefill)
            _make_model(decode, weights="decode.bin", token_shift=2)
            pipeline = PipelineProto(
                prefill=load(str(prefill), load_external_data=False),
                decode=load(str(decode), load_external_data=False),
            )
            args = _build_parser().parse_args(["benchmark", str(prefill), "--device", "cuda"])
            runner = _cuda_pipeline_runner(pipeline, root, _model_info(prefill), 1, args)
            prompt = torch.arange(2, device="cuda:0").reshape(1, 2)
            for _ in range(2):
                timings, tokens = runner.run(prompt, 3)
                self.assertEqual(len(timings), 3)
                self.assertTrue(all(token.device == prompt.device for token in tokens))
                self.assertEqual(runner.finish(tokens), [2, 0, 2])
            _, tokens = runner.run(torch.full_like(prompt, 4), 2)
            with self.assertRaisesRegex(ValueError, "Gather index out of bounds"):
                runner.finish(tokens)

    def test_ort_missing_kernel_is_unsupported(self):
        import_or_skip("onnxruntime")
        ml_dtypes = import_or_skip("ml_dtypes")
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "model.onnx"
            _make_model(model, ml_dtypes.bfloat16)
            args = _build_parser().parse_args(
                ["benchmark", str(model), "--warmup", "0", "--repeat", "1", "--quiet"]
            )
            result = _measure_variant(
                _Variant("onnxruntime", "step"),
                "forward",
                "cpu",
                model,
                _model_info(model),
                root,
                1,
                args,
            )
            self.assertIn("NOT_IMPLEMENTED", result["unsupported"])
            self.assertNotIn("prefill_ms", result)

    def test_ort_cuda_distinguishes_shape_metadata_from_host_transfers(self):
        torch = self._require_torch_cuda()
        if importlib.util.find_spec("onnxruntime") is None:
            self.skipTest("ONNX Runtime is not available")
        import onnxruntime

        if (
            "CUDAExecutionProvider" not in onnxruntime.get_available_providers()
            or not hasattr(onnxruntime.OrtValue, "from_dlpack")
            or not hasattr(onnxruntime.OrtValue, "__dlpack__")
            or not hasattr(onnxruntime.InferenceSession, "get_input_memory_infos")
            or not hasattr(onnxruntime.InferenceSession, "get_output_memory_infos")
        ):
            self.skipTest("ONNX Runtime with CUDA, DLPack and device placement APIs is required")
        if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            self.skipTest("PyTorch CUDA profiling is not available")
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "model.onnx"
            _make_model(model)
            info = _model_info(model)
            base = load(model)
            base.graph.node[1].CopyFrom(
                oh.make_node("MatMul", ["hidden", "weight"], ["raw_logits"])
            )
            shape_model = ModelProto()
            shape_model.CopyFrom(base)
            shape_model.graph.initializer.extend(
                [
                    oh.make_tensor("axis0", TensorProto.INT64, [1], [0]),
                    oh.make_tensor("one", TensorProto.INT64, [], [1]),
                ]
            )
            shape_model.graph.node.extend(
                [
                    oh.make_node(
                        "Shape", ["past_key_values.0.key"], ["past_length"], start=2, end=3
                    ),
                    oh.make_node("Squeeze", ["past_length", "axis0"], ["start"]),
                    oh.make_node("Shape", ["attention_mask"], ["total_length"], start=1, end=2),
                    oh.make_node("Squeeze", ["total_length", "axis0"], ["stop"]),
                    oh.make_node("Range", ["start", "stop", "one"], ["positions"]),
                    oh.make_node("Unsqueeze", ["positions", "axes"], ["positions_2d"]),
                    oh.make_node("Cast", ["positions_2d"], ["bias"], to=TensorProto.FLOAT),
                    oh.make_node("Add", ["raw_logits", "bias"], ["logits"]),
                ]
            )
            shape_path = root / "shape.onnx"
            save(shape_model, shape_path)
            base.graph.node.extend(
                [
                    oh.make_node("Cast", ["raw_logits"], ["strings"], to=TensorProto.STRING),
                    oh.make_node("Cast", ["strings"], ["numeric_logits"], to=TensorProto.FLOAT),
                    oh.make_node("Relu", ["numeric_logits"], ["logits"]),
                ]
            )
            transfer_path = root / "transfers.onnx"
            save(base, transfer_path)

            def measure(path, warmup):
                args = _build_parser().parse_args(
                    [
                        "benchmark",
                        str(path),
                        "--device",
                        "cuda",
                        "--warmup",
                        str(warmup),
                        "--repeat",
                        "1",
                        "--prefill-length",
                        "8",
                        "--quiet",
                    ]
                )
                return _measure_variant(
                    _Variant("onnxruntime", "step"), "forward", "cuda", path, info, root, 1, args
                )

            result = measure(shape_path, 1)
            self.assertNotIn("unsupported", result)
            self.assertGreater(result["prefill_ms"], 0)
            self.assertGreater(result["decode_ms_per_token"], 0)
            first = result["tokens"][0]
            self.assertEqual(result["tokens"], [(first + i) % 4 for i in range(2)])

            result = measure(transfer_path, 0)
            self.assertIn("unsupported", result)
            self.assertIn("transferred tensors between CPU and CUDA", result["unsupported"])
            self.assertNotIn("prefill_ms", result)

    def test_native_fp16_generation_and_pipeline_restart(self):
        _require_native_runtime()
        with TemporaryDirectory() as workdir:
            root = Path(workdir)
            model = root / "model.onnx"
            _make_model(model, numpy.float16)
            info = _model_info(model)
            prompt = numpy.array([[0, 1]], dtype=numpy.int64)
            for pipeline in (None, root / "model.pipeline"):
                with self.subTest(pipeline=pipeline):
                    runner = _GenerationRunner(
                        model,
                        info,
                        1,
                        pipeline,
                        Namespace(arena_retention="run_peak", arena_retention_mib=None),
                    )
                    for _ in range(2):
                        timings, tokens = runner.run(prompt, 3)
                        self.assertEqual(tokens, [2, 3, 0])
                        self.assertEqual(len(timings), 3)

    def test_genai_external_paths_must_stay_inside_model_directory(self):
        from dataclasses import replace

        with TemporaryDirectory() as workdir:
            root = Path(workdir).resolve()
            workspace = root / "nested" / "workspace"
            model_dir = workspace / "export"
            model_dir.mkdir(parents=True)
            alias = root / "alias"
            alias.symlink_to(workspace, target_is_directory=True)
            model = alias / "export" / "model.onnx"
            _make_model(model)
            info = _model_info(model)
            (model.parent / "outside.bin").symlink_to(root / "outside.bin")
            (root / "outside.bin").touch()
            for location in (
                "../outside.bin",
                str(root / "outside.bin"),
                "outside.bin",
                "genai_config.json",
            ):
                with self.subTest(location=location):
                    folder = root / "invalid-stage"
                    with self.assertRaises(ValueError):
                        _genai_directory(
                            model, folder, replace(info, external_data=(location,)), 1, 5
                        )
                    self.assertFalse(folder.exists())
            stage = alias / "stage"
            _genai_directory(model, stage, info, 1, 5)
            self.assertEqual((stage / model.name).resolve(strict=True), model_dir / model.name)
            self.assertEqual(
                (stage / "weights.bin").resolve(strict=True), model_dir / "weights.bin"
            )


if __name__ == "__main__":
    unittest.main()
