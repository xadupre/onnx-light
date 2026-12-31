# SPDX-License-Identifier: Apache-2.0
"""Benchmarks LLM prefill and decode with the native runtime."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from itertools import chain, groupby
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import perf_counter, time_ns
from typing import Callable, Literal, TypedDict

from ._benchmark_export import (
    EXAMPLE_MODEL_ID,
    add_model_arguments,
    check_model_arguments,
    resolve_model,
)
from ._profile_report import chart_path, workbook_path, write_profile_report
from ._tabular_report import CellValue, append_excel_rows, write_csv

_CACHE_INPUT = re.compile(r"past_key_values\.(\d+)\.(key|value)")
_CROSS_INPUT = re.compile(r"cross_key_values\.(\d+)\.(key|value)")
_WHISPER_ENCODER_FRAMES = 1500
_TOKEN_INPUTS = {"input_ids", "attention_mask", "position_ids"}
# Inputs produced by an earlier pipeline stage and constant for a sequence.
_CONSTANT_INPUTS = {"image_features"}
_ARENA_RETENTION_POLICIES = ("unbounded", "shrink_after_run", "run_peak", "frozen")
# Seeds the second prompt so that it differs from the first one.
_SECOND_PROMPT_SEED = 43


@dataclass(frozen=True)
class _Cache:
    output: str
    shape: tuple[int, int, int, int]
    dtype: int


@dataclass(frozen=True)
class _ModelInfo:
    vocab_size: int
    layers: int
    caches: dict[str, _Cache]
    token_inputs: set[str]
    heads: int
    external_data: tuple[str, ...]
    opset: int
    constants: dict[str, tuple[tuple[int, ...], int]] = field(default_factory=dict)


@dataclass(frozen=True)
class _Variant:
    backend: str
    runner: Literal["step", "generation-state", "pipeline", "generator"]

    @property
    def label(self) -> str:
        return f"{self.backend} [{self.runner}]"


class _MeasureResult(TypedDict, total=False):
    unsupported: str
    prefill_ms: float
    decode_ms_per_token: float
    tokens: list[int]
    profile: str


def _progress(verbose, message, *, level=1):
    if verbose >= level:
        print(f"[onnx-light benchmark] {message}", file=sys.stderr, flush=True)


def _profile_path(prefix: Path, mode: str, device: str, variant: _Variant, threads: int) -> Path:
    """Returns the profile file of one experiment, distinguished by all its settings."""
    name = f"{prefix.name}-{mode}-{device}-{variant.backend}-{variant.runner}-t{threads}.json"
    return prefix.with_name(name)


class _Profile:
    """Records one experiment, warm-up and timed runs included, into a single trace file.

    ONNX Runtime and GenAI write their own profiles into ``staging`` (moved to ``path``
    by :meth:`save`). onnx-light runtime contexts record node events converted
    into the same Chrome trace format.
    """

    def __init__(self, path: Path, staging: Path, provider: str):
        self.path = path
        self.staging = staging
        self.provider = provider
        self.contexts: list = []
        self.events: list = []
        self.runs: list[tuple[str, int, int]] = []
        self.finish: Callable[[], str | os.PathLike] | None = None

    def watch(self, context):
        """Records the node events of ``context``."""
        self.contexts.append(context)
        return context

    def collect(self):
        """Moves the node events recorded so far out of the watched contexts."""
        from ..onnx_py._onnxpykernels import runtime

        run_node = runtime.RuntimeEventAction.kRunNode
        for index, context in enumerate(self.contexts):
            self.events.extend(
                (index, event) for event in context.events() if event.action == run_node
            )
            context.clear_events()

    def run(self, label, call):
        """Calls ``call`` and records it as one run of the trace."""
        if not self.runs:
            # Drops events recorded while loading weights.
            for context in self.contexts:
                context.clear_events()
        started = time_ns()
        result = call()
        ended = time_ns()
        self.collect()
        self.runs.append((label, started, ended))
        return result

    def save(self) -> Path:
        """Writes the trace and returns its path."""
        return self.publish(self.stage())

    def publish(self, staged: Path) -> Path:
        """Moves a staged trace to its destination, which must not be a directory."""
        try:
            staged.replace(self.path)
        except BaseException:
            self.discard(staged)
            raise
        staged.parent.rmdir()
        return self.path

    @staticmethod
    def discard(staged: Path) -> None:
        """Removes a staged trace and its private directory."""
        shutil.rmtree(staged.parent)

    def stage(self) -> Path:
        """Ends profiling and writes the trace in a private directory beside its destination.

        The directory lives until :meth:`publish` or :meth:`discard`.
        """
        staged = (
            Path(mkdtemp(prefix=".onnx-light-profile-", dir=self.path.parent)) / self.path.name
        )
        try:
            self.write(staged)
        except BaseException:
            self.discard(staged)
            raise
        return staged

    def write(self, staged: Path) -> None:
        """Ends profiling and writes the trace into ``staged``."""
        if self.finish is not None:
            shutil.move(self.finish(), staged)
            return
        origin = min((started for _, started, _ in self.runs), default=0)
        pid = os.getpid()

        def span(category, name, start_ns, duration_ns, tid, args):
            return {
                "cat": category,
                "pid": pid,
                "tid": tid,
                "dur": duration_ns / 1000,
                "ts": (start_ns - origin) / 1000,
                "ph": "X",
                "name": name,
                "args": args,
            }

        def records():
            for label, started, ended in self.runs:
                yield span("Session", label, started, ended - started, 0, {})
            for context_index, event in self.events:
                yield node(context_index, event)

        def node(context_index, event):
            args = {
                "op_name": event.op_type,
                "domain": event.op_domain,
                "provider": self.provider,
                "node_index": event.node_index,
                "inputs": list(event.inputs),
                "outputs": list(event.outputs),
                "input_type_shape": _type_shapes(event.input_types, event.input_shapes),
                "output_type_shape": _type_shapes(event.output_types, event.output_shapes),
                "input_size": event.input_bytes,
                "output_size": event.output_bytes,
                # The arena-wide counter includes the outputs written to the
                # I/O arenas; the allocator-only counters are kept apart.
                "mem_bytes_in_use": event.arena_allocated_bytes,
                "mem_in_use_delta": event.arena_allocated_bytes
                - event.start_arena_allocated_bytes,
                "mem_allocator_bytes_in_use": event.allocated_bytes,
                "mem_allocator_in_use_delta": event.allocated_bytes - event.start_allocated_bytes,
                "mem_allocator_in_use_peak": event.peak_bytes,
                "mem_arena_held": event.reserved_bytes,
                "threads": event.cpu_effective_threads,
                "thread_scheduling_stats": event.thread_statistics.as_dict(),
            }
            if event.subgraph_attr_name:
                args["subgraph"] = f"{event.subgraph_node_index}:{event.subgraph_attr_name}"
            return span(
                "Node",
                f"{event.node_name or f'{event.op_type}_{event.node_index}'}_kernel_time",
                event.timestamp_ns,
                event.duration_ns,
                context_index,
                args,
            )

        # One record per line, as ONNX Runtime writes its profiles, streamed
        # so that the serialized trace is never held in memory.
        with staged.open("w", encoding="utf-8") as stream:
            stream.write("[")
            separator = "\n"
            for record in records():
                stream.write(separator)
                stream.write(json.dumps(record))
                separator = ",\n"
            stream.write("\n]\n")
        self.events.clear()


def _type_shapes(types, shapes):
    """Returns ``[{"float": [1, 4]}, ...]`` as ONNX Runtime profiles do, ``{}`` for no tensor."""
    from ..onnx import TensorProto

    return [
        {TensorProto.DataType(dtype).name.lower(): list(shape)} if dtype else {}
        for dtype, shape in zip(types, shapes, strict=True)
    ]


def _model_info(path):
    from ..__main__ import _optimization_tensors
    from ..onnx import TensorProto, load

    model = load(str(path), load_external_data=False)
    graph = model.graph
    inputs = {value.name: value.type for value in graph.input}
    outputs = {value.name: value.type for value in graph.output}
    float_types = (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16)
    if "input_ids" not in inputs or "logits" not in outputs:
        raise ValueError("Expected input_ids and logits.")
    token_inputs = _TOKEN_INPUTS.intersection(inputs)
    for name in token_inputs:
        tensor = inputs[name].tensor_type
        if tensor.elem_type != TensorProto.INT64 or len(tensor.shape.dim) != 2:
            raise ValueError(f"{name} must be a rank-two INT64 tensor.")
    logits = outputs["logits"].tensor_type
    dims = logits.shape.dim
    if logits.elem_type not in float_types or len(dims) not in (2, 3) or dims[-1].dim_value <= 0:
        raise ValueError("Expected floating-point logits with a static positive vocabulary size.")

    caches = {}
    layers = {}
    constants: dict[str, tuple[tuple[int, ...], int]] = {}
    for name, value in inputs.items():
        if name in token_inputs:
            continue
        if name in _CONSTANT_INPUTS:
            tensor = value.tensor_type
            if tensor.elem_type not in float_types or len(tensor.shape.dim) != 3:
                raise ValueError(f"{name} must be a rank-three floating-point tensor.")
            # Text-only benchmark: no image rows.
            if tensor.shape.dim[2].dim_value <= 0:
                raise ValueError(f"{name} must have a static positive hidden size.")
            constants[name] = ((1, 0, tensor.shape.dim[2].dim_value), tensor.elem_type)
            continue
        cross = _CROSS_INPUT.fullmatch(name)
        if cross is not None:
            # Constant per-sequence input produced by the encoder stage (Whisper).
            tensor = value.tensor_type
            if tensor.elem_type not in float_types or len(tensor.shape.dim) != 4:
                raise ValueError(f"{name} must be a rank-four floating-point tensor.")
            # dim_value is None for a symbolic dimension; an explicit zero is kept.
            _, cross_heads, frames, width = (dim.dim_value for dim in tensor.shape.dim)
            if cross_heads is None or width is None or min(cross_heads, width) <= 0:
                raise ValueError(f"{name} must have a static positive head count and size.")
            if frames is None:
                frames = _WHISPER_ENCODER_FRAMES
            elif frames < 0:
                raise ValueError(f"{name} must not have a negative number of encoder frames.")
            constants[name] = ((1, cross_heads, frames, width), tensor.elem_type)
            continue
        match = _CACHE_INPUT.fullmatch(name)
        if match is None:
            raise ValueError(f"Unsupported model input: {name}")
        layer, kind = match.groups()
        present = f"present.{layer}.{kind}"
        tensor = value.tensor_type
        shape = tensor.shape.dim
        if (
            tensor.elem_type not in float_types
            or len(shape) != 4
            or min(shape[1].dim_value, shape[3].dim_value) <= 0
            or present not in outputs
            or outputs[present].tensor_type.elem_type != tensor.elem_type
        ):
            raise ValueError(f"Invalid cache input {name} or matching output {present}.")
        caches[name] = _Cache(
            present, (1, shape[1].dim_value, 0, shape[3].dim_value), tensor.elem_type
        )
        layers.setdefault(layer, set()).add(kind)
    if not layers or any(kinds != {"key", "value"} for kinds in layers.values()):
        raise ValueError("Expected past key and value inputs for every cache layer.")
    heads = next(iter(caches.values())).shape[1]
    for node in graph.node:
        if node.op_type in ("Attention", "GroupQueryAttention", "MultiHeadAttention"):
            for attribute in node.attribute:
                if attribute.name in ("q_num_heads", "num_heads"):
                    heads = attribute.i
            break
    external_data = {
        entry.value
        for tensor in _optimization_tensors(model)
        for entry in tensor.external_data
        if entry.key == "location"
    }
    opset = next(
        (entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")), 0
    )
    return _ModelInfo(
        dims[-1].dim_value,
        len(layers),
        caches,
        token_inputs,
        heads,
        tuple(sorted(external_data)),
        opset,
        constants,
    )


def _empty_caches(info):
    import numpy
    import onnx_light.onnx.helper as oh

    return {
        name: numpy.empty(cache.shape, dtype=oh.tensor_dtype_to_np_dtype(cache.dtype))
        for name, cache in info.caches.items()
    }


def _constant_inputs(info):
    """Returns zero-filled placeholders, so that results are finite and reproducible."""
    import numpy
    import onnx_light.onnx.helper as oh

    return {
        name: numpy.zeros(shape, dtype=oh.tensor_dtype_to_np_dtype(dtype))
        for name, (shape, dtype) in info.constants.items()
    }


def _genai_directory(
    model, folder, info, threads, total_length, profile_prefix=None, device="cpu"
):
    """Stages the model and its external data for the GenAI decoder."""
    model_dir = model.parent.resolve(strict=True)
    paths = {}
    for name in (model.name, *info.external_data):
        relative = Path(name)
        if (
            relative.is_absolute()
            or relative.drive
            or "\\" in name
            or ".." in relative.parts
            or relative in (Path("."), Path("genai_config.json"))
            or relative in paths
        ):
            raise ValueError(f"Invalid or conflicting GenAI model artifact path: {name!r}.")
        target = (model_dir / relative).resolve(strict=True)
        if not target.is_relative_to(model_dir) or not target.is_file():
            raise ValueError(f"GenAI artifact {name!r} must be a file inside {model_dir}.")
        paths[relative] = target
    if any(parent in paths for relative in paths for parent in relative.parents):
        raise ValueError("GenAI model artifact paths overlap.")
    folder.mkdir()
    folder = folder.resolve(strict=True)
    for relative, target in paths.items():
        link = folder / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link_target = (
            target if target.drive != link.drive else os.path.relpath(target, link.parent)
        )
        link.symlink_to(link_target)

    cache_shapes = {(cache.shape[1], cache.shape[3]) for cache in info.caches.values()}
    if len(cache_shapes) != 1:
        raise ValueError("GenAI requires the same cache head count and size in every layer.")
    kv_heads, head_size = next(iter(cache_shapes))
    session_options = {
        "log_id": "onnxruntime-genai",
        "intra_op_num_threads": threads,
        "provider_options": [{"cuda": {"device_id": "0"}}] if device == "cuda" else [],
    }
    if profile_prefix is not None:
        session_options["enable_profiling"] = str(profile_prefix)
    config = {
        "model": {
            "bos_token_id": 0,
            "context_length": total_length,
            "decoder": {
                "session_options": session_options,
                "filename": model.name,
                "head_size": head_size,
                "hidden_size": info.heads * head_size,
                "inputs": {
                    **{name: name for name in info.token_inputs},
                    "past_key_names": "past_key_values.%d.key",
                    "past_value_names": "past_key_values.%d.value",
                },
                "outputs": {
                    "logits": "logits",
                    "present_key_names": "present.%d.key",
                    "present_value_names": "present.%d.value",
                },
                "num_attention_heads": info.heads,
                "num_hidden_layers": info.layers,
                "num_key_value_heads": kv_heads,
            },
            "eos_token_id": 0,
            # Batch-one prompts are unpadded; all vocabulary IDs are real tokens.
            "pad_token_id": -1,
            "type": "llama",
            "vocab_size": info.vocab_size,
        },
        "search": {
            "do_sample": False,
            "max_length": total_length,
            "num_beams": 1,
            "num_return_sequences": 1,
            "past_present_share_buffer": False,
            "repetition_penalty": 1.0,
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 1.0,
        },
    }
    (folder / "genai_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


class _GenaiRunner:
    def __init__(self, genai, folder, total_length):
        self.genai = genai
        self.model = genai.Model(genai.Config(str(folder)))
        self.params = genai.GeneratorParams(self.model)
        self.params.set_search_options(do_sample=False, max_length=total_length)

    def run(self, prompt, steps, *, suffix=None, verbose=0):
        import numpy

        generator = self.genai.Generator(self.model, self.params)
        tokens = prompt.astype(numpy.int32, copy=False)
        timings, generated = [], []
        # GenAI requires a valid EOS ID. Select from raw logits to bypass EOS handling.
        for index in range(steps if suffix is None else 2 * steps):
            started = perf_counter()
            if suffix is not None and index == steps:
                tokens = numpy.concatenate([tokens, suffix.astype(numpy.int32)], axis=1)
            generator.append_tokens(tokens)
            logits = generator.get_logits()
            if not numpy.isfinite(logits).all():
                raise ValueError("Non-finite logits while selecting the next token.")
            token = int(logits.argmax())
            tokens = numpy.array([[token]], dtype=numpy.int32)
            generated.append(token)
            timings.append(perf_counter() - started)
        return timings, generated

    def close(self):
        """Releases the model so that ONNX Runtime writes its profile."""
        del self.params, self.model


def _cpu_model(path):
    from ..onnx import load
    from ..onnx_core import optimization

    model = load(str(path), load_external_data=True)
    declared = {value.name: value.type for value in model.graph.output}
    options = optimization.ModelOptimizationOptions()
    options.patterns = [
        pattern.name
        for pattern in optimization.registered_patterns()
        if pattern.device == optimization.Device.kUndefined
    ] + [optimization.TransposeMatMulPattern(allow_reshape=True)]
    optimized = optimization.optimize_model(model, options)
    # Keep cache output lengths independent of the current input sequence length.
    for value in optimized.graph.output:
        if value.name in declared:
            value.type.CopyFrom(declared[value.name])
    return optimized


def _setup_arena_retention(args):
    if args.arena_retention_mib is not None:
        return args.arena_retention_mib * 2**20
    return "unbounded" if args.arena_retention in (None, "frozen") else args.arena_retention


def _cpu_evaluator(model, threads, args, profile=None):
    from ..onnx.reference import ReferenceEvaluator

    evaluator = ReferenceEvaluator(
        model,
        cpu_execution={"num_threads": threads, "affinity_policy": "none"},
        arena_retention=_setup_arena_retention(args),
        events_enabled=profile is not None,
    )
    if profile is not None:
        profile.watch(evaluator._ctx)
    return evaluator


class _GenerationRunner:
    def __init__(self, model, info, threads, pipeline_path, args, profile=None):
        from ..onnx_py._onnxpykernels import runtime

        model = _cpu_model(model)
        existing = {
            binding.input_name: binding.output_name for binding in model.graph.persistent_bindings
        }
        for past, cache in info.caches.items():
            if past in existing:
                if existing[past] != cache.output:
                    raise ValueError(
                        f"{past} is bound to {existing[past]}, expected {cache.output}."
                    )
                continue
            binding = model.graph.persistent_bindings.add()
            binding.input_name = past
            binding.output_name = cache.output
        self.evaluator = _cpu_evaluator(model, threads, args, profile)
        self.arena_contexts = (self.evaluator._ctx,)
        self.pipeline = None
        if pipeline_path is not None:
            from ..onnx import PipelineProto, save

            save(PipelineProto(prefill=model), str(pipeline_path))
            self.pipeline = runtime.LoadedRuntimePipeline(
                str(pipeline_path), self.evaluator._ctx, self.evaluator._session_options
            )
        self.runtime = runtime
        self.info = info
        self.caches = _empty_caches(info)
        self.state = None
        self.prompt = None
        self.steps = None

    def run(self, prompt, steps, *, suffix=None, verbose=0):
        import numpy

        if (
            self.state is not None
            and steps == self.steps
            and self.prompt is not None
            and numpy.array_equal(prompt, self.prompt)
        ):
            self.state.reset()
        else:
            evaluator = self.evaluator
            feeds = {"input_ids": prompt, **self.caches, **_constant_inputs(self.info)}
            options = self.runtime.GenerationOptions()
            options.max_new_tokens = steps
            if self.pipeline is None:
                self.state = self.runtime.GenerationState(
                    evaluator._model, evaluator._ctx, feeds, options, evaluator._session_options
                )
            else:
                self.state = self.runtime.GenerationState(
                    self.pipeline, evaluator._ctx, feeds, options
                )
            self.prompt = prompt.copy()
            self.steps = steps
        self.state.prepare()
        timings = []
        tokens = prompt
        for index in range(steps if suffix is None else 2 * steps):
            started = perf_counter()
            if suffix is not None and index == steps:
                self.state.append_prompt(suffix)
            tokens = self.state.generate(1)
            timings.append(perf_counter() - started)
            if index == 0:
                _progress(
                    verbose,
                    f"Prefill took {timings[0] * 1000:.1f} ms; decoding {steps - 1} tokens",
                    level=2,
                )
        sequence = numpy.from_dlpack(tokens).reshape(-1)[prompt.shape[1] :].tolist()
        if suffix is None:
            return timings, sequence
        # The second prompt is input, not generated output.
        return timings, sequence[:steps] + sequence[steps + suffix.shape[1] :]


class _StepRunner:
    """Runs explicit prefill/decode on CPU."""

    def __init__(self, info, step, *, arena_contexts=()):
        self.info = info
        self.step = step
        self.arena_contexts = arena_contexts
        self.constants = _constant_inputs(info)
        self.caches = _empty_caches(info)

    def run(self, prompt, steps, *, suffix=None, verbose=0):
        import numpy

        tokens = prompt
        timings, generated = [], []
        past = 0
        device_cache = {}
        for index in range(steps if suffix is None else 2 * steps):
            started = perf_counter()
            if suffix is not None and index == steps:
                tokens = numpy.concatenate([tokens, suffix], axis=1)
            length = tokens.shape[1]
            feeds = {"input_ids": tokens, **self.constants}
            if "attention_mask" in self.info.token_inputs:
                feeds["attention_mask"] = numpy.ones((1, past + length), dtype=numpy.int64)
            if "position_ids" in self.info.token_inputs:
                feeds["position_ids"] = numpy.arange(past, past + length, dtype=numpy.int64)[
                    None, :
                ]
            if past == 0:
                feeds.update(self.caches)
            logits, *values = self.step(feeds, device_cache)
            last = logits[:, -1, :] if logits.ndim == 3 else logits
            if not numpy.isfinite(last).all():
                raise ValueError("Non-finite logits while selecting the next token.")
            tokens = numpy.argmax(last, axis=-1).astype(numpy.int64).reshape(1, 1)
            generated.append(tokens.item())
            device_cache = dict(zip(self.caches, values, strict=True))
            timings.append(perf_counter() - started)
            past += length
        return timings, generated


def _cpu_forward(model, info, threads, args, profile=None):
    evaluator = _cpu_evaluator(_cpu_model(model), threads, args, profile)
    names = ["logits", *(cache.output for cache in info.caches.values())]

    def step(feeds, cache):
        outputs = evaluator.run(names, {**feeds, **cache})
        if profile is not None:
            # Every run clears the evaluator's events.
            profile.collect()
        return outputs

    return _StepRunner(info, step, arena_contexts=(evaluator._ctx,))


def _cuda_torch():
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise RuntimeError("CUDA benchmarks require CUDA-enabled PyTorch.") from error
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmarks require PyTorch with access to a CUDA device.")
    return torch


def _cuda_prompt(vocab_size, length, device, seed=42):
    """Returns the reproducible CUDA prompt shared by every CUDA backend."""
    import torch

    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randint(
        vocab_size, (1, length), dtype=torch.int64, generator=generator, device=device
    )


class _CudaStepRunner:
    """Runs prefill, decode and greedy selection without reading GPU data on the host."""

    def __init__(
        self, info, prefill, stream, *, decode=None, check_errors=None, arena_contexts=()
    ):
        import torch

        from ..onnx import TensorProto

        self.info = info
        self.prefill = prefill
        self.decode = prefill if decode is None else decode
        self.stream = stream
        self.device = stream.device
        self.check_errors = check_errors
        self.arena_contexts = arena_contexts
        dtypes = {
            TensorProto.FLOAT: torch.float32,
            TensorProto.FLOAT16: torch.float16,
            TensorProto.BFLOAT16: torch.bfloat16,
        }
        with torch.cuda.stream(stream):
            self.constants = {
                name: torch.zeros(shape, dtype=dtypes[dtype], device=self.device)
                for name, (shape, dtype) in info.constants.items()
            }
            self.caches = {
                name: torch.empty(cache.shape, dtype=dtypes[cache.dtype], device=self.device)
                for name, cache in info.caches.items()
            }
            self.finite = torch.ones((), dtype=torch.bool, device=self.device)

    def make_prompt(self, length, seed=42):
        import torch

        with torch.cuda.stream(self.stream):
            return _cuda_prompt(self.info.vocab_size, length, self.device, seed)

    def run(self, prompt, steps, *, suffix=None, verbose=0):
        import torch

        for name, value in (("prompt", prompt), ("suffix", suffix)):
            if value is not None and value.device != self.device:
                raise ValueError(
                    f"Expected a PyTorch {name} on {self.device}, got {value.device}."
                )
        dlpack_device = prompt.__dlpack_device__()
        tokens = prompt
        timings, generated = [], []
        past = 0
        device_cache = {}
        self.stream.synchronize()
        with torch.cuda.stream(self.stream):
            for index in range(steps if suffix is None else 2 * steps):
                step = self.prefill if index == 0 else self.decode
                started = perf_counter()
                if suffix is not None and index == steps:
                    tokens = torch.cat([tokens, suffix], dim=1)
                length = tokens.shape[1]
                feeds = {"input_ids": tokens, **self.constants}
                if "attention_mask" in self.info.token_inputs:
                    feeds["attention_mask"] = torch.ones(
                        (1, past + length), dtype=torch.int64, device=self.device
                    )
                if "position_ids" in self.info.token_inputs:
                    feeds["position_ids"] = torch.arange(
                        past, past + length, dtype=torch.int64, device=self.device
                    )[None, :]
                if index == 0:
                    feeds.update(self.caches)
                outputs = step(feeds, device_cache)
                if any(value.__dlpack_device__() != dlpack_device for value in outputs):
                    raise RuntimeError(f"Expected all benchmark outputs to be on {self.device}.")
                logits, *values = outputs
                logits = torch.from_dlpack(logits)
                last = logits[:, -1, :] if logits.ndim == 3 else logits
                self.finite.logical_and_(torch.isfinite(last).all())
                tokens = last.argmax(dim=-1).reshape(1, 1)
                generated.append(tokens)
                device_cache = dict(zip(self.caches, values, strict=True))
                self.stream.synchronize()
                timings.append(perf_counter() - started)
                past += length
        return timings, generated

    def finish(self, generated):
        """Checks device errors and reads the final token IDs after all timing runs."""
        import torch

        if self.check_errors is not None:
            self.check_errors()
        with torch.cuda.stream(self.stream):
            if not self.finite.item():
                raise ValueError("Non-finite logits while selecting the next token.")
            return torch.cat(generated, dim=1).reshape(-1).tolist()


def _cuda_step(model, base_dir, info, threads, args, profile=None):
    import onnx_light_cuda
    import onnx_light.onnx.numpy_helper as onh
    from ..onnx import TensorProto
    from ..onnx_py._onnxpykernels import runtime

    if args.optimize_cuda is not False:
        model = onnx_light_cuda.optimize_model_for_cuda(
            model, last_token_logits=args.last_token_logits
        )
    opset = next(
        (entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")), 18
    )
    retention = _setup_arena_retention(args)
    if profile is None:
        ctx = onnx_light_cuda.make_runtime_context(
            opset=opset, allow_host_tensors=True, register=False
        )
    else:
        # The native arena's context cannot record events; this arena allocates
        # through Python callbacks.
        ctx = profile.watch(
            runtime.RuntimeContext(
                runtime.KernelContext(runtime.default_opset(opset)),
                events_enabled=True,
                device="GPU0",
                device_arena=onnx_light_cuda.CudaArena(0),
                allow_host_tensors=True,
            )
        )
    if isinstance(retention, int):
        ctx.set_device_arena_retention("fixed", retention)
    else:
        ctx.set_device_arena_retention(retention)
    ctx.release_intermediates = True
    gather_indices = {
        node.input[1]
        for node in model.graph.node
        if node.domain in ("", "ai.onnx") and node.op_type == "Gather" and len(node.input) == 2
    }
    for initializer in model.graph.initializer:
        array = onh.to_array(initializer, base_dir=str(base_dir))
        name = initializer.name
        # Shape/axes tensors remain on the host; Gather indices are CUDA data.
        if initializer.data_type == TensorProto.INT64 and name not in gather_indices:
            tensor = runtime.tensor_from_proto(onh.from_array(array, name=name))
        else:
            tensor = onnx_light_cuda.to_device(ctx, array)
        ctx.put(name, tensor, "initializer")
    policy = runtime.CpuExecutionPolicy()
    policy.num_threads = threads
    policy.affinity_policy = runtime.CpuAffinityPolicy.NONE
    session = runtime.RuntimeSession(model, cpu_execution=policy)
    names = ["logits", *(cache.output for cache in info.caches.values())]

    def step(feeds, cache):
        for name, value in cache.items():
            ctx.put(name, value, "input")
        for name, tensor in feeds.items():
            ctx.put(name, runtime.Tensor.from_dlpack(tensor), "input")
        session.run(ctx)
        return [ctx.get(name) for name in names]

    return step, ctx


def _cuda_pipeline_runner(pipeline, base_dir, info, threads, args, profile=None):
    import onnx_light_cuda

    # Native CUDA kernels and their DLPack exports use the legacy default stream.
    stream = _cuda_torch().cuda.default_stream(0)
    prefill, prefill_ctx = _cuda_step(pipeline.prefill, base_dir, info, threads, args, profile)
    decode = None
    contexts = (prefill_ctx,)
    if pipeline.HasField("decode"):
        decode, decode_ctx = _cuda_step(pipeline.decode, base_dir, info, threads, args, profile)
        contexts += (decode_ctx,)
    return _CudaStepRunner(
        info,
        prefill,
        stream,
        decode=decode,
        check_errors=onnx_light_cuda.synchronize,
        arena_contexts=contexts,
    )


def _cuda_runner(path, info, threads, args, *, use_pipeline, profile=None):
    import onnx_light_cuda
    from ..onnx import PipelineProto, load

    model = load(str(path), load_external_data=False)
    if use_pipeline:
        return _cuda_pipeline_runner(
            PipelineProto(prefill=model), path.parent, info, threads, args, profile
        )
    # Native CUDA kernels and their DLPack exports use the legacy default stream.
    stream = _cuda_torch().cuda.default_stream(0)
    step, ctx = _cuda_step(model, path.parent, info, threads, args, profile)
    return _CudaStepRunner(
        info, step, stream, check_errors=onnx_light_cuda.synchronize, arena_contexts=(ctx,)
    )


class _CudaBaselineUnavailable(RuntimeError):
    """Indicates that the ONNX Runtime comparison cannot keep inference data on CUDA."""


def _graph_references(graph):
    from ..onnx import AttributeProto

    names = {value.name for value in graph.output}
    for node in graph.node:
        names.update(node.input)
        for attribute in node.attribute:
            if attribute.type == AttributeProto.GRAPH:
                names.update(_graph_references(attribute.g))
            elif attribute.type == AttributeProto.GRAPHS:
                for subgraph in attribute.graphs:
                    names.update(_graph_references(subgraph))
    return names


def _ort_cuda_inputs(session, model, outputs):
    from ..onnx import load

    def cuda_names(values, meminfos):
        return {
            value.name
            for value, mem in zip(values, meminfos, strict=True)
            if mem.name == "Cuda" and mem.device_id == 0
        }

    gpu_outputs = cuda_names(session.get_outputs(), session.get_output_memory_infos())
    if misplaced := set(outputs) - gpu_outputs:
        raise _CudaBaselineUnavailable(
            f"ONNX Runtime outputs not on CUDA: {', '.join(sorted(misplaced))}."
        )
    inputs = session.get_inputs()
    gpu_inputs = cuda_names(inputs, session.get_input_memory_infos())
    if host_inputs := {value.name for value in inputs} - gpu_inputs:
        graph = load(str(model), load_external_data=False).graph
        if misplaced := host_inputs & _graph_references(graph):
            raise _CudaBaselineUnavailable(
                f"ONNX Runtime requires these inputs on the host: {', '.join(sorted(misplaced))}."
            )
    # IOBinding otherwise copies even unused inputs to the CPU.
    return gpu_inputs


def _ort_runner(model, info, device, threads, profile=None):
    try:
        import onnxruntime
    except ModuleNotFoundError as error:
        if device != "cuda" or error.name != "onnxruntime":
            raise
        raise _CudaBaselineUnavailable("ONNX Runtime is not installed.") from error

    provider = "CPUExecutionProvider" if device == "cpu" else "CUDAExecutionProvider"
    names = ["logits", *(cache.output for cache in info.caches.values())]
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    if profile is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile.staging / "onnxruntime")
    if device == "cpu":
        if provider not in onnxruntime.get_available_providers():
            raise RuntimeError(
                f"ONNX Runtime does not provide {provider}; use --no-compare to omit it."
            )
        session = onnxruntime.InferenceSession(str(model), options, providers=[provider])
        if session.get_providers()[0] != provider:
            raise RuntimeError(
                f"ONNX Runtime failed to initialize {provider}; use --no-compare to omit it."
            )
        if profile is not None:
            profile.finish = session.end_profiling
        return _StepRunner(info, lambda feeds, cache: session.run(names, {**feeds, **cache}))

    if provider not in onnxruntime.get_available_providers():
        raise _CudaBaselineUnavailable(f"ONNX Runtime does not provide {provider}.")
    if not (
        hasattr(onnxruntime.OrtValue, "from_dlpack")
        and hasattr(onnxruntime.OrtValue, "__dlpack__")
        and hasattr(onnxruntime.InferenceSession, "get_input_memory_infos")
        and hasattr(onnxruntime.InferenceSession, "get_output_memory_infos")
    ):
        raise _CudaBaselineUnavailable(
            "The ONNX Runtime CUDA baseline requires DLPack and I/O device placement APIs."
        )
    torch = _cuda_torch()
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise _CudaBaselineUnavailable(
            "PyTorch CUDA profiling is unavailable; cannot verify host/device transfers."
        )
    stream = torch.cuda.Stream(device=0)
    # Allow CPU shape metadata, but never retry with a CPU session if CUDA fails.
    session = onnxruntime.InferenceSession(
        str(model),
        options,
        providers=[(provider, {"device_id": 0, "user_compute_stream": stream.cuda_stream})],
        enable_fallback=False,
        read_config_from_model=False,
    )
    if session.get_providers()[0] != provider:
        raise _CudaBaselineUnavailable(f"ONNX Runtime failed to initialize {provider}.")
    gpu_inputs = _ort_cuda_inputs(session, model, names)
    if profile is not None:
        profile.finish = session.end_profiling

    def step(feeds, cache):
        binding = session.io_binding()
        for name, value in cache.items():
            if name in gpu_inputs:
                binding.bind_ortvalue_input(name, value)
        inputs = {
            name: onnxruntime.OrtValue.from_dlpack(tensor)
            for name, tensor in feeds.items()
            if name in gpu_inputs
        }
        for name, value in inputs.items():
            binding.bind_ortvalue_input(name, value)
        for name in names:
            binding.bind_output(name, "cuda", 0)
        session.run_with_iobinding(binding)
        return binding.get_outputs()

    return _CudaStepRunner(info, step, stream)


def _ort_cuda_transfer_error(runner, prompt, steps):
    """Checks the actual CUDA traffic for a deterministic workload outside timing."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as trace:
        runner.run(prompt, steps)
    events = [event for event in trace.events() if event.device_type.name == "CUDA"]
    if not events:
        return "PyTorch did not capture CUDA activity; cannot verify host/device transfers."
    copies = sorted(
        {event.name for event in events if event.name.startswith(("Memcpy HtoD", "Memcpy DtoH"))}
    )
    if copies:
        return f"ONNX Runtime transferred tensors between CPU and CUDA: {', '.join(copies)}."
    return None


def _measure_variant(
    variant, mode, device, model, info, directory, threads, args
) -> _MeasureResult:
    import numpy

    from ..__main__ import _run_registrations

    freeze = args.arena_retention == "frozen"
    if freeze and not args.warmup:
        raise ValueError("--arena-retention frozen requires --warmup of at least 1")
    steps = _turn_steps(mode, args.new_tokens)
    turns = 2 if mode == "second-prompt" else 1
    profile = None
    if args.profile is not None:
        profile = _Profile(
            _profile_path(args.profile, mode, device, variant, threads),
            Path(mkdtemp(prefix="profile-", dir=directory)),
            variant.backend,
        )
    runner: _GenaiRunner | _CudaStepRunner | _GenerationRunner | _StepRunner
    if variant.backend == "onnxruntime-genai":
        try:
            import onnxruntime_genai
        except ModuleNotFoundError as error:
            if error.name != "onnxruntime_genai":
                raise
            return {"unsupported": str(error).splitlines()[0]}
        folder = directory / "genai"
        total_length = args.prompt_length + steps * turns
        if turns == 2:
            total_length += args.second_prompt_length
        _genai_directory(
            model,
            folder,
            info,
            threads,
            total_length,
            None if profile is None else profile.staging / "onnxruntime-genai",
            device,
        )
        try:
            runner = _GenaiRunner(onnxruntime_genai, folder, total_length)
        except RuntimeError as error:
            return {"unsupported": next(iter(str(error).splitlines()), type(error).__name__)}
        if profile is not None:
            profile.finish = partial(_genai_profile, runner, profile.staging)
    elif variant.backend == "onnxruntime":
        try:
            runner = _ort_runner(model, info, device, threads, profile)
        except _CudaBaselineUnavailable as error:
            return {"unsupported": str(error)}
        except Exception as error:
            # onnxruntime does not export its status exceptions, so a missing kernel
            # (for example BFLOAT16 on CPU) is recognized by its status code.
            if " : NOT_IMPLEMENTED : " not in str(error):
                raise
            return {"unsupported": next(iter(str(error).splitlines()))}
    else:
        registrations = args.benchmark_registrations
        if device == "cuda" and not any(
            module == "onnx_light_cuda" for module, _ in registrations
        ):
            registrations = [("onnx_light_cuda", "register_kernels"), *registrations]
        _run_registrations(registrations)
        if device == "cuda":
            runner = _cuda_runner(
                model,
                info,
                threads,
                args,
                use_pipeline=variant.runner == "pipeline",
                profile=profile,
            )
        elif mode == "forward":
            runner = _cpu_forward(model, info, threads, args, profile)
        else:
            pipeline = directory / "model.pipeline" if variant.runner == "pipeline" else None
            runner = _GenerationRunner(model, info, threads, pipeline, args, profile)
    if isinstance(runner, _CudaStepRunner):
        prompt = runner.make_prompt(args.prompt_length)
        suffix = (
            runner.make_prompt(args.second_prompt_length, _SECOND_PROMPT_SEED)
            if turns == 2
            else None
        )
    elif device == "cuda":
        cuda = _cuda_torch().device("cuda", 0)
        prompt = _cuda_prompt(info.vocab_size, args.prompt_length, cuda).cpu().numpy()
        suffix = (
            _cuda_prompt(info.vocab_size, args.second_prompt_length, cuda, _SECOND_PROMPT_SEED)
            .cpu()
            .numpy()
            if turns == 2
            else None
        )
    else:
        prompt = numpy.random.default_rng(42).integers(
            0, info.vocab_size, size=(1, args.prompt_length), dtype=numpy.int64
        )
        suffix = (
            _second_prompt(info.vocab_size, args.second_prompt_length) if turns == 2 else None
        )

    def run(label, call):
        return call() if profile is None else profile.run(label, call)

    run_once = partial(runner.run, prompt, steps, suffix=suffix, verbose=args.verbose)
    check_transfers = device == "cuda" and variant.backend == "onnxruntime"
    for index in range(args.warmup):
        if check_transfers and index == 0:
            transfer_error = run(
                "warmup 0", partial(_ort_cuda_transfer_error, runner, prompt, steps)
            )
            if transfer_error is not None:
                return {"unsupported": transfer_error}
        else:
            run(f"warmup {index}", run_once)
    if freeze and isinstance(runner, (_StepRunner, _CudaStepRunner, _GenerationRunner)):
        for context in runner.arena_contexts:
            if device == "cuda":
                context.set_device_arena_retention("frozen")
            else:
                context.execution_allocator.set_retention_policy("frozen")
                context.io_allocator.set_retention_policy("frozen")
    prefill_samples, decode_token_samples = [], []
    for index in range(args.repeat):
        _progress(
            args.verbose, f"{variant.label}: timed {mode} {index + 1}/{args.repeat}", level=2
        )
        timings, tokens = run(f"repeat {index}", run_once)
        if len(tokens) != steps * turns or len(timings) != steps * turns:
            raise RuntimeError(
                f"{variant.label} returned {len(tokens)} tokens and {len(timings)} timings; "
                f"expected {steps * turns} of each for {mode}/{device}."
            )
        # The second-prompt scenario times only the turn following the appended prompt.
        timings = timings[steps * (turns - 1) :]
        prefill_samples.append(timings[0])
        decode_token_samples.extend(timings[1:])
    # With no warm-up, audit after measuring to preserve the cold first sample.
    # The trace ends before the audit so that it only holds measured runs.
    staged = None
    if check_transfers and not args.warmup:
        staged = None if profile is None else profile.stage()
        try:
            transfer_error = _ort_cuda_transfer_error(runner, prompt, steps)
        except BaseException:
            if staged is not None:
                _Profile.discard(staged)
            raise
        if transfer_error is not None:
            if staged is not None:
                _Profile.discard(staged)
            return {"unsupported": transfer_error}
    if isinstance(runner, _CudaStepRunner):
        tokens = runner.finish(tokens)
    result: _MeasureResult = {
        "prefill_ms": float(numpy.median(prefill_samples)) * 1000,
        "decode_ms_per_token": float(numpy.median(decode_token_samples)) * 1000,
        "tokens": tokens,
    }
    if profile is not None:
        _progress(
            args.verbose,
            f"{variant.label}: writing profile {profile.path}"
            + (f" ({len(profile.events)} node events)" if profile.events else ""),
        )
        begin = perf_counter()
        result["profile"] = str(profile.save() if staged is None else profile.publish(staged))
        _progress(
            args.verbose,
            f"{variant.label}: saved profile {result['profile']} "
            f"in {perf_counter() - begin:.1f}s",
        )
    return result


def _genai_profile(runner, staging):
    """Returns the profile ONNX Runtime writes when GenAI releases its model."""
    runner.close()
    produced = list(staging.glob("onnxruntime-genai*.json"))
    if len(produced) != 1:
        raise RuntimeError(f"Expected one GenAI profile in {staging}, found {len(produced)}.")
    return produced[0]


def _turn_steps(mode, new_tokens):
    """Returns the number of model calls in one turn of a scenario."""
    return 2 if mode == "forward" else new_tokens


def _second_prompt(vocab_size, length):
    """Returns the reproducible host prompt appended by the second-prompt scenario."""
    import numpy

    return numpy.random.default_rng(_SECOND_PROMPT_SEED).integers(
        0, vocab_size, size=(1, length), dtype=numpy.int64
    )


def _scenarios(mode, device):
    modes = ("forward", "generate", "second-prompt") if mode == "all" else (mode,)
    devices = ("cpu", "cuda") if device == "all" else (device,)
    return [(kind, target) for kind in modes for target in devices]


def _variants(mode, device, compare):
    backend = f"onnx-light-{device}"
    generation = mode in ("generate", "second-prompt")
    runner = "generation-state" if generation and device == "cpu" else "step"
    native = (_Variant(backend, runner),)
    if generation:
        native += (_Variant(backend, "pipeline"),)
    reference = (
        _Variant("onnxruntime-genai", "generator")
        if generation
        else _Variant("onnxruntime", "step")
    )
    return (reference, *native) if compare else native


def _default_thread_count() -> int:
    """Returns the native runtime's topology-based thread count."""
    from ..onnx_py._onnxpykernels import runtime

    return runtime.resolve_cpu_execution_policy(runtime.CpuExecutionPolicy()).effective_threads


def _report_output(value: str) -> Path:
    path = Path(value)
    if path.suffix.lower() not in {".csv", ".xlsx"}:
        raise argparse.ArgumentTypeError("expected an output filename ending in .csv or .xlsx")
    try:
        path = path.absolute()
        if not path.parent.is_dir():
            raise argparse.ArgumentTypeError(
                f"{path}: parent directory must exist and be accessible"
            )
        if path.is_dir():
            raise argparse.ArgumentTypeError(f"{path}: destination is a directory")
    except OSError as error:
        raise argparse.ArgumentTypeError(f"cannot access output path {path}: {error}") from error
    return path


def _profile_prefix(value: str) -> Path:
    path = Path(value).absolute()
    if not path.name or value.endswith(("/", os.sep)) or path.is_dir():
        raise argparse.ArgumentTypeError(
            f"{value!r}: expected a file name prefix such as profiles/qwen, not a directory"
        )
    return path


def _write_report(path: Path, rows: list[dict[str, CellValue]]) -> None:
    columns = tuple(rows[0])
    table = chain((columns,), ([row[column] for column in columns] for row in rows))
    with TemporaryDirectory(dir=path.parent, prefix=".onnx-light-report-") as directory:
        staged = Path(directory) / path.name
        if path.suffix.lower() == ".csv":
            write_csv(staged, table)
        else:
            from openpyxl import Workbook

            workbook = Workbook()
            sheet = workbook.active
            assert sheet is not None
            sheet.title = "benchmark"
            append_excel_rows(sheet, table)
            workbook.save(staged)
        staged.replace(path)


def _input_shapes(info: _ModelInfo, tokens: int, past: int) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        name: (1, tokens + past if name == "attention_mask" else tokens)
        for name in info.token_inputs
    }
    for name, cache in info.caches.items():
        batch, heads, _, width = cache.shape
        shapes[name] = (batch, heads, past, width)
    for name, (shape, _) in info.constants.items():
        shapes[name] = shape
    return shapes


def _scenario_input_shapes(info, args, mode):
    """Returns the input shapes of the timed prefill and of the first timed decode."""
    if mode != "second-prompt":
        return (
            _input_shapes(info, args.prompt_length, 0),
            _input_shapes(info, 1, args.prompt_length),
        )
    # The untimed first turn leaves its last token pending, outside the cache.
    cached = args.prompt_length + args.new_tokens - 1
    chunk = args.second_prompt_length + 1
    return _input_shapes(info, chunk, cached), _input_shapes(info, 1, cached + chunk)


def _print_input_shapes(info, prefill_shapes, decode_shapes):
    print("Input shapes (prefill -> first decode; mask and KV cache lengths grow during decode):")
    for name in sorted(info.token_inputs):
        print(f"  {name}: {list(prefill_shapes[name])} -> {list(decode_shapes[name])}")
    cache_shapes = {}
    for name in info.caches:
        cache_shapes.setdefault((prefill_shapes[name], decode_shapes[name]), []).append(name)
    for (prefill, decode), names in cache_shapes.items():
        label = (
            names[0] if len(names) == 1 else f"KV cache ({len(names)} inputs, e.g. {names[0]})"
        )
        print(f"  {label}: {list(prefill)} -> {list(decode)}")


def _print_summary(model, info, args, rows, validation_warnings):
    print(f"Benchmark summary: {model}")
    devices = "cpu, cuda" if args.device == "all" else args.device
    print(f"repeat={args.repeat} warmup={args.warmup} devices={devices}")
    print(
        "Prefill: median latency of the first timed call (the full prompt, or the pending token "
        "and the second prompt), including selection of the first token."
    )
    print("Decode: median latency per subsequent token across timed steps, not per sequence.")

    def timing(value, suffix=""):
        return "n/a" if value is None else f"{value:.3f}{suffix}"

    for mode, group in groupby(rows, key=lambda row: row["mode"]):
        if mode == "generate":
            workload = (
                f"{args.new_tokens} new tokens per run (1 from prefill + "
                f"{args.new_tokens - 1} from decode)"
            )
        elif mode == "second-prompt":
            cached = args.prompt_length + args.new_tokens - 1
            workload = (
                f"{args.new_tokens} untimed new tokens, then a "
                f"{args.second_prompt_length}-token second prompt and {args.new_tokens} new "
                f"tokens; prefill evaluates the pending token and the second prompt with "
                f"{cached} cached tokens"
            )
        else:
            workload = "full-prompt prefill + one single-token decode pass using the KV cache"
        layers = "layer" if info.layers == 1 else "layers"
        print(f"\n{mode}: {info.layers} decoder {layers}, {workload}")
        _print_input_shapes(info, *_scenario_input_shapes(info, args, mode))
        print(
            f"{'Device':<6} {'Threads':>7} {'Backend':<21} {'Runner':<16}"
            f" {'Prefill (ms)':>12} {'Decode (ms/token)':>17}"
        )
        speedups = []
        for row in group:
            device, threads = row["device"], row["threads"]
            backend, runner = row["backend"], row["runner"]
            prefill, decode = timing(row["prefill_ms"]), timing(row["decode_ms_per_token"])
            error = f"  ({row['error']})" if row["error"] is not None else ""
            print(
                f"{device:<6} {threads:7} {backend:<21} {runner:<16} "
                f"{prefill:>12} {decode:>17}{error}"
            )
            if row["prefill_speedup"] is not None:
                speedups.append(
                    f"Speedup ({row['comparison_backend']} [{row['comparison_runner']}] / "
                    f"{backend} [{runner}]), {device}, {threads} threads: "
                    f"prefill {timing(row['prefill_speedup'], 'x')}, "
                    f"decode {timing(row['decode_speedup'], 'x')}"
                )
        for speedup in speedups:
            print(speedup)
    for warning in validation_warnings:
        print(warning)


def _run_benchmark(args, parser):
    check_model_arguments(args, parser)
    if args.arena_retention == "frozen" and not args.warmup:
        parser.error("--arena-retention frozen requires --warmup of at least 1")
    if args.last_token_logits and args.optimize_cuda is False:
        parser.error("--last-token-logits cannot be combined with --no-optimize-cuda")
    if args.device == "cpu" and (args.optimize_cuda is not None or args.last_token_logits):
        parser.error("CUDA options require --device cuda or all")
    progress = partial(_progress, args.verbose)
    if args.output is not None:
        progress(f"Will write the report to {args.output} after the benchmark")
    if args.profile is not None:
        try:
            args.profile.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            parser.error(f"--profile: cannot create {args.profile.parent}: {error}")
    model = resolve_model(args, progress)
    progress(f"Reading model {model}")
    info = _model_info(model)
    input_paths = {
        model.resolve(),
        *((model.parent / name).resolve() for name in info.external_data),
    }
    if args.output is not None and args.output.resolve() in input_paths:
        parser.error("--output must not overwrite the model or its external weights")
    report_rows: list[dict[str, CellValue]] = []
    validation_warnings = []
    from ..onnx import TensorProto

    # Identifies the model in every row so that reports can be concatenated.
    first_cache = next(iter(info.caches.values()))
    model_columns: dict[str, CellValue] = {
        "model": args.test_model or args.model_id or str(args.model),
        "layers": info.layers,
        "opset": info.opset,
        "kv_heads": first_cache.shape[1],
        "head_dim": first_cache.shape[3],
        "cache_dtype": TensorProto.DataType(first_cache.dtype).name.lower(),
    }
    worker_args = argparse.Namespace(
        **{name: value for name, value in vars(args).items() if name != "func"}
    )
    cpu_threads = list(dict.fromkeys(args.threads)) if args.threads else [_default_thread_count()]
    if args.profile is not None:
        # The report written by --output must not overwrite a profile output.
        output = None if args.output is None else args.output.resolve()
        for mode, device in _scenarios(args.mode, args.device):
            for variant in _variants(mode, device, not args.no_compare):
                for threads in cpu_threads if device == "cpu" else cpu_threads[:1]:
                    path = _profile_path(args.profile, mode, device, variant, threads)
                    if path.resolve() in input_paths:
                        parser.error(
                            f"--profile: {path} must not overwrite the model or its external "
                            "weights"
                        )
                    if path.is_dir():
                        parser.error(f"--profile: {path} is a directory")
                    chart = chart_path(args.profile, mode, device, threads)
                    if chart.resolve() in input_paths or chart.is_dir():
                        parser.error(f"--profile: cannot write {chart}")
                    if output in (path.resolve(), chart.resolve()):
                        parser.error(f"--output must not overwrite the profile output {output}")
        workbook = workbook_path(args.profile)
        if workbook.resolve() in input_paths or workbook.is_dir():
            parser.error(f"--profile: cannot write {workbook}")
        if output == workbook.resolve():
            parser.error(f"--output must not overwrite the profile workbook {workbook}")
    for mode, device in _scenarios(args.mode, args.device):
        # CUDA uses the first thread count for host-side execution.
        thread_counts = cpu_threads if device == "cpu" else cpu_threads[:1]
        variants = _variants(mode, device, not args.no_compare)
        # Counts every model call of a run, both turns included for second-prompt.
        steps = _turn_steps(mode, args.new_tokens) * (2 if mode == "second-prompt" else 1)
        for index, threads in enumerate(thread_counts):
            results = {}
            for variant in variants if index % 2 == 0 else reversed(variants):
                progress(f"Benchmarking {mode}/{device}: {variant.label} ({threads} threads)")
                with (
                    TemporaryDirectory(prefix="onnx-light-benchmark-") as directory,
                    ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool,
                ):
                    result = pool.submit(
                        _measure_variant,
                        variant,
                        mode,
                        device,
                        model,
                        info,
                        Path(directory),
                        threads,
                        worker_args,
                    ).result()
                results[variant] = result
            baseline_variant = next(
                (variant for variant in variants if "unsupported" not in results[variant]),
                variants[0],
            )
            baseline = results[baseline_variant]
            for variant in variants:
                result = results[variant]
                compared = (
                    variant != baseline_variant
                    and "unsupported" not in baseline
                    and "unsupported" not in result
                )
                tokens_match = baseline["tokens"] == result["tokens"] if compared else None
                if tokens_match is False:
                    validation_warnings.append(
                        f"Validation warning ({mode}/{device}, {threads} threads): "
                        f"{baseline_variant.label} generated {baseline['tokens']}; "
                        f"{variant.label} generated {result['tokens']}."
                    )
                prefill_speedup, decode_speedup = None, None
                if compared and baseline_variant == variants[0] and not args.no_compare:
                    if result["prefill_ms"] > 0:
                        prefill_speedup = baseline["prefill_ms"] / result["prefill_ms"]
                    if result["decode_ms_per_token"] > 0:
                        decode_speedup = (
                            baseline["decode_ms_per_token"] / result["decode_ms_per_token"]
                        )
                report_rows.append(
                    {
                        **model_columns,
                        "mode": mode,
                        "device": device,
                        "backend": variant.backend,
                        "runner": variant.runner,
                        "threads": threads,
                        "status": "unsupported" if "unsupported" in result else "completed",
                        "prefill_ms": result.get("prefill_ms"),
                        "decode_ms_per_token": result.get("decode_ms_per_token"),
                        "comparison_backend": baseline_variant.backend if compared else None,
                        "comparison_runner": baseline_variant.runner if compared else None,
                        "prefill_speedup": prefill_speedup,
                        "decode_speedup": decode_speedup,
                        "tokens_match": tokens_match,
                        "error": result.get("unsupported"),
                        "profile": result.get("profile"),
                        "model_path": str(model),
                        "prompt_length": args.prompt_length,
                        "new_tokens": steps,
                        "second_prompt_length": (
                            args.second_prompt_length if mode == "second-prompt" else None
                        ),
                        "warmup": args.warmup,
                        "repeat": args.repeat,
                    }
                )
    _print_summary(model, info, args, report_rows, validation_warnings)
    if args.output is not None:
        for row in report_rows:
            prefill_shapes, decode_shapes = _scenario_input_shapes(info, args, row["mode"])
            row["prefill_input_shapes"] = json.dumps(prefill_shapes, sort_keys=True)
            row["first_decode_input_shapes"] = json.dumps(decode_shapes, sort_keys=True)
        try:
            _write_report(args.output, report_rows)
        except (OSError, ImportError) as error:
            parser.exit(1, f"benchmark: could not write --output {args.output}: {error}\n")
        print(f"benchmark: wrote {args.output}")
    profiled = [row for row in report_rows if row["profile"] is not None]
    if args.profile is not None and profiled:
        progress(f"summarizing {len(profiled)} profiles")
        written: list[Path] = []
        try:
            written = write_profile_report(args.profile, profiled, progress=progress)
        except (OSError, ImportError) as error:
            parser.exit(1, f"benchmark: could not summarize the profiles: {error}\n")
        for path in written:
            print(f"benchmark: wrote {path}")


def profile_benchmark(
    prefix: str | os.PathLike,
    *,
    test_model: str = "qwen2",
    num_hidden_layers: int | None = None,
    model_dtype: str | None = None,
    model_opset: int | None = None,
    prefill_length: int = 256,
    new_tokens: int = 10,
    mode: Literal["forward", "generate", "second-prompt"] = "generate",
    second_prompt_length: int = 32,
    threads: int | None = None,
    warmup: int = 2,
    repeat: int = 2,
    compare: bool = True,
    registrations: tuple[str, ...] = (),
    model_cache: str | os.PathLike | None = None,
    verbose: int = 0,
) -> list[Path]:
    """Profiles every CPU runtime of an offline test model and reports the profiles.

    This is the Python equivalent of ``python -m onnx_light benchmark --test-model
    <test_model> --device cpu --profile <prefix>``. Every experiment runs in this
    process and writes ``<prefix>-<mode>-cpu-<backend>-<runner>-t<threads>.json``.
    The profiles are then gathered in ``<prefix>.xlsx`` and charted in
    ``<prefix>-mem-<mode>-cpu-t<threads>.png`` (see
    :func:`onnx_light.tools._profile_report.write_profile_report`).
    ONNX Runtime and ONNX Runtime GenAI baselines that are not installed are skipped.

    Arguments:
        prefix: File name prefix of the outputs, its directory must exist.
        test_model: Offline model, ``"qwen2"`` or ``"qwen3"``.
        num_hidden_layers: Overrides the number of decoder layers.
        model_dtype: ``"float32"`` (default), ``"float16"`` or ``"bfloat16"``.
        model_opset: ONNX opset of the exported model, 18 by default.
        prefill_length: Number of prompt tokens.
        new_tokens: Tokens per generation (``generate`` mode) or per turn
            (``second-prompt`` mode).
        mode: ``"forward"``, ``"generate"`` or ``"second-prompt"``.
        second_prompt_length: Number of tokens appended after the first turn
            (``second-prompt`` mode).
        threads: Thread count, defaults to the runtime's topology-based count.
        warmup: Number of warm-up runs.
        repeat: Number of timed runs.
        compare: Adds the ONNX Runtime / GenAI baselines when they are installed.
        registrations: Kernel modules exposing ``register_kernels``, such as
            ``"onnx_light_cpu"``.
        model_cache: Directory caching the generated model.
        verbose: Progress detail on stderr.

    Returns:
        The files written by :func:`write_profile_report`.
    """
    from importlib.util import find_spec

    prefix = Path(prefix).absolute()
    if not prefix.name or prefix.is_dir():
        raise ValueError(f"{prefix}: expected a file name prefix, not a directory")
    for name, value, minimum in (
        ("prefill_length", prefill_length, 1),
        ("new_tokens", new_tokens, 2),
        ("second_prompt_length", second_prompt_length, 1),
        ("warmup", warmup, 0),
        ("repeat", repeat, 1),
        ("verbose", verbose, 0),
    ):
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if threads is not None and (not isinstance(threads, int) or threads < 1):
        raise ValueError("threads must be a positive integer or None")
    if num_hidden_layers is not None and (
        not isinstance(num_hidden_layers, int) or num_hidden_layers < -1 or num_hidden_layers == 0
    ):
        raise ValueError("num_hidden_layers must be a positive integer, -1, or None")
    if model_opset is not None and (not isinstance(model_opset, int) or model_opset < 18):
        raise ValueError("model_opset must be an integer >= 18 or None")
    args = argparse.Namespace(
        model=None,
        model_id=None,
        test_model=test_model,
        pretrained=False,
        model_dtype=model_dtype,
        model_opset=model_opset,
        num_hidden_layers=num_hidden_layers,
        model_cache=None if model_cache is None else Path(model_cache),
        mode=mode,
        device="cpu",
        prompt_length=prefill_length,
        new_tokens=new_tokens,
        second_prompt_length=second_prompt_length,
        threads=None if threads is None else [threads],
        warmup=warmup,
        repeat=repeat,
        no_compare=not compare,
        output=None,
        profile=prefix,
        optimize_cuda=None,
        last_token_logits=False,
        arena_retention=None,
        arena_retention_mib=None,
        verbose=verbose,
        benchmark_registrations=[(name, "register_kernels") for name in registrations],
    )
    progress = partial(_progress, verbose)
    model = resolve_model(args, progress)
    info = _model_info(model)
    thread_count = _default_thread_count() if threads is None else threads
    rows: list[dict[str, CellValue]] = []
    for variant in _variants(mode, "cpu", compare):
        if variant.backend == "onnxruntime" and find_spec("onnxruntime") is None:
            continue
        with TemporaryDirectory(prefix="onnx-light-benchmark-") as directory:
            result = _measure_variant(
                variant, mode, "cpu", model, info, Path(directory), thread_count, args
            )
        if "unsupported" in result:
            progress(f"{variant.label}: skipped, {result['unsupported']}")
            continue
        rows.append(
            {
                "mode": mode,
                "device": "cpu",
                "backend": variant.backend,
                "runner": variant.runner,
                "threads": thread_count,
                "new_tokens": _turn_steps(mode, new_tokens)
                * (2 if mode == "second-prompt" else 1),
                "warmup": warmup,
                "repeat": repeat,
                "profile": result["profile"],
            }
        )
    return write_profile_report(prefix, rows, progress=progress) if rows else []


def add_benchmark_parser(subparsers, add_registration, positive, nonnegative):
    parser = subparsers.add_parser(
        "benchmark",
        prog="python -m onnx_light benchmark",
        help="Benchmark LLM forward passes or token generation.",
        description=(
            "Benchmarks ONNX LLM prefill and decode at the model's native precision.\n"
            "Reports median decode latency in ms per token, not per sequence.\n"
            "Generation includes a pipeline runner on both CPU and CUDA.\n"
            "CUDA uses PyTorch tensors and greedy selection on the GPU.\n"
            "ONNX Runtime CUDA allows CPU shape metadata, but rejects host tensor transfers."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples (offline Qwen2, two decoder layers; requires torch and yobx):\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode forward"
            " --device cpu --prefill-length 512 --no-compare\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode generate"
            " --device cpu --no-compare\n"
            "\nWith onnx-light-cuda, CUDA-enabled PyTorch and a compatible GPU:\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode forward"
            " --device cuda --register onnx_light_cuda --no-compare\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode generate"
            " --device cuda --register onnx_light_cuda --new-tokens 16 --no-compare\n"
            "\nLatency of a second prompt appended to the generated sequence, reusing its"
            " KV cache:\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode second-prompt"
            " --device cpu --second-prompt-length 32 --no-compare\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode second-prompt"
            " --device cuda --register onnx_light_cuda --no-compare\n"
            "\nCompare forward on CPU and CUDA in one table:\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode forward --device all"
            " --register onnx_light_cpu --register onnx_light_cuda --no-compare\n"
            "\nAll six scenarios with both optional kernel packages installed:\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode all --device all"
            " --register onnx_light_cpu --register onnx_light_cuda --no-compare\n"
            "\nProfile every experiment into profiles/qwen2-<mode>-<device>-<backend>"
            "-<runner>-t<threads>.json, gather them in profiles/qwen2.xlsx and chart the "
            "memory in profiles/qwen2-mem-<mode>-<device>-t<threads>.png:\n"
            "  python -m onnx_light benchmark --test-model qwen2 --num-hidden-layers 4"
            " --model-dtype float16 --device all --register onnx_light_cuda"
            " --register onnx_light_cpu --prefill-length 1024 --profile profiles/qwen2\n"
            "\nSave the full report as CSV or Excel (.xlsx):\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode all"
            " --no-compare --output benchmark.csv\n"
            "  python -m onnx_light benchmark --test-model qwen2 --mode all"
            " --no-compare --output benchmark.xlsx\n"
            "\nGenerate a four-layer Qwen2 with random weights (requires torch and yobx):\n"
            f"  python -m onnx_light benchmark --model-id {EXAMPLE_MODEL_ID}"
            " --no-pretrained --model-dtype float32 --num-hidden-layers 4 --no-compare\n"
            "\nOr generate the same model explicitly with yobx before benchmarking:\n"
            f"  python -m yobx model-id -m {EXAMPLE_MODEL_ID}"
            " --random-weights --num-hidden-layers 4 -o qwen-checkpoint\n"
            "  python -m yobx export qwen-checkpoint --format transformers --opset 18"
            " --block-contrib-ops no -o qwen.pipeline\n\n"
            "  python -m onnx_light pipeline-export qwen.pipeline -o qwen-onnx"
            " --prefix qwen --external-data\n"
            "  python -m onnx_light benchmark qwen-onnx/qwen.prefill.onnx "
            "--mode all --no-compare\n"
            "\nOther offline model sizes (random weights; no Hub download):\n"
            "  python -m onnx_light benchmark --test-model qwen3 --no-compare  # 1 layer\n"
            "  python -m onnx_light benchmark --test-model qwen2 --num-hidden-layers 4 "
            "--no-compare"
        ),
    )
    add_model_arguments(parser)
    parser.add_argument(
        "--mode",
        choices=("forward", "generate", "second-prompt", "all"),
        default="all",
        help=(
            "Forward (full-prompt prefill and one single-token decode), "
            "multi-token generation, a second prompt appended after a first generation "
            "(only the second turn is timed), or all of them (default)."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "all"),
        default="cpu",
        help=(
            "Benchmark CPU only (default), CUDA only, or both with --device all. "
            "CUDA requires onnx-light-cuda, CUDA-enabled PyTorch and a GPU."
        ),
    )
    parser.add_argument(
        "--prefill-length",
        "--prompt-length",
        dest="prompt_length",
        type=positive,
        default=256,
        metavar="TOKENS",
        help="Number of prompt tokens processed during prefill (default: 256).",
    )
    parser.add_argument(
        "--new-tokens",
        type=lambda value: _decode_steps(value, positive),
        default=10,
        help="New tokens per generation, including the first from prefill (default: 10, min: 2).",
    )
    parser.add_argument(
        "--second-prompt-length",
        type=positive,
        default=32,
        metavar="TOKENS",
        help=(
            "Number of prompt tokens appended after the first turn in the second-prompt "
            "scenario (default: 32)."
        ),
    )
    parser.add_argument(
        "--threads",
        type=positive,
        nargs="+",
        metavar="N",
        help=(
            "CPU thread counts to compare; CUDA uses only the first value. Defaults to one "
            "thread per available physical core, or per available logical CPU if unknown."
        ),
    )
    parser.add_argument("--warmup", type=nonnegative, default=2)
    parser.add_argument("--repeat", type=positive, default=10)
    parser.add_argument(
        "--no-compare", action="store_true", help="Omit ONNX Runtime / GenAI baselines"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=_report_output,
        metavar="PATH",
        help="Save all benchmark results as CSV or Excel, selected by .csv or .xlsx.",
    )
    parser.add_argument(
        "--profile",
        type=_profile_prefix,
        metavar="PREFIX",
        help=(
            "Profile every experiment, warm-up and timed runs included, into "
            "PREFIX-<mode>-<device>-<backend>-<runner>-t<threads>.json (Chrome trace "
            "format). ONNX Runtime and GenAI use their own profiler; onnx-light records "
            "runtime node events. PREFIX.xlsx then gathers one table per profile and, with "
            "matplotlib, PREFIX-mem-<mode>-<device>-t<threads>.png charts the memory over "
            "time of every runtime, with dashed lines between "
            "iterations. Reported timings include the profiling overhead."
        ),
    )
    parser.add_argument(
        "--optimize-cuda",
        action=argparse.BooleanOptionalAction,
        help="Apply CUDA graph optimizations (enabled by default on CUDA)",
    )
    parser.add_argument(
        "--last-token-logits",
        action="store_true",
        help="Compute only the last token's logits on CUDA (requires CUDA optimization)",
    )
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument(
        "--arena-retention",
        choices=_ARENA_RETENTION_POLICIES,
        help="How much freed memory the CPU and CUDA arenas keep for reuse: unbounded keeps "
        "every buffer like onnxruntime (default), shrink_after_run frees them when a step "
        "ends, run_peak keeps what the previous step allocated, frozen refuses new "
        "allocations or resizes after at least one warm-up run",
    )
    retention.add_argument(
        "--arena-retention-mib",
        "--cuda-arena-retention-mib",
        dest="arena_retention_mib",
        type=nonnegative,
        help="Keep at most this many MiB of freed memory per arena (0 disables reuse)",
    )
    progress = parser.add_mutually_exclusive_group()
    progress.add_argument(
        "-v", "--verbose", action="count", default=1, help="Increase progress detail on stderr"
    )
    progress.add_argument(
        "-q",
        "--quiet",
        action="store_const",
        const=0,
        dest="verbose",
        help="Hide progress on stderr",
    )
    add_registration(parser, dest="benchmark_registrations")
    parser.set_defaults(func=lambda args: _run_benchmark(args, parser))


def _decode_steps(value, positive):
    steps = positive(value)
    if steps < 2:
        raise argparse.ArgumentTypeError("expected at least 2 tokens to measure decode")
    return steps
