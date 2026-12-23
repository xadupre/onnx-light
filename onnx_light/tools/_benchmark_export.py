# SPDX-License-Identifier: Apache-2.0
"""Model export and cache management for the LLM benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import errno
from multiprocessing import get_context
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time

EXAMPLE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MODEL_CACHE = Path.home() / ".cache" / "onnx-light-cpu" / "benchmark-models"
TEST_MODEL_LAYERS = {"qwen2": 2, "qwen3": 1}
DEFAULT_MODEL_OPSET = 18


def add_model_arguments(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "model", nargs="?", type=Path, help="Local ONNX LLM with past/present KV caches"
    )
    group = parser.add_argument_group(
        "model generation", "Export and cache a model with the yobx block builder."
    )
    source.add_argument("--model-id", help=f"Hugging Face model ID, e.g. {EXAMPLE_MODEL_ID}")
    source.add_argument(
        "--test-model",
        choices=tuple(TEST_MODEL_LAYERS),
        help="Offline tiny model from the yobx block tests: qwen2 (2 layers), qwen3 (1 layer)",
    )
    group.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        help="Download pretrained weights instead of using random ones (default: random)",
    )
    group.add_argument(
        "--model-dtype", choices=("float32", "float16", "bfloat16"), help="Default: float32"
    )
    group.add_argument(
        "--model-opset",
        type=int,
        metavar="N",
        help=f"ONNX opset of the exported model, at least 18 (default: {DEFAULT_MODEL_OPSET}); "
        "opset 23 or newer exports Attention instead of basic operators",
    )
    group.add_argument(
        "--num-hidden-layers",
        type=int,
        metavar="N",
        help="Override decoder layers; -1 keeps the Hub or test model's default depth",
    )
    group.add_argument(
        "--model-cache", type=Path, help=f"Cache directory (default: {DEFAULT_MODEL_CACHE})"
    )


def check_model_arguments(args, parser):
    if args.model is None and args.model_id is None and args.test_model is None:
        parser.error("specify a local model, --model-id or --test-model")
    options = ("pretrained", "model_dtype", "model_opset", "num_hidden_layers", "model_cache")
    if args.model is not None:
        given = [
            f"--{name.replace('_', '-')}" for name in options if getattr(args, name) is not None
        ]
        if given:
            parser.error(f"{', '.join(given)} requires --model-id or --test-model")
        return
    if args.test_model is not None:
        if args.pretrained:
            parser.error("--pretrained is not supported with --test-model")
    else:
        parts = args.model_id.split("/")
        if len(parts) > 2 or any(
            not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part)
            or part.endswith((".", "-"))
            or ".." in part
            or "--" in part
            for part in parts
        ):
            parser.error("--model-id expects a Hugging Face repository ID (NAME or OWNER/NAME)")
    if args.num_hidden_layers is not None and (
        args.num_hidden_layers == 0 or args.num_hidden_layers < -1
    ):
        parser.error("--num-hidden-layers must be positive or -1")
    if args.model_opset is not None and args.model_opset < 18:
        parser.error("--model-opset must be at least 18")


@contextmanager
def _cache_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".generation.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            if lock.seek(0, 2) == 0:
                lock.write(b"\0")
                lock.flush()
            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if sys.platform == "win32":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _make_test_model(name, layers, dtype):
    """Builds the tiny Qwen architectures from yobx's block parity tests."""
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen3Config

    config_cls = Qwen2Config if name == "qwen2" else Qwen3Config
    config = config_cls(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        **({"head_dim": 16} if name == "qwen3" else {}),
    )
    return AutoModelForCausalLM.from_config(config, dtype=dtype).eval()


def _export_model(
    model_id, test_model, destination, pretrained, layers, dtype, opset, contrib_ops
):
    with _cache_lock(destination.parent):
        if destination.is_file():
            return
        import torch
        from yobx.torch.in_transformers.builders import build_block_checkpoint
        from yobx.transformers_model import load_transformers_model

        from ..onnx import save

        torch_dtype = getattr(torch, dtype)
        checkpoint = destination.parent / "checkpoint"
        if not checkpoint.is_dir():
            torch.manual_seed(0)
            if test_model is None:
                model = load_transformers_model(
                    model_id,
                    random_weights=not pretrained,
                    num_hidden_layers=None if layers == -1 else layers,
                    dtype=torch_dtype,
                    task="causal-lm",
                )
            else:
                model = _make_test_model(test_model, layers, torch_dtype)
            with TemporaryDirectory(dir=destination.parent) as staging:
                model.save_pretrained(Path(staging) / "checkpoint")
                (Path(staging) / "checkpoint").replace(checkpoint)
        pipeline = build_block_checkpoint(
            checkpoint,
            destination.with_suffix(".pipeline"),
            dtype=torch_dtype,
            target_opset=opset,
            contrib_ops=contrib_ops,
        )
        # The decoder graph shares the pipeline's relative Safetensors paths.
        with TemporaryDirectory(dir=destination.parent) as staging:
            staged_model = Path(staging) / destination.name
            save(pipeline.prefill, str(staged_model))
            staged_model.replace(destination)


def resolve_model(args, progress):
    if args.model is not None:
        return args.model.resolve(strict=True)
    layers = args.num_hidden_layers if args.num_hidden_layers is not None else -1
    if layers == -1 and args.test_model is not None:
        layers = TEST_MODEL_LAYERS[args.test_model]
    dtype = args.model_dtype or "float32"
    opset = getattr(args, "model_opset", None) or DEFAULT_MODEL_OPSET
    weights = "pretrained" if args.pretrained else "random"
    layer_label = "default" if layers == -1 else f"{layers}layers"
    contrib_ops = (
        args.test_model is None
        and args.device == "cpu"
        and ("onnx_light_cpu", "register_kernels") in args.benchmark_registrations
    )
    flavor = "" if contrib_ops else "-standard"
    cache = (args.model_cache or DEFAULT_MODEL_CACHE).resolve()
    source = (
        cache / "unit-test-models" / args.test_model
        if args.test_model is not None
        else cache / args.model_id.replace("/", "--")
    )
    destination = (
        source / f"{weights}-{layer_label}-{dtype}{flavor}-opset{opset}" / "model.onnx"
    ).resolve()
    if not destination.is_relative_to(cache):
        raise ValueError(f"Model destination {destination} is outside the model cache {cache}.")
    with _cache_lock(destination.parent):
        if destination.is_file():
            progress(f"Reusing generated model {destination}")
            return destination
    progress(
        f"Generating {destination} from {args.test_model or args.model_id} "
        "with the yobx block builder"
    )
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        pool.submit(
            _export_model,
            args.model_id,
            args.test_model,
            destination,
            args.pretrained,
            layers,
            dtype,
            opset,
            contrib_ops,
        ).result()
    return destination
