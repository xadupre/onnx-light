"""Command-line implementation of ``python -m onnx_light diagnostic``."""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
from collections.abc import Callable

_SEVERITIES = ("info", "warning", "error")
_FORMATS = ("text", "json", "markdown", "html")


def parse_dims(value: str | None) -> dict[str, int]:
    """Parses ``name=value,...`` into a dictionary of symbolic dimension values.

    Returns:
        The mapping from dimension name to value.
    """
    dims: dict[str, int] = {}
    if not value:
        return dims
    for item in value.split(","):
        name, separator, number = item.partition("=")
        name = name.strip()
        if not separator or not name:
            raise ValueError(f"--dims expects name=value pairs, got {item!r}.")
        try:
            dims[name] = int(number)
        except ValueError as exc:
            raise ValueError(f"--dims value for {name!r} must be an integer.") from exc
    return dims


def _split_names(value: str | None) -> list[str] | None:
    if value is None:
        return None
    names = [name.strip() for name in value.split(",")]
    if not all(names):
        raise ValueError("Comma-separated lists must not contain empty names.")
    return names


def _validate_checks(names: list[str] | None, option: str) -> None:
    from onnx_light.onnx_core.optimization import registered_diagnostic_checks

    available = registered_diagnostic_checks()
    for name in names or []:
        if any(char in name for char in "?[]"):
            raise ValueError(f"{option}: {name!r} uses unsupported wildcard syntax; use '*'.")
        if not any(fnmatch.fnmatchcase(check, name) for check in available):
            raise ValueError(
                f"{option}: {name!r} matches no check. Available checks: {', '.join(available)}."
            )


def _key(diagnostic) -> tuple:
    return (
        diagnostic.check,
        tuple(diagnostic.graph_path),
        diagnostic.node,
        tuple(diagnostic.values),
        diagnostic.message,
    )


def _describe(diagnostic) -> dict:
    return {
        "check": diagnostic.check,
        "severity": diagnostic.severity,
        "graph_path": list(diagnostic.graph_path),
        "node": diagnostic.node,
        "message": diagnostic.message,
    }


def _diff(before, after) -> dict[str, list[dict]]:
    after_keys = {_key(d) for d in after.diagnostics}
    before_keys = {_key(d) for d in before.diagnostics}
    return {
        "fixed": [_describe(d) for d in before.diagnostics if _key(d) not in after_keys],
        "remaining": [_describe(d) for d in before.diagnostics if _key(d) in after_keys],
        "new": [_describe(d) for d in after.diagnostics if _key(d) not in before_keys],
    }


def _diff_lines(diff: dict[str, list[dict]], max_items: int) -> list[str]:
    lines = []
    for kind in ("fixed", "remaining", "new"):
        entries = diff[kind]
        lines.append(f"{kind}: {len(entries)}")
        shown = entries if max_items == 0 else entries[:max_items]
        for entry in shown:
            where = f" ({entry['node']})" if entry["node"] else ""
            lines.append(f"  - [{entry['severity']}] {entry['check']}{where}: {entry['message']}")
    return lines


def _render(report, diff, fmt: str, max_items: int) -> str:
    if fmt == "json":
        payload = json.loads(report.to_json())
        if diff is not None:
            payload["optimize"] = diff
        return json.dumps(payload, indent=2) + "\n"
    if fmt == "text":
        text = report.to_text(max_items)
        if diff is not None:
            text += "\nOptimization diff\n-----------------\n" + "\n".join(
                _diff_lines(diff, max_items)
            )
        return text.rstrip("\n") + "\n"
    if fmt == "markdown":
        text = report.to_markdown(max_items)
        if diff is not None:
            text += (
                "\n## Optimization diff\n\n```\n"
                + "\n".join(_diff_lines(diff, max_items))
                + "\n```\n"
            )
        return text.rstrip("\n") + "\n"
    text = report.to_html(max_items)
    if diff is not None:
        import html

        section = (
            "<h2>Optimization diff</h2><pre>"
            + html.escape("\n".join(_diff_lines(diff, max_items)))
            + "</pre>"
        )
        text = (
            text.replace("</body>", section + "</body>", 1)
            if "</body>" in text
            else text + section
        )
    return text


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def cmd_diagnose(args: argparse.Namespace) -> None:
    """Runs the ``diagnostic`` subcommand and exits with the documented status."""
    sys.exit(run_diagnose(args))


def run_diagnose(args: argparse.Namespace) -> int:
    """Diagnoses a model and writes the report.

    Returns:
        ``0`` on success, ``1`` when ``--fail-on`` is reached, ``2`` on a usage error or
        an invalid model.
    """
    from onnx_light.onnx import ModelProto, load
    from onnx_light.onnx_lib.checker import ValidationError, check_model
    from onnx_light.onnx_core.optimization import (
        ModelOptimizationOptions,
        diagnose,
        optimize_model,
    )
    from onnx_light.__main__ import _optimization_patterns

    try:
        dims = parse_dims(args.dims)
        checks = _split_names(args.check)
        skip_checks = _split_names(args.skip_check) or []
        _validate_checks(checks, "--check")
        _validate_checks(skip_checks, "--skip-check")
        selection = args.patterns
        patterns: list[str] | None = None
        if selection == "none":
            patterns = []
        elif selection not in (None, "default"):
            patterns = _optimization_patterns(selection)
        if patterns == []:
            skip_checks = [*skip_checks, "pattern.*"]
        if not os.path.isfile(args.model):
            return _fail(f"model file not found: {args.model!r}")
        model = load(args.model, load_external_data=False)
        if not isinstance(model, ModelProto):
            return _fail("diagnose requires an ONNX model, not a pipeline.")
        check_model(model, check_external_data_files=False)
    except (ValueError, OSError, RuntimeError, ValidationError) as exc:
        return _fail(str(exc))

    devices = ["cpu", "cuda"] if args.device == "all" else [args.device]
    min_severity = args.min_severity

    def run(proto, device):
        report = diagnose(
            proto,
            device=device,
            patterns=patterns,
            checks=checks,
            skip_checks=skip_checks,
            dims=dims,
            model_path=args.model,
        )
        report.filter_min_severity(min_severity)
        return report

    try:
        reports = {device: run(model, device) for device in devices}
        diffs: dict[str, dict | None] = dict.fromkeys(devices)
        if args.optimize:
            optimized = optimize_model(model, ModelOptimizationOptions(patterns=patterns))
            for device in devices:
                diffs[device] = _diff(reports[device], run(optimized, device))
    except (ValueError, RuntimeError) as exc:
        return _fail(str(exc))

    if len(devices) == 1:
        text = _render(reports[devices[0]], diffs[devices[0]], args.format, args.max_items)
    elif args.format == "json":
        payload = {
            "schema_version": 1,
            "reports": {
                device: json.loads(_render(reports[device], diffs[device], "json", 0))
                for device in devices
            },
        }
        text = json.dumps(payload, indent=2) + "\n"
    else:
        text = "\n".join(
            f"=== device: {device} ===\n"
            + _render(reports[device], diffs[device], args.format, args.max_items)
            for device in devices
        )

    try:
        if args.output:
            with open(args.output, "w", encoding="utf-8") as stream:
                stream.write(text)
        else:
            sys.stdout.write(text)
    except OSError as exc:
        return _fail(str(exc))

    if args.fail_on is not None:
        if any(report.reaches(args.fail_on) for report in reports.values()):
            return 1
    return 0


def add_diagnose_parser(
    subparsers,
    add_registration_argument: Callable[[argparse.ArgumentParser], None],
    parse_nonnegative_int: Callable[[str], int],
) -> argparse.ArgumentParser:
    """Adds the ``diagnostic`` subcommand to *subparsers*.

    Returns:
        The created parser.
    """
    parser = subparsers.add_parser(
        "diagnostic",
        aliases=["diagnose"],
        help="Diagnose a model without modifying it.",
        description=(
            "Reports forced view copies, duplicated information and patterns that could "
            "apply, without modifying the model."
        ),
        epilog=(
            "examples:\n"
            "  python -m onnx_light diagnostic model.onnx\n"
            "  python -m onnx_light diagnostic model.onnx --check 'view.*,duplicate.*' "
            "--format json -o report.json\n"
            "  python -m onnx_light diagnostic model.onnx --fail-on warning"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("model", help="Path to the input ONNX model.")
    parser.add_argument("--device", choices=("cpu", "cuda", "all"), default="cpu")
    add_registration_argument(parser)
    parser.add_argument(
        "--patterns",
        help="Comma-separated patterns or groups, 'default' (device patterns) or 'none'.",
    )
    parser.add_argument("--check", help="Comma-separated checks to run (globs accepted).")
    parser.add_argument("--skip-check", help="Comma-separated checks to skip (globs accepted).")
    parser.add_argument("--min-severity", choices=_SEVERITIES, default="info")
    parser.add_argument("--dims", help="Symbolic dimension values, e.g. batch=1,seq=1024.")
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Also diagnose the model after optimization and report the diff.",
    )
    parser.add_argument("--format", choices=_FORMATS, default="text")
    parser.add_argument("-o", "--output", help="Output file (default: stdout).")
    parser.add_argument(
        "--max-items",
        type=parse_nonnegative_int,
        default=50,
        help="Maximum items per check (default 50, 0 = unlimited).",
    )
    parser.add_argument(
        "--fail-on",
        choices=("warning", "error"),
        help="Exit with status 1 when a diagnostic reaches this severity.",
    )
    parser.set_defaults(func=cmd_diagnose)
    return parser
