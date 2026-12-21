# SPDX-License-Identifier: Apache-2.0
"""Summarizes benchmark profiles in an Excel workbook and memory charts."""

from __future__ import annotations

from importlib.util import find_spec
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Callable, Literal

from ._tabular_report import CellValue, append_excel_rows

_RUN_LABEL = re.compile(r"(warmup|repeat) \d+")
_COLORS = ("#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B")
_BACKENDS = {
    "onnx-light-cpu": "ol",
    "onnx-light-cuda": "ol",
    "onnxruntime": "ort",
    "onnxruntime-genai": "genai",
}
_RUNNERS = {"generation-state": "state", "generator": "gen"}


def load_trace(path: Path) -> list[dict[str, Any]]:
    """Loads a Chrome trace written by ONNX Runtime or onnx-light."""
    return json.loads(path.read_text(encoding="utf-8"))


def iteration_starts(trace: list[dict[str, Any]], steps: int) -> list[float]:
    """Returns the start of every warm-up or timed run, in microseconds.

    onnx-light traces label each run. ONNX Runtime traces have one ``model_run``
    per step, so every ``steps`` consecutive runs make one iteration. Returns
    only the first ``model_run`` when the count is not a multiple of ``steps``.
    """
    sessions = [event for event in trace if event.get("cat") == "Session"]
    runs = [event["ts"] for event in sessions if _RUN_LABEL.fullmatch(event["name"])]
    if runs:
        return sorted(runs)
    model_runs = sorted(event["ts"] for event in sessions if event["name"] == "model_run")
    if len(model_runs) % steps:
        return model_runs[:1]
    return model_runs[::steps]


def run_end(trace: list[dict[str, Any]]) -> float | None:
    """Returns the end of the last warm-up or timed run, in microseconds.

    The runs are the labelled ``Session`` spans of onnx-light or the
    ``model_run`` spans of ONNX Runtime, and the node records otherwise.
    """
    runs = [
        event
        for event in trace
        if event.get("cat") == "Session"
        and (event["name"] == "model_run" or _RUN_LABEL.fullmatch(event["name"]))
    ]
    events = runs or [event for event in trace if event.get("cat") == "Node"]
    return max((event["ts"] + event["dur"] for event in events), default=None)


def memory_curve(
    trace: list[dict[str, Any]], origin: float, since: float | None = None
) -> list[tuple[float, float, float | None]]:
    """Returns ``(milliseconds since origin, MiB in use, MiB held)`` at the start of each node.

    The memory in use is what the live tensors take in the arena; the memory
    held is the arena capacity, live or retained for reuse
    (``mem_arena_held``, reported by onnx-light and ONNX Runtime), or ``None``
    when the profile does not report it. Nodes starting before ``since``,
    ``origin`` by default, are ignored.

    A node allocates its outputs when it starts, so the memory it leaves in
    use holds from its start to the start of the next node; the curve is a
    staircase. A last point closes the step of the last node at its end.
    """

    def held(args: dict[str, Any]) -> float | None:
        value = args.get("mem_arena_held")
        return None if value is None else int(value) / 2**20

    nodes = sorted(
        (
            event["ts"],
            event["ts"] + event["dur"],
            int(event["args"]["mem_bytes_in_use"]) / 2**20,
            held(event["args"]),
        )
        for event in trace
        if event.get("cat") == "Node"
        and "mem_bytes_in_use" in event.get("args", {})
        and event["ts"] >= (origin if since is None else since)
    )
    points = [((start - origin) / 1000, used, kept) for start, _, used, kept in nodes]
    if nodes:
        last = max(end for _, end, _, _ in nodes)
        points.append(((last - origin) / 1000, points[-1][1], points[-1][2]))
    return points


def _table(trace: list[dict[str, Any]]) -> list[list[CellValue]]:
    columns = ["cat", "name", "ts", "dur", "tid"]
    arguments = list(dict.fromkeys(key for event in trace for key in event.get("args", {})))

    def cell(value: Any) -> CellValue:
        if isinstance(value, (dict, list)):
            return json.dumps(value)
        if isinstance(value, str) and value.isdigit():
            return int(value)
        return value

    rows: list[list[CellValue]] = [[*columns, *arguments]]
    for event in trace:
        args = event.get("args", {})
        rows.append(
            [cell(event.get(column)) for column in columns]
            + [cell(args.get(argument)) for argument in arguments]
        )
    return rows


def _sheet_name(row: dict[str, Any]) -> str:
    backend = _BACKENDS.get(row["backend"], row["backend"])
    runner = _RUNNERS.get(row["runner"], row["runner"])
    return f"{row['mode']}-{row['device']}-{backend}-{runner}-t{row['threads']}"[:31]


def workbook_path(prefix: Path) -> Path:
    """Returns the Excel workbook gathering every profile of a benchmark."""
    return prefix.with_name(f"{prefix.name}.xlsx")


def chart_path(prefix: Path, mode: str, device: str, threads: int) -> Path:
    """Returns the image of the memory chart of one experiment."""
    return prefix.with_name(f"{prefix.name}-mem-{mode}-{device}-t{threads}.png")


def run_kinds(starts: list[float], warmup: int, repeat: int) -> list[tuple[float, str]]:
    """Tags every run start with ``warmup`` or ``repeat``, or ``run`` when the count differs."""
    if len(starts) != warmup + repeat:
        return [(start, "run") for start in starts]
    return [
        (start, "warmup" if index < warmup else "repeat") for index, start in enumerate(starts)
    ]


def save_chart(
    path: Path, title: str, curves: list[tuple[str, list, list[tuple[float, str]], float | None]]
) -> None:
    """Saves a PNG image of the memory curves.

    Each curve is ``(label, points, run starts, end)``, a run start being
    ``(time, kind)`` from :func:`run_kinds`. Dotted lines mark warm-up starts,
    dashed lines timed-run starts, and a solid line the end of the last run.
    The end is labelled with its time.
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure = Figure(figsize=(16, 7), dpi=100, layout="constrained")
    axes = figure.subplots()
    styles: dict[str, Literal[":", "--", "-."]] = {"warmup": ":", "repeat": "--", "run": "-."}

    def mark(time: float, color: str, text: str) -> None:
        axes.annotate(
            f"{text} at {time:.1f} ms",
            (time, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-4, -6),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="top",
            color=color,
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1},
        )

    held = False
    for index, (label, points, starts, end) in enumerate(curves):
        color = _COLORS[index % len(_COLORS)]
        times = [time for time, _, _ in points]
        axes.plot(
            times,
            [used for _, used, _ in points],
            color=color,
            label=label,
            drawstyle="steps-post",
            linewidth=1,
        )
        if points and all(kept is not None for _, _, kept in points):
            capacity = [kept for _, _, kept in points]
            axes.fill_between(times, capacity, step="post", color=color, alpha=0.12, linewidth=0)
            axes.plot(
                times, capacity, color=color, drawstyle="steps-post", linewidth=0.6, alpha=0.6
            )
            held = True
        for time, kind in starts:
            axes.axvline(time, color=color, linestyle=styles[kind], linewidth=0.9)
        if end is not None:
            axes.axvline(end, color=color, linewidth=2)
            mark(end, color, f"{label} ends")
    axes.set_title(f"{title}: memory in use")
    axes.set_xlabel("time since the first timed run (ms), warm-ups are negative")
    axes.set_ylabel("memory in use, arena capacity shaded (MiB)")
    axes.grid(alpha=0.3)
    handles, _ = axes.get_legend_handles_labels()
    kinds = {kind for _, _, starts, _ in curves for _, kind in starts}
    handles += [
        Line2D([], [], color="gray", linestyle=styles[kind], label=f"{kind} start")
        for kind in styles
        if kind in kinds
    ]
    handles.append(Line2D([], [], color="gray", linewidth=2, label="end"))
    if held:
        handles.append(Patch(color="gray", alpha=0.25, label="arena capacity (held)"))
    # Outside the axes, the legend hides no curve and no label.
    axes.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    with TemporaryDirectory(dir=path.parent, prefix=".onnx-light-chart-") as directory:
        staged = Path(directory) / path.name
        figure.savefig(staged, format="png")
        staged.replace(path)


def write_profile_report(
    prefix: Path, rows: list[dict[str, Any]], progress: Callable[[str], None] | None = None
) -> list[Path]:
    """Writes one table per profile in a workbook and one memory chart per experiment.

    ``rows`` are benchmark report rows with a ``profile`` file. The workbook
    is :func:`workbook_path`. An experiment gathers the backends and runners
    sharing a mode, device and thread count; its image, :func:`chart_path`,
    plots their memory in use over time, with a dashed line at the start of
    every run after the first. Charts need matplotlib and are skipped without
    it. ``progress`` receives a message before and after every step.

    Returns:
        The files written.
    """
    from openpyxl import Workbook

    begin = perf_counter()

    def report(message: str) -> None:
        if progress is not None:
            progress(f"{message} [{perf_counter() - begin:.1f}s]")

    workbook = Workbook(write_only=True)
    append_excel_rows(
        workbook.create_sheet("profiles"),
        [
            ["sheet", "mode", "device", "backend", "runner", "threads", "runs", "file"],
            *(
                [
                    _sheet_name(row),
                    row["mode"],
                    row["device"],
                    row["backend"],
                    row["runner"],
                    row["threads"],
                    row["warmup"] + row["repeat"],
                    row["profile"],
                ]
                for row in rows
            ),
        ],
    )
    charts = find_spec("matplotlib") is not None
    if not charts:
        report("matplotlib is not installed, no memory chart")
    curves = []
    for number, row in enumerate(rows, 1):
        name = _sheet_name(row)
        report(f"profile {number}/{len(rows)}: reading {row['profile']}")
        trace = load_trace(Path(row["profile"]))
        report(f"profile {number}/{len(rows)}: adding sheet {name!r} ({len(trace)} records)")
        append_excel_rows(workbook.create_sheet(name), _table(trace))
        if charts:
            starts = iteration_starts(trace, row["new_tokens"])
            kinds = run_kinds(starts, row["warmup"], row["repeat"])
            # Every profile starts its timed runs at 0; warm-ups are negative.
            origin = next(
                (start for start, kind in kinds if kind == "repeat"), starts[0] if starts else 0.0
            )
            points = memory_curve(trace, origin, starts[0] if starts else None)
            end = run_end(trace)
            curves.append(
                (
                    (row["mode"], row["device"], row["threads"]),
                    f"{row['backend']} [{row['runner']}]",
                    points,
                    [((start - origin) / 1000, kind) for start, kind in kinds],
                    None if end is None else (end - origin) / 1000,
                )
            )
            report(
                f"profile {number}/{len(rows)}: {len(points)} memory points, "
                f"{len(starts)} iterations"
            )
        del trace
    written = []
    path = workbook_path(prefix)
    with TemporaryDirectory(dir=path.parent, prefix=".onnx-light-profiles-") as directory:
        staged = Path(directory) / path.name
        report(f"saving {path}")
        workbook.save(staged)
        staged.replace(path)
    written.append(path)
    for mode, device, threads in sorted({key for key, *_ in curves}):
        path = chart_path(prefix, mode, device, threads)
        report(f"saving {path}")
        save_chart(
            path,
            f"{mode}-{device}-t{threads}",
            [
                (label, points, starts, end)
                for key, label, points, starts, end in curves
                if key == (mode, device, threads)
            ],
        )
        written.append(path)
    report("done")
    return written
