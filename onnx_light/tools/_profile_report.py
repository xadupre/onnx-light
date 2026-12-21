# SPDX-License-Identifier: Apache-2.0
"""Summarizes benchmark profiles in one Excel workbook."""

from __future__ import annotations

from importlib.util import find_spec
from io import BytesIO
from itertools import zip_longest
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Callable

from ._tabular_report import CellValue, append_excel_rows

_RUN_LABEL = re.compile(r"(warmup|repeat) \d+")
_COLORS = ("1F77B4", "FF7F0E", "2CA02C", "D62728", "9467BD", "8C564B")
_BACKENDS = {
    "onnx-light-cpu": "ol",
    "onnx-light-cuda": "ol",
    "onnxruntime": "ort",
    "onnxruntime-genai": "genai",
}
_RUNNERS = {"generation-state": "state", "generator": "gen"}
#: First column of the chart data, which lies to the right of the chart.
CHART_DATA_COLUMN = 22
#: Maximum number of points plotted per memory curve; peaks are preserved.
MAX_CHART_POINTS = 4000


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


def memory_curve(trace: list[dict[str, Any]], origin: float) -> list[tuple[float, float]]:
    """Returns ``(milliseconds since origin, MiB in use)`` after each node.

    Curves longer than :data:`MAX_CHART_POINTS` keep the largest value of each
    group of consecutive points.
    """
    points = sorted(
        (
            (event["ts"] + event["dur"] - origin) / 1000,
            int(event["args"]["mem_bytes_in_use"]) / 2**20,
        )
        for event in trace
        if event.get("cat") == "Node"
        and "mem_bytes_in_use" in event.get("args", {})
        and event["ts"] + event["dur"] >= origin
    )
    group = -(-len(points) // MAX_CHART_POINTS)
    if group <= 1:
        return points
    return [
        max(points[start : start + group], key=lambda point: point[1])
        for start in range(0, len(points), group)
    ]


def _table(trace: list[dict[str, Any]]) -> list[list[CellValue]]:
    columns = ["cat", "name", "ts", "dur", "tid"]
    arguments = list(dict.fromkeys(key for event in trace for key in event.get("args", {})))

    def cell(value: Any) -> CellValue:
        if isinstance(value, (dict, list)):
            return json.dumps(value)
        if isinstance(value, str) and value.isdigit():
            return int(value)
        return value

    rows: list[list[CellValue]] = [columns + arguments]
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


def render_chart(title: str, curves: list[tuple[str, list, list[float]]]) -> BytesIO:
    """Returns a PNG image of the memory curves with dashed iteration lines."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(16, 7), dpi=100, layout="constrained")
    axes = figure.subplots()
    for index, (label, points, boundaries) in enumerate(curves):
        color = f"#{_COLORS[index % len(_COLORS)]}"
        axes.plot(
            [time for time, _ in points], [value for _, value in points], color=color, label=label
        )
        for boundary in boundaries:
            axes.axvline(boundary, color=color, linestyle="--", linewidth=0.8)
    axes.set_title(f"{title}: memory in use")
    axes.set_xlabel("time since the first run (ms)")
    axes.set_ylabel("memory in use (MiB)")
    axes.grid(alpha=0.3)
    axes.legend()
    image = BytesIO()
    figure.savefig(image, format="png")
    image.seek(0)
    return image


def _add_chart(sheet, title: str, curves: list[tuple[str, list, list[float]]]) -> None:
    from openpyxl.chart import Reference, ScatterChart, Series

    top = max((value for _, points, _ in curves for _, value in points), default=0.0) or 1.0
    columns: list[list[CellValue]] = []
    for label, points, boundaries in curves:
        lines: list[CellValue] = []
        heights: list[CellValue] = []
        for boundary in boundaries:
            lines += [boundary, boundary, None]
            heights += [0.0, top, None]
        columns += [
            [f"{label} time (ms)", *(time for time, _ in points)],
            [f"{label} memory (MiB)", *(value for _, value in points)],
            [f"{label} iteration (ms)", *lines],
            [f"{label} iteration", *heights],
        ]
    padding = [None] * (CHART_DATA_COLUMN - 1)
    append_excel_rows(sheet, (padding + list(row) for row in zip_longest(*columns)))

    if find_spec("matplotlib") is not None:
        from openpyxl.drawing.image import Image

        # Some viewers do not render Excel charts; an image shows everywhere.
        sheet.add_image(Image(render_chart(title, curves)), "A1")
        return
    chart = ScatterChart(scatterStyle="line")
    chart.title = f"{title}: memory in use"
    chart.x_axis.title = "time since the first run (ms)"
    chart.y_axis.title = "memory in use (MiB)"
    chart.x_axis.delete = False
    chart.x_axis.axPos = "b"
    chart.y_axis.delete = False
    chart.display_blanks = "gap"
    chart.width, chart.height = 32, 14
    for index, (label, points, boundaries) in enumerate(curves):
        color = _COLORS[index % len(_COLORS)]
        first = CHART_DATA_COLUMN + 4 * index
        for offset, size, name, dashed in (
            (0, len(points), label, False),
            (2, 3 * len(boundaries), f"{label} iterations", True),
        ):
            if size == 0:
                continue
            series = Series(
                Reference(sheet, min_col=first + offset + 1, min_row=2, max_row=size + 1),
                Reference(sheet, min_col=first + offset, min_row=2, max_row=size + 1),
                title=name,
            )
            series.marker.symbol = "none"
            series.smooth = False
            series.graphicalProperties.line.solidFill = color
            series.graphicalProperties.line.width = 9525 if dashed else 19050
            if dashed:
                series.graphicalProperties.line.dashStyle = "dash"
            chart.series.append(series)
    sheet.add_chart(chart, "A1")


def write_profile_workbook(
    path: Path, rows: list[dict[str, Any]], progress: Callable[[str], None] | None = None
) -> None:
    """Writes one table per profile and one memory chart per experiment.

    ``rows`` are benchmark report rows with a ``profile`` file. An experiment
    gathers the backends and runners sharing a mode, device and thread count;
    its chart plots their memory in use over time, with a dashed line at the
    start of every run after the first. ``progress`` receives a message
    before and after every step.
    """
    from openpyxl import Workbook

    begin = perf_counter()

    def report(message: str) -> None:
        if progress is not None:
            progress(f"{message} [{perf_counter() - begin:.1f}s]")

    workbook = Workbook(write_only=True)
    index = workbook.create_sheet("profiles")
    append_excel_rows(
        index,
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

    def experiment(row):
        return row["mode"], row["device"], row["threads"]

    # Charts come right after the index; they are filled once every trace is read.
    charts = {
        key: workbook.create_sheet(f"mem-{key[0]}-{key[1]}-t{key[2]}")
        for key in sorted({experiment(row) for row in rows})
    }
    curves = []
    for number, row in enumerate(rows, 1):
        name = _sheet_name(row)
        report(f"profile {number}/{len(rows)}: reading {row['profile']}")
        trace = load_trace(Path(row["profile"]))
        report(f"profile {number}/{len(rows)}: adding sheet {name!r} ({len(trace)} records)")
        append_excel_rows(workbook.create_sheet(name), _table(trace))
        starts = iteration_starts(trace, row["new_tokens"])
        origin = starts[0] if starts else 0.0
        points = memory_curve(trace, origin)
        curves.append(
            (
                row,
                f"{row['backend']} [{row['runner']}]",
                points,
                [(start - origin) / 1000 for start in starts[1:]],
            )
        )
        report(
            f"profile {number}/{len(rows)}: {len(points)} memory points, "
            f"{len(starts)} iterations"
        )
        del trace
    for key, sheet in charts.items():
        report(f"adding chart {sheet.title}")
        _add_chart(
            sheet,
            sheet.title,
            [
                (label, points, lines)
                for row, label, points, lines in curves
                if experiment(row) == key
            ],
        )
    with TemporaryDirectory(dir=path.parent, prefix=".onnx-light-profiles-") as directory:
        staged = Path(directory) / path.name
        report(f"saving {path}")
        workbook.save(staged)
        staged.replace(path)
    report(f"saved {path}")
