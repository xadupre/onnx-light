# SPDX-License-Identifier: Apache-2.0
"""Writes report tables as CSV or Excel cells."""

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openpyxl.worksheet.worksheet import Worksheet

CellValue = str | int | float | bool | None


def _csv_value(value: CellValue) -> CellValue:
    if isinstance(value, str) and (
        value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))
    ):
        return "'" + value
    return value


def write_csv(path: Path, rows: Iterable[Iterable[CellValue]]) -> None:
    """Writes CSV rows and protects text fields from formula interpretation."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(map(_csv_value, row) for row in rows)


def append_excel_rows(sheet: "Worksheet", rows: Iterable[Iterable[CellValue]]) -> None:
    """Appends rows while preserving all text as literal Excel cells."""
    from openpyxl.cell import Cell

    def literal(value: CellValue) -> Cell | CellValue:
        if not isinstance(value, str):
            return value
        cell = Cell(sheet, row=1, column=1, value=value)
        cell.data_type = "s"
        return cell

    for row in rows:
        sheet.append([literal(value) for value in row])
