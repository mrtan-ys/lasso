"""CSV and LaTeX export helpers for experiment results."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from os import PathLike

from .benchmark import BenchmarkResult


def _format(value: object, digits: int = 4) -> str:
    if value is None:
        return "--"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def write_benchmark_csv(
    results: Sequence[BenchmarkResult],
    path: str | PathLike[str],
) -> None:
    """Write benchmark results to a CSV file."""
    raw_rows = [result.to_dict() for result in results]
    if not raw_rows:
        raise ValueError("results must not be empty")
    fieldnames = list(raw_rows[0].keys())
    rows = [
        {key: ("" if value is None else value) for key, value in row.items()}
        for row in raw_rows
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def benchmark_to_latex(
    results: Sequence[BenchmarkResult],
    *,
    caption: str = "Lasso benchmark results.",
    label: str = "tab:benchmark",
) -> str:
    """Return a booktabs LaTeX table for benchmark results."""
    if not results:
        raise ValueError("results must not be empty")

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Method & Objective & KKT & Iter & Time (s) & NNZ & Rel. error & Support F1 \\\\",
        "\\midrule",
    ]
    for result in results:
        lines.append(
            " & ".join(
                [
                    result.method,
                    _format(result.objective),
                    _format(result.kkt_residual, 2),
                    str(result.n_iter),
                    _format(result.runtime, 3),
                    str(result.n_nonzero),
                    _format(result.relative_error),
                    _format(result.support_f1),
                ]
            )
            + " \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)
