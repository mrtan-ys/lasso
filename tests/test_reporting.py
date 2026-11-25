import csv

import pytest

from lasso.experiments import BenchmarkResult
from lasso.experiments import benchmark_to_latex, write_benchmark_csv


@pytest.fixture()
def results():
    return [
        BenchmarkResult(
            method="cd",
            lam=0.1,
            objective=3.0,
            kkt_residual=1e-8,
            n_iter=10,
            runtime=0.01,
            converged=True,
            n_nonzero=3,
            relative_error=0.2,
            support_precision=1.0,
            support_recall=0.75,
            support_f1=0.857,
        ),
        BenchmarkResult(
            method="ista",
            lam=0.1,
            objective=3.1,
            kkt_residual=2e-7,
            n_iter=20,
            runtime=0.02,
            converged=True,
            n_nonzero=4,
        ),
    ]


def test_write_benchmark_csv(results, tmp_path):
    path = tmp_path / "results.csv"
    write_benchmark_csv(results, path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["method"] == "cd"
    assert float(rows[0]["objective"]) == pytest.approx(3.0)
    assert rows[1]["relative_error"] == ""


def test_benchmark_to_latex_contains_table_markup(results):
    latex = benchmark_to_latex(results, caption="Test table", label="tab:test")
    assert "\\begin{tabular}" in latex
    assert "\\toprule" in latex
    assert "cd" in latex
    assert "ista" in latex
    assert "\\label{tab:test}" in latex
