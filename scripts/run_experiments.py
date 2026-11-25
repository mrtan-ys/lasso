#!/usr/bin/env python3
"""Reproduce the five-seed experiments and report figures.

Run from the repository root:

    python scripts/run_experiments.py

The script invokes the experiment CLI for seeds 0-4, aggregates the per-seed
CSVs, and writes vector figures for the report.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lasso.data import make_synthetic, split_train_test  # noqa: E402
from lasso.experiments.__main__ import main as experiment_main  # noqa: E402
from lasso.experiments.common import lambda_grid, lambda_max  # noqa: E402
from lasso.experiments.estimators import (  # noqa: E402
    evaluate_estimator,
    fit_elastic_net,
)
from lasso.experiments.sensitivity import (  # noqa: E402
    adaptive_admm_sweep,
    admm_rho_sweep,
    step_size_sweep,
)
from lasso.experiments.datasets import (  # noqa: E402
    load_california_housing,
    load_diabetes,
    prepare_train_test,
)
from lasso.metrics import lasso_objective, relative_error, support_metrics  # noqa: E402
from lasso.solvers import (  # noqa: E402
    CVXPYSolver,
    CoordinateDescentSolver,
    FISTASolver,
    ISTASolver,
)

SEEDS = list(range(5))
OUT = ROOT / "results" / "multiseed"
FIGDIR = ROOT / "results" / "figures"
METRICS = [
    "objective",
    "kkt_residual",
    "n_iter",
    "runtime",
    "n_nonzero",
    "relative_error",
    "support_precision",
    "support_recall",
    "support_f1",
]
FIGURE_SIZE = (6.0, 2.0)


def run_cli(args: list[str]) -> None:
    print("\n$ python -m lasso.experiments " + " ".join(args), flush=True)
    code = experiment_main(args)
    if code != 0:
        raise SystemExit(f"experiment CLI failed with exit code {code}")


def run_all_experiments() -> None:
    methods = "cd,ista,fista,cvxpy,sklearn,admm"
    for seed in SEEDS:
        common = ["--seed", str(seed), "--methods", methods, "--repeats", "3"]
        run_cli(
            [
                "synthetic",
                "--n", "200",
                "--p", "100",
                "--s", "10",
                "--sigma", "0.1",
                *common,
                "--skip-path",
                "--outdir", str(OUT / "lowdim" / f"seed{seed}"),
            ]
        )
        run_cli(
            [
                "synthetic",
                "--n", "200",
                "--p", "200",
                "--s", "20",
                "--sigma", "0.1",
                "--corr", "0.0",
                *common,
                "--skip-path",
                "--outdir", str(OUT / "corr0" / f"seed{seed}"),
            ]
        )
        run_cli(
            [
                "synthetic",
                "--n", "200",
                "--p", "200",
                "--s", "20",
                "--sigma", "0.1",
                "--corr", "0.8",
                *common,
                "--skip-path",
                "--outdir", str(OUT / "corr08" / f"seed{seed}"),
            ]
        )
        run_cli(
            [
                "synthetic",
                "--n", "200",
                "--p", "500",
                "--s", "20",
                "--sigma", "0.1",
                *common,
                "--n-lambdas", "30",
                "--outdir", str(OUT / "highdim" / f"seed{seed}"),
            ]
        )
        run_cli(
            [
                "real",
                "--dataset", "diabetes",
                "--seed", str(seed),
                "--methods", methods,
                "--repeats", "3",
                "--n-lambdas", "30",
                "--k", "5",
                "--outdir", str(OUT / "real" / f"seed{seed}"),
            ]
        )
        run_cli(
            [
                "real",
                "--dataset", "california_housing",
                "--seed", str(seed),
                "--methods", methods,
                "--repeats", "3",
                "--n-lambdas", "20",
                "--k", "5",
                "--outdir", str(OUT / "california" / f"seed{seed}"),
            ]
        )


def as_float(value: str) -> float | None:
    return None if value == "" else float(value)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def aggregate_benchmarks(group: str) -> None:
    rows: list[dict[str, str]] = []
    for seed in SEEDS:
        seed_dir = OUT / group / f"seed{seed}"
        filename = "real_benchmark.csv" if group in {"real", "california"} else "synthetic_benchmark.csv"
        rows.extend(read_csv(seed_dir / filename))

    methods = sorted({row["method"] for row in rows})
    summary: list[dict[str, object]] = []
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        for metric in METRICS:
            values = [as_float(row[metric]) for row in method_rows]
            values = [value for value in values if value is not None]
            if values:
                summary.append(
                    {
                        "method": method,
                        "metric": metric,
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values, ddof=0)),
                        "n": len(values),
                    }
                )

    with (OUT / group / "benchmark_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["method", "metric", "mean", "std", "n"]
        )
        writer.writeheader()
        writer.writerows(summary)


def aggregate_paths() -> None:
    path_rows: list[dict[str, object]] = []
    for seed in SEEDS:
        seed_dir = OUT / "highdim" / f"seed{seed}"
        path = np.load(seed_dir / "synthetic_path.npz")
        data = make_synthetic(n=200, p=500, s=20, sigma=0.1, seed=seed)
        lams = path["lams"]
        coefficients = path["coefficients"]
        for index, lam in enumerate(lams):
            support = support_metrics(coefficients[index], data.x_true)
            path_rows.append(
                {
                    "seed": seed,
                    "index": index,
                    "lambda_ratio": float(lam / lams[0]),
                    "log10_lambda_ratio": float(np.log10(lam / lams[0])),
                    "relative_error": relative_error(coefficients[index], data.x_true),
                    "support_precision": support["precision"],
                    "support_recall": support["recall"],
                    "support_f1": support["f1"],
                    "n_nonzero": int(path["n_nonzero"][index]),
                }
            )

    with (OUT / "highdim" / "path_metrics_by_seed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(path_rows[0]))
        writer.writeheader()
        writer.writerows(path_rows)

    summary: list[dict[str, object]] = []
    for index in range(30):
        rows = [row for row in path_rows if row["index"] == index]
        entry: dict[str, object] = {
            "index": index,
            "lambda_ratio": float(np.mean([row["lambda_ratio"] for row in rows])),
            "log10_lambda_ratio": float(
                np.mean([row["log10_lambda_ratio"] for row in rows])
            ),
        }
        for metric in [
            "relative_error",
            "support_precision",
            "support_recall",
            "support_f1",
            "n_nonzero",
        ]:
            values = np.asarray([row[metric] for row in rows], dtype=float)
            entry[f"{metric}_mean"] = float(values.mean())
            entry[f"{metric}_std"] = float(values.std(ddof=0))
        summary.append(entry)

    with (OUT / "highdim" / "path_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def aggregate_real_dataset(group: str, dataset_loader) -> None:
    dataset = dataset_loader()
    real_rows: list[dict[str, object]] = []
    curves: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for seed in SEEDS:
        seed_dir = OUT / group / f"seed{seed}"
        A_train, A_test, b_train, b_test = prepare_train_test(
            dataset.A, dataset.b, test_fraction=0.2, seed=seed
        )
        cv = np.load(seed_dir / "real_cv.npz")
        path = np.load(seed_dir / "real_path.npz")
        lams = path["lams"]
        coefficients = path["coefficients"]
        train_mse = np.mean((A_train @ coefficients.T - b_train[:, None]) ** 2, axis=0)
        test_mse = np.mean((A_test @ coefficients.T - b_test[:, None]) ** 2, axis=0)

        cv_index = int(cv["best_index"])
        test_index = int(np.argmin(test_mse))
        real_rows.append(
            {
                "seed": seed,
                "cv_best_lam": float(cv["best_lam"]),
                "cv_best_val_mse": float(cv["mean_val_mse"][cv_index]),
                "test_mse_at_cv_best": float(test_mse[cv_index]),
                "test_min_lam": float(lams[test_index]),
                "test_min_mse": float(test_mse[test_index]),
                "train_mse_at_cv_best": float(train_mse[cv_index]),
            }
        )
        curves.append(
            (
                lams / lams[0],
                cv["mean_train_mse"],
                cv["mean_val_mse"],
                train_mse,
                test_mse,
            )
        )

    group_dir = OUT / group
    with (group_dir / "seed_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(real_rows[0]))
        writer.writeheader()
        writer.writerows(real_rows)

    indexes = np.arange(len(curves[0][0]))
    summary: list[dict[str, object]] = []
    for index in indexes:
        entry: dict[str, object] = {
            "index": int(index),
            "lambda_ratio": float(curves[0][0][index]),
            "log10_lambda_ratio": float(np.log10(curves[0][0][index])),
        }
        for key, position in [
            ("cv_train", 1),
            ("cv_val", 2),
            ("test_train", 3),
            ("test_test", 4),
        ]:
            values = np.asarray([curve[position][index] for curve in curves], dtype=float)
            entry[f"{key}_mean"] = float(values.mean())
            entry[f"{key}_std"] = float(values.std(ddof=0))
        summary.append(entry)

    with (group_dir / "error_curve_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def aggregate_real() -> None:
    aggregate_real_dataset("real", load_diabetes)
    aggregate_real_dataset("california", load_california_housing)


def write_conditioning_summary() -> None:
    rows: list[dict[str, object]] = []
    for rho, group in [(0.0, "corr0"), (0.8, "corr08")]:
        for seed in SEEDS:
            data = make_synthetic(
                n=200, p=200, s=20, sigma=0.1, corr=rho, seed=seed
            )
            singular_values = np.linalg.svd(data.A, compute_uv=False)
            kappa = float((singular_values[0] / singular_values[-1]) ** 2)
            rows.append({"rho": rho, "seed": seed, "condition_number": kappa})

    with (OUT / "correlation_conditioning.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["rho", "seed", "condition_number"])
        writer.writeheader()
        writer.writerows(rows)


def write_stability_summary() -> None:
    data = make_synthetic(n=200, p=500, s=20, sigma=0.1, seed=0)
    path = np.load(OUT / "highdim" / "seed0" / "synthetic_path.npz")
    f1_scores = [
        support_metrics(coef, data.x_true)["f1"]
        for coef in path["coefficients"]
    ]
    selected_index = int(np.argmax(f1_scores))
    lam = float(path["lams"][selected_index])
    full_support = np.abs(path["coefficients"][selected_index]) > 1e-8

    rng = np.random.default_rng(2026)
    n_subsamples = 20
    subsample_fraction = 0.8
    selection_counts = np.zeros(data.A.shape[1], dtype=int)
    jaccard_values: list[float] = []

    for _ in range(n_subsamples):
        rows = rng.choice(
            data.A.shape[0],
            size=int(subsample_fraction * data.A.shape[0]),
            replace=False,
        )
        solver = CoordinateDescentSolver(data.A[rows], data.b[rows], lam)
        result = solver.solve()
        support = np.abs(result.x) > 1e-8
        selection_counts += support.astype(int)
        intersection = np.logical_and(support, full_support).sum()
        union = np.logical_or(support, full_support).sum()
        jaccard_values.append(float(intersection / max(union, 1)))

    frequencies = selection_counts / n_subsamples
    stable_support = frequencies >= 0.8
    stable_metrics = support_metrics(stable_support.astype(float), data.x_true)

    row = {
        "lambda": lam,
        "lambda_ratio": float(lam / path["lams"][0]),
        "n_subsamples": n_subsamples,
        "subsample_fraction": subsample_fraction,
        "mean_jaccard": float(np.mean(jaccard_values)),
        "std_jaccard": float(np.std(jaccard_values, ddof=0)),
        "n_stable": int(stable_support.sum()),
        "stable_precision": stable_metrics["precision"],
        "stable_recall": stable_metrics["recall"],
        "stable_f1": stable_metrics["f1"],
    }
    with (OUT / "highdim" / "stability_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def write_efficiency_figure() -> None:
    """Plot final KKT residual versus runtime for lowdim and corr08."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.7))
    for ax, group, title in [
        (axes[0], "lowdim", "low-dimensional"),
        (axes[1], "corr08", "correlated, $\\rho=0.8$"),
    ]:
        path = OUT / group / "benchmark_summary.csv"
        metrics: dict[str, dict[str, tuple[float, float]]] = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                metrics.setdefault(row["method"], {})[row["metric"]] = (
                    float(row["mean"]),
                    float(row["std"]),
                )
        for method, values in metrics.items():
            runtime = values["runtime"][0]
            kkt = values["kkt_residual"][0]
            ax.scatter(runtime, kkt, s=28, label=method)
            ax.annotate(method, (runtime, kkt), xytext=(4, 3), textcoords="offset points", fontsize=7)
        ax.axhline(1e-6, color="black", linestyle="--", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Runtime (s)", fontsize=10)
        ax.set_ylabel("Final KKT residual", fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(FIGDIR / "efficiency.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

def write_convergence_figure() -> None:
    def gap_histories(
        n: int, p: int, s: int, corr: float, seed: int
    ) -> dict[str, np.ndarray]:
        data = make_synthetic(n=n, p=p, s=s, sigma=0.1, corr=corr, seed=seed)
        lam = 0.1 * lambda_max(data.A, data.b)
        solvers = [
            CoordinateDescentSolver(data.A, data.b, lam),
            ISTASolver(data.A, data.b, lam),
            FISTASolver(data.A, data.b, lam),
        ]
        results = [solver.solve() for solver in solvers]
        reference = CVXPYSolver(data.A, data.b, lam).solve()
        fstar = lasso_objective(data.A, data.b, reference.x, lam)
        histories: dict[str, np.ndarray] = {}
        for solver, result in zip(solvers, results):
            values = np.minimum.accumulate(result.objective_history)
            histories[solver.name] = np.maximum(values - fstar, 1e-12)
        return histories

    settings = [
        ("low-dimensional", gap_histories(200, 100, 10, 0.0, 0), True),
        ("correlated, $\\rho=0.8$", gap_histories(200, 200, 20, 0.8, 0), False),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for ax, (title, histories, show_reference) in zip(axes, settings):
        for name, values in histories.items():
            ax.semilogy(np.arange(values.size), values, linewidth=1.2, label=name)
        if show_reference and "ista" in histories:
            k = np.arange(1, histories["ista"].size + 1)
            anchor = histories["ista"][0]
            ax.plot(k, anchor / k, "k:", linewidth=0.8, label=r"$\sim 1/k$")
            ax.plot(k, anchor / (k * k), "k--", linewidth=0.8, label=r"$\sim 1/k^2$")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Iteration", fontsize=10)
        ax.set_ylabel("Best-so-far gap", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_ylim(1e-13, None)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=True,
        edgecolor="0.65",
        facecolor="white",
        framealpha=1.0,
        borderpad=0.25,
        handletextpad=0.6,
        fontsize=10,
        handlelength=1.8,
        columnspacing=1.4,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIGDIR / "convergence.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

def write_report_figures() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)

    path_rows = read_csv(OUT / "highdim" / "path_summary.csv")
    x = np.asarray([float(row["log10_lambda_ratio"]) for row in path_rows])
    f1 = np.asarray([float(row["support_f1_mean"]) for row in path_rows])
    f1_std = np.asarray([float(row["support_f1_std"]) for row in path_rows])
    rel = np.asarray([float(row["relative_error_mean"]) for row in path_rows])
    rel_std = np.asarray([float(row["relative_error_std"]) for row in path_rows])

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.errorbar(
        x,
        f1,
        yerr=f1_std,
        fmt="o-",
        capsize=2.5,
        linewidth=1.0,
        markersize=3.5,
        label="support F1",
    )
    ax.errorbar(
        x,
        rel,
        yerr=rel_std,
        fmt="s-",
        capsize=2.5,
        linewidth=1.0,
        markersize=3.5,
        label="relative error",
    )
    peak_x = float(x[int(np.argmax(f1))])
    ax.axvline(peak_x, color="black", linestyle="--", linewidth=0.8, label="F1 peak")
    ax.invert_xaxis()
    ax.set_xlabel(r"$\log_{10}(\lambda/\lambda_{\max})$", fontsize=11)
    ax.set_ylabel("Metric", fontsize=11)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.07, 0.5),
        borderaxespad=0.0,
        frameon=True,
        edgecolor="0.65",
        facecolor="white",
        framealpha=1.0,
        borderpad=0.25,
        handletextpad=0.6,
        fontsize=10,
    )
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(FIGDIR / "path_summary.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    error_rows = read_csv(OUT / "real" / "error_curve_summary.csv")
    x = np.asarray([float(row["log10_lambda_ratio"]) for row in error_rows])

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    for key, label in [("cv_val", "CV validation"), ("test_test", "test")]:
        mean = np.asarray([float(row[f"{key}_mean"]) for row in error_rows])
        std = np.asarray([float(row[f"{key}_std"]) for row in error_rows])
        ax.plot(x, mean, linewidth=1.2, label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)
    selected_logs = []
    for seed in SEEDS:
        with np.load(OUT / "real" / f"seed{seed}" / "real_cv.npz") as cv:
            lams = cv["lams"]
            selected_logs.append(np.log10(lams[int(cv["best_index"])] / lams[0]))
    ax.axvline(
        float(np.mean(selected_logs)),
        color="black",
        linestyle="--",
        linewidth=0.8,
        label="mean selected log-ratio",
    )
    ax.invert_xaxis()
    ax.set_xlabel(r"$\log_{10}(\lambda/\lambda_{\max})$", fontsize=11)
    ax.set_ylabel("Mean squared error", fontsize=11)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.07, 0.5),
        borderaxespad=0.0,
        frameon=True,
        edgecolor="0.65",
        facecolor="white",
        framealpha=1.0,
        borderpad=0.25,
        handletextpad=0.6,
        fontsize=10,
    )
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(FIGDIR / "real_error_curve.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def write_sensitivity_experiments() -> None:
    """Run multi-seed step-size, ADMM-rho, and adaptive-rho experiments."""
    outdir = OUT / "sensitivity"
    outdir.mkdir(parents=True, exist_ok=True)
    multipliers = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)
    rho_multipliers = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)

    # Use fixed rho values from seed 0 so the sweep is comparable across seeds.
    low0 = make_synthetic(n=200, p=100, s=10, sigma=0.1, corr=0.0, seed=0)
    corr0 = make_synthetic(n=200, p=200, s=20, sigma=0.1, corr=0.8, seed=0)
    base_rho = {
        "lowdim": max(1.0, float(np.linalg.norm(low0.A, 2) ** 2) / 300.0),
        "corr08": max(1.0, float(np.linalg.norm(corr0.A, 2) ** 2) / 300.0),
    }
    rows = []
    for seed in SEEDS:
        low = make_synthetic(n=200, p=100, s=10, sigma=0.1, corr=0.0, seed=seed)
        lam_low = 0.1 * lambda_max(low.A, low.b)
        rows.extend(
            step_size_sweep(
                low.A,
                low.b,
                lam_low,
                problem="lowdim",
                multipliers=multipliers,
                max_iter=20_000,
            )
        )

        corr = make_synthetic(n=200, p=200, s=20, sigma=0.1, corr=0.8, seed=seed)
        lam_corr = 0.1 * lambda_max(corr.A, corr.b)
        for name, data, lam in [
            ("lowdim", low, lam_low),
            ("corr08", corr, lam_corr),
        ]:
            base_rho_seed = max(1.0, float(np.linalg.norm(data.A, 2) ** 2) / 300.0)
            actual_values = tuple(base_rho_seed * m for m in rho_multipliers)
            for row in admm_rho_sweep(
                data.A,
                data.b,
                lam,
                problem=name,
                rho_values=actual_values,
                max_iter=20_000,
            ):
                multiplier = row.value / base_rho_seed
                rows.append(replace(row, value=round(float(multiplier), 1)))
            rows.extend(adaptive_admm_sweep(data.A, data.b, lam, problem=name))

    summary_groups: dict[tuple[object, ...], list[object]] = {}
    for row in rows:
        if row.method == "admm-adaptive":
            continue
        key = (row.problem, row.method, row.parameter, row.value)
        summary_groups.setdefault(key, []).append(row)

    summary_rows = []
    for (problem, method, parameter, value), group in summary_groups.items():
        summary_rows.append(
            {
                "problem": problem,
                "method": method,
                "parameter": parameter,
                "value": value,
                "n_iter_mean": float(np.mean([row.n_iter for row in group])),
                "n_iter_std": float(np.std([row.n_iter for row in group], ddof=0)),
                "runtime_mean": float(np.mean([row.runtime for row in group])),
                "runtime_std": float(np.std([row.runtime for row in group], ddof=0)),
                "kkt_max": float(np.max([row.kkt_residual for row in group])),
                "n": len(group),
            }
        )
    summary_rows.sort(key=lambda row: (row["problem"], row["method"], row["parameter"], row["value"]))

    path = outdir / "sensitivity.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    adaptive_rows = [row for row in rows if row.method == "admm-adaptive"]
    adaptive_summary = []
    for problem in ["lowdim", "corr08"]:
        group = [row for row in adaptive_rows if row.problem == problem]
        adaptive_summary.append(
            {
                "problem": problem,
                "n_iter_mean": float(np.mean([row.n_iter for row in group])),
                "n_iter_std": float(np.std([row.n_iter for row in group], ddof=0)),
                "runtime_mean": float(np.mean([row.runtime for row in group])),
                "runtime_std": float(np.std([row.runtime for row in group], ddof=0)),
                "kkt_max": float(np.max([row.kkt_residual for row in group])),
                "n": len(group),
            }
        )
    adaptive_path = outdir / "admm_adaptive_summary.csv"
    with adaptive_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(adaptive_summary[0].keys()))
        writer.writeheader()
        writer.writerows(adaptive_summary)
    print(f"wrote sensitivity summary to {path}")
    print(f"wrote adaptive ADMM summary to {adaptive_path}")


def write_correlation_sweep() -> None:
    """Measure CD/ISTA/FISTA and F1 across correlation strengths."""
    outdir = OUT
    corr_values = (0.0, 0.2, 0.5, 0.8)
    rows = []
    for corr in corr_values:
        cd_iter, ista_iter, fista_iter, f1_values = [], [], [], []
        for seed in SEEDS:
            data = make_synthetic(n=200, p=200, s=20, sigma=0.1, corr=corr, seed=seed)
            lam = 0.1 * lambda_max(data.A, data.b)
            cd = CoordinateDescentSolver(data.A, data.b, lam).solve()
            ista = ISTASolver(data.A, data.b, lam).solve()
            fista = FISTASolver(data.A, data.b, lam).solve()
            cd_iter.append(cd.n_iter)
            ista_iter.append(ista.n_iter)
            fista_iter.append(fista.n_iter)
            f1_values.append(support_metrics(cd.x, data.x_true)["f1"])
        rows.append(
            {
                "corr": corr,
                "cd_iter_mean": float(np.mean(cd_iter)),
                "cd_iter_std": float(np.std(cd_iter, ddof=0)),
                "ista_iter_mean": float(np.mean(ista_iter)),
                "ista_iter_std": float(np.std(ista_iter, ddof=0)),
                "fista_iter_mean": float(np.mean(fista_iter)),
                "fista_iter_std": float(np.std(fista_iter, ddof=0)),
                "support_f1_mean": float(np.mean(f1_values)),
                "support_f1_std": float(np.std(f1_values, ddof=0)),
            }
        )
    path = outdir / "correlation_sweep.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote correlation sweep to {path}")


def write_convergence_rate_summary() -> None:
    """Record iterations to fixed objective-gap tolerances (seed 0)."""
    rows = []
    for label, n, p, s, corr in [
        ("lowdim", 200, 100, 10, 0.0),
        ("corr08", 200, 200, 20, 0.8),
    ]:
        data = make_synthetic(n=n, p=p, s=s, sigma=0.1, corr=corr, seed=0)
        lam = 0.1 * lambda_max(data.A, data.b)
        reference = CVXPYSolver(data.A, data.b, lam).solve()
        fstar = lasso_objective(data.A, data.b, reference.x, lam)
        for cls, name in [(ISTASolver, "ista"), (FISTASolver, "fista")]:
            result = cls(data.A, data.b, lam).solve()
            gap = np.maximum(
                np.minimum.accumulate(result.objective_history) - fstar,
                1e-12,
            )
            row = {"problem": label, "method": name}
            for tol in (1e-2, 1e-4, 1e-6, 1e-8):
                hits = np.flatnonzero(gap <= tol)
                row[f"gap_{tol:g}"] = int(hits[0]) if hits.size else ""
            rows.append(row)
    path = OUT / "convergence_rate_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote convergence-rate summary to {path}")


def write_paired_comparisons() -> None:
    """Compare iteration counts with paired log-ratios across seeds."""
    groups = {
        "lowdim": "lowdim",
        "corr08": "corr08",
    }
    pairs = (("cd", "ista"), ("cd", "fista"), ("ista", "fista"))
    rows = []
    for label, group in groups.items():
        per_seed: list[dict[str, int]] = []
        for seed in SEEDS:
            path = OUT / group / f"seed{seed}" / "synthetic_benchmark.csv"
            with path.open(newline="", encoding="utf-8") as handle:
                methods = {row["method"]: int(row["n_iter"]) for row in csv.DictReader(handle)}
            per_seed.append(methods)
        for first, second in pairs:
            logs = np.asarray(
                [np.log(method[first] / method[second]) for method in per_seed],
                dtype=float,
            )
            n = logs.size
            mean = float(logs.mean())
            half = float(student_t.ppf(0.975, n - 1) * logs.std(ddof=1) / np.sqrt(n))
            rows.append(
                {
                    "group": label,
                    "comparison": f"{first}/{second}",
                    "log_ratio_mean": mean,
                    "ratio": float(np.exp(mean)),
                    "ratio_ci_low": float(np.exp(mean - half)),
                    "ratio_ci_high": float(np.exp(mean + half)),
                    "first_wins": int(sum(method[first] < method[second] for method in per_seed)),
                    "n": n,
                }
            )
    path = OUT / "paired_iteration_tests.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote paired iteration tests to {path}")


def write_estimator_comparison() -> None:
    """Compare Lasso and elastic net at a fixed Lasso-equivalent lambda."""
    outdir = OUT / "estimators"
    outdir.mkdir(parents=True, exist_ok=True)
    l1_ratios = (1.0, 0.9, 0.5, 0.1)
    lambda_ratio = 0.0137
    raw_rows: list[dict[str, object]] = []

    for seed in SEEDS:
        data = make_synthetic(n=200, p=500, s=20, sigma=0.1, corr=0.0, seed=seed)
        A_train, A_test, b_train, b_test = split_train_test(
            data.A, data.b, test_fraction=0.2, seed=seed
        )
        lam = lambda_ratio * lambda_max(A_train, b_train)
        for l1_ratio in l1_ratios:
            coef = fit_elastic_net(
                A_train,
                b_train,
                lam,
                l1_ratio=l1_ratio,
            )
            row = evaluate_estimator(
                coef,
                A_test,
                b_test,
                data.x_true,
                l1_ratio=l1_ratio,
                lambda_ratio=lambda_ratio,
            )
            raw_rows.append({"seed": seed, **row.to_dict()})

    raw_path = outdir / "estimator_comparison_by_seed.csv"
    fieldnames = list(raw_rows[0].keys())
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_rows: list[dict[str, object]] = []
    metrics = [
        "lambda_ratio",
        "test_mse",
        "relative_error",
        "support_precision",
        "support_recall",
        "support_f1",
        "n_nonzero",
    ]
    for l1_ratio in l1_ratios:
        group = [row for row in raw_rows if row["l1_ratio"] == l1_ratio]
        summary: dict[str, object] = {"l1_ratio": l1_ratio}
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in group])
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(values.std(ddof=0))
        summary_rows.append(summary)

    summary_path = outdir / "estimator_comparison_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"wrote estimator comparison to {summary_path}")


def build_parser() -> argparse.ArgumentParser:
    """Build the reproduction-driver argument parser."""
    parser = argparse.ArgumentParser(
        description="Reproduce the five-seed Lasso experiments and report figures.",
    )
    parser.add_argument(
        "--seeds",
        default="0,1,2,3,4",
        help="comma-separated random seeds (default: 0,1,2,3,4)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")
    global SEEDS
    SEEDS = seeds

    run_all_experiments()
    for group in ["lowdim", "corr0", "corr08", "highdim", "real", "california"]:
        aggregate_benchmarks(group)
    aggregate_paths()
    aggregate_real()
    write_conditioning_summary()
    write_stability_summary()
    write_sensitivity_experiments()
    write_correlation_sweep()
    write_convergence_rate_summary()
    write_paired_comparisons()
    write_estimator_comparison()
    write_report_figures()
    write_convergence_figure()
    write_efficiency_figure()
    print("\nReproduction complete.")
    print(f"  summaries: {OUT}")
    print(f"  figures:   {FIGDIR}")


if __name__ == "__main__":
    main()
