"""Command-line interface for Lasso experiments."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np

from ..data import make_synthetic
from ..solvers import DEFAULT_KKT_TOL, LassoSolver
from ..typing import ArrayLike
from .benchmark import BenchmarkResult, benchmark_solvers
from .common import lambda_grid, lambda_max, make_solver
from .cross_validation import CrossValidationResult, cross_validate_lasso
from .datasets import load_dataset, prepare_train_test
from .paths import RegularizationPath, regularization_path
from .plots import (
    plot_convergence,
    plot_objective_vs_time,
    plot_regularization_path,
    plot_train_test_error,
)
from .reporting import benchmark_to_latex, write_benchmark_csv


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results"),
        help="directory for CSV, LaTeX, NPZ and PDF outputs (default: results)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for data generation and splitting (default: 0)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="number of repeated runs per solver; runtime is the median (default: 3)",
    )
    parser.add_argument(
        "--kkt-tol",
        type=float,
        default=DEFAULT_KKT_TOL,
        help=f"KKT stopping tolerance (default: {DEFAULT_KKT_TOL:g})",
    )
    parser.add_argument(
        "--n-lambdas",
        type=int,
        default=30,
        help="number of lambdas in the regularization grid (default: 30)",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=1e-3,
        help="smallest lambda as a fraction of lambda_max (default: 1e-3)",
    )
    parser.add_argument(
        "--methods",
        default="cd,ista,fista,cvxpy",
        help=(
            "comma-separated solvers used for the benchmark; "
            "choices: cd, ista, fista, cvxpy (default: cd,ista,fista,cvxpy)"
        ),
    )
    parser.add_argument(
        "--path-method",
        default="cd",
        help="solver used for the regularization path and cross-validation (default: cd)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="skip figure generation; still write CSV, TeX and NPZ files",
    )
    parser.add_argument(
        "--skip-path",
        action="store_true",
        help="skip the regularization-path computation and path plot",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the experiment CLI parser."""
    parser = argparse.ArgumentParser(
        prog="python -m lasso.experiments",
        description=(
            "Run Lasso experiments: benchmark CD/ISTA/FISTA/CVXPY, compute "
            "regularization paths, cross-validate lambda on real data, and "
            "write CSV/LaTeX/NPZ/PDF outputs."
        ),
        epilog=(
            "Examples:\n"
            "  python -m lasso.experiments synthetic --n 200 --p 500 --s 20\n"
            "  python -m lasso.experiments synthetic --methods cd,ista --repeats 1\n"
            "  python -m lasso.experiments real --dataset diabetes --k 5\n"
            "  python -m lasso.experiments real --methods cd --no-plots --skip-path"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    synthetic = subparsers.add_parser(
        "synthetic",
        help="run synthetic sparse-regression experiments",
        description=(
            "Generate b = A x* + noise, benchmark the selected solvers, and "
            "optionally compute a regularization path."
        ),
    )
    _add_common_arguments(synthetic)
    synthetic.add_argument(
        "--n", type=int, default=200, help="number of observations (default: 200)"
    )
    synthetic.add_argument(
        "--p", type=int, default=500, help="number of features (default: 500)"
    )
    synthetic.add_argument(
        "--s", type=int, default=20, help="number of true nonzero coefficients (default: 20)"
    )
    synthetic.add_argument(
        "--sigma",
        type=float,
        default=0.1,
        help="standard deviation of the Gaussian noise (default: 0.1)",
    )
    synthetic.add_argument(
        "--corr",
        type=float,
        default=0.0,
        help="column correlation strength in [0, 1) (default: 0.0)",
    )
    synthetic.add_argument(
        "--lambda-fraction",
        type=float,
        default=0.1,
        help="benchmark lambda as a fraction of lambda_max (default: 0.1)",
    )

    real = subparsers.add_parser(
        "real",
        help="run experiments on a real regression data set",
        description=(
            "Split and standardize a real data set, run K-fold cross-validation, "
            "benchmark at the selected lambda, and compute a regularization path."
        ),
    )
    _add_common_arguments(real)
    real.add_argument(
        "--dataset",
        default="diabetes",
        help="real data set name: diabetes or california_housing (default: diabetes)",
    )
    real.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="fraction of observations used for testing (default: 0.2)",
    )
    real.add_argument(
        "--k", type=int, default=5, help="number of cross-validation folds (default: 5)"
    )

    return parser


def _make_solvers(
    methods: str,
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    kkt_tol: float,
) -> list[LassoSolver]:
    names = [name.strip().lower() for name in methods.split(",") if name.strip()]
    if not names:
        raise ValueError("--methods must contain at least one solver")
    return [
        make_solver(name, A, b, lam, kkt_tol=kkt_tol)
        for name in names
    ]


def _save_benchmark(
    results: Sequence[BenchmarkResult],
    outdir: Path,
    prefix: str,
    caption: str,
) -> None:
    write_benchmark_csv(results, outdir / f"{prefix}_benchmark.csv")
    (outdir / f"{prefix}_benchmark.tex").write_text(
        benchmark_to_latex(results, caption=caption, label=f"tab:{prefix}_benchmark"),
        encoding="utf-8",
    )


def _save_path(path: RegularizationPath, outdir: Path, prefix: str) -> None:
    np.savez(
        outdir / f"{prefix}_path.npz",
        lams=path.lams,
        coefficients=path.coefficients,
        objectives=path.objectives,
        kkt_residuals=path.kkt_residuals,
        n_nonzero=path.n_nonzero,
        runtimes=path.runtimes,
        converged=np.asarray(path.converged, dtype=bool),
    )


def _save_cv(cv: CrossValidationResult, outdir: Path, prefix: str) -> None:
    np.savez(
        outdir / f"{prefix}_cv.npz",
        lams=cv.lams,
        mean_train_mse=cv.mean_train_mse,
        mean_val_mse=cv.mean_val_mse,
        std_val_mse=cv.std_val_mse,
        best_index=cv.best_index,
        best_lam=cv.best_lam,
    )


def _print_benchmark(results: Sequence[BenchmarkResult]) -> None:
    print(f"{'method':>8} {'objective':>14} {'kkt':>10} {'iter':>8} {'time(s)':>10} {'nnz':>5}")
    for result in results:
        print(
            f"{result.method:>8} {result.objective:14.6f} "
            f"{result.kkt_residual:10.2e} {result.n_iter:8d} "
            f"{result.runtime:10.4f} {result.n_nonzero:5d}"
        )


def _run_synthetic(args: argparse.Namespace) -> int:
    data = make_synthetic(
        n=args.n,
        p=args.p,
        s=args.s,
        sigma=args.sigma,
        corr=args.corr,
        seed=args.seed,
    )
    lam = args.lambda_fraction * lambda_max(data.A, data.b)
    solvers = _make_solvers(
        args.methods, data.A, data.b, lam, kkt_tol=args.kkt_tol
    )

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    results = benchmark_solvers(
        data.A,
        data.b,
        lam,
        solvers=solvers,
        repeats=args.repeats,
        x_true=data.x_true,
        kkt_tol=args.kkt_tol,
    )
    _save_benchmark(results, outdir, "synthetic", "Synthetic Lasso benchmark results.")
    _print_benchmark(results)

    if not args.no_plots:
        histories = {
            solver.name: solver.solve().objective_history
            for solver in solvers
        }
        fig = plot_convergence(
            histories,
            save_path=outdir / "synthetic_convergence.pdf",
        )
        plt.close(fig)
        fig = plot_objective_vs_time(
            results,
            save_path=outdir / "synthetic_objective_vs_time.pdf",
        )
        plt.close(fig)

    if not args.skip_path:
        lams = lambda_grid(data.A, data.b, args.n_lambdas, args.ratio)
        path = regularization_path(
            data.A,
            data.b,
            lams,
            method=args.path_method,
            kkt_tol=args.kkt_tol,
        )
        _save_path(path, outdir, "synthetic")
        if not args.no_plots:
            fig = plot_regularization_path(
                path.lams,
                path.coefficients,
                save_path=outdir / "synthetic_path.pdf",
            )
            plt.close(fig)

    print(f"wrote synthetic results to {outdir}")
    return 0


def _run_real(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    A_train, A_test, b_train, b_test = prepare_train_test(
        dataset.A,
        dataset.b,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    lams = lambda_grid(A_train, b_train, args.n_lambdas, args.ratio)
    cv = cross_validate_lasso(
        A_train,
        b_train,
        lams,
        method=args.path_method,
        k=args.k,
        seed=args.seed,
        kkt_tol=args.kkt_tol,
    )
    _save_cv(cv, outdir, "real")
    print(f"best CV lambda: {cv.best_lam:.6g} (index {cv.best_index})")

    solvers = _make_solvers(
        args.methods, A_train, b_train, cv.best_lam, kkt_tol=args.kkt_tol
    )
    results = benchmark_solvers(
        A_train,
        b_train,
        cv.best_lam,
        solvers=solvers,
        repeats=args.repeats,
        kkt_tol=args.kkt_tol,
    )
    _save_benchmark(results, outdir, "real", "Diabetes Lasso benchmark results.")
    _print_benchmark(results)

    with (outdir / "real_test_mse.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "train_mse", "test_mse"])
        for solver in solvers:
            fitted = solver.solve().x
            train_mse = float(np.mean((A_train @ fitted - b_train) ** 2))
            test_mse = float(np.mean((A_test @ fitted - b_test) ** 2))
            writer.writerow([solver.name, f"{train_mse:.8g}", f"{test_mse:.8g}"])
            print(f"test MSE ({solver.name}): {test_mse:.6g}")

    if not args.no_plots:
        histories = {
            solver.name: solver.solve().objective_history
            for solver in solvers
        }
        fig = plot_convergence(
            histories,
            save_path=outdir / "real_convergence.pdf",
        )
        plt.close(fig)
        fig = plot_objective_vs_time(
            results,
            save_path=outdir / "real_objective_vs_time.pdf",
        )
        plt.close(fig)
        fig = plot_train_test_error(
            cv.lams,
            cv.mean_train_mse,
            cv.mean_val_mse,
            val_std=cv.std_val_mse,
            best_lam=cv.best_lam,
            save_path=outdir / "real_cv_error.pdf",
        )
        plt.close(fig)

    if not args.skip_path:
        path = regularization_path(
            A_train,
            b_train,
            lams,
            method=args.path_method,
            kkt_tol=args.kkt_tol,
        )
        _save_path(path, outdir, "real")
        if not args.no_plots:
            fig = plot_regularization_path(
                path.lams,
                path.coefficients,
                save_path=outdir / "real_path.pdf",
            )
            plt.close(fig)

    print(f"wrote real-data results to {outdir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the experiment CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "synthetic":
        return _run_synthetic(args)
    if args.command == "real":
        return _run_real(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
