"""Benchmarking helpers for Lasso solvers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from ..typing import ArrayLike, FloatArray
from ..validation import check_problem
from ..data import SyntheticData, make_synthetic
from ..metrics import kkt_residual, lasso_objective, relative_error, support_metrics
from ..solvers import DEFAULT_KKT_TOL, LassoSolver, default_solvers
from .common import SUPPORT_TOL, lambda_max


@dataclass(frozen=True)
class BenchmarkResult:
    """One solver run on one Lasso instance."""

    method: str
    lam: float
    objective: float
    kkt_residual: float
    n_iter: int
    runtime: float
    converged: bool
    n_nonzero: int
    relative_error: float | None = None
    support_precision: float | None = None
    support_recall: float | None = None
    support_f1: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a plain dictionary suitable for CSV/reporting."""
        return asdict(self)


def benchmark_solvers(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    solvers: Sequence[LassoSolver] | None = None,
    repeats: int = 1,
    x_true: ArrayLike | None = None,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> list[BenchmarkResult]:
    """Run several solvers on one Lasso instance and collect diagnostics.

    ``repeats`` controls how many times each solver is run; the reported
    runtime is the median over repetitions.  The same solver instance is reused
    across repetitions, which is safe because solvers are stateless.
    """
    A_arr, b_arr, lam = check_problem(A, b, lam)
    if repeats < 1:
        raise ValueError("repeats must be positive")

    if solvers is None:
        solvers = default_solvers(A_arr, b_arr, lam, kkt_tol=kkt_tol)
    if len(solvers) == 0:
        raise ValueError("solvers must not be empty")

    true_arr: FloatArray | None = None
    if x_true is not None:
        true_arr = np.asarray(x_true, dtype=np.float64).reshape(-1)
        if true_arr.shape[0] != A_arr.shape[1]:
            raise ValueError(f"x_true must have length {A_arr.shape[1]}")

    results: list[BenchmarkResult] = []
    for solver in solvers:
        runtimes: list[float] = []
        last = None
        for _ in range(repeats):
            last = solver.solve()
            runtimes.append(last.runtime)
        assert last is not None

        kkt = (
            last.kkt_residual
            if last.kkt_residual is not None
            else kkt_residual(A_arr, b_arr, last.x, lam)
        )
        n_nonzero = int(np.count_nonzero(np.abs(last.x) > SUPPORT_TOL))
        relative: float | None = None
        precision: float | None = None
        recall: float | None = None
        f1: float | None = None
        if true_arr is not None:
            support = support_metrics(last.x, true_arr)
            relative = relative_error(last.x, true_arr)
            precision = support["precision"]
            recall = support["recall"]
            f1 = support["f1"]

        results.append(
            BenchmarkResult(
                method=last.name or solver.name,
                lam=float(lam),
                objective=lasso_objective(A_arr, b_arr, last.x, lam),
                kkt_residual=float(kkt),
                n_iter=last.n_iter,
                runtime=float(np.median(runtimes)),
                converged=last.converged,
                n_nonzero=n_nonzero,
                relative_error=relative,
                support_precision=precision,
                support_recall=recall,
                support_f1=f1,
            )
        )

    return results


def run_synthetic_experiment(
    n: int = 200,
    p: int = 500,
    s: int = 20,
    sigma: float = 0.1,
    corr: float = 0.0,
    seed: int = 0,
    *,
    lam_fraction: float = 0.1,
    repeats: int = 1,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> tuple[SyntheticData, list[BenchmarkResult]]:
    """Generate synthetic data and benchmark the default solver set."""
    data = make_synthetic(n=n, p=p, s=s, sigma=sigma, corr=corr, seed=seed)
    lam = lam_fraction * lambda_max(data.A, data.b)
    results = benchmark_solvers(
        data.A,
        data.b,
        lam,
        repeats=repeats,
        x_true=data.x_true,
        kkt_tol=kkt_tol,
    )
    return data, results
