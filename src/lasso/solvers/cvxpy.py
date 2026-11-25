"""CVXPY reference solver for the Lasso."""

from __future__ import annotations

from time import perf_counter
from typing import ClassVar

import numpy as np

from ..validation import check_x0
from ..metrics import kkt_residual
from ..typing import ArrayLike, FloatArray
from .base import DEFAULT_KKT_TOL, LassoSolver, SolverResult


class CVXPYSolver(LassoSolver):
    """Reference solver using CVXPY's QP/SOCP machinery.

    CVXPY is imported lazily so that the rest of the package can be used
    without it.
    """

    name: ClassVar[str] = "cvxpy"

    def __init__(
        self,
        A: ArrayLike,
        b: ArrayLike,
        lam: float,
        *,
        solver: str | None = None,
        kkt_tol: float = DEFAULT_KKT_TOL,
    ) -> None:
        super().__init__(A, b, lam)
        if kkt_tol <= 0:
            raise ValueError("kkt_tol must be positive")
        self.solver = solver
        self.kkt_tol = kkt_tol

    def solve(self, *, x0: ArrayLike | None = None) -> SolverResult:
        try:
            import cvxpy as cp
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("cvxpy is required for CVXPYSolver") from exc

        n_features = self.A.shape[1]
        x = cp.Variable(n_features)
        warm_start = x0 is not None
        if x0 is not None:
            x.value = check_x0(x0, n_features)

        objective = 0.5 * cp.sum_squares(self.A @ x - self.b) + self.lam * cp.norm1(x)
        problem = cp.Problem(cp.Minimize(objective))

        start = perf_counter()
        problem.solve(solver=self.solver, warm_start=warm_start)
        runtime = perf_counter() - start

        if x.value is None:
            raise RuntimeError(f"CVXPY failed with status {problem.status}")

        n_iter = int(getattr(problem.solver_stats, "num_iters", 0) or 0)
        x_value: FloatArray = np.asarray(x.value, dtype=np.float64).reshape(-1)
        kkt = kkt_residual(self.A, self.b, x_value, self.lam)
        converged = problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} and kkt <= self.kkt_tol

        return SolverResult(
            x=x_value,
            objective_history=np.asarray([float(problem.value)], dtype=float),
            n_iter=n_iter,
            converged=converged,
            runtime=runtime,
            kkt_residual=kkt,
            name=self.name,
        )


def cvxpy_solve(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    solver: str | None = None,
    kkt_tol: float = DEFAULT_KKT_TOL,
    x0: ArrayLike | None = None,
) -> SolverResult:
    """Functional wrapper around :class:`CVXPYSolver`."""
    return CVXPYSolver(A, b, lam, solver=solver, kkt_tol=kkt_tol).solve(x0=x0)
