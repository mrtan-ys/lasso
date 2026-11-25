"""Coordinate descent solver for the Lasso."""

from __future__ import annotations

from time import perf_counter
from typing import ClassVar

import numpy as np

from ..validation import check_x0
from ..metrics import kkt_residual, lasso_objective
from ..typing import ArrayLike, FloatArray
from .base import DEFAULT_KKT_TOL, LassoSolver, SolverResult
from .common import soft_threshold_scalar


class CoordinateDescentSolver(LassoSolver):
    """Cyclic coordinate descent with exact one-dimensional updates."""

    name: ClassVar[str] = "cd"

    def __init__(
        self,
        A: ArrayLike,
        b: ArrayLike,
        lam: float,
        *,
        max_sweeps: int = 10_000,
        kkt_tol: float = DEFAULT_KKT_TOL,
    ) -> None:
        super().__init__(A, b, lam)
        if max_sweeps <= 0:
            raise ValueError("max_sweeps must be positive")
        if kkt_tol <= 0:
            raise ValueError("kkt_tol must be positive")
        self.max_sweeps = max_sweeps
        self.kkt_tol = kkt_tol

    def solve(self, *, x0: ArrayLike | None = None) -> SolverResult:
        n_features = self.A.shape[1]
        x: FloatArray = check_x0(x0, n_features)
        residual: FloatArray = self.b - self.A @ x
        col_sq: FloatArray = np.einsum("ij,ij->j", self.A, self.A)

        history: list[float] = [lasso_objective(self.A, self.b, x, self.lam)]
        kkt: float = kkt_residual(self.A, self.b, x, self.lam)
        start = perf_counter()
        converged = False
        n_iter = 0

        for sweep in range(1, self.max_sweeps + 1):
            for j in range(n_features):
                if col_sq[j] <= 0.0:
                    continue
                xj_old = x[j]
                z = xj_old + float(self.A[:, j] @ residual) / col_sq[j]
                x[j] = soft_threshold_scalar(z, self.lam / col_sq[j])
                residual -= self.A[:, j] * (x[j] - xj_old)

            history.append(lasso_objective(self.A, self.b, x, self.lam))
            kkt = kkt_residual(self.A, self.b, x, self.lam)
            n_iter = sweep
            if kkt <= self.kkt_tol:
                converged = True
                break

        return SolverResult(
            x=x,
            objective_history=np.asarray(history, dtype=float),
            n_iter=n_iter,
            converged=converged,
            runtime=perf_counter() - start,
            kkt_residual=kkt,
            name=self.name,
        )


def coordinate_descent(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    max_sweeps: int = 10_000,
    kkt_tol: float = DEFAULT_KKT_TOL,
    x0: ArrayLike | None = None,
) -> SolverResult:
    """Functional wrapper around :class:`CoordinateDescentSolver`."""
    solver = CoordinateDescentSolver(A, b, lam, max_sweeps=max_sweeps, kkt_tol=kkt_tol)
    return solver.solve(x0=x0)
