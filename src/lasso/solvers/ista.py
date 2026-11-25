"""ISTA solver for the Lasso."""

from __future__ import annotations

from time import perf_counter
from typing import ClassVar

import numpy as np

from ..validation import check_x0
from ..metrics import kkt_residual, lasso_objective
from ..typing import ArrayLike, FloatArray
from .base import DEFAULT_KKT_TOL, LassoSolver, SolverResult
from .common import resolve_step_size, soft_threshold


class ISTASolver(LassoSolver):
    """Iterative shrinkage-thresholding algorithm (proximal gradient)."""

    name: ClassVar[str] = "ista"

    def __init__(
        self,
        A: ArrayLike,
        b: ArrayLike,
        lam: float,
        *,
        max_iter: int = 20_000,
        kkt_tol: float = DEFAULT_KKT_TOL,
        step_size: float | None = None,
    ) -> None:
        super().__init__(A, b, lam)
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if kkt_tol <= 0:
            raise ValueError("kkt_tol must be positive")
        self.max_iter = max_iter
        self.kkt_tol = kkt_tol
        self.step_size = resolve_step_size(self.A, step_size)

    def solve(self, *, x0: ArrayLike | None = None) -> SolverResult:
        n_features = self.A.shape[1]
        x: FloatArray = check_x0(x0, n_features)

        history: list[float] = [lasso_objective(self.A, self.b, x, self.lam)]
        kkt: float = kkt_residual(self.A, self.b, x, self.lam)
        start = perf_counter()
        converged = False
        n_iter = 0

        for iteration in range(1, self.max_iter + 1):
            gradient: FloatArray = self.A.T @ (self.A @ x - self.b)
            x_new: FloatArray = soft_threshold(x - self.step_size * gradient, self.step_size * self.lam)

            history.append(lasso_objective(self.A, self.b, x_new, self.lam))
            kkt = kkt_residual(self.A, self.b, x_new, self.lam)
            n_iter = iteration

            if kkt <= self.kkt_tol:
                x = x_new
                converged = True
                break
            x = x_new

        return SolverResult(
            x=x,
            objective_history=np.asarray(history, dtype=float),
            n_iter=n_iter,
            converged=converged,
            runtime=perf_counter() - start,
            kkt_residual=kkt,
            name=self.name,
        )


def ista(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    max_iter: int = 20_000,
    kkt_tol: float = DEFAULT_KKT_TOL,
    step_size: float | None = None,
    x0: ArrayLike | None = None,
) -> SolverResult:
    """Functional wrapper around :class:`ISTASolver`."""
    solver = ISTASolver(A, b, lam, max_iter=max_iter, kkt_tol=kkt_tol, step_size=step_size)
    return solver.solve(x0=x0)
