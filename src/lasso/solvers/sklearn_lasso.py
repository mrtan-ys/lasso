"""Scikit-learn Lasso baseline."""

from __future__ import annotations

from time import perf_counter
from typing import ClassVar

import numpy as np

from ..validation import check_x0
from ..metrics import kkt_residual, lasso_objective
from ..typing import ArrayLike
from .base import DEFAULT_KKT_TOL, LassoSolver, SolverResult


class SklearnLassoSolver(LassoSolver):
    """External baseline using :class:`sklearn.linear_model.Lasso`.

    scikit-learn minimizes
    ``1/(2n) ||Ax-b||^2 + alpha ||x||_1``.  We set ``alpha = lam / n`` so that
    its objective matches ``1/2 ||Ax-b||^2 + lam ||x||_1``.
    """

    name: ClassVar[str] = "sklearn"

    def __init__(
        self,
        A: ArrayLike,
        b: ArrayLike,
        lam: float,
        *,
        max_iter: int = 50_000,
        tol: float = 1e-14,
        selection: str = "cyclic",
        kkt_tol: float = DEFAULT_KKT_TOL,
    ) -> None:
        super().__init__(A, b, lam)
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if kkt_tol <= 0:
            raise ValueError("kkt_tol must be positive")
        self.max_iter = max_iter
        self.tol = tol
        self.selection = selection
        self.kkt_tol = kkt_tol

    def solve(self, *, x0: ArrayLike | None = None) -> SolverResult:
        try:
            from sklearn.linear_model import Lasso
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("scikit-learn is required for SklearnLassoSolver") from exc

        n_samples = self.A.shape[0]
        alpha = self.lam / n_samples
        model = Lasso(
            alpha=alpha,
            fit_intercept=False,
            max_iter=self.max_iter,
            tol=self.tol,
            selection=self.selection,
        )
        warm_start = x0 is not None
        if x0 is not None:
            model.coef_ = check_x0(x0, self.A.shape[1])
            model.warm_start = True

        start = perf_counter()
        model.fit(self.A, self.b)
        runtime = perf_counter() - start

        x = np.asarray(model.coef_, dtype=float).reshape(-1)
        kkt = kkt_residual(self.A, self.b, x, self.lam)
        converged = kkt <= self.kkt_tol and model.n_iter_ < self.max_iter

        return SolverResult(
            x=x,
            objective_history=np.asarray([lasso_objective(self.A, self.b, x, self.lam)]),
            n_iter=int(model.n_iter_),
            converged=converged,
            runtime=runtime,
            kkt_residual=kkt,
            name=self.name,
        )


def sklearn_lasso(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    max_iter: int = 50_000,
    tol: float = 1e-14,
    selection: str = "cyclic",
    kkt_tol: float = DEFAULT_KKT_TOL,
    x0: ArrayLike | None = None,
) -> SolverResult:
    """Functional wrapper around :class:`SklearnLassoSolver`."""
    solver = SklearnLassoSolver(
        A, b, lam, max_iter=max_iter, tol=tol, selection=selection, kkt_tol=kkt_tol
    )
    return solver.solve(x0=x0)
