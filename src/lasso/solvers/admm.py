"""ADMM solver for the Lasso."""

from __future__ import annotations

from time import perf_counter
from typing import ClassVar

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..validation import check_x0
from ..metrics import kkt_residual, lasso_objective
from .base import DEFAULT_KKT_TOL, ArrayLike, LassoSolver, SolverResult
from .common import spectral_lipschitz, soft_threshold


class ADMMSolver(LassoSolver):
    """Alternating direction method of multipliers for the Lasso.

    The problem is written as ``min 1/2||Ax-b||^2 + lam||z||_1`` subject to
    ``x = z``.  The x-update is a regularized least-squares solve with a fixed
    factorization, and the z-update is soft thresholding.
    """

    name: ClassVar[str] = "admm"

    def __init__(
        self,
        A: ArrayLike,
        b: ArrayLike,
        lam: float,
        *,
        rho: float | None = None,
        max_iter: int = 20_000,
        kkt_tol: float = DEFAULT_KKT_TOL,
        adaptive_rho: bool = False,
        rho_tol: float = 10.0,
        rho_update_every: int = 10,
        rho_min: float | None = None,
    ) -> None:
        super().__init__(A, b, lam)
        if rho is None:
            rho = max(1.0, spectral_lipschitz(self.A) / 300.0)
        if rho <= 0:
            raise ValueError("rho must be positive")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if kkt_tol <= 0:
            raise ValueError("kkt_tol must be positive")
        if rho_tol <= 1:
            raise ValueError("rho_tol must be greater than one")
        if rho_update_every <= 0:
            raise ValueError("rho_update_every must be positive")
        self.rho = rho
        self.max_iter = max_iter
        self.kkt_tol = kkt_tol
        self.adaptive_rho = adaptive_rho
        self.rho_tol = rho_tol
        self.rho_update_every = rho_update_every
        self.rho_min = rho if rho_min is None else rho_min
        if self.rho_min <= 0:
            raise ValueError("rho_min must be positive")
        self._Atb = self.A.T @ self.b
        self._cho_factor = self._factorize(self.rho)

    def _factorize(self, rho: float) -> tuple[np.ndarray, bool]:
        """Return a Cholesky factor for the current penalty."""
        return cho_factor(
            self.A.T @ self.A + rho * np.eye(self.A.shape[1]),
            lower=True,
            check_finite=False,
        )

    def solve(self, *, x0: ArrayLike | None = None) -> SolverResult:
        z = check_x0(x0, self.A.shape[1])
        z_prev = z.copy()
        u = np.zeros_like(z)
        history: list[float] = []
        start = perf_counter()
        converged = False
        n_iter = 0
        kkt = kkt_residual(self.A, self.b, z, self.lam)

        for iteration in range(1, self.max_iter + 1):
            x = cho_solve(
                self._cho_factor,
                self._Atb + self.rho * (z - u),
                check_finite=False,
            )
            z_prev = z
            z = soft_threshold(x + u, self.lam / self.rho)
            u = u + x - z

            if (
                self.adaptive_rho
                and iteration % self.rho_update_every == 0
            ):
                primal = float(np.linalg.norm(x - z))
                dual = float(np.linalg.norm(self.rho * (z - z_prev)))
                if primal > self.rho_tol * dual:
                    self.rho *= 2.0
                    u /= 2.0
                    self._cho_factor = self._factorize(self.rho)
                # Only increase rho: this preserves a well-scaled initial
                # penalty and matches Algorithm 1 in the report.

            history.append(lasso_objective(self.A, self.b, x, self.lam))
            kkt = kkt_residual(self.A, self.b, x, self.lam)
            n_iter = iteration
            if kkt <= self.kkt_tol:
                converged = True
                break

        return SolverResult(
            x=x,
            objective_history=np.asarray(history, dtype=float),
            n_iter=n_iter,
            converged=converged,
            runtime=perf_counter() - start,
            kkt_residual=kkt_residual(self.A, self.b, x, self.lam),
            name=self.name,
        )


def admm(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    rho: float | None = None,
    max_iter: int = 20_000,
    kkt_tol: float = DEFAULT_KKT_TOL,
    adaptive_rho: bool = False,
    rho_tol: float = 10.0,
    rho_update_every: int = 10,
    rho_min: float | None = None,
    x0: ArrayLike | None = None,
) -> SolverResult:
    """Functional wrapper around :class:`ADMMSolver`."""
    solver = ADMMSolver(
        A,
        b,
        lam,
        rho=rho,
        max_iter=max_iter,
        kkt_tol=kkt_tol,
        adaptive_rho=adaptive_rho,
        rho_tol=rho_tol,
        rho_update_every=rho_update_every,
        rho_min=rho_min,
    )
    return solver.solve(x0=x0)
