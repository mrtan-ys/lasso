"""Regularization-path experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..typing import ArrayLike, FloatArray, IntArray
from ..validation import check_problem
from ..metrics import kkt_residual, lasso_objective
from ..solvers import DEFAULT_KKT_TOL
from .common import MethodName, SUPPORT_TOL, check_lambdas, make_solver


@dataclass(frozen=True)
class RegularizationPath:
    """Solutions and diagnostics along a sequence of lambda values."""

    lams: FloatArray
    coefficients: FloatArray
    objectives: FloatArray
    kkt_residuals: FloatArray
    n_nonzero: IntArray
    runtimes: FloatArray
    converged: tuple[bool, ...]


def regularization_path(
    A: ArrayLike,
    b: ArrayLike,
    lams: ArrayLike,
    *,
    method: MethodName | str = "cd",
    kkt_tol: float = DEFAULT_KKT_TOL,
    warm_start: bool = True,
) -> RegularizationPath:
    """Solve the Lasso along a lambda grid, optionally using warm starts."""
    A_arr, b_arr, _ = check_problem(A, b, 0.0)
    lams_arr = check_lambdas(lams)

    coefficients: list[FloatArray] = []
    objectives: list[float] = []
    residuals: list[float] = []
    n_nonzero: list[int] = []
    runtimes: list[float] = []
    converged: list[bool] = []
    previous_x: FloatArray | None = None

    for lam in lams_arr:
        solver = make_solver(method, A_arr, b_arr, float(lam), kkt_tol=kkt_tol)
        result = solver.solve(x0=previous_x if warm_start else None)
        coefficients.append(result.x)
        objectives.append(lasso_objective(A_arr, b_arr, result.x, float(lam)))
        residuals.append(
            result.kkt_residual
            if result.kkt_residual is not None
            else kkt_residual(A_arr, b_arr, result.x, float(lam))
        )
        n_nonzero.append(int(np.count_nonzero(np.abs(result.x) > SUPPORT_TOL)))
        runtimes.append(result.runtime)
        converged.append(result.converged)
        previous_x = result.x

    return RegularizationPath(
        lams=lams_arr,
        coefficients=np.vstack(coefficients),
        objectives=np.asarray(objectives, dtype=np.float64),
        kkt_residuals=np.asarray(residuals, dtype=np.float64),
        n_nonzero=np.asarray(n_nonzero, dtype=np.int64),
        runtimes=np.asarray(runtimes, dtype=np.float64),
        converged=tuple(converged),
    )
