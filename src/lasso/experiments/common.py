"""Shared helpers for the experiment package."""

from __future__ import annotations

from typing import Literal

import numpy as np

from ..typing import ArrayLike, FloatArray
from ..validation import check_problem
from ..solvers import (
    DEFAULT_KKT_TOL,
    ADMMSolver,
    SklearnLassoSolver,
    CVXPYSolver,
    CoordinateDescentSolver,
    FISTASolver,
    ISTASolver,
    LassoSolver,
)

MethodName = Literal["cd", "ista", "fista", "cvxpy", "sklearn", "admm"]
SUPPORT_TOL = 1e-8


def make_solver(
    method: MethodName | str,
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> LassoSolver:
    """Construct a solver by name for a fixed Lasso instance."""
    method = method.lower()
    if method == "cd":
        return CoordinateDescentSolver(A, b, lam, kkt_tol=kkt_tol)
    if method == "ista":
        return ISTASolver(A, b, lam, kkt_tol=kkt_tol)
    if method == "fista":
        return FISTASolver(A, b, lam, kkt_tol=kkt_tol)
    if method == "cvxpy":
        return CVXPYSolver(A, b, lam, kkt_tol=kkt_tol)
    if method == "sklearn":
        return SklearnLassoSolver(A, b, lam, kkt_tol=kkt_tol)
    if method == "admm":
        return ADMMSolver(A, b, lam, kkt_tol=kkt_tol)
    raise ValueError(f"unknown method {method!r}; expected cd, ista, fista, cvxpy, sklearn or admm")


def lambda_max(A: ArrayLike, b: ArrayLike) -> float:
    """Return ``||A^T b||_infty``, the smallest lambda with x = 0 optimal."""
    A_arr, b_arr, _ = check_problem(A, b, 0.0)
    gradient = A_arr.T @ b_arr
    if gradient.size == 0:
        return 0.0
    return float(np.max(np.abs(gradient)))


def lambda_grid(
    A: ArrayLike,
    b: ArrayLike,
    n_lambdas: int = 30,
    ratio: float = 1e-3,
) -> FloatArray:
    """Return a descending logarithmic grid from lambda_max to ratio*lambda_max."""
    if n_lambdas < 1:
        raise ValueError("n_lambdas must be positive")
    if not 0 < ratio < 1:
        raise ValueError("ratio must be in (0, 1)")

    lam_max = lambda_max(A, b)
    if lam_max <= 0:
        return np.zeros(n_lambdas, dtype=np.float64)
    return np.logspace(
        np.log10(lam_max),
        np.log10(lam_max * ratio),
        n_lambdas,
        dtype=np.float64,
    )


def check_lambdas(lams: ArrayLike) -> FloatArray:
    """Validate and flatten a non-negative lambda grid."""
    lams_arr: FloatArray = np.asarray(lams, dtype=np.float64).reshape(-1)
    if lams_arr.size == 0:
        raise ValueError("lams must contain at least one value")
    if not np.isfinite(lams_arr).all():
        raise ValueError("lams contains NaN or infinite values")
    if np.any(lams_arr < 0):
        raise ValueError("lams must be non-negative")
    return lams_arr
