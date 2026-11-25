"""Unified Lasso solver interface and implementations."""

from ..typing import ArrayLike, FloatArray, IntArray
from .admm import ADMMSolver, admm
from .base import DEFAULT_KKT_TOL, LassoSolver, SolverResult
from .common import (
    resolve_step_size,
    soft_threshold,
    soft_threshold_scalar,
    spectral_lipschitz,
)
from .coordinate_descent import CoordinateDescentSolver, coordinate_descent
from .cvxpy import CVXPYSolver, cvxpy_solve
from .fista import FISTASolver, fista
from .ista import ISTASolver, ista
from .sklearn_lasso import SklearnLassoSolver, sklearn_lasso


def default_solvers(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> tuple[LassoSolver, ...]:
    """Return the standard solver set for one Lasso instance."""
    return (
        CoordinateDescentSolver(A, b, lam, kkt_tol=kkt_tol),
        ISTASolver(A, b, lam, kkt_tol=kkt_tol),
        FISTASolver(A, b, lam, kkt_tol=kkt_tol),
        CVXPYSolver(A, b, lam, kkt_tol=kkt_tol),
    )


__all__ = [
    "ArrayLike",
    "FloatArray",
    "IntArray",
    "DEFAULT_KKT_TOL",
    "LassoSolver",
    "SolverResult",
    "ADMMSolver",
    "CoordinateDescentSolver",
    "ISTASolver",
    "SklearnLassoSolver",
    "FISTASolver",
    "CVXPYSolver",
    "admm",
    "coordinate_descent",
    "ista",
    "sklearn_lasso",
    "fista",
    "cvxpy_solve",
    "default_solvers",
    "soft_threshold",
    "soft_threshold_scalar",
    "spectral_lipschitz",
    "resolve_step_size",
]
