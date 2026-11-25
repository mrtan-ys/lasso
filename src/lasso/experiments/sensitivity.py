"""Sensitivity experiments for solver step sizes and ADMM penalty parameters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np

from ..metrics import kkt_residual, lasso_objective
from ..solvers import (
    DEFAULT_KKT_TOL,
    ADMMSolver,
    FISTASolver,
    ISTASolver,
    spectral_lipschitz,
)
from ..typing import ArrayLike


@dataclass(frozen=True)
class SensitivityRow:
    """One solver run in a sensitivity sweep."""

    problem: str
    method: str
    parameter: str
    value: float
    n_iter: int
    converged: bool
    kkt_residual: float
    objective: float
    runtime: float

    def to_dict(self) -> dict[str, object]:
        """Return a plain dictionary suitable for CSV export."""
        return asdict(self)


def _safe_result_row(
    *,
    problem: str,
    method: str,
    parameter: str,
    value: float,
    result: object,
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
) -> SensitivityRow:
    x = np.asarray(getattr(result, "x"), dtype=np.float64)
    objective = lasso_objective(A, b, x, lam)
    kkt = kkt_residual(A, b, x, lam)
    finite = isfinite(objective) and isfinite(kkt)
    return SensitivityRow(
        problem=problem,
        method=method,
        parameter=parameter,
        value=float(value),
        n_iter=int(getattr(result, "n_iter")),
        converged=bool(getattr(result, "converged")) and finite,
        kkt_residual=kkt if finite else float("inf"),
        objective=objective if finite else float("inf"),
        runtime=float(getattr(result, "runtime")),
    )


def step_size_sweep(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    problem: str = "synthetic",
    multipliers: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5),
    max_iter: int = 20_000,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> list[SensitivityRow]:
    """Run ISTA and FISTA with step sizes ``c / ||A||_2^2``."""
    if any(c <= 0 for c in multipliers):
        raise ValueError("step-size multipliers must be positive")
    lipschitz = spectral_lipschitz(A)
    if lipschitz <= 0:
        raise ValueError("A must have positive spectral norm")

    rows: list[SensitivityRow] = []
    for method, solver_cls in (("ista", ISTASolver), ("fista", FISTASolver)):
        for multiplier in multipliers:
            solver = solver_cls(
                A,
                b,
                lam,
                step_size=float(multiplier) / lipschitz,
                max_iter=max_iter,
                kkt_tol=kkt_tol,
            )
            with np.errstate(over="ignore", invalid="ignore"):
                result = solver.solve()
            rows.append(
                _safe_result_row(
                    problem=problem,
                    method=method,
                    parameter="step_multiplier",
                    value=multiplier,
                    result=result,
                    A=A,
                    b=b,
                    lam=lam,
                )
            )
    return rows


def admm_rho_sweep(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    problem: str = "synthetic",
    rho_values: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
    max_iter: int = 20_000,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> list[SensitivityRow]:
    """Run ADMM with explicit values of the penalty parameter ``rho``."""
    if any(rho <= 0 for rho in rho_values):
        raise ValueError("rho values must be positive")

    rows: list[SensitivityRow] = []
    for rho in rho_values:
        solver = ADMMSolver(
            A,
            b,
            lam,
            rho=float(rho),
            max_iter=max_iter,
            kkt_tol=kkt_tol,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            result = solver.solve()
        rows.append(
            _safe_result_row(
                problem=problem,
                method="admm",
                parameter="rho",
                value=rho,
                result=result,
                A=A,
                b=b,
                lam=lam,
            )
        )
    return rows


def adaptive_admm_sweep(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
    *,
    problem: str = "synthetic",
    rho: float | None = None,
    max_iter: int = 20_000,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> list[SensitivityRow]:
    """Run ADMM with safeguarded residual-balancing rho updates."""
    solver = ADMMSolver(
        A,
        b,
        lam,
        rho=rho,
        max_iter=max_iter,
        kkt_tol=kkt_tol,
        adaptive_rho=True,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        result = solver.solve()
    return [
        _safe_result_row(
            problem=problem,
            method="admm-adaptive",
            parameter="rho_final",
            value=solver.rho,
            result=result,
            A=A,
            b=b,
            lam=lam,
        )
    ]
