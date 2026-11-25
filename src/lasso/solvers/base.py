"""Common abstractions shared by all Lasso solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

from ..typing import ArrayLike, FloatArray
from ..validation import check_problem

DEFAULT_KKT_TOL = 1e-6


@dataclass(frozen=True)
class SolverResult:
    """Uniform result returned by every Lasso solver."""

    x: FloatArray
    objective_history: FloatArray
    n_iter: int
    converged: bool
    runtime: float
    kkt_residual: float | None = None
    name: str = field(default="")


class LassoSolver(ABC):
    """Abstract interface for a solver bound to one Lasso instance.

    The data matrix ``A``, response ``b`` and regularization parameter
    ``lam`` are fixed when the solver is constructed.  Calling ``solve``
    therefore only needs an optional initial point.
    """

    name: ClassVar[str] = "lasso"

    def __init__(self, A: ArrayLike, b: ArrayLike, lam: float) -> None:
        self.A: FloatArray
        self.b: FloatArray
        self.lam: float
        self.A, self.b, self.lam = check_problem(A, b, lam)

    @abstractmethod
    def solve(self, *, x0: ArrayLike | None = None) -> SolverResult:
        """Solve the stored Lasso problem and return a :class:`SolverResult`."""
        raise NotImplementedError
