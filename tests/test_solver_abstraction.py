import numpy as np
import pytest

from lasso.data import make_synthetic
from lasso.solvers import (
    ADMMSolver,
    CVXPYSolver,
    CoordinateDescentSolver,
    FISTASolver,
    ISTASolver,
    LassoSolver,
    SklearnLassoSolver,
    SolverResult,
    default_solvers,
)


def test_lasso_solver_is_abstract():
    data = make_synthetic(n=20, p=5, s=2, seed=0)
    with pytest.raises(TypeError):
        LassoSolver(data.A, data.b, 0.1)


def test_default_solver_set():
    data = make_synthetic(n=40, p=12, s=4, sigma=0.05, seed=3)
    lam = 0.1 * np.max(np.abs(data.A.T @ data.b))
    solvers = default_solvers(data.A, data.b, lam)
    assert [solver.name for solver in solvers] == ["cd", "ista", "fista", "cvxpy"]
    assert all(isinstance(solver, LassoSolver) for solver in solvers)
    assert isinstance(solvers[0], CoordinateDescentSolver)
    assert isinstance(solvers[1], ISTASolver)
    assert isinstance(solvers[2], FISTASolver)
    assert isinstance(solvers[3], CVXPYSolver)


@pytest.mark.parametrize(
    "solver_cls",
    [CoordinateDescentSolver, ISTASolver, FISTASolver, CVXPYSolver, SklearnLassoSolver, ADMMSolver],
)
def test_solver_implements_uniform_interface(solver_cls):
    data = make_synthetic(n=40, p=12, s=4, sigma=0.05, seed=3)
    lam = 0.1 * np.max(np.abs(data.A.T @ data.b))
    solver = solver_cls(data.A, data.b, lam)

    np.testing.assert_allclose(solver.A, data.A)
    np.testing.assert_allclose(solver.b, data.b)
    assert solver.lam == pytest.approx(lam)

    result = solver.solve(x0=np.zeros(12))

    assert isinstance(result, SolverResult)
    assert result.x.shape == (12,)
    assert result.objective_history.size >= 1
    assert result.n_iter >= 0
    assert result.runtime >= 0.0
    assert result.kkt_residual is not None
    assert result.kkt_residual <= solver.kkt_tol
    assert result.name == solver.name


@pytest.mark.parametrize(
    "solver_cls",
    [CoordinateDescentSolver, ISTASolver, FISTASolver, CVXPYSolver, SklearnLassoSolver, ADMMSolver],
)
def test_solver_instance_can_be_reused(solver_cls):
    data = make_synthetic(n=30, p=8, s=3, seed=5)
    lam = 0.1 * np.max(np.abs(data.A.T @ data.b))
    solver = solver_cls(data.A, data.b, lam)

    first = solver.solve()
    second = solver.solve(x0=first.x)

    np.testing.assert_allclose(first.x, second.x, atol=1e-6)
    assert second.objective_history.size >= 1
