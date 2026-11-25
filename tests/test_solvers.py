import numpy as np
import pytest

from lasso.data import make_synthetic
from lasso.metrics import kkt_residual, lasso_objective
from lasso.solvers import (
    admm,
    coordinate_descent,
    cvxpy_solve,
    fista,
    ista,
    soft_threshold,
    spectral_lipschitz,
)


@pytest.fixture()
def problem():
    data = make_synthetic(n=60, p=30, s=5, sigma=0.1, seed=11)
    lam = 0.1 * np.max(np.abs(data.A.T @ data.b))
    return data, lam


def test_soft_threshold():
    z = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    np.testing.assert_allclose(soft_threshold(z, 1.0), [-2.0, 0.0, 0.0, 0.0, 2.0])


def test_soft_threshold_scalar_returns_float():
    value = soft_threshold(3.0, 1.0)
    assert isinstance(value, float)
    assert value == pytest.approx(2.0)


def test_soft_threshold_rejects_negative_tau():
    with pytest.raises(ValueError):
        soft_threshold(np.array([1.0]), -0.1)


def test_spectral_lipschitz_for_diagonal_matrix():
    A = np.diag([3.0, 4.0])
    assert spectral_lipschitz(A) == pytest.approx(16.0)


@pytest.mark.parametrize(
    "solver",
    [coordinate_descent, ista, fista, admm],
)
def test_solvers_match_cvxpy_reference(problem, solver):
    data, lam = problem
    reference = cvxpy_solve(data.A, data.b, lam)

    kwargs = {"max_sweeps": 5000} if solver is coordinate_descent else {"max_iter": 50_000}
    result = solver(data.A, data.b, lam, kkt_tol=1e-9, **kwargs)

    assert result.converged
    assert result.n_iter > 0
    assert result.runtime >= 0.0
    assert result.objective_history.size >= 1
    assert lasso_objective(data.A, data.b, result.x, lam) == pytest.approx(
        lasso_objective(data.A, data.b, reference.x, lam), rel=1e-6, abs=1e-8
    )
    assert result.kkt_residual is not None
    assert result.kkt_residual <= 1e-8
    assert kkt_residual(data.A, data.b, result.x, lam) < 1e-5
    np.testing.assert_allclose(result.x, reference.x, atol=1e-4)


def test_ista_objective_is_non_increasing(problem):
    data, lam = problem
    result = ista(data.A, data.b, lam, max_iter=2000, kkt_tol=1e-10)
    assert np.all(np.diff(result.objective_history) <= 1e-9)


def test_fista_reaches_lower_objective_than_start(problem):
    data, lam = problem
    result = fista(data.A, data.b, lam, max_iter=5000, kkt_tol=1e-10)
    assert result.objective_history[-1] <= result.objective_history[0]


@pytest.mark.parametrize("solver", [coordinate_descent, ista, fista])
def test_lambda_above_lambda_max_gives_zero(problem, solver):
    data, _ = problem
    lam_max = np.max(np.abs(data.A.T @ data.b))
    kwargs = {"max_sweeps": 100} if solver is coordinate_descent else {"max_iter": 1000}
    result = solver(data.A, data.b, 1.01 * lam_max, kkt_tol=1e-10, **kwargs)
    np.testing.assert_allclose(result.x, 0.0, atol=1e-10)


def test_solvers_validate_inputs(problem):
    data, lam = problem
    with pytest.raises(ValueError):
        coordinate_descent(data.A, data.b, -lam)
    with pytest.raises(ValueError):
        ista(data.A, data.b, lam, max_iter=0)
    with pytest.raises(ValueError):
        fista(data.A, data.b, lam, x0=np.zeros(3))
    with pytest.raises(ValueError):
        coordinate_descent(data.A, data.b, lam, max_sweeps=0)
    with pytest.raises(ValueError):
        ista(data.A, data.b, lam, kkt_tol=0.0)


def test_adaptive_admm_matches_cvxpy_reference(problem):
    data, lam = problem
    reference = cvxpy_solve(data.A, data.b, lam)
    result = admm(
        data.A,
        data.b,
        lam,
        adaptive_rho=True,
        max_iter=50_000,
        kkt_tol=1e-9,
    )
    assert result.converged
    assert result.kkt_residual is not None
    assert result.kkt_residual <= 1e-8
    np.testing.assert_allclose(result.x, reference.x, atol=1e-4)
