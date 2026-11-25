import numpy as np
import pytest

from lasso.metrics import (
    kkt_residual,
    lasso_objective,
    relative_error,
    support_metrics,
)
from lasso.solvers import soft_threshold


def test_lasso_objective_matches_manual_computation():
    A = np.array([[1.0, 0.0], [0.0, 2.0]])
    b = np.array([1.0, 4.0])
    x = np.array([0.5, 1.0])
    lam = 0.3

    residual = A @ x - b
    expected = 0.5 * np.dot(residual, residual) + lam * np.abs(x).sum()
    assert lasso_objective(A, b, x, lam) == pytest.approx(expected)


def test_kkt_residual_is_zero_at_coordinatewise_solution():
    A = np.eye(3)
    b = np.array([3.0, -2.0, 0.5])
    lam = 0.75
    x = soft_threshold(b, lam)

    assert kkt_residual(A, b, x, lam) == pytest.approx(0.0, abs=1e-12)


def test_kkt_residual_is_zero_for_zero_solution_above_lambda_max():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 5))
    b = rng.standard_normal(20)
    lam = 1.01 * np.max(np.abs(A.T @ b))

    assert kkt_residual(A, b, np.zeros(5), lam) == pytest.approx(0.0, abs=1e-12)


def test_support_metrics():
    x_true = np.array([1.0, 0.0, -2.0, 0.0, 3.0])
    x = np.array([1.0, 0.0, 0.0, 0.0, 2.0])
    metrics = support_metrics(x, x_true)

    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(2.0 / 3.0)
    assert metrics["f1"] == pytest.approx(0.8)
    assert isinstance(metrics["n_estimated"], int)
    assert isinstance(metrics["n_true"], int)


def test_relative_error():
    x_true = np.array([1.0, 0.0])
    assert relative_error(x_true, x_true) == pytest.approx(0.0)
    assert relative_error(np.zeros(2), x_true) == pytest.approx(1.0)


def test_metrics_validate_inputs():
    with pytest.raises(ValueError):
        lasso_objective(np.ones((2, 2)), np.ones(3), np.ones(2), 0.1)
    with pytest.raises(ValueError):
        lasso_objective(np.ones((2, 2)), np.ones(2), np.ones(3), 0.1)
    with pytest.raises(ValueError):
        lasso_objective(np.ones((2, 2)), np.ones(2), np.ones(2), -0.1)
    with pytest.raises(ValueError):
        support_metrics(np.ones(2), np.ones(3))
