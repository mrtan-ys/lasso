import numpy as np
import pytest

from lasso.data import make_synthetic
from lasso.experiments import (
    benchmark_solvers,
    cross_validate_lasso,
    lambda_grid,
    lambda_max,
    make_solver,
    regularization_path,
    run_synthetic_experiment,
)
from lasso.experiments.estimators import evaluate_estimator, fit_elastic_net
from lasso.experiments.sensitivity import admm_rho_sweep, step_size_sweep
from lasso.solvers import CoordinateDescentSolver, ISTASolver


def test_lambda_max_and_grid():
    data = make_synthetic(n=80, p=30, s=5, seed=2)
    lam_max = lambda_max(data.A, data.b)
    assert lam_max == pytest.approx(float(np.max(np.abs(data.A.T @ data.b))))

    lams = lambda_grid(data.A, data.b, n_lambdas=12, ratio=1e-3)
    assert lams.shape == (12,)
    assert np.all(np.diff(lams) < 0)
    assert lams[0] == pytest.approx(lam_max)
    assert lams[-1] == pytest.approx(1e-3 * lam_max)


def test_make_solver_rejects_unknown_method():
    data = make_synthetic(n=20, p=5, s=2, seed=0)
    with pytest.raises(ValueError):
        make_solver("not-a-method", data.A, data.b, 0.1)


def test_benchmark_solvers_collects_diagnostics():
    data = make_synthetic(n=60, p=20, s=4, sigma=0.05, seed=4)
    lam = 0.1 * lambda_max(data.A, data.b)
    solvers = [
        CoordinateDescentSolver(data.A, data.b, lam, kkt_tol=1e-8),
        ISTASolver(data.A, data.b, lam, kkt_tol=1e-8),
    ]

    results = benchmark_solvers(
        data.A, data.b, lam, solvers=solvers, x_true=data.x_true, repeats=2
    )

    assert len(results) == 2
    for result in results:
        assert result.method in {"cd", "ista"}
        assert result.objective > 0
        assert result.kkt_residual <= 1e-8
        assert result.n_iter > 0
        assert result.runtime >= 0
        assert result.n_nonzero >= 0
        assert result.relative_error is not None
        assert result.support_f1 is not None


def test_regularization_path_shapes_and_diagnostics():
    data = make_synthetic(n=70, p=25, s=4, sigma=0.05, seed=5)
    lams = lambda_grid(data.A, data.b, n_lambdas=6, ratio=0.05)
    path = regularization_path(data.A, data.b, lams, method="cd", kkt_tol=1e-8)

    assert path.coefficients.shape == (6, 25)
    assert path.objectives.shape == (6,)
    assert path.kkt_residuals.shape == (6,)
    assert path.n_nonzero.shape == (6,)
    assert path.runtimes.shape == (6,)
    assert len(path.converged) == 6
    assert np.all(path.kkt_residuals <= 1e-8)


def test_cross_validation_is_reproducible():
    data = make_synthetic(n=60, p=12, s=3, sigma=0.05, seed=6)
    lams = lambda_grid(data.A, data.b, n_lambdas=5, ratio=0.05)

    first = cross_validate_lasso(data.A, data.b, lams, method="cd", k=3, seed=7)
    second = cross_validate_lasso(data.A, data.b, lams, method="cd", k=3, seed=7)

    np.testing.assert_allclose(first.mean_train_mse, second.mean_train_mse)
    np.testing.assert_allclose(first.mean_val_mse, second.mean_val_mse)
    assert first.best_index == second.best_index
    assert first.best_lam == pytest.approx(second.best_lam)
    assert 0 <= first.best_index < len(first.lams)


def test_run_synthetic_experiment_smoke():
    data, results = run_synthetic_experiment(
        n=50, p=15, s=3, seed=8, repeats=1
    )
    assert data.A.shape == (50, 15)
    assert [result.method for result in results] == ["cd", "ista", "fista", "cvxpy"]


def test_step_size_and_admm_rho_sweeps_smoke():
    data = make_synthetic(n=40, p=12, s=3, sigma=0.05, seed=9)
    lam = 0.1 * lambda_max(data.A, data.b)

    step_rows = step_size_sweep(
        data.A, data.b, lam, multipliers=(1.0,), max_iter=2_000
    )
    assert len(step_rows) == 2
    assert all(row.converged for row in step_rows)
    assert all(row.kkt_residual <= 1e-6 for row in step_rows)

    rho_rows = admm_rho_sweep(
        data.A, data.b, lam, rho_values=(1.0,), max_iter=5_000
    )
    assert len(rho_rows) == 1
    assert rho_rows[0].converged
    assert rho_rows[0].kkt_residual <= 1e-6


def test_elastic_net_fit_and_evaluation():
    data = make_synthetic(n=60, p=20, s=4, sigma=0.05, seed=10)
    A_train, A_test, b_train, b_test = (
        data.A[:45],
        data.A[45:],
        data.b[:45],
        data.b[45:],
    )
    lam = 0.1 * lambda_max(A_train, b_train)
    coef = fit_elastic_net(A_train, b_train, lam, l1_ratio=0.9)
    assert coef.shape == (20,)

    row = evaluate_estimator(
        coef,
        A_test,
        b_test,
        data.x_true,
        l1_ratio=0.9,
        lambda_ratio=0.1,
    )
    assert row.test_mse >= 0
    assert 0 <= row.support_f1 <= 1
    assert row.n_nonzero >= 0
