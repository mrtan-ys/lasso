import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest

from lasso.experiments import BenchmarkResult
from lasso.experiments.plots import (
    plot_convergence,
    plot_objective_vs_time,
    plot_regularization_path,
    plot_train_test_error,
)


def _result(method: str, objective: float, runtime: float) -> BenchmarkResult:
    return BenchmarkResult(
        method=method,
        lam=0.1,
        objective=objective,
        kkt_residual=1e-8,
        n_iter=10,
        runtime=runtime,
        converged=True,
        n_nonzero=3,
    )


def test_plot_convergence_saves_file(tmp_path):
    histories = {"cd": np.array([10.0, 5.0, 3.0]), "ista": np.array([10.0, 7.0, 4.0])}
    path = tmp_path / "convergence.png"
    fig = plot_convergence(histories, save_path=path)
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)


def test_plot_convergence_plots_gap_by_default(tmp_path):
    path = tmp_path / "convergence_gap.png"
    fig = plot_convergence(
        {"cd": np.array([10.0, 5.0, 3.0]), "ista": np.array([10.0, 7.0, 4.0])},
        save_path=path,
    )
    assert path.exists() and path.stat().st_size > 0
    assert "F(x^k)-F^" in fig.axes[0].get_ylabel()
    plt.close(fig)


def test_plot_convergence_uses_reference_line_for_single_point(tmp_path):
    path = tmp_path / "convergence_single.png"
    fig = plot_convergence({"cvxpy": np.array([3.0])}, gap=False, save_path=path)
    assert path.exists() and path.stat().st_size > 0
    assert any(line.get_linestyle() == "--" for line in fig.axes[0].lines)
    plt.close(fig)


def test_plot_objective_vs_time_saves_file(tmp_path):
    results = [_result("cd", 3.0, 0.01), _result("ista", 3.1, 0.02)]
    path = tmp_path / "time.png"
    fig = plot_objective_vs_time(results, save_path=path)
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)


def test_plot_regularization_path_saves_file(tmp_path):
    lams = np.array([1.0, 0.5, 0.1])
    coefficients = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, -0.2]])
    path = tmp_path / "path.png"
    fig = plot_regularization_path(lams, coefficients, save_path=path)
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)


def test_plot_train_test_error_saves_file(tmp_path):
    lams = np.array([1.0, 0.5, 0.1])
    train = np.array([2.0, 1.5, 1.0])
    val = np.array([2.5, 1.8, 1.4])
    path = tmp_path / "cv.png"
    fig = plot_train_test_error(
        lams, train, val, val_std=np.array([0.1, 0.1, 0.1]), best_lam=0.5, save_path=path
    )
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)


def test_plot_regularization_path_rejects_nonpositive_lambda():
    with pytest.raises(ValueError):
        plot_regularization_path([1.0, 0.0], np.zeros((2, 2)))
