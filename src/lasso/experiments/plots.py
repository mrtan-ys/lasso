"""Plotting helpers for Lasso experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..typing import ArrayLike, FloatArray
from .benchmark import BenchmarkResult

DEFAULT_FIGSIZE = (4.2, 2.8)


def _axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.figure, ax
    return plt.subplots(figsize=figsize)


def _save(fig: Figure, save_path: str | PathLike[str] | None) -> None:
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")


def plot_convergence(
    histories: Mapping[str, ArrayLike],
    *,
    best_so_far: bool = True,
    gap: bool = True,
    reference: float | None = None,
    ax: Axes | None = None,
    save_path: str | PathLike[str] | None = None,
) -> Figure:
    """Plot objective histories or optimality gaps.

    With ``gap=True`` (the default), the vertical axis is
    ``F(x^k) - F^*`` on a logarithmic scale, where ``F^*`` is the best
    objective observed across all histories unless ``reference`` is supplied.
    Single-point histories, such as the CVXPY reference solution, are omitted
    from gap plots because they do not describe an iterative trajectory.
    """
    if not histories:
        raise ValueError("histories must not be empty")

    arrays = {
        label: np.asarray(history, dtype=np.float64).reshape(-1)
        for label, history in histories.items()
    }
    arrays = {label: values for label, values in arrays.items() if values.size > 0}
    if not arrays:
        raise ValueError("histories must contain at least one non-empty array")

    if gap and reference is None:
        reference = min(float(np.min(values)) for values in arrays.values())
    if gap and reference is None:  # pragma: no cover - defensive
        raise ValueError("could not determine a reference objective")

    fig, ax = _axes(ax, DEFAULT_FIGSIZE)
    plotted = 0
    for label, values in arrays.items():
        if best_so_far:
            values = np.minimum.accumulate(values)

        if gap:
            if values.size == 1:
                # A single final objective is a reference point, not a curve.
                continue
            assert reference is not None
            values = np.maximum(values - reference, np.finfo(np.float64).eps)

        iterations = np.arange(values.size)
        if values.size == 1:
            ax.axhline(
                float(values[0]),
                linestyle="--",
                linewidth=1.2,
                label=f"{label} (final)",
            )
        else:
            ax.plot(iterations, values, label=label)
        plotted += 1

    if plotted == 0:
        raise ValueError("no histories were plottable")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"$F(x^k)-F^\star$" if gap else "Objective")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_objective_vs_time(
    results: Sequence[BenchmarkResult],
    *,
    ax: Axes | None = None,
    save_path: str | PathLike[str] | None = None,
) -> Figure:
    """Scatter objective value against runtime for each solver."""
    fig, ax = _axes(ax, DEFAULT_FIGSIZE)
    for result in results:
        ax.scatter(result.runtime, result.objective, s=40, label=result.method)
        ax.annotate(
            result.method,
            (result.runtime, result.objective),
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("Runtime (s)")
    ax.set_ylabel("Objective")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_regularization_path(
    lams: ArrayLike,
    coefficients: ArrayLike,
    *,
    ax: Axes | None = None,
    save_path: str | PathLike[str] | None = None,
) -> Figure:
    """Plot coefficient values against ``log10(lambda)``."""
    lams_arr: FloatArray = np.asarray(lams, dtype=np.float64).reshape(-1)
    coef_arr: FloatArray = np.asarray(coefficients, dtype=np.float64)
    if np.any(lams_arr <= 0):
        raise ValueError("lams must be strictly positive for a logarithmic plot")
    if coef_arr.ndim != 2 or coef_arr.shape[0] != lams_arr.size:
        raise ValueError("coefficients must have shape (len(lams), n_features)")

    fig, ax = _axes(ax, DEFAULT_FIGSIZE)
    ax.plot(np.log10(lams_arr), coef_arr, alpha=0.45)
    ax.invert_xaxis()
    ax.set_xlabel(r"$\log_{10}\lambda$")
    ax.set_ylabel("Coefficient value")
    ax.axhline(0.0, color="black", linewidth=0.8)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_train_test_error(
    lams: ArrayLike,
    train_mse: ArrayLike,
    val_mse: ArrayLike,
    *,
    val_std: ArrayLike | None = None,
    best_lam: float | None = None,
    ax: Axes | None = None,
    save_path: str | PathLike[str] | None = None,
) -> Figure:
    """Plot training and validation MSE against ``log10(lambda)``."""
    lams_arr: FloatArray = np.asarray(lams, dtype=np.float64).reshape(-1)
    train_arr: FloatArray = np.asarray(train_mse, dtype=np.float64).reshape(-1)
    val_arr: FloatArray = np.asarray(val_mse, dtype=np.float64).reshape(-1)
    if np.any(lams_arr <= 0):
        raise ValueError("lams must be strictly positive for a logarithmic plot")
    if not (train_arr.size == val_arr.size == lams_arr.size):
        raise ValueError("lams, train_mse and val_mse must have the same length")

    fig, ax = _axes(ax, DEFAULT_FIGSIZE)
    x = np.log10(lams_arr)
    ax.plot(x, train_arr, label="train MSE")
    ax.plot(x, val_arr, label="validation MSE")
    if val_std is not None:
        std_arr: FloatArray = np.asarray(val_std, dtype=np.float64).reshape(-1)
        if std_arr.size != lams_arr.size:
            raise ValueError("val_std must have the same length as lams")
        ax.fill_between(x, val_arr - std_arr, val_arr + std_arr, alpha=0.2)
    if best_lam is not None:
        ax.axvline(np.log10(best_lam), color="black", linestyle="--", linewidth=1.0)
    ax.invert_xaxis()
    ax.set_xlabel(r"$\log_{10}\lambda$")
    ax.set_ylabel("Mean squared error")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    _save(fig, save_path)
    return fig
