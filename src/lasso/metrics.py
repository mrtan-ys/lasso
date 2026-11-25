"""Evaluation metrics for Lasso solutions."""

from __future__ import annotations

from typing import TypedDict

import numpy as np

from .typing import ArrayLike, FloatArray
from .validation import check_problem


class SupportMetrics(TypedDict):
    """Precision/recall/F1 and support-size counts."""

    precision: float
    recall: float
    f1: float
    n_estimated: int
    n_true: int


def lasso_objective(
    A: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
    lam: float,
) -> float:
    """Return ``0.5 * ||Ax - b||_2^2 + lam * ||x||_1``."""
    A_arr, b_arr, lam = check_problem(A, b, lam)
    x_arr: FloatArray = np.asarray(x, dtype=np.float64).reshape(-1)
    if x_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(f"x must have length {A_arr.shape[1]}, got {x_arr.shape[0]}")

    residual = A_arr @ x_arr - b_arr
    return float(0.5 * np.dot(residual, residual) + lam * np.abs(x_arr).sum())


def kkt_residual(
    A: ArrayLike,
    b: ArrayLike,
    x: ArrayLike,
    lam: float,
    active_tol: float = 1e-10,
) -> float:
    """Return the maximum violation of the Lasso KKT conditions.

    For an optimal solution the value is zero (up to numerical error).  The
    residual is useful as a scale-aware stopping criterion.
    """
    A_arr, b_arr, lam = check_problem(A, b, lam)
    x_arr: FloatArray = np.asarray(x, dtype=np.float64).reshape(-1)
    if x_arr.shape[0] != A_arr.shape[1]:
        raise ValueError(f"x must have length {A_arr.shape[1]}, got {x_arr.shape[0]}")
    if active_tol < 0:
        raise ValueError("active_tol must be non-negative")

    gradient = A_arr.T @ (b_arr - A_arr @ x_arr)
    violations = np.empty_like(gradient)

    active = np.abs(x_arr) > active_tol
    violations[active] = np.abs(gradient[active] - lam * np.sign(x_arr[active]))
    violations[~active] = np.maximum(np.abs(gradient[~active]) - lam, 0.0)

    return float(violations.max()) if violations.size else 0.0


def relative_error(x: ArrayLike, x_true: ArrayLike) -> float:
    """Return ``||x - x_true||_2 / max(||x_true||_2, eps)``."""
    x_arr: FloatArray = np.asarray(x, dtype=np.float64).reshape(-1)
    true_arr: FloatArray = np.asarray(x_true, dtype=np.float64).reshape(-1)
    if x_arr.shape != true_arr.shape:
        raise ValueError("x and x_true must have the same shape")

    denominator = max(float(np.linalg.norm(true_arr)), np.finfo(np.float64).eps)
    return float(np.linalg.norm(x_arr - true_arr) / denominator)


def support_metrics(
    x: ArrayLike,
    x_true: ArrayLike,
    tol: float = 1e-8,
) -> SupportMetrics:
    """Return precision, recall and F1 of the estimated support."""
    x_arr: FloatArray = np.asarray(x, dtype=np.float64).reshape(-1)
    true_arr: FloatArray = np.asarray(x_true, dtype=np.float64).reshape(-1)
    if x_arr.shape != true_arr.shape:
        raise ValueError("x and x_true must have the same shape")
    if tol < 0:
        raise ValueError("tol must be non-negative")

    estimated = np.abs(x_arr) > tol
    truth = np.abs(true_arr) > tol

    true_positive = int(np.sum(estimated & truth))
    n_estimated = int(estimated.sum())
    n_true = int(truth.sum())
    precision = true_positive / max(n_estimated, 1)
    recall = true_positive / max(n_true, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, np.finfo(np.float64).eps)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "n_estimated": n_estimated,
        "n_true": n_true,
    }
