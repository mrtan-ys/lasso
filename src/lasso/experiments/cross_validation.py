"""K-fold cross-validation for Lasso regularization parameters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..typing import ArrayLike, FloatArray
from ..validation import check_problem
from ..data import standardize_train_test
from ..solvers import DEFAULT_KKT_TOL
from .common import MethodName, check_lambdas, make_solver


@dataclass(frozen=True)
class CrossValidationResult:
    """K-fold cross-validation results for a lambda grid."""

    lams: FloatArray
    mean_train_mse: FloatArray
    mean_val_mse: FloatArray
    std_val_mse: FloatArray
    best_index: int
    best_lam: float


def cross_validate_lasso(
    A: ArrayLike,
    b: ArrayLike,
    lams: ArrayLike,
    *,
    method: MethodName | str = "cd",
    k: int = 5,
    seed: int = 0,
    kkt_tol: float = DEFAULT_KKT_TOL,
) -> CrossValidationResult:
    """K-fold cross-validation for a Lasso lambda grid.

    Features are standardized using training-fold statistics only, so the
    validation fold does not leak into preprocessing.
    """
    A_arr, b_arr, _ = check_problem(A, b, 0.0)
    lams_arr = check_lambdas(lams)

    n = A_arr.shape[0]
    if k < 2:
        raise ValueError("k must be at least 2")
    if k > n:
        raise ValueError("k must not exceed the number of observations")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    folds = np.array_split(indices, k)

    train_mse = np.empty((k, lams_arr.size), dtype=np.float64)
    val_mse = np.empty((k, lams_arr.size), dtype=np.float64)

    for fold_index, val_idx in enumerate(folds):
        train_mask = np.ones(n, dtype=bool)
        train_mask[val_idx] = False
        train_idx = np.flatnonzero(train_mask)

        A_train, A_val, b_train, b_val = standardize_train_test(
            A_arr[train_idx],
            A_arr[val_idx],
            b_arr[train_idx],
            b_arr[val_idx],
        )

        for lam_index, lam in enumerate(lams_arr):
            solver = make_solver(method, A_train, b_train, float(lam), kkt_tol=kkt_tol)
            result = solver.solve()
            train_residual = A_train @ result.x - b_train
            val_residual = A_val @ result.x - b_val
            train_mse[fold_index, lam_index] = float(np.mean(train_residual**2))
            val_mse[fold_index, lam_index] = float(np.mean(val_residual**2))

    mean_val = val_mse.mean(axis=0)
    best_index = int(np.argmin(mean_val))
    return CrossValidationResult(
        lams=lams_arr,
        mean_train_mse=train_mse.mean(axis=0),
        mean_val_mse=mean_val,
        std_val_mse=val_mse.std(axis=0),
        best_index=best_index,
        best_lam=float(lams_arr[best_index]),
    )
