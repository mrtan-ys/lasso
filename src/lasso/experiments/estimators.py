"""Fixed-lambda comparisons between Lasso and elastic net."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import warnings

import numpy as np

from ..metrics import relative_error, support_metrics
from ..typing import ArrayLike, FloatArray


@dataclass(frozen=True)
class EstimatorRow:
    """An elastic-net fit at a fixed Lasso-equivalent lambda."""

    l1_ratio: float
    lambda_ratio: float
    test_mse: float
    relative_error: float
    support_precision: float
    support_recall: float
    support_f1: float
    n_nonzero: int

    def to_dict(self) -> dict[str, object]:
        """Return a plain dictionary suitable for CSV export."""
        return asdict(self)


def fit_elastic_net(
    A_train: ArrayLike,
    b_train: ArrayLike,
    lam: float,
    *,
    l1_ratio: float,
    max_iter: int = 50_000,
    tol: float = 1e-10,
) -> FloatArray:
    """Fit elastic net with the lasso part matched to ``lam``.

    scikit-learn minimizes
    ``1/(2n) ||Ax-b||^2 + alpha*l1_ratio*||x||_1
    + alpha*(1-l1_ratio)/2 ||x||^2``.  Setting
    ``alpha = lam / (n*l1_ratio)`` gives an l1 penalty equal to ``lam``.
    """
    if lam < 0:
        raise ValueError("lam must be non-negative")
    if not 0 < l1_ratio <= 1:
        raise ValueError("l1_ratio must be in (0, 1]")

    try:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import ElasticNet
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("scikit-learn is required for estimator comparisons") from exc

    A_arr: FloatArray = np.asarray(A_train, dtype=np.float64)
    b_arr: FloatArray = np.asarray(b_train, dtype=np.float64).reshape(-1)
    model = ElasticNet(
        alpha=float(lam) / (A_arr.shape[0] * l1_ratio),
        l1_ratio=l1_ratio,
        fit_intercept=False,
        max_iter=max_iter,
        tol=tol,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(A_arr, b_arr)
    return np.asarray(model.coef_, dtype=np.float64).reshape(-1)


def evaluate_estimator(
    coef: ArrayLike,
    A_test: ArrayLike,
    b_test: ArrayLike,
    x_true: ArrayLike,
    *,
    l1_ratio: float,
    lambda_ratio: float,
) -> EstimatorRow:
    """Evaluate a fitted coefficient vector on a held-out test set."""
    A_test_arr: FloatArray = np.asarray(A_test, dtype=np.float64)
    b_test_arr: FloatArray = np.asarray(b_test, dtype=np.float64).reshape(-1)
    coef_arr: FloatArray = np.asarray(coef, dtype=np.float64).reshape(-1)
    residual = A_test_arr @ coef_arr - b_test_arr
    test_mse = float(np.mean(residual**2))
    support = support_metrics(coef_arr, x_true)

    return EstimatorRow(
        l1_ratio=float(l1_ratio),
        lambda_ratio=float(lambda_ratio),
        test_mse=test_mse,
        relative_error=relative_error(coef_arr, x_true),
        support_precision=support["precision"],
        support_recall=support["recall"],
        support_f1=support["f1"],
        n_nonzero=support["n_estimated"],
    )
