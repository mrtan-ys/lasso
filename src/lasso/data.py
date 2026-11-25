"""Synthetic data generation and simple train/test utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .typing import ArrayLike, FloatArray, IntArray


@dataclass(frozen=True)
class SyntheticData:
    """Container for a synthetic sparse-regression instance."""

    A: FloatArray
    b: FloatArray
    x_true: FloatArray
    support: IntArray


def make_synthetic(
    n: int = 200,
    p: int = 500,
    s: int = 20,
    sigma: float = 0.1,
    corr: float = 0.0,
    seed: int = 0,
) -> SyntheticData:
    """Generate a synthetic Lasso instance.

    The true coefficient vector has exactly ``s`` non-zero entries, drawn from a
    standard normal distribution and scaled by two.  When ``corr > 0``, the
    columns of ``A`` share a latent factor, which makes the problem harder and
    is useful for stress-testing coordinate descent.

    Parameters
    ----------
    n:
        Number of observations.
    p:
        Number of features.
    s:
        Number of non-zero entries in the true coefficient vector.
    sigma:
        Standard deviation of the additive Gaussian noise.
    corr:
        Correlation strength in ``[0, 1)``.  ``0`` gives independent columns.
    seed:
        Seed for ``numpy.random.default_rng``.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if p <= 0:
        raise ValueError("p must be positive")
    if not 0 <= s <= p:
        raise ValueError("s must satisfy 0 <= s <= p")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if not 0 <= corr < 1:
        raise ValueError("corr must satisfy 0 <= corr < 1")

    rng = np.random.default_rng(seed)

    A: FloatArray
    if corr > 0:
        latent = rng.standard_normal((n, 1))
        A = np.sqrt(corr) * latent + np.sqrt(1.0 - corr) * rng.standard_normal((n, p))
    else:
        A = rng.standard_normal((n, p))

    x_true: FloatArray = np.zeros(p, dtype=np.float64)
    support: IntArray = np.sort(rng.choice(p, size=s, replace=False)).astype(np.int64)
    if s > 0:
        x_true[support] = 2.0 * rng.standard_normal(s)

    b: FloatArray = A @ x_true + sigma * rng.standard_normal(n)
    return SyntheticData(A=A, b=b, x_true=x_true, support=support)


def split_train_test(
    A: ArrayLike,
    b: ArrayLike,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Split a data set into train/test subsets without shuffling labels."""
    A_arr: FloatArray = np.asarray(A, dtype=np.float64)
    b_arr: FloatArray = np.asarray(b, dtype=np.float64).reshape(-1)

    if A_arr.ndim != 2:
        raise ValueError("A must be a two-dimensional matrix")
    if A_arr.shape[0] != b_arr.shape[0]:
        raise ValueError("A and b must have the same number of rows")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1)")

    n = A_arr.shape[0]
    n_test = max(1, int(round(n * test_fraction)))
    if n_test >= n:
        raise ValueError("test_fraction leaves no training data")

    rng = np.random.default_rng(seed)
    indices: IntArray = rng.permutation(n).astype(np.int64)
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return A_arr[train_idx], A_arr[test_idx], b_arr[train_idx], b_arr[test_idx]


def standardize_train_test(
    A_train: ArrayLike,
    A_test: ArrayLike,
    b_train: ArrayLike,
    b_test: ArrayLike,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Standardize features using training statistics only.

    The response is centered by its training mean.  Per-column means and
    standard deviations are computed on ``A_train`` and then applied to both
    splits, avoiding test-set leakage.
    """
    A_train_arr: FloatArray = np.asarray(A_train, dtype=np.float64)
    A_test_arr: FloatArray = np.asarray(A_test, dtype=np.float64)
    b_train_arr: FloatArray = np.asarray(b_train, dtype=np.float64).reshape(-1)
    b_test_arr: FloatArray = np.asarray(b_test, dtype=np.float64).reshape(-1)

    if A_train_arr.ndim != 2 or A_test_arr.ndim != 2:
        raise ValueError("A_train and A_test must be two-dimensional")
    if A_train_arr.shape[1] != A_test_arr.shape[1]:
        raise ValueError("A_train and A_test must have the same number of columns")
    if A_train_arr.shape[0] != b_train_arr.shape[0]:
        raise ValueError("A_train and b_train must have the same number of rows")
    if A_test_arr.shape[0] != b_test_arr.shape[0]:
        raise ValueError("A_test and b_test must have the same number of rows")

    mu = A_train_arr.mean(axis=0)
    sd = A_train_arr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)

    A_train_std = (A_train_arr - mu) / sd
    A_test_std = (A_test_arr - mu) / sd

    b_mean = float(b_train_arr.mean())
    return A_train_std, A_test_std, b_train_arr - b_mean, b_test_arr - b_mean
