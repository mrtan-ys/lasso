"""Small real-data loaders used by the experiment scripts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..typing import ArrayLike, FloatArray
from ..data import split_train_test, standardize_train_test


@dataclass(frozen=True)
class RegressionDataset:
    """A named regression data set with feature labels."""

    name: str
    A: FloatArray
    b: FloatArray
    feature_names: tuple[str, ...]


def _dataset_from_sklearn(name: str, bunch: object) -> RegressionDataset:
    data = getattr(bunch, "data")
    target = getattr(bunch, "target")
    feature_names = tuple(getattr(bunch, "feature_names", ()) or ())
    return RegressionDataset(
        name=name,
        A=np.asarray(data, dtype=np.float64),
        b=np.asarray(target, dtype=np.float64).reshape(-1),
        feature_names=feature_names,
    )


def load_diabetes() -> RegressionDataset:
    """Load the sklearn diabetes regression data set."""
    from sklearn.datasets import load_diabetes

    return _dataset_from_sklearn("diabetes", load_diabetes())


def load_california_housing() -> RegressionDataset:
    """Load the California housing data set (may download on first use)."""
    from sklearn.datasets import fetch_california_housing

    return _dataset_from_sklearn("california_housing", fetch_california_housing())


def load_dataset(name: str = "diabetes") -> RegressionDataset:
    """Load a supported regression data set by name."""
    normalized = name.lower()
    if normalized == "diabetes":
        return load_diabetes()
    if normalized in {"california", "california_housing"}:
        return load_california_housing()
    raise ValueError(f"unknown dataset {name!r}; expected diabetes or california_housing")


def prepare_train_test(
    A: ArrayLike,
    b: ArrayLike,
    *,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Split and standardize a data set using training statistics only."""
    A_train, A_test, b_train, b_test = split_train_test(
        A, b, test_fraction=test_fraction, seed=seed
    )
    return standardize_train_test(A_train, A_test, b_train, b_test)
