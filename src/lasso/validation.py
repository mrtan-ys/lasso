"""Small input-validation helpers shared by the Lasso modules."""

from __future__ import annotations

import numpy as np

from .typing import ArrayLike, FloatArray


def check_problem(
    A: ArrayLike,
    b: ArrayLike,
    lam: float,
) -> tuple[FloatArray, FloatArray, float]:
    """Validate a Lasso problem and return float64 arrays.

    Parameters
    ----------
    A:
        Data matrix of shape ``(n, p)``.
    b:
        Response vector of shape ``(n,)``.
    lam:
        Non-negative regularization parameter.

    Returns
    -------
    tuple
        ``(A, b, lam)`` with ``A`` and ``b`` stored as ``float64`` arrays.
        The inputs are not mutated.
    """
    A_arr: FloatArray = np.asarray(A, dtype=np.float64)
    b_arr: FloatArray = np.asarray(b, dtype=np.float64).reshape(-1)

    if A_arr.ndim != 2:
        raise ValueError("A must be a two-dimensional matrix")
    if b_arr.ndim != 1:
        raise ValueError("b must be a one-dimensional vector")
    if A_arr.shape[0] != b_arr.shape[0]:
        raise ValueError(
            f"incompatible shapes: A has {A_arr.shape[0]} rows, "
            f"b has {b_arr.shape[0]} entries"
        )
    if not np.isfinite(A_arr).all():
        raise ValueError("A contains NaN or infinite values")
    if not np.isfinite(b_arr).all():
        raise ValueError("b contains NaN or infinite values")
    if not np.isfinite(lam):
        raise ValueError("lam must be finite")
    if lam < 0:
        raise ValueError("lam must be non-negative")

    return A_arr, b_arr, float(lam)


def check_x0(x0: ArrayLike | None, p: int) -> FloatArray:
    """Return a validated initial point, defaulting to the zero vector."""
    if x0 is None:
        return np.zeros(p, dtype=np.float64)

    x: FloatArray = np.asarray(x0, dtype=np.float64).reshape(-1)
    if x.shape[0] != p:
        raise ValueError(f"x0 must have length {p}, got {x.shape[0]}")
    if not np.isfinite(x).all():
        raise ValueError("x0 contains NaN or infinite values")
    return x.copy()
