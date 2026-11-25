"""Numerical helpers shared by the solver implementations."""

from __future__ import annotations

from typing import overload

import numpy as np

from ..typing import ArrayLike, FloatArray


@overload
def soft_threshold(z: float, tau: float) -> float: ...


@overload
def soft_threshold(z: ArrayLike, tau: float) -> FloatArray: ...


def soft_threshold(z: ArrayLike | float, tau: float) -> FloatArray | float:
    """Element-wise soft thresholding ``sign(z) * max(|z| - tau, 0)``.

    A scalar input returns a Python ``float``; an array-like input returns a
    ``float64`` array.
    """
    if tau < 0:
        raise ValueError("tau must be non-negative")

    z_arr: FloatArray = np.asarray(z, dtype=np.float64)
    result = np.sign(z_arr) * np.maximum(np.abs(z_arr) - tau, 0.0)
    if z_arr.ndim == 0:
        return float(result)
    return result


def soft_threshold_scalar(z: float, tau: float) -> float:
    """Scalar version of :func:`soft_threshold`."""
    if tau < 0:
        raise ValueError("tau must be non-negative")
    return float(np.sign(z) * max(abs(z) - tau, 0.0))


def spectral_lipschitz(A: ArrayLike) -> float:
    """Return ``||A||_2^2``, the Lipschitz constant of the least-squares gradient."""
    A_arr: FloatArray = np.asarray(A, dtype=np.float64)
    if A_arr.ndim != 2:
        raise ValueError("A must be a two-dimensional matrix")
    if A_arr.size == 0:
        return 0.0
    return float(np.linalg.norm(A_arr, 2) ** 2)


def resolve_step_size(A: ArrayLike, step_size: float | None) -> float:
    """Return a valid proximal-gradient step size.

    If ``step_size`` is not provided, use ``1 / ||A||_2^2``.  For a zero
    matrix the Lipschitz constant is zero, so a unit step is used instead.
    """
    if step_size is not None:
        alpha = float(step_size)
    else:
        lipschitz = spectral_lipschitz(A)
        alpha = 1.0 / lipschitz if lipschitz > 0 else 1.0
    if alpha <= 0:
        raise ValueError("step_size must be positive")
    return alpha
