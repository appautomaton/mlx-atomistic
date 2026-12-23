"""Shared FP64 NumPy two-loop L-BFGS vector mathematics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _search_direction(
    gradient: np.ndarray,
    forces: np.ndarray,
    *,
    optimizer: str,
    s_history: Sequence[np.ndarray],
    y_history: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute a descent search direction with steepest-descent fallback."""
    gradient_arr = np.asarray(gradient, dtype=np.float64)
    forces_arr = np.asarray(forces, dtype=np.float64)
    if optimizer == "steepest_descent" or not s_history:
        return forces_arr.copy()
    direction = _lbfgs_direction(
        gradient_arr.reshape(-1),
        s_history,
        y_history,
    ).reshape(forces_arr.shape)
    if not np.isfinite(direction).all():
        return forces_arr.copy()
    if float(np.sum(direction * forces_arr)) <= 0.0:
        return forces_arr.copy()
    return direction


def _lbfgs_direction(
    gradient: np.ndarray,
    s_history: Sequence[np.ndarray],
    y_history: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute the two-loop L-BFGS search direction in float64."""
    q = np.array(gradient, dtype=np.float64, copy=True).reshape(-1)
    if not s_history:
        return -q
    alphas: list[float] = []
    rhos: list[float] = []
    for s_vector, y_vector in zip(
        reversed(s_history),
        reversed(y_history),
        strict=True,
    ):
        s_arr = np.asarray(s_vector, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(y_vector, dtype=np.float64).reshape(-1)
        curvature = float(np.dot(y_arr, s_arr))
        if not np.isfinite(curvature) or curvature <= 0.0:
            return -np.asarray(gradient, dtype=np.float64).reshape(-1)
        rho = 1.0 / curvature
        alpha = rho * float(np.dot(s_arr, q))
        q = q - alpha * y_arr
        alphas.append(alpha)
        rhos.append(rho)
    s_last = np.asarray(s_history[-1], dtype=np.float64).reshape(-1)
    y_last = np.asarray(y_history[-1], dtype=np.float64).reshape(-1)
    scale = float(np.dot(s_last, y_last) / max(float(np.dot(y_last, y_last)), 1e-20))
    result = scale * q
    for s_vector, y_vector, alpha, rho in zip(
        s_history,
        y_history,
        reversed(alphas),
        reversed(rhos),
        strict=True,
    ):
        s_arr = np.asarray(s_vector, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(y_vector, dtype=np.float64).reshape(-1)
        beta = rho * float(np.dot(y_arr, result))
        result = result + s_arr * (alpha - beta)
    return -result


def _valid_lbfgs_pair(
    s_vector: np.ndarray,
    y_vector: np.ndarray,
    *,
    min_curvature: float = 1e-12,
) -> bool:
    """Return whether a curvature pair satisfies finite positive curvature."""
    s_arr = np.asarray(s_vector, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y_vector, dtype=np.float64).reshape(-1)
    if not (np.isfinite(s_arr).all() and np.isfinite(y_arr).all()):
        return False
    curvature = float(np.dot(s_arr, y_arr))
    return bool(np.isfinite(curvature) and curvature > min_curvature)


__all__ = ["_lbfgs_direction", "_search_direction", "_valid_lbfgs_pair"]
