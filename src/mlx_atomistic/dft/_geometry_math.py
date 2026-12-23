"""Pure geometry-optimization vector mathematics shared by DFT workflows."""

from __future__ import annotations

import numpy as np

from mlx_atomistic._lbfgs_math import (
    _lbfgs_direction,
    _search_direction,
    _valid_lbfgs_pair,
)


def _clip_direction(direction: np.ndarray, max_step: float) -> np.ndarray:
    clipped = np.array(direction, dtype=np.float64, copy=True)
    maximum = _max_vector_norm(clipped)
    if maximum > max_step:
        clipped *= max_step / maximum
    return clipped


def _max_vector_norm(values: np.ndarray) -> float:
    vectors = np.asarray(values, dtype=np.float64)
    if vectors.size == 0:
        return 0.0
    return float(np.max(np.linalg.norm(vectors.reshape((-1, 3)), axis=1)))


def _rms_components(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64) ** 2)))


__all__ = [
    "_clip_direction",
    "_lbfgs_direction",
    "_max_vector_norm",
    "_rms_components",
    "_search_direction",
    "_valid_lbfgs_pair",
]
