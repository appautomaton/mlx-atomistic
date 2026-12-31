"""Conservative fractional bins and bounded image panels for Metal cell pairs."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from mlx_atomistic._nearest_image import IMAGE_OFFSETS
from mlx_atomistic.core import Cell, _matmul_3x3


def _fractional_grid(cell: Cell, radius: float, n: int, extent: float) -> np.ndarray:
    """Choose bin widths so every accepted pair lies in touching periodic bins."""

    if cell._image_matrix is None:
        raise ValueError("cell is too skewed for float32 minimum images")
    matrix = np.asarray(cell._image_matrix, dtype=np.float64)
    inverse = np.asarray(cell._image_inverse, dtype=np.float64)
    if not np.isfinite(inverse).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError("a finite triclinic inverse and positive finite radius are required")

    # Use the same compact basis and rounded inverse as Cell.minimum_image.
    # Projecting a displacement of length R onto column j gives at most
    # R ||inverse[:, j]||. An integer translation k adds k (matrix inverse - I)
    # modulo 1. Bound k by the largest possible projected difference plus
    # the rounding and one extra image in the nearest-image search.
    column_sum = np.abs(inverse).sum(axis=0)
    translations = 2.01 * extent * column_sum + 2
    drift = translations @ np.abs(matrix @ inverse - np.eye(3))
    # Allow for rounded differences, three-term products, wrapping and bin
    # scaling on both atoms. Large unwrapped coordinates coarsen the grid.
    magnitude = (2 * extent + translations @ np.abs(matrix)) @ np.abs(inverse)
    pad = 16 * np.finfo(np.float32).eps * (1 + magnitude)
    reach = radius * np.linalg.norm(inverse, axis=0) + drift + pad
    if not np.isfinite(reach).all() or np.any(reach <= 0):
        raise ValueError("invalid fractional search radius")
    # Bound the task table even for a dilute slab or a very long vacuum axis.
    counts = np.clip(np.floor(1.0 / reach), 1, max(n, 1)).astype(np.int32)
    while math.prod(map(int, counts)) > max(n, 1):
        axis = int(counts.argmax())
        counts[axis] //= 2
    return counts


def _fractional_bins(positions: mx.array, cell: Cell, counts: mx.array) -> mx.array:
    fractional = _matmul_3x3(positions, cell._image_inverse)
    if not mx.all(mx.isfinite(fractional)).item():
        raise ValueError("fractional coordinates must be finite")
    wrapped = fractional - mx.floor(fractional)
    return mx.clip(mx.floor(wrapped * counts).astype(mx.int32), 0, counts - 1)


def _panel_size(image_limit: int) -> int:
    return max(1, image_limit // len(IMAGE_OFFSETS))


def _skew_scratch_bytes(candidates: int, image_limit: int) -> int:
    """Count two indices, masks, scans, scatter and a single live image panel."""

    panel = min(candidates, _panel_size(image_limit))
    return 32 * candidates + 4 * (48 + 10 * len(IMAGE_OFFSETS)) * panel


def _skew_cutoff_mask(
    positions: mx.array, cell: Cell, left: mx.array, right: mx.array,
    radius: float, image_limit: int,
) -> mx.array:
    """Filter the canonical i < j orientation with the force path's image rule."""

    size = _panel_size(image_limit)
    panels = []
    for start in range(0, left.size, size):
        i, j = left[start:start + size], right[start:start + size]
        delta = positions[mx.minimum(i, j)] - positions[mx.maximum(i, j)]
        image = cell.minimum_image(delta)
        mask = mx.sum(image * image, axis=1) < radius * radius
        # Finish each image search before the next one creates its candidates.
        mx.eval(mask)
        panels.append(mask)
        del delta, image
    return panels[0] if len(panels) == 1 else mx.concatenate(panels)
