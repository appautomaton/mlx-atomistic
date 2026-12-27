"""Shortest periodic images of displacements in a three-dimensional cell.

Rounding fractional coordinates and trying the 27 surrounding cells finds the shortest image
only if the cell vectors are compact. The same crystal can be described by vectors with a long
tilt, and the shortest image then lies outside those 27 cells. This module replaces such
vectors by compact ones of the same lattice. Only the choice of the image uses them. A cell
whose own vectors are good enough is left as it is.

Compact means here that no vector gets shorter by adding or subtracting another one, so that
``|b_i . b_j|`` is at most half of ``|b_i|^2`` and of ``|b_j|^2``. The shortest image then has
no fractional coordinate above 3/2, for the following reason.

Take four lattice vectors ``u`` with sum zero that span the lattice, where no two enclose an
acute angle. Write a point as ``sum y_i u_i`` and let the origin be its nearest lattice point.
The point is no closer to the sum of any subset ``S`` of the ``u``, which gives
``sum p_ij (y_i - y_j - 1/2) <= 0`` over ``i`` in ``S`` and ``j`` outside, with
``p_ij = -u_i . u_j >= 0``. If two neighbors in the sorted list of the four ``y`` were more than
1/2 apart, the set above the gap would violate this. So any two ``y`` differ by at most 3/2.

Compact vectors always provide such a set. A change of sign of ``b_i`` only changes the sign of
its coordinate, so either no pair or every pair can be taken as acute. Without acute pairs the
set is ``b1``, ``b2``, ``b3`` and ``-(b1 + b2 + b3)``. With acute pairs, and ``b1 . b2`` the
smallest product, it is ``b1``, ``-b2``, ``b3 - b1`` and ``b2 - b3``. In both the coordinate
along each ``b_i`` is a difference of two ``y``.

Rounding leaves a remainder of at most 1/2, so the shortest image is at most one cell away
along each vector. A distance of two cells needs both limits at once, and then a closer cell
has an image of the same length.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# The unshifted image comes first, so it wins a tie.
IMAGE_OFFSETS = np.array(
    [(0, 0, 0)]
    + [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if (i, j, k) != (0, 0, 0)
    ],
    dtype=np.float64,
)
IMAGE_OFFSETS.setflags(write=False)

# Largest fractional coordinate of a shortest image for which 27 cells are enough.
_MAX_FRACTION = 1.5 - 1e-9
_MAX_STEPS = 1000
# Largest rounding error of the compact vectors, relative to the shortest of them.
_MAX_RELATIVE_ERROR = 1e-8

# The table of candidates takes 648 bytes per displacement, so 4096 of them take 2.7 MB.
_ROWS_PER_TABLE = 4096


def _is_clearly_compact(matrices: np.ndarray, inverses: np.ndarray) -> np.ndarray:
    """Return a cheap sufficient test for ``(..., 3, 3)`` cells."""

    # Half the diagonal of the box spanned by the orthogonalized vectors bounds the length of a
    # shortest image, and the cell heights turn a length into a fraction.
    longest_sq = 0.25 * np.sum(matrices * matrices, axis=(-2, -1))
    per_length_sq = np.max(np.sum(inverses * inverses, axis=-2), axis=-1)
    return longest_sq * per_length_sq <= _MAX_FRACTION**2


def compact_index(matrix: np.ndarray) -> np.ndarray | None:
    """Return integers ``U`` for which ``U @ matrix`` is compact.

    The result is ``None`` if 27 cells are enough with the vectors of ``matrix`` themselves.

    Raises:
        ValueError: If the vectors are so skewed that rounding hides the lattice.
    """

    if _is_clearly_compact(matrix, np.linalg.inv(matrix)):
        return None
    index = np.eye(3)
    for _ in range(_MAX_STEPS):
        vectors = index @ matrix
        products = vectors @ vectors.T
        lengths_sq = np.diag(products).copy()
        # A long tilt cancels in the product with the index and leaves its rounding error.
        size = np.max(np.abs(index) @ np.abs(matrix))
        error = np.finfo(np.float64).eps * size / np.sqrt(np.min(lengths_sq))
        if not error <= _MAX_RELATIVE_ERROR:
            break
        multiples = products / lengths_sq
        np.fill_diagonal(multiples, 0.0)
        i, j = np.unravel_index(np.argmax(np.abs(multiples)), (3, 3))
        if abs(multiples[i, j]) <= 0.5 + 1e-12 + 8.0 * error:
            # A shortest image x has |x . b| <= |b|^2 / 2 for each compact vector b.
            reach = 0.5 * lengths_sq @ np.abs(np.linalg.inv(matrix @ vectors.T))
            return None if np.max(reach) <= _MAX_FRACTION else index
        index[i] -= np.round(multiples[i, j]) * index[j]
    msg = "the cell vectors are too skewed to find the shortest periodic image in float64"
    raise ValueError(msg)


def compact_cells(
    matrices: np.ndarray, inverses: np.ndarray, is_orthorhombic: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the vectors and inverses to search in for each frame of a trajectory.

    Frames with orthorhombic or compact vectors keep theirs. Without other frames the input
    arrays are returned.
    """

    candidates = np.flatnonzero(~(is_orthorhombic | _is_clearly_compact(matrices, inverses)))
    compact, compact_inverses, previous = matrices, inverses, None
    for frame in candidates:
        # A cell that does not change is given once per frame.
        if previous is None or not np.array_equal(matrices[frame], matrices[previous]):
            index = compact_index(matrices[frame])
            basis = matrices[frame] if index is None else index @ matrices[frame]
            inverse = inverses[frame] if index is None else np.linalg.inv(basis)
        previous = frame
        if index is not None:
            if compact is matrices:
                compact, compact_inverses = matrices.copy(), inverses.copy()
            compact[frame], compact_inverses[frame] = basis, inverse
    return compact, compact_inverses


@lru_cache(maxsize=16)
def _prepare(matrix_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.frombuffer(matrix_bytes, dtype=np.float64).reshape(3, 3)
    index = compact_index(matrix)
    basis = matrix if index is None else index @ matrix
    inverse = np.linalg.inv(basis)
    for array in (basis, inverse):
        array.setflags(write=False)
    return basis, inverse


def prepare_cell(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the vectors to search in and their inverse, and remember recent cells."""

    return _prepare(np.asarray(matrix, dtype=np.float64).tobytes())


def shortest_images(
    displacements: np.ndarray, basis: np.ndarray, inverse: np.ndarray
) -> np.ndarray:
    """Return the shortest periodic image of ``(..., 3)`` float64 displacements.

    ``basis`` must be compact and ``inverse`` its inverse. The first of several equally short
    images in the order of `IMAGE_OFFSETS` is chosen.
    """

    rows = displacements.reshape(-1, 3)
    images = np.empty_like(rows)
    shifts = IMAGE_OFFSETS @ basis
    for start in range(0, len(rows), _ROWS_PER_TABLE):
        chunk = rows[start : start + _ROWS_PER_TABLE]
        nearest_cell = np.round(chunk @ inverse)
        candidates = (chunk - nearest_cell @ basis)[:, None, :] + shifts
        best = np.argmin(np.sum(candidates * candidates, axis=-1), axis=-1)
        images[start : start + _ROWS_PER_TABLE] = (
            chunk + (IMAGE_OFFSETS[best] - nearest_cell) @ basis
        )
    return images.reshape(displacements.shape)
