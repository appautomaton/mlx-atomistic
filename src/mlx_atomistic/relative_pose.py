"""Placement of a group of points measured in the frame of its surroundings."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mlx_atomistic import _admission

__all__ = ["RelativePose", "measure_relative_pose"]

# Squares and products of coordinates below this stay finite in float64.
_MAX_COORDINATE = 1e100
# Smallest ratio of the weakest to the strongest moment that holds the anchor fit in place. For
# anchors near a line it is about the square of their distance from it over their length.
_MIN_ANCHOR_STIFFNESS = 1e-6
# Anchors closer together than this fraction of their coordinates are mostly rounding error.
_MIN_ANCHOR_SPREAD = 1e-9
# A flat center has a signed volume of 0 and a regular tetrahedron 0.77.
_MIN_SIGNED_VOLUME = 0.1


@dataclass(frozen=True)
class RelativePose:
    """A placement measured after the anchors were fitted onto their reference.

    Attributes:
        anchor_rmsd: Root-mean-square distance of the fitted anchors from their
            reference, in the unit of the input.
        placement_rmsd: Root-mean-square distance of the points from their
            reference after the same transform, in the unit of the input.
        correspondence: Winning correspondence with shape ``(n_points,)``. Point
            ``correspondence[i]`` of the input belongs to reference point ``i``.
        placed_points: Transformed points with shape ``(n_points, 3)`` in the
            reference frame and in reference order.
    """

    anchor_rmsd: float
    placement_rmsd: float
    correspondence: np.ndarray
    placed_points: np.ndarray


def _count_rows(value: Any, name: str) -> int:
    """Return the length of an array or a sequence without reading its items."""

    if not isinstance(value, Sequence) and not hasattr(value, "shape"):
        raise TypeError(f"{name} must be an array or a sequence of rows")
    return len(value)


def _read_coordinates(value: Any, name: str) -> tuple[np.ndarray, float]:
    """Return float64 coordinates and their largest magnitude."""

    has_rows = (
        all(hasattr(row, "__len__") and len(row) == 3 for row in value)
        if isinstance(value, Sequence)
        else len(value.shape) == 2 and value.shape[1] == 3
    )
    raw = np.asarray(value) if has_rows else np.empty(0)
    if raw.ndim != 2 or raw.size == 0:
        raise ValueError(f"{name} must have shape (n, 3) with at least one row")
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers")
    values = np.asarray(raw, dtype=np.float64)
    largest = max(float(np.max(values)), -float(np.min(values)))
    if not largest < _MAX_COORDINATE:
        raise ValueError(f"{name} must be finite and below {_MAX_COORDINATE:g} in magnitude")
    return values, largest


def _read_indices(value: Any, *, length: int, n_points: int, name: str) -> np.ndarray:
    """Return ``length`` point indices, refusing values that NumPy would silently convert."""

    is_array = isinstance(value, np.ndarray)
    if not is_array and not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence of integers")
    shape = value.shape if is_array else (len(value),)
    if shape != (length,):
        raise ValueError(f"{name} must contain {length} indices, got shape {shape}")
    are_integers = is_array or all(
        isinstance(item, (int, np.integer)) and not isinstance(item, bool) for item in value
    )
    raw = np.asarray(value) if are_integers else None
    if raw is None or raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers")
    if np.min(raw) < 0 or np.max(raw) >= n_points:
        raise ValueError(f"{name} must lie in [0, {n_points})")
    return raw.astype(np.intp)


def _signed_volumes(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return the triple product of the unit vectors from each center to its neighbors."""

    corners = points[centers]
    arms = corners[:, 1:] - corners[:, :1]
    lengths = np.linalg.norm(arms, axis=-1, keepdims=True)
    return np.linalg.det(np.divide(arms, lengths, out=np.zeros_like(arms), where=lengths > 0.0))


def _root_mean_square(differences: np.ndarray) -> float:
    return float(np.sqrt(np.vdot(differences, differences) / len(differences)))


def _unit_extent(points: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(points), axis=(-2, -1), keepdims=True)
    return points / np.where(scale > 0.0, scale, 1.0)


def _kabsch_rotation(
    mobile: np.ndarray, reference: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Fit centered coordinates in float64 using the caller's admitted workspace."""
    target = _unit_extent(reference)
    if weights is not None:
        target *= weights[:, None]
    cov = _unit_extent(mobile).swapaxes(-1, -2) @ target
    u, _, vt = np.linalg.svd(cov)
    v = vt.swapaxes(-1, -2)
    ut = u.swapaxes(-1, -2)
    signs = np.where(np.linalg.det(v @ ut) < 0, -1.0, 1.0)
    v[..., :, 2] *= signs[..., None]
    rotation = v @ ut
    # A single effective site or a constant structure supplies no orientation.
    rotation[np.all(cov == 0.0, axis=(-2, -1))] = np.eye(3)
    return rotation


def _fit_anchors(
    anchors: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return the rotation, both centers and the RMSD of the only best proper fit."""

    rounding = [_MIN_ANCHOR_SPREAD * np.max(np.abs(points)) for points in (anchors, reference)]
    center, reference_center = np.mean(anchors, axis=0), np.mean(reference, axis=0)
    anchors, reference = anchors - center, reference - reference_center
    size, reference_size = np.max(np.abs(anchors)), np.max(np.abs(reference))
    if size <= rounding[0] or reference_size <= rounding[1]:
        raise ValueError("the anchors coincide, so they do not determine an orientation")
    rotation = _kabsch_rotation(anchors, reference)
    fitted = anchors @ rotation.T
    # Sums of two of these moments resist a rotation about the third axis. A sum of zero means
    # that turning about it costs nothing, as for a line, or that another rotation fits as well.
    moments = np.linalg.eigvalsh((fitted / size).T @ (reference / reference_size))
    if not moments[0] + moments[1] > _MIN_ANCHOR_STIFFNESS * moments[2]:
        raise ValueError(
            "the anchors do not determine one orientation. Use at least three that do not lie "
            "on a line and that are not a mirror image of a symmetric reference"
        )
    fitted -= reference
    return rotation, center, reference_center, _root_mean_square(fitted)


def measure_relative_pose(
    *,
    anchors: Any,
    points: Any,
    reference_anchors: Any,
    reference_points: Any,
    correspondences: Iterable[Sequence[int]] | None = None,
    handed_centers: Sequence[Sequence[int]] | None = None,
) -> RelativePose:
    """Measure where a group lies relative to anchors, compared with a reference.

    The anchors are fitted once onto their reference with a proper rotation. The
    same transform then moves the points, which are never fitted themselves. A
    group that kept its shape but moved relative to the anchors therefore has a
    nonzero ``placement_rmsd``.

    All coordinates use one length unit. Molecules must be whole, and the anchors
    and points of a frame must belong to the same periodic image, because no cell
    is applied. Anchor ``i`` always belongs to reference anchor ``i``.

    The caller decides which points may exchange places and which centers are
    handed. Neither is inferred, and a center that is not declared may be
    inverted without notice.

    Args:
        anchors: Anchor coordinates with shape ``(n_anchors, 3)``. They may lie
            in a plane but not on a line.
        points: Coordinates of the group in the frame of ``anchors``, with shape
            ``(n_points, 3)``.
        reference_anchors: Reference of the anchors with the same shape.
        reference_points: Reference of the points with the same shape, in the
            frame of ``reference_anchors``.
        correspondences: Allowed assignments, each a permutation ``p`` of
            ``range(n_points)`` in which point ``p[i]`` belongs to reference
            point ``i``. Every one is checked. The lowest RMSD wins, and the
            first of those that float64 cannot distinguish. Defaults to ``None``,
            where point ``i`` belongs to reference point ``i``.
        handed_centers: Centers whose handedness must match, each given by four
            different indices into ``reference_points`` for the center and three
            of its neighbors. Handedness is the triple product of the unit
            vectors to the neighbors. It is 0 for a flat center and about 0.77
            for a regular tetrahedron. Below 0.1 it counts as unresolved. A
            correspondence with an inverted or unresolved center is not used.
            Defaults to ``None``, where nothing is checked.

    Coordinates and centers are arrays or sequences of rows, whose length sets the
    memory request. Correspondences may come from a generator and are read one at
    a time.

    Returns:
        A `RelativePose` with read-only arrays.

    Raises:
        TypeError: If coordinates are not real numbers, indices are not integers,
            or coordinates or centers have no length.
        ValueError: If shapes or indices are invalid, a coordinate is not finite,
            the anchors do not determine one orientation, a declared center is
            unresolved in the reference, or no correspondence keeps the declared
            handedness.
    """

    named = {
        "anchors": anchors,
        "reference_anchors": reference_anchors,
        "points": points,
        "reference_points": reference_points,
    }
    counts = {name: _count_rows(value, name) for name, value in named.items()}
    for name in ("anchors", "points"):
        if counts[name] != counts[f"reference_{name}"]:
            raise ValueError(f"{name} and reference_{name} must have the same number of rows")
    n_points = counts["points"]
    centers = () if handed_centers is None else handed_centers
    n_centers = _count_rows(centers, "handed_centers")
    # Ten xyz vectors per anchor cover conversion, centering and the normalized
    # SVD operands. The rotation-only fit needs no aligned trajectory.
    _admission.admit(8 * (30 * counts["anchors"] + 24 * n_points + 64 * n_centers) + 65_536)

    values, sizes = {}, []
    for name, value in named.items():
        values[name], largest = _read_coordinates(value, name)
        sizes.append(largest)
    centers = np.array(
        [
            _read_indices(center, length=4, n_points=n_points, name=f"handed_centers[{row}]")
            for row, center in enumerate(centers)
        ],
        dtype=np.intp,
    ).reshape(-1, 4)
    reference_points = values["reference_points"]
    handedness = _signed_volumes(reference_points, centers)
    if np.any(np.abs(handedness) < _MIN_SIGNED_VOLUME):
        row = int(np.argmin(np.abs(handedness)))
        raise ValueError(
            f"handed_centers[{row}] is flat or repeats an index in the reference, "
            f"with a signed volume of {handedness[row]:.3g}"
        )

    rotation, center, reference_center, anchor_rmsd = _fit_anchors(
        values["anchors"], values["reference_anchors"]
    )
    placed = (values["points"] - center) @ rotation.T
    placed += reference_center

    # Rounding of the largest coordinate decides nothing between equally good assignments.
    resolution = 64.0 * np.finfo(np.float64).eps * max(sizes)
    best, best_rmsd, n_checked = None, np.inf, 0
    if correspondences is None:
        correspondences = (np.arange(n_points),)
    for correspondence in correspondences:
        order = _read_indices(
            correspondence, length=n_points, n_points=n_points, name=f"correspondences[{n_checked}]"
        )
        is_used = np.zeros(n_points, dtype=bool)
        is_used[order] = True
        if not np.all(is_used):
            raise ValueError(f"correspondences[{n_checked}] must use every point once")
        n_checked += 1
        found = _signed_volumes(values["points"], order[centers])
        if np.any(found * np.sign(handedness) < _MIN_SIGNED_VOLUME):
            continue
        differences = placed[order]
        differences -= reference_points
        rmsd = _root_mean_square(differences)
        if rmsd < best_rmsd - resolution:
            best, best_rmsd = order, rmsd
    if n_checked == 0:
        raise ValueError("correspondences must contain at least one permutation")
    if best is None:
        raise ValueError("every correspondence inverts or flattens a declared handed center")

    placed = placed[best]
    for array in (best, placed):
        array.setflags(write=False)
    return RelativePose(anchor_rmsd, best_rmsd, best, placed)
