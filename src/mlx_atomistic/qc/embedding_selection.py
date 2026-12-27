"""Whole-group selection for finite QM/MM point-charge embedding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.spatial import cKDTree

from mlx_atomistic.qc.embedding import PointChargeField

__all__ = ["EmbeddingShell", "select_embedding_shell"]


@dataclass(frozen=True)
class EmbeddingShell:
    """A selected finite embedding field and its original row indices.

    Args:
        field: Selected point charges in original row order.
        selected_indices: Zero-based rows in the input field, in increasing order.
        net_charge: Sum of the selected charges in elementary charge units.
    """

    field: PointChargeField
    selected_indices: tuple[int, ...]
    net_charge: float


def _group_labels(values: Sequence[int] | np.ndarray, name: str) -> tuple[int, ...]:
    labels = np.asarray(values, dtype=object)
    error = f"{name} must be a one-dimensional sequence of integers"
    if labels.ndim != 1 or any(isinstance(label, (bool, np.bool_)) for label in labels):
        raise ValueError(error)
    try:
        return tuple(index(label) for label in labels)
    except TypeError as exc:
        raise ValueError(error) from exc


def _row_mask(values: Sequence[bool] | np.ndarray, n_rows: int) -> np.ndarray:
    mask = np.asarray(values, dtype=object)
    if mask.shape != (n_rows,) or not all(isinstance(value, (bool, np.bool_)) for value in mask):
        raise ValueError("contact_mask must contain one boolean per field row")
    return mask.astype(bool)


def _within_cutoff(positions: np.ndarray, anchors: np.ndarray, cutoff: float) -> np.ndarray:
    if not len(positions) or not len(anchors):
        return np.zeros(len(positions), dtype=bool)

    # Euclidean KD-tree distances square coordinate differences. At extreme
    # cutoffs use a scaled norm instead, with scratch space for one anchor.
    float_info = np.finfo(np.float64)
    if math.sqrt(float_info.tiny) <= cutoff <= math.sqrt(float_info.max / 3):
        distances, _ = cKDTree(anchors).query(positions)
        return distances <= cutoff

    inside = np.zeros(len(positions), dtype=bool)
    with np.errstate(over="ignore"):
        for anchor in anchors:
            inside |= np.hypot.reduce(positions - anchor, axis=1) <= cutoff
    return inside


def select_embedding_shell(
    field: PointChargeField,
    anchors_bohr: Sequence[Sequence[float]] | np.ndarray,
    group_ids: Sequence[int] | np.ndarray,
    cutoff_bohr: float,
    *,
    required_groups: Sequence[int] | np.ndarray = (),
    contact_mask: Sequence[bool] | np.ndarray | None = None,
) -> EmbeddingShell:
    """Keep complete MM groups based on the distance of their members to any anchor.

    By default, a group qualifies when any member's Euclidean distance to any
    anchor is at most the cutoff. With ``contact_mask``, only the marked members
    can qualify their group. Marking the water oxygens, for example, leaves out
    a water that has only a hydrogen within the cutoff. Every member of a
    qualifying group is kept under both rules. The rules, and a group centroid
    cutoff, can select different groups at the same distance.

    The input field and anchors must describe the same frame. Exclude QM atoms
    from the input field and complete any periodic imaging and boundary charge
    shifts before selection. The result defines a finite point-charge field.

    Args:
        field: Prepared MM point-charge field. Selected coordinates, charges
            including zeros, and the nuclear-MM energy flag are preserved.
        anchors_bohr: Anchor positions in Bohr with shape ``(n_anchors, 3)``,
            or an empty sequence for selection by required groups alone.
        group_ids: One integer label per field row. Rows sharing a label belong
            to the same group and may be noncontiguous.
        cutoff_bohr: Finite, nonnegative distance in Bohr. The cutoff is inclusive.
        required_groups: Group labels to keep regardless of distance. Each must
            occur in ``group_ids``.
        contact_mask: One boolean per field row, in field order. True marks a row
            whose distance can qualify its group. A group without a marked row is
            kept only through ``required_groups``. The default marks every row.
            Row indices and 0/1 integers are rejected.

    Returns:
        Selected field, original row indices, and net charge.

    Raises:
        ValueError: If an input is malformed, a required group is absent, or
            the selected charge sum overflows float64.
    """

    if not isinstance(field, PointChargeField):
        raise ValueError("field must be a PointChargeField")

    raw_anchors = np.asarray(anchors_bohr)
    if raw_anchors.dtype.kind not in "iuf":
        raise ValueError("anchors_bohr must contain real numeric coordinates")
    with np.errstate(over="ignore"):
        anchors = np.asarray(raw_anchors, dtype=np.float64)
    if anchors.shape == (0,):
        anchors = anchors.reshape(0, 3)
    if anchors.ndim != 2 or anchors.shape[1] != 3 or not np.all(np.isfinite(anchors)):
        raise ValueError("anchors_bohr must have shape (n_anchors, 3) and finite coordinates")

    raw_cutoff = np.asarray(cutoff_bohr)
    if raw_cutoff.ndim != 0 or raw_cutoff.dtype.kind not in "iuf":
        raise ValueError("cutoff_bohr must be a finite, nonnegative scalar")
    cutoff = float(raw_cutoff)
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff_bohr must be a finite, nonnegative scalar")

    labels = _group_labels(group_ids, "group_ids")
    if len(labels) != field.n_charges:
        raise ValueError("group_ids must contain one label per field row")
    selected_groups = set(_group_labels(required_groups, "required_groups"))
    missing = selected_groups.difference(labels)
    if missing:
        raise ValueError(f"required_groups labels absent from group_ids: {sorted(missing)}")
    contacts = None if contact_mask is None else _row_mask(contact_mask, field.n_charges)

    nearby = _within_cutoff(field.coords_bohr, anchors, cutoff)
    if contacts is not None:
        nearby &= contacts
    selected_groups.update(labels[row] for row in np.flatnonzero(nearby))
    indices = tuple(row for row, label in enumerate(labels) if label in selected_groups)
    rows = np.asarray(indices, dtype=np.intp)
    selected_field = PointChargeField(
        field.coords_bohr[rows],
        field.charges[rows],
        include_nuc_mm=field.include_nuc_mm,
    )
    try:
        net_charge = math.fsum(selected_field.charges)
    except OverflowError as exc:
        raise ValueError("selected charge sum must be finite") from exc
    return EmbeddingShell(selected_field, indices, net_charge)
