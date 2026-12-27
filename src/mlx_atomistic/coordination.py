"""Single-frame group contacts and streamed radial distribution functions."""

from __future__ import annotations

from array import array
from collections.abc import Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from math import pi
from typing import Any

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._nearest_image import prepare_cell, shortest_images
from mlx_atomistic.core import Cell

_BLOCK_PAIRS_ORTHO = 16_384
_BLOCK_PAIRS_TRICLINIC = 4_096
_CENTER_BLOCK_MAX = 16
_TRICLINIC_BYTES_PER_PAIR = 1_664
_LAZY_SEQ_PRECHECK = 1_048_576
_EDGES_EAGER_LIMIT = 4_096
# Per-entry peak scratch: dict slot + 4-tuple/scalars (~320 B) during accumulation
# and compact array('d'/'q') + list reference + growth headroom (~96 B) in outputs.
_BLOCK_ENTRY_BYTES = 320
_OUT_ENTRY_BYTES = 96


@dataclass(frozen=True)
class GroupContacts:
    """Unique partner group contacts per center within an inclusive cutoff.

    For center ``i`` (frame atom index ``center_indices[i]``), the contacted
    groups occupy slice ``offsets[i] : offsets[i + 1]`` of ``group_ids``,
    ``nearest_distances``, ``nearest_partner_indices``, and
    ``group_atom_counts``, ordered by ``(nearest_distance, nearest_partner_index)``.

    Attributes:
        center_indices: Read-only int64 original frame indices of the selected
            centers, shape ``(n_centers,)``.
        cutoff: Inclusive distance cutoff in the input length unit.
        offsets: Read-only int64 CSR offsets into the per-contact arrays,
            shape ``(n_centers + 1,)``.
        group_ids: Tuple of unique contacted partner group IDs in CSR order,
            length ``offsets[-1]``. Preserves stable group identity under
            partner atom reordering.
        nearest_distances: Read-only float64 nearest distance from each center
            to each contacted partner group, shape ``(offsets[-1],)``.
        nearest_partner_indices: Read-only int64 original frame atom index of
            the closest qualifying partner atom in each contacted group, shape
            ``(offsets[-1],)``. Equal-distance ties within a group choose the
            smaller original atom index.
        group_atom_counts: Read-only int64 count of qualifying partner atoms
            in each contacted group, shape ``(offsets[-1],)``.
        center_group_counts: Read-only int64 count of unique contacted partner
            groups per center, shape ``(n_centers,)``.
        center_atom_counts: Read-only int64 total count of qualifying partner
            atoms per center across all groups, shape ``(n_centers,)``.
    """

    center_indices: np.ndarray
    cutoff: float
    offsets: np.ndarray
    group_ids: tuple[Hashable, ...]
    nearest_distances: np.ndarray
    nearest_partner_indices: np.ndarray
    group_atom_counts: np.ndarray
    center_group_counts: np.ndarray
    center_atom_counts: np.ndarray


@dataclass(frozen=True)
class RadialDistribution:
    """Distinct-species radial distribution function and atom coordination.

    Attributes:
        bin_edges: Read-only float64 strictly increasing radial bin edges in
            the input length unit, shape ``(n_bins + 1,)``, starting at ``0.0``.
            Bins are half-open ``[lo, hi)``.
        bin_centers: Read-only float64 bin midpoints, shape ``(n_bins,)``.
        counts: Read-only int64 raw pair hit counts accumulated across all
            frames and ``(center, partner)`` pairs, shape ``(n_bins,)``.
        g_r: Read-only float64 dimensionless radial distribution function
            normalized by exact spherical shell volumes, frame count, species
            counts, and fixed cell volume, shape ``(n_bins,)``.
        coordination_number: Read-only float64 cumulative mean partner atom
            count per center ``cumsum(counts) / (n_frames * n_centers)`` at
            each upper edge ``bin_edges[1:]``, shape ``(n_bins,)``. This
            counts partner atoms rather than unique molecules.
        n_frames: Number of frames consumed from the stream.
        n_centers: Number of selected center atoms.
        n_partners: Number of selected partner atoms.
        cell_volume: Fixed periodic cell volume in cubed input length units.
        max_valid_radius: Conservative spherical-normalization radius bound
            equal to half the smallest perpendicular height of the compact
            cell basis.
    """

    bin_edges: np.ndarray
    bin_centers: np.ndarray
    counts: np.ndarray
    g_r: np.ndarray
    coordination_number: np.ndarray
    n_frames: int
    n_centers: int
    n_partners: int
    cell_volume: float
    max_valid_radius: float


@dataclass(frozen=True)
class _CellContext:
    """Prepared CPU float64 periodic imaging context."""

    ortho_lengths: np.ndarray | None
    basis: np.ndarray | None
    inverse: np.ndarray | None
    volume: float
    max_valid_radius: float


def _prepare_cell_context(cell: Cell | None) -> _CellContext | None:
    if cell is None:
        return None
    if not isinstance(cell, Cell):
        raise TypeError("cell must be a Cell or None")
    matrix = np.asarray(cell.matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("cell matrix must be a finite 3x3 array")
    volume = abs(float(np.linalg.det(matrix)))
    if not np.isfinite(volume) or volume <= 0.0:
        raise ValueError("cell volume must be finite and positive")
    diag = np.diag(matrix)
    if np.all(matrix == np.diag(diag)) and np.all(diag > 0.0):
        lengths = diag.astype(np.float64, copy=True)
        return _CellContext(
            ortho_lengths=lengths,
            basis=None,
            inverse=None,
            volume=volume,
            max_valid_radius=0.5 * float(np.min(lengths)),
        )
    basis, inverse = prepare_cell(matrix)
    # Any nonzero lattice vector n @ basis has length >= min_k(1 / |inverse[:, k]|),
    # so half the smallest perpendicular height of the compact basis is a safe
    # spherical-normalization bound inside the Wigner-Seitz cell.
    heights = 1.0 / np.linalg.norm(inverse, axis=0)
    return _CellContext(
        ortho_lengths=None,
        basis=basis,
        inverse=inverse,
        volume=volume,
        max_valid_radius=0.5 * float(np.min(heights)),
    )


def _validate_range_indices(values: range, name: str) -> tuple[int, int]:
    n = len(values)
    if n == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    first, last = values[0], values[-1]
    low, high = (first, last) if first <= last else (last, first)
    if low < 0:
        raise ValueError(f"{name} must contain distinct nonnegative integers")
    if high > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64 range")
    return n, high


def _materialize_range(values: range) -> np.ndarray:
    n = len(values)
    if n == 1:
        return np.array([values[0]], dtype=np.int64)
    return np.int64(values.start) + np.arange(n, dtype=np.int64) * np.int64(values.step)


def _inspect_indices(
    values: Sequence[int] | np.ndarray,
    name: str,
) -> tuple[np.ndarray | None, int, int]:
    if isinstance(values, range):
        n, high = _validate_range_indices(values, name)
        return None, n, high
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must contain integer indices")
    if not isinstance(values, (np.ndarray, Sequence)):
        raise TypeError(f"{name} must be a sequence or array of integer indices")
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
        if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"{name} must contain integer indices")
        if values.size > _LAZY_SEQ_PRECHECK:
            _admission.admit(additional_bytes=56 * int(values.size))
    else:
        if len(values) == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
        if len(values) > _LAZY_SEQ_PRECHECK:
            _admission.admit(additional_bytes=56 * len(values))
        if any(isinstance(item, (bool, np.bool_)) for item in values):
            raise TypeError(f"{name} must contain integer indices")
    indices = np.asarray(values)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if indices.dtype == np.bool_ or not np.issubdtype(indices.dtype, np.integer):
        raise TypeError(f"{name} must contain integer indices")
    if int(indices.min()) < 0 or np.unique(indices).size != indices.size:
        raise ValueError(f"{name} must contain distinct nonnegative integers")
    if int(indices.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds int64 range")
    return indices.astype(np.int64), int(indices.size), int(indices.max())


def _inspect_frame_shape(frame: Any, *, label: str) -> tuple[int, int]:
    """Inspect ``(n_atoms, 3)`` shape without materializing Python lists."""

    if hasattr(frame, "shape"):
        shape = tuple(int(dim) for dim in frame.shape)
        if len(shape) != 2 or shape[1] != 3 or shape[0] == 0:
            raise ValueError(f"{label} must have shape (n_atoms, 3) with at least one atom")
        return shape[0], shape[1]
    if isinstance(frame, (str, bytes, bytearray)) or not isinstance(frame, Sequence):
        raise TypeError(f"{label} must be a 2D array or sequence of 3D coordinates")
    n_atoms = len(frame)
    if n_atoms == 0:
        raise ValueError(f"{label} must have shape (n_atoms, 3) with at least one atom")
    row0 = frame[0]
    if isinstance(row0, (str, bytes, bytearray)) or not isinstance(row0, (Sequence, np.ndarray)):
        raise ValueError(f"{label} must have shape (n_atoms, 3) with at least one atom")
    if len(row0) != 3:
        raise ValueError(f"{label} must have shape (n_atoms, 3) with at least one atom")
    return n_atoms, 3


def _extract_selected_rows_from_sequence(
    frame: Sequence[Any],
    indices: np.ndarray,
    *,
    label: str,
) -> np.ndarray:
    out = np.empty((int(indices.size), 3), dtype=np.float64)
    for pos, atom_idx in enumerate(indices.tolist()):
        row = frame[atom_idx]
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, (Sequence, np.ndarray)):
            raise ValueError(f"{label} must have shape (n_atoms, 3) with at least one atom")
        if len(row) != 3:
            raise ValueError(f"{label} must have shape (n_atoms, 3) with at least one atom")
        for axis in range(3):
            item = row[axis]
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"{label} must contain real numbers")
            val = float(item)
            if not np.isfinite(val):
                raise ValueError(f"{label} has a non-finite selected coordinate")
            out[pos, axis] = val
    return out


def _extract_pair_positions(
    frame: Any,
    center_idx: np.ndarray,
    partner_idx: np.ndarray,
    *,
    expected_atoms: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract center and partner coordinates in float64 with at most one frame conversion."""

    if isinstance(frame, np.ndarray):
        if frame.shape != (expected_atoms, 3):
            raise ValueError(f"{label} has a different shape")
        if frame.dtype == np.bool_ or frame.dtype.kind not in "iuf":
            raise TypeError(f"{label} must contain real numbers")
        center_pos = np.array(frame[center_idx], dtype=np.float64, copy=True)
        partner_pos = np.array(frame[partner_idx], dtype=np.float64, copy=True)
    elif hasattr(frame, "shape"):
        shape = tuple(int(dim) for dim in frame.shape)
        if shape != (expected_atoms, 3):
            raise ValueError(f"{label} has a different shape")
        arr = np.asarray(frame)
        if arr.dtype == np.bool_ or arr.dtype.kind not in "iuf":
            raise TypeError(f"{label} must contain real numbers")
        center_pos = np.array(arr[center_idx], dtype=np.float64, copy=True)
        partner_pos = np.array(arr[partner_idx], dtype=np.float64, copy=True)
        del arr
    elif isinstance(frame, Sequence) and not isinstance(frame, (str, bytes, bytearray)):
        if len(frame) != expected_atoms:
            raise ValueError(f"{label} has a different shape")
        center_pos = _extract_selected_rows_from_sequence(frame, center_idx, label=label)
        partner_pos = _extract_selected_rows_from_sequence(frame, partner_idx, label=label)
        return center_pos, partner_pos
    else:
        raise TypeError(f"{label} must be a 2D array or sequence of 3D coordinates")

    if not np.isfinite(center_pos).all() or not np.isfinite(partner_pos).all():
        raise ValueError(f"{label} has a non-finite selected coordinate")
    return center_pos, partner_pos


def _inspect_group_ids(
    group_ids: Sequence[Hashable] | np.ndarray,
    *,
    expected_len: int,
) -> int:
    if isinstance(group_ids, (str, bytes, bytearray)):
        raise TypeError("partner_group_ids must be a 1D sequence or array of hashable group IDs")
    if isinstance(group_ids, np.ndarray):
        if group_ids.ndim != 1:
            raise ValueError(
                f"partner_group_ids must be 1D with length {expected_len}, got shape "
                f"{group_ids.shape}"
            )
        n = int(group_ids.size)
    elif isinstance(group_ids, Sequence):
        n = len(group_ids)
    else:
        raise TypeError("partner_group_ids must be a 1D sequence or array of hashable group IDs")
    if n != expected_len:
        raise ValueError(
            f"partner_group_ids has length {n}, expected {expected_len} to match partners"
        )
    return n


def _normalize_group_id(raw: Any) -> Hashable:
    if isinstance(raw, (bool, np.bool_)):
        raise TypeError("partner_group_ids must not contain booleans")
    if isinstance(raw, np.integer):
        return int(raw)
    if isinstance(raw, np.floating):
        val = float(raw)
        if not np.isfinite(val):
            raise ValueError("partner_group_ids must not contain non-finite floats")
        return val
    if isinstance(raw, float) and not np.isfinite(raw):
        raise ValueError("partner_group_ids must not contain non-finite floats")
    try:
        hash(raw)
    except TypeError:
        raise TypeError("partner_group_ids entries must be hashable") from None
    return raw


def _encode_group_ids(
    group_ids: Sequence[Hashable] | np.ndarray,
    *,
    n_partners: int,
) -> tuple[np.ndarray, list[Hashable]]:
    codes = np.empty(n_partners, dtype=np.int64)
    unique_groups: list[Hashable] = []
    code_by_group: dict[Hashable, int] = {}
    for pos, raw in enumerate(group_ids):
        gid = _normalize_group_id(raw)
        code = code_by_group.get(gid)
        if code is None:
            code = len(unique_groups)
            code_by_group[gid] = code
            unique_groups.append(gid)
        codes[pos] = code
    return codes, unique_groups


def _iter_distance_blocks(
    center_pos: np.ndarray,
    partner_pos: np.ndarray,
    *,
    cell_ctx: _CellContext | None,
    center_atoms: np.ndarray | None = None,
    partner_atoms: np.ndarray | None = None,
    exclude_self: bool = False,
) -> Iterator[tuple[int, int, int, int, np.ndarray]]:
    """Yield bounded ``(c_start, c_stop, p_start, p_stop, distances)`` blocks in float64."""

    n_centers = int(center_pos.shape[0])
    n_partners = int(partner_pos.shape[0])
    is_triclinic = cell_ctx is not None and cell_ctx.basis is not None
    pair_budget = _BLOCK_PAIRS_TRICLINIC if is_triclinic else _BLOCK_PAIRS_ORTHO
    c_step = min(n_centers, _CENTER_BLOCK_MAX)
    p_step = min(n_partners, max(1, pair_budget // c_step))

    for c_start in range(0, n_centers, c_step):
        c_stop = min(c_start + c_step, n_centers)
        c_block = center_pos[c_start:c_stop]
        c_ids = None if center_atoms is None else center_atoms[c_start:c_stop]
        for p_start in range(0, n_partners, p_step):
            p_stop = min(p_start + p_step, n_partners)
            diff = partner_pos[p_start:p_stop][None, :, :] - c_block[:, None, :]
            if cell_ctx is not None:
                if cell_ctx.ortho_lengths is not None:
                    frac = diff / cell_ctx.ortho_lengths
                    max_abs_frac = max(abs(float(np.min(frac))), abs(float(np.max(frac))))
                    if not np.isfinite(max_abs_frac) or max_abs_frac >= 2**52:
                        raise ValueError("coordinates are too far apart to image in float64")
                    np.rint(frac, out=frac)
                    frac *= cell_ctx.ortho_lengths
                    diff -= frac
                    del frac
                else:
                    assert cell_ctx.basis is not None and cell_ctx.inverse is not None
                    diff = shortest_images(diff, cell_ctx.basis, cell_ctx.inverse)
            with np.errstate(over="ignore", invalid="ignore"):
                np.multiply(diff, diff, out=diff)
                distances = np.sum(diff, axis=-1)
                del diff
                np.sqrt(distances, out=distances)
            if not np.isfinite(distances).all():
                raise ValueError("pair distances overflowed float64")
            if exclude_self and c_ids is not None and partner_atoms is not None:
                same = c_ids[:, None] == partner_atoms[p_start:p_stop][None, :]
                if np.any(same):
                    distances[same] = np.inf
            yield c_start, c_stop, p_start, p_stop, distances


def _flush_contact_block(
    *,
    active_c_start: int,
    block_hits: list[dict[int, tuple[float, int, int, int]]],
    block_atom_totals: list[int],
    unique_groups: list[Hashable],
    offsets: np.ndarray,
    center_group_counts: np.ndarray,
    center_atom_counts: np.ndarray,
    out_group_ids: list[Hashable],
    out_distances: array,
    out_partner_idx: array,
    out_group_atoms: array,
    out_cap: int,
    block_pairs: int,
) -> int:
    if active_c_start < 0:
        return out_cap
    new_entries = sum(len(hits) for hits in block_hits)
    max_center_hits = max((len(hits) for hits in block_hits), default=0)
    needed_out = len(out_group_ids) + new_entries
    if needed_out > out_cap:
        next_out_cap = out_cap
        while next_out_cap < needed_out:
            next_out_cap *= 2
        # Reserve full unallocated output growth plus sort scratch relative to resident.
        _admission.admit(
            additional_bytes=_OUT_ENTRY_BYTES * (next_out_cap - len(out_group_ids))
            + 32 * max_center_hits
            + 64 * block_pairs
        )
        out_cap = next_out_cap

    for local_c, hits in enumerate(block_hits):
        c_idx = active_c_start + local_c
        center_atom_counts[c_idx] = block_atom_totals[local_c]
        center_group_counts[c_idx] = len(hits)
        if hits:
            # Strict total order on (nearest_distance, nearest_partner_index).
            for dist, atom_id, atom_count, code in sorted(hits.values()):
                out_group_ids.append(unique_groups[code])
                out_distances.append(dist)
                out_partner_idx.append(atom_id)
                out_group_atoms.append(atom_count)
            hits.clear()
        offsets[c_idx + 1] = len(out_group_ids)
    return out_cap


def nearest_group_contacts(
    positions: Any,
    *,
    centers: Sequence[int] | np.ndarray,
    partners: Sequence[int] | np.ndarray,
    partner_group_ids: Sequence[Hashable] | np.ndarray,
    cutoff: float,
    cell: Cell | None = None,
) -> GroupContacts:
    """Find unique contacted partner groups and raw atom counts for one frame.

    Computes CPU float64 distances in bounded blocks without forming a full
    ``n_centers x n_partners`` matrix, reusing the certified shortest-image
    path for periodic cells. Shared compute admission is checked before
    copying coordinates or encoding group IDs, before growing active-block
    contact dictionaries or output buffers, and before finalizing dense output
    arrays.

    Any pair with ``center_atom == partner_atom`` is excluded as a self-contact
    when ``centers`` and ``partners`` overlap. Qualifying contacts satisfy the
    inclusive bound ``distance <= cutoff``. Within each contacted group, equal
    distance ties choose the partner with the smaller original frame atom index.
    Per-center contacted groups are ordered by
    ``(nearest_distance, nearest_partner_index)``, which is strictly
    deterministic and invariant to partner atom reordering.

    Args:
        positions: Single-frame coordinates with shape ``(n_atoms, 3)`` in one
            length unit.
        centers: Non-empty 1D sequence or array of distinct nonnegative frame
            atom indices for the center sites.
        partners: Non-empty 1D sequence or array of distinct nonnegative frame
            atom indices for candidate partner atoms.
        partner_group_ids: One-dimensional sequence or array of stable hashable
            group identifiers (such as molecule IDs or ``(copy, residue)``
            tuples), aligned with ``partners``.
        cutoff: Finite nonnegative inclusive distance cutoff in the input
            length unit.
        cell: Optional fixed periodic `Cell` in the same length unit, or
            ``None`` for non-periodic Euclidean distances.

    Returns:
        `GroupContacts` giving per-center unique contacted group IDs, nearest
        distance per contacted group, original nearest partner atom index,
        per-group qualifying atom count, and per-center unique group and raw
        atom counts.

    Raises:
        TypeError: If ``cell``, ``cutoff``, ``centers``, ``partners``,
            ``partner_group_ids``, or ``positions`` have invalid types.
        ValueError: If shapes, indices, group ID lengths, ``cutoff``,
            coordinates, or skewed cell vectors are invalid.
        MemoryError: If shared compute admission refuses the workspace or
            growing contact output.
    """

    if isinstance(cutoff, (bool, np.bool_)) or not isinstance(
        cutoff, (int, float, np.integer, np.floating)
    ):
        raise TypeError("cutoff must be a real number")
    cutoff_val = float(cutoff)
    if not np.isfinite(cutoff_val) or cutoff_val < 0.0:
        raise ValueError("cutoff must be finite and nonnegative")

    cell_ctx = _prepare_cell_context(cell)
    n_atoms, _ = _inspect_frame_shape(positions, label="positions")
    center_arr, n_centers, max_center = _inspect_indices(centers, "centers")
    partner_arr, n_partners, max_partner = _inspect_indices(partners, "partners")
    if max_center >= n_atoms:
        raise ValueError("centers contains an index outside positions")
    if max_partner >= n_atoms:
        raise ValueError("partners contains an index outside positions")
    _inspect_group_ids(partner_group_ids, expected_len=n_partners)

    is_triclinic = cell_ctx is not None and cell_ctx.basis is not None
    block_pairs = min(
        n_centers * n_partners,
        _BLOCK_PAIRS_TRICLINIC if is_triclinic else _BLOCK_PAIRS_ORTHO,
    )
    init_block_cap = max(512, min(n_centers * n_partners, 2_048))
    init_out_cap = max(1_024, 8 * n_centers)
    workspace_bytes = (
        24 * (n_centers + n_partners)
        + 32 * n_centers
        + 128 * n_partners
        + 64 * block_pairs
        + (_TRICLINIC_BYTES_PER_PAIR * block_pairs if is_triclinic else 0)
        + _BLOCK_ENTRY_BYTES * init_block_cap
        + _OUT_ENTRY_BYTES * init_out_cap
        + 65_536
    )
    _admission.admit(additional_bytes=workspace_bytes)

    center_idx = _materialize_range(centers) if center_arr is None else center_arr
    partner_idx = _materialize_range(partners) if partner_arr is None else partner_arr
    partner_codes, unique_groups = _encode_group_ids(
        partner_group_ids,
        n_partners=n_partners,
    )
    center_pos, partner_pos = _extract_pair_positions(
        positions,
        center_idx,
        partner_idx,
        expected_atoms=n_atoms,
        label="positions",
    )
    has_overlap = bool(np.intersect1d(center_idx, partner_idx).size)

    offsets = np.zeros(n_centers + 1, dtype=np.int64)
    center_group_counts = np.zeros(n_centers, dtype=np.int64)
    center_atom_counts = np.zeros(n_centers, dtype=np.int64)

    out_group_ids: list[Hashable] = []
    out_distances = array("d")
    out_partner_idx = array("q")
    out_group_atoms = array("q")
    out_cap = init_out_cap

    block_hits: list[dict[int, tuple[float, int, int, int]]] = []
    block_atom_totals: list[int] = []
    block_cap = init_block_cap
    live_block_entries = 0
    active_c_start = -1
    active_c_stop = -1

    for c_start, c_stop, p_start, _p_stop, distances in _iter_distance_blocks(
        center_pos,
        partner_pos,
        cell_ctx=cell_ctx,
        center_atoms=center_idx,
        partner_atoms=partner_idx,
        exclude_self=has_overlap,
    ):
        if c_start != active_c_start:
            out_cap = _flush_contact_block(
                active_c_start=active_c_start,
                block_hits=block_hits,
                block_atom_totals=block_atom_totals,
                unique_groups=unique_groups,
                offsets=offsets,
                center_group_counts=center_group_counts,
                center_atom_counts=center_atom_counts,
                out_group_ids=out_group_ids,
                out_distances=out_distances,
                out_partner_idx=out_partner_idx,
                out_group_atoms=out_group_atoms,
                out_cap=out_cap,
                block_pairs=block_pairs,
            )
            active_c_start = c_start
            active_c_stop = c_stop
            block_size = active_c_stop - active_c_start
            block_hits = [{} for _ in range(block_size)]
            block_atom_totals = [0] * block_size
            live_block_entries = 0

        for lc in range(active_c_stop - active_c_start):
            row = distances[lc]
            hit_p = np.flatnonzero(row <= cutoff_val)
            n_hits = int(hit_p.size)
            if n_hits == 0:
                continue
            block_atom_totals[lc] += n_hits
            hits_dict = block_hits[lc]
            # Admit worst-case new unique-group entries BEFORE inserting into block_hits.
            projected = live_block_entries + n_hits
            if projected > block_cap:
                next_cap = block_cap
                while next_cap < projected:
                    next_cap *= 2
                _admission.admit(
                    additional_bytes=_BLOCK_ENTRY_BYTES * (next_cap - live_block_entries)
                    + 64 * block_pairs
                )
                block_cap = next_cap
            for pos_i in range(n_hits):
                lp = int(hit_p[pos_i])
                dist = float(row[lp])
                p_pos = p_start + lp
                atom_id = int(partner_idx[p_pos])
                code = int(partner_codes[p_pos])
                prev = hits_dict.get(code)
                if prev is None:
                    hits_dict[code] = (dist, atom_id, 1, code)
                    live_block_entries += 1
                else:
                    p_dist, p_atom, p_count, _ = prev
                    if dist < p_dist or (dist == p_dist and atom_id < p_atom):
                        hits_dict[code] = (dist, atom_id, p_count + 1, code)
                    else:
                        hits_dict[code] = (p_dist, p_atom, p_count + 1, code)

    out_cap = _flush_contact_block(
        active_c_start=active_c_start,
        block_hits=block_hits,
        block_atom_totals=block_atom_totals,
        unique_groups=unique_groups,
        offsets=offsets,
        center_group_counts=center_group_counts,
        center_atom_counts=center_atom_counts,
        out_group_ids=out_group_ids,
        out_distances=out_distances,
        out_partner_idx=out_partner_idx,
        out_group_atoms=out_group_atoms,
        out_cap=out_cap,
        block_pairs=block_pairs,
    )
    del block_hits, center_pos, partner_pos, partner_codes

    n_out = len(out_group_ids)
    if n_out > init_out_cap:
        # Reserve finalization copies before converting compact buffers to read-only arrays.
        _admission.admit(additional_bytes=32 * n_out)

    center_out = np.array(center_idx, dtype=np.int64, copy=True)
    nearest_distances = np.frombuffer(out_distances, dtype=np.float64).copy()
    del out_distances
    nearest_partner_indices = np.frombuffer(out_partner_idx, dtype=np.int64).copy()
    del out_partner_idx
    group_atom_counts = np.frombuffer(out_group_atoms, dtype=np.int64).copy()
    del out_group_atoms
    group_ids_out = tuple(out_group_ids)
    del out_group_ids

    for arr in (
        center_out,
        offsets,
        nearest_distances,
        nearest_partner_indices,
        group_atom_counts,
        center_group_counts,
        center_atom_counts,
    ):
        arr.setflags(write=False)

    return GroupContacts(
        center_indices=center_out,
        cutoff=cutoff_val,
        offsets=offsets,
        group_ids=group_ids_out,
        nearest_distances=nearest_distances,
        nearest_partner_indices=nearest_partner_indices,
        group_atom_counts=group_atom_counts,
        center_group_counts=center_group_counts,
        center_atom_counts=center_atom_counts,
    )


def _inspect_bin_edges(bin_edges: Sequence[float] | np.ndarray) -> int:
    """Validate 1D length and container type of ``bin_edges`` without casting."""

    if isinstance(bin_edges, (str, bytes, bytearray)):
        raise TypeError("bin_edges must be a 1D sequence of real numbers")
    if isinstance(bin_edges, np.ndarray):
        if bin_edges.ndim != 1 or bin_edges.size < 2:
            raise ValueError("bin_edges must be 1D with at least two edges")
        if bin_edges.dtype == np.bool_ or bin_edges.dtype.kind not in "iuf":
            raise TypeError("bin_edges must contain real numbers")
        return int(bin_edges.size)
    if isinstance(bin_edges, Sequence):
        n = len(bin_edges)
        if n < 2:
            raise ValueError("bin_edges must be 1D with at least two edges")
        return n
    raise TypeError("bin_edges must be a 1D sequence of real numbers")


def _materialize_bin_edges(
    bin_edges: Sequence[float] | np.ndarray,
    *,
    max_valid_radius: float,
) -> np.ndarray:
    if not isinstance(bin_edges, np.ndarray) and any(
        isinstance(item, (bool, np.bool_)) for item in bin_edges
    ):
        raise TypeError("bin_edges must contain real numbers")
    raw = np.asarray(bin_edges)
    if raw.ndim != 1 or raw.size < 2:
        raise ValueError("bin_edges must be 1D with at least two edges")
    if raw.dtype == np.bool_ or raw.dtype.kind not in "iuf":
        raise TypeError("bin_edges must contain real numbers")
    edges = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(edges).all():
        raise ValueError("bin_edges must be finite")
    if float(edges[0]) != 0.0:
        raise ValueError(f"bin_edges must start at 0.0, got {float(edges[0])}")
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("bin_edges must be strictly increasing")
    if float(edges[-1]) > max_valid_radius * (1.0 + 1e-12):
        raise ValueError(
            f"bin_edges upper radius {float(edges[-1]):.6g} exceeds the spherical "
            f"normalization bound {max_valid_radius:.6g} for this periodic cell"
        )
    return edges


def radial_distribution_function(
    frames: Iterable[Any],
    *,
    cell: Cell,
    centers: Sequence[int] | np.ndarray,
    partners: Sequence[int] | np.ndarray,
    bin_edges: Sequence[float] | np.ndarray,
) -> RadialDistribution:
    """Accumulate a distinct-species radial distribution over streamed frames.

    Consumes ``frames`` in a single pass on the CPU in float64 without
    retaining frames, reusing the same blocked periodic distance traversal as
    `nearest_group_contacts`. Shared compute admission is checked once before
    copying frame 0 coordinates or allocating distance blocks.

    Bins are half-open ``[bin_edges[k], bin_edges[k + 1])`` with
    ``bin_edges[0] == 0.0`` and may have uniform or variable widths. The upper
    radius is restricted to at most half the smallest perpendicular height of
    the compact cell basis so every spherical shell fits strictly inside the
    Wigner-Seitz cell without periodic self-overlap.

    Normalizes ``g_r`` by ``n_frames * n_centers * n_partners * shell_volumes /
    cell_volume`` using exact spherical shell volumes
    ``(4 * pi / 3) * (r_hi^3 - r_lo^3)``, and returns cumulative partner atom
    coordination per center ``cumsum(counts) / (n_frames * n_centers)``. This
    function does not infer a first minimum, molecule count, or transport rate
    from the histogram.

    Args:
        frames: Non-empty iterable of coordinate frames with fixed shape
            ``(n_atoms, 3)`` in the same length unit as ``cell``. Generators
            and reused buffers are supported.
        cell: Fixed periodic `Cell` in the input length unit.
        centers: Non-empty 1D sequence or array of distinct nonnegative atom
            indices for the center species, disjoint from ``partners``.
        partners: Non-empty 1D sequence or array of distinct nonnegative atom
            indices for the partner species, disjoint from ``centers``.
        bin_edges: Strictly increasing finite radial edges starting at ``0.0``
            and not exceeding the cell's spherical normalization bound.

    Returns:
        `RadialDistribution` containing bin geometry, raw pair counts,
        dimensionless ``g_r``, cumulative partner atom coordination per center,
        and fixed normalization metadata.

    Raises:
        TypeError: If ``cell`` is not a `Cell`, or if ``centers``,
            ``partners``, ``bin_edges``, or frames have invalid types.
        ValueError: If ``frames`` is empty or changes shape, if ``centers`` and
            ``partners`` overlap or have invalid indices, if ``bin_edges`` is
            invalid or exceeds the spherical normalization bound, or if a
            selected coordinate is non-finite.
        MemoryError: If shared compute admission refuses the workspace.
    """

    if not isinstance(cell, Cell):
        raise TypeError("cell must be a Cell for radial_distribution_function")
    cell_ctx = _prepare_cell_context(cell)
    assert cell_ctx is not None

    center_arr, n_centers, max_center = _inspect_indices(centers, "centers")
    partner_arr, n_partners, max_partner = _inspect_indices(partners, "partners")
    if (
        center_arr is not None
        and partner_arr is not None
        and np.intersect1d(center_arr, partner_arr).size > 0
    ):
        raise ValueError("centers and partners must be disjoint for radial_distribution_function")

    n_edges = _inspect_bin_edges(bin_edges)
    n_bins = n_edges - 1
    edges: np.ndarray | None = None
    if n_edges <= _EDGES_EAGER_LIMIT:
        edges = _materialize_bin_edges(bin_edges, max_valid_radius=cell_ctx.max_valid_radius)

    iterator = iter(frames)
    try:
        first_frame = next(iterator)
    except StopIteration:
        raise ValueError("frames must contain at least one frame") from None

    n_atoms, _ = _inspect_frame_shape(first_frame, label="frame 0")
    if max_center >= n_atoms:
        raise ValueError("centers contains an index outside the frames")
    if max_partner >= n_atoms:
        raise ValueError("partners contains an index outside the frames")

    is_triclinic = cell_ctx.basis is not None
    block_pairs = min(
        n_centers * n_partners,
        _BLOCK_PAIRS_TRICLINIC if is_triclinic else _BLOCK_PAIRS_ORTHO,
    )
    workspace_bytes = (
        24 * (n_centers + n_partners)
        + 24 * (n_centers + n_partners)
        + 64 * block_pairs
        + (_TRICLINIC_BYTES_PER_PAIR * block_pairs if is_triclinic else 0)
        + 48 * n_bins
        + 65_536
    )
    _admission.admit(additional_bytes=workspace_bytes)

    if edges is None:
        edges = _materialize_bin_edges(bin_edges, max_valid_radius=cell_ctx.max_valid_radius)
    center_idx = _materialize_range(centers) if center_arr is None else center_arr
    partner_idx = _materialize_range(partners) if partner_arr is None else partner_arr
    if np.intersect1d(center_idx, partner_idx).size > 0:
        raise ValueError("centers and partners must be disjoint for radial_distribution_function")

    counts = np.zeros(n_bins, dtype=np.int64)
    r_max = float(edges[-1])

    def _accumulate_frame(frame: Any, number: int) -> None:
        center_pos, partner_pos = _extract_pair_positions(
            frame,
            center_idx,
            partner_idx,
            expected_atoms=n_atoms,
            label=f"frame {number}",
        )
        for _cs, _ce, _ps, _pe, distances in _iter_distance_blocks(
            center_pos,
            partner_pos,
            cell_ctx=cell_ctx,
            exclude_self=False,
        ):
            in_range = distances[distances < r_max]
            if in_range.size == 0:
                continue
            bin_idx = np.searchsorted(edges, in_range, side="right") - 1
            counts[:] += np.bincount(bin_idx, minlength=n_bins)

    _accumulate_frame(first_frame, 0)
    del first_frame
    n_frames = 1
    for number, frame in enumerate(iterator, start=1):
        _accumulate_frame(frame, number)
        n_frames = number + 1

    shell_volumes = (4.0 * pi / 3.0) * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal_counts = (
        float(n_frames) * float(n_centers) * float(n_partners) * shell_volumes / cell_ctx.volume
    )
    g_r = counts.astype(np.float64) / ideal_counts
    coordination_number = np.cumsum(counts, dtype=np.int64).astype(np.float64) / (
        float(n_frames) * float(n_centers)
    )
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    for arr in (edges, bin_centers, counts, g_r, coordination_number):
        arr.setflags(write=False)

    return RadialDistribution(
        bin_edges=edges,
        bin_centers=bin_centers,
        counts=counts,
        g_r=g_r,
        coordination_number=coordination_number,
        n_frames=n_frames,
        n_centers=n_centers,
        n_partners=n_partners,
        cell_volume=cell_ctx.volume,
        max_valid_radius=cell_ctx.max_valid_radius,
    )


__all__ = [
    "GroupContacts",
    "RadialDistribution",
    "nearest_group_contacts",
    "radial_distribution_function",
]
