"""Periodic cell-list pair construction."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import product
from math import isfinite

import numpy as np

from mlx_atomistic._nearest_image import prepare_cell, shortest_images
from mlx_atomistic.core import Cell

_INT_BYTES = np.dtype(np.int32).itemsize
_FLOAT_BYTES = np.dtype(np.float32).itemsize


def _triclinic_cell_geometry(
    cell: Cell,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return FP64 matrix, inverse, and perpendicular heights."""

    matrix = np.asarray(cell.matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        msg = "cell matrix must be finite with shape (3, 3)"
        raise ValueError(msg)
    det = float(np.linalg.det(matrix))
    if not isfinite(det) or det <= 0.0:
        msg = "cell matrix must have a positive non-singular determinant"
        raise ValueError(msg)
    inv_matrix = np.linalg.inv(matrix)
    heights = 1.0 / np.linalg.norm(inv_matrix, axis=0)
    if not np.all(np.isfinite(heights)) or np.any(heights <= 0.0):
        msg = "cell perpendicular heights must be finite and positive"
        raise ValueError(msg)
    return matrix, inv_matrix, heights


@dataclass(frozen=True)
class PeriodicCellList:
    """Binned particles for orthorhombic or triclinic periodic pair construction."""

    bins: dict[tuple[int, int, int], np.ndarray]
    n_cells: tuple[int, int, int]
    cell_lengths: np.ndarray
    search_radius: float
    n_particles: int
    estimated_bytes: int

    @property
    def cell_count(self) -> int:
        """Total grid cell count."""

        return int(np.prod(np.asarray(self.n_cells, dtype=np.int64)))

    @property
    def occupied_cell_count(self) -> int:
        """Number of cells containing at least one particle."""

        return len(self.bins)


@dataclass(frozen=True)
class PairListStats:
    """Diagnostics for a constructed periodic pair list."""

    pair_count: int
    n_cells: tuple[int, int, int]
    cell_count: int
    occupied_cell_count: int
    search_radius: float
    estimated_pair_bytes: int
    estimated_cell_list_bytes: int
    backend: str = "periodic_cell_list"
    representation_kind: str = "pairs"
    candidate_count: int | None = None
    estimated_candidate_bytes: int = 0
    compaction_backend: str | None = None
    fallback_reason: str | None = None
    adaptation_reason: str | None = None


def estimate_pair_list_bytes(pair_count: int) -> int:
    """Return storage bytes for an int32 `(pair_count, 2)` pair array."""

    if pair_count < 0:
        msg = "pair_count must be non-negative"
        raise ValueError(msg)
    return int(pair_count) * 2 * _INT_BYTES


def build_periodic_cell_list(
    positions,
    cell: Cell,
    *,
    search_radius: float,
) -> PeriodicCellList:
    """Bin wrapped positions into a periodic orthorhombic or triclinic grid.

    Args:
        positions: Particle coordinates, shape ``(n_particles, 3)``.
        cell: Periodic orthorhombic or triclinic cell.
        search_radius: Pair search radius (cutoff plus skin).

    Returns:
        A `PeriodicCellList` binned along fractional axes using perpendicular
        heights so neighboring bins always cover ``search_radius``.

    Raises:
        ValueError: If inputs, cell geometry, or ``search_radius`` are invalid.
    """

    if not isfinite(search_radius) or search_radius <= 0.0:
        msg = "search_radius must be finite and positive"
        raise ValueError(msg)

    positions_np = np.asarray(
        positions,
        dtype=np.float32 if cell.is_orthorhombic else np.float64,
    )
    if positions_np.ndim != 2 or positions_np.shape[1] != 3:
        msg = "positions must have shape (n_particles, 3)"
        raise ValueError(msg)
    if not np.all(np.isfinite(positions_np)):
        msg = "positions must be finite"
        raise ValueError(msg)

    lengths = np.asarray(cell.lengths, dtype=np.float32)
    if lengths.shape != (3,) or np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        msg = "cell lengths must be finite and positive"
        raise ValueError(msg)

    if cell.is_orthorhombic:
        n_cells_array = np.maximum(np.floor(lengths / search_radius).astype(np.int32), 1)
        wrapped = positions_np - np.floor(positions_np / lengths) * lengths
        cell_indices = np.floor(wrapped / lengths * n_cells_array).astype(np.int32)
        cell_indices = np.clip(cell_indices, 0, n_cells_array - 1)
    else:
        _, inv_matrix, heights = _triclinic_cell_geometry(cell)
        n_cells_array = np.maximum(np.floor(heights / float(search_radius)).astype(np.int32), 1)
        fractional = positions_np @ inv_matrix
        fractional = fractional - np.floor(fractional)
        cell_indices = np.floor(fractional * n_cells_array.astype(np.float64)).astype(np.int32)
        cell_indices = np.clip(cell_indices, 0, n_cells_array - 1)

    bins: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for particle_index, index in enumerate(cell_indices):
        bins[tuple(int(axis_index) for axis_index in index)].append(particle_index)

    packed_bins = {
        key: np.asarray(members, dtype=np.int32)
        for key, members in sorted(bins.items(), key=lambda item: item[0])
    }
    estimated_bytes = (
        positions_np.shape[0] * 3 * _FLOAT_BYTES
        + positions_np.shape[0] * 3 * _INT_BYTES
        + positions_np.shape[0] * _INT_BYTES
        + len(packed_bins) * 3 * _INT_BYTES
    )
    return PeriodicCellList(
        bins=packed_bins,
        n_cells=tuple(int(value) for value in n_cells_array),
        cell_lengths=lengths,
        search_radius=float(search_radius),
        n_particles=int(positions_np.shape[0]),
        estimated_bytes=int(estimated_bytes),
    )


def build_periodic_pair_list(
    positions,
    cell: Cell,
    *,
    search_radius: float,
    sort_pairs: bool = True,
    max_workers: int | None = None,
) -> tuple[np.ndarray, PairListStats]:
    """Build deterministic unique `i < j` pairs within `search_radius`.

    Args:
        positions: Particle coordinates, shape ``(n_particles, 3)``.
        cell: Periodic orthorhombic or triclinic cell.
        search_radius: Pair search radius (cutoff plus skin).
        sort_pairs: Whether to sort pairs lexicographically. Defaults to ``True``.
        max_workers: Optional worker count for threaded bin evaluation.

    Returns:
        A ``(pairs, stats)`` tuple with ``(n_pairs, 2)`` int32 indices and
        `PairListStats`.
    """

    pairs, stats, _, _ = _build_periodic_pair_list_with_counts(
        positions, cell, search_radius=search_radius, sort_pairs=sort_pairs, max_workers=max_workers
    )
    return pairs, stats


def _build_periodic_pair_list_with_counts(
    positions,
    cell: Cell,
    *,
    search_radius: float,
    sort_pairs: bool,
    max_workers: int | None,
) -> tuple[np.ndarray, PairListStats, int, int]:
    """Return the usual pair list plus total and largest cell-pair candidate counts."""

    cell_list = build_periodic_cell_list(positions, cell, search_radius=search_radius)
    triclinic_geometry: tuple[np.ndarray, np.ndarray] | None = None
    if cell.is_orthorhombic:
        positions_np = np.asarray(positions, dtype=np.float32)
        positions_np = positions_np - np.floor(positions_np / cell_list.cell_lengths) * (
            cell_list.cell_lengths
        )
    else:
        # Keep float64 coordinates without rewrapping into a long declared cell vector.
        positions_np = np.asarray(positions, dtype=np.float64)
        triclinic_geometry = prepare_cell(np.asarray(cell.matrix, dtype=np.float64))
    search_radius2 = float(search_radius) * float(search_radius)
    offsets = tuple(product((-1, 0, 1), repeat=3))
    pair_chunks: list[np.ndarray] = []
    cell_items = tuple(cell_list.bins.items())

    def emit(item):
        return _pair_chunks_for_cell(
            item[0],
            item[1],
            cell_list.bins,
            cell_list.n_cells,
            positions_np,
            cell_list.cell_lengths,
            search_radius2,
            offsets,
            triclinic_geometry=triclinic_geometry,
        )

    # Reduce worker-local counts in bin order alongside the existing pair chunks.
    candidate_count = peak_count = 0
    threaded = max_workers is not None and max_workers > 1 and len(cell_items) > 1
    with ThreadPoolExecutor(max_workers=max_workers) if threaded else nullcontext() as pool:
        results = pool.map(emit, cell_items) if pool is not None else map(emit, cell_items)
        for chunks, count, peak in results:
            pair_chunks.extend(chunks)
            candidate_count += count
            peak_count = max(peak_count, peak)

    if pair_chunks:
        pair_array = np.concatenate(pair_chunks, axis=0).astype(np.int32, copy=False)
    else:
        pair_array = np.empty((0, 2), dtype=np.int32)
    if sort_pairs and pair_array.shape[0]:
        order = np.lexsort((pair_array[:, 1], pair_array[:, 0]))
        pair_array = pair_array[order]
    stats = PairListStats(
        pair_count=int(pair_array.shape[0]),
        n_cells=cell_list.n_cells,
        cell_count=cell_list.cell_count,
        occupied_cell_count=cell_list.occupied_cell_count,
        search_radius=float(search_radius),
        estimated_pair_bytes=estimate_pair_list_bytes(int(pair_array.shape[0])),
        estimated_cell_list_bytes=cell_list.estimated_bytes,
    )
    return pair_array, stats, candidate_count, peak_count


def _pair_chunks_for_cell(
    cell_index: tuple[int, int, int],
    members: np.ndarray,
    bins: dict[tuple[int, int, int], np.ndarray],
    n_cells: tuple[int, int, int],
    positions: np.ndarray,
    lengths: np.ndarray,
    search_radius2: float,
    offsets: tuple[tuple[int, int, int], ...],
    *,
    triclinic_geometry: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[list[np.ndarray], int, int]:
    pair_chunks: list[np.ndarray] = []
    candidate_count = peak_count = 0
    neighbor_indices = sorted(
        {
            tuple(
                (cell_index[axis] + offset[axis]) % n_cells[axis]
                for axis in range(3)
            )
            for offset in offsets
        }
    )
    for neighbor_index in neighbor_indices:
        if neighbor_index < cell_index:
            continue
        neighbors = bins.get(neighbor_index)
        if neighbors is None:
            continue
        if neighbor_index == cell_index:
            count = members.size * (members.size - 1) // 2
            _append_same_cell_pairs(
                pair_chunks,
                positions,
                members,
                lengths,
                search_radius2,
                triclinic_geometry=triclinic_geometry,
            )
        else:
            count = members.size * neighbors.size
            _append_cross_cell_pairs(
                pair_chunks,
                positions,
                members,
                neighbors,
                lengths,
                search_radius2,
                triclinic_geometry=triclinic_geometry,
            )
        candidate_count += count
        peak_count = max(peak_count, count)
    return pair_chunks, candidate_count, peak_count


def _append_same_cell_pairs(
    pair_chunks: list[np.ndarray],
    positions: np.ndarray,
    members: np.ndarray,
    lengths: np.ndarray,
    search_radius2: float,
    *,
    triclinic_geometry: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    if members.shape[0] < 2:
        return
    left, right = np.triu_indices(members.shape[0], k=1)
    _append_index_pairs_within_radius(
        pair_chunks,
        positions,
        members[left],
        members[right],
        lengths,
        search_radius2,
        triclinic_geometry=triclinic_geometry,
    )


def _append_cross_cell_pairs(
    pair_chunks: list[np.ndarray],
    positions: np.ndarray,
    members: np.ndarray,
    neighbors: np.ndarray,
    lengths: np.ndarray,
    search_radius2: float,
    *,
    triclinic_geometry: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    if members.shape[0] == 0 or neighbors.shape[0] == 0:
        return
    left = np.repeat(members, neighbors.shape[0])
    right = np.tile(neighbors, members.shape[0])
    _append_index_pairs_within_radius(
        pair_chunks,
        positions,
        left,
        right,
        lengths,
        search_radius2,
        triclinic_geometry=triclinic_geometry,
    )


def _append_index_pairs_within_radius(
    pair_chunks: list[np.ndarray],
    positions: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    lengths: np.ndarray,
    search_radius2: float,
    *,
    triclinic_geometry: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    displacement = positions[left] - positions[right]
    if triclinic_geometry is None:
        displacement = displacement - lengths * np.round(displacement / lengths)
        dist_sq = np.sum(displacement * displacement, axis=1)
    else:
        compact_basis, compact_inverse = triclinic_geometry
        images = shortest_images(displacement, compact_basis, compact_inverse)
        dist_sq = np.sum(images * images, axis=1)
    close = dist_sq < search_radius2
    if not np.any(close):
        return
    selected_left = left[close]
    selected_right = right[close]
    pair_chunks.append(
        np.stack(
            (
                np.minimum(selected_left, selected_right),
                np.maximum(selected_left, selected_right),
            ),
            axis=1,
        )
    )
