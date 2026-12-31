"""Static candidate rows for Behler-Parrinello graphs."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.core import as_mx_array


@dataclass(frozen=True)
class EdgeRows:
    """Directed edge offsets by center, grouped by degree and padded with -1.

    Row zero of the concatenated descriptor table belongs to isolated centers.
    """

    restore: mx.array
    groups: tuple[mx.array, ...]


def pack_edges(
    edge_index: mx.array, atoms: int, admission: _admission.Workspace
) -> EdgeRows | None:
    """Pack an immutable compact candidate graph once, outside differentiation.

    Complete graphs already have a dense layout. Repeated directed edges need
    the original scatter-add semantics, so both cases keep the dense path.
    """
    edges = edge_index.shape[1]
    if edges and edges >= atoms * (atoms - 1):
        return None
    if max(atoms, edges) > np.iinfo(np.int32).max:
        raise MemoryError("BP neighbor rows require signed 32-bit MLX indices")
    # Sorting, degree counts, permutations, padded offsets and MLX copies.
    # Each degree group uses fewer than two slots per directed candidate.
    admission.check(128 * edges + 64 * atoms)
    src, dst = np.asarray(edge_index)
    order = np.lexsort((dst, src))
    i, j = src[order], dst[order]
    if np.any((i[1:] == i[:-1]) & (j[1:] == j[:-1])):
        return None

    counts = np.bincount(src, minlength=atoms)
    starts = np.cumsum(counts) - counts
    restore = np.zeros(atoms, dtype=np.int32)
    groups = []
    first = 1
    # Group degrees 1, 2-3, 4-7, ... so a single high-degree center does
    # not set the angular width for every other atom.
    for bit in range(int(counts.max(initial=0)).bit_length()):
        lower = 1 << bit
        centers = np.flatnonzero((counts >= lower) & (counts < 2 * lower))
        if not centers.size:
            continue
        lengths = counts[centers, None]
        columns = np.arange(int(lengths.max()))
        offsets = np.minimum(starts[centers, None] + columns, edges - 1)
        rows = np.where(columns < lengths, order[offsets], -1).astype(np.int32)
        groups.append(as_mx_array(rows, dtype=mx.int32))
        restore[centers] = np.arange(first, first + centers.size, dtype=np.int32)
        first += centers.size
    return EdgeRows(as_mx_array(restore, dtype=mx.int32), tuple(groups))
