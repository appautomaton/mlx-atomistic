"""Continuous coordinates for bonded molecules in a periodic cell."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from mlx_atomistic.core import Cell


def molecule_image_offsets(
    positions: np.ndarray,
    edges: np.ndarray,
    cell: Cell,
    *,
    molecule_ids: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return the lattice translation that makes each bonded molecule continuous.

    Each bond selects the nearest image of its neighbor. Following bonds instead of
    wrapping around one atom keeps molecules that are wider than half the cell. The
    first atom of each connected part stays in place.

    Args:
        positions: Coordinates, shape ``(n_atoms, 3)``.
        edges: Bonded atom pairs, shape ``(n_edges, 2)``.
        cell: Periodic cell of the coordinates.
        molecule_ids: Optional molecule label of each atom. A split molecule must
            then be connected by ``edges``.

    Returns:
        Cartesian translations of shape ``(n_atoms, 3)``, or ``None`` when every
        bond already joins nearest images.

    Raises:
        ValueError: If a molecule is bonded to its own periodic image, or if a split
            molecule has parts that no bond connects.
    """

    edges = np.asarray(edges, dtype=np.int64).reshape((-1, 2))
    if edges.shape[0] == 0:
        return None
    coordinates = np.asarray(positions, dtype=np.float32)
    direct = coordinates[edges[:, 1]] - coordinates[edges[:, 0]]
    nearest = np.asarray(cell.minimum_image(mx.array(direct)), dtype=np.float64)
    matrix = np.asarray(cell.matrix, dtype=np.float64)
    steps = np.rint(np.linalg.solve(matrix.T, (nearest - direct).T).T).astype(np.int64)
    # Two images at the same distance are equally valid, so keep the caller's choice.
    direct2, nearest2 = np.sum(direct.astype(np.float64) ** 2, axis=1), np.sum(nearest**2, axis=1)
    steps[nearest2 >= direct2 * (1.0 - 1e-6)] = 0
    crossing = np.any(steps != 0, axis=1)
    if not np.any(crossing):
        return None

    n_atoms = coordinates.shape[0]
    graph = coo_array(
        (np.ones(edges.shape[0], dtype=np.int8), (edges[:, 0], edges[:, 1])),
        shape=(n_atoms, n_atoms),
    )
    _, parts = connected_components(graph, directed=False)
    split = np.unique(parts[edges[crossing, 0]])
    if molecule_ids is not None:
        labels = np.asarray(molecule_ids)
        members = np.isin(labels, np.unique(labels[np.isin(parts, split)]))
        joined = np.unique(np.stack([labels[members], parts[members]], axis=1), axis=0)
        molecules, part_counts = np.unique(joined[:, 0], return_counts=True)
        if np.any(part_counts > 1):
            molecule = int(molecules[np.argmax(part_counts > 1)])
            raise ValueError(
                f"molecule {molecule} is split across the cell and has parts that no bond or "
                "constraint connects, so their relative image is undefined. Supply "
                "continuous coordinates or one molecule label per bonded part."
            )

    affected = np.isin(parts[edges[:, 0]], split)
    source = np.concatenate([edges[affected, 0], edges[affected, 1]])
    target = np.concatenate([edges[affected, 1], edges[affected, 0]])
    step = np.concatenate([steps[affected], -steps[affected]])
    images = np.zeros((n_atoms, 3), dtype=np.int64)
    reached = np.zeros(n_atoms, dtype=bool)
    _, first_atoms = np.unique(parts, return_index=True)
    reached[first_atoms[split]] = True
    while True:
        frontier = np.flatnonzero(reached[source] & ~reached[target])
        if frontier.size == 0:
            break
        atoms, chosen = np.unique(target[frontier], return_index=True)
        chosen = frontier[chosen]
        images[atoms] = images[source[chosen]] + step[chosen]
        reached[atoms] = True
    winding = np.any(images[source] + step != images[target], axis=1)
    if np.any(winding):
        atom = int(source[np.argmax(winding)])
        raise ValueError(
            f"the molecule containing atom {atom} is bonded to its own periodic image, "
            "so it has no continuous coordinates. Molecular volume moves and replication "
            "need finite molecules."
        )
    return images @ matrix
