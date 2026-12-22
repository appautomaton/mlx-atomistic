"""Metal tile lists must keep every pair when a grid cell holds a single atom.

Such a cell has no pair inside it, so its self task owns no output slot. The
candidate kernel used to write a tile for it anyway. That overwrote the first tile
of the next task, or wrote past the end of the buffer after the last task.
"""

import mlx.core as mx
import numpy as np
import pytest
from scipy.spatial import cKDTree

from mlx_atomistic.core import Cell
from mlx_atomistic.metal_kernels import _neighbor_cell_tile_candidates
from mlx_atomistic.neighbors import (
    DEFAULT_MLX_SPATIAL_CELL_SUBDIVISION,
    NeighborListManager,
    _bounded_spatial_grid,
)
from tests.helpers.metal import metal_device
from tests.helpers.mlmm_alanine import PLACEMENTS, load_full_system, placed_positions

pytestmark = pytest.mark.gpu


@pytest.fixture
def metal(monkeypatch):
    with metal_device(monkeypatch):
        yield


def test_candidate_kernel_skips_tasks_without_tiles(metal):
    rng = np.random.default_rng(1)
    cell_count = 4096
    atoms = rng.choice([1, 5, 20], size=cell_count)
    atoms[-1] = 1
    blocks = (atoms + 7) // 8
    cells = np.arange(cell_count)
    neighbors = np.stack((cells[:-1], cells[1:]), axis=1)
    # Each cell has a self task and a task with the next cell. The last is a self task.
    tasks = np.concatenate((np.stack((cells, cells), axis=1), neighbors))
    tasks = tasks[np.lexsort((tasks[:, 1], tasks[:, 0]))]
    left, right = tasks.T
    same = left == right
    counts = np.where(same, blocks[left] * (blocks[left] + 1) // 2, blocks[left] * blocks[right])
    counts[same & (atoms[left] == 1)] = 0
    assert counts[-1] == 0
    offsets = np.cumsum(counts) - counts
    total = int(counts.sum())
    for repeat in range(5):
        # New block numbers each time, so old buffer contents cannot match.
        starts = np.cumsum(blocks) - blocks + 1_000_003 * (repeat + 1)
        expected = [
            (starts[i] + a, starts[j] + b)
            for i, j, count in zip(left, right, counts, strict=True)
            if count
            for a in range(blocks[i])
            for b in range(a if i == j else 0, blocks[j])
        ]
        # One spare row shows whether the last task writes past its range.
        tiles = np.asarray(
            _neighbor_cell_tile_candidates(
                mx.array(starts.astype(np.int32)),
                mx.array(blocks.astype(np.int32)),
                mx.array(tasks.astype(np.int32)),
                mx.array(offsets.astype(np.int32)),
                mx.array(counts.astype(np.int32)),
                candidate_count=total + 1,
            )
        )
        np.testing.assert_array_equal(tiles[:total], expected)
        assert tiles[total].tolist() != [starts[-1], starts[-1]]


def _sparse_system():
    """Return 300 atoms in many single-atom cells, including the last cell."""

    box = np.array([30.0, 31.0, 32.0])
    positions = np.random.default_rng(2).uniform(0.0, 1.0, size=(300, 3)) * box
    last = np.all(positions > 0.8 * box, axis=1)
    positions[last] *= 0.5
    positions[0] = 0.99 * box
    return positions, box, 5.0, 1.0


def _corner_system():
    """Return the water box whose solute crosses a corner, where the error was found."""

    full = load_full_system()
    box = np.asarray(full.cell_lengths, dtype=np.float64)
    positions = np.asarray(full.positions, dtype=np.float64)
    return placed_positions(positions, box, PLACEMENTS["corner"]), box, 12.0, 1.5


def _dhfr_sized_system():
    """Return 23,558 random atoms at the density of water."""

    count = 23_558
    box = np.full(3, (count / 0.1) ** (1.0 / 3.0))
    return np.random.default_rng(3).uniform(0.0, 1.0, size=(count, 3)) * box, box, 9.0, 1.0


# mlx_interaction32 borrows the tile builder for its exact diagnostic pairs.
@pytest.mark.parametrize("backend", ["mlx_cell_pairs", "mlx_cell_tiles", "mlx_interaction32"])
@pytest.mark.parametrize(
    ("system", "last_cell_atoms", "rebuilds"),
    [(_sparse_system, 1, 20), (_corner_system, None, 20), (_dhfr_sized_system, None, 5)],
    ids=["last-cell", "corner", "dhfr-sized"],
)
def test_every_rebuild_keeps_every_pair(metal, system, last_cell_atoms, rebuilds, backend):
    positions, box, cutoff, skin = system()
    stored = positions.astype(np.float32)
    edges = box.astype(np.float32).astype(np.float64)
    radius = cutoff + skin
    occupancy = _cell_occupancy(stored, edges, radius)
    assert np.any(occupancy == 1)
    if last_cell_atoms is not None:
        assert occupancy[-1] == last_cell_atoms
    wrapped = np.mod(stored.astype(np.float64), edges)
    expected = _pair_codes(
        cKDTree(wrapped, boxsize=edges).query_pairs(radius, output_type="ndarray"), len(stored)
    )
    cell = Cell.orthorhombic(box)
    for _ in range(rebuilds):
        manager = NeighborListManager(cell, cutoff=cutoff, skin=skin, backend=backend)
        pairs = np.asarray(manager.update(mx.array(stored)).pairs)
        codes = _pair_codes(pairs, len(stored))
        assert np.all(np.diff(codes) > 0), "a pair appears twice"
        # FP32 and FP64 may disagree only about pairs at the search radius itself.
        differing = np.setxor1d(codes, expected, assume_unique=True)
        delta = wrapped[differing // len(stored)] - wrapped[differing % len(stored)]
        delta -= edges * np.round(delta / edges)
        distance = np.linalg.norm(delta, axis=1)
        assert np.all(np.abs(distance - radius) < 1.0e-4), (
            f"{differing.size} pairs differ, the closest at {distance.min():.2f} A"
        )


def _cell_occupancy(positions, box, radius) -> np.ndarray:
    """Return atoms per grid cell for the grid that the tile builder uses."""

    grid = _bounded_spatial_grid(
        box,
        search_radius=radius,
        subdivision=DEFAULT_MLX_SPATIAL_CELL_SUBDIVISION,
        n_atoms=len(positions),
    )
    index = np.clip(np.floor(np.mod(positions, box) / box * grid).astype(int), 0, grid - 1)
    return np.bincount(np.ravel_multi_index(index.T, grid), minlength=int(np.prod(grid)))


def _pair_codes(pairs, atom_count) -> np.ndarray:
    """Return one sorted integer per unordered pair."""

    ordered = np.sort(np.asarray(pairs, dtype=np.int64), axis=1)
    return np.sort(ordered[:, 0] * atom_count + ordered[:, 1])
