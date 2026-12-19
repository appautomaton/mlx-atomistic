"""Compare an analytic model on the full 5DFR graph with a float64 spatial oracle."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from scipy.spatial import cKDTree

from mlx_atomistic.benchmarks.dhfr_npt import validate_prepared_boundary
from mlx_atomistic.benchmarks.dhfr_npt_v2 import load_contract
from mlx_atomistic.core import Cell
from mlx_atomistic.mlip import MLIPForceTerm
from mlx_atomistic.neighbors import build_neighbor_list
from mlx_atomistic.prep.io import load_prepared_system

_CUTOFF = 5.0


def _energy(graph):
    i, j = graph.edge_index
    weight = graph.atomic_numbers[i] * graph.atomic_numbers[j] / 100.0
    envelope = 1.0 - mx.sum(graph.edge_vectors**2, axis=1) / _CUTOFF**2
    contributions = mx.where(graph.edge_mask, weight * envelope**3, 0.0)
    # Reduce in blocks to limit roundoff on the 100k-edge CPU sum.
    blocks = mx.pad(contributions, (0, -contributions.size % 128)).reshape((-1, 128))
    return 0.5 * mx.sum(mx.sum(blocks, axis=1))


@pytest.mark.data
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_dhfr_active_graph_and_gradient_match_independent_periodic_search(device, monkeypatch):
    prepared = Path("results/dhfr-npt-closure/prepared")
    if not prepared.is_dir():
        pytest.skip("requires the prepared v2 5DFR system")
    contract = load_contract()
    source = validate_prepared_boundary(prepared, contract)
    assert source["manifest_fingerprint"] == contract["provenance"]["source_manifest_fingerprint"]
    system = load_prepared_system(prepared)
    if device == "gpu" and not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", device)
    with mx.stream(mx.gpu if device == "gpu" else mx.cpu):
        _check_frames(system)


def _check_frames(system):
    z = {"C": 6, "H": 1, "N": 7, "O": 8, "S": 16}
    numbers = np.array([z[s] for s in system.symbols])
    solvent = system.residue_names == "HOH"
    active = np.flatnonzero(~solvent)[::-1]
    assert (len(numbers), len(active)) == (23558, 2489)
    xyz = system.positions.astype(np.float32)
    lengths = np.diag(system.cell_matrix).astype(np.float32)
    cell = Cell(lengths)
    term = MLIPForceTerm(_energy, numbers, _CUTOFF, active_indices=active)
    pairs = build_neighbor_list(
        mx.array(xyz), cell, cutoff=_CUTOFF, skin=1.0, backend="mlx_cell_pairs"
    ).pairs
    # A common translation wraps the region across the box. Relative motion
    # stays inside the list skin, so the same candidate array remains valid.
    delta = np.random.default_rng(313).uniform(-0.12, 0.12, xyz.shape).astype(np.float32)
    for pos in (xyz, np.mod(xyz + delta + lengths / 2, lengths)):
        graph = term.graph(mx.array(pos), cell, pairs)
        energy, forces = term.energy_forces(mx.array(pos), cell, pairs)
        local = pos[active].astype(np.float64)
        box = lengths.astype(np.float64)
        tree = cKDTree(np.mod(local, box), boxsize=box)
        i, j = tree.query_pairs(_CUTOFF, output_type="ndarray").T
        d = local[j] - local[i]
        d -= np.rint(d / box) * box
        src, dst = np.asarray(graph.edge_index)
        selected = np.asarray(graph.edge_mask)
        actual = (src * len(active) + dst)[selected]
        expected = np.r_[i * len(active) + j, j * len(active) + i]
        np.testing.assert_array_equal(np.sort(actual), np.sort(expected))
        np.testing.assert_allclose(
            graph.edge_vectors,
            local[dst] - local[src] + np.asarray(graph.edge_shifts) * box,
            atol=1e-5,
            rtol=0,
        )
        weight = numbers[active[i]] * numbers[active[j]] / 100
        t = 1.0 - np.sum(d**2, axis=-1) / _CUTOFF**2
        reference = np.zeros(pos.shape)
        pair_force = (-6 / _CUTOFF**2) * (weight * t**2)[:, None] * d
        np.add.at(reference, active[i], pair_force)
        np.add.at(reference, active[j], -pair_force)
        np.testing.assert_allclose(float(energy), np.sum(weight * t**3), rtol=3e-6)
        np.testing.assert_allclose(forces, reference, rtol=5e-6, atol=5e-6)
        np.testing.assert_array_equal(np.asarray(forces)[solvent], 0.0)
