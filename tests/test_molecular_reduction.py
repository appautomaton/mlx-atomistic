import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.md import (
    _prepare_barostat_topology,
    _strained_positions_from_topology,
    kinetic_pressure_tensor,
)
from mlx_atomistic.nonbonded import (
    _MoleculeReduction,
    diagonal_strain_virial,
    molecularly_strained_positions,
)


def test_interleaved_molecules_preserve_label_order_and_gradients():
    ids = np.array([2, 0, 3, 1, 2, 3, 2, 0], dtype=np.int32)
    positions = np.arange(3 * ids.size, dtype=np.float32).reshape(-1, 3)
    masses = np.arange(1, ids.size + 1, dtype=np.float32)
    members = [ids == i for i in range(4)]
    centers = np.stack([positions[m].mean(axis=0) for m in members])
    groups = _MoleculeReduction.from_ids(ids, dtype=mx.float32)
    np.testing.assert_array_equal(groups.centers_by_atom(mx.array(positions)), centers[ids])
    np.testing.assert_array_equal(groups.sums(mx.array(masses)), [masses[m].sum() for m in members])

    def weighted_sums(values):
        return mx.sum(groups.sums(values) * mx.arange(4, dtype=mx.float32))

    np.testing.assert_array_equal(mx.grad(weighted_sums)(mx.array(masses)), ids)
    virial = diagonal_strain_virial(
        mx.array(positions),
        Cell.cubic(32.0),
        lambda pos, cell: 0.5 * mx.sum(pos * pos),
        masses=mx.array(masses),
        molecule_ids=ids,
    )
    np.testing.assert_allclose(virial, -np.diag(np.sum(positions * centers[ids], axis=0)))


def test_barostat_uses_linear_storage_with_one_large_molecule_and_many_waters():
    ids = np.repeat(np.arange(7024, dtype=np.int32), [2489] + [3] * 7023)
    topology = _prepare_barostat_topology(
        ids, particle_count=ids.size, dtype=mx.float32, constraints=None
    )
    assert sum(group.size for group in topology.reduction.atom_groups) == ids.size
    positions = mx.array(np.random.default_rng(313).normal(size=(ids.size, 3)), dtype=mx.float32)
    kwargs = dict(source_cell=Cell.cubic(64.0), target_cell=Cell([64.2, 64.0, 64.0]), masses=None)
    prepared = _strained_positions_from_topology(positions, topology=topology, **kwargs)
    diagnostic = molecularly_strained_positions(positions, molecule_ids=ids, **kwargs)
    np.testing.assert_array_equal(prepared, diagnostic)


@pytest.mark.gpu
def test_metal_molecular_strain_and_pressure_replay(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    rng = np.random.default_rng(313)
    ids = np.repeat(np.arange(7024, dtype=np.int32), [2489] + [3] * 7023)
    rng.shuffle(ids)
    with mx.stream(mx.gpu):
        values = mx.array(rng.normal(size=(ids.size, 3)), dtype=mx.float32)
        masses = mx.array(rng.uniform(1.0, 16.0, size=ids.size), dtype=mx.float32)
        source = Cell.cubic(64.0)
        target = Cell([64.2, 64.0, 64.0])

        def evaluate():
            positions = molecularly_strained_positions(
                values, source_cell=source, target_cell=target, masses=masses, molecule_ids=ids
            )
            pressure = kinetic_pressure_tensor(values, masses, molecule_ids=ids)
            return np.asarray(positions).copy(), np.asarray(pressure).copy()

        original = evaluate()
        for _ in range(4):
            for result, expected in zip(evaluate(), original, strict=True):
                np.testing.assert_array_equal(result, expected)
