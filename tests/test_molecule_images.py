"""Volume moves need molecules that are continuous across periodic boundaries."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.md as md_module
from mlx_atomistic._molecule_images import molecule_image_offsets
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
from mlx_atomistic.md import (
    CRescaleBarostat,
    LangevinThermostat,
    MonteCarloBarostat,
    SimulationConfig,
    simulate_npt,
)
from mlx_atomistic.simulation import Simulation

SIDE = 20.0
TRICLINIC = np.array([[12.0, 0.0, 0.0], [4.0, 11.0, 0.0], [-3.0, 2.0, 13.0]], dtype=np.float32)
# The nearest images of this bonded pair are 1.1 apart across the x face.
SPLIT = np.array([[19.7, 5.0, 5.0], [0.8, 5.0, 5.0]], dtype=np.float32)
WHOLE = SPLIT + np.array([[0.0, 0.0, 0.0], [SIDE, 0.0, 0.0]], dtype=np.float32)


@pytest.mark.parametrize("matrix", [np.diag([12.0] * 3), TRICLINIC], ids=["cubic", "triclinic"])
def test_wrapped_chain_wider_than_half_the_cell_is_rejoined(matrix):
    cell = Cell(np.asarray(matrix, dtype=np.float32))
    chain = np.array([1.0, 5.0, 5.0]) + np.arange(8)[:, None] * np.array([1.4, 0.3, -0.2])
    edges = np.stack([np.arange(7), np.arange(1, 8)], axis=1)
    # A continuous chain is accepted even though its ends are 10 apart.
    assert molecule_image_offsets(chain, edges, cell) is None

    wrapped = np.asarray(cell.wrap(mx.array(chain - [2.0, 0.0, 6.0], dtype=mx.float32)))
    offsets = molecule_image_offsets(wrapped, edges[::-1], cell, molecule_ids=np.zeros(8))
    np.testing.assert_array_equal(offsets[0], 0.0)
    rejoined = wrapped + offsets
    np.testing.assert_allclose(rejoined - rejoined[0], chain - chain[0], atol=2e-5)


def test_only_split_molecules_are_moved():
    cell = Cell.cubic(SIDE)
    positions = np.concatenate([WHOLE + [0.0, 3.0, 0.0], SPLIT, [[30.0, 1.0, 1.0]]])
    offsets = molecule_image_offsets(positions, [[0, 1], [2, 3]], cell)
    expected = np.zeros((5, 3))
    expected[3, 0] = SIDE
    np.testing.assert_allclose(offsets, expected, atol=1e-6)


def test_images_that_bonds_cannot_define_are_refused():
    cell = Cell.cubic(6.0)
    ring = np.array([[0.2 + 1.5 * i, 1.0, 1.0] for i in range(4)])
    with pytest.raises(ValueError, match="bonded to its own periodic image"):
        molecule_image_offsets(ring, [[0, 1], [1, 2], [2, 3], [3, 0]], cell)

    # A finite ring that crosses a face closes consistently.
    square = np.array([[5.5, 1.0, 1.0], [0.9, 1.0, 1.0], [0.9, 2.4, 1.0], [5.5, 2.4, 1.0]])
    offsets = molecule_image_offsets(square, [[0, 1], [1, 2], [2, 3], [3, 0]], cell)
    np.testing.assert_allclose(offsets[:, 0], [0.0, 6.0, 6.0, 0.0], atol=1e-6)

    pairs = np.array([[5.8, 1.0, 1.0], [0.4, 1.0, 1.0], [2.0, 1.0, 1.0], [3.0, 1.0, 1.0]])
    edges = [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="molecule 0 is split .* no bond or constraint connects"):
        molecule_image_offsets(pairs, edges, cell, molecule_ids=np.zeros(4))
    assert molecule_image_offsets(pairs, edges, cell, molecule_ids=[0, 0, 1, 1]) is not None
    # Unconnected parts keep the caller's placement when nothing is split.
    pairs[1, 0] += 6.0
    assert molecule_image_offsets(pairs, edges, cell, molecule_ids=np.zeros(4)) is None


def test_equally_near_images_keep_the_callers_choice():
    for x in (4.0, -2.0):
        positions = np.array([[1.0, 1.0, 1.0], [x, 1.0, 1.0]])
        assert molecule_image_offsets(positions, [[0, 1]], Cell.cubic(6.0)) is None


def _bond_length(positions, cell):
    delta = mx.array(positions[1] - positions[0])
    return float(mx.linalg.norm(cell.minimum_image(delta)))


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("barostat", [MonteCarloBarostat, CRescaleBarostat])
def test_split_and_whole_molecules_have_the_same_npt_trajectory(barostat, constrained):
    if constrained:
        terms = NonbondedPotential([1.0] * 2, [0.0] * 2, [0.0] * 2, cutoff=2.5)
        constraints = DistanceConstraints([(0, 1)], distances=1.1)
    else:
        terms, constraints = HarmonicBondPotential([[0, 1]], [500.0], [1.1]), None

    def run(positions):
        return simulate_npt(
            positions,
            np.array([[0.3, 0.1, 0.0], [0.3, -0.1, 0.0]], dtype=np.float32),
            cell=Cell.cubic(SIDE),
            force_terms=terms,
            constraints=constraints,
            molecule_ids=[0, 0],
            config=SimulationConfig(steps=12, dt=1e-3, sample_interval=4, diagnostic_interval=1),
            thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=3),
            barostat=barostat(temperature=1.0, pressure=1e-4, interval=2, seed=5),
        )

    split, whole = run(SPLIT), run(WHOLE)
    assert float(whole.final_cell.lengths[0]) != SIDE
    np.testing.assert_allclose(split.final_cell.matrix, whole.final_cell.matrix, rtol=1e-6)
    np.testing.assert_allclose(
        split.production.total_energy, whole.production.total_energy, atol=2e-3
    )
    lengths = [
        _bond_length(np.asarray(run.final_state.positions), run.final_cell)
        for run in (split, whole)
    ]
    assert lengths[0] == pytest.approx(lengths[1], abs=2e-5)
    if constrained:
        assert lengths[0] == pytest.approx(1.1, abs=1e-4)
        assert float(mx.max(split.production.constraint_max_error)) < 1e-4


def _session(positions, **kwargs):
    return Simulation(
        positions,
        np.zeros((2, 3), dtype=np.float32),
        cell=Cell.cubic(SIDE),
        force_terms=HarmonicBondPotential([[0, 1]], [50.0], [1.3]),
        barostat=MonteCarloBarostat(temperature=1.0, pressure=1e-4, interval=5, seed=5),
        molecule_ids=[0, 0],
        **kwargs,
    )


def test_sessions_rejoin_molecules_at_every_coordinate_entry():
    def extent(session):
        positions = np.asarray(session.state.positions)
        return abs(positions[1, 0] - positions[0, 0])

    session = _session(SPLIT)
    assert extent(session) == pytest.approx(1.1, abs=1e-5)
    # The minimizer returns wrapped atoms.
    result = session.minimize(max_steps=5, step_size=1e-3)
    assert np.ptp(np.asarray(result.positions)[:, 0]) > 10.0
    assert 1.1 < extent(session) < 1.4
    session._carry.update_state(positions=SPLIT)
    assert extent(session) == pytest.approx(1.1, abs=1e-5)


def test_bond_graph_is_read_at_entry_and_not_per_step(monkeypatch):
    calls = []

    def counted(*args, **kwargs):
        calls.append(molecule_image_offsets(*args, **kwargs))
        return calls[-1]

    monkeypatch.setattr(md_module, "molecule_image_offsets", counted)
    session = _session(WHOLE)
    assert calls == [None]
    session.run(12)
    session.run(8)
    assert session.summary()["barostat_attempts"] == 4
    assert calls == [None]

    simulate_npt(
        WHOLE,
        np.zeros((2, 3), dtype=np.float32),
        cell=Cell.cubic(SIDE),
        force_terms=HarmonicBondPotential([[0, 1]], [50.0], [1.3]),
        molecule_ids=[0, 0],
        config=SimulationConfig(steps=20, dt=1e-3, sample_interval=5),
        barostat=MonteCarloBarostat(temperature=1.0, pressure=1e-4, interval=5, seed=5),
    )
    assert calls == [None, None]


def test_continuous_coordinates_are_not_copied_or_changed():
    positions = mx.array(WHOLE)
    topology = md_module._prepare_barostat_topology(
        [0, 0], particle_count=2, dtype=mx.float32, constraints=None
    )
    result = md_module._continuous_molecule_positions(
        positions,
        cell=Cell.cubic(SIDE),
        force_terms=(HarmonicBondPotential([[0, 1]], [1.0], [1.1]),),
        constraints=None,
        topology=topology,
    )
    assert result is positions
