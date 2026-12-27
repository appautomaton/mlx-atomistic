"""A shared neighbor list must cover every interaction it replaces."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import force_evaluation
from mlx_atomistic.charmm_terms import CHARMMForceSwitchNonbondedPotential
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import (
    CoulombPotential,
    HarmonicBondPotential,
    NonbondedPotential,
    PairRestrictedNonbondedPotential,
)
from mlx_atomistic.gbsa import GBSAForcePotential
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    SimulationConfig,
    simulate_npt,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.neb import NEBConfig, run_neb
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.simulation import Simulation
from mlx_atomistic.steering import simulate_steered_nvt

SIDE = 20.0
CUTOFF = 7.0
SIGMA = 3.0
EPSILON = 0.5
POSITIONS = np.array([[1.0, 5.0, 5.0], [6.0, 5.0, 5.0]], dtype=np.float32)
VELOCITIES = np.zeros_like(POSITIONS)
# Unshifted 12-6 energy at a separation of 5.
PAIR_ENERGY = 4.0 * EPSILON * ((SIGMA / 5.0) ** 12 - (SIGMA / 5.0) ** 6)


def _lj(cutoff=CUTOFF):
    return LennardJonesPotential(epsilon=EPSILON, sigma=SIGMA, cutoff=cutoff, shift=False)


def _manager(cutoff, side=SIDE):
    return NeighborListManager(Cell.cubic(side), cutoff, skin=0.25)


def _config(steps=1):
    return SimulationConfig(steps=steps, dt=1e-4)


def _nve(cell, terms, manager):
    return simulate_nve(
        POSITIONS,
        VELOCITIES,
        cell=cell,
        force_terms=terms,
        neighbor_manager=manager,
        config=_config(),
    )


def _nvt(cell, terms, manager):
    return simulate_nvt(
        POSITIONS,
        VELOCITIES,
        cell=cell,
        force_terms=terms,
        neighbor_manager=manager,
        config=_config(),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0),
    )


def _npt(cell, terms, manager):
    return simulate_npt(
        POSITIONS,
        VELOCITIES,
        cell=cell,
        force_terms=terms,
        neighbor_manager=manager,
        config=_config(),
        thermostat=LangevinThermostat(temperature=1.0, friction=1.0),
        barostat=MonteCarloBarostat(temperature=1.0, pressure=1.0, interval=5),
    )


def _steered(cell, terms, manager):
    return simulate_steered_nvt(
        POSITIONS,
        VELOCITIES,
        ligand_indices=[1],
        direction=[1.0, 0.0, 0.0],
        target_start=6.0,
        target_velocity=0.0,
        k=1.0,
        cell=cell,
        force_terms=terms,
        neighbor_manager=manager,
        config=_config(),
    )


def _minimize(cell, terms, manager):
    return minimize_energy(
        POSITIONS, terms, cell=cell, neighbor_manager=manager, max_steps=1
    )


def _neb(cell, terms, manager):
    images = np.stack([POSITIONS, POSITIONS + [[0, 0, 0], [0.1, 0, 0]], POSITIONS])
    return run_neb(
        images, terms, cell=cell, neighbor_manager=manager, config=NEBConfig(max_steps=1)
    )


def _session(cell, terms, manager):
    return Simulation(
        POSITIONS, VELOCITIES, cell=cell, force_terms=terms, neighbor_manager=manager
    )


def _ase(cell, terms, manager):
    ase = pytest.importorskip("ase")
    from mlx_atomistic.ase import MLXCalculator

    atoms = ase.Atoms("Ar2", positions=POSITIONS, cell=[SIDE] * 3, pbc=cell is not None)
    atoms.calc = MLXCalculator.from_force_terms(terms, neighbor_manager=manager)
    return atoms.get_potential_energy()


@pytest.mark.parametrize(
    "consumer", [_nve, _nvt, _npt, _steered, _minimize, _neb, _session, _ase]
)
def test_every_consumer_refuses_a_short_list_before_using_it(monkeypatch, consumer):
    def fail(*args, **kwargs):
        pytest.fail("a list that omits interactions was built")

    monkeypatch.setattr(NeighborListManager, "update", fail)
    monkeypatch.setattr(NeighborListManager, "rebuild", fail)
    # A transient skin that reaches the pair does not extend the guaranteed radius.
    manager = NeighborListManager(Cell.cubic(SIDE), 4.0, skin=3.5)
    with pytest.raises(ValueError, match=r"lj requires a neighbor manager with cutoff >= 7.0"):
        consumer(Cell.cubic(SIDE), _lj(), manager)


@pytest.mark.parametrize("consumer", [_nve, _nvt, _npt, _steered, _minimize, _neb, _session])
def test_every_consumer_refuses_a_list_from_another_cell(consumer):
    with pytest.raises(ValueError, match="must share a periodic cell"):
        consumer(Cell.cubic(SIDE), _lj(), _manager(CUTOFF, side=2 * SIDE))


@pytest.mark.parametrize("manager_cutoff", [None, CUTOFF, CUTOFF * (1 - 1e-9), 8.5])
def test_sufficient_lists_and_all_pairs_give_the_analytic_energy(manager_cutoff):
    manager = None if manager_cutoff is None else _manager(manager_cutoff)
    result = _nvt(Cell.cubic(SIDE), _lj(), manager)
    assert float(result.potential_energy[0]) == pytest.approx(PAIR_ENERGY, rel=1e-6)


def _boundary_case(name):
    """Return a pair just inside the force cutoff that a nearly equal list omits."""

    if name == "radius":
        x, listed_side, listed_cutoff = 7.999998, SIDE, 6.999995
        return np.array([[1.0, 5.0, 5.0], [x, 5.0, 5.0]], np.float32), listed_side, listed_cutoff
    # The nearest image is 6.99999 away in the cell and 7.0000076 in the listed cell.
    return np.array([[0.0, 5.0, 5.0], [13.00001, 5.0, 5.0]], np.float32), 20.000018, CUTOFF


@pytest.mark.parametrize("case", ["radius", "cell"])
def test_nearly_equal_lists_that_omit_a_boundary_pair_are_refused(case):
    positions, listed_side, listed_cutoff = _boundary_case(case)
    cell, listed = Cell.cubic(SIDE), Cell.cubic(listed_side)
    manager = NeighborListManager(listed, listed_cutoff, skin=0.0)
    assert manager.update(positions).pairs.shape[0] == 0
    energy, _ = _lj().energy_forces(mx.array(positions), cell)
    assert float(energy) == pytest.approx(-0.01232, abs=1e-5)
    # Both differences are below one part in a million.
    assert abs(listed_side / SIDE - 1) < 1e-6 and abs(listed_cutoff / CUTOFF - 1) < 1e-6
    with pytest.raises(ValueError, match="cutoff >= 7.0|share a periodic cell"):
        minimize_energy(positions, _lj(), cell=cell, neighbor_manager=manager, max_steps=1)


def test_next_representable_radius_and_cell_are_distinct():
    shorter = float(np.nextafter(np.float32(CUTOFF), np.float32(0.0)))
    with pytest.raises(ValueError, match="cutoff >= 7.0"):
        _session(Cell.cubic(SIDE), _lj(), _manager(shorter))
    wider = float(np.nextafter(np.float32(SIDE), np.float32(np.inf)))
    with pytest.raises(ValueError, match="share a periodic cell"):
        _session(Cell.cubic(SIDE), _lj(), _manager(CUTOFF, side=wider))


@pytest.mark.parametrize("angstrom", [9.1, 9.0, 11.0, 12.3])
def test_unit_converted_radii_and_cells_are_accepted(angstrom):
    # Prepared systems keep the PME radius in float32 beside a float64 LJ cutoff.
    for radius in (angstrom / 10.0 * 10.0, float(np.float32(angstrom))):
        cell = Cell.cubic(40.0)
        listed = Cell(np.full(3, 4.0) * 10.0)
        manager = NeighborListManager(listed, angstrom, skin=0.25)
        assert _session(cell, _lj(cutoff=radius), manager) is not None


def test_ase_uses_all_pairs_for_a_nearly_equal_listed_cell():
    ase = pytest.importorskip("ase")
    from mlx_atomistic.ase import MLXCalculator

    positions, listed_side, _ = _boundary_case("cell")
    manager = NeighborListManager(Cell.cubic(listed_side), CUTOFF, skin=0.0)
    energies = []
    for neighbor_manager in (manager, None):
        atoms = ase.Atoms("Ar2", positions=positions, cell=[SIDE] * 3, pbc=True)
        atoms.calc = MLXCalculator.from_force_terms(_lj(), neighbor_manager=neighbor_manager)
        energies.append(atoms.get_potential_energy())
    assert energies[0] == energies[1] != 0.0


def test_each_term_sharing_the_list_is_checked():
    coulomb = CoulombPotential(charges=[1.0, -1.0], cutoff=8.0)
    with pytest.raises(ValueError, match="coulomb requires .* cutoff >= 8.0"):
        _nvt(Cell.cubic(SIDE), [_lj(), coulomb], _manager(CUTOFF))
    result = _nvt(Cell.cubic(SIDE), [_lj(), coulomb], _manager(8.0))
    assert float(result.potential_energy[0]) == pytest.approx(PAIR_ENERGY - 0.2, rel=1e-6)


def test_one_unbounded_term_refuses_the_list_shared_with_bounded_terms():
    coulomb = CoulombPotential(charges=[1.0, -1.0])
    for terms in ([_lj(), coulomb], [coulomb, _lj()]):
        with pytest.raises(ValueError, match="coulomb has no finite interaction cutoff"):
            _nvt(Cell.cubic(SIDE), terms, _manager(CUTOFF))
    result = _nvt(Cell.cubic(SIDE), [_lj(), coulomb], None)
    assert float(result.potential_energy[0]) == pytest.approx(PAIR_ENERGY - 0.2, rel=1e-6)


@pytest.mark.parametrize(
    "term",
    [
        _lj(cutoff=None),
        CoulombPotential(charges=[1.0, -1.0]),
        NonbondedPotential([SIGMA] * 2, [EPSILON] * 2, [0.0] * 2, cutoff=None, lj_shift=False),
        GBSAForcePotential(charges=[1.0, -1.0], radius=[1.5, 1.5], scale=[0.8, 0.8]),
    ],
    ids=["lj", "coulomb", "nonbonded", "gbsa"],
)
def test_unbounded_terms_refuse_a_list_but_keep_all_pairs(term):
    cell = Cell.cubic(SIDE)
    with pytest.raises(ValueError, match="no finite interaction cutoff"):
        _nvt(cell, term, _manager(9.0))
    expected, _ = term.energy_forces(mx.array(POSITIONS), cell)
    result = _nvt(cell, term, None)
    assert float(result.potential_energy[0]) == pytest.approx(float(expected), rel=1e-6)


def test_required_radius_follows_the_interaction_model():
    pme = {"electrostatics": "pme", "cutoff": 6.0}
    arrays = ([SIGMA] * 2, [EPSILON] * 2, [1.0, -1.0])
    wide = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.4, real_cutoff=8.0)
    implicit = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.4)
    assert NonbondedPotential(*arrays, **pme, pme_config=wide).required_neighbor_cutoff == 8.0
    assert NonbondedPotential(*arrays, **pme, pme_config=implicit).required_neighbor_cutoff == 6.0
    ewald = NonbondedPotential(*arrays, cutoff=6.0, electrostatics="ewald_reference")
    # Ewald reference evaluation refuses every pair list on its own.
    assert ewald.required_neighbor_cutoff is None
    switched = CHARMMForceSwitchNonbondedPotential(*arrays, cutoff=9.0, switch_distance=8.0)
    assert switched.required_neighbor_cutoff == 9.0


def test_terms_with_their_own_pairs_do_not_constrain_the_list():
    bond = HarmonicBondPotential([[0, 1]], [1.0], [5.0])
    restricted = PairRestrictedNonbondedPotential(
        NonbondedPotential([SIGMA] * 2, [EPSILON] * 2, [0.0] * 2, cutoff=CUTOFF, lj_shift=False),
        pairs=[[0, 1]],
    )
    result = _nvt(Cell.cubic(SIDE), [bond, restricted], _manager(4.0))
    assert float(result.potential_energy[0]) == pytest.approx(PAIR_ENERGY, rel=1e-6)


def test_open_boundaries_can_use_a_periodic_search():
    # The nearest image is 5 apart, but the direct separation of 15 is outside the cutoff.
    positions = np.array([[1.0, 5.0, 5.0], [16.0, 5.0, 5.0], [6.0, 5.0, 5.0]], dtype=np.float32)
    result = simulate_nvt(
        positions,
        np.zeros_like(positions),
        force_terms=_lj(),
        neighbor_manager=_manager(CUTOFF),
        config=_config(),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0),
    )
    assert float(result.potential_energy[0]) == pytest.approx(PAIR_ENERGY, rel=1e-6)


def test_volume_moves_do_not_repeat_the_cell_comparison(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("a cell already bound to the list was read again")

    cell = Cell.cubic(SIDE)
    manager = NeighborListManager(cell, CUTOFF, skin=0.25)
    # Later segments may compare radii, but must not read either cell again.
    reads = SimpleNamespace(
        float32=np.float32, isfinite=np.isfinite, asarray=fail, array_equal=fail
    )
    monkeypatch.setattr(force_evaluation, "np", reads)
    result = simulate_npt(
        POSITIONS,
        VELOCITIES,
        cell=cell,
        force_terms=_lj(),
        neighbor_manager=manager,
        config=_config(steps=6),
        thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=3),
        barostat=MonteCarloBarostat(temperature=1.0, pressure=1e-4, interval=1, seed=5),
    )
    assert result.barostat_accepted > 0
    np.testing.assert_array_equal(manager.cell.matrix, result.final_cell.matrix)
