from collections import Counter
from dataclasses import replace
from functools import partial

import mlx.core as mx
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import mlx_atomistic.md as md_module
from mlx_atomistic._md_langevin import _LangevinBlockExecutor
from mlx_atomistic.charmm_terms import CHARMMForceSwitchNonbondedPotential
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import (
    HarmonicBondPotential,
    NonbondedPotential,
    PositionalRestraintPotential,
)
from mlx_atomistic.initialize import fcc_lattice, thermal_velocities
from mlx_atomistic.md import (
    LangevinThermostat,
    LennardJonesPotential,
    MonteCarloBarostat,
    NoseHooverThermostat,
    SimulationConfig,
    _diagnostic_cutoff_strain_pairs,
    _evaluate_force_terms,
    _ForceEvaluationRequest,
    _select_langevin_block_route,
    simulate_npt,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology
from tests.helpers.metal import metal_device


def _small_system():
    positions = np.array(
        [[1.0, 1.0, 1.0], [2.2, 1.0, 1.0], [1.0, 2.2, 1.0], [2.2, 2.2, 1.0]],
        dtype=np.float32,
    )
    velocities = np.array(
        [[0.02, 0.0, 0.0], [-0.01, 0.01, 0.0], [0.0, -0.02, 0.0], [0.0, 0.01, 0.01]],
        dtype=np.float32,
    )
    return positions, velocities, Cell.cubic(6.0), LennardJonesPotential(cutoff=2.5)


class _DemandCountingTerm:
    name = "demand_counting"
    supports_virial = True
    analytic_virial_supported = True

    def __init__(self):
        self.calls = []
        self.pair_candidates = []

    def _runtime_forces(self, positions, *, cell=None, pairs=None):
        del cell
        self.pair_candidates.append(pairs)
        self.calls.append("forces")
        return mx.zeros_like(positions)

    def _runtime_energy(self, positions, *, cell=None, pairs=None):
        del cell
        self.pair_candidates.append(pairs)
        self.calls.append("energy")
        return mx.sum(positions * 0.0)

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell
        self.pair_candidates.append(pairs)
        self.calls.append("energy_forces")
        return mx.sum(positions * 0.0), mx.zeros_like(positions)

    def energy_forces_with_components(self, positions, cell=None, pairs=None):
        del cell
        self.pair_candidates.append(pairs)
        self.calls.append("diagnostic")
        energy = mx.sum(positions * 0.0)
        return energy, mx.zeros_like(positions), {"zero": energy}

    def analytic_virial_tensor(
        self,
        positions,
        *,
        cell=None,
        pairs=None,
        masses=None,
        molecule_ids=None,
    ):
        del cell, masses, molecule_ids
        self.pair_candidates.append(pairs)
        self.calls.append("virial")
        return mx.zeros((3, 3), dtype=positions.dtype)


@pytest.mark.parametrize(
    ("evaluation_request", "expected_calls"),
    [
        (_ForceEvaluationRequest("forces"), ["forces"]),
        (_ForceEvaluationRequest("energy_forces"), ["energy_forces"]),
        (_ForceEvaluationRequest("energy"), ["energy"]),
        (
            _ForceEvaluationRequest("diagnostic", virial_mode="analytic"),
            ["diagnostic", "virial"],
        ),
    ],
)
def test_internal_force_evaluation_dispatches_exact_requested_mode(
    evaluation_request,
    expected_calls,
):
    term = _DemandCountingTerm()
    positions = mx.zeros((2, 3), dtype=mx.float32)

    result = _evaluate_force_terms(
        positions,
        (term,),
        request=evaluation_request,
        cell=Cell.cubic(6.0),
        pairs=None,
    )

    assert term.calls == expected_calls
    assert (result.energy is not None) == (
        evaluation_request.mode in {"energy_forces", "energy", "diagnostic"}
    )
    assert (result.forces is not None) == (
        evaluation_request.mode in {"forces", "energy_forces", "diagnostic"}
    )
    assert (result.virial is not None) == (evaluation_request.mode == "diagnostic")


def test_diagnostic_cutoff_strain_pairs_require_complete_verlet_margin():
    positions, _, cell, _ = _small_system()
    manager = NeighborListManager(
        cell,
        cutoff=2.5,
        skin=0.4,
        backend="mlx_cell_pairs",
    )
    neighbor_list = manager.update(positions)

    assert (
        _diagnostic_cutoff_strain_pairs(
            manager,
            neighbor_list,
            cell,
        )
        is neighbor_list.interactions
    )

    manager.updates_since_check = 1
    assert _diagnostic_cutoff_strain_pairs(manager, neighbor_list, cell) is None
    manager.updates_since_check = 0
    assert (
        _diagnostic_cutoff_strain_pairs(
            manager,
            neighbor_list,
            Cell.cubic(7.0),
        )
        is None
    )

    manager.last_max_displacement = 0.2
    assert (
        _diagnostic_cutoff_strain_pairs(
            manager,
            neighbor_list,
            cell,
        )
        is None
    )


def test_internal_analytic_diagnostic_uses_one_combined_owner():
    class CombinedDiagnosticTerm(_DemandCountingTerm):
        def _runtime_energy_forces_with_components_virial(
            self,
            positions,
            cell=None,
            pairs=None,
            *,
            masses=None,
            molecule_ids=None,
        ):
            del cell, pairs, masses, molecule_ids
            self.calls.append("combined_diagnostic")
            energy = mx.sum(positions * 0.0)
            return (
                energy,
                mx.zeros_like(positions),
                {"zero": energy},
                mx.zeros((3, 3), dtype=positions.dtype),
            )

    term = CombinedDiagnosticTerm()
    result = _evaluate_force_terms(
        mx.zeros((2, 3), dtype=mx.float32),
        (term,),
        request=_ForceEvaluationRequest(
            "diagnostic",
            virial_mode="analytic",
        ),
        cell=Cell.cubic(6.0),
        pairs=mx.array([[0, 1]], dtype=mx.int32),
    )

    assert term.calls == ["combined_diagnostic"]
    assert result.optimized_terms == 1
    assert result.fallback_terms == 0
    assert result.virial is not None


def test_internal_analytic_diagnostic_uses_proven_cutoff_strain_pairs():
    class ReusedPairDiagnosticTerm(_DemandCountingTerm):
        def _runtime_energy_forces_with_components_virial_reusing_pairs(
            self,
            positions,
            cell=None,
            pairs=None,
            *,
            masses=None,
            molecule_ids=None,
            cutoff_strain_pairs=None,
        ):
            del cell, pairs, masses, molecule_ids
            self.calls.append(("reused_diagnostic", cutoff_strain_pairs))
            energy = mx.sum(positions * 0.0)
            return (
                energy,
                mx.zeros_like(positions),
                {"zero": energy},
                mx.zeros((3, 3), dtype=positions.dtype),
            )

    term = ReusedPairDiagnosticTerm()
    strain_pairs = mx.array([[0, 1]], dtype=mx.int32)
    result = _evaluate_force_terms(
        mx.zeros((2, 3), dtype=mx.float32),
        (term,),
        request=_ForceEvaluationRequest(
            "diagnostic",
            virial_mode="analytic",
        ),
        cell=Cell.cubic(6.0),
        pairs=strain_pairs,
        cutoff_strain_pairs=strain_pairs,
    )

    assert len(term.calls) == 1
    assert term.calls[0][0] == "reused_diagnostic"
    assert term.calls[0][1] is strain_pairs
    assert result.optimized_terms == 1
    assert result.fallback_terms == 0


@pytest.mark.parametrize("mode", ["forces", "energy"])
def test_internal_force_evaluation_falls_back_when_private_hook_declines(mode):
    class DecliningTerm:
        name = "declining"

        def __init__(self):
            self.calls = []

        def _runtime_forces(self, positions, *, cell=None, pairs=None):
            del positions, cell, pairs
            self.calls.append("private_forces")
            return NotImplemented

        def _runtime_energy(self, positions, *, cell=None, pairs=None):
            del positions, cell, pairs
            self.calls.append("private_energy")
            return NotImplemented

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            self.calls.append("energy_forces")
            return mx.sum(positions * 0.0), mx.zeros_like(positions)

    term = DecliningTerm()
    result = _evaluate_force_terms(
        mx.zeros((2, 3), dtype=mx.float32),
        (term,),
        request=_ForceEvaluationRequest(mode),
        cell=None,
        pairs=mx.array([[0, 1]], dtype=mx.int32),
    )

    assert term.calls == [f"private_{mode}", "energy_forces"]
    assert result.optimized_terms == 0
    assert result.fallback_terms == 1


def test_nvt_ordinary_steps_request_forces_and_boundaries_request_diagnostics():
    term = _DemandCountingTerm()
    positions = np.zeros((2, 3), dtype=np.float32)
    cell = Cell.cubic(6.0)

    simulate_nvt(
        positions,
        np.zeros_like(positions),
        cell=cell,
        force_terms=term,
        neighbor_manager=NeighborListManager(
            cell,
            cutoff=2.5,
            skin=0.4,
            backend="mlx_cell_tiles",
        ),
        config=SimulationConfig(
            dt=0.001,
            steps=3,
            sample_interval=3,
            diagnostic_interval=3,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=3,
        ),
    )

    assert term.calls == ["diagnostic", "forces", "forces", "diagnostic"]
    assert term.pair_candidates
    assert all(isinstance(pairs, mx.array) for pairs in term.pair_candidates)


def test_langevin_thermostat_validation():
    with pytest.raises(ValueError, match="temperature"):
        LangevinThermostat(temperature=-1.0)
    with pytest.raises(ValueError, match="friction"):
        LangevinThermostat(friction=-1.0)


def test_langevin_zero_force_carries_thermostatted_velocity():
    """A zero-force Langevin step must retain its stochastic velocity kick."""

    positions = np.zeros((8, 3), dtype=np.float32)
    result = simulate_nvt(
        positions,
        np.zeros_like(positions),
        masses=np.ones(8, dtype=np.float32),
        force_terms=_DemandCountingTerm(),
        config=SimulationConfig(
            dt=0.01,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(
            temperature=1.0,
            friction=1.0,
            seed=13,
        ),
    )

    final_positions = np.asarray(result.final_state.positions)
    final_velocities = np.asarray(result.final_state.velocities)
    assert float(np.asarray(result.temperature)[-1]) > 0.0
    np.testing.assert_allclose(
        final_velocities,
        2.0 * (final_positions - positions) / 0.01,
        rtol=1.0e-6,
        atol=1.0e-7,
    )


def test_constrained_langevin_matches_rattle_baoab_ordering():
    """A forced constrained step follows the complete RATTLE BAOAB sequence."""

    class ConstantForce:
        def __init__(self, forces):
            self.forces = mx.array(forces, dtype=mx.float32)

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            return -mx.sum(positions * self.forces), self.forces

    dt = 0.1
    positions = mx.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=mx.float32)
    velocities = mx.array([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]], dtype=mx.float32)
    masses = mx.ones((2,), dtype=mx.float32)
    forces = mx.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=mx.float32)
    constraints = DistanceConstraints([(0, 1)], distances=[1.0], max_iterations=8)

    velocity_half = velocities + 0.5 * dt * forces / masses[:, None]
    predicted_positions = positions + dt * velocity_half
    expected_positions, _ = constraints.apply_position_step(
        positions,
        predicted_positions,
        masses,
    )
    velocity_after_drift = velocity_half + (
        expected_positions - predicted_positions
    ) / dt
    velocity_after_drift = constraints.apply_velocities(
        expected_positions,
        velocity_after_drift,
        masses,
    )
    expected_velocities = velocity_after_drift + 0.5 * dt * forces / masses[:, None]
    expected_velocities = constraints.apply_velocities(
        expected_positions,
        expected_velocities,
        masses,
    )

    result = simulate_nvt(
        positions,
        velocities,
        masses=masses,
        force_terms=ConstantForce(forces),
        constraints=constraints,
        config=SimulationConfig(
            dt=dt,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=19,
        ),
    )

    np.testing.assert_allclose(
        np.asarray(result.final_state.positions),
        np.asarray(expected_positions),
        rtol=0.0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        np.asarray(result.final_state.velocities),
        np.asarray(expected_velocities),
        rtol=0.0,
        atol=1.0e-7,
    )


def test_cpu_constrained_nvt_never_submits_force_graph_asynchronously(monkeypatch):
    """The CPU correctness route never enters the Metal-only async fast path."""

    positions, velocities, cell, potential = _small_system()
    constraints = DistanceConstraints([(0, 1)], distances=[1.2], max_iterations=8)
    manager = NeighborListManager(
        cell,
        cutoff=2.5,
        skin=0.4,
        check_interval=1,
        backend="periodic_cell_list",
    )
    submissions = []
    monkeypatch.setattr(mx, "async_eval", lambda *values: submissions.append(values))

    simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        neighbor_manager=manager,
        constraints=constraints,
        config=SimulationConfig(
            dt=0.001,
            steps=3,
            sample_interval=3,
            diagnostic_interval=3,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(temperature=1.0, friction=0.2, seed=5),
    )

    assert submissions == []


def test_nose_hoover_thermostat_validation():
    with pytest.raises(ValueError, match="temperature"):
        NoseHooverThermostat(temperature=0.0)
    with pytest.raises(ValueError, match="relaxation_time"):
        NoseHooverThermostat(relaxation_time=0.0)
    with pytest.raises(ValueError, match="thermal_mass"):
        NoseHooverThermostat(thermal_mass=-1.0)


def _batched_fcc_system(n=256):
    positions, cell = fcc_lattice(n, density=0.8)
    velocities = thermal_velocities(n, temperature=1.0, seed=7)
    return (
        np.asarray(positions, dtype=np.float32),
        np.asarray(velocities, dtype=np.float32),
        cell,
        LennardJonesPotential(cutoff=2.5),
    )


def test_block_route_requires_a_supported_langevin_run():
    cell = Cell.cubic(6.0)
    config = SimulationConfig(steps=10, block_size=8)
    supported = {
        "force_terms": (LennardJonesPotential(cutoff=2.5),),
        "positions": mx.zeros((2, 3)),
        "cell": cell,
        "thermostat": LangevinThermostat(temperature=1.0, friction=0.5, seed=1),
        "neighbor_manager": NeighborListManager(cell, cutoff=2.5, skin=1.0),
        "constraints": None,
    }

    def select(config=config, **changes):
        route = _select_langevin_block_route(config, **{**supported, **changes})
        return route.block_size, route.fallback_reason

    assert select() == (8, None)
    # A block size of one is the per-step path, so nothing was declined.
    assert select(replace(config, block_size=1)) == (1, None)
    for reason, changes in (
        ("no periodic neighbor manager", {"neighbor_manager": None}),
        ("thermostat", {"thermostat": NoseHooverThermostat(temperature=1.0)}),
        ("constraints", {"constraints": DistanceConstraints([(0, 1)], distances=1.0)}),
        ("runtime profile", {"config": replace(config, runtime_profile=True)}),
        (
            "center-of-mass motion removal",
            {"config": replace(config, center_of_mass_motion_interval=1)},
        ),
    ):
        assert select(**changes) == (1, reason)


def test_nvt_center_of_mass_motion_uses_global_step_schedule():
    positions = np.asarray([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype=np.float32)
    velocities = np.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    masses = np.asarray([1.0, 2.0], dtype=np.float32)

    result = simulate_nvt(
        positions,
        velocities,
        masses=masses,
        force_terms=LennardJonesPotential(epsilon=0.0, cutoff=None),
        config=SimulationConfig(
            dt=0.001,
            steps=3,
            initial_step=1,
            initial_time=0.001,
            sample_interval=1,
            diagnostic_interval=1,
            center_of_mass_motion_interval=3,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
    )

    sampled = np.asarray(result.sampled_velocities)
    np.testing.assert_allclose(sampled[1], velocities, atol=1.0e-7)
    momentum_at_step_3 = np.sum(sampled[2] * masses[:, None], axis=0)
    momentum_at_step_4 = np.sum(sampled[3] * masses[:, None], axis=0)
    np.testing.assert_allclose(momentum_at_step_3, np.zeros(3), atol=1.0e-7)
    np.testing.assert_allclose(momentum_at_step_4, np.zeros(3), atol=1.0e-7)


@pytest.mark.parametrize("block_size", [4, 16])
def test_batched_langevin_matches_per_step(block_size):
    """The compiled batched-block fast path must reproduce the per-step loop.

    Same seed + same Langevin substep arithmetic => the batched trajectory
    matches the per-step loop to floating-point precision (the only differences
    are summation-order ULPs from the larger skin's neighbor list, the same class
    of difference as changing the rebuild interval). Sampling/diagnostic cadences
    here are deliberately NOT multiples of block_size to exercise boundary
    capping.
    """
    positions, velocities, cell, potential = _batched_fcc_system()

    def run(bs, skin):
        manager = NeighborListManager(
            cell, cutoff=2.5, skin=skin, check_interval=1, backend="mlx_cell_pairs"
        )
        config = SimulationConfig(
            dt=0.002, steps=120, sample_interval=30, diagnostic_interval=30,
            evaluation_interval=25, block_size=bs,
        )
        return simulate_nvt(
            positions, velocities, cell=cell, force_terms=potential,
            neighbor_manager=manager, config=config,
            thermostat=LangevinThermostat(temperature=1.0, friction=0.5, seed=7),
        )

    reference = run(1, 0.4)
    batched = run(block_size, 1.2)

    assert np.array_equal(
        np.asarray(batched.diagnostic_steps), np.asarray(reference.diagnostic_steps)
    )
    assert np.array_equal(
        np.asarray(batched.sampled_steps), np.asarray(reference.sampled_steps)
    )
    # Batched and per-step agree to float32 summation precision. Use a relative
    # band: at total energies ~1e3 a pure absolute tolerance is backend-fragile,
    # where the mlx-cpu reorder is ~4e-3 absolute but ~3e-6 relative.
    assert np.allclose(
        np.asarray(batched.total_energy), np.asarray(reference.total_energy),
        rtol=1e-5, atol=1e-3,
    )
    assert np.allclose(
        np.asarray(batched.sampled_positions), np.asarray(reference.sampled_positions),
        rtol=0.0, atol=1e-3,
    )
    assert bool(np.isfinite(np.asarray(batched.total_energy)).all())


def test_batched_langevin_zero_force_retains_thermal_noise():
    """Compiled Langevin blocks must carry the random velocity between steps."""

    positions, cell = fcc_lattice(32, density=0.8)
    positions = np.asarray(positions, dtype=np.float32)
    velocities = np.zeros_like(positions)
    potential = LennardJonesPotential(epsilon=0.0, cutoff=2.5)

    def run(block_size):
        manager = NeighborListManager(
            cell,
            cutoff=2.5,
            skin=1.2,
            check_interval=1,
            backend="mlx_cell_pairs",
        )
        return simulate_nvt(
            positions,
            velocities,
            cell=cell,
            force_terms=potential,
            neighbor_manager=manager,
            config=SimulationConfig(
                dt=0.002,
                steps=4,
                sample_interval=4,
                diagnostic_interval=4,
                block_size=block_size,
            ),
            thermostat=LangevinThermostat(
                temperature=1.0,
                friction=1.0,
                seed=17,
            ),
        )

    reference = run(1)
    batched = run(4)

    assert float(np.asarray(batched.temperature)[-1]) > 0.0
    np.testing.assert_allclose(
        np.asarray(batched.final_state.positions),
        np.asarray(reference.final_state.positions),
        rtol=0.0,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(batched.final_state.velocities),
        np.asarray(reference.final_state.velocities),
        rtol=2.0e-4,
        atol=1.0e-5,
    )


@pytest.mark.parametrize("check_interval", [1, 4])
def test_batched_langevin_replays_when_skin_is_crossed_mid_block(check_interval):
    """A block that invalidates its Verlet list must replay before using new pairs."""

    positions = np.asarray(
        [[2.0, 5.0, 5.0], [3.8, 5.0, 5.0]],
        dtype=np.float32,
    )
    velocities = np.asarray(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    cell = Cell.cubic(10.0)
    potential = LennardJonesPotential(cutoff=1.5)

    def run(block_size, interval):
        manager = NeighborListManager(
            cell,
            cutoff=1.5,
            skin=0.2,
            check_interval=interval,
            backend="mlx_cell_pairs",
            displacement_check_backend="mlx_scalar",
        )
        result = simulate_nvt(
            positions,
            velocities,
            cell=cell,
            force_terms=potential,
            neighbor_manager=manager,
            config=SimulationConfig(
                dt=0.05,
                steps=4,
                sample_interval=4,
                diagnostic_interval=4,
                pressure_diagnostics=False,
                block_size=block_size,
            ),
            thermostat=LangevinThermostat(
                temperature=0.0,
                friction=0.0,
                seed=29,
            ),
        )
        return result, manager

    reference, reference_manager = run(1, 1)
    batched, batched_manager = run(4, check_interval)

    # The replay checks every step, but rebuilds only where the per-step run does.
    assert batched_manager.rebuild_count == reference_manager.rebuild_count >= 2
    np.testing.assert_allclose(
        np.asarray(batched.final_state.positions),
        np.asarray(reference.final_state.positions),
        rtol=0.0,
        atol=2.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(batched.final_state.velocities),
        np.asarray(reference.final_state.velocities),
        rtol=2.0e-5,
        atol=2.0e-6,
    )


def _count_block_work(monkeypatch, run):
    """Return the result of ``run`` with counts of rebuilds, blocks and force calls."""

    counts = Counter()

    def counted(owner, name, key, amount=lambda *args: 1):
        original = getattr(owner, name)

        def wrapper(*args, **kwargs):
            counts[key] += amount(*args)
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    counted(NeighborListManager, "rebuild", "rebuilds")
    counted(NeighborListManager, "needs_rebuild", "step checks")
    counted(_LangevinBlockExecutor, "advance", "proposed steps", lambda *args: args[2])
    counted(_LangevinBlockExecutor, "_replay", "replayed steps", lambda *args: args[-1])
    with monkeypatch.context():
        result = run()
    monkeypatch.undo()
    return result, counts


@pytest.mark.parametrize("skin", [0.3, 1.2], ids=["rebuild inside a block", "no rebuild"])
def test_blocks_repeat_no_neighbor_work(monkeypatch, skin):
    positions, velocities, cell, potential = _batched_fcc_system()
    steps, block = 24, 8

    def run(block_size):
        return simulate_nvt(
            positions,
            velocities,
            cell=cell,
            force_terms=potential,
            neighbor_manager=NeighborListManager(
                cell, cutoff=2.5, skin=skin, backend="mlx_cell_pairs"
            ),
            config=SimulationConfig(
                dt=0.004,
                steps=steps,
                sample_interval=steps,
                diagnostic_interval=steps,
                pressure_diagnostics=False,
                block_size=block_size,
            ),
            thermostat=LangevinThermostat(temperature=1.0, friction=0.5, seed=7),
        )

    reference, per_step = _count_block_work(monkeypatch, lambda: run(1))
    blocked, work = _count_block_work(monkeypatch, lambda: run(block))

    # The first list is built once for the initial frame.
    assert per_step["step checks"] == steps + 1
    assert work["rebuilds"] == per_step["rebuilds"]
    assert work["proposed steps"] == steps
    if skin == 1.2:
        assert work["rebuilds"] == 1
        assert work["replayed steps"] == 0 and work["step checks"] == 1
    else:
        assert work["rebuilds"] > 1
        # Only blocks that outlived their list are replayed.
        assert 0 < work["replayed steps"] <= block * (work["rebuilds"] - 1)
        assert work["step checks"] == 1 + work["replayed steps"]
    assert blocked.nonbonded_report["langevin_block_size"] == block
    assert blocked.nonbonded_report["langevin_block_fallback_reason"] is None
    np.testing.assert_allclose(
        blocked.final_state.positions, reference.final_state.positions, atol=1e-4
    )
    np.testing.assert_allclose(
        blocked.final_state.velocities, reference.final_state.velocities, atol=2e-3
    )
    np.testing.assert_allclose(blocked.total_energy, reference.total_energy, rtol=1e-5)


class _HostTerm:
    """A caller's force term that reads coordinates on the host without declaring it."""

    name = "host_well"

    def energy_forces(self, positions, cell=None, pairs=None):
        values = np.asarray(positions, dtype=np.float32)
        center = np.float32(6.0)
        return mx.array(0.05 * np.sum((values - center) ** 2)), mx.array(0.1 * (center - values))


def _ionic_grid():
    grid = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    positions = 3.0 * grid.astype(np.float32)
    positions[1::2] = positions[0::2] + np.array([1.2, 0.0, 0.0], dtype=np.float32)
    charges = np.where(np.arange(64) % 2, 0.3, -0.3)
    return positions, charges, np.arange(64).reshape(-1, 2)


def _nonbonded(kind):
    _, charges, bonds = _ionic_grid()
    sigma, epsilon = np.full(64, 1.0), np.full(64, 0.3)
    options = {
        "plain": {},
        "pme": {
            "electrostatics": "pme",
            "lj_shift": False,
            "pme_config": PMEConfig(
                mesh_shape=(16, 16, 16), alpha=0.7, real_cutoff=4.0, assignment_order=5
            ),
        },
        "topology": {"topology": Topology.from_sequences(n_atoms=64, bonds=bonds.tolist())},
        "exceptions": {
            "exception_pairs": bonds,
            "exception_charge_products": np.zeros(32),
            "exception_sigma": np.full(32, 1.0),
            "exception_epsilon": np.full(32, 0.1),
        },
    }
    if kind == "host term":
        return _HostTerm()
    if kind == "force switch":
        return CHARMMForceSwitchNonbondedPotential(
            sigma, epsilon, charges, switch_distance=3.0, cutoff=4.0
        )
    return NonbondedPotential(sigma, epsilon, charges, cutoff=4.0, **options[kind])


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
@pytest.mark.parametrize(
    "kind", ["plain", "pme", "topology", "exceptions", "force switch", "host term"]
)
def test_terms_that_read_the_host_run_step_by_step(monkeypatch, kind, ensemble):
    positions, _, bonds = _ionic_grid()
    cell = Cell.cubic(12.0)
    classified = []
    untraceable = md_module._untraceable_force_term

    def classify(*args):
        classified.append(untraceable(*args))
        return classified[-1]

    monkeypatch.setattr(md_module, "_untraceable_force_term", classify)

    def run(block_size):
        term = _nonbonded(kind)
        bonded = HarmonicBondPotential(bonds, np.full(32, 50.0), np.full(32, 1.2))
        arguments = {
            "cell": cell,
            "force_terms": [bonded, term],
            "neighbor_manager": NeighborListManager(cell, cutoff=4.0, skin=0.5),
            "config": SimulationConfig(
                dt=0.005,
                steps=12,
                sample_interval=6,
                diagnostic_interval=6,
                block_size=block_size,
                pressure_diagnostics=False,
            ),
            "thermostat": LangevinThermostat(temperature=0.5, friction=1.0, seed=1),
        }
        velocities = np.zeros_like(positions)
        if ensemble == "nvt":
            return term, simulate_nvt(positions, velocities, **arguments)
        barostat = MonteCarloBarostat(temperature=0.5, pressure=0.01, interval=4, seed=2)
        return term, simulate_npt(positions, velocities, barostat=barostat, **arguments)

    _, single = run(1)
    assert classified == []
    term, blocked = run(4)
    # Three volume moves do not repeat the classification.
    expected = None if kind == "plain" else term.name
    assert classified == [expected]
    single, blocked = (getattr(result, "production", result) for result in (single, blocked))
    report = blocked.nonbonded_report
    assert single.nonbonded_report["langevin_block_size"] == 1
    assert single.nonbonded_report["langevin_block_fallback_reason"] is None
    if kind == "plain":
        assert report["langevin_block_size"] == 4
        assert report["langevin_block_fallback_reason"] is None
        compare = partial(np.testing.assert_allclose, rtol=1e-5, atol=1e-4)
    else:
        assert report["langevin_block_size"] == 1
        assert report["langevin_block_fallback_reason"] == (
            f"force term {term.name} reads values on the host"
        )
        compare = np.testing.assert_array_equal
    compare(blocked.final_state.positions, single.final_state.positions)
    compare(blocked.final_state.velocities, single.final_state.velocities)
    compare(blocked.final_state.forces, single.final_state.forces)
    compare(blocked.total_energy, single.total_energy)
    np.testing.assert_array_equal(blocked.diagnostic_steps, single.diagnostic_steps)
    np.testing.assert_array_equal(blocked.sampled_steps, single.sampled_steps)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["plain", "pme", "topology"])
def test_block_route_stays_on_metal(monkeypatch, kind):
    positions, _, bonds = _ionic_grid()
    drifts = Counter()
    drift = md_module._fused_langevin_baoab_drift

    def counted(*args):
        drifts["per-step kernel"] += 1
        return drift(*args)

    monkeypatch.setattr(md_module, "_fused_langevin_baoab_drift", counted)

    def run(block_size):
        drifts.clear()
        cell = Cell.cubic(12.0)
        bonded = HarmonicBondPotential(bonds, np.full(32, 50.0), np.full(32, 1.2))
        result = simulate_nvt(
            positions,
            np.zeros_like(positions),
            cell=cell,
            force_terms=[bonded, _nonbonded(kind)],
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=0.5),
            config=SimulationConfig(
                dt=0.005,
                steps=12,
                sample_interval=12,
                diagnostic_interval=12,
                pressure_diagnostics=False,
                block_size=block_size,
            ),
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=1),
        )
        assert mx.default_device() == mx.Device(mx.gpu, 0)
        return result, drifts["per-step kernel"]

    with metal_device(monkeypatch):
        single, single_drifts = run(1)
        blocked, blocked_drifts = run(4)
        assert single_drifts == 12
        # Declined blocks use the same Metal kernel at every step.
        assert blocked_drifts == (0 if kind == "plain" else 12)
        assert blocked.nonbonded_report["langevin_block_size"] == (4 if kind == "plain" else 1)
        # Metal adds pair forces in no fixed order. In reduced units, eight repeated
        # per-step runs differed by at most 7e-10 in positions, 3e-8 in velocities and
        # 1.2e-7 in forces of magnitude 1.5. Their energies of up to 13.5 were identical.
        # Compiled blocks added at most 9e-8 in velocities and 9.5e-7 in total energy. One
        # float32 step is 9.5e-7 for the largest coordinates and energies.
        for name, atol in (("positions", 1e-6), ("velocities", 1e-6), ("forces", 1e-6)):
            np.testing.assert_allclose(
                getattr(blocked.final_state, name),
                getattr(single.final_state, name),
                rtol=0.0,
                atol=atol,
            )
        for name in ("potential_energy", "total_energy"):
            np.testing.assert_allclose(
                getattr(blocked, name), getattr(single, name), rtol=0.0, atol=5e-6
            )


def test_compiled_evaluator_option_accepts_pme():
    positions, _, _ = _ionic_grid()

    def run(compiled):
        return simulate_nvt(
            positions,
            np.zeros_like(positions),
            cell=Cell.cubic(12.0),
            force_terms=_nonbonded("pme"),
            config=SimulationConfig(
                dt=0.005, steps=4, sample_interval=4, compile_force_evaluator=compiled
            ),
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=1),
        )

    np.testing.assert_array_equal(run(True).total_energy, run(False).total_energy)


def test_batched_block_size_falls_back_without_neighbor_manager():
    """block_size > 1 on the dense path (no manager) must still run correctly."""
    positions, velocities, cell, potential = _batched_fcc_system(n=108)
    config = SimulationConfig(
        dt=0.002, steps=40, sample_interval=40, diagnostic_interval=40, block_size=8
    )
    result = simulate_nvt(
        positions, velocities, cell=cell, force_terms=potential,
        neighbor_manager=None, config=config,
        thermostat=LangevinThermostat(temperature=1.0, friction=0.5, seed=7),
    )
    assert bool(np.isfinite(np.asarray(result.total_energy)).all())


def test_nose_hoover_nvt_produces_finite_state_and_metadata():
    positions, velocities, cell, potential = _small_system()
    result = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(dt=0.001, steps=8, sample_interval=4),
        thermostat=NoseHooverThermostat(temperature=1.0, relaxation_time=0.2),
    )

    assert result.thermostat_metadata["family"] == "nose_hoover"
    assert result.thermostat_metadata["integrator"] == "nose_hoover_velocity_verlet"
    assert result.thermostat_metadata["deterministic_state"] is True
    assert np.isfinite(np.asarray(result.sampled_positions)).all()
    assert np.isfinite(np.asarray(result.sampled_velocities)).all()
    assert np.isfinite(np.asarray(result.total_energy)).all()
    assert np.isfinite(np.asarray(result.temperature)).all()


def test_nose_hoover_nvt_skips_unused_intermediate_thermostat_metadata_sync(monkeypatch):
    positions, velocities, cell, potential = _small_system()
    thermostat = NoseHooverThermostat(temperature=1.0, relaxation_time=0.2)
    calls = []
    original = md_module._thermostat_metadata

    def recording_metadata(*args, **kwargs):
        calls.append((kwargs.get("chain_position"), kwargs.get("chain_velocity")))
        return original(*args, **kwargs)

    monkeypatch.setattr(md_module, "_thermostat_metadata", recording_metadata)

    # Without reporters, metadata is needed only at step 0 and the final step.
    sparse = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(
            dt=0.001,
            steps=8,
            sample_interval=8,
            diagnostic_interval=8,
            pressure_diagnostics=False,
        ),
        thermostat=thermostat,
    )
    assert len(calls) == 2

    # With a reporter firing at step 4 and step 8, reporter events receive live metadata.
    calls.clear()
    events = []
    reported = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(
            dt=0.001,
            steps=8,
            sample_interval=4,
            diagnostic_interval=4,
            pressure_diagnostics=False,
        ),
        thermostat=thermostat,
        reporters=events.append,
    )
    # Initial step 0, step 4, and final step 8 -> 3 metadata materializations (not 9).
    assert len(calls) == 3
    sample_events = [event for event in events if event.event_type == "sample"]
    assert [event.step for event in sample_events] == [0, 4, 8]
    assert sample_events[1].thermostat["chain_velocity"] != sample_events[0].thermostat[
        "chain_velocity"
    ]
    assert reported.thermostat_metadata["chain_position"] == pytest.approx(
        sparse.thermostat_metadata["chain_position"],
        rel=1.0e-6,
        abs=1.0e-6,
    )
    assert reported.thermostat_metadata["chain_velocity"] == pytest.approx(
        sparse.thermostat_metadata["chain_velocity"],
        rel=1.0e-6,
        abs=1.0e-6,
    )


def test_simulate_nvt_sparse_sampling_counts_and_temperature_error():
    positions, velocities, cell, potential = _small_system()
    result = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(dt=0.002, steps=5, sample_interval=2),
        thermostat=LangevinThermostat(temperature=1.25, friction=0.5, seed=11),
    )

    assert np.array(result.sampled_steps).tolist() == [0, 2, 4, 5]
    assert np.array(result.sampled_positions).shape == (4, 4, 3)
    assert np.array(result.sampled_velocities).shape == (4, 4, 3)
    np.testing.assert_allclose(np.array(result.sampled_time), [0.0, 0.004, 0.008, 0.01])
    assert np.array(result.total_energy).shape == (6,)
    assert np.array(result.temperature).shape == (6,)
    np.testing.assert_allclose(
        np.array(result.temperature_error),
        np.array(result.temperature) - 1.25,
        rtol=1e-6,
        atol=1e-6,
    )


def test_simulate_nvt_sparse_diagnostics_use_diagnostic_axis():
    positions, velocities, cell, potential = _small_system()
    result = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(
            dt=0.002,
            steps=5,
            sample_interval=5,
            diagnostic_interval=2,
        ),
        thermostat=LangevinThermostat(temperature=1.25, friction=0.5, seed=11),
    )

    assert np.array(result.sampled_steps).tolist() == [0, 5]
    assert np.array(result.diagnostic_steps).tolist() == [0, 2, 4, 5]
    np.testing.assert_allclose(np.array(result.diagnostic_time), [0.0, 0.004, 0.008, 0.01])
    assert np.array(result.total_energy).shape == (4,)
    assert np.array(result.temperature).shape == (4,)


def test_seeded_nvt_runs_are_reproducible():
    positions, velocities, cell, potential = _small_system()
    config = SimulationConfig(dt=0.002, steps=5, sample_interval=5)
    thermostat = LangevinThermostat(temperature=1.0, friction=1.0, seed=3)

    first = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=config,
        thermostat=thermostat,
    )
    second = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=config,
        thermostat=thermostat,
    )

    np.testing.assert_allclose(
        np.array(first.sampled_positions),
        np.array(second.sampled_positions),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(first.total_energy),
        np.array(second.total_energy),
        rtol=1e-6,
        atol=1e-6,
    )


def test_zero_friction_nvt_matches_nve():
    positions, velocities, cell, potential = _small_system()
    config = SimulationConfig(dt=0.001, steps=5, sample_interval=5)

    nvt = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=config,
        thermostat=LangevinThermostat(temperature=1.0, friction=0.0, seed=19),
    )
    nve = simulate_nve(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=config,
    )

    np.testing.assert_allclose(
        np.array(nvt.total_energy),
        np.array(nve.total_energy),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.array(nvt.sampled_positions),
        np.array(nve.sampled_positions),
        rtol=1e-5,
        atol=1e-5,
    )


def test_dynamic_neighbor_nvt_reports_rebuilds():
    positions, velocities, cell, potential = _small_system()
    manager = NeighborListManager(cell, cutoff=2.5, skin=0.4)

    result = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        neighbor_manager=manager,
        config=SimulationConfig(
            dt=0.001,
            steps=3,
            sample_interval=3,
            diagnostic_interval=3,
        ),
        thermostat=LangevinThermostat(temperature=1.0, friction=0.2, seed=5),
    )

    assert int(np.array(result.rebuild_count)[-1]) >= 1
    assert int(np.array(result.pair_count)[-1]) > 0


def test_prepared_nvt_rebinds_only_when_neighbor_generation_changes():
    positions, velocities, cell, potential = _small_system()
    manager = NeighborListManager(cell, cutoff=2.5, skin=2.0)

    result = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        neighbor_manager=manager,
        config=SimulationConfig(
            dt=0.0001,
            steps=3,
            sample_interval=3,
            diagnostic_interval=3,
            runtime_profile=True,
        ),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=5),
    )

    routes = result.route_profile["routes"]
    assert manager.rebuild_count == 1
    assert routes["neighbor_update_rebuild"]["count"] == 4
    assert routes["neighbor_force_binding"]["count"] == 1


def test_nvt_runtime_profile_is_opt_in_reconciled_and_state_preserving():
    positions, velocities, cell, potential = _small_system()
    thermostat = LangevinThermostat(temperature=1.0, friction=0.2, seed=5)
    normal = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(dt=0.001, steps=3, sample_interval=3),
        thermostat=thermostat,
    )
    profiled = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(
            dt=0.001,
            steps=3,
            sample_interval=3,
            diagnostic_interval=3,
            runtime_profile=True,
        ),
        thermostat=thermostat,
    )

    assert normal.route_profile == {}
    assert profiled.route_profile["reconciled"] is True
    assert profiled.route_profile["residual_seconds"] >= 0.0
    assert "integration_thermostat" in profiled.route_profile["routes"]
    assert "other_force_terms" in profiled.route_profile["routes"]
    np.testing.assert_allclose(
        np.asarray(profiled.final_state.positions),
        np.asarray(normal.final_state.positions),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(profiled.final_state.velocities),
        np.asarray(normal.final_state.velocities),
        rtol=1e-6,
        atol=1e-6,
    )


class _ZeroForce:
    """Leave every atom free, so only the thermostat acts."""

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        return mx.sum(positions[:, 0] * 0.0), mx.zeros_like(positions)


@pytest.mark.parametrize("block_size", [1, 4])
def test_langevin_velocity_variance_is_kt_over_m_for_mixed_masses(block_size):
    """Free atoms must reach the Maxwell-Boltzmann variance of their own mass."""

    temperature, boltzmann, kinetic_scale = 300.0, 0.00831446, 0.01
    positions, cell = fcc_lattice(4000, density=0.8)
    positions = np.asarray(positions, dtype=np.float32)
    masses = np.resize([1.0, 4.0, 16.0], len(positions)).astype(np.float32)
    # One step keeps a velocity fraction of 1/e. The time step is tiny, so no atom moves
    # far enough to need a new neighbor list.
    steps = 4
    result = simulate_nvt(
        positions,
        np.zeros_like(positions),
        masses=masses,
        cell=cell,
        # The atoms are 1.2 apart, beyond the neighbor range, so the pair list is empty.
        force_terms=LennardJonesPotential(epsilon=0.0, cutoff=0.4),
        neighbor_manager=NeighborListManager(
            cell, cutoff=0.4, skin=0.1, check_interval=1, backend="mlx_cell_pairs"
        ),
        config=SimulationConfig(
            dt=1.0e-5,
            steps=steps,
            sample_interval=steps,
            diagnostic_interval=steps,
            block_size=block_size,
            boltzmann_constant=boltzmann,
            kinetic_energy_scale=kinetic_scale,
            force_to_acceleration_scale=1.0 / kinetic_scale,
        ),
        thermostat=LangevinThermostat(temperature=temperature, friction=1.0e5, seed=2027),
    )
    velocities = np.asarray(result.final_state.velocities, dtype=np.float64)
    for mass in (1.0, 4.0, 16.0):
        sample = velocities[masses == mass]
        expected = (1.0 - np.exp(-2.0 * steps)) * boltzmann * temperature / (mass * kinetic_scale)
        # The variance of 4,000 components has a standard error of 2.2 percent. The seed
        # is fixed, and 12 percent is more than five standard errors.
        assert np.mean(sample**2) == pytest.approx(expected, rel=0.12)
        assert abs(np.mean(sample)) < 6.0 * np.sqrt(expected / sample.size)
    assert float(np.asarray(result.temperature)[-1]) == pytest.approx(temperature, rel=0.08)


def test_nose_hoover_free_particles_follow_the_exact_thermostat_equations():
    """Compare the cooling of hot free atoms with an FP64 solution of the same ODE."""

    count, temperature, relaxation, dt, steps = 12, 1.5, 0.2, 0.002, 500
    masses = np.resize([1.0, 2.0, 5.0], count)
    rng = np.random.default_rng(3)
    velocities = rng.normal(size=(count, 3)) / np.sqrt(masses)[:, None]
    velocities -= (masses[:, None] * velocities).sum(axis=0) / masses.sum()
    freedom = 3 * count - 3
    kinetic = 0.5 * np.sum(masses[:, None] * velocities**2)
    velocities *= np.sqrt(4.0 * 0.5 * freedom * temperature / kinetic)
    result = simulate_nvt(
        np.zeros((count, 3), dtype=np.float32),
        velocities.astype(np.float32),
        masses=masses.astype(np.float32),
        force_terms=_ZeroForce(),
        config=SimulationConfig(
            dt=dt, steps=steps, sample_interval=steps, diagnostic_interval=25
        ),
        thermostat=NoseHooverThermostat(temperature=temperature, relaxation_time=relaxation),
    )

    # For free atoms dK/dt = -2 x K and Q dx/dt = 2 K - g T, with Q = g T tau^2.
    target = freedom * temperature
    solution = solve_ivp(
        lambda _, y: [-2.0 * y[1] * y[0], (2.0 * y[0] - target) / (target * relaxation**2)],
        (0.0, dt * steps),
        [0.5 * 4.0 * target, 0.0],
        t_eval=np.asarray(result.diagnostic_time, dtype=np.float64),
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    expected = 2.0 * solution.y[0] / freedom
    measured = np.asarray(result.temperature, dtype=np.float64)
    assert measured[0] == pytest.approx(4.0 * temperature, rel=1.0e-5)
    # The hot start must overshoot the target and come back.
    assert expected.min() < temperature < expected.max()
    np.testing.assert_allclose(measured, expected, rtol=0.0, atol=2.0e-3 * temperature)
    chain_velocity = result.thermostat_metadata["chain_velocity"]
    assert chain_velocity == pytest.approx(solution.y[1, -1], abs=2.0e-3 / relaxation)


def test_nose_hoover_conserves_the_extended_energy_of_harmonic_wells():
    class Wells:
        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            return 2.0 * mx.sum(positions**2), -4.0 * positions

    rng = np.random.default_rng(8)
    positions = rng.normal(size=(20, 3)).astype(np.float32)
    # The start is about nine times too hot, so the reservoir must take up energy.
    velocities = 3.0 * rng.normal(size=(20, 3))
    velocities = (velocities - velocities.mean(axis=0)).astype(np.float32)
    temperature = 1.0

    def extended_energy(steps):
        result = simulate_nvt(
            positions,
            velocities,
            force_terms=Wells(),
            config=SimulationConfig(
                dt=0.002, steps=steps, sample_interval=steps, diagnostic_interval=steps
            ),
            thermostat=NoseHooverThermostat(temperature=temperature, relaxation_time=0.3),
        )
        chain = result.thermostat_metadata
        reservoir = 0.5 * chain["thermal_mass"] * chain["chain_velocity"] ** 2
        reservoir += 57 * temperature * chain["chain_position"]
        return float(np.asarray(result.total_energy)[-1]) + reservoir, reservoir

    # The reservoir starts empty, so the first value needs no run.
    start = 2.0 * np.sum(positions.astype(np.float64) ** 2)
    start += 0.5 * np.sum(velocities.astype(np.float64) ** 2)
    for steps in (150, 400):
        energy, reservoir = extended_energy(steps)
        assert reservoir > 0.1 * start
        assert energy == pytest.approx(start, rel=5.0e-4)


def test_nose_hoover_extended_hamiltonian_is_second_order_and_time_reversible():
    """Symmetric Nose-Hoover Velocity Verlet conserves extended energy at O(dt^2)."""

    class Wells:
        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            return 2.0 * mx.sum(positions**2), -4.0 * positions

    rng = np.random.default_rng(8)
    positions = rng.normal(size=(20, 3)).astype(np.float32)
    velocities = 3.0 * rng.normal(size=(20, 3))
    velocities = (velocities - velocities.mean(axis=0)).astype(np.float32)
    temperature = 1.0
    relaxation_time = 0.3
    dof = 57
    start = float(
        2.0 * np.sum(positions.astype(np.float64) ** 2)
        + 0.5 * np.sum(velocities.astype(np.float64) ** 2)
    )

    errors: list[float] = []
    for dt in (0.008, 0.004, 0.002):
        steps = int(round(0.8 / dt))
        result = simulate_nvt(
            positions,
            velocities,
            force_terms=Wells(),
            config=SimulationConfig(
                dt=dt,
                steps=steps,
                sample_interval=steps,
                diagnostic_interval=steps,
            ),
            thermostat=NoseHooverThermostat(
                temperature=temperature,
                relaxation_time=relaxation_time,
            ),
        )
        chain = result.thermostat_metadata
        reservoir = 0.5 * chain["thermal_mass"] * chain["chain_velocity"] ** 2
        reservoir += dof * temperature * chain["chain_position"]
        extended = float(np.asarray(result.total_energy)[-1]) + reservoir
        errors.append(abs(extended - start))

    # Halving dt from 0.008 to 0.004 must reduce extended-Hamiltonian error by ~4x (O(dt^2)).
    assert errors[0] / errors[1] > 3.5
    assert errors[1] / errors[2] > 3.0
    assert errors[2] / start < 1.0e-4

    # Time-reversibility: integrate forward, negate velocities and chain_velocity, integrate back.
    forward = simulate_nvt(
        positions,
        velocities,
        force_terms=Wells(),
        config=SimulationConfig(dt=0.004, steps=100, sample_interval=100, diagnostic_interval=100),
        thermostat=NoseHooverThermostat(temperature=temperature, relaxation_time=relaxation_time),
    )
    backward = simulate_nvt(
        forward.final_state.positions,
        -forward.final_state.velocities,
        force_terms=Wells(),
        config=SimulationConfig(dt=0.004, steps=100, sample_interval=100, diagnostic_interval=100),
        thermostat=NoseHooverThermostat(
            temperature=temperature,
            relaxation_time=relaxation_time,
            chain_position=forward.thermostat_metadata["chain_position"],
            chain_velocity=-forward.thermostat_metadata["chain_velocity"],
        ),
    )
    np.testing.assert_allclose(
        np.asarray(backward.final_state.positions),
        positions,
        rtol=0.0,
        atol=5.0e-5,
    )
    np.testing.assert_allclose(
        -np.asarray(backward.final_state.velocities),
        velocities,
        rtol=0.0,
        atol=1.0e-4,
    )
    assert backward.thermostat_metadata["chain_position"] == pytest.approx(0.0, abs=1.0e-4)
    assert -backward.thermostat_metadata["chain_velocity"] == pytest.approx(0.0, abs=1.0e-4)


def test_wrapping_does_not_kick_a_restrained_atom_across_a_face():
    # Released at the reference next to a face, the atom oscillates across it.
    positions = np.array([[0.05, 5.0, 5.0]], dtype=np.float32)
    velocities = np.array([[-1.0, 0.0, 0.0]], dtype=np.float32)
    term = PositionalRestraintPotential(positions, [True], k=4.0)

    def run(cell):
        return simulate_nvt(
            positions,
            velocities,
            cell=cell,
            force_terms=term,
            config=SimulationConfig(steps=200, dt=0.01, sample_interval=20),
            thermostat=LangevinThermostat(temperature=0.0, friction=0.0),
        )

    free, periodic = run(None), run(Cell.cubic(10.0))
    # The free atom leaves the cell, and the periodic one appears at the far side.
    assert np.any(np.asarray(free.sampled_positions)[:, 0, 0] < 0.0)
    assert np.any(np.asarray(periodic.sampled_positions)[:, 0, 0] > 9.0)
    np.testing.assert_allclose(periodic.sampled_velocities, free.sampled_velocities, atol=1e-4)
    np.testing.assert_allclose(periodic.total_energy, 0.5, rtol=1e-3)
    difference = np.asarray(periodic.sampled_positions) - np.asarray(free.sampled_positions)
    np.testing.assert_allclose(difference - 10.0 * np.round(difference / 10.0), 0.0, atol=1e-4)
