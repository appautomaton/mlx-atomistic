import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.md as md_module
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
from mlx_atomistic.io import RuntimeTraceReporter, load_npz_trajectory, save_npz_trajectory
from mlx_atomistic.md import (
    LangevinThermostat,
    LennardJonesPotential,
    MonteCarloBarostat,
    SimulationConfig,
    SimulationState,
    _attempt_barostat_move,
    _barostat_log_acceptance_probability,
    _barostat_proposal,
    pressure_tensor,
    simulate_npt,
    simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.protocols import validate_md_protocol_request
from mlx_atomistic.simulation import Simulation
from mlx_atomistic.topology import Topology
from tests.helpers.metal import metal_device


class _ZeroForceTerm:
    name = "zero"
    supports_virial = True

    def energy_forces(self, positions, cell=None, pairs=None):
        return mx.array(0.0, dtype=positions.dtype), mx.zeros_like(positions)


class _CellScaledHarmonicTerm:
    name = "cell_scaled_harmonic"
    supports_virial = True

    def energy_forces(self, positions, cell=None, pairs=None):
        scale = cell.lengths[0]
        energy = 0.5 * mx.sum(positions * positions) / scale
        return energy, -positions / scale


class _RejectCellChangeTerm:
    name = "reject_cell_change"
    supports_virial = True

    def __init__(self, volume):
        self.volume = float(volume)

    def energy_forces(self, positions, cell=None, pairs=None):
        penalty = 1.0e9 * mx.abs(cell.volume - self.volume)
        return penalty, mx.zeros_like(positions)


class _SourceCellOnlyTerm:
    name = "source_cell_only"
    supports_virial = True

    def __init__(self, cell):
        self.cell_matrix = np.asarray(cell.matrix).copy()
        self.evaluation_count = 0

    def energy_forces(self, positions, cell=None, pairs=None):
        if not np.array_equal(np.asarray(cell.matrix), self.cell_matrix):
            raise AssertionError("candidate energy evaluated before cell admission")
        self.evaluation_count += 1
        return mx.array(0.0, dtype=positions.dtype), mx.zeros_like(positions)


class _ConstraintProjectionTrap:
    pairs = np.asarray([[0, 1]], dtype=np.int32)

    def apply_positions(self, positions, masses, cell=None):
        raise AssertionError("rigid molecular strain must not re-project constraints")

    def max_error(self, positions, cell=None):
        return mx.array(0.0, dtype=positions.dtype)


def _small_bound_pme_term(cell, *, real_cutoff=3.0):
    term = NonbondedPotential(
        sigma=np.ones((4,), dtype=np.float32),
        epsilon=np.zeros((4,), dtype=np.float32),
        charges=np.asarray([0.7, -0.2, -0.3, -0.2], dtype=np.float32),
        cutoff=real_cutoff,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(8, 8, 8),
            alpha=0.35,
            real_cutoff=real_cutoff,
        ),
    )
    return term.bind_pme_plan(cell)


def test_monte_carlo_npt_path_scales_orthorhombic_volume_with_constraints():
    positions = np.array([[1.0, 1.0, 1.0], [2.25, 1.0, 1.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    cell = Cell.cubic(8.0)
    constraints = DistanceConstraints(
        [(0, 1)],
        distances=[1.25],
        max_iterations=8,
    )

    result = simulate_npt(
        positions,
        velocities,
        masses=np.asarray([1.0, 1.0], dtype=np.float32),
        cell=cell,
        force_terms=LennardJonesPotential(cutoff=3.0),
        config=SimulationConfig(dt=0.001, steps=4, sample_interval=2, diagnostic_interval=2),
        thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=3),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=2,
            seed=3,
            max_log_volume_scale=0.01,
        ),
        constraints=constraints,
        molecule_ids=[0, 0],
    )

    assert result.final_state.step == 4
    assert result.barostat_attempts == 2
    assert result.barostat_accepted in {0, 1, 2}
    assert result.target_pressure == 0.0
    assert result.cell_lengths.shape == (3, 3)
    assert result.volume.shape == (3,)
    np.testing.assert_allclose(np.asarray(result.cell_lengths)[0], np.asarray(cell.lengths))
    assert np.isfinite(np.asarray(result.volume)).all()
    assert np.isfinite(np.asarray(result.cell_lengths)).all()
    assert np.isfinite(np.asarray(result.final_state.positions)).all()
    assert np.isfinite(np.asarray(result.final_state.velocities)).all()
    assert np.all(np.asarray(result.final_cell.lengths) > 0.0)
    final_distance = np.linalg.norm(
        np.asarray(result.final_state.positions)[0] - np.asarray(result.final_state.positions)[1]
    )
    np.testing.assert_allclose(final_distance, 1.25, atol=1e-4)
    final_constraint_error = constraints.max_error(
        result.final_state.positions,
        result.final_cell,
    )
    assert float(np.asarray(final_constraint_error)) < 1e-4


@pytest.mark.parametrize("grouped", [True, False])
def test_mc_dimer_uses_the_same_groups_for_strain_and_acceptance(grouped):
    # A symmetric volume proposal at zero pressure and zero energy isolates the Jacobian.
    positions = np.array([[1, 2, 3], [2, 2, 3]], dtype=np.float32)
    result = simulate_npt(
        positions,
        np.zeros_like(positions),
        masses=[1.0, 9.0],
        cell=Cell.cubic(8.0),
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(steps=1),
        thermostat=LangevinThermostat(temperature=1.0, friction=0.0, seed=1),
        barostat=MonteCarloBarostat(
            pressure=0, temperature=1.0, interval=1, seed=5, max_log_volume_scale=0.1
        ),
        constraints=DistanceConstraints([(0, 1)], [1.0]) if grouped else None,
        molecule_ids=[0, 0] if grouped else None,
    )
    count = 1 if grouped else 2
    assert result.barostat_metadata["molecule_count"] == count
    (move,) = result.barostat_metadata["proposal_history"]
    assert move["accepted"] and move["new_volume"] > move["old_volume"]
    delta = np.array(move["scale_factors"]) - 1.0
    expected = positions + (positions.mean(axis=0) if grouped else positions) * delta
    np.testing.assert_allclose(result.final_state.positions, expected, atol=5e-7)
    assert move["log_acceptance"] == pytest.approx(count * np.log(move["new_volume"] / 512))


@pytest.mark.parametrize("ids", [None, [0, 1]])
def test_mc_refuses_split_constraints_before_rng_or_session_advance(monkeypatch, ids):
    from mlx_atomistic._session import carry

    positions = np.array([[1, 1, 1], [2, 1, 1]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    cell = Cell.cubic(8.0)
    term = _ZeroForceTerm()
    constraints = DistanceConstraints([(0, 1)], [1.0])
    barostat = MonteCarloBarostat(interval=1)
    kwargs = dict(
        cell=cell, force_terms=term, constraints=constraints, molecule_ids=ids, barostat=barostat
    )
    rng = np.random.default_rng(7)
    original = rng.bit_generator.state

    def unexpected(*args, **kwargs):
        pytest.fail("uncovered pair reached random stream setup or integration")

    monkeypatch.setattr(np.random, "default_rng", unexpected)
    monkeypatch.setattr(md_module, "_local_prng_key", unexpected)
    monkeypatch.setattr(carry, "_local_prng_key", unexpected)
    monkeypatch.setattr(carry.NPTHotCarry, "advance", unexpected)
    message = "molecule_ids covering all constrained bonds"
    with pytest.raises(ValueError, match=message):
        simulate_npt(positions, velocities, config=SimulationConfig(steps=0), **kwargs)
    with pytest.raises(ValueError, match=message):
        Simulation(positions, velocities, **kwargs)
    state = SimulationState(mx.array(positions), mx.array(velocities), mx.ones(2), mx.zeros((2, 3)))
    unchecked = md_module._prepare_barostat_topology(
        ids, particle_count=2, dtype=mx.float32, constraints=None
    )
    for topology in (None, unchecked):
        with pytest.raises(ValueError, match=message):
            _attempt_barostat_move(
                state, (term,), cell, barostat=barostat, rng=rng, volume_step=2.0,
                constraints=constraints, boltzmann_constant=1.0, molecule_ids=ids,
                barostat_topology=topology,
            )
        assert rng.bit_generator.state == original


def test_mc_constrained_session_replays_covered_checkpoint_and_rejects_legacy_split(monkeypatch):
    from dataclasses import replace

    from mlx_atomistic._session import carry

    positions = np.array([[1, 1, 1], [2, 1, 1]], dtype=np.float32)
    terms = (_ZeroForceTerm(),)
    constraints = DistanceConstraints([(0, 1)], [1.0])
    sim = Simulation(
        positions, np.zeros_like(positions), cell=Cell.cubic(8.0),
        force_terms=terms, constraints=constraints, molecule_ids=[0, 0],
        thermostat=LangevinThermostat(seed=2),
        barostat=MonteCarloBarostat(pressure=0, interval=2, seed=5),
    )
    sim.run(1)
    saved = sim.checkpoint()
    restored = Simulation.from_checkpoint(saved, force_terms=terms, constraints=constraints)
    sim.run(1)
    restored.run(1)
    actual, expected = restored.checkpoint(), sim.checkpoint()
    np.testing.assert_array_equal(actual.positions, expected.positions)
    np.testing.assert_array_equal(actual.velocities, expected.velocities)
    np.testing.assert_array_equal(actual.prng_key, expected.prng_key)
    np.testing.assert_array_equal(actual.cell, expected.cell)
    assert actual.barostat["rng_state"] == expected.barostat["rng_state"]
    assert actual.barostat["molecule_count"] == actual.barostat["attempts"] == 1

    # A checksum-valid older boundary may have counted the constrained atoms separately.
    legacy = replace(
        saved, molecule_ids=np.array([0, 1], dtype=np.int32),
        barostat={**saved.barostat, "molecule_count": 2}, metadata=dict(saved.metadata),
    )
    legacy.metadata["session_boundary_sha256"] = carry._session_boundary_identity(legacy)
    monkeypatch.setattr(carry, "_restore_thermostat_and_prng", lambda *a, **kw: pytest.fail())
    with pytest.raises(ValueError, match="molecule_ids covering all constrained bonds"):
        Simulation.from_checkpoint(legacy, force_terms=terms, constraints=constraints)


def test_monte_carlo_npt_accepts_isotropic_orthorhombic_box_update(tmp_path):
    positions = np.array([[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    cell = Cell.orthorhombic([8.0, 9.0, 10.0])

    result = simulate_npt(
        positions,
        velocities,
        masses=np.asarray([1.0, 1.0], dtype=np.float32),
        cell=cell,
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(dt=0.001, steps=1, sample_interval=1, diagnostic_interval=1),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=11),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
            max_log_volume_scale=0.02,
        ),
    )

    initial_lengths = np.asarray(cell.lengths)
    final_lengths = np.asarray(result.final_cell.lengths)
    length_ratios = final_lengths / initial_lengths

    assert result.barostat_attempts == 1
    assert result.barostat_accepted == 1
    assert np.asarray(result.volume)[1] > np.asarray(result.volume)[0]
    np.testing.assert_allclose(length_ratios, np.full(3, length_ratios[0]), rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(result.final_state.positions),
        positions * length_ratios[0],
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(result.sampled_positions)[-1],
        np.asarray(result.final_state.positions),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(result.sampled_velocities)[-1],
        np.asarray(result.final_state.velocities),
        rtol=1e-6,
        atol=1e-6,
    )

    trajectory_path = tmp_path / "accepted-npt.npz"
    save_npz_trajectory(trajectory_path, result, cell=result.final_cell)
    record = load_npz_trajectory(trajectory_path)

    np.testing.assert_allclose(
        record.sampled_positions[-1],
        np.asarray(result.final_state.positions),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(record.cell, np.asarray(result.final_cell.lengths), rtol=1e-6)
    np.testing.assert_allclose(
        record.cell_history,
        np.asarray(result.cell_history),
        rtol=1e-6,
        atol=1e-6,
    )


def test_npt_barostat_rebuilds_neighbor_pairs_for_lazy_topology():
    positions = np.array(
        [[0.1, 0.1, 0.1], [1.1, 0.1, 0.1], [0.1, 1.1, 0.1], [1.1, 1.1, 0.1]],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    cell = Cell.cubic(5.0)
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        eager_nonbonded_pair_limit=0,
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=[0.0, 0.0, 0.0, 0.0],
        topology=topology,
        cutoff=1.6,
        backend="auto",
    )
    manager = NeighborListManager(cell, cutoff=1.6, skin=0.2)

    result = simulate_npt(
        positions,
        velocities,
        masses=np.ones((4,), dtype=np.float32),
        cell=cell,
        force_terms=(term,),
        neighbor_manager=manager,
        config=SimulationConfig(dt=0.001, steps=1, sample_interval=1, diagnostic_interval=1),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=11),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
            max_log_volume_scale=0.02,
        ),
    )

    assert result.barostat_accepted == 1
    assert manager.neighbor_list is not None
    np.testing.assert_allclose(
        np.asarray(manager.cell.matrix),
        np.asarray(result.final_cell.matrix),
    )
    np.testing.assert_allclose(
        np.asarray(result.sampled_positions)[-1],
        np.asarray(result.final_state.positions),
        rtol=1e-6,
        atol=1e-6,
    )
    assert int(np.asarray(result.pair_count)[-1]) == manager.neighbor_list.pair_count
    assert int(np.asarray(result.rebuild_count)[-1]) == manager.rebuild_count
    assert result.nonbonded_report["pair_count"] == manager.neighbor_list.pair_count
    assert result.nonbonded_report["rebuild_count"] == manager.rebuild_count


def test_anisotropic_barostat_scales_enabled_matrix_axes_independently():
    positions = np.array([[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    cell = Cell.triclinic(
        [
            [8.0, 0.0, 0.0],
            [1.0, 9.0, 0.0],
            [0.5, 0.25, 10.0],
        ]
    )

    result = simulate_npt(
        positions,
        velocities,
        masses=np.asarray([1.0, 1.0], dtype=np.float32),
        cell=cell,
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(dt=0.001, steps=1, sample_interval=1, diagnostic_interval=1),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=11),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
            max_log_volume_scale=0.02,
            mode="anisotropic",
            axes=(True, False, True),
        ),
    )

    initial_matrix = np.asarray(cell.matrix)
    final_matrix = np.asarray(result.final_cell.matrix)
    row_scales = np.linalg.norm(final_matrix, axis=1) / np.linalg.norm(initial_matrix, axis=1)

    assert result.barostat_accepted == 1
    assert result.cell_matrix.shape == (2, 3, 3)
    assert result.cell_history.shape == (2, 3, 3)
    assert row_scales[0] != row_scales[2]
    np.testing.assert_allclose(final_matrix[1], initial_matrix[1], rtol=1e-6, atol=1e-6)
    expected_positions = np.asarray(
        result.final_cell.cartesian_coordinates(cell.fractional_coordinates(mx.array(positions)))
    )
    np.testing.assert_allclose(
        np.asarray(result.final_state.positions),
        expected_positions,
        rtol=1e-6,
        atol=1e-6,
    )
    assert result.barostat_metadata["mode"] == "anisotropic"
    assert result.barostat_metadata["axes"] == {"x": True, "y": False, "z": True}


def test_membrane_barostat_reports_explicit_plane_and_normal_policy():
    positions = np.array([[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    cell = Cell.orthorhombic([8.0, 9.0, 10.0])
    reporter = RuntimeTraceReporter()

    result = simulate_npt(
        positions,
        velocities,
        masses=np.asarray([1.0, 1.0], dtype=np.float32),
        cell=cell,
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(dt=0.001, steps=1, sample_interval=1, diagnostic_interval=1),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=11),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
            max_log_volume_scale=0.02,
            mode="semi_isotropic",
            membrane_plane="xy",
            normal_axis="z",
        ),
        reporters=reporter,
    )

    length_ratios = np.asarray(result.final_cell.lengths) / np.asarray(cell.lengths)

    assert result.barostat_accepted == 1
    np.testing.assert_allclose(length_ratios[0], length_ratios[1], rtol=1e-6)
    assert length_ratios[2] != pytest.approx(length_ratios[0])
    assert result.barostat_metadata["mode"] == "membrane"
    assert result.barostat_metadata["membrane_plane"] == "xy"
    assert result.barostat_metadata["normal_axis"] == "z"
    assert result.barostat_metadata["plane_policy"] == "coupled_area"
    assert result.barostat_metadata["normal_policy"] == "independent_length"
    barostat_events = [event for event in reporter.events if event["event_type"] == "barostat"]
    assert len(barostat_events) == 1
    assert barostat_events[0]["barostat"]["mode"] == "membrane"
    assert barostat_events[0]["barostat"]["accepted"] == 1


def test_npt_fails_closed_before_unsupported_virial_pressure_claim():
    class UnsupportedForceTerm:
        name = "unsupported_bias"

        def energy_forces(self, positions, cell=None, pairs=None):
            return positions[:, 0].sum() * 0.0, positions * 0.0

    positions = np.array([[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)

    with pytest.raises(ValueError, match="unsupported_bias"):
        simulate_npt(
            positions,
            velocities,
            masses=np.asarray([1.0, 1.0], dtype=np.float32),
            cell=Cell.cubic(8.0),
            force_terms=UnsupportedForceTerm(),
            config=SimulationConfig(dt=0.001, steps=1, pressure_diagnostics=True),
            thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=11),
            barostat=MonteCarloBarostat(mode="anisotropic"),
        )


def test_npt_analytic_pressure_fails_before_oracle_only_term_is_evaluated():
    class OracleOnlyForceTerm:
        name = "oracle_only_bias"
        supports_virial = True

        def energy_forces(self, positions, cell=None, pairs=None):
            raise AssertionError("integration must not start")

    positions = np.array([[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)

    with pytest.raises(ValueError, match="missing analytic virial.*oracle_only_bias"):
        simulate_npt(
            positions,
            velocities,
            masses=np.asarray([1.0, 1.0], dtype=np.float32),
            cell=Cell.cubic(8.0),
            force_terms=OracleOnlyForceTerm(),
            config=SimulationConfig(
                dt=0.001,
                steps=1,
                pressure_diagnostics=True,
                pressure_virial_mode="analytic",
            ),
            thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=11),
            barostat=MonteCarloBarostat(mode="anisotropic"),
        )


def test_monte_carlo_barostat_validates_interval_state():
    with pytest.raises(ValueError, match="barostat interval must be positive"):
        MonteCarloBarostat(interval=0)


def test_center_of_mass_motion_interval_must_be_positive():
    with pytest.raises(ValueError, match="center_of_mass_motion_interval"):
        SimulationConfig(center_of_mass_motion_interval=0)


def test_npt_shorter_than_interval_matches_nvt_without_attempt():
    positions = np.asarray(
        [[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    masses = np.asarray([1.0, 2.0], dtype=np.float32)
    cell = Cell.cubic(8.0)
    config = SimulationConfig(
        dt=0.001,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
    )
    thermostat = LangevinThermostat(
        temperature=1.0,
        friction=1.0,
        seed=17,
    )

    nvt = simulate_nvt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=_ZeroForceTerm(),
        config=config,
        thermostat=thermostat,
    )
    npt = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=_ZeroForceTerm(),
        config=config,
        thermostat=thermostat,
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=5,
            seed=3,
        ),
    )

    assert npt.barostat_attempts == 0
    assert npt.barostat_accepted == 0
    np.testing.assert_array_equal(
        np.asarray(npt.sampled_positions),
        np.asarray(nvt.sampled_positions),
    )
    np.testing.assert_array_equal(
        np.asarray(npt.sampled_velocities),
        np.asarray(nvt.sampled_velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(npt.final_state.forces),
        np.asarray(nvt.final_state.forces),
    )
    np.testing.assert_array_equal(
        np.asarray(npt.cell_matrix),
        np.broadcast_to(
            np.asarray(cell.matrix),
            npt.cell_matrix.shape,
        ),
    )


def test_npt_preserves_continuous_molecule_images_between_cell_moves():
    positions = np.asarray(
        [[7.9, 1.0, 1.0], [8.9, 1.0, 1.0]],
        dtype=np.float32,
    )
    constraints = DistanceConstraints(
        [(0, 1)],
        distances=[1.0],
        max_iterations=4,
    )

    result = simulate_npt(
        positions,
        np.zeros_like(positions),
        masses=np.ones((2,), dtype=np.float32),
        molecule_ids=np.asarray([0, 0], dtype=np.int32),
        cell=Cell.cubic(8.0),
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(
            dt=0.001,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=2,
            seed=4,
            mode="anisotropic",
        ),
        constraints=constraints,
    )

    final = np.asarray(result.final_state.positions)
    assert final[1, 0] > 8.0
    np.testing.assert_allclose(final[1] - final[0], [1.0, 0.0, 0.0], atol=1.0e-6)
    assert float(np.max(np.asarray(result.constraint_max_error))) <= 1.0e-6


def test_npt_schedules_global_steps_and_advances_one_rng_stream():
    positions = np.asarray(
        [[1.0, 1.5, 2.0], [2.0, 2.5, 3.0]],
        dtype=np.float32,
    )
    reporter = RuntimeTraceReporter()
    result = simulate_npt(
        positions,
        np.zeros_like(positions),
        masses=np.ones((2,), dtype=np.float32),
        cell=Cell.cubic(8.0),
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(
            dt=0.001,
            steps=8,
            initial_step=7,
            initial_time=0.007,
            sample_interval=5,
            diagnostic_interval=5,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=5,
            seed=9,
            mode="anisotropic",
        ),
        reporters=reporter,
    )

    events = [
        event
        for event in reporter.events
        if event["event_type"] == "barostat"
    ]
    history = result.barostat_metadata["proposal_history"]
    assert result.final_state.step == 15
    assert result.barostat_attempts == 2
    assert [event["step"] for event in events] == [10, 15]
    assert len(history) == 2
    assert history[0]["scale_factors"] != history[1]["scale_factors"]
    assert all(item["log_reverse_over_forward"] == 0.0 for item in history)
    assert sum(result.barostat_metadata["axis_attempts"].values()) == 2


def test_anisotropic_barostat_adapts_each_axis_proposal_width():
    cell = Cell.cubic(8.0)
    positions = np.asarray([[1.0, 1.0, 1.0]], dtype=np.float32)
    velocities = np.zeros((1, 3), dtype=np.float32)
    masses = np.ones((1,), dtype=np.float32)
    thermostat = LangevinThermostat(
        temperature=0.0,
        friction=0.0,
        seed=11,
    )
    barostat = MonteCarloBarostat(
        pressure=0.0,
        temperature=1.0,
        interval=1,
        seed=9,
        mode="anisotropic",
        axes=(True, False, False),
        max_log_volume_scale=float(np.log1p(0.01)),
    )
    result = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=_RejectCellChangeTerm(float(np.asarray(cell.volume))),
        config=SimulationConfig(
            dt=0.001,
            steps=11,
            sample_interval=1,
            diagnostic_interval=1,
        ),
        thermostat=thermostat,
        barostat=barostat,
    )

    initial_step = 0.01 * float(np.asarray(cell.volume))
    history = result.barostat_metadata["proposal_history"]
    assert result.barostat_attempts == 11
    assert result.barostat_accepted == 0
    assert [record["volume_step"] for record in history[:10]] == pytest.approx(
        [initial_step] * 10
    )
    assert history[10]["volume_step"] == pytest.approx(initial_step / 1.1)
    assert result.barostat_metadata["proposal_volume_steps"]["x"] == (
        pytest.approx(initial_step / 1.1)
    )
    assert result.barostat_metadata["adaptation_attempts"]["x"] == 1
    assert result.barostat_metadata["adaptation_accepted"]["x"] == 0

    first = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=_RejectCellChangeTerm(float(np.asarray(cell.volume))),
        config=SimulationConfig(
            dt=0.001,
            steps=10,
            sample_interval=1,
            diagnostic_interval=1,
        ),
        thermostat=thermostat,
        barostat=barostat,
    )
    resumed = simulate_npt(
        first.final_state.positions,
        first.final_state.velocities,
        masses=first.final_state.masses,
        cell=first.final_cell,
        force_terms=_RejectCellChangeTerm(float(np.asarray(cell.volume))),
        config=SimulationConfig(
            dt=0.001,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            initial_step=first.final_state.step,
            initial_time=first.final_state.time,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
            rng_step_offset=first.final_state.step,
        ),
        barostat=barostat,
        barostat_state=first.barostat_metadata,
    )

    assert resumed.barostat_metadata["proposal_history"] == history
    assert resumed.barostat_metadata["proposal_volume_steps"] == (
        result.barostat_metadata["proposal_volume_steps"]
    )


def test_npt_records_selected_center_of_mass_motion_schedule():
    result = simulate_npt(
        np.asarray([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype=np.float32),
        np.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        masses=np.asarray([1.0, 2.0], dtype=np.float32),
        molecule_ids=np.asarray([0, 1], dtype=np.int32),
        cell=Cell.cubic(8.0),
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(
            dt=0.001,
            steps=2,
            sample_interval=1,
            diagnostic_interval=1,
            center_of_mass_motion_interval=1,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=5,
            seed=9,
        ),
    )

    final_momentum = np.sum(
        np.asarray(result.final_state.velocities)
        * np.asarray(result.final_state.masses)[:, None],
        axis=0,
    )
    np.testing.assert_allclose(final_momentum, np.zeros(3), atol=1.0e-7)
    assert result.barostat_metadata["center_of_mass_motion_interval"] == 1


def test_anisotropic_proposal_translates_molecule_centers_without_stretching():
    positions = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [2.0, 1.2, 1.1],
            [4.0, 4.0, 4.0],
            [4.8, 4.1, 4.3],
        ],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    result = simulate_npt(
        positions,
        velocities,
        masses=np.asarray([12.0, 1.0, 16.0, 1.0], dtype=np.float32),
        molecule_ids=np.asarray([0, 0, 1, 1], dtype=np.int32),
        cell=Cell.cubic(8.0),
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(
            dt=0.001,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
            mode="anisotropic",
        ),
    )

    final = np.asarray(result.final_state.positions)
    assert result.barostat_accepted == 1
    assert result.barostat_metadata["molecule_count"] == 2
    np.testing.assert_allclose(
        final[1] - final[0],
        positions[1] - positions[0],
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        final[3] - final[2],
        positions[3] - positions[2],
        atol=1.0e-6,
    )
    np.testing.assert_array_equal(
        np.asarray(result.final_state.velocities),
        velocities,
    )


def test_barostat_molecular_translation_does_not_reproject_constraints():
    positions = mx.array(
        [[1.0, 1.0, 1.0], [2.0, 1.2, 1.1]],
        dtype=mx.float32,
    )
    cell = Cell.cubic(8.0)
    state = SimulationState(
        positions=positions,
        velocities=mx.zeros_like(positions),
        masses=mx.array([12.0, 1.0], dtype=mx.float32),
        forces=mx.zeros_like(positions),
        step=1,
        time=0.001,
    )

    _, _, _, accepted, proposal = _attempt_barostat_move(
        state,
        (_ZeroForceTerm(),),
        cell,
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
            mode="anisotropic",
        ),
        rng=np.random.default_rng(4),
        volume_step=0.01 * float(np.asarray(cell.volume)),
        constraints=_ConstraintProjectionTrap(),
        boltzmann_constant=1.0,
        molecule_ids=np.asarray([0, 0], dtype=np.int32),
    )

    assert accepted
    assert proposal.delta_energy == pytest.approx(0.0)
    assert proposal.log_acceptance is not None


def test_accepted_move_rebuilds_constraint_free_block_path_for_new_cell():
    positions = np.asarray(
        [[1.0, 1.0, 1.0], [2.0, 1.5, 1.25], [3.0, 2.0, 1.5]],
        dtype=np.float32,
    )
    cell = Cell.cubic(8.0)
    term = _CellScaledHarmonicTerm()
    result = simulate_npt(
        positions,
        np.zeros_like(positions),
        masses=np.ones((3,), dtype=np.float32),
        cell=cell,
        force_terms=term,
        neighbor_manager=NeighborListManager(
            cell,
            cutoff=2.0,
            skin=0.5,
        ),
        config=SimulationConfig(
            dt=0.001,
            steps=5,
            sample_interval=5,
            diagnostic_interval=5,
            pressure_diagnostics=False,
            block_size=3,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0e9,
            interval=3,
            seed=4,
            mode="anisotropic",
        ),
    )

    fresh_energy, fresh_forces = term.energy_forces(
        result.final_state.positions,
        cell=result.final_cell,
    )
    assert result.barostat_attempts == 1
    assert result.barostat_accepted == 1
    np.testing.assert_allclose(
        np.asarray(result.potential_energy)[-1],
        np.asarray(fresh_energy),
        rtol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(result.final_state.forces),
        np.asarray(fresh_forces),
        rtol=1.0e-6,
        atol=1.0e-7,
    )


def test_accepted_pme_move_commits_plan_neighbor_energy_and_forces_together():
    positions = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [4.0, 1.2, 1.1],
            [2.0, 3.0, 5.0],
            [6.0, 7.0, 8.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(12.0)
    term = _small_bound_pme_term(cell)
    manager = NeighborListManager(
        cell,
        cutoff=3.0,
        skin=0.2,
        backend="mlx_cell_blocks",
        block_size=2,
    )

    result = simulate_npt(
        positions,
        np.zeros_like(positions),
        masses=np.ones((4,), dtype=np.float32),
        cell=cell,
        force_terms=term,
        neighbor_manager=manager,
        config=SimulationConfig(
            dt=0.001,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0e9,
            interval=1,
            seed=4,
        ),
    )

    final_term = result.final_force_terms[0]
    fresh_term = term.bind_pme_plan(result.final_cell)
    fresh_energy, fresh_forces = fresh_term.energy_forces(
        result.final_state.positions,
        cell=result.final_cell,
        pairs=manager.neighbor_list.interactions,
    )
    history = result.barostat_metadata["proposal_history"][0]
    assert result.barostat_accepted == 1
    assert manager.cell is result.final_cell
    assert final_term.pme_plan.cell is result.final_cell
    assert final_term.pme_plan.config.mesh_shape == term.pme_plan.config.mesh_shape
    assert final_term.pme_plan.config.alpha == term.pme_plan.config.alpha
    assert final_term.pme_plan.config.real_cutoff == term.pme_plan.config.real_cutoff
    assert history["source_pme_plan_fingerprints"] == [term.pme_plan.fingerprint]
    assert history["candidate_pme_plan_fingerprints"] == [
        final_term.pme_plan.fingerprint
    ]
    assert final_term.pme_plan.fingerprint != term.pme_plan.fingerprint
    np.testing.assert_allclose(
        np.asarray(result.potential_energy)[-1],
        np.asarray(fresh_energy),
        atol=2.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(result.final_state.forces),
        np.asarray(fresh_forces),
        atol=2.0e-5,
    )


@pytest.mark.gpu
def test_dynamic_cell_pme_plan_gpu_matches_cpu(monkeypatch):
    positions = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [4.0, 1.2, 1.1],
            [2.0, 3.0, 5.0],
            [6.0, 7.0, 8.0],
        ],
        dtype=np.float32,
    )

    def run(device):
        mx.set_default_device(device)
        mx.set_default_stream(mx.new_stream(device))
        cell = Cell.cubic(12.0)
        return simulate_npt(
            positions,
            np.zeros_like(positions),
            masses=np.ones((4,), dtype=np.float32),
            cell=cell,
            force_terms=_small_bound_pme_term(cell),
            neighbor_manager=NeighborListManager(
                cell,
                cutoff=3.0,
                skin=0.2,
                backend="mlx_cell_blocks",
                block_size=2,
            ),
            config=SimulationConfig(
                dt=0.001,
                steps=1,
                sample_interval=1,
                diagnostic_interval=1,
                pressure_diagnostics=False,
            ),
            thermostat=LangevinThermostat(
                temperature=0.0,
                friction=0.0,
                seed=11,
            ),
            barostat=MonteCarloBarostat(
                pressure=0.0,
                temperature=1.0e9,
                interval=1,
                seed=4,
            ),
        )

    # A missing Metal device skips the test before the CPU run. Any later error is a failure.
    with metal_device(monkeypatch):
        pass
    cpu_result = run(mx.Device(mx.cpu, 0))
    with metal_device(monkeypatch):
        gpu_result = run(mx.Device(mx.gpu, 0))
        np.testing.assert_allclose(
            np.asarray(gpu_result.final_cell.matrix),
            np.asarray(cpu_result.final_cell.matrix),
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            np.asarray(gpu_result.potential_energy),
            np.asarray(cpu_result.potential_energy),
            atol=2.0e-5,
        )
        np.testing.assert_allclose(
            np.asarray(gpu_result.final_state.forces),
            np.asarray(cpu_result.final_state.forces),
            atol=2.0e-5,
        )


def test_rejected_pme_moves_preserve_complete_plan_and_neighbor_state():
    positions = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [4.0, 1.2, 1.1],
            [2.0, 3.0, 5.0],
            [6.0, 7.0, 8.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(12.0)
    term = _small_bound_pme_term(cell)
    reject = _RejectCellChangeTerm(cell.volume)
    manager = NeighborListManager(
        cell,
        cutoff=3.0,
        skin=0.2,
        backend="mlx_cell_blocks",
        block_size=2,
    )
    original_neighbors = manager.update(positions)
    original_reference = manager.reference_positions
    original_rebuild_count = manager.rebuild_count

    result = simulate_npt(
        positions,
        np.zeros_like(positions),
        masses=np.ones((4,), dtype=np.float32),
        cell=cell,
        force_terms=(term, reject),
        neighbor_manager=manager,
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
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
        ),
    )

    assert result.barostat_attempts == 3
    assert result.barostat_accepted == 0
    assert result.final_cell is cell
    assert result.final_force_terms[0] is term
    assert result.final_force_terms[0].pme_plan is term.pme_plan
    assert manager.cell is cell
    assert manager.neighbor_list is original_neighbors
    assert manager.reference_positions is original_reference
    assert manager.rebuild_count == original_rebuild_count
    assert all(
        record["candidate_pme_plan_fingerprints"]
        != record["source_pme_plan_fingerprints"]
        for record in result.barostat_metadata["proposal_history"]
    )


def test_rejected_move_computes_the_committed_diagnostic_once(monkeypatch):
    positions = np.asarray(
        [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]],
        dtype=np.float32,
    )
    cell = Cell.cubic(8.0)
    recompute_count = 0
    committed_diagnostic = md_module._npt_production_with_final_barostat_state

    def recording_recompute(*args, **kwargs):
        nonlocal recompute_count
        recompute_count += 1
        return committed_diagnostic(*args, **kwargs)

    monkeypatch.setattr(
        md_module,
        "_npt_production_with_final_barostat_state",
        recording_recompute,
    )
    result = simulate_npt(
        positions,
        np.zeros_like(positions),
        masses=np.ones((2,), dtype=np.float32),
        cell=cell,
        force_terms=_RejectCellChangeTerm(cell.volume),
        config=SimulationConfig(
            dt=0.001,
            steps=1,
            sample_interval=1,
            diagnostic_interval=1,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
        ),
    )

    assert result.barostat_attempts == 1
    assert result.barostat_accepted == 0
    assert recompute_count == 1


def test_npt_computes_one_pressure_frame_per_committed_boundary(monkeypatch):
    legacy_pressure_call_count = 0
    pressure_from_virial_call_count = 0
    pressure_diagnostics = md_module._pressure_diagnostics
    pressure_from_virial = md_module._pressure_diagnostics_from_virial

    def recording_pressure(*args, **kwargs):
        nonlocal legacy_pressure_call_count
        legacy_pressure_call_count += 1
        return pressure_diagnostics(*args, **kwargs)

    def recording_pressure_from_virial(*args, **kwargs):
        nonlocal pressure_from_virial_call_count
        pressure_from_virial_call_count += 1
        return pressure_from_virial(*args, **kwargs)

    monkeypatch.setattr(
        md_module,
        "_pressure_diagnostics",
        recording_pressure,
    )
    monkeypatch.setattr(
        md_module,
        "_pressure_diagnostics_from_virial",
        recording_pressure_from_virial,
    )
    result = simulate_npt(
        np.asarray([[1.0, 1.0, 1.0]], dtype=np.float32),
        np.zeros((1, 3), dtype=np.float32),
        masses=np.ones((1,), dtype=np.float32),
        cell=Cell.cubic(8.0),
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(
            dt=0.001,
            steps=4,
            sample_interval=2,
            diagnostic_interval=2,
            pressure_diagnostics=True,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=2,
            seed=4,
        ),
    )

    assert legacy_pressure_call_count == 0
    assert pressure_from_virial_call_count == 3
    assert np.asarray(result.pressure).shape == (3,)


def test_barostat_uses_supplied_current_energy_without_recomputing_it():
    class CountingTerm:
        name = "counting"

        def __init__(self):
            self.calls = 0

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            self.calls += 1
            return mx.sum(positions * 0.0), mx.zeros_like(positions)

    term = CountingTerm()
    positions = mx.array([[1.0, 1.0, 1.0]], dtype=mx.float32)
    state = SimulationState(
        positions=positions,
        velocities=mx.zeros_like(positions),
        masses=mx.ones((1,), dtype=mx.float32),
        forces=mx.zeros_like(positions),
        step=0,
        time=0.0,
    )
    _attempt_barostat_move(
        state,
        (term,),
        Cell.cubic(8.0),
        current_energy=mx.array(0.0, dtype=mx.float32),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=1,
            seed=4,
        ),
        rng=np.random.default_rng(4),
        volume_step=0.01,
        constraints=None,
        boltzmann_constant=1.0,
    )

    assert term.calls == 1


def test_npt_reuses_committed_energy_and_forces_at_the_next_segment(monkeypatch):
    evaluator_calls = 0
    make_evaluator = md_module._make_energy_forces_evaluator

    def recording_factory(*args, **kwargs):
        evaluator = make_evaluator(*args, **kwargs)

        def recording_evaluator(positions):
            nonlocal evaluator_calls
            evaluator_calls += 1
            return evaluator(positions)

        return recording_evaluator

    monkeypatch.setattr(
        md_module,
        "_make_energy_forces_evaluator",
        recording_factory,
    )
    result = simulate_npt(
        np.asarray([[1.0, 1.0, 1.0]], dtype=np.float32),
        np.zeros((1, 3), dtype=np.float32),
        masses=np.ones((1,), dtype=np.float32),
        cell=Cell.cubic(8.0),
        force_terms=_ZeroForceTerm(),
        config=SimulationConfig(
            dt=0.001,
            steps=4,
            sample_interval=2,
            diagnostic_interval=2,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(
            temperature=0.0,
            friction=0.0,
            seed=11,
        ),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=2,
            seed=4,
        ),
    )

    assert result.barostat_attempts == 2
    assert evaluator_calls == result.barostat_attempts


def test_invalid_candidate_pme_cutoff_fails_before_candidate_energy():
    positions = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [4.0, 1.2, 1.1],
            [2.0, 3.0, 5.0],
            [6.0, 7.0, 8.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(12.0)
    guard = _SourceCellOnlyTerm(cell)

    with pytest.raises(ValueError, match="half the minimum box length"):
        simulate_npt(
            positions,
            np.zeros_like(positions),
            masses=np.ones((4,), dtype=np.float32),
            cell=cell,
            force_terms=(
                _small_bound_pme_term(cell, real_cutoff=5.9),
                guard,
            ),
            neighbor_manager=NeighborListManager(
                cell,
                cutoff=5.9,
                skin=0.0,
                backend="mlx_cell_blocks",
                block_size=2,
            ),
            config=SimulationConfig(
                dt=0.001,
                steps=1,
                sample_interval=1,
                diagnostic_interval=1,
                pressure_diagnostics=False,
            ),
            thermostat=LangevinThermostat(
                temperature=0.0,
                friction=0.0,
                seed=11,
            ),
            barostat=MonteCarloBarostat(
                pressure=0.0,
                temperature=1.0,
                interval=1,
                seed=3,
                max_log_volume_scale=0.1,
            ),
        )

    assert guard.evaluation_count > 0


def test_barostat_acceptance_uses_molecule_count_and_proposal_ratio():
    two_molecules = _barostat_log_acceptance_probability(
        delta_energy=0.5,
        pressure=0.2,
        old_volume=10.0,
        new_volume=11.0,
        molecule_count=2,
        beta=3.0,
        log_reverse_over_forward=0.25,
    )
    four_molecules = _barostat_log_acceptance_probability(
        delta_energy=0.5,
        pressure=0.2,
        old_volume=10.0,
        new_volume=11.0,
        molecule_count=4,
        beta=3.0,
        log_reverse_over_forward=0.25,
    )

    assert four_molecules - two_molecules == pytest.approx(
        2.0 * np.log(1.1)
    )
    # -3 (0.5 + 0.2 (11 - 10)) + 2 ln(1.1) + 0.25
    assert two_molecules == pytest.approx(-1.6593796403913500, abs=1.0e-12)


@pytest.mark.parametrize("mode", ["isotropic", "anisotropic", "membrane"])
def test_barostat_moves_sample_the_ideal_gas_volume_distribution(mode):
    """The proposals and the acceptance rule must sample p(V) = V^N exp(-P V / kT).

    This is a gamma distribution with mean (N + 1) kT / P and variance
    (N + 1) (kT / P)^2. The chain uses the barostat functions without a trajectory,
    so it can be long.
    """

    molecules, temperature, pressure = 30, 2.0, 0.5
    unit = temperature / pressure
    barostat = MonteCarloBarostat(
        pressure=pressure, temperature=temperature, mode=mode, max_log_volume_scale=0.35
    )
    rng = np.random.default_rng(91)
    # A volume below the step of 9 units is an error, and its probability is 6e-9.
    volume = (molecules + 1) * unit
    volumes = np.empty(24_000)
    for index in range(volumes.size):
        proposal = _barostat_proposal(barostat, rng, volume=volume, volume_step=9.0 * unit)
        candidate = volume * float(np.prod(proposal.scale_factors))
        log_acceptance = _barostat_log_acceptance_probability(
            delta_energy=0.0,
            pressure=pressure,
            old_volume=volume,
            new_volume=candidate,
            molecule_count=molecules,
            beta=1.0 / temperature,
            log_reverse_over_forward=proposal.log_reverse_over_forward,
        )
        if np.log(rng.random()) < log_acceptance:
            volume = candidate
        volumes[index] = volume
    # One missing factor of V in the membrane move shifts the mean by 3.2 percent.
    assert volumes.mean() == pytest.approx((molecules + 1) * unit, rel=0.016)
    assert volumes.var() == pytest.approx((molecules + 1) * unit**2, rel=0.12)


@pytest.mark.parametrize("mode", ["isotropic", "anisotropic", "membrane"])
def test_npt_acceptance_matches_the_metropolis_rule_with_interactions(mode):
    """Recompute every acceptance of `simulate_npt` in FP64 from the recorded scale factors.

    The time step is so small that only accepted barostat moves change the positions.
    """

    pressure, temperature, boltzmann, length = 0.03, 1.5, 0.7, 8.0
    # Three diatomic molecules move as rigid units.
    molecules = np.array([0, 0, 1, 1, 2, 2])
    centers = np.array([[1.0, 1.0, 1.0], [2.8, 1.4, 1.2], [1.2, 2.4, 7.2]])
    bond = np.array([[0.5, 0.2, -0.3], [-0.2, 0.5, 0.3], [0.3, -0.2, 0.5]])
    positions = np.stack([centers - bond, centers + bond], axis=1).reshape(-1, 3)
    result = simulate_npt(
        positions.astype(np.float32),
        np.zeros((6, 3), dtype=np.float32),
        # A move scales the geometric center, so the masses must not matter.
        masses=np.array([1.0, 9.0] * 3, dtype=np.float32),
        cell=Cell.cubic(length),
        force_terms=LennardJonesPotential(epsilon=0.6, sigma=1.1, cutoff=None, shift=False),
        molecule_ids=molecules,
        config=SimulationConfig(
            dt=1.0e-6,
            steps=16,
            sample_interval=16,
            diagnostic_interval=16,
            boltzmann_constant=boltzmann,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(temperature=temperature, friction=0.0, seed=1),
        barostat=MonteCarloBarostat(
            pressure=pressure,
            temperature=temperature,
            interval=1,
            seed=5,
            mode=mode,
            max_log_volume_scale=0.1,
        ),
    )

    def energy(points, lengths):
        left, right = np.triu_indices(6, k=1)
        delta = points[left] - points[right]
        delta -= lengths * np.round(delta / lengths)
        ratio = (1.1**2 / np.sum(delta**2, axis=1)) ** 3
        return np.sum(4.0 * 0.6 * (ratio**2 - ratio))

    lengths = np.full(3, length)
    beta = 1.0 / (boltzmann * temperature)
    largest_work = largest_energy = 0.0
    history = result.barostat_metadata["proposal_history"]
    assert len(history) == 16
    for record in history:
        scale = np.array(record["scale_factors"])
        geometric = positions.reshape(3, 2, 3).mean(axis=1)[molecules]
        moved = positions + geometric * (scale - 1.0)
        change = energy(moved, lengths * scale) - energy(positions, lengths)
        work = pressure * np.prod(lengths) * (np.prod(scale) - 1.0)
        # The membrane move is uniform in log area and log length, which adds one factor
        # of the volume ratio to the usual three.
        factors = 4.0 if mode == "membrane" else 3.0
        expected = -beta * (change + work) + factors * np.log(np.prod(scale))
        # FP32 positions and energies give up to 4e-5.
        assert record["log_acceptance"] == pytest.approx(expected, abs=3.0e-4)
        if record["accepted"]:
            positions, lengths = moved, lengths * scale
        largest_work = max(largest_work, abs(work))
        largest_energy = max(largest_energy, abs(change))
    # Both contributions are far above the limit, so the comparison can see their signs.
    assert largest_work > 0.15
    assert largest_energy > 0.15
    assert 0 < result.barostat_accepted < 16
    np.testing.assert_allclose(np.asarray(result.final_state.positions), positions, atol=1.0e-5)


def test_protocol_gate_accepts_first_monte_carlo_npt_path():
    report = validate_md_protocol_request(
        {"ensemble": "NPT", "barostat": "monte_carlo"},
        raise_on_blockers=True,
    )

    assert report.accepted
    assert report.ensemble == "NPT"
    assert report.metadata["proof_mode"] == "short_npt"
    assert report.metadata["barostat"] == "monte_carlo"
    assert report.metadata["barostat_status"] == "supported_monte_carlo"


def test_protocol_gate_accepts_membrane_monte_carlo_npt_path():
    report = validate_md_protocol_request(
        {"ensemble": "NPT", "barostat": "monte_carlo", "membrane_barostat": "xy"},
        raise_on_blockers=True,
    )

    assert report.accepted
    assert report.metadata["barostat"] == "monte_carlo_membrane"
    assert report.metadata["barostat_mode"] == "membrane"
    assert report.metadata["membrane_barostat"] is True


def test_protocol_gate_rejects_npt_with_nvt_proof_mode():
    report = validate_md_protocol_request(
        {"ensemble": "NPT", "barostat": "monte_carlo", "proof_mode": "short_nvt"},
    )

    assert not report.accepted
    assert report.ensemble == "NPT"
    assert report.metadata["proof_mode"] == "short_npt"
    assert report.blockers == ("unsupported_proof_mode",)
    assert report.metadata["unsupported_protocol_blockers"] == ["unsupported_proof_mode"]


@pytest.mark.parametrize("virial_mode", ["analytic", "finite_difference_oracle"])
def test_npt_pressure_diagnostics_use_molecular_virial_and_kinetic_tensor(virial_mode):
    # Two stretched diatomic molecules with nonzero internal relative velocities:
    # molecular bond virial is zero (intramolecular), while atomic bond virial and
    # atomic kinetic tensor differ substantially from their molecular values.
    positions = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [2.4, 1.0, 1.0],
            [5.0, 5.0, 5.0],
            [6.4, 5.0, 5.0],
        ],
        dtype=np.float32,
    )
    velocities = np.asarray(
        [
            [1.5, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, -1.5, 0.0],
        ],
        dtype=np.float32,
    )
    masses = np.ones((4,), dtype=np.float32)
    molecule_ids = np.asarray([0, 0, 1, 1], dtype=np.int32)
    cell = Cell.cubic(10.0)
    bonds = HarmonicBondPotential(
        bonds=[(0, 1), (2, 3)],
        k=[20.0, 20.0],
        length=[1.0, 1.0],
    )

    result = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=(bonds,),
        molecule_ids=molecule_ids,
        config=SimulationConfig(
            dt=0.001,
            steps=2,
            sample_interval=1,
            diagnostic_interval=1,
            pressure_diagnostics=True,
            pressure_virial_mode=virial_mode,
        ),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=11),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=1.0,
            interval=2,
            seed=4,
            max_log_volume_scale=0.02,
        ),
    )

    assert result.barostat_attempts == 1
    # Initial frame (step 0) and committed barostat boundary (step 2) must match
    # molecular pressure_tensor(..., molecule_ids=molecule_ids).
    expected_virial0, expected_ptensor0, expected_p0 = pressure_tensor(
        mx.array(positions),
        mx.array(velocities),
        mx.array(masses),
        bonds.energy_forces(mx.array(positions), cell)[1],
        (bonds,),
        cell=cell,
        pairs=None,
        molecule_ids=molecule_ids,
        virial_mode=virial_mode,
    )
    atomic_virial0, _, atomic_p0 = pressure_tensor(
        mx.array(positions),
        mx.array(velocities),
        mx.array(masses),
        bonds.energy_forces(mx.array(positions), cell)[1],
        (bonds,),
        cell=cell,
        pairs=None,
        molecule_ids=None,
        virial_mode=virial_mode,
    )
    assert abs(float(np.asarray(atomic_virial0)[0, 0])) > 1.0
    assert abs(float(np.asarray(atomic_p0))) > 1.0e-3

    np.testing.assert_allclose(
        np.asarray(result.virial_tensor)[0],
        np.asarray(expected_virial0),
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(result.pressure_tensor)[0],
        np.asarray(expected_ptensor0),
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(result.pressure)[0],
        np.asarray(expected_p0),
        atol=1.0e-5,
    )

    expected_virial_f, expected_ptensor_f, expected_p_f = pressure_tensor(
        result.final_state.positions,
        result.final_state.velocities,
        result.final_state.masses,
        result.final_state.forces,
        (bonds,),
        cell=result.final_cell,
        pairs=None,
        molecule_ids=molecule_ids,
        virial_mode=virial_mode,
    )
    np.testing.assert_allclose(
        np.asarray(result.virial_tensor)[-1],
        np.asarray(expected_virial_f),
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(result.pressure_tensor)[-1],
        np.asarray(expected_ptensor_f),
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(result.pressure)[-1],
        np.asarray(expected_p_f),
        atol=1.0e-5,
    )


def test_npt_threads_live_prng_key_in_o1_across_segments(monkeypatch):
    advance_calls = []
    original_advance = md_module._advance_prng_key

    def counting_advance(key, steps):
        advance_calls.append(int(steps))
        return original_advance(key, steps)

    monkeypatch.setattr(md_module, "_advance_prng_key", counting_advance)
    positions = np.asarray(
        [[1.0, 1.0, 1.0], [2.3, 1.0, 1.0], [1.0, 2.3, 1.0]],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    masses = np.ones((3,), dtype=np.float32)
    cell = Cell.cubic(8.0)
    barostat = MonteCarloBarostat(
        pressure=0.0,
        temperature=1.0,
        interval=2,
        seed=7,
        max_log_volume_scale=0.005,
    )
    thermostat = LangevinThermostat(temperature=1.0, friction=1.0, seed=19)

    continuous = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=LennardJonesPotential(cutoff=3.0),
        config=SimulationConfig(
            dt=0.001,
            steps=20,
            sample_interval=10,
            diagnostic_interval=10,
        ),
        thermostat=thermostat,
        barostat=barostat,
    )
    assert continuous.barostat_attempts == 10
    assert advance_calls == [0]

    advance_calls.clear()
    first = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=LennardJonesPotential(cutoff=3.0),
        config=SimulationConfig(
            dt=0.001,
            steps=10,
            sample_interval=10,
            diagnostic_interval=10,
        ),
        thermostat=thermostat,
        barostat=barostat,
    )
    resumed = simulate_npt(
        first.final_state.positions,
        first.final_state.velocities,
        masses=first.final_state.masses,
        cell=first.final_cell,
        force_terms=LennardJonesPotential(cutoff=3.0),
        config=SimulationConfig(
            dt=0.001,
            steps=10,
            sample_interval=10,
            diagnostic_interval=10,
            initial_step=first.final_state.step,
            initial_time=first.final_state.time,
        ),
        thermostat=LangevinThermostat(
            temperature=1.0,
            friction=1.0,
            seed=19,
            rng_step_offset=first.final_state.step,
        ),
        barostat=barostat,
        barostat_state=first.barostat_metadata,
    )
    assert advance_calls == [0, 10]
    np.testing.assert_allclose(
        np.asarray(resumed.final_state.positions),
        np.asarray(continuous.final_state.positions),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(resumed.final_state.velocities),
        np.asarray(continuous.final_state.velocities),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(resumed.final_cell.matrix),
        np.asarray(continuous.final_cell.matrix),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


@pytest.mark.parametrize("block_size", [1, 4])
def test_npt_decouples_barostat_segments_from_sampled_and_diagnostic_steps(block_size):
    positions = np.asarray(
        [[1.0, 1.0, 1.0], [2.4, 1.0, 1.0], [1.0, 2.4, 1.0]],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    masses = np.ones((3,), dtype=np.float32)
    cell = Cell.cubic(8.0)
    neighbor_manager = (
        NeighborListManager(cell, cutoff=3.0, skin=0.5) if block_size > 1 else None
    )
    events = []
    result = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=LennardJonesPotential(cutoff=3.0),
        neighbor_manager=neighbor_manager,
        config=SimulationConfig(
            dt=0.001,
            steps=100,
            sample_interval=40,
            diagnostic_interval=30,
            block_size=block_size,
        ),
        thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=13),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=0.5,
            interval=25,
            seed=5,
            max_log_volume_scale=0.005,
        ),
        reporters=events.append,
    )

    assert result.barostat_attempts == 4
    assert np.asarray(result.sampled_steps).tolist() == [0, 40, 80, 100]
    assert np.asarray(result.diagnostic_steps).tolist() == [0, 30, 60, 90, 100]
    assert result.sampled_positions.shape == (4, 3, 3)
    assert result.sampled_velocities.shape == (4, 3, 3)
    assert result.cell_matrix.shape == (4, 3, 3)
    assert result.volume.shape == (4,)
    assert result.potential_energy.shape == (5,)
    for values in result.potential_energy_by_term.values():
        assert values.shape == (5,)
    sample_events = [event for event in events if event.event_type == "sample"]
    diagnostic_events = [event for event in events if event.event_type == "diagnostic"]
    barostat_events = [event for event in events if event.event_type == "barostat"]
    assert [event.step for event in sample_events] == [0, 40, 80, 100]
    assert [event.step for event in diagnostic_events] == [0, 30, 60, 90, 100]
    assert [event.step for event in barostat_events] == [25, 50, 75, 100]
    assert all(event.cell is not None for event in events)
    np.testing.assert_allclose(
        np.asarray(sample_events[-1].cell.matrix),
        np.asarray(result.final_cell.matrix),
        atol=1.0e-6,
    )


def test_simulate_npt_avoids_clear_cache_hoists_topology_and_reuses_pipeline(monkeypatch):
    from mlx_atomistic.force_runtime import _PreparedForcePipeline

    positions = np.asarray(
        [[1.0, 1.0, 1.0], [2.05, 1.0, 1.0], [4.0, 4.0, 4.0], [5.05, 4.0, 4.0]],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    masses = np.asarray([12.0, 1.0, 12.0, 1.0], dtype=np.float32)
    cell = Cell.cubic(10.0)
    constraints = DistanceConstraints([(0, 1), (2, 3)], distances=[1.05, 1.05], max_iterations=8)
    molecule_ids = np.asarray([0, 0, 1, 1], dtype=np.int32)
    manager = NeighborListManager(cell, cutoff=3.0, skin=0.5)

    clear_cache_calls = 0
    orig_clear_cache = mx.clear_cache

    def spy_clear_cache(*args, **kwargs):
        nonlocal clear_cache_calls
        clear_cache_calls += 1
        return orig_clear_cache(*args, **kwargs)

    prepare_calls = 0
    orig_prepare = _PreparedForcePipeline.prepare

    @classmethod
    def spy_prepare(cls, *args, **kwargs):
        nonlocal prepare_calls
        prepare_calls += 1
        return orig_prepare(*args, **kwargs)

    coverage_check_calls = 0
    orig_coverage_check = md_module._require_barostat_constraint_coverage

    def spy_coverage_check(*args, **kwargs):
        nonlocal coverage_check_calls
        coverage_check_calls += 1
        return orig_coverage_check(*args, **kwargs)

    monkeypatch.setattr(mx, "clear_cache", spy_clear_cache)
    monkeypatch.setattr(_PreparedForcePipeline, "prepare", spy_prepare)
    monkeypatch.setattr(
        md_module,
        "_require_barostat_constraint_coverage",
        spy_coverage_check,
    )

    result = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=(
            HarmonicBondPotential([(0, 1), (2, 3)], k=[50.0, 50.0], length=[1.05, 1.05]),
            LennardJonesPotential(cutoff=3.0),
        ),
        neighbor_manager=manager,
        constraints=constraints,
        molecule_ids=molecule_ids,
        config=SimulationConfig(
            dt=0.001,
            steps=20,
            sample_interval=10,
            diagnostic_interval=10,
        ),
        thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=17),
        barostat=MonteCarloBarostat(
            pressure=0.0,
            temperature=0.5,
            interval=5,
            seed=7,
            max_log_volume_scale=0.01,
        ),
    )

    assert result.barostat_attempts == 4
    assert clear_cache_calls == 0
    assert prepare_calls == 1
    assert coverage_check_calls == 1
    assert result.final_cell._from_1d is True


def test_npt_direct_interaction32_energy_hook_avoids_diagnostic_pairs():
    class _FakeInteraction32NeighborList:
        interaction32 = object()
        tiles = None
        supports_tile_diagnostics = True

        @property
        def diagnostic_pairs(self):
            raise AssertionError("direct Interaction32 energy must not materialize pairs")

    class _BondedTerm:
        name = "bonded"
        uses_neighbor_list = False

        def energy_forces(self, pos, cell=None, pairs=None):
            assert pairs is None
            return mx.array(1.5, dtype=pos.dtype), mx.ones_like(pos)

    class _Interaction32EnergyTerm:
        name = "nonbonded"
        uses_neighbor_list = True
        _supports_interaction32_energy = True

        def _runtime_energy(self, pos, *, cell=None, pairs=None):
            assert pairs is fake_list.interaction32
            return mx.array(2.5, dtype=pos.dtype)

        def _runtime_energy_forces_with_components(self, pos, cell, pairs):
            assert pairs is fake_list.interaction32
            return (
                mx.array(2.5, dtype=pos.dtype),
                2.0 * mx.ones_like(pos),
                {"lj": mx.array(2.5, dtype=pos.dtype)},
            )

        def energy_forces(self, pos, cell=None, pairs=None):
            raise AssertionError("should use direct Interaction32 hook")

    fake_list = _FakeInteraction32NeighborList()
    terms = (_BondedTerm(), _Interaction32EnergyTerm())
    positions = mx.zeros((3, 3), dtype=mx.float32)
    cell = Cell.cubic(10.0)

    selected = md_module._select_diagnostic_pairs(
        fake_list,
        terms,
        cell=cell,
        pressure_diagnostics=False,
    )
    assert selected is fake_list.interaction32

    energy_only, no_forces = md_module._evaluate_energy_forces_for_neighbor_list(
        positions,
        terms,
        cell=cell,
        neighbor_list=fake_list,
        need_forces=False,
    )
    assert no_forces is None
    np.testing.assert_allclose(float(np.asarray(energy_only)), 4.0, atol=1.0e-6)

    energy_both, forces_both = md_module._evaluate_energy_forces_for_neighbor_list(
        positions,
        terms,
        cell=cell,
        neighbor_list=fake_list,
        need_forces=True,
    )
    np.testing.assert_allclose(float(np.asarray(energy_both)), 4.0, atol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(forces_both),
        np.full((3, 3), 3.0, dtype=np.float32),
        atol=1.0e-6,
    )


def test_prepared_cutoff_npt_runs_analytic_pressure_without_tracing_eager_virial(tmp_path):
    from dataclasses import replace

    from mlx_atomistic.prep.io import synthetic_prepared_system
    from mlx_atomistic.prep.runner import run_mlx

    source = synthetic_prepared_system()
    prepared = replace(
        source,
        constraints=source.bonds,
        constraint_distance=source.bond_length,
        molecule_ids=np.zeros(2, dtype=np.int32),
        cell_lengths=np.full(3, 24.0, dtype=np.float32),
    )
    result = run_mlx(
        prepared,
        out=tmp_path / "cutoff-npt.npz",
        steps=2,
        sample_interval=1,
        diagnostic_interval=1,
        temperature=1.0,
        restraint_k=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        constraint_max_iterations=40,
        protocol_overrides={
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "monte_carlo",
            "npt_barostat": True,
        },
        barostat_interval=1,
    )
    assert result.barostat_attempts == 2
    assert result.pressure.shape == (3,)
    assert np.isfinite(np.asarray(result.pressure)).all()
    assert np.isfinite(np.asarray(result.virial_tensor)).all()
    assert load_npz_trajectory(tmp_path / "cutoff-npt.npz").metadata["pressure_diagnostics"]
