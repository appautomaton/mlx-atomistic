import mlx.core as mx
import numpy as np

import mlx_atomistic.forcefields as forcefields
from mlx_atomistic.core import Cell
from mlx_atomistic.diagnostics import summarize_md_result
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.md import (
    LangevinThermostat,
    LennardJonesPotential,
    SimulationConfig,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.nonbonded import EwaldReferenceConfig
from mlx_atomistic.pme import PMEConfig


class CountingComponentTerm:
    name = "counting"
    supports_virial = True

    def __init__(self):
        self.total_calls = 0
        self.component_calls = 0

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        self.total_calls += 1
        return mx.sum(positions * 0.0), mx.zeros_like(positions)

    def energy_forces_with_components(self, positions, cell=None, pairs=None):
        del cell, pairs
        self.component_calls += 1
        energy = mx.sum(positions * 0.0)
        return energy, mx.zeros_like(positions), {"constant": energy}


def test_summarize_nve_result_reports_scalar_diagnostics():
    positions = np.array([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    result = simulate_nve(
        positions,
        velocities,
        cell=Cell.cubic(6.0),
        force_terms=LennardJonesPotential(cutoff=2.5),
        config=SimulationConfig(dt=0.001, steps=2, sample_interval=2),
    )

    summary = summarize_md_result(result)

    assert summary["ensemble"] == "nve"
    assert summary["steps"] == 2
    assert isinstance(summary["max_energy_drift"], float)
    assert isinstance(summary["final_pair_count"], int)
    assert isinstance(summary["final_rebuild_count"], int)


def test_summarize_nvt_result_reports_temperature_diagnostics():
    positions = np.array([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    result = simulate_nvt(
        positions,
        velocities,
        cell=Cell.cubic(6.0),
        force_terms=LennardJonesPotential(cutoff=2.5),
        config=SimulationConfig(dt=0.001, steps=2, sample_interval=2),
        thermostat=LangevinThermostat(temperature=1.5, friction=1.0, seed=2),
    )

    summary = summarize_md_result(result)

    assert summary["ensemble"] == "nvt"
    assert summary["target_temperature"] == 1.5
    assert isinstance(summary["final_temperature_error"], float)
    assert isinstance(summary["mean_temperature_error"], float)


def test_non_diagnostic_nve_steps_use_total_force_path_but_keep_components():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    term = CountingComponentTerm()

    result = simulate_nve(
        positions,
        velocities,
        force_terms=term,
        config=SimulationConfig(
            dt=0.001,
            steps=3,
            sample_interval=3,
            diagnostic_interval=2,
            pressure_diagnostics=False,
        ),
    )

    assert np.asarray(result.diagnostic_steps).tolist() == [0, 2, 3]
    assert set(result.potential_energy_by_term) == {"counting.constant"}
    assert term.component_calls == 3
    assert term.total_calls == 1


def test_non_diagnostic_nvt_steps_use_total_force_path_but_keep_components():
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    term = CountingComponentTerm()

    result = simulate_nvt(
        positions,
        velocities,
        force_terms=term,
        config=SimulationConfig(
            dt=0.001,
            steps=3,
            sample_interval=3,
            diagnostic_interval=2,
            pressure_diagnostics=False,
        ),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=7),
    )

    assert np.asarray(result.diagnostic_steps).tolist() == [0, 2, 3]
    assert set(result.potential_energy_by_term) == {"counting.constant"}
    assert term.component_calls == 3
    assert term.total_calls == 1


def test_ewald_total_force_path_skips_component_builder(monkeypatch):
    positions = np.array(
        [[1.0, 1.0, 1.0], [3.0, 2.0, 1.5], [2.0, 4.0, 3.0]],
        dtype=np.float32,
    )
    cell = Cell.cubic(8.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0],
        charges=[1.0, -0.5, -0.5],
        electrostatics="ewald_reference",
        ewald_config=EwaldReferenceConfig(alpha=0.35, real_cutoff=4.0, reciprocal_cutoff=3),
    )
    expected_energy, expected_forces, expected_components = term.energy_forces_with_components(
        positions,
        cell,
    )

    def component_builder_was_called(*args, **kwargs):
        raise AssertionError("component Ewald path should not run")

    monkeypatch.setattr(
        forcefields,
        "ewald_reference_coulomb_energy_forces",
        component_builder_was_called,
    )

    energy, forces = term.energy_forces(positions, cell)

    np.testing.assert_allclose(np.array(energy), np.array(expected_energy), atol=1e-6)
    np.testing.assert_allclose(np.array(forces), np.array(expected_forces), atol=1e-6)
    assert set(expected_components) >= {"coulomb_real", "coulomb_reciprocal", "coulomb_self"}


def test_pme_total_force_path_skips_component_builder(monkeypatch):
    positions = np.array(
        [[1.0, 1.0, 1.0], [4.0, 1.2, 1.1], [2.0, 3.0, 5.0]],
        dtype=np.float32,
    )
    cell = Cell.cubic(12.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.0, 0.0, 0.0],
        charges=[1.0, -0.5, -0.5],
        cutoff=5.0,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(12, 12, 12), alpha=0.35, real_cutoff=5.0),
    )
    expected_energy, expected_forces, expected_components = term.energy_forces_with_components(
        positions,
        cell,
    )

    def component_builder_was_called(*args, **kwargs):
        raise AssertionError("component PME path should not run")

    monkeypatch.setattr(forcefields, "pme_coulomb_energy_forces", component_builder_was_called)

    energy, forces = term.energy_forces(positions, cell)

    np.testing.assert_allclose(np.array(energy), np.array(expected_energy), atol=1e-6)
    np.testing.assert_allclose(np.array(forces), np.array(expected_forces), atol=1e-6)
    assert expected_components["pme_diagnostics"].mesh_shape == (12, 12, 12)


def test_summarize_md_result_sparse_resumed_unretained_and_nonfinite_cases():
    from types import SimpleNamespace

    import pytest

    from mlx_atomistic.benchmarks import lj_md as lj_benchmark
    from mlx_atomistic.benchmarks import stability as stability_benchmark
    from mlx_atomistic.md import (
        MonteCarloBarostat,
        SimulationState,
        simulate,
        simulate_npt,
    )

    positions = np.array([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0]], dtype=np.float32)
    velocities = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]], dtype=np.float32)
    cell = Cell.cubic(6.0)
    pot = LennardJonesPotential(cutoff=2.5)
    thermo = LangevinThermostat(temperature=1.0, friction=1.0, seed=11)
    baro = MonteCarloBarostat(pressure=0.0, temperature=1.0, interval=5, seed=13)

    # 1. Sparse diagnostics with uneven final stride report actual steps, not sample count - 1.
    sparse = simulate_nve(
        positions,
        velocities,
        cell=cell,
        force_terms=pot,
        config=SimulationConfig(
            dt=0.001,
            steps=10,
            sample_interval=10,
            diagnostic_interval=4,
        ),
    )
    s_sparse = summarize_md_result(sparse)
    assert s_sparse["steps"] == 10
    assert s_sparse["initial_step"] == 0
    assert s_sparse["final_step"] == 10
    assert s_sparse["diagnostic_samples"] == 4
    assert s_sparse["initial_time"] == pytest.approx(0.0)
    assert s_sparse["final_time"] == pytest.approx(0.01)
    assert s_sparse["elapsed_time"] == pytest.approx(0.01)
    assert s_sparse["finite"] is True
    assert isinstance(s_sparse["max_energy_drift"], float)
    assert np.isfinite(s_sparse["max_energy_drift"])

    # 2. Resumed nonzero initial_step and initial_time across NVE, NVT, and NPT.
    resumed_cfg = SimulationConfig(
        dt=0.001,
        steps=10,
        initial_step=100,
        initial_time=0.5,
        sample_interval=10,
        diagnostic_interval=4,
    )
    resumed_nve = simulate_nve(
        positions, velocities, cell=cell, force_terms=pot, config=resumed_cfg
    )
    resumed_nvt = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=pot,
        thermostat=thermo,
        config=resumed_cfg,
    )
    resumed_npt = simulate_npt(
        positions,
        velocities,
        cell=cell,
        force_terms=pot,
        thermostat=thermo,
        barostat=baro,
        config=resumed_cfg,
    )
    for expected_ens, res in (
        ("nve", resumed_nve),
        ("nvt", resumed_nvt),
        ("npt", resumed_npt),
    ):
        summary = summarize_md_result(res)
        assert summary["ensemble"] == expected_ens
        assert summary["steps"] == 10
        assert summary["initial_step"] == 100
        assert summary["final_step"] == 110
        assert summary["diagnostic_samples"] == 4
        assert summary["initial_time"] == pytest.approx(0.5)
        assert summary["final_time"] == pytest.approx(0.51)
        assert summary["elapsed_time"] == pytest.approx(0.01, abs=1e-6)
        assert summary["finite"] is True
        assert isinstance(summary["max_energy_drift"], float)
        if expected_ens == "npt":
            assert summary["target_pressure"] == pytest.approx(0.0)

    # 3. No retention (diagnostics and frames disabled): never invent steps=0,
    #    steps=final_step, or max_energy_drift=0.0.
    for init_step, init_time in ((0, 0.0), (100, 0.5)):
        noretain_cfg = SimulationConfig(
            dt=0.001,
            steps=10,
            initial_step=init_step,
            initial_time=init_time,
            sample_interval=10,
            diagnostic_interval=4,
            retain_diagnostics=False,
            retain_sampled_frames=False,
        )
        res_nr = simulate_nvt(
            positions,
            velocities,
            cell=cell,
            force_terms=pot,
            thermostat=thermo,
            config=noretain_cfg,
        )
        s_nr = summarize_md_result(res_nr)
        assert s_nr["steps"] is None
        assert s_nr["initial_step"] is None
        assert s_nr["final_step"] == init_step + 10
        assert s_nr["diagnostic_samples"] == 1
        assert s_nr["initial_time"] is None
        assert s_nr["final_time"] == pytest.approx(init_time + 0.01)
        assert s_nr["elapsed_time"] is None
        assert s_nr["finite"] is True
        assert s_nr["initial_temperature"] is None
        assert s_nr["mean_temperature"] is None
        assert s_nr["initial_total_energy"] is None
        assert s_nr["max_energy_drift"] is None
        assert s_nr["mean_temperature_error"] is None
        assert s_nr["max_constraint_error"] is None
        assert isinstance(s_nr["final_temperature"], float)
        assert isinstance(s_nr["final_total_energy"], float)
        assert isinstance(s_nr["final_temperature_error"], float)
        assert isinstance(s_nr["final_pair_count"], int)

        # Direct stability benchmark caller handles None drift cleanly.
        row = stability_benchmark._result_row(
            case="noretain",
            ensemble="nvt",
            particles=2,
            steps=10,
            dt=0.001,
            elapsed=0.01,
            result=res_nr,
        )
        assert row.max_energy_drift is None
        assert row.relative_energy_drift is None
        assert row.initial_temperature is None
        assert row.mean_temperature is None
        assert isinstance(row.final_temperature, float)
        assert row.finite is True
        assert row.has_nonfinite is False

    # 4. No diagnostic retention WITH retained sampled frames resolves steps and
    #    elapsed_time from sampled_steps, while keeping drift explicitly None.
    noretain_with_frames = simulate_nve(
        positions,
        velocities,
        cell=cell,
        force_terms=pot,
        config=SimulationConfig(
            dt=0.001,
            steps=10,
            initial_step=100,
            initial_time=0.5,
            sample_interval=5,
            diagnostic_interval=4,
            retain_diagnostics=False,
            retain_sampled_frames=True,
        ),
    )
    s_nr_frames = summarize_md_result(noretain_with_frames)
    assert s_nr_frames["steps"] == 10
    assert s_nr_frames["initial_step"] == 100
    assert s_nr_frames["final_step"] == 110
    assert s_nr_frames["elapsed_time"] == pytest.approx(0.01, abs=1e-6)
    assert s_nr_frames["initial_total_energy"] is None
    assert s_nr_frames["max_energy_drift"] is None
    assert isinstance(s_nr_frames["final_total_energy"], float)

    # 5. Zero-step runs distinguish measured zero drift from unavailable drift.
    zero_fresh = simulate_nve(
        positions,
        velocities,
        cell=cell,
        force_terms=pot,
        config=SimulationConfig(dt=0.001, steps=0, sample_interval=1),
    )
    s_zero = summarize_md_result(zero_fresh)
    assert s_zero["steps"] == 0
    assert s_zero["initial_step"] == 0
    assert s_zero["final_step"] == 0
    assert s_zero["max_energy_drift"] == 0.0

    zero_resumed = simulate_nve(
        positions,
        velocities,
        cell=cell,
        force_terms=pot,
        config=SimulationConfig(
            dt=0.001,
            steps=0,
            initial_step=100,
            initial_time=0.5,
            sample_interval=1,
            retain_sampled_frames=True,
        ),
    )
    s_zero_res = summarize_md_result(zero_resumed)
    assert s_zero_res["steps"] == 0
    assert s_zero_res["initial_step"] == 100
    assert s_zero_res["final_step"] == 100
    assert s_zero_res["elapsed_time"] == pytest.approx(0.0)
    assert s_zero_res["max_energy_drift"] == 0.0

    # 6. Legacy SimulationResult preserves dense step inference without time metadata.
    legacy = simulate(positions, velocities, cell=cell, potential=pot, dt=0.001, steps=5)
    s_legacy = summarize_md_result(legacy)
    assert s_legacy["steps"] == 5
    assert s_legacy["initial_step"] == 0
    assert s_legacy["final_step"] == 5
    assert s_legacy["initial_time"] is None
    assert s_legacy["final_time"] is None
    assert s_legacy["elapsed_time"] is None
    assert s_legacy["finite"] is True

    # 7. Empty diagnostics, truncated windows, and non-finite final state or energy.
    empty_res = SimpleNamespace(
        total_energy=np.array([], dtype=np.float32),
        temperature=np.array([], dtype=np.float32),
        diagnostic_steps=np.array([], dtype=np.int32),
        diagnostic_time=np.array([], dtype=np.float32),
        sampled_steps=np.array([10, 20], dtype=np.int32),
        sampled_time=np.array([0.1, 0.2], dtype=np.float32),
        pair_count=np.array([], dtype=np.int32),
        rebuild_count=np.array([], dtype=np.int32),
        constraint_max_error=np.array([], dtype=np.float32),
        potential_energy_by_term={"lj": np.array([], dtype=np.float32)},
        final_state=SimulationState(
            positions=mx.array(positions),
            velocities=mx.array(velocities),
            masses=mx.ones((2,), dtype=mx.float32),
            forces=mx.zeros_like(mx.array(positions)),
            step=20,
            time=0.2,
        ),
    )
    s_empty = summarize_md_result(empty_res)
    assert s_empty["steps"] == 10
    assert s_empty["diagnostic_samples"] == 0
    assert s_empty["max_energy_drift"] is None
    assert s_empty["final_total_energy"] is None
    assert s_empty["final_pair_count"] is None
    assert s_empty["final_potential_energy_by_term"] == {"lj": None}
    assert s_empty["mean_potential_energy_by_term"] == {"lj": None}

    truncated_tail = SimpleNamespace(
        total_energy=np.array([-1.0, -0.9], dtype=np.float64),
        temperature=np.array([1.0, 1.1], dtype=np.float64),
        diagnostic_steps=np.array([0, 5], dtype=np.int32),
        sampled_steps=np.array([0, 5], dtype=np.int32),
        final_state=SimpleNamespace(step=10, time=0.01),
    )
    s_tail = summarize_md_result(truncated_tail)
    assert s_tail["steps"] == 10
    assert s_tail["initial_total_energy"] == pytest.approx(-1.0)
    assert s_tail["final_total_energy"] is None
    assert s_tail["max_energy_drift"] is None

    nan_positions = positions.copy()
    nan_positions[0, 0] = np.nan
    nan_final_state = SimpleNamespace(
        total_energy=np.array([-1.0, -1.0], dtype=np.float64),
        temperature=np.array([1.0, 1.0], dtype=np.float64),
        potential_energy=np.array([-1.5, -1.5], dtype=np.float64),
        kinetic_energy=np.array([0.5, 0.5], dtype=np.float64),
        diagnostic_steps=np.array([0, 2], dtype=np.int32),
        final_state=SimulationState(
            positions=mx.array(nan_positions),
            velocities=mx.array(velocities),
            masses=mx.ones((2,), dtype=mx.float32),
            forces=mx.zeros_like(mx.array(positions)),
            step=2,
            time=0.002,
        ),
    )
    s_nan_pos = summarize_md_result(nan_final_state)
    assert s_nan_pos["finite"] is False
    row_nan = stability_benchmark._result_row(
        case="nan-final",
        ensemble="nve",
        particles=2,
        steps=2,
        dt=0.001,
        elapsed=0.01,
        result=nan_final_state,
    )
    assert row_nan.finite is False
    assert row_nan.has_nonfinite is True

    nan_zero_step = SimpleNamespace(
        total_energy=np.array([np.nan], dtype=np.float64),
        temperature=np.array([1.0], dtype=np.float64),
        diagnostic_steps=np.array([0], dtype=np.int32),
        final_state=SimpleNamespace(step=0, time=0.0),
    )
    s_nan_zero = summarize_md_result(nan_zero_step)
    assert s_nan_zero["finite"] is False
    assert np.isnan(s_nan_zero["max_energy_drift"])

    # Invalid non-monotonic step metadata fails closed.
    bad_steps = SimpleNamespace(
        total_energy=np.array([-1.0, -1.0], dtype=np.float64),
        temperature=np.array([1.0, 1.0], dtype=np.float64),
        diagnostic_steps=np.array([5, 2], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="non-decreasing"):
        summarize_md_result(bad_steps)

    # 8. Direct benchmark callers stay consistent on standard retained runs.
    bonded_row = stability_benchmark.run_bonded_nve_case(dt=0.001, steps=4)
    assert bonded_row.steps == 4
    assert bonded_row.finite is True
    assert isinstance(bonded_row.max_energy_drift, float)
    assert isinstance(bonded_row.relative_energy_drift, float)

    lj_row = lj_benchmark.run_case(
        particles=32,
        steps=2,
        mode="dynamic-neighbor",
        density=0.5,
        temperature=1.0,
        seed=3,
    )
    assert lj_row.steps == 2
    assert isinstance(lj_row.energy_drift, float)
    assert isinstance(lj_row.mean_temperature, float)
    assert isinstance(lj_row.final_temperature, float)
