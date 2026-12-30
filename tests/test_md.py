import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.md import LennardJonesPotential, simulate


def test_lj_energy_minimum_near_sigma_root_sixth_two():
    potential = LennardJonesPotential(cutoff=None)
    r_min = 2.0 ** (1.0 / 6.0)
    energy, forces = potential.energy_forces(np.array([[0.0, 0.0, 0.0], [r_min, 0.0, 0.0]]))

    np.testing.assert_allclose(np.array(energy), -1.0, atol=1e-6)
    np.testing.assert_allclose(np.array(forces), np.zeros((2, 3)), atol=1e-5)


def test_lj_force_repulsive_and_attractive_regions():
    potential = LennardJonesPotential(cutoff=None)

    _, repulsive = potential.energy_forces(np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]]))
    _, attractive = potential.energy_forces(np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]))

    assert np.array(repulsive)[0, 0] < 0.0
    assert np.array(attractive)[0, 0] > 0.0


def test_lj_forces_are_pairwise_antisymmetric():
    potential = LennardJonesPotential(cutoff=None)
    _, forces = potential.energy_forces(np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]]))
    forces = np.array(forces)

    np.testing.assert_allclose(forces[0], -forces[1], atol=1e-6)


def test_lj_periodic_minimum_image_energy_matches_short_distance():
    potential = LennardJonesPotential(cutoff=None)
    cell = Cell.cubic(10.0)

    periodic_energy, _ = potential.energy_forces(
        np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]]),
        cell,
    )
    direct_energy, _ = potential.energy_forces(np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))

    np.testing.assert_allclose(np.array(periodic_energy), np.array(direct_energy), atol=1e-6)


def test_short_nve_simulation_keeps_total_energy_bounded():
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.3, 1.0, 1.0],
            [1.0, 2.3, 1.0],
            [2.3, 2.3, 1.0],
        ],
        dtype=np.float32,
    )
    velocities = np.array(
        [
            [0.02, 0.01, 0.0],
            [-0.02, 0.01, 0.0],
            [0.02, -0.01, 0.0],
            [-0.02, -0.01, 0.0],
        ],
        dtype=np.float32,
    )
    result = simulate(
        positions,
        velocities,
        cell=Cell.cubic(6.0),
        potential=LennardJonesPotential(cutoff=2.5),
        dt=0.002,
        steps=25,
    )

    total_energy = np.array(result.total_energy)
    drift = np.max(np.abs(total_energy - total_energy[0]))
    assert np.isfinite(total_energy).all()
    assert drift < 1e-3


def test_speculative_split_forces_match_synchronous_across_hit_promotion_and_rebuild(
    monkeypatch,
):
    import mlx.core as mx

    import mlx_atomistic.md as md_module
    from mlx_atomistic.constraints import DistanceConstraints
    from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
    from mlx_atomistic.md import (
        LangevinThermostat,
        SimulationConfig,
        simulate_nvt,
    )
    from mlx_atomistic.neighbors import NeighborListManager
    from mlx_atomistic.pme import PMEConfig

    cell = Cell.cubic(12.0)
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.05, 1.0, 1.0],
            [4.5, 4.2, 4.0],
            [5.6, 4.3, 4.1],
        ],
        dtype=np.float32,
    )
    velocities = np.array(
        [
            [2.5, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [-1.5, 0.5, 0.0],
            [-1.5, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    masses = np.array([12.0, 12.0, 12.0, 12.0], dtype=np.float32)

    class _CountingBond(HarmonicBondPotential):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            object.__setattr__(self, "_call_counter", [0])

        def energy_forces(self, pos, cell=None, pairs=None):
            self._call_counter[0] += 1
            return super().energy_forces(pos, cell=cell, pairs=pairs)

    def make_terms():
        bond = _CountingBond([(2, 3)], k=[20.0], length=[1.1])
        pme = NonbondedPotential(
            sigma=[3.0, 3.0, 3.0, 3.0],
            epsilon=[0.1, 0.1, 0.1, 0.1],
            charges=[0.4, -0.4, 0.4, -0.4],
            cutoff=4.0,
            electrostatics="pme",
            pme_config=PMEConfig(mesh_shape=(10, 10, 10), alpha=0.35, real_cutoff=4.0),
        ).bind_pme_plan(cell)
        return (bond, pme), bond

    def run_case(*, speculative: bool):
        terms, bond = make_terms()
        pme = terms[1]
        indep_pme_calls = 0
        dep_pme_calls = 0
        orig_indep = pme._neighbor_independent_forces_from_binding
        orig_dep = pme._neighbor_dependent_forces_from_binding

        def spy_indep(*args, **kwargs):
            nonlocal indep_pme_calls
            indep_pme_calls += 1
            return orig_indep(*args, **kwargs)

        def spy_dep(*args, **kwargs):
            nonlocal dep_pme_calls
            dep_pme_calls += 1
            return orig_dep(*args, **kwargs)

        object.__setattr__(pme, "_neighbor_independent_forces_from_binding", spy_indep)
        object.__setattr__(pme, "_neighbor_dependent_forces_from_binding", spy_dep)

        manager = NeighborListManager(
            cell,
            cutoff=4.0,
            skin=0.12,
            check_interval=1,
            displacement_check_backend="mlx_scalar",
        )
        # Simulate an inner->outer schedule swap on step 2 (miss without rebuild),
        # a normal hit on step 1, and a full neighbor rebuild on later steps.
        finish_step = {"count": 0}
        orig_finish = manager._finish_speculative_update

        def finish_with_promotion(probe):
            finish_step["count"] += 1
            result = orig_finish(probe)
            if finish_step["count"] == 2:
                # Build an outer-skin list at the same positions to simulate promotion.
                outer = NeighborListManager(cell, cutoff=4.0, skin=0.5).update(probe.positions)
                manager.neighbor_list = outer
                return outer
            return result

        if speculative:
            monkeypatch.setattr(manager, "_finish_speculative_update", finish_with_promotion)
        monkeypatch.setattr(
            md_module,
            "_async_force_submission_enabled",
            lambda *args, **kwargs: speculative,
        )
        constraints = DistanceConstraints([(0, 1)], distances=[1.05], max_iterations=8)
        result = simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            neighbor_manager=manager,
            constraints=constraints,
            config=SimulationConfig(
                dt=0.01,
                steps=6,
                sample_interval=6,
                diagnostic_interval=6,
            ),
            thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=7),
        )
        mx.eval(
            result.final_state.positions,
            result.final_state.velocities,
            result.final_state.forces,
        )
        return result, manager, bond._call_counter[0], indep_pme_calls, dep_pme_calls

    spec_result, spec_mgr, spec_bond_calls, spec_indep, spec_dep = run_case(speculative=True)
    sync_result, sync_mgr, sync_bond_calls, _, _ = run_case(speculative=False)

    assert spec_mgr.rebuild_count >= 2
    assert sync_mgr.rebuild_count >= 2
    # 5 non-diagnostic steps: independent PME/bonded terms run ONCE per step even
    # across outer-shell promotion and full neighbor rebuilds, while dependent
    # direct forces re-run on misses (> 5 calls).
    assert spec_indep == 5
    assert spec_dep > 5
    assert spec_bond_calls == sync_bond_calls

    np.testing.assert_allclose(
        np.asarray(spec_result.final_state.positions),
        np.asarray(sync_result.final_state.positions),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(spec_result.final_state.velocities),
        np.asarray(sync_result.final_state.velocities),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(spec_result.final_state.forces),
        np.asarray(sync_result.final_state.forces),
        rtol=1.0e-5,
        atol=1.0e-5,
    )

    # Also verify simulate_nve speculative split reuse across hits and rebuilds.
    from mlx_atomistic.md import simulate_nve

    def run_nve(*, speculative: bool):
        terms, bond = make_terms()
        pme = terms[1]
        indep_calls = 0
        dep_calls = 0
        orig_indep = pme._neighbor_independent_forces_from_binding
        orig_dep = pme._neighbor_dependent_forces_from_binding

        def spy_indep(*args, **kwargs):
            nonlocal indep_calls
            indep_calls += 1
            return orig_indep(*args, **kwargs)

        def spy_dep(*args, **kwargs):
            nonlocal dep_calls
            dep_calls += 1
            return orig_dep(*args, **kwargs)

        object.__setattr__(pme, "_neighbor_independent_forces_from_binding", spy_indep)
        object.__setattr__(pme, "_neighbor_dependent_forces_from_binding", spy_dep)
        manager = NeighborListManager(
            cell,
            cutoff=4.0,
            skin=0.12,
            check_interval=1,
            displacement_check_backend="mlx_scalar",
        )
        monkeypatch.setattr(
            md_module,
            "_nve_async_force_submission_enabled",
            lambda *args, **kwargs: speculative,
        )
        constraints = DistanceConstraints([(0, 1)], distances=[1.05], max_iterations=8)
        res = simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            neighbor_manager=manager,
            constraints=constraints,
            config=SimulationConfig(dt=0.01, steps=5, sample_interval=5, diagnostic_interval=5),
        )
        mx.eval(res.final_state.positions, res.final_state.velocities, res.final_state.forces)
        return res, manager, bond._call_counter[0], indep_calls, dep_calls

    nve_spec, nve_spec_mgr, nve_spec_bond, nve_indep, nve_dep = run_nve(speculative=True)
    nve_sync, _, nve_sync_bond, _, _ = run_nve(speculative=False)
    assert nve_spec_mgr.rebuild_count >= 2
    assert nve_indep == 4
    assert nve_dep > 4
    assert nve_spec_bond == nve_sync_bond
    np.testing.assert_allclose(
        np.asarray(nve_spec.final_state.positions),
        np.asarray(nve_sync.final_state.positions),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(nve_spec.final_state.forces),
        np.asarray(nve_sync.final_state.forces),
        rtol=1.0e-5,
        atol=1.0e-5,
    )


def test_check_interval_gt_one_uses_prepared_force_pipeline_and_matches_interval_one(
    monkeypatch,
):
    from mlx_atomistic.force_runtime import _PreparedForcePipeline
    from mlx_atomistic.md import (
        LangevinThermostat,
        SimulationConfig,
        simulate_nve,
        simulate_nvt,
    )
    from mlx_atomistic.neighbors import NeighborListManager

    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.3, 1.0, 1.0],
            [1.0, 2.3, 1.0],
            [2.3, 2.3, 1.0],
        ],
        dtype=np.float32,
    )
    velocities = np.array(
        [
            [0.02, 0.01, 0.0],
            [-0.02, 0.01, 0.0],
            [0.02, -0.01, 0.0],
            [-0.02, -0.01, 0.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.cubic(6.0)
    potential = LennardJonesPotential(cutoff=2.5)
    prepare_calls = 0
    original_prepare = _PreparedForcePipeline.prepare

    @classmethod
    def spy_prepare(cls, *args, **kwargs):
        nonlocal prepare_calls
        prepare_calls += 1
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(_PreparedForcePipeline, "prepare", spy_prepare)

    config = SimulationConfig(dt=0.002, steps=12, sample_interval=6, diagnostic_interval=6)
    nve_1 = simulate_nve(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=1.0, check_interval=1),
        config=config,
    )
    nve_5 = simulate_nve(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=1.0, check_interval=5),
        config=config,
    )
    thermostat = LangevinThermostat(temperature=0.5, friction=0.5, seed=11)
    nvt_1 = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=1.0, check_interval=1),
        config=config,
        thermostat=thermostat,
    )
    nvt_5 = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        neighbor_manager=NeighborListManager(cell, cutoff=2.5, skin=1.0, check_interval=5),
        config=config,
        thermostat=thermostat,
    )

    assert prepare_calls == 4
    np.testing.assert_allclose(
        np.asarray(nve_5.final_state.positions),
        np.asarray(nve_1.final_state.positions),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(nve_5.total_energy),
        np.asarray(nve_1.total_energy),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(nvt_5.final_state.positions),
        np.asarray(nvt_1.final_state.positions),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(nvt_5.total_energy),
        np.asarray(nvt_1.total_energy),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_streaming_dcd_reporter_and_retain_sampled_frames_false(tmp_path):
    import struct

    from mlx_atomistic.io import StreamingDCDReporter, read_dcd_frames
    from mlx_atomistic.md import (
        LangevinThermostat,
        MonteCarloBarostat,
        SimulationConfig,
        simulate_npt,
        simulate_nve,
        simulate_nvt,
    )

    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.3, 1.0, 1.0],
            [1.0, 2.3, 1.0],
            [2.3, 2.3, 1.0],
        ],
        dtype=np.float32,
    )
    velocities = np.array(
        [
            [0.02, 0.01, 0.0],
            [-0.02, 0.01, 0.0],
            [0.02, -0.01, 0.0],
            [-0.02, -0.01, 0.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.orthorhombic([6.0, 6.5, 7.0])
    potential = LennardJonesPotential(cutoff=2.5)

    # NVE streaming with retain_sampled_frames=False matches retained reference.
    nve_ref = simulate_nve(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(dt=0.002, steps=6, sample_interval=2, diagnostic_interval=3),
    )
    nve_dcd_path = tmp_path / "nve.dcd"
    with StreamingDCDReporter(nve_dcd_path, dt=0.002) as dcd:
        nve_stream = simulate_nve(
            positions,
            velocities,
            cell=cell,
            force_terms=potential,
            config=SimulationConfig.production(
                dt=0.002,
                steps=6,
                sample_interval=2,
                diagnostic_interval=3,
            ),
            reporters=dcd,
        )
        # Header counts must already be updated live before close().
        live = read_dcd_frames(nve_dcd_path)
        assert live.n_frames == 4
        assert live.istart == 0
        assert live.nsavc == 2
        assert live.nstep == 6

    assert nve_stream.sampled_positions.shape == (0, 4, 3)
    assert nve_stream.sampled_velocities.shape == (0, 4, 3)
    assert nve_stream.sampled_steps.shape == (0,)
    assert nve_stream.sampled_time.shape == (0,)
    np.testing.assert_allclose(
        np.asarray(nve_stream.final_state.positions),
        np.asarray(nve_ref.final_state.positions),
        atol=1.0e-6,
    )
    nve_dcd = read_dcd_frames(nve_dcd_path)
    np.testing.assert_allclose(
        nve_dcd.positions,
        np.asarray(nve_ref.sampled_positions),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        nve_dcd.unit_cell_lengths,
        np.broadcast_to([6.0, 6.5, 7.0], (4, 3)),
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        nve_dcd.unit_cell_angles,
        np.full((4, 3), 90.0),
        atol=1.0e-5,
    )
    # Verify raw binary header offset 8 stores NSET=4 and CORD magic at offset 4.
    raw = nve_dcd_path.read_bytes()
    assert raw[4:8] == b"CORD"
    assert struct.unpack("<3i", raw[8:20]) == (4, 0, 2)

    # NVT streaming with retain_sampled_frames=False.
    thermostat = LangevinThermostat(temperature=0.5, friction=1.0, seed=17)
    nvt_ref = simulate_nvt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(dt=0.002, steps=6, sample_interval=3, diagnostic_interval=3),
        thermostat=thermostat,
    )
    nvt_dcd_path = tmp_path / "nvt.dcd"
    with StreamingDCDReporter(nvt_dcd_path, dt=0.002) as dcd:
        nvt_stream = simulate_nvt(
            positions,
            velocities,
            cell=cell,
            force_terms=potential,
            config=SimulationConfig.production(
                dt=0.002,
                steps=6,
                sample_interval=3,
                diagnostic_interval=3,
            ),
            thermostat=thermostat,
            reporters=dcd,
        )
    assert nvt_stream.sampled_positions.shape == (0, 4, 3)
    nvt_dcd = read_dcd_frames(nvt_dcd_path)
    assert nvt_dcd.n_frames == 3
    np.testing.assert_allclose(
        nvt_dcd.positions,
        np.asarray(nvt_ref.sampled_positions),
        atol=1.0e-6,
    )

    # NPT streaming records evolving cell dimensions and matches retained NPT run.
    barostat = MonteCarloBarostat(
        pressure=0.0,
        temperature=0.5,
        interval=2,
        seed=4,
        max_log_volume_scale=0.01,
    )
    npt_ref = simulate_npt(
        positions,
        velocities,
        cell=cell,
        force_terms=potential,
        config=SimulationConfig(dt=0.002, steps=6, sample_interval=2, diagnostic_interval=2),
        thermostat=thermostat,
        barostat=barostat,
    )
    npt_dcd_path = tmp_path / "npt.dcd"
    with StreamingDCDReporter(npt_dcd_path, dt=0.002) as dcd:
        npt_stream = simulate_npt(
            positions,
            velocities,
            cell=cell,
            force_terms=potential,
            config=SimulationConfig.production(
                dt=0.002,
                steps=6,
                sample_interval=2,
                diagnostic_interval=2,
            ),
            thermostat=thermostat,
            barostat=barostat,
            reporters=dcd,
        )
    assert npt_stream.sampled_positions.shape == (0, 4, 3)
    assert npt_stream.cell_matrix.shape == (0, 3, 3)
    npt_dcd = read_dcd_frames(npt_dcd_path)
    assert npt_dcd.n_frames == 4
    np.testing.assert_allclose(
        npt_dcd.positions,
        np.asarray(npt_ref.sampled_positions),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        npt_dcd.unit_cell_lengths,
        np.asarray(npt_ref.cell_lengths),
        atol=1.0e-5,
    )

    # Triclinic cell lengths and angles round-trip cleanly.
    triclinic = Cell.triclinic(
        [
            [8.0, 0.0, 0.0],
            [1.5, 7.5, 0.0],
            [0.5, 1.0, 6.5],
        ]
    )
    tri_path = tmp_path / "triclinic.dcd"
    with StreamingDCDReporter(tri_path, dt=0.001, cell=triclinic) as dcd:
        dcd.write_frame(positions, step=0)
    tri_dcd = read_dcd_frames(tri_path)
    mat = np.asarray(triclinic.matrix, dtype=np.float64)
    expected_lengths = np.linalg.norm(mat, axis=1)
    expected_angles = np.degrees(
        [
            np.arccos(np.dot(mat[1], mat[2]) / (expected_lengths[1] * expected_lengths[2])),
            np.arccos(np.dot(mat[0], mat[2]) / (expected_lengths[0] * expected_lengths[2])),
            np.arccos(np.dot(mat[0], mat[1]) / (expected_lengths[0] * expected_lengths[1])),
        ]
    )
    np.testing.assert_allclose(tri_dcd.unit_cell_lengths[0], expected_lengths, atol=1.0e-5)
    np.testing.assert_allclose(tri_dcd.unit_cell_angles[0], expected_angles, atol=1.0e-5)


def test_speculative_nve_discards_stale_force_when_pair_enters_on_first_step(monkeypatch):
    import mlx_atomistic.md as md
    from mlx_atomistic.neighbors import NeighborListManager

    cell = Cell.cubic(6.0)
    potential = LennardJonesPotential(cutoff=1.5)
    manager = NeighborListManager(
        cell, cutoff=1.5, skin=0.4, check_interval=2,
        backend="periodic_cell_list", displacement_check_backend="mlx_scalar",
    )
    monkeypatch.setattr(md, "_nve_async_force_submission_enabled", lambda *a, **kw: True)
    misses = []
    resolve = md._resolve_speculative_step_components

    def observe(submission, binding, *args):
        if submission is not None:
            misses.append(binding is not submission.binding)
        return resolve(submission, binding, *args)

    monkeypatch.setattr(md, "_resolve_speculative_step_components", observe)
    samples = []
    md.simulate_nve(
        [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [-7.0, 0.0, 0.0]],
        cell=cell,
        force_terms=potential,
        neighbor_manager=manager,
        config=md.SimulationConfig(
            dt=0.1, steps=2, sample_interval=1, diagnostic_interval=2, pressure_diagnostics=False,
        ),
        reporters=lambda event: samples.append(event.state) if event.step == 1 else None,
    )
    assert misses == [True]
    (first,) = samples
    _, expected = potential.energy_forces(first.positions, cell)
    assert expected[0, 0].item() > 0
    np.testing.assert_allclose(first.forces, expected, rtol=1e-6, atol=1e-6)


def test_speculative_overlap_with_check_interval_gt_one_matches_synchronous(monkeypatch):
    import mlx.core as mx

    import mlx_atomistic.md as md_module
    from mlx_atomistic.constraints import DistanceConstraints
    from mlx_atomistic.md import (
        LangevinThermostat,
        SimulationConfig,
        simulate_nve,
        simulate_nvt,
    )
    from mlx_atomistic.neighbors import NeighborListManager

    cell = Cell.cubic(10.0)
    positions = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.05, 1.0, 1.0],
            [4.5, 4.2, 4.0],
            [5.6, 4.3, 4.1],
        ],
        dtype=np.float32,
    )
    velocities = np.array(
        [
            [0.8, 0.0, 0.0],
            [0.8, 0.0, 0.0],
            [-0.4, 0.2, 0.0],
            [-0.4, 0.2, 0.0],
        ],
        dtype=np.float32,
    )
    masses = np.array([12.0, 12.0, 12.0, 12.0], dtype=np.float32)
    potential = LennardJonesPotential(cutoff=3.0)
    constraints = DistanceConstraints([(0, 1)], distances=[1.05], max_iterations=8)
    config = SimulationConfig(dt=0.005, steps=9, sample_interval=9, diagnostic_interval=9)

    def run_nvt(speculative: bool):
        manager = NeighborListManager(
            cell,
            cutoff=3.0,
            skin=0.5,
            check_interval=3,
            displacement_check_backend="mlx_scalar",
        )
        checked_probes = 0
        orig_begin = manager._begin_speculative_update

        def spy_begin(pos):
            nonlocal checked_probes
            probe = orig_begin(pos)
            if probe is not None:
                checked_probes += 1
            return probe

        monkeypatch.setattr(manager, "_begin_speculative_update", spy_begin)
        monkeypatch.setattr(
            md_module,
            "_async_force_submission_enabled",
            lambda *args, **kwargs: speculative,
        )
        res = simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=potential,
            neighbor_manager=manager,
            constraints=constraints,
            config=config,
            thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=5),
        )
        mx.eval(res.final_state.positions, res.final_state.velocities, res.final_state.forces)
        return res, checked_probes

    spec_nvt, checked_nvt = run_nvt(True)
    sync_nvt, sync_probes = run_nvt(False)
    assert checked_nvt == config.steps - 1
    assert sync_probes == 0
    np.testing.assert_allclose(
        np.asarray(spec_nvt.final_state.positions),
        np.asarray(sync_nvt.final_state.positions),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(spec_nvt.final_state.velocities),
        np.asarray(sync_nvt.final_state.velocities),
        rtol=1.0e-5,
        atol=1.0e-5,
    )

    def run_nve(speculative: bool):
        manager = NeighborListManager(
            cell,
            cutoff=3.0,
            skin=0.5,
            check_interval=3,
            displacement_check_backend="mlx_scalar",
        )
        checked_probes = 0
        orig_begin = manager._begin_speculative_update

        def spy_begin(pos):
            nonlocal checked_probes
            probe = orig_begin(pos)
            if probe is not None:
                checked_probes += 1
            return probe

        monkeypatch.setattr(manager, "_begin_speculative_update", spy_begin)
        monkeypatch.setattr(
            md_module,
            "_nve_async_force_submission_enabled",
            lambda *args, **kwargs: speculative,
        )
        res = simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=potential,
            neighbor_manager=manager,
            constraints=constraints,
            config=config,
        )
        mx.eval(res.final_state.positions, res.final_state.velocities, res.final_state.forces)
        return res, checked_probes

    spec_nve, checked_nve = run_nve(True)
    sync_nve, sync_probes = run_nve(False)
    assert checked_nve == config.steps - 1
    assert sync_probes == 0
    np.testing.assert_allclose(
        np.asarray(spec_nve.final_state.positions),
        np.asarray(sync_nve.final_state.positions),
        rtol=1.0e-5,
        atol=1.0e-5,
    )


def test_simulate_nve_skips_constraint_max_error_on_non_diagnostic_steps(monkeypatch):
    from mlx_atomistic.constraints import DistanceConstraints
    from mlx_atomistic.md import SimulationConfig, simulate_nve

    constraints = DistanceConstraints([(0, 1)], distances=[1.25], max_iterations=8)
    max_error_calls = 0
    orig_max_error = DistanceConstraints.max_error

    def spy_max_error(self, pos, cell=None):
        nonlocal max_error_calls
        max_error_calls += 1
        return orig_max_error(self, pos, cell=cell)

    monkeypatch.setattr(DistanceConstraints, "max_error", spy_max_error)
    result = simulate_nve(
        np.array([[1.0, 1.0, 1.0], [2.25, 1.0, 1.0]], dtype=np.float32),
        np.array([[0.0, 0.01, 0.0], [0.0, -0.01, 0.0]], dtype=np.float32),
        cell=Cell.cubic(8.0),
        force_terms=LennardJonesPotential(cutoff=3.0),
        constraints=constraints,
        config=SimulationConfig(
            dt=0.001,
            steps=10,
            sample_interval=10,
            diagnostic_interval=5,
        ),
    )

    # Only step 0 (initial projection), step 5, and step 10 call max_error.
    assert max_error_calls == 3
    assert float(np.max(np.asarray(result.constraint_max_error))) < 1.0e-4


def test_add_forces_and_velocity_kick_fallback_and_optional_metal_hook(monkeypatch):
    import mlx.core as mx

    import mlx_atomistic.md as md_module
    import mlx_atomistic.metal_kernels as metal_kernels

    indep = mx.array([[1.0, -2.0, 0.5], [0.25, 0.5, -1.0]], dtype=mx.float32)
    dep = mx.array([[-0.5, 3.0, 1.5], [0.75, -1.5, 2.0]], dtype=mx.float32)
    vel = mx.array([[0.1, 0.2, 0.3], [-0.4, 0.5, -0.6]], dtype=mx.float32)
    scale = mx.array([[0.5], [0.25]], dtype=mx.float32)

    ref_forces, ref_vel = md_module._add_forces_and_velocity_kick(indep, dep, vel, scale)
    np.testing.assert_allclose(np.asarray(ref_forces), np.asarray(indep + dep), atol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(ref_vel),
        np.asarray(vel + scale * (indep + dep)),
        atol=1.0e-6,
    )

    hook_calls = 0

    def fake_fused(a, b, v, s):
        nonlocal hook_calls
        hook_calls += 1
        assert s.ndim == 1
        total = a + b
        return total, v + s[:, None] * total

    monkeypatch.setattr(
        metal_kernels,
        "metal_add_forces_and_velocity_kick",
        fake_fused,
        raising=False,
    )
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: "Device(gpu, 0)")

    hook_forces, hook_vel = md_module._add_forces_and_velocity_kick(indep, dep, vel, scale)
    assert hook_calls == 1
    np.testing.assert_allclose(np.asarray(hook_forces), np.asarray(ref_forces), atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(hook_vel), np.asarray(ref_vel), atol=1.0e-6)


def test_virial_oracle_rebuilds_pme_pairs_to_required_neighbor_cutoff():
    import mlx.core as mx

    import mlx_atomistic.md as md_module
    from mlx_atomistic.forcefields import NonbondedPotential
    from mlx_atomistic.md import (
        analytic_configurational_virial_tensor,
        finite_difference_configurational_virial_oracle,
    )
    from mlx_atomistic.neighbors import NeighborListManager
    from mlx_atomistic.pme import PMEConfig

    # Distance 2.6 sits strictly inside [cutoff=2.0, real_cutoff=3.2).
    positions = mx.array([[1.0, 1.0, 1.0], [3.6, 1.0, 1.0]], dtype=mx.float32)
    cell = Cell.cubic(10.0)
    term = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.1, 0.1],
        charges=[0.6, -0.6],
        cutoff=2.0,
        lj_shift=False,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(8, 8, 8), alpha=0.4, real_cutoff=3.2),
    )
    assert term.required_neighbor_cutoff == pytest.approx(3.2)

    compact_pairs = (
        NeighborListManager(cell, cutoff=3.2, skin=0.0).update(positions).diagnostic_pairs
    )
    block_pairs = (
        NeighborListManager(cell, cutoff=3.2, skin=0.0, backend="mlx_cell_blocks")
        .update(positions)
        .interactions
    )

    dense_energy = float(
        np.asarray(
            md_module._potential_energy_for_virial(positions, (term,), cell=cell, pairs=None)
        )
    )
    compact_energy = float(
        np.asarray(
            md_module._potential_energy_for_virial(
                positions, (term,), cell=cell, pairs=compact_pairs
            )
        )
    )
    block_energy = float(
        np.asarray(
            md_module._potential_energy_for_virial(
                positions, (term,), cell=cell, pairs=block_pairs
            )
        )
    )
    empty_pairs = mx.zeros((0, 2), dtype=mx.int32)
    rebuilt_from_empty_energy = float(
        np.asarray(
            md_module._potential_energy_for_virial(
                positions, (term,), cell=cell, pairs=empty_pairs
            )
        )
    )
    # Without the pair in [2.0, 3.2), real-space PME Coulomb energy is dropped.
    truncated_energy = float(np.asarray(term.energy_forces(positions, cell, pairs=empty_pairs)[0]))
    assert abs(dense_energy - truncated_energy) > 1e-2
    assert compact_energy == pytest.approx(dense_energy, abs=1e-6)
    assert block_energy == pytest.approx(dense_energy, abs=1e-6)
    assert rebuilt_from_empty_energy == pytest.approx(dense_energy, abs=1e-6)

    # Strained energy difference through _potential_energy_for_virial matches both
    # analytic_virial_tensor and finite_difference_configurational_virial_oracle.
    eps = 2.0e-3
    manual_diag = []
    for axis in range(3):
        plus_cell = Cell(md_module._strained_cell_matrix(cell.matrix, axis, eps))
        minus_cell = Cell(md_module._strained_cell_matrix(cell.matrix, axis, -eps))
        plus_pos = md_module._molecularly_strained_positions(
            positions, source_cell=cell, target_cell=plus_cell, masses=None, molecule_ids=None
        )
        minus_pos = md_module._molecularly_strained_positions(
            positions, source_cell=cell, target_cell=minus_cell, masses=None, molecule_ids=None
        )
        e_plus = md_module._potential_energy_for_virial(
            plus_pos, (term,), cell=plus_cell, pairs=compact_pairs
        )
        e_minus = md_module._potential_energy_for_virial(
            minus_pos, (term,), cell=minus_cell, pairs=compact_pairs
        )
        manual_diag.append(float(np.asarray(-(e_plus - e_minus) / (2.0 * eps))))

    _, forces = term.energy_forces(positions, cell, pairs=compact_pairs)
    analytic = analytic_configurational_virial_tensor(
        positions, forces, (term,), cell=cell, pairs=compact_pairs
    )
    oracle = finite_difference_configurational_virial_oracle(
        positions, forces, (term,), cell=cell, pairs=compact_pairs, strain_epsilon=eps
    )
    assert abs(manual_diag[0]) > 1e-2
    np.testing.assert_allclose(manual_diag, np.diag(np.asarray(analytic)), rtol=5e-3, atol=5e-4)
    np.testing.assert_allclose(manual_diag, np.diag(np.asarray(oracle)), rtol=5e-3, atol=5e-4)


def test_virial_oracle_mixed_virtual_sites_with_bonded_and_pme_nonbonded_terms():
    import mlx.core as mx

    import mlx_atomistic.md as md_module
    from mlx_atomistic.force_evaluation import _energy_forces_from_terms
    from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
    from mlx_atomistic.md import finite_difference_configurational_virial_oracle
    from mlx_atomistic.neighbors import NeighborListManager
    from mlx_atomistic.pme import PMEConfig
    from mlx_atomistic.virtual_sites import (
        VirtualSiteManager,
        tip4p_ew_reference_positions,
        tip4p_ew_virtual_site,
    )

    # Two rigid TIP4P-Ew-like waters: 6 real atoms + 2 M sites = 8 total particles.
    # Separation 2.6 puts intermolecular M-M pairs inside [cutoff=2.0, real_cutoff=3.5).
    ideal = tip4p_ew_reference_positions()[:3]
    water0 = ideal + np.array([1.0, 1.0, 1.0], dtype=np.float32)
    water1 = ideal + np.array([3.6, 1.0, 1.0], dtype=np.float32)
    real_positions = mx.array(np.concatenate([water0, water1], axis=0), dtype=mx.float32)
    cell = Cell.cubic(10.0)
    molecule_ids = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    virtual_sites = VirtualSiteManager(
        (tip4p_ew_virtual_site(0, 1, 2), tip4p_ew_virtual_site(3, 4, 5)),
        n_real_atoms=6,
    )
    bond_term = HarmonicBondPotential(
        [(0, 1), (0, 2), (3, 4), (3, 5)],
        k=50.0,
        length=0.9572,
    )
    nonbonded_term = NonbondedPotential(
        sigma=[3.16, 1.0, 1.0, 3.16, 1.0, 1.0, 1.0, 1.0],
        epsilon=[0.68, 0.0, 0.0, 0.68, 0.0, 0.0, 0.0, 0.0],
        charges=[0.0, 0.52, 0.52, 0.0, 0.52, 0.52, -1.04, -1.04],
        cutoff=2.0,
        lj_shift=False,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(8, 8, 8), alpha=0.4, real_cutoff=3.5),
    )
    terms = (bond_term, nonbonded_term)

    extended = virtual_sites.extend_positions(real_positions, cell=cell)
    compact_pairs = (
        NeighborListManager(cell, cutoff=3.5, skin=0.0).update(extended).diagnostic_pairs
    )
    block_pairs = (
        NeighborListManager(cell, cutoff=3.5, skin=0.0, backend="mlx_cell_blocks")
        .update(extended)
        .interactions
    )

    eps = 2.0e-3
    dense_oracle = finite_difference_configurational_virial_oracle(
        real_positions,
        mx.zeros_like(real_positions),
        terms,
        cell=cell,
        pairs=None,
        virtual_sites=virtual_sites,
        molecule_ids=molecule_ids,
        strain_epsilon=eps,
    )
    compact_oracle = finite_difference_configurational_virial_oracle(
        real_positions,
        mx.zeros_like(real_positions),
        terms,
        cell=cell,
        pairs=compact_pairs,
        virtual_sites=virtual_sites,
        molecule_ids=molecule_ids,
        strain_epsilon=eps,
    )
    block_oracle = finite_difference_configurational_virial_oracle(
        real_positions,
        mx.zeros_like(real_positions),
        terms,
        cell=cell,
        pairs=block_pairs,
        virtual_sites=virtual_sites,
        molecule_ids=molecule_ids,
        strain_epsilon=eps,
    )

    # Compare against direct strained _energy_forces_from_terms with dense evaluation.
    direct_diag = []
    for axis in range(3):
        plus_cell = Cell(md_module._strained_cell_matrix(cell.matrix, axis, eps))
        minus_cell = Cell(md_module._strained_cell_matrix(cell.matrix, axis, -eps))
        plus_pos = md_module._molecularly_strained_positions(
            real_positions,
            source_cell=cell,
            target_cell=plus_cell,
            masses=None,
            molecule_ids=molecule_ids,
        )
        minus_pos = md_module._molecularly_strained_positions(
            real_positions,
            source_cell=cell,
            target_cell=minus_cell,
            masses=None,
            molecule_ids=molecule_ids,
        )
        e_plus, _ = _energy_forces_from_terms(
            plus_pos,
            md_module._cell_bound_force_terms(terms, plus_cell, rebuild_plans=True),
            cell=plus_cell,
            pairs=None,
            virtual_sites=virtual_sites,
        )
        e_minus, _ = _energy_forces_from_terms(
            minus_pos,
            md_module._cell_bound_force_terms(terms, minus_cell, rebuild_plans=True),
            cell=minus_cell,
            pairs=None,
            virtual_sites=virtual_sites,
        )
        direct_diag.append(float(np.asarray(-(e_plus - e_minus) / (2.0 * eps))))

    assert np.max(np.abs(direct_diag)) > 1e-2
    dense_energy = float(
        np.asarray(
            md_module._potential_energy_for_virial(
                real_positions, terms, cell=cell, pairs=None, virtual_sites=virtual_sites
            )
        )
    )
    compact_energy = float(
        np.asarray(
            md_module._potential_energy_for_virial(
                real_positions,
                terms,
                cell=cell,
                pairs=compact_pairs,
                virtual_sites=virtual_sites,
            )
        )
    )
    assert compact_energy == pytest.approx(dense_energy, abs=1e-6)
    np.testing.assert_allclose(np.diag(np.asarray(dense_oracle)), direct_diag, atol=1e-5)
    # Compact pair summation differs from dense summation by ~1 float32 ULP in energy
    # (~1e-7), which scales by 1 / (2 * eps) ~ 2.5e-4 in finite-difference virial.
    np.testing.assert_allclose(
        np.asarray(compact_oracle), np.asarray(dense_oracle), rtol=5e-3, atol=2e-4
    )
    np.testing.assert_allclose(
        np.asarray(block_oracle), np.asarray(compact_oracle), rtol=1e-6, atol=1e-6
    )


def test_virial_oracle_preserves_supplied_pairs_for_non_finite_cutoff_terms():
    import mlx.core as mx

    from mlx_atomistic.forcefields import CoulombPotential
    from mlx_atomistic.md import finite_difference_configurational_virial_oracle

    class InfiniteCutoffPairTerm:
        name = "inf_cutoff_pair"
        cutoff = float("inf")
        supports_virial = True

        def energy_forces(self, positions, cell=None, pairs=None):
            if pairs is None:
                pair_arr = mx.array([[0, 1]], dtype=mx.int32)
            else:
                pair_arr = mx.array(pairs, dtype=mx.int32)
            if pair_arr.shape[0] == 0:
                return mx.array(0.0, dtype=positions.dtype), mx.zeros_like(positions)
            disp = positions[pair_arr[:, 0]] - positions[pair_arr[:, 1]]
            if cell is not None:
                disp = cell.minimum_image(disp)
            dist = mx.sqrt(mx.sum(disp * disp, axis=-1))
            energy = mx.sum(1.0 / dist)
            return energy, mx.zeros_like(positions)

    positions = mx.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=mx.float32)
    cell = Cell.cubic(10.0)
    terms = (
        LennardJonesPotential(cutoff=2.0),
        CoulombPotential(charges=[1.0, 1.0], cutoff=None),
        InfiniteCutoffPairTerm(),
    )

    supplied = mx.array([[0, 1]], dtype=mx.int32)
    empty = mx.zeros((0, 2), dtype=mx.int32)

    virial_supplied = finite_difference_configurational_virial_oracle(
        positions, mx.zeros_like(positions), terms, cell=cell, pairs=supplied
    )
    virial_dense = finite_difference_configurational_virial_oracle(
        positions, mx.zeros_like(positions), terms, cell=cell, pairs=None
    )
    virial_empty = finite_difference_configurational_virial_oracle(
        positions, mx.zeros_like(positions), terms, cell=cell, pairs=empty
    )

    # Both uncut terms contribute 1/3 each along x, while LJ is outside cutoff=2.0.
    assert float(np.asarray(virial_supplied[0, 0])) == pytest.approx(2.0 / 3.0, abs=5e-5)
    np.testing.assert_allclose(np.asarray(virial_supplied), np.asarray(virial_dense), atol=1e-6)
    assert float(np.asarray(virial_empty[0, 0])) == pytest.approx(0.0, abs=1e-7)


def test_triclinic_lj_finite_difference_virial_and_pressure_use_cartesian_strain():
    """Skewed triclinic virial oracle and pressure diagonals must use Cartesian column strain."""

    import mlx.core as mx

    from mlx_atomistic.forcefields import NonbondedPotential
    from mlx_atomistic.md import (
        analytic_configurational_virial_tensor,
        finite_difference_configurational_virial_oracle,
        kinetic_pressure_tensor,
        pressure_tensor,
    )

    # Skewed triclinic row-vector cell with large off-diagonal tilts and min height > 2 * cutoff.
    cell_matrix = np.array(
        [
            [8.0, 0.0, 0.0],
            [3.5, 7.2, 0.0],
            [2.1, -2.8, 6.8],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(cell_matrix)
    cutoff = 2.5
    assert float(np.min(np.asarray(cell.perpendicular_heights))) > 2.0 * cutoff

    positions_np = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.15, 1.25, 1.1],
            [4.2, 3.6, 3.1],
            [4.4, 4.7, 3.3],
            [2.0, 4.0, 4.5],
            [2.2, 4.1, 5.65],
        ],
        dtype=np.float32,
    )
    velocities_np = np.array(
        [
            [0.45, -0.15, 0.25],
            [-0.20, 0.55, -0.10],
            [0.30, 0.10, -0.60],
            [-0.35, -0.25, 0.40],
            [0.15, -0.45, 0.30],
            [-0.35, 0.20, -0.25],
        ],
        dtype=np.float32,
    )
    masses_np = np.array([1.2, 1.8, 1.5, 2.1, 1.3, 1.7], dtype=np.float32)

    positions = mx.array(positions_np)
    velocities = mx.array(velocities_np)
    masses = mx.array(masses_np)

    lj = LennardJonesPotential(epsilon=1.0, sigma=1.0, cutoff=cutoff, shift=True)
    nb = NonbondedPotential(
        sigma=[1.0] * len(positions_np),
        epsilon=[1.0] * len(positions_np),
        charges=[0.0] * len(positions_np),
        cutoff=cutoff,
        lj_shift=True,
        electrostatics="cutoff",
    )

    e_lj, f_lj = lj.energy_forces(positions, cell)
    e_nb, f_nb = nb.energy_forces(positions, cell)
    np.testing.assert_allclose(float(np.asarray(e_lj)), float(np.asarray(e_nb)), atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_lj), np.asarray(f_nb), atol=1e-5)

    eps = 2.0e-3
    oracle_virial = finite_difference_configurational_virial_oracle(
        positions,
        f_lj,
        (lj,),
        cell=cell,
        pairs=None,
        strain_epsilon=eps,
    )
    analytic_virial = nb.analytic_virial_tensor(
        positions,
        cell=cell,
        pairs=None,
        masses=masses,
        molecule_ids=None,
    )
    analytic_via_md = analytic_configurational_virial_tensor(
        positions,
        f_nb,
        (nb,),
        cell=cell,
        pairs=None,
        masses=masses,
        molecule_ids=None,
    )
    np.testing.assert_allclose(np.asarray(analytic_virial), np.asarray(analytic_via_md), atol=1e-6)

    # Independent Cartesian-strained finite-difference derivatives without _strained_cell_matrix.
    cell_matrix_f64 = cell_matrix.astype(np.float64)
    positions_f64 = positions_np.astype(np.float64)
    cartesian_fd_diag = np.zeros(3, dtype=np.float64)
    row_scaled_fd_diag = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        plus_factors = np.ones(3, dtype=np.float64)
        minus_factors = np.ones(3, dtype=np.float64)
        plus_factors[axis] = 1.0 + eps
        minus_factors[axis] = 1.0 - eps

        plus_cell = Cell.triclinic((cell_matrix_f64 @ np.diag(plus_factors)).astype(np.float32))
        minus_cell = Cell.triclinic((cell_matrix_f64 @ np.diag(minus_factors)).astype(np.float32))
        plus_pos = mx.array((positions_f64 @ np.diag(plus_factors)).astype(np.float32))
        minus_pos = mx.array((positions_f64 @ np.diag(minus_factors)).astype(np.float32))
        e_plus = float(np.asarray(lj.energy_forces(plus_pos, plus_cell)[0]))
        e_minus = float(np.asarray(lj.energy_forces(minus_pos, minus_cell)[0]))
        cartesian_fd_diag[axis] = -(e_plus - e_minus) / (2.0 * eps)

        # Contrast with erroneous lattice-vector row scaling to prove this geometry catches it.
        bad_plus_cell = Cell.triclinic((cell_matrix_f64 * plus_factors[:, None]).astype(np.float32))
        bad_minus_cell = Cell.triclinic(
            (cell_matrix_f64 * minus_factors[:, None]).astype(np.float32)
        )
        frac = positions_f64 @ np.linalg.inv(cell_matrix_f64)
        bad_plus_pos = mx.array(
            (frac @ (cell_matrix_f64 * plus_factors[:, None])).astype(np.float32)
        )
        bad_minus_pos = mx.array(
            (frac @ (cell_matrix_f64 * minus_factors[:, None])).astype(np.float32)
        )
        bad_e_plus = float(np.asarray(lj.energy_forces(bad_plus_pos, bad_plus_cell)[0]))
        bad_e_minus = float(np.asarray(lj.energy_forces(bad_minus_pos, bad_minus_cell)[0]))
        row_scaled_fd_diag[axis] = -(bad_e_plus - bad_e_minus) / (2.0 * eps)

    # Confirm the skewed geometry strongly separates Cartesian scaling from row scaling.
    assert float(np.max(np.abs(row_scaled_fd_diag - cartesian_fd_diag))) > 0.25

    # Exact pairwise LJ analytic virial sum_{i < j} r_ij outer f_ij.
    pairwise_virial = np.zeros((3, 3), dtype=np.float64)
    for i in range(len(positions_np)):
        for j in range(i + 1, len(positions_np)):
            disp = np.asarray(
                cell.minimum_image(positions[i : i + 1] - positions[j : j + 1])[0],
                dtype=np.float64,
            )
            r2 = float(np.dot(disp, disp))
            if 0.0 < r2 < cutoff * cutoff:
                inv_r2 = 1.0 / r2
                inv_r6 = inv_r2**3
                inv_r12 = inv_r6 * inv_r6
                scalar = 24.0 * (2.0 * inv_r12 - inv_r6) * inv_r2
                pairwise_virial += np.outer(disp, scalar * disp)

    oracle_diag = np.diag(np.asarray(oracle_virial, dtype=np.float64))
    analytic_diag = np.diag(np.asarray(analytic_virial, dtype=np.float64))
    pairwise_diag = np.diag(pairwise_virial)
    np.testing.assert_allclose(oracle_diag, cartesian_fd_diag, rtol=1e-3, atol=5e-4)
    np.testing.assert_allclose(oracle_diag, analytic_diag, rtol=1e-3, atol=5e-4)
    np.testing.assert_allclose(oracle_diag, pairwise_diag, rtol=1e-3, atol=5e-4)

    # Verify pressure_tensor diagonals (P_xx, P_yy, P_zz) and scalar pressure match.
    p_virial, p_tensor, p_scalar = pressure_tensor(
        positions,
        velocities,
        masses,
        f_lj,
        (lj,),
        cell=cell,
        pairs=None,
        virial_mode="finite_difference_oracle",
    )
    _, nb_p_tensor, nb_p_scalar = pressure_tensor(
        positions,
        velocities,
        masses,
        f_nb,
        (nb,),
        cell=cell,
        pairs=None,
        virial_mode="analytic",
    )
    kinetic = np.asarray(kinetic_pressure_tensor(velocities, masses), dtype=np.float64)
    volume = float(np.asarray(cell.volume))
    expected_p_diag = (np.diag(kinetic) + cartesian_fd_diag) / volume
    np.testing.assert_allclose(
        np.diag(np.asarray(p_virial, dtype=np.float64)),
        cartesian_fd_diag,
        rtol=2e-3,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        np.diag(np.asarray(p_tensor, dtype=np.float64)),
        expected_p_diag,
        rtol=2e-3,
        atol=5e-5,
    )
    np.testing.assert_allclose(
        np.diag(np.asarray(p_tensor, dtype=np.float64)),
        np.diag(np.asarray(nb_p_tensor, dtype=np.float64)),
        rtol=2e-3,
        atol=5e-5,
    )
    assert float(np.asarray(p_scalar)) == pytest.approx(float(np.asarray(nb_p_scalar)), abs=5e-5)

    # Verify molecular-center strain on the same skewed triclinic cell.
    molecule_ids = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    mol_oracle = finite_difference_configurational_virial_oracle(
        positions,
        f_lj,
        (lj,),
        cell=cell,
        pairs=None,
        masses=masses,
        molecule_ids=molecule_ids,
        strain_epsilon=eps,
    )
    mol_analytic = nb.analytic_virial_tensor(
        positions,
        cell=cell,
        pairs=None,
        masses=masses,
        molecule_ids=molecule_ids,
    )
    np.testing.assert_allclose(
        np.diag(np.asarray(mol_oracle, dtype=np.float64)),
        np.diag(np.asarray(mol_analytic, dtype=np.float64)),
        rtol=2e-3,
        atol=5e-4,
    )
