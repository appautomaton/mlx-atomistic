import numpy as np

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
        skipped_probes = 0
        checked_probes = 0
        orig_begin = manager._begin_speculative_update

        def spy_begin(pos):
            nonlocal skipped_probes, checked_probes
            probe = orig_begin(pos)
            if probe is not None:
                if probe.check_required:
                    checked_probes += 1
                else:
                    skipped_probes += 1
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
        return res, skipped_probes, checked_probes

    spec_nvt, skipped_nvt, checked_nvt = run_nvt(True)
    sync_nvt, _, _ = run_nvt(False)
    assert skipped_nvt > 0
    assert checked_nvt > 0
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
        skipped_probes = 0
        orig_begin = manager._begin_speculative_update

        def spy_begin(pos):
            nonlocal skipped_probes
            probe = orig_begin(pos)
            if probe is not None and not probe.check_required:
                skipped_probes += 1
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
        return res, skipped_probes

    spec_nve, skipped_nve = run_nve(True)
    sync_nve, _ = run_nve(False)
    assert skipped_nve > 0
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
