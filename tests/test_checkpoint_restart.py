from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.io import (
    load_npz_trajectory,
    load_simulation_checkpoint,
    save_npz_trajectory,
    save_simulation_checkpoint,
)
from mlx_atomistic.md import (
    LangevinThermostat,
    LennardJonesPotential,
    MonteCarloBarostat,
    NoseHooverThermostat,
    SimulationConfig,
    SimulationState,
    simulate_npt,
    simulate_nvt,
)

pytestmark = pytest.mark.integration


def _run_nvt(positions, velocities, *, steps, initial_step=0, initial_time=0.0):
    return simulate_nvt(
        positions,
        velocities,
        cell=Cell.cubic(6.0),
        force_terms=LennardJonesPotential(cutoff=2.5),
        config=SimulationConfig(
            dt=0.001,
            steps=steps,
            sample_interval=2,
            diagnostic_interval=2,
            initial_step=initial_step,
            initial_time=initial_time,
        ),
        thermostat=LangevinThermostat(
            temperature=1.5,
            friction=1.0,
            seed=17,
            rng_step_offset=initial_step,
        ),
    )


def _run_nose_hoover_nvt(
    positions,
    velocities,
    *,
    steps,
    chain_position=0.0,
    chain_velocity=0.0,
    initial_step=0,
    initial_time=0.0,
):
    return simulate_nvt(
        positions,
        velocities,
        cell=Cell.cubic(6.0),
        force_terms=LennardJonesPotential(cutoff=2.5),
        config=SimulationConfig(
            dt=0.001,
            steps=steps,
            sample_interval=2,
            diagnostic_interval=2,
            initial_step=initial_step,
            initial_time=initial_time,
        ),
        thermostat=NoseHooverThermostat(
            temperature=1.0,
            relaxation_time=0.2,
            chain_position=chain_position,
            chain_velocity=chain_velocity,
        ),
    )


def _production_pme_checkpoint_fixture():
    from mlx_atomistic.prep.io import synthetic_prepared_system

    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="production_pme_checkpoint_fixture",
        pme_config={
            "mesh_shape": [8, 8, 8],
            "alpha": 0.35,
            "real_cutoff": 5.0,
            "assignment_order": 2,
            "charge_tolerance": 1e-5,
            "background_policy": "reject_non_neutral",
        },
        protocol_metadata={
            **prepared.metadata.protocol_metadata,
            "nonbonded": {"cutoff": 5.0},
        },
        compatibility_report={
            "production_force_field": True,
            "hydrogens_present": True,
            "hydrogen_count": 1,
            "supported_terms": [
                "harmonic_bond",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
                "distance_constraint",
                "pme_mesh_periodic_electrostatics",
            ],
            "required_terms": [
                "harmonic_bond",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
                "distance_constraint",
                "pme_mesh_periodic_electrostatics",
            ],
            "unsupported_terms": [],
            "electrostatics_model": "pme",
        },
    )
    positions = np.asarray(
        [[0.0, 0.0, 0.0], [1.25, 0.0, 0.0], [4.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    return replace(
        prepared,
        metadata=metadata,
        symbols=np.asarray(["H", "O", "C"], dtype=str),
        atom_names=np.asarray(["H1", "O1", "C1"], dtype=str),
        atom_types=np.asarray(["H", "O", "C"], dtype=str),
        residue_names=np.asarray(["LIG", "LIG", "LIG"], dtype=str),
        residue_ids=np.asarray([1, 1, 1], dtype=np.int32),
        chain_ids=np.asarray(["A", "A", "A"], dtype=str),
        positions=positions,
        velocities=np.zeros((3, 3), dtype=np.float32),
        masses=np.asarray([1.008, 15.999, 12.011], dtype=np.float32),
        charges=np.asarray([0.1, -0.1, 0.0], dtype=np.float32),
        sigma=np.asarray([3.0, 3.0, 3.4], dtype=np.float32),
        epsilon=np.asarray([0.001, 0.001, 0.001], dtype=np.float32),
        constraints=np.asarray([[0, 1]], dtype=np.int32),
        constraint_distance=np.asarray([1.25], dtype=np.float32),
        nonbonded_exception_pairs=np.asarray([[0, 1]], dtype=np.int32),
        nonbonded_exception_charge_product=np.asarray([0.0], dtype=np.float32),
        nonbonded_exception_sigma=np.asarray([0.0], dtype=np.float32),
        nonbonded_exception_epsilon=np.asarray([0.0], dtype=np.float32),
        ligand_mask=np.asarray([True, True, True]),
        receptor_mask=np.asarray([False, False, False]),
        restraint_mask=np.asarray([False, False, False]),
        reference_positions=positions.copy(),
        cell_lengths=np.asarray([12.0, 12.0, 12.0], dtype=np.float32),
        pme_mesh_shape=np.asarray([8, 8, 8], dtype=np.int32),
        pme_alpha=np.asarray([0.35], dtype=np.float32),
        pme_real_cutoff=np.asarray([5.0], dtype=np.float32),
        pme_assignment_order=np.asarray([2], dtype=np.int32),
        pme_charge_tolerance=np.asarray([1e-5], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([True], dtype=bool),
        pme_background_policy=np.asarray(["reject_non_neutral"], dtype=str),
    )


def test_simulation_checkpoint_resumes_nvt_deterministically(tmp_path):
    positions = np.array([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)

    continuous = _run_nvt(positions, velocities, steps=6)
    partial = _run_nvt(positions, velocities, steps=3)
    checkpoint_path = tmp_path / "checkpoint.npz"
    save_simulation_checkpoint(
        checkpoint_path,
        partial.final_state,
        cell=Cell.cubic(6.0),
        thermostat={
            "temperature": 1.5,
            "friction": 1.0,
            "seed": 17,
            "rng_step_offset": partial.final_state.step,
        },
        neighbor_policy={"skin": 0.0, "check_interval": 1},
        force_terms=("lj",),
        diagnostic_cursor=int(np.asarray(partial.diagnostic_steps)[-1]),
    )

    checkpoint = load_simulation_checkpoint(checkpoint_path)
    resumed = _run_nvt(
        checkpoint.positions,
        checkpoint.velocities,
        steps=3,
        initial_step=checkpoint.step,
        initial_time=checkpoint.time,
    )

    assert checkpoint.step == 3
    assert checkpoint.diagnostic_cursor == 3
    assert checkpoint.thermostat["rng_step_offset"] == 3
    assert checkpoint.neighbor_policy["check_interval"] == 1
    assert checkpoint.force_terms == ("lj",)
    np.testing.assert_allclose(
        np.asarray(resumed.final_state.positions),
        np.asarray(continuous.final_state.positions),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(resumed.final_state.velocities),
        np.asarray(continuous.final_state.velocities),
        rtol=1e-6,
        atol=1e-6,
    )


def test_nose_hoover_checkpoint_resumes_nvt_deterministically(tmp_path):
    positions = np.array(
        [[1.0, 1.0, 1.0], [2.2, 1.0, 1.0], [1.0, 2.2, 1.0]],
        dtype=np.float32,
    )
    velocities = np.array(
        [[0.02, 0.0, 0.0], [-0.01, 0.01, 0.0], [0.0, -0.02, 0.0]],
        dtype=np.float32,
    )

    continuous = _run_nose_hoover_nvt(positions, velocities, steps=6)
    partial = _run_nose_hoover_nvt(positions, velocities, steps=3)
    checkpoint_path = tmp_path / "nose-hoover-checkpoint.npz"
    save_simulation_checkpoint(
        checkpoint_path,
        partial.final_state,
        cell=Cell.cubic(6.0),
        thermostat=partial.thermostat_metadata,
        neighbor_policy={"skin": 0.0, "check_interval": 1},
        force_terms=("lj",),
        diagnostic_cursor=int(np.asarray(partial.diagnostic_steps)[-1]),
    )

    checkpoint = load_simulation_checkpoint(checkpoint_path)
    thermostat_state = checkpoint.thermostat
    resumed = _run_nose_hoover_nvt(
        checkpoint.positions,
        checkpoint.velocities,
        steps=3,
        chain_position=thermostat_state["chain_position"],
        chain_velocity=thermostat_state["chain_velocity"],
        initial_step=checkpoint.step,
        initial_time=checkpoint.time,
    )

    assert checkpoint.thermostat["family"] == "nose_hoover"
    assert checkpoint.thermostat["deterministic_state"] is True
    np.testing.assert_allclose(
        np.asarray(resumed.final_state.positions),
        np.asarray(continuous.final_state.positions),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(resumed.final_state.velocities),
        np.asarray(continuous.final_state.velocities),
        rtol=1e-6,
        atol=1e-6,
    )
    assert resumed.thermostat_metadata["chain_velocity"] == continuous.thermostat_metadata[
        "chain_velocity"
    ]


def test_run_mlx_writes_and_resumes_checkpoint(tmp_path):
    from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system
    from mlx_atomistic.prep.runner import run_mlx

    prepared = synthetic_prepared_system()
    save_prepared_system(prepared, tmp_path)
    first_checkpoint = tmp_path / "checkpoint-2.npz"
    first = run_mlx(
        tmp_path,
        out=tmp_path / "first.npz",
        steps=2,
        sample_interval=2,
        diagnostic_interval=2,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        checkpoint_out=first_checkpoint,
    )

    assert first.runtime_sync_report["runtime_sync_checkpoint_count"] == 1
    assert first.runtime_sync_report["runtime_materialization_checkpoint_count"] == 1
    assert first.nonbonded_report["runtime_sync_checkpoint_count"] == 1
    assert first.nonbonded_report["runtime_materialization_checkpoint_count"] == 1
    first_record = load_npz_trajectory(tmp_path / "first.npz")
    first_runtime = first_record.metadata["nonbonded_runtime"]
    assert first_runtime["runtime_sync_checkpoint_count"] == 1
    assert first_runtime["runtime_materialization_checkpoint_count"] == 1
    assert first_record.metadata["platform_boundary"]["product_runtime"] == "mlx_atomistic"
    assert first_record.metadata["platform_readiness"]["artifact"]["name"] == "artifact"
    checkpoint_record = load_simulation_checkpoint(first_checkpoint)
    assert checkpoint_record.metadata["platform_boundary"]["product_runtime"] == "mlx_atomistic"
    assert checkpoint_record.metadata["platform_readiness"]["protocol"]["status"] == "proof-level"

    resumed_path = tmp_path / "resumed.npz"
    resumed = run_mlx(
        tmp_path,
        out=resumed_path,
        steps=2,
        sample_interval=2,
        diagnostic_interval=2,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        resume_checkpoint=first_checkpoint,
    )
    record = load_npz_trajectory(resumed_path)

    assert resumed.final_state.step == 4
    assert record.sampled_steps.tolist() == [2, 4]
    assert record.metadata["resume_checkpoint"] == str(first_checkpoint)


def test_production_pme_checkpoint_split_matches_uninterrupted_run(tmp_path):
    from mlx_atomistic.prep.runner import run_mlx

    prepared = _production_pme_checkpoint_fixture()
    common = {
        "require_production": True,
        "sample_interval": 1,
        "diagnostic_interval": 1,
        "dt": 0.001,
        "temperature": 1.0,
        "friction": 0.1,
        "seed": 29,
        "restraint_k": 0.0,
        "minimize_steps": 0,
        "equilibration_steps": 0,
        "eager_nonbonded_pair_limit": 0,
    }
    continuous = run_mlx(
        prepared,
        out=tmp_path / "continuous.npz",
        steps=4,
        **common,
    )
    split_checkpoint = tmp_path / "split-checkpoint.npz"
    first = run_mlx(
        prepared,
        out=tmp_path / "split-first.npz",
        checkpoint_out=split_checkpoint,
        steps=2,
        **common,
    )
    resumed = run_mlx(
        prepared,
        out=tmp_path / "split-resumed.npz",
        resume_checkpoint=split_checkpoint,
        steps=2,
        **common,
    )

    np.testing.assert_allclose(
        np.asarray(resumed.final_state.positions),
        np.asarray(continuous.final_state.positions),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(resumed.final_state.velocities),
        np.asarray(continuous.final_state.velocities),
        rtol=1e-6,
        atol=1e-6,
    )
    assert first.final_state.step == 2
    assert resumed.final_state.step == 4
    checkpoint = load_simulation_checkpoint(split_checkpoint)
    assert checkpoint.step == 2
    assert checkpoint.time == pytest.approx(0.002)
    assert checkpoint.neighbor_policy["backend"] == "mlx_cell_pairs"
    assert checkpoint.metadata["fixed_cell"] is True
    assert checkpoint.metadata["runtime_execution_contract"] == {
        "dense_or_tiled_fallback_used": False,
        "eager_nonbonded_pair_limit": 0,
        "fixed_cell": True,
        "neighbor_backend": "mlx_cell_pairs",
        "neighbor_fallback_reason": None,
        "neighbor_representation": "pairs",
        "pme_force_term_count": 1,
        "shared_direct_space_neighbors": True,
        "topology_pair_policy": "lazy",
    }
    for result in (continuous, first, resumed):
        assert result.nonbonded_report["pme_execution_plan_count"] == 1
        plan = result.nonbonded_report["pme_execution_plans"][0]
        assert plan["build_count"] == 1
        assert plan["reuse_count"] > 0


def _npt_checkpoint_case(mode="anisotropic"):
    source = _production_pme_checkpoint_fixture()
    prepared = replace(
        source,
        molecule_ids=np.zeros((source.atom_count,), dtype=np.int32),
    )
    protocol_overrides = {
        "ensemble": "NPT",
        "proof_mode": "short_npt",
        "barostat": "monte_carlo" if mode == "isotropic" else mode,
        "npt_barostat": True,
    }
    common = {
        "require_production": True,
        "sample_interval": 1,
        "diagnostic_interval": 1,
        "dt": 0.001,
        "temperature": 1.0,
        "friction": 0.1,
        "seed": 29,
        "pressure_atm": 1.0,
        "barostat_interval": 2,
        "barostat_mode": mode,
        "barostat_axes": (True, True, True),
        "barostat_max_log_volume_scale": 0.001,
        "restraint_k": 0.0,
        "minimize_steps": 0,
        "equilibration_steps": 0,
        "eager_nonbonded_pair_limit": 0,
        "protocol_overrides": protocol_overrides,
    }
    return prepared, common


@pytest.mark.parametrize("mode", ["isotropic", "anisotropic", "membrane"])
def test_production_pme_npt_checkpoint_split_matches_uninterrupted_run(tmp_path, mode):
    from mlx_atomistic.prep.runner import run_mlx

    prepared, common = _npt_checkpoint_case(mode)
    continuous = run_mlx(
        prepared,
        out=tmp_path / "npt-continuous.npz",
        checkpoint_out=tmp_path / "npt-continuous-checkpoint.npz",
        steps=6,
        **common,
    )
    split_checkpoint = tmp_path / "npt-split-checkpoint.npz"
    first = run_mlx(
        prepared,
        out=tmp_path / "npt-split-first.npz",
        checkpoint_out=split_checkpoint,
        steps=3,
        **common,
    )
    resumed = run_mlx(
        prepared,
        out=tmp_path / "npt-split-resumed.npz",
        checkpoint_out=tmp_path / "npt-resumed-checkpoint.npz",
        resume_checkpoint=split_checkpoint,
        steps=3,
        **common,
    )

    for name in ("positions", "velocities", "forces"):
        np.testing.assert_allclose(
            np.asarray(getattr(resumed.final_state, name)),
            np.asarray(getattr(continuous.final_state, name)),
            rtol=1e-6,
            atol=1e-6,
        )
    np.testing.assert_allclose(
        np.asarray(resumed.final_cell.matrix),
        np.asarray(continuous.final_cell.matrix),
        rtol=1e-6,
        atol=1e-6,
    )
    assert resumed.barostat_metadata["proposal_history"] == continuous.barostat_metadata[
        "proposal_history"
    ]
    assert resumed.barostat_metadata["rng_state"] == continuous.barostat_metadata["rng_state"]
    first_record = load_npz_trajectory(tmp_path / "npt-split-first.npz")
    resumed_record = load_npz_trajectory(tmp_path / "npt-split-resumed.npz")
    continuous_record = load_npz_trajectory(tmp_path / "npt-continuous.npz")
    assert continuous_record.metadata["pressure_atm"] == 1.0
    assert continuous_record.metadata["barostat_interval"] == 2
    assert continuous_record.metadata["barostat_mode"] == mode
    assert continuous_record.metadata["barostat_axes"] == [True, True, True]
    protocol_identity = continuous_record.metadata["protocol_identity"]
    assert protocol_identity["kind"] == "project_defined_validation"
    assert "ensemble" not in protocol_identity["source_protocol"]
    assert protocol_identity["source_protocol_resolved"]["ensemble"] == "NVT"
    assert protocol_identity["validation_protocol"]["ensemble"] == "NPT"
    assert protocol_identity["validation_protocol_resolved"]["ensemble"] == "NPT"
    assert protocol_identity["validation_protocol_resolved"]["barostat_mode"] == mode
    assert protocol_identity["protocol_diff"]["ensemble"] == {
        "source": None,
        "validation": "NPT",
    }
    for name in ("sampled_positions", "sampled_velocities", "cell_history"):
        combined = np.concatenate(
            (
                np.asarray(getattr(first_record, name)),
                np.asarray(getattr(resumed_record, name))[1:],
            ),
            axis=0,
        )
        np.testing.assert_allclose(
            combined,
            np.asarray(getattr(continuous_record, name)),
            rtol=1e-6,
            atol=1e-6,
        )
    first_checkpoint = load_simulation_checkpoint(split_checkpoint)
    resumed_checkpoint = load_simulation_checkpoint(
        tmp_path / "npt-resumed-checkpoint.npz"
    )
    assert resumed_checkpoint.metadata["protocol_identity"] == protocol_identity
    assert first_checkpoint.metadata["fixed_cell"] is False
    assert first_checkpoint.cell_history_cursor == 3
    assert first_checkpoint.neighbor_reference_positions.shape == (3, 3)
    assert first_checkpoint.neighbor_state["rebuild_count"] >= 1
    assert first_checkpoint.neighbor_state["updates_since_check"] >= 0
    assert resumed_checkpoint.cell_history_cursor == 6
    np.testing.assert_array_equal(
        first_checkpoint.molecule_ids,
        prepared.molecule_ids,
    )
    assert resumed_checkpoint.barostat["attempts"] == continuous.barostat_attempts
    assert resumed_checkpoint.barostat["final_pme_plan_fingerprints"]
    assert resumed_checkpoint.barostat["final_pme_plan_fingerprints"] == (
        continuous.barostat_metadata["final_pme_plan_fingerprints"]
    )
    np.testing.assert_array_equal(resumed_record.sampled_positions[0], first_checkpoint.positions)
    np.testing.assert_array_equal(resumed_record.sampled_velocities[0], first_checkpoint.velocities)
    for result in (continuous, first, resumed):
        assert result.nonbonded_report["fixed_cell"] is False
        assert result.nonbonded_report["pme_execution_plan_count"] == 1
        assert np.all(np.isfinite(np.asarray(result.pressure)))

    other_mode = "anisotropic" if mode == "isotropic" else "isotropic"
    with pytest.raises(ValueError, match="protocol identity"):
        run_mlx(
            prepared,
            out=tmp_path / "npt-mismatched-resume.npz",
            resume_checkpoint=split_checkpoint,
            steps=1,
            **{
                **common,
                "barostat_mode": other_mode,
                "protocol_overrides": {
                    **common["protocol_overrides"],
                    "barostat": other_mode,
                },
            },
        )


def test_npt_resume_uses_saved_force_and_preserves_neighbor_cursor(tmp_path, monkeypatch):
    import mlx_atomistic.md as md
    from mlx_atomistic.prep.runner import run_mlx

    prepared, options = _npt_checkpoint_case()
    options["neighbor_check_interval"] = 7
    options["retain_diagnostics"] = True
    split = tmp_path / "split.npz"
    reference = tmp_path / "continuous.npz"
    restarted = tmp_path / "restarted.npz"
    continuous = run_mlx(prepared, steps=3, checkpoint_out=reference, **options)
    first = run_mlx(prepared, steps=2, checkpoint_out=split, **options)

    # Exaggerate the rounding difference between a diagnostic force and the
    # force committed by the barostat. Only the diagnostic energy should change.
    make_evaluator = md._make_energy_forces_by_term_evaluator

    def make_probe(*args, **kwargs):
        evaluate = make_evaluator(*args, **kwargs)

        def probe(positions):
            energy, forces, terms, virial = evaluate(positions)
            return energy + 1.0, forces + 10.0, terms, virial

        return probe

    monkeypatch.setattr(md, "_make_energy_forces_by_term_evaluator", make_probe)
    resumed = run_mlx(
        prepared, steps=1, resume_checkpoint=split, checkpoint_out=restarted, **options
    )
    np.testing.assert_array_equal(resumed.potential_energy[0], first.potential_energy[-1] + 1.0)
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(
            getattr(resumed.final_state, name), getattr(continuous.final_state, name)
        )
    expected = load_simulation_checkpoint(reference)
    observed = load_simulation_checkpoint(restarted)
    assert observed.neighbor_state == expected.neighbor_state
    np.testing.assert_array_equal(
        observed.neighbor_reference_positions, expected.neighbor_reference_positions
    )


@pytest.mark.parametrize(
    ("field", "delta", "message"),
    [
        ("forces", 1.0, "boundary checksum"),
        ("forces", np.nan, "forces must be finite"),
        ("positions", 1.0, "boundary checksum"),
        ("neighbor_reference_positions", 1.0, "boundary checksum"),
    ],
)
def test_npt_resume_rejects_corrupted_force_boundary(tmp_path, field, delta, message):
    from mlx_atomistic.prep.runner import run_mlx

    prepared, options = _npt_checkpoint_case()
    checkpoint = tmp_path / "split.npz"
    run_mlx(prepared, steps=2, checkpoint_out=checkpoint, **options)
    with np.load(checkpoint, allow_pickle=False) as data:
        arrays = dict(data)
    arrays[field][0, 0] += delta
    np.savez(checkpoint, **arrays)
    with pytest.raises(ValueError, match=message):
        run_mlx(prepared, steps=1, resume_checkpoint=checkpoint, **options)


def test_npt_resume_recomputes_forces_for_legacy_checkpoint(tmp_path):
    from mlx_atomistic.io import _decode_npz_json, _encode_npz_json
    from mlx_atomistic.prep.runner import run_mlx

    prepared, options = _npt_checkpoint_case()
    checkpoint = tmp_path / "split.npz"
    first = run_mlx(prepared, steps=2, checkpoint_out=checkpoint, **options)
    with np.load(checkpoint, allow_pickle=False) as data:
        arrays = dict(data)
    metadata = _decode_npz_json(arrays["metadata_json"])
    del metadata["npt_boundary_sha256"]
    arrays["metadata_json"] = _encode_npz_json(metadata)
    arrays["forces"].fill(1e6)
    np.savez(checkpoint, **arrays)
    resumed = run_mlx(prepared, steps=0, resume_checkpoint=checkpoint, **options)
    np.testing.assert_allclose(
        resumed.final_state.forces, first.final_state.forces, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("field", ["charges", "bond_k", "constraint_distance", "pme_alpha"])
def test_npt_resume_rejects_changed_force_inputs(tmp_path, field):
    from mlx_atomistic.prep.runner import run_mlx

    prepared, options = _npt_checkpoint_case()
    checkpoint = tmp_path / "step3.npz"
    run_mlx(prepared, steps=3, checkpoint_out=checkpoint, **options)
    changed = replace(prepared, **{field: getattr(prepared, field) * 2})
    if field == "pme_alpha":
        changed = replace(
            changed,
            metadata=replace(
                changed.metadata,
                pme_config={**prepared.metadata.pme_config, "alpha": float(changed.pme_alpha[0])},
            ),
        )
    out = tmp_path / "resumed.npz"
    with pytest.raises(ValueError, match="force identity|PME plan"):
        run_mlx(changed, steps=1, resume_checkpoint=checkpoint, out=out, **options)
    assert not out.exists()


def test_run_mlx_rejects_conflicting_barostat_mode(tmp_path):
    from mlx_atomistic.prep.runner import run_mlx

    prepared, options = _npt_checkpoint_case()
    out = tmp_path / "conflict.npz"
    with pytest.raises(ValueError, match="barostat mode"):
        run_mlx(prepared, steps=2, out=out, **{**options, "barostat_mode": "membrane"})
    assert not out.exists()


def test_npt_resume_accepts_equivalent_mode_and_reloaded_artifact(tmp_path):
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.runner import run_mlx

    prepared, options = _npt_checkpoint_case()
    checkpoint = tmp_path / "step3.npz"
    save_prepared_system(prepared, tmp_path)
    run_mlx(prepared, steps=3, checkpoint_out=checkpoint, **options)
    resumed = run_mlx(
        tmp_path, steps=1, resume_checkpoint=checkpoint, **{**options, "barostat_mode": "aniso"}
    )
    assert resumed.final_state.step == 4
    assert resumed.barostat_metadata["mode"] == "anisotropic"


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("force_identity_sha256", "force identity"),
        ("protocol_identity", "protocol identity"),
        ("final_pme_plan_fingerprints", "PME plan"),
    ],
)
def test_npt_resume_requires_persisted_identity(tmp_path, field, message):
    from mlx_atomistic.io import _decode_npz_json, _encode_npz_json
    from mlx_atomistic.prep.runner import run_mlx

    prepared, options = _npt_checkpoint_case()
    checkpoint = tmp_path / "step3.npz"
    run_mlx(prepared, steps=3, checkpoint_out=checkpoint, **options)
    with np.load(checkpoint, allow_pickle=False) as data:
        arrays = dict(data)
    key = "barostat_json" if field == "final_pme_plan_fingerprints" else "metadata_json"
    payload = _decode_npz_json(arrays[key])
    del payload[field]
    arrays[key] = _encode_npz_json(payload)
    np.savez(checkpoint, **arrays)
    assert load_simulation_checkpoint(checkpoint).step == 3
    with pytest.raises(ValueError, match=message):
        run_mlx(prepared, steps=1, resume_checkpoint=checkpoint, **options)


def test_checkpoint_force_identity_excludes_starting_state_and_tracks_restraints(tmp_path):
    from mlx_atomistic.prep.runner import run_mlx

    prepared = _production_pme_checkpoint_fixture()
    options = dict(
        require_production=True,
        minimize_steps=0,
        equilibration_steps=0,
        eager_nonbonded_pair_limit=0,
        restraint_k=1.0,
    )
    checkpoint = tmp_path / "step3.npz"
    prepared = replace(prepared, restraint_mask=np.asarray([True, False, False]))
    run_mlx(prepared, steps=3, checkpoint_out=checkpoint, **options)
    moved = replace(
        prepared,
        positions=prepared.positions + 0.1,
        velocities=prepared.velocities + 0.1,
        metadata=replace(prepared.metadata, created_at="relocated"),
    )
    assert run_mlx(moved, steps=1, resume_checkpoint=checkpoint, **options).final_state.step == 4
    with pytest.raises(ValueError, match="force identity"):
        run_mlx(moved, steps=1, resume_checkpoint=checkpoint, **{**options, "restraint_k": 2.0})


@pytest.mark.parametrize(
    ("mode", "mode_options"),
    [
        ("isotropic", {}),
        ("anisotropic", {"axes": (True, True, True)}),
        ("membrane", {"membrane_plane": "xy", "normal_axis": "z"}),
    ],
)
def test_npt_checkpoint_preserves_final_cell_for_restart_continuation(
    tmp_path,
    mode,
    mode_options,
):
    positions = np.array(
        [[1.0, 1.0, 1.0], [2.1, 1.0, 1.0], [1.0, 2.2, 1.0]],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions)
    masses = np.asarray([1.0, 1.0, 1.0], dtype=np.float32)
    molecule_ids = np.asarray([0, 0, 1], dtype=np.int32)
    thermostat = LangevinThermostat(temperature=0.5, friction=1.0, seed=23)
    barostat = MonteCarloBarostat(
        pressure=0.0,
        temperature=0.5,
        interval=2,
        seed=4,
        max_log_volume_scale=0.01,
        mode=mode,
        **mode_options,
    )

    continuous = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=Cell.cubic(7.0),
        force_terms=LennardJonesPotential(cutoff=3.0),
        config=SimulationConfig(
            dt=0.001,
            steps=10,
            sample_interval=1,
            diagnostic_interval=1,
        ),
        thermostat=thermostat,
        barostat=barostat,
        molecule_ids=molecule_ids,
    )
    first = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=Cell.cubic(7.0),
        force_terms=LennardJonesPotential(cutoff=3.0),
        config=SimulationConfig(
            dt=0.001,
            steps=3,
            sample_interval=1,
            diagnostic_interval=1,
        ),
        thermostat=thermostat,
        barostat=barostat,
        molecule_ids=molecule_ids,
    )

    checkpoint_path = tmp_path / "npt-checkpoint.npz"
    save_simulation_checkpoint(
        checkpoint_path,
        first.final_state,
        cell=first.final_cell,
        thermostat={
            "temperature": 0.5,
            "friction": 1.0,
            "seed": 23,
            "rng_step_offset": first.final_state.step,
        },
        barostat=first.barostat_metadata,
        molecule_ids=molecule_ids,
        neighbor_policy={"ensemble": "NPT", "barostat": mode},
        force_terms=("lj",),
        diagnostic_cursor=first.final_state.step,
        cell_history_cursor=3,
        metadata={
            "ensemble": "NPT",
            "barostat": mode,
            "barostat_attempts": first.barostat_attempts,
            "barostat_accepted": first.barostat_accepted,
        },
    )

    checkpoint = load_simulation_checkpoint(checkpoint_path)
    restart_cell = (
        Cell.orthorhombic(checkpoint.cell.tolist())
        if checkpoint.cell.shape == (3,)
        else Cell(checkpoint.cell)
    )
    resumed = simulate_npt(
        checkpoint.positions,
        checkpoint.velocities,
        masses=checkpoint.masses,
        cell=restart_cell,
        force_terms=LennardJonesPotential(cutoff=3.0),
        config=SimulationConfig(
            dt=0.001,
            steps=7,
            sample_interval=1,
            diagnostic_interval=1,
            initial_step=checkpoint.step,
            initial_time=checkpoint.time,
        ),
        thermostat=LangevinThermostat(
            temperature=0.5,
            friction=1.0,
            seed=23,
            rng_step_offset=checkpoint.step,
        ),
        barostat=barostat,
        barostat_state=checkpoint.barostat,
        molecule_ids=checkpoint.molecule_ids,
    )
    with pytest.raises(
        ValueError,
        match="barostat checkpoint pressure does not match requested configuration",
    ):
        simulate_npt(
            checkpoint.positions,
            checkpoint.velocities,
            masses=checkpoint.masses,
            cell=restart_cell,
            force_terms=LennardJonesPotential(cutoff=3.0),
            config=SimulationConfig(
                dt=0.001,
                steps=1,
                sample_interval=1,
                diagnostic_interval=1,
                initial_step=checkpoint.step,
                initial_time=checkpoint.time,
            ),
            thermostat=replace(thermostat, rng_step_offset=checkpoint.step),
            barostat=replace(barostat, pressure=1.0),
            barostat_state=checkpoint.barostat,
            molecule_ids=checkpoint.molecule_ids,
        )

    assert checkpoint.step == first.final_state.step
    assert checkpoint.thermostat["rng_step_offset"] == first.final_state.step
    assert checkpoint.neighbor_policy == {"ensemble": "NPT", "barostat": mode}
    assert checkpoint.cell_history_cursor == 3
    np.testing.assert_array_equal(checkpoint.molecule_ids, molecule_ids)
    assert checkpoint.metadata["ensemble"] == "NPT"
    assert checkpoint.metadata["barostat_attempts"] == 1
    assert resumed.barostat_attempts == continuous.barostat_attempts
    assert resumed.barostat_accepted == continuous.barostat_accepted
    assert resumed.barostat_metadata["mode"] == mode
    assert resumed.barostat_metadata["axis_attempts"] == continuous.barostat_metadata[
        "axis_attempts"
    ]
    assert resumed.barostat_metadata["axis_accepted"] == continuous.barostat_metadata[
        "axis_accepted"
    ]
    assert resumed.barostat_metadata["proposal_volume_steps"] == (
        continuous.barostat_metadata["proposal_volume_steps"]
    )
    assert resumed.barostat_metadata["adaptation_attempts"] == (
        continuous.barostat_metadata["adaptation_attempts"]
    )
    assert resumed.barostat_metadata["adaptation_accepted"] == (
        continuous.barostat_metadata["adaptation_accepted"]
    )
    assert resumed.barostat_metadata["proposal_history"] == continuous.barostat_metadata[
        "proposal_history"
    ]
    assert resumed.barostat_metadata["rng_state"] == continuous.barostat_metadata["rng_state"]
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_allclose(
            np.asarray(getattr(resumed.final_state, name)),
            np.asarray(getattr(continuous.final_state, name)),
            rtol=1e-6,
            atol=1e-6,
        )
    np.testing.assert_allclose(
        np.asarray(resumed.final_cell.matrix),
        np.asarray(continuous.final_cell.matrix),
        rtol=1e-6,
        atol=1e-6,
    )
    for name in (
        "sampled_positions",
        "sampled_velocities",
        "sampled_steps",
        "sampled_time",
        "potential_energy",
        "kinetic_energy",
        "total_energy",
        "temperature",
        "cell_history",
    ):
        combined = np.concatenate(
            (
                np.asarray(getattr(first, name)),
                np.asarray(getattr(resumed, name))[1:],
            ),
            axis=0,
        )
        np.testing.assert_allclose(
            combined,
            np.asarray(getattr(continuous, name)),
            rtol=1e-6,
            atol=1e-6,
        )


def test_triclinic_checkpoint_and_trajectory_preserve_cell_matrix(tmp_path):
    matrix = np.asarray(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(matrix)
    positions = np.asarray([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    result = simulate_nvt(
        positions,
        velocities,
        masses=np.asarray([1.0, 1.0], dtype=np.float32),
        cell=cell,
        force_terms=LennardJonesPotential(cutoff=2.5),
        config=SimulationConfig(dt=0.001, steps=1, sample_interval=1, diagnostic_interval=1),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=23),
    )
    checkpoint_state = SimulationState(
        positions=as_mx_array(positions),
        velocities=as_mx_array(velocities),
        masses=as_mx_array([1.0, 1.0]),
        forces=as_mx_array(np.zeros_like(positions)),
        step=1,
        time=0.001,
    )

    checkpoint_path = tmp_path / "triclinic-checkpoint.npz"
    trajectory_path = tmp_path / "triclinic-trajectory.npz"
    save_simulation_checkpoint(checkpoint_path, checkpoint_state, cell=cell)
    save_npz_trajectory(trajectory_path, result, cell=cell)

    checkpoint = load_simulation_checkpoint(checkpoint_path)
    record = load_npz_trajectory(trajectory_path)
    np.testing.assert_allclose(checkpoint.cell, matrix)
    np.testing.assert_allclose(record.cell, matrix)
    np.testing.assert_allclose(
        record.cell_history,
        np.broadcast_to(matrix, (result.sampled_positions.shape[0], 3, 3)),
    )
    assert checkpoint.barostat == {}
    assert checkpoint.molecule_ids.size == 0
    assert checkpoint.cell_history_cursor == 0


def test_legacy_single_cell_trajectory_loads_cell_history_compatibly(tmp_path):
    matrix = np.diag(np.asarray([4.0, 5.0, 6.0], dtype=np.float32))
    source = tmp_path / "current.npz"
    legacy = tmp_path / "legacy.npz"
    result = _run_nvt(
        np.asarray([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0]], dtype=np.float32),
        np.zeros((2, 3), dtype=np.float32),
        steps=2,
    )
    save_npz_trajectory(source, result, cell=Cell.orthorhombic([4.0, 5.0, 6.0]))
    with np.load(source, allow_pickle=False) as data:
        payload = {
            name: np.asarray(data[name])
            for name in data.files
            if name != "cell_history"
        }
    np.savez_compressed(legacy, **payload)

    record = load_npz_trajectory(legacy)

    np.testing.assert_allclose(
        record.cell_history,
        np.broadcast_to(matrix, (result.sampled_positions.shape[0], 3, 3)),
    )


def test_atomic_trajectory_write_preserves_prior_complete_file(tmp_path, monkeypatch):
    trajectory = tmp_path / "trajectory.npz"
    result = _run_nvt(
        np.asarray([[1.0, 1.0, 1.0], [2.2, 1.0, 1.0]], dtype=np.float32),
        np.zeros((2, 3), dtype=np.float32),
        steps=2,
    )
    save_npz_trajectory(trajectory, result, cell=Cell.cubic(6.0))
    original_steps = load_npz_trajectory(trajectory).sampled_steps.copy()

    def _fail_after_partial_write(handle, **_payload):
        handle.write(b"incomplete")
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(
        "mlx_atomistic.io.np.savez_compressed",
        _fail_after_partial_write,
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        save_npz_trajectory(trajectory, result, cell=Cell.cubic(6.0))

    np.testing.assert_array_equal(
        load_npz_trajectory(trajectory).sampled_steps,
        original_steps,
    )
    assert not (tmp_path / ".trajectory.npz.tmp").exists()


def test_checkpoint_reports_hmr_state_from_metadata(tmp_path):
    positions = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    state = SimulationState(
        positions=as_mx_array(positions),
        velocities=as_mx_array(np.zeros_like(positions)),
        masses=as_mx_array([3.024, 13.983]),
        forces=as_mx_array(np.zeros_like(positions)),
        step=2,
        time=0.002,
    )
    hmr_state = {
        "status": "represented_by_masses",
        "policy": {
            "target_hydrogen_mass": 3.024,
            "virtual_sites_supported": False,
        },
        "original_masses": [1.008, 15.999],
        "transformed_masses": [3.024, 13.983],
        "selected_hydrogens": [{"hydrogen_index": 0, "heavy_atom_index": 1}],
    }
    checkpoint_path = tmp_path / "hmr-checkpoint.npz"

    save_simulation_checkpoint(
        checkpoint_path,
        state,
        metadata={"hydrogen_mass_repartitioning": hmr_state},
    )

    checkpoint = load_simulation_checkpoint(checkpoint_path)
    assert checkpoint.hmr_state["status"] == "represented_by_masses"
    assert checkpoint.hmr_state["policy"]["virtual_sites_supported"] is False
    assert checkpoint.hmr_state["transformed_masses"] == [3.024, 13.983]


def test_npz_metadata_json_round_trips_uint8_and_legacy_string_encodings(tmp_path):
    import json

    from mlx_atomistic.prep.notebook import load_prepared_npz_trajectory

    positions = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    state = SimulationState(
        positions=as_mx_array(positions),
        velocities=as_mx_array(np.zeros_like(positions)),
        masses=as_mx_array([12.0, 16.0]),
        forces=as_mx_array(np.zeros_like(positions)),
        step=3,
        time=0.006,
    )
    meta = {"workflow": "encoding_check", "label": "café-µs", "count": 42}
    ckpt_uint8 = tmp_path / "ckpt-uint8.npz"
    save_simulation_checkpoint(ckpt_uint8, state, metadata=meta)

    with np.load(ckpt_uint8, allow_pickle=False) as archive:
        assert archive["metadata_json"].dtype == np.uint8
        assert archive["thermostat_json"].dtype == np.uint8
        base_payload = {name: np.asarray(archive[name]) for name in archive.files}
    assert load_simulation_checkpoint(ckpt_uint8).metadata == meta

    # Legacy UTF-32 (<U) and raw bytes (S) checkpoint archives must load cleanly.
    encoded_text = json.dumps(meta, sort_keys=True)
    ckpt_unicode = tmp_path / "ckpt-unicode.npz"
    np.savez_compressed(
        ckpt_unicode,
        **{**base_payload, "metadata_json": np.asarray(encoded_text)},
    )
    assert load_simulation_checkpoint(ckpt_unicode).metadata == meta

    ckpt_bytes = tmp_path / "ckpt-bytes.npz"
    np.savez_compressed(
        ckpt_bytes,
        **{**base_payload, "metadata_json": np.asarray(encoded_text.encode("utf-8"))},
    )
    assert load_simulation_checkpoint(ckpt_bytes).metadata == meta

    # Same check for trajectories (both core loader and notebook loader).
    from types import SimpleNamespace

    dummy_result = SimpleNamespace(
        sampled_positions=positions[None, :, :],
        sampled_velocities=np.zeros((1, 2, 3), dtype=np.float32),
        sampled_steps=np.asarray([0], dtype=np.int32),
        sampled_time=np.asarray([0.0], dtype=np.float32),
        diagnostic_steps=np.asarray([0], dtype=np.int32),
        diagnostic_time=np.asarray([0.0], dtype=np.float32),
        potential_energy=np.asarray([1.0], dtype=np.float32),
        kinetic_energy=np.asarray([0.5], dtype=np.float32),
        total_energy=np.asarray([1.5], dtype=np.float32),
        potential_energy_by_term={},
        temperature=np.asarray([300.0], dtype=np.float32),
        pair_count=np.asarray([1], dtype=np.int32),
        rebuild_count=np.asarray([1], dtype=np.int32),
        constraint_max_error=np.asarray([0.0], dtype=np.float32),
    )
    traj_uint8 = tmp_path / "traj-uint8.npz"
    save_npz_trajectory(traj_uint8, dummy_result, symbols=("C", "O"), metadata=meta)
    with np.load(traj_uint8, allow_pickle=False) as archive:
        assert archive["metadata_json"].dtype == np.uint8
        traj_payload = {name: np.asarray(archive[name]) for name in archive.files}
    assert load_npz_trajectory(traj_uint8).metadata == meta
    assert load_prepared_npz_trajectory(traj_uint8).metadata == meta

    traj_unicode = tmp_path / "traj-unicode.npz"
    np.savez_compressed(
        traj_unicode,
        **{**traj_payload, "metadata_json": np.asarray(encoded_text)},
    )
    assert load_npz_trajectory(traj_unicode).metadata == meta
    assert load_prepared_npz_trajectory(traj_unicode).metadata == meta

    traj_bytes = tmp_path / "traj-bytes.npz"
    np.savez_compressed(
        traj_bytes,
        **{**traj_payload, "metadata_json": np.asarray(encoded_text.encode("utf-8"))},
    )
    assert load_npz_trajectory(traj_bytes).metadata == meta
    assert load_prepared_npz_trajectory(traj_bytes).metadata == meta


def test_restore_checkpoint_neighbor_state_validates_extended_virtual_site_count():
    from types import SimpleNamespace

    from mlx_atomistic.neighbors import NeighborListManager
    from mlx_atomistic.prep.runner import _restore_checkpoint_neighbor_state
    from mlx_atomistic.virtual_sites import VirtualSiteManager, tip4p_ew_virtual_site

    vs_manager = VirtualSiteManager((tip4p_ew_virtual_site(0, 1, 2),), n_real_atoms=3)
    neighbor_manager = NeighborListManager(Cell.cubic(10.0), cutoff=4.0, skin=0.5)
    extended_ref = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.9572, 0.0, 0.0],
            [-0.24, 0.92, 0.0],
            [0.08, 0.10, 0.0],
        ],
        dtype=np.float32,
    )
    checkpoint = SimpleNamespace(
        neighbor_reference_positions=extended_ref,
        neighbor_state={
            "rebuild_count": 2,
            "updates_since_check": 0,
            "last_max_displacement": 0.05,
        },
    )

    _restore_checkpoint_neighbor_state(
        checkpoint,
        neighbor_manager=neighbor_manager,
        positions_shape=(3, 3),
        virtual_sites=vs_manager,
    )
    assert neighbor_manager.rebuild_count == 2
    assert np.asarray(neighbor_manager.reference_positions).shape == (4, 3)

    bad_checkpoint = SimpleNamespace(
        neighbor_reference_positions=extended_ref[:3],
        neighbor_state=checkpoint.neighbor_state,
    )
    with pytest.raises(ValueError, match="neighbor reference positions"):
        _restore_checkpoint_neighbor_state(
            bad_checkpoint,
            neighbor_manager=neighbor_manager,
            positions_shape=(3, 3),
            virtual_sites=vs_manager,
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"pressure_atm": 2.0}, "barostat pressure"),
        ({"barostat_interval": 10}, "barostat interval"),
        ({"barostat_mode": "isotropic"}, "barostat mode"),
        ({"barostat_axes": (True, False, True)}, "barostat axes"),
    ],
)
def test_validate_resume_checkpoint_rejects_mismatched_npt_barostat_parameters(overrides, match):
    from types import SimpleNamespace

    from mlx_atomistic.io import SimulationCheckpoint
    from mlx_atomistic.prep.runner import _validate_resume_checkpoint
    from mlx_atomistic.units import ATM_TO_KJ_PER_MOL_ANGSTROM3, MDUnitSystem

    positions = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    masses = np.asarray([12.0, 1.0], dtype=np.float32)
    cell = Cell.cubic(10.0)
    system = SimpleNamespace(
        positions=positions,
        cell=cell,
        molecule_ids=np.asarray([0, 0], dtype=np.int32),
    )
    checkpoint = SimulationCheckpoint(
        positions=positions,
        velocities=np.zeros_like(positions),
        forces=np.zeros_like(positions),
        masses=masses,
        step=4,
        time=0.004,
        cell=np.asarray([10.0, 10.0, 10.0], dtype=np.float32),
        cell_history_cursor=2,
        molecule_ids=np.asarray([0, 0], dtype=np.int32),
        barostat={
            "mode": "anisotropic",
            "pressure": 1.0 * ATM_TO_KJ_PER_MOL_ANGSTROM3,
            "interval": 25,
            "axes": {"x": True, "y": True, "z": True},
        },
        thermostat={"temperature": 300.0, "friction": 1.0, "seed": 7, "rng_step_offset": 4},
        neighbor_policy={"skin": 0.5, "check_interval": 1},
        force_terms=("lj",),
        diagnostic_cursor=4,
        metadata={"dt": 0.001},
    )
    kwargs = {
        "system": system,
        "masses": masses,
        "force_terms": (SimpleNamespace(name="lj"),),
        "fixed_cell": False,
        "dt": 0.001,
        "temperature": 300.0,
        "friction": 1.0,
        "seed": 7,
        "neighbor_skin": 0.5,
        "neighbor_check_interval": 1,
        "hmr_state": {"status": "absent"},
        "pressure_atm": 1.0,
        "barostat_interval": 25,
        "barostat_mode": "anisotropic",
        "barostat_axes": (True, True, True),
        "unit_system": MDUnitSystem(),
    }
    # Baseline matches cleanly.
    _validate_resume_checkpoint(checkpoint, **kwargs)

    kwargs.update(overrides)
    with pytest.raises(ValueError, match=match):
        _validate_resume_checkpoint(checkpoint, **kwargs)


@pytest.mark.gpu
def test_metal_order5_npt_replays_diagnostics_and_forces_across_checkpoint(tmp_path, monkeypatch):
    import mlx.core as mx

    from mlx_atomistic.prep.runner import run_mlx

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    with mx.stream(mx.gpu):
        prepared, common = _npt_checkpoint_case()
        prepared = replace(
            prepared,
            metadata=replace(
                prepared.metadata,
                pme_config={**prepared.metadata.pme_config, "assignment_order": 5},
            ),
            pme_assignment_order=np.asarray([5], dtype=np.int32),
        )
        checkpoint = tmp_path / "npt-metal.npz"
        full = run_mlx(prepared, steps=8, retain_sampled_frames=True, **common)
        first = run_mlx(
            prepared,
            steps=4,
            checkpoint_out=checkpoint,
            retain_sampled_frames=True,
            **common,
        )
        last = run_mlx(
            prepared,
            steps=4,
            resume_checkpoint=checkpoint,
            retain_sampled_frames=True,
            **common,
        )
        for name in ("positions", "velocities", "forces"):
            np.testing.assert_array_equal(
                getattr(full.final_state, name), getattr(last.final_state, name)
            )
        for name in (
            "sampled_positions",
            "sampled_velocities",
            "cell_history",
            "total_energy",
            "pressure_tensor",
            "virial_tensor",
        ):
            joined = np.concatenate([getattr(first, name), getattr(last, name)[1:]])
            np.testing.assert_array_equal(getattr(full, name), joined)
        assert full.barostat_metadata["proposal_history"] == (
            last.barostat_metadata["proposal_history"]
        )


def test_prepared_nvt_resume_preserves_verified_force_and_neighbor_cursor(monkeypatch):
    import mlx_atomistic.md as md
    from mlx_atomistic.prep.runner import run_mlx

    prepared = _production_pme_checkpoint_fixture()

    def advance(steps, boundary=None):
        outputs = {}
        result = run_mlx(
            prepared,
            steps=steps,
            temperature=1.0,
            friction=0.1,
            seed=29,
            restraint_k=0.0,
            minimize_steps=0,
            equilibration_steps=0,
            require_production=True,
            eager_nonbonded_pair_limit=0,
            neighbor_check_interval=7,
            resume_checkpoint=boundary,
            _capture_outputs=outputs,
        )
        return result.final_state, outputs["checkpoint"]

    expected, full = advance(3)
    _, split = advance(2)
    original = md._make_energy_forces_by_term_evaluator

    def diagnostic_probe(*args, **kwargs):
        evaluate = original(*args, **kwargs)

        def evaluate_probe(positions):
            energy, forces, terms, virial = evaluate(positions)
            return energy, forces + 10.0, terms, virial

        return evaluate_probe

    monkeypatch.setattr(md, "_make_energy_forces_by_term_evaluator", diagnostic_probe)
    actual, resumed = advance(1, split)
    assert resumed.neighbor_state == full.neighbor_state
    np.testing.assert_array_equal(resumed.prng_key, full.prng_key)
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    for field in ("positions", "forces", "neighbor_reference_positions"):
        with pytest.raises(ValueError, match="boundary checksum"):
            advance(1, replace(split, **{field: getattr(split, field) + 0.01}))
