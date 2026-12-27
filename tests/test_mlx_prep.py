from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _rb_prepared_system():
    from mlx_atomistic.prep.io import synthetic_prepared_system

    prepared = synthetic_prepared_system()
    positions = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            "supported_terms": ["rb_dihedral"],
            "unsupported_terms": [],
        },
    )
    return replace(
        prepared,
        metadata=metadata,
        symbols=np.asarray(["H", "C", "C", "H"], dtype=str),
        atom_names=np.asarray(["H1", "C1", "C2", "H2"], dtype=str),
        atom_types=np.asarray(["H", "CT", "CT", "H"], dtype=str),
        residue_names=np.asarray(["LIG"] * 4, dtype=str),
        residue_ids=np.ones((4,), dtype=np.int32),
        chain_ids=np.asarray(["A"] * 4, dtype=str),
        positions=positions,
        velocities=np.zeros((4, 3), dtype=np.float32),
        masses=np.asarray([1.008, 12.011, 12.011, 1.008], dtype=np.float32),
        charges=np.zeros((4,), dtype=np.float32),
        sigma=np.ones((4,), dtype=np.float32),
        epsilon=np.zeros((4,), dtype=np.float32),
        bonds=np.empty((0, 2), dtype=np.int32),
        bond_k=np.asarray([], dtype=np.float32),
        bond_length=np.asarray([], dtype=np.float32),
        angles=np.empty((0, 3), dtype=np.int32),
        angle_k=np.asarray([], dtype=np.float32),
        angle_theta=np.asarray([], dtype=np.float32),
        dihedrals=np.empty((0, 4), dtype=np.int32),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=np.empty((0, 2), dtype=np.int32),
        ligand_mask=np.ones((4,), dtype=bool),
        receptor_mask=np.zeros((4,), dtype=bool),
        restraint_mask=np.zeros((4,), dtype=bool),
        reference_positions=positions.copy(),
        rb_dihedrals=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        rb_c0=np.asarray([0.1], dtype=np.float32),
        rb_c1=np.asarray([0.2], dtype=np.float32),
        rb_c2=np.asarray([0.3], dtype=np.float32),
        rb_c3=np.asarray([0.4], dtype=np.float32),
        rb_c4=np.asarray([0.5], dtype=np.float32),
        rb_c5=np.asarray([0.6], dtype=np.float32),
    )


def _pme_prepared_system(assignment_order: int):
    from mlx_atomistic.prep.io import synthetic_prepared_system

    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        pme_config={
            "mesh_shape": [8, 8, 8],
            "alpha": 0.35,
            "real_cutoff": 5.0,
            "assignment_order": assignment_order,
            "charge_tolerance": 1e-5,
            "background_policy": "reject_non_neutral",
        },
        protocol_metadata={
            **prepared.metadata.protocol_metadata,
            "nonbonded": {"cutoff": 5.0},
        },
        compatibility_report={
            **prepared.metadata.compatibility_report,
            "electrostatics_model": "pme",
            "supported_terms": [
                *prepared.metadata.compatibility_report["supported_terms"],
                "pme",
            ],
            "required_terms": [
                *prepared.metadata.compatibility_report["supported_terms"],
                "pme",
            ],
        },
    )
    return replace(
        prepared,
        metadata=metadata,
        cell_lengths=np.asarray([12.0, 12.0, 12.0], dtype=np.float32),
        pme_mesh_shape=np.asarray([8, 8, 8], dtype=np.int32),
        pme_alpha=np.asarray([0.35], dtype=np.float32),
        pme_real_cutoff=np.asarray([5.0], dtype=np.float32),
        pme_assignment_order=np.asarray([assignment_order], dtype=np.int32),
        pme_charge_tolerance=np.asarray([1e-5], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([True], dtype=bool),
        pme_background_policy=np.asarray(["reject_non_neutral"], dtype=str),
    )


def _nonbonded_exception_parameters(prepared, pair: tuple[int, int]) -> np.ndarray:
    pairs = np.asarray(prepared.nonbonded_exception_pairs, dtype=np.int32)
    normalized = tuple(sorted(pair))
    matches = np.flatnonzero(
        np.all(pairs == np.asarray(normalized, dtype=np.int32), axis=1)
    )
    assert matches.size == 1
    index = int(matches[0])
    return np.asarray(
        [
            prepared.nonbonded_exception_charge_product[index],
            prepared.nonbonded_exception_sigma[index],
            prepared.nonbonded_exception_epsilon[index],
        ],
        dtype=np.float64,
    )


def test_core_import_does_not_require_prep_dependencies():
    import mlx_atomistic

    assert mlx_atomistic.__version__


def test_mlx_prep_import_and_dependency_report():
    import mlx_atomistic.prep
    from mlx_atomistic.prep.prepare import MissingPrepDependencyError

    status = mlx_atomistic.prep.optional_prep_dependency_status()
    assert {"gemmi", "rdkit"} <= set(status)
    assert "parmed" not in status
    assert "openmm" not in status
    assert "pdbfixer" not in status
    if not all(status.values()):
        with pytest.raises(
            MissingPrepDependencyError,
            match="Production biomolecular preparation needs optional parsing",
        ):
            mlx_atomistic.prep.require_production_prep_dependencies()


def test_prepared_artifact_round_trip(tmp_path: Path):
    from mlx_atomistic.prep.io import (
        load_prepared_system,
        save_prepared_system,
        synthetic_prepared_system,
    )

    prepared = synthetic_prepared_system()
    save_prepared_system(prepared, tmp_path)
    loaded = load_prepared_system(tmp_path)

    assert loaded.atom_count == prepared.atom_count
    np.testing.assert_allclose(loaded.positions, prepared.positions)
    np.testing.assert_array_equal(loaded.bonds, prepared.bonds)
    assert loaded.metadata.parameter_source == "synthetic_test"
    assert not (tmp_path / "view.pdb").exists()
    assert not list(tmp_path.glob(".*.tmp-*"))

    pdb_dir = tmp_path / "with-pdb"
    save_prepared_system(prepared, pdb_dir, write_pdb=True)
    assert (pdb_dir / "view.pdb").exists()
    assert not list(pdb_dir.glob(".*.tmp-*"))


def test_notebook_bundle_loader_uses_prepared_topology_without_writing_view_pdb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from mlx_atomistic import trajectory_adapters
    from mlx_atomistic.prep import notebook
    from mlx_atomistic.prep.io import (
        save_prepared_system,
        synthetic_prepared_system,
        write_view_pdb,
    )
    from mlx_atomistic.prep.runner import run_mlx

    prepared = synthetic_prepared_system()
    save_prepared_system(prepared, tmp_path)
    assert not (tmp_path / "view.pdb").exists()

    # Default run_mlx writes nothing (neither trajectory.npz nor view.pdb).
    run_mlx(
        tmp_path,
        steps=1,
        sample_interval=1,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
    )
    assert not (tmp_path / "trajectory.npz").exists()
    assert not (tmp_path / "view.pdb").exists()

    # Explicit out= writes only trajectory.npz, still without hidden view.pdb.
    traj_path = tmp_path / "trajectory.npz"
    run_mlx(
        tmp_path,
        out=traj_path,
        steps=1,
        sample_interval=1,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
    )
    assert traj_path.exists()
    assert not (tmp_path / "view.pdb").exists()

    def fake_universe(topology, positions, *, time_ps, cell_angstrom):
        np.testing.assert_array_equal(topology.atom_names, prepared.atom_names)
        assert positions.shape[1] == prepared.atom_count
        assert len(time_ps) == len(positions)
        assert cell_angstrom is None
        return SimpleNamespace(atoms=list(range(prepared.atom_count)))

    monkeypatch.setattr(trajectory_adapters, "mdanalysis_universe_from_arrays", fake_universe)
    bundle = notebook.load_prepared_trajectory_bundle(tmp_path)
    assert bundle.view_path is None
    assert not (tmp_path / "view.pdb").exists()
    assert bundle.prepared.atom_count == prepared.atom_count
    assert bundle.trajectory.sampled_positions.shape[1] == prepared.atom_count

    write_view_pdb(tmp_path / "view.pdb", prepared)
    assert notebook.load_prepared_trajectory_bundle(tmp_path).view_path == tmp_path / "view.pdb"


def test_prepared_artifact_round_trips_rb_arrays(tmp_path: Path):
    from mlx_atomistic.prep.io import load_prepared_system, save_prepared_system

    prepared = _rb_prepared_system()
    save_prepared_system(prepared, tmp_path)
    loaded = load_prepared_system(tmp_path)

    np.testing.assert_array_equal(loaded.rb_dihedrals, prepared.rb_dihedrals)
    for name in ("rb_c0", "rb_c1", "rb_c2", "rb_c3", "rb_c4", "rb_c5"):
        np.testing.assert_allclose(getattr(loaded, name), getattr(prepared, name))


@pytest.mark.parametrize("assignment_order", [4, 5])
def test_prepared_artifact_round_trips_pme_assignment_order(
    tmp_path: Path,
    assignment_order: int,
):
    from mlx_atomistic.prep.io import load_prepared_system, save_prepared_system

    prepared = _pme_prepared_system(assignment_order)
    save_prepared_system(prepared, tmp_path)
    loaded = load_prepared_system(tmp_path)

    assert loaded.metadata.pme_config["assignment_order"] == assignment_order
    assert int(loaded.pme_assignment_order[0]) == assignment_order


@pytest.mark.parametrize(
    ("field_name", "value", "match"),
    [
        ("rb_dihedrals", np.asarray([0, 1, 2, 3], dtype=np.int32), "rb_dihedrals"),
        ("rb_dihedrals", np.asarray([[0, 1, 2, 8]], dtype=np.int32), "rb_dihedrals"),
        ("rb_c3", np.asarray([0.4, 0.5], dtype=np.float32), "rb_c3"),
        ("rb_c2", np.asarray([np.nan], dtype=np.float32), "rb_c2"),
    ],
)
def test_prepared_system_validate_rejects_invalid_rb_arrays(field_name, value, match):
    prepared = replace(_rb_prepared_system(), **{field_name: value})

    with pytest.raises(ValueError, match=match):
        prepared.validate()


def test_prepared_artifact_round_trips_cell_matrix(tmp_path: Path):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact
    from mlx_atomistic.prep.io import (
        load_prepared_system,
        save_prepared_system,
        synthetic_prepared_system,
    )

    matrix = np.asarray(
        [
            [4.0, 0.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.5, 0.25, 2.0],
        ],
        dtype=np.float32,
    )
    prepared = replace(
        synthetic_prepared_system(),
        cell_lengths=np.linalg.norm(matrix, axis=1).astype(np.float32),
        cell_matrix=matrix,
    )

    save_prepared_system(prepared, tmp_path)
    loaded = load_prepared_system(tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path)

    np.testing.assert_allclose(loaded.cell_matrix, matrix)
    np.testing.assert_allclose(artifact.arrays["cell_matrix"], matrix)
    assert artifact.cell is not None
    np.testing.assert_allclose(np.asarray(artifact.cell.matrix), matrix)


def test_gpcrmd_protocol_box_preserves_cell_matrix():
    from mlx_atomistic.prep.gpcrmd import _apply_gpcrmd_protocol_box
    from mlx_atomistic.prep.io import synthetic_prepared_system

    matrix = np.asarray(
        [
            [20.0, 0.0, 0.0],
            [2.0, 19.0, 0.0],
            [0.5, 1.0, 18.0],
        ],
        dtype=np.float32,
    )
    prepared = _apply_gpcrmd_protocol_box(
        synthetic_prepared_system(),
        {
            "box_vectors": matrix.astype(float).tolist(),
            "cell_lengths": np.linalg.norm(matrix, axis=1).astype(float).tolist(),
        },
    )

    np.testing.assert_allclose(prepared.cell_matrix, matrix)
    np.testing.assert_allclose(prepared.cell_lengths, np.linalg.norm(matrix, axis=1))


def test_build_mlx_system_matches_artifact_counts():
    from mlx_atomistic.prep.io import synthetic_prepared_system
    from mlx_atomistic.prep.runner import build_mlx_system

    prepared = synthetic_prepared_system()
    system, terms = build_mlx_system(prepared, receptor_mass_scale=1.0)

    assert system.atom_count == prepared.atom_count
    assert system.topology.n_atoms == prepared.atom_count
    assert len(terms) >= 1


def test_tiny_prepared_system_runs_mlx_nvt(tmp_path: Path):
    from mlx_atomistic.io import load_npz_trajectory
    from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system
    from mlx_atomistic.prep.runner import run_mlx

    trajectory_path = tmp_path / "trajectory.npz"
    prepared = synthetic_prepared_system()
    save_prepared_system(prepared, tmp_path)
    result = run_mlx(
        tmp_path,
        out=trajectory_path,
        steps=4,
        sample_interval=2,
        dt=0.0005,
        temperature=0.0,
        receptor_mass_scale=1.0,
    )
    record = load_npz_trajectory(trajectory_path)

    assert np.asarray(result.sampled_positions).shape == (3, 2, 3)
    assert record.sampled_positions.shape == (3, 2, 3)
    assert record.metadata["kind"] == "mlx_atomistic.prep_nvt"


def test_run_mlx_rejects_npt_without_supported_barostat_before_system_build(
    tmp_path: Path,
    monkeypatch,
):
    from mlx_atomistic.prep import runner
    from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system
    from mlx_atomistic.protocols import ProtocolCompatibilityError

    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        protocol_metadata={
            "ensemble": "NPT",
        },
    )
    prepared = replace(prepared, metadata=metadata)
    save_prepared_system(prepared, tmp_path)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("system build started before protocol gate")

    monkeypatch.setattr(runner, "build_mlx_system_from_artifact", fail_if_called)

    with pytest.raises(ProtocolCompatibilityError) as exc_info:
        runner.run_mlx(
            tmp_path,
            out=tmp_path / "trajectory.npz",
            steps=1,
            sample_interval=1,
            minimize_steps=0,
            equilibration_steps=0,
        )

    assert exc_info.value.blockers == ("barostat",)
    assert not (tmp_path / "trajectory.npz").exists()


def test_run_mlx_persists_normalized_nvt_protocol_metadata(tmp_path: Path):
    from mlx_atomistic.io import load_npz_trajectory
    from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system
    from mlx_atomistic.prep.runner import run_mlx

    trajectory_path = tmp_path / "trajectory.npz"
    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        protocol_metadata={
            "ensemble": "nvt",
            "barostat": "none",
        },
    )
    save_prepared_system(replace(prepared, metadata=metadata), tmp_path)
    run_mlx(
        tmp_path,
        out=trajectory_path,
        steps=2,
        sample_interval=1,
        temperature=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        metadata_overrides={"ensemble": "overridden"},
    )
    record = load_npz_trajectory(trajectory_path)

    assert record.metadata["ensemble"] == "NVT"
    assert record.metadata["proof_mode"] == "short_nvt"
    assert record.metadata["barostat"] == "none"
    assert record.metadata["barostat_status"] == "not_required_for_nvt_proof"
    assert record.metadata["unsupported_protocol_blockers"] == []
    readiness = record.metadata["platform_readiness"]
    assert readiness["artifact"]["name"] == "artifact"
    assert readiness["artifact"]["status"] == "proof-level"
    assert readiness["protocol"]["name"] == "protocol"
    assert readiness["protocol"]["status"] == "proof-level"
    assert readiness["protocol"]["blockers"] == []


def test_artifact_readiness_report_blocks_unsupported_terms():
    from mlx_atomistic.artifacts import artifact_readiness_report

    report = artifact_readiness_report(
        {
            "compatibility_report": {
                "supported_terms": [],
                "unsupported_terms": ["barostat"],
            }
        },
        require_production=True,
    )

    assert report.name == "artifact"
    assert report.status == "blocked"
    assert any("barostat" in blocker for blocker in report.blockers)


@pytest.mark.slow
def test_solvated_ligand_receptor_replicas_write_selected_and_all_outputs(tmp_path: Path):
    from mlx_atomistic.io import load_npz_trajectory
    from mlx_atomistic.prep.replicas import run_ligand_receptor_replicas

    out_dir = tmp_path / "replicas"
    summary = run_ligand_receptor_replicas(
        out=out_dir / "trajectory.npz",
        all_replicas_out=out_dir / "all_replicas.npz",
        prepared_out=out_dir,
        replicas=2,
        selected_replica=0,
        steps=4,
        sample_interval=2,
        dt=0.001,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        force=True,
    )
    assert summary.selected_trajectory_path is not None
    record = load_npz_trajectory(summary.selected_trajectory_path)

    assert summary.all_replicas_trajectory_path is not None
    assert summary.all_replicas_trajectory_path.exists()
    assert summary.metadata["source"] == "mlx_atomistic"
    assert summary.metadata["workflow"].endswith("_replicas")
    assert summary.metadata["replicas"] == 2
    assert summary.metadata["gpu_visible_atoms"] == summary.metadata["atoms_per_replica"] * 2
    assert record.sampled_positions.shape[0] == 3
    assert record.sampled_positions.shape[1] == summary.metadata["atoms_per_replica"]
    assert np.isfinite(record.total_energy).all()
    assert float(np.max(record.constraint_max_error)) < 5e-4


@pytest.mark.slow
def test_ligand_receptor_performance_profile_emits_aggregate_rows(tmp_path: Path):
    from mlx_atomistic.prep.replicas import profile_ligand_receptor_performance

    json_out = tmp_path / "profile/performance_profile.json"
    csv_out = tmp_path / "profile/performance_profile.csv"
    rows = profile_ligand_receptor_performance(
        durations_ps=[0.002],
        replica_counts=[1, 2],
        dt=0.001,
        sample_interval=1,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        force=True,
        json_out=json_out,
        csv_out=csv_out,
    )

    assert len(rows) == 2
    assert json_out.exists()
    assert csv_out.exists()
    assert rows[0]["replicas"] == 1
    assert rows[1]["replicas"] == 2
    assert rows[1]["gpu_visible_atoms"] == rows[1]["atoms_per_replica"] * 2
    assert rows[1]["aggregate_steps_per_s"] > 0
    assert rows[1]["force_total_ms"] >= 0
    assert rows[0]["constraint_max_iterations"] == 40


@pytest.mark.slow  # takes 0.1 s warm, but 23 s when MLX has to compile its kernels
def test_ligand_receptor_replicas_rerun_when_constraint_iterations_change(tmp_path: Path):
    from mlx_atomistic.io import load_npz_trajectory
    from mlx_atomistic.prep.replicas import run_ligand_receptor_replicas

    out_dir = tmp_path / "replicas"
    traj_out = out_dir / "trajectory.npz"
    run_ligand_receptor_replicas(
        out=traj_out,
        prepared_out=out_dir,
        replicas=2,
        steps=2,
        sample_interval=1,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        constraint_max_iterations=20,
        force=True,
    )
    summary = run_ligand_receptor_replicas(
        out=traj_out,
        prepared_out=out_dir,
        replicas=2,
        steps=2,
        sample_interval=1,
        water_count=4,
        minimize_steps=0,
        equilibration_steps=0,
        constraint_max_iterations=12,
        force=False,
    )
    assert summary.selected_trajectory_path is not None
    record = load_npz_trajectory(summary.selected_trajectory_path)

    assert summary.generated_trajectory is True
    assert record.metadata["constraint_max_iterations"] == 12


@pytest.mark.slow
def test_notebook_bundle_loader_uses_full_prepared_artifact(tmp_path: Path):
    pytest.importorskip("MDAnalysis")
    from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system
    from mlx_atomistic.prep.notebook import (
        load_prepared_trajectory_bundle,
        make_mdanalysis_universe,
    )
    from mlx_atomistic.prep.runner import run_mlx

    prepared = synthetic_prepared_system()
    save_prepared_system(prepared, tmp_path, write_pdb=True)
    run_mlx(
        tmp_path,
        out=tmp_path / "trajectory.npz",
        steps=2,
        sample_interval=1,
        temperature=0.0,
        receptor_mass_scale=1.0,
    )
    bundle = load_prepared_trajectory_bundle(tmp_path)

    assert bundle.prepared.atom_count == prepared.atom_count
    assert len(bundle.universe.atoms) == prepared.atom_count
    assert bundle.trajectory.sampled_positions.shape[1] == prepared.atom_count
    assert bundle.trajectory.symbols == tuple(prepared.symbols.tolist())

    viewer_universe = make_mdanalysis_universe(
        bundle.view_path,
        bundle.trajectory.sampled_positions,
        dt=0.25,
    )
    assert viewer_universe is not bundle.universe
    assert len(viewer_universe.atoms) == prepared.atom_count
    assert len(viewer_universe.trajectory) == len(bundle.universe.trajectory)


def test_notebook_multimodel_pdb_export_has_ordered_frames():
    from mlx_atomistic.prep.io import synthetic_prepared_system
    from mlx_atomistic.prep.notebook import PreparedTrajectoryRecord, trajectory_to_multimodel_pdb

    prepared = synthetic_prepared_system()
    positions = np.stack(
        [
            prepared.positions,
            prepared.positions + np.asarray([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float32),
        ]
    )
    record = PreparedTrajectoryRecord(
        sampled_positions=positions,
        sampled_steps=np.asarray([0, 10]),
        sampled_time=np.asarray([0.0, 0.005]),
        symbols=tuple(prepared.symbols.tolist()),
        metadata={},
    )

    pdb = trajectory_to_multimodel_pdb(prepared, record)

    assert pdb.count("MODEL") == 2
    assert pdb.index("MODEL        1") < pdb.index("MODEL        2")
    assert pdb.count("ENDMDL") == 2
    assert "CONECT    1    2" in pdb


def test_py3dmol_frame_player_html_has_visible_controls():
    from mlx_atomistic.prep.notebook import py3dmol_frame_player_html

    class FakeView:
        uniqueid = "test123"

        def write_html(self):
            return '<div id="3dmolviewer_test123"></div><script>var viewer_test123 = {};</script>'

    html = py3dmol_frame_player_html(
        FakeView(),
        sampled_steps=np.asarray([0, 10, 20]),
        sampled_time=np.asarray([0.0, 0.005, 0.01]),
    )

    assert 'data-role="play"' in html
    assert 'data-role="slider"' in html
    assert "viewer_test123" in html
    assert ".setFrame(frame)" in html
    assert 'label.textContent = "frame "' in html
    assert "steps.length - 1" in html


def test_4dw1_pocket_preparation_smoke():
    from mlx_atomistic.prep.prepare import prepare_p2x4_atp

    pdb_path = Path("notebooks/archive/atp-pocket-mlx-demo/data/4dw1_atp_bound_p2x4.pdb")
    if not pdb_path.exists():
        pytest.skip("4DW1 notebook data is not present")
    prepared = prepare_p2x4_atp(
        pdb_path=pdb_path,
        cutoff_angstrom=5.0,
        backend="generic_mlx",
    )

    assert prepared.atom_count > int(np.count_nonzero(prepared.ligand_mask))
    assert prepared.bonds.shape[0] > 0
    assert prepared.nonbonded_pairs.shape[1] == 2
    assert not prepared.metadata.compatibility_report["production_force_field"]


def test_4dw1_production_builder_exports_explicit_h_mlx_artifact(tmp_path: Path):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.prepare import prepare_p2x4_atp

    pdb_path = Path("notebooks/archive/atp-pocket-mlx-demo/data/4dw1_atp_bound_p2x4.pdb")
    if not pdb_path.exists():
        pytest.skip("4DW1 notebook data is not present")
    prepared = prepare_p2x4_atp(
        pdb_path=pdb_path,
        cutoff_angstrom=5.0,
        backend="production_mlx",
    )
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    report = prepared.metadata.compatibility_report

    assert artifact.atom_count == prepared.atom_count
    assert report["production_force_field"] is True
    assert report["hydrogens_present"] is True
    assert report["hydrogen_count"] > 0
    assert prepared.bonds.shape[0] > 0
    assert prepared.angles.shape[0] > 0
    assert prepared.dihedrals.shape[0] > 0
    assert prepared.impropers.shape[0] > 0
    assert prepared.constraints.shape[0] > 0
    assert prepared.nonbonded_exception_pairs.shape[0] > 0
    assert prepared.metadata.parameter_source.startswith("mlx_internal_p2x4_atp_pocket")


def test_4dw1_production_builder_runs_short_mlx_nvt(tmp_path: Path):
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.prepare import prepare_p2x4_atp
    from mlx_atomistic.prep.runner import run_mlx

    pdb_path = Path("notebooks/archive/atp-pocket-mlx-demo/data/4dw1_atp_bound_p2x4.pdb")
    if not pdb_path.exists():
        pytest.skip("4DW1 notebook data is not present")
    prepared = prepare_p2x4_atp(
        pdb_path=pdb_path,
        cutoff_angstrom=5.0,
        backend="production_mlx",
    )
    save_prepared_system(prepared, tmp_path)
    result = run_mlx(
        tmp_path,
        steps=4,
        sample_interval=2,
        dt=0.0005,
        temperature=0.0,
        restraint_k=5.0,
        require_production=True,
        minimize_steps=2,
        equilibration_steps=0,
        retain_sampled_frames=True,
    )

    assert np.asarray(result.sampled_positions).shape == (3, prepared.atom_count, 3)
    assert np.isfinite(np.asarray(result.sampled_positions)).all()
    assert np.isfinite(np.asarray(result.total_energy)).all()


def test_t4l_benzene_fixture_exports_complete_internal_smd_artifact(tmp_path: Path):
    from mlx_atomistic.artifacts import MLXCompatibilityError, load_prepared_mlx_artifact
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.t4l_benzene import (
        T4L_BENZENE_PARAMETER_SOURCE,
        prepare_t4l_benzene,
    )

    prepared = prepare_t4l_benzene()
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=False)

    assert artifact.atom_count == prepared.atom_count
    assert prepared.metadata.source["pdb_id"] == "4W52"
    assert prepared.metadata.parameter_source == T4L_BENZENE_PARAMETER_SOURCE
    assert prepared.metadata.compatibility_report["hydrogens_present"] is True
    assert prepared.metadata.compatibility_report["production_force_field"] is False
    assert int(np.count_nonzero(prepared.symbols == "H")) > 0
    assert int(np.count_nonzero(prepared.ligand_mask)) == 12
    assert int(np.count_nonzero(prepared.receptor_mask)) > 0
    assert prepared.constraints.shape[0] > 0
    assert prepared.nonbonded_exception_pairs.shape[0] > 0

    with pytest.raises(MLXCompatibilityError, match="not marked as a production"):
        load_prepared_mlx_artifact(tmp_path, require_production=True)


def test_t4l_benzene_steered_run_writes_cv_trace(tmp_path: Path):
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.runner import run_steered_mlx
    from mlx_atomistic.prep.t4l_benzene import prepare_t4l_benzene

    save_prepared_system(prepare_t4l_benzene(), tmp_path)
    out = tmp_path / "steered_trajectory.npz"
    result = run_steered_mlx(
        tmp_path,
        out=out,
        steps=20,
        sample_interval=5,
        dt=0.001,
        temperature=300.0,
        minimize_steps=2,
        equilibration_steps=2,
        bias_k=200.0,
        target_velocity=0.5,
    )

    with np.load(out, allow_pickle=False) as data:
        assert "sampled_cv" in data.files
        assert "sampled_target" in data.files
        assert "sampled_bias_energy" in data.files
        assert "sampled_work" in data.files
        np.testing.assert_allclose(data["sampled_cv"], np.asarray(result.sampled_cv))
        assert float(data["sampled_target"][-1]) > float(data["sampled_target"][0])
        assert np.isfinite(data["sampled_positions"]).all()


def test_ligand_receptor_motion_notebook_uses_gpcrmd_mlx_main_path():
    notebook_path = Path(
        "notebooks/ligand-receptor-motion/01-ligand-receptor-translational-motion.ipynb"
    )
    cells = json.loads(notebook_path.read_text())["cells"]
    source = "\n".join("".join(cell.get("source", [])) for cell in cells)
    helper_dir = Path("notebooks/ligand-receptor-motion/helpers")
    helper_source = "\n".join(path.read_text() for path in helper_dir.glob("*.py"))
    readme = Path("notebooks/ligand-receptor-motion/README.md").read_text()
    gitignore = Path(".gitignore").read_text()

    assert not Path("notebooks/macromolecule-viz").exists()
    assert Path("notebooks/archive/atp-pocket-mlx-demo").exists()
    assert "generic_mlx" not in source
    assert "mlx_atomistic_demo" not in source
    assert "VISUALIZATION_MOTION_SCALE" not in source
    assert "ATP center-of-mass translation" not in source
    assert "public_md" not in source
    assert "mlx_steered_md" not in source
    assert "ensure_gpcrmd_mlx_bundle" in source
    assert "run_gpcrmd_mlx" in source
    assert "run_gpcrmd_mlx" in readme
    assert "run-ligand-receptor-example" not in readme
    assert "run-steered-mlx" not in readme
    assert "make_ligand_motion_figure" in source
    assert "active ligand pose" in helper_source
    assert "initial ligand pose" in helper_source
    assert "ligand COM path" in helper_source
    assert "analysis_tables" in source
    assert "GPCRMD_MLX_STEPS" in source
    assert "short_range_electrostatics_prototype" not in source
    assert "notebooks/ligand-receptor-motion/data/gpcrmd-mlx/" in gitignore
    assert "notebooks/ligand-receptor-motion/data/cache/" in gitignore


def test_gpcrmd_production_neighbor_manager_uses_auto_backend_policy():
    from mlx_atomistic.core import Cell
    from mlx_atomistic.prep.runner import GPCRMD_NEIGHBOR_SKIN, _production_neighbor_manager
    from mlx_atomistic.topology import Topology

    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        eager_nonbonded_pair_limit=0,
    )
    system = SimpleNamespace(cell=Cell.cubic(5.0))
    term = SimpleNamespace(topology=topology, cutoff=1.6, electrostatics="cutoff")

    manager = _production_neighbor_manager(system, (term,), require_production=True)

    assert manager is not None
    assert manager.backend == "auto"
    assert manager.skin == GPCRMD_NEIGHBOR_SKIN
    assert manager.displacement_check_backend == "mlx_scalar"

    tuned_manager = _production_neighbor_manager(
        system,
        (term,),
        require_production=True,
        neighbor_skin=1.25,
        neighbor_check_interval=4,
    )
    assert tuned_manager is not None
    assert tuned_manager.skin == 1.25
    assert tuned_manager.check_interval == 4
    assert tuned_manager.displacement_check_backend == "mlx_scalar"

    large_system = SimpleNamespace(cell=Cell.cubic(80.0))
    large_topology = Topology.from_sequences(
        n_atoms=4100,
        eager_nonbonded_pair_limit=0,
    )
    large_term = SimpleNamespace(
        topology=large_topology,
        cutoff=1.6,
        electrostatics="cutoff",
    )
    large_manager = _production_neighbor_manager(
        large_system,
        (large_term,),
        require_production=True,
    )
    assert large_manager is not None
    positions = np.random.default_rng(7).uniform(0.0, 80.0, size=(4100, 3)).astype(np.float32)
    neighbors = large_manager.update(positions)
    assert neighbors.backend == "mlx_cell_pairs"
    assert neighbors.fallback_reason is None
    assert large_topology._nonbonded_pairs is None

    eager_topology = Topology.from_sequences(n_atoms=4)
    eager_term = SimpleNamespace(
        topology=eager_topology,
        cutoff=1.6,
        electrostatics="cutoff",
    )
    assert _production_neighbor_manager(system, (eager_term,), require_production=True) is None
    assert _production_neighbor_manager(system, (term,), require_production=False) is None


def test_solvated_ligand_receptor_builder_exports_complete_runtime_artifact(tmp_path: Path):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.solvated_example import (
        ELECTROSTATICS_MODEL,
        SOLVATED_LIGAND_RECEPTOR_PARAMETER_SOURCE,
        prepare_solvated_ligand_receptor_example,
        validate_complete_solvated_ligand_receptor_system,
    )

    prepared = prepare_solvated_ligand_receptor_example(water_count=4)
    validate_complete_solvated_ligand_receptor_system(prepared)
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=False)

    assert artifact.atom_count == prepared.atom_count
    assert prepared.metadata.parameter_source == SOLVATED_LIGAND_RECEPTOR_PARAMETER_SOURCE
    assert prepared.metadata.compatibility_report["electrostatics_model"] == ELECTROSTATICS_MODEL
    assert prepared.metadata.compatibility_report["physical_units"] is True
    assert int(np.count_nonzero(prepared.ligand_mask)) == 12
    assert int(np.count_nonzero(prepared.receptor_mask)) > 0
    assert int(np.count_nonzero(prepared.water_mask)) == 12
    assert int(np.count_nonzero(prepared.ion_mask)) == 2
    assert prepared.cell_lengths.shape == (3,)
    assert prepared.constraints.shape[0] > 0
    assert prepared.nonbonded_exception_pairs.shape[0] > 0


@pytest.mark.slow
def test_run_ligand_receptor_example_writes_mlx_trajectory(tmp_path: Path):
    from mlx_atomistic.io import load_npz_trajectory
    from mlx_atomistic.prep.solvated_example import ensure_solvated_ligand_receptor_example

    status = ensure_solvated_ligand_receptor_example(
        tmp_path / "example",
        steps=10,
        dt=0.001,
        sample_interval=5,
        water_count=4,
        minimize_steps=2,
        equilibration_steps=2,
        force=True,
    )
    record = load_npz_trajectory(status["trajectory_path"])

    assert record.metadata["source"] == "mlx_atomistic"
    assert record.metadata["workflow"] == "mlx_ligand_receptor_solvated_nvt_v1"
    assert record.metadata["electrostatics_model"] == "short_range_electrostatics_prototype"
    assert record.sampled_positions.shape[0] == 3
    assert np.isfinite(record.sampled_positions).all()


@pytest.mark.slow
def test_import_amber_tiny_topology_runs_mlx(tmp_path: Path):
    from mlx_atomistic.artifacts import load_prepared_mlx_artifact
    from mlx_atomistic.prep.io import save_prepared_system
    from mlx_atomistic.prep.runner import run_mlx
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop = tmp_path / "tiny.prmtop"
    coords = tmp_path / "tiny.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       2
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  O1
%FLAG CHARGE
%FORMAT(5E16.8)
  7.28892000E+00 -7.28892000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.59990000E+01
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       2
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
H   O
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
LIG
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1       3       3       2
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00  8.00000000E+00  5.65685425E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00  8.00000000E+00  5.65685425E+00
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       3       1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  1.00000000E+02
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  9.60000000E-01
"""
    )
    coords.write_text(
        """tiny
    2
  0.0000000  0.0000000  0.0000000  0.9600000  0.0000000  0.0000000
"""
    )

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)
    save_prepared_system(prepared, tmp_path / "prepared")
    artifact = load_prepared_mlx_artifact(tmp_path / "prepared", require_production=True)
    result = run_mlx(
        tmp_path / "prepared",
        steps=2,
        sample_interval=1,
        temperature=0.0,
        require_production=True,
        retain_sampled_frames=True,
    )

    assert artifact.atom_count == 2
    np.testing.assert_array_equal(artifact.molecule_ids, [0, 0])
    assert artifact.metadata["compatibility_report"]["hydrogen_count"] == 1
    assert np.asarray(result.sampled_positions).shape == (3, 2, 3)


def test_import_amber_parity_fixture_preserves_phase2_terms():
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop = Path("tests/fixtures/amber/alanine-dipeptide-implicit.prmtop")
    coords = Path("tests/fixtures/amber/alanine-dipeptide-implicit.inpcrd")

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)
    report = prepared.metadata.compatibility_report
    term_counts = report["term_counts"]
    scaling = report["term_details"]["nonbonded_exception"]["amber_14_scaling"]

    assert prepared.atom_count == 22
    assert prepared.bonds.shape == (21, 2)
    assert prepared.angles.shape == (36, 3)
    assert prepared.dihedrals.shape == (48, 4)
    assert prepared.impropers.shape == (4, 4)
    assert prepared.constraints.shape == (12, 2)
    assert prepared.nonbonded_exception_pairs.shape == (98, 2)
    np.testing.assert_array_equal(prepared.molecule_ids, np.zeros(22, dtype=np.int32))
    assert prepared.charges.shape == (22,)
    assert prepared.sigma.shape == (22,)
    assert prepared.epsilon.shape == (22,)
    assert report["unsupported_terms"] == []
    assert report["periodic_box_present"] is False
    assert prepared.metadata.selections["molecule_count"] == 1
    assert report["molecule_count"] == 1
    assert term_counts["amber_14_exceptions"] == 41
    assert term_counts["amber_excluded_pairs"] == 57
    assert scaling["source"] == "standard_amber_fallback"
    assert scaling["electrostatic_scale_values"] == [round(1.0 / 1.2, 10)]
    assert scaling["lj_scale_values"] == [0.5]

    # AMBER stores K in K (x - x0)^2 and kcal/mol. The runtime uses k / 2 (x - x0)^2 and
    # kJ/mol, so k = 2 * 4.184 K. The ff96 values of K are 570, 340 and 434 for bonds and
    # 50 and 30 for angles.
    names = prepared.atom_names.tolist()
    bonds = {
        tuple(sorted((names[i], names[j]))): (float(k), float(length))
        for (i, j), k, length in zip(
            prepared.bonds, prepared.bond_k, prepared.bond_length, strict=True
        )
    }
    assert bonds["C", "O"] == pytest.approx((4769.76, 1.229), rel=1.0e-6)
    assert bonds["CA", "HA"] == pytest.approx((2845.12, 1.09), rel=1.0e-6)
    assert bonds["H", "N"] == pytest.approx((3631.712, 1.01), rel=1.0e-6)
    angles = {
        (names[i], names[j], names[k]): (float(strength), float(theta))
        for (i, j, k), strength, theta in zip(
            prepared.angles, prepared.angle_k, prepared.angle_theta, strict=True
        )
    }
    assert angles["HA", "CA", "CB"] == pytest.approx((418.4, 1.911136), rel=1.0e-6)
    assert angles["C", "N", "H"] == pytest.approx((251.04, 2.094396), rel=1.0e-6)
    # Torsions have no factor of one half. The barriers are 2.0 and 2.5 kcal/mol.
    torsions = {
        (tuple(names[atom] for atom in atoms), float(periodicity)): (float(k), float(phase))
        for atoms, k, periodicity, phase in zip(
            prepared.dihedrals,
            prepared.dihedral_k,
            prepared.dihedral_periodicity,
            prepared.dihedral_phase,
            strict=True,
        )
    }
    amide = ("O", "C", "N", "H")
    assert torsions[amide, 1.0] == pytest.approx((8.368, 0.0), rel=1.0e-6, abs=1.0e-6)
    assert torsions[amide, 2.0] == pytest.approx((10.46, 3.141594), rel=1.0e-6)


def test_import_amber_uses_topology_scee_scnb_for_14_exceptions(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop = tmp_path / "scaled.prmtop"
    coords = tmp_path / "scaled.inpcrd"
    charge_scale = 18.2223
    charge_line = "".join(
        f"{charge * charge_scale:16.8E}" for charge in (0.25, -0.10, 0.20, -0.40)
    )
    prmtop.write_text(
        f"""%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       4       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  C1  C2  H2
%FLAG CHARGE
%FORMAT(5E16.8)
{charge_line}
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.20110000E+01  1.20110000E+01  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1       1       1
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
H   C   C   H
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
LIG
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG NUMBER_EXCLUDED_ATOMS
%FORMAT(10I8)
       3       2       1       0
%FLAG EXCLUDED_ATOMS_LIST
%FORMAT(10I8)
       2       3       4       3       4       4
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       3       1       6       9       1
%FLAG BONDS_WITHOUT_HYDROGEN
%FORMAT(10I8)
       3       6       1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  1.00000000E+02
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  1.00000000E+00
%FLAG ANGLES_INC_HYDROGEN
%FORMAT(10I8)
       0       3       6       1       3       6       9       1
%FLAG ANGLE_FORCE_CONSTANT
%FORMAT(5E16.8)
  5.00000000E+01
%FLAG ANGLE_EQUIL_VALUE
%FORMAT(5E16.8)
  1.91000000E+00
%FLAG DIHEDRALS_INC_HYDROGEN
%FORMAT(10I8)
       3       6       0       9       1
%FLAG DIHEDRAL_FORCE_CONSTANT
%FORMAT(5E16.8)
  2.00000000E-01
%FLAG DIHEDRAL_PERIODICITY
%FORMAT(5E16.8)
  3.00000000E+00
%FLAG DIHEDRAL_PHASE
%FORMAT(5E16.8)
  0.00000000E+00
%FLAG SCEE_SCALE_FACTOR
%FORMAT(5E16.8)
  1.60000000E+00
%FLAG SCNB_SCALE_FACTOR
%FORMAT(5E16.8)
  4.00000000E+00
"""
    )
    coords.write_text(
        """scaled
    4
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
  2.0000000  0.0000000  0.0000000  3.0000000  0.0000000  0.0000000
"""
    )

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)
    assert prepared.dihedrals.tolist() == [[1, 2, 0, 3]]
    pairs = [tuple(pair) for pair in prepared.nonbonded_exception_pairs.tolist()]
    pair_index = pairs.index((1, 3))
    scaling = prepared.metadata.compatibility_report["term_details"]["nonbonded_exception"][
        "amber_14_scaling"
    ]

    assert scaling["source"] == "topology_scee_scnb"
    assert scaling["electrostatic_scale_values"] == [0.625]
    assert scaling["lj_scale_values"] == [0.25]
    assert prepared.nonbonded_exception_charge_product[pair_index] == pytest.approx(
        -0.10 * -0.40 / 1.6
    )
    assert prepared.nonbonded_exception_sigma[pair_index] == pytest.approx(1.0)
    assert prepared.nonbonded_exception_epsilon[pair_index] == pytest.approx(4.184 / 4.0)


def test_import_amber_periodic_restart_box_metadata(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop = tmp_path / "tiny.prmtop"
    coords = tmp_path / "tiny.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       2       0       0       0       0       0       0       0       0
       0       0       0       0       0       0       0       0       0       0
       0       0       0       0       0       0       0       1       0       0
       0
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  O1
%FLAG CHARGE
%FORMAT(5E16.8)
  7.28892000E+00 -7.28892000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.59990000E+01
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       2
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
H   O
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
LIG
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1       3       3       2
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00  8.00000000E+00  5.65685425E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00  8.00000000E+00  5.65685425E+00
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       3       1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  1.00000000E+02
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  9.60000000E-01
"""
    )
    coords.write_text(
        """tiny periodic
    2
  0.0000000  0.0000000  0.0000000  0.9600000  0.0000000  0.0000000
 12.0000000 13.0000000 14.0000000 90.0000000 90.0000000 90.0000000
"""
    )

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)

    assert prepared.metadata.compatibility_report["periodic_box_present"] is True
    np.testing.assert_allclose(prepared.cell_lengths, [12.0, 13.0, 14.0])
    np.testing.assert_allclose(prepared.cell_matrix, np.diag([12.0, 13.0, 14.0]), atol=1e-6)


def test_import_amber_periodic_topology_requires_box_metadata(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "periodic-missing-box.prmtop"
    coords = tmp_path / "periodic-missing-box.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       2       0       0       0       0       0       0       0       0
       0       0       0       0       0       0       0       0       0       0
       0       0       0       0       0       0       0       1       0       0
       0
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  O1
%FLAG CHARGE
%FORMAT(5E16.8)
  7.28892000E+00 -7.28892000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.59990000E+01
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       2
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
H   O
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1       3       3       2
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00  8.00000000E+00  5.65685425E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00  8.00000000E+00  5.65685425E+00
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       3       1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  1.00000000E+02
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  9.60000000E-01
"""
    )
    coords.write_text(
        """periodic missing box
    2
  0.0000000  0.0000000  0.0000000  0.9600000  0.0000000  0.0000000
"""
    )

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_invalid_periodic_box"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_nonperiodic_velocity_only_restart_is_not_box(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import (
        AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS,
        import_amber_prmtop,
    )

    prmtop = tmp_path / "tiny.prmtop"
    coords = tmp_path / "tiny.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       2
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  O1
%FLAG CHARGE
%FORMAT(5E16.8)
  7.28892000E+00 -7.28892000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.59990000E+01
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       2
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
H   O
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
LIG
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1       3       3       2
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00  8.00000000E+00  5.65685425E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00  8.00000000E+00  5.65685425E+00
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       3       1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  1.00000000E+02
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  9.60000000E-01
"""
    )
    coords.write_text(
        """tiny velocity
    2
  0.0000000  0.0000000  0.0000000  0.9600000  0.0000000  0.0000000
  0.1000000  0.2000000  0.3000000  0.4000000  0.5000000  0.6000000
"""
    )

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)

    np.testing.assert_allclose(
        prepared.velocities,
        np.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float64)
        * AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS,
        rtol=1e-6,
    )
    assert prepared.cell_lengths.size == 0
    assert prepared.cell_matrix.size == 0
    assert prepared.metadata.compatibility_report["periodic_box_present"] is False


def test_import_amber_fails_closed_for_unsupported_record(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "unsupported.prmtop"
    coords = tmp_path / "unsupported.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_CCOEF
%FORMAT(5E16.8)
  1.00000000E+00
"""
    )
    coords.write_text(
        """unsupported
    2
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_12_6_4_lj"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def _write_malformed_amber_prmtop(
    path: Path,
    *,
    ntypes: int = 1,
    atom_type_indices: tuple[int, ...] = (1, 1, 1),
    amber_atom_types: tuple[str, ...] | None = None,
    charges: tuple[float, ...] | None = None,
    masses: tuple[float, ...] | None = None,
    residue_labels: tuple[str, ...] | None = None,
    residue_pointers: tuple[int, ...] | None = None,
    nonbonded_indices: tuple[int, ...] = (1,),
    lj_acoef: tuple[float, ...] = (4.0,),
    lj_bcoef: tuple[float, ...] = (4.0,),
    bond_record: tuple[int, int, int] | None = None,
    bond_force_constants: tuple[float, ...] = (100.0,),
    bond_lengths: tuple[float, ...] = (1.0,),
    angle_record: tuple[int, int, int, int] | None = None,
    angle_force_constants: tuple[float, ...] = (50.0,),
    angle_theta: tuple[float, ...] = (1.91,),
    dihedral_record: tuple[int, int, int, int, int] | None = None,
    dihedral_force_constants: tuple[float, ...] = (0.2,),
    dihedral_periodicity: tuple[float, ...] = (3.0,),
    dihedral_phase: tuple[float, ...] = (0.0,),
    scee_scale_factors: tuple[float, ...] | None = None,
    scnb_scale_factors: tuple[float, ...] | None = None,
    exclusion_counts: tuple[int, ...] | None = None,
    exclusion_values: tuple[int, ...] = (),
) -> None:
    atom_count = len(atom_type_indices)
    atom_names = "".join(f"H{index + 1:<3}" for index in range(atom_count))
    charge_values = (0.0,) * atom_count if charges is None else charges
    mass_values = (1.008,) * atom_count if masses is None else masses
    charge_text = "".join(f"{value:16.8E}" for value in charge_values)
    mass_text = "".join(f"{value:16.8E}" for value in mass_values)
    type_indices = "".join(f"{index:8d}" for index in atom_type_indices)
    sections = [
        "%VERSION  VERSION_STAMP = V0001.000",
        "%FLAG POINTERS",
        "%FORMAT(10I8)",
        f"{atom_count:8d}{ntypes:8d}",
        "%FLAG ATOM_NAME",
        "%FORMAT(20a4)",
        atom_names,
        "%FLAG CHARGE",
        "%FORMAT(5E16.8)",
        charge_text,
        "%FLAG MASS",
        "%FORMAT(5E16.8)",
        mass_text,
        "%FLAG ATOM_TYPE_INDEX",
        "%FORMAT(10I8)",
        type_indices,
        "%FLAG NONBONDED_PARM_INDEX",
        "%FORMAT(10I8)",
        "".join(f"{value:8d}" for value in nonbonded_indices),
        "%FLAG LENNARD_JONES_ACOEF",
        "%FORMAT(5E16.8)",
        "".join(f"{value:16.8E}" for value in lj_acoef),
        "%FLAG LENNARD_JONES_BCOEF",
        "%FORMAT(5E16.8)",
        "".join(f"{value:16.8E}" for value in lj_bcoef),
        "%FLAG BOND_FORCE_CONSTANT",
        "%FORMAT(5E16.8)",
        "".join(f"{value:16.8E}" for value in bond_force_constants),
        "%FLAG BOND_EQUIL_VALUE",
        "%FORMAT(5E16.8)",
        "".join(f"{value:16.8E}" for value in bond_lengths),
        "%FLAG ANGLE_FORCE_CONSTANT",
        "%FORMAT(5E16.8)",
        "".join(f"{value:16.8E}" for value in angle_force_constants),
        "%FLAG ANGLE_EQUIL_VALUE",
        "%FORMAT(5E16.8)",
        "".join(f"{value:16.8E}" for value in angle_theta),
    ]
    if amber_atom_types is not None:
        sections.extend(
            [
                "%FLAG AMBER_ATOM_TYPE",
                "%FORMAT(20a4)",
                "".join(f"{atom_type:<4}" for atom_type in amber_atom_types),
            ]
        )
    if residue_labels is not None:
        sections.extend(
            [
                "%FLAG RESIDUE_LABEL",
                "%FORMAT(20a4)",
                "".join(f"{label:<4}" for label in residue_labels),
            ]
        )
    if residue_pointers is not None:
        sections.extend(
            [
                "%FLAG RESIDUE_POINTER",
                "%FORMAT(10I8)",
                "".join(f"{pointer:8d}" for pointer in residue_pointers),
            ]
        )
    if bond_record is not None:
        sections.extend(
            [
                "%FLAG BONDS_INC_HYDROGEN",
                "%FORMAT(10I8)",
                "".join(f"{value:8d}" for value in bond_record),
            ]
        )
    if angle_record is not None:
        sections.extend(
            [
                "%FLAG ANGLES_INC_HYDROGEN",
                "%FORMAT(10I8)",
                "".join(f"{value:8d}" for value in angle_record),
            ]
        )
    if dihedral_record is not None:
        sections.extend(
            [
                "%FLAG DIHEDRALS_INC_HYDROGEN",
                "%FORMAT(10I8)",
                "".join(f"{value:8d}" for value in dihedral_record),
                "%FLAG DIHEDRAL_FORCE_CONSTANT",
                "%FORMAT(5E16.8)",
                "".join(f"{value:16.8E}" for value in dihedral_force_constants),
                "%FLAG DIHEDRAL_PERIODICITY",
                "%FORMAT(5E16.8)",
                "".join(f"{value:16.8E}" for value in dihedral_periodicity),
                "%FLAG DIHEDRAL_PHASE",
                "%FORMAT(5E16.8)",
                "".join(f"{value:16.8E}" for value in dihedral_phase),
            ]
        )
    if scee_scale_factors is not None:
        sections.extend(
            [
                "%FLAG SCEE_SCALE_FACTOR",
                "%FORMAT(5E16.8)",
                "".join(f"{value:16.8E}" for value in scee_scale_factors),
            ]
        )
    if scnb_scale_factors is not None:
        sections.extend(
            [
                "%FLAG SCNB_SCALE_FACTOR",
                "%FORMAT(5E16.8)",
                "".join(f"{value:16.8E}" for value in scnb_scale_factors),
            ]
        )
    if exclusion_counts is not None:
        sections.extend(
            [
                "%FLAG NUMBER_EXCLUDED_ATOMS",
                "%FORMAT(10I8)",
                "".join(f"{value:8d}" for value in exclusion_counts),
                "%FLAG EXCLUDED_ATOMS_LIST",
                "%FORMAT(10I8)",
                "".join(f"{value:8d}" for value in exclusion_values),
            ]
        )
    path.write_text("\n".join(sections) + "\n")


def _write_malformed_amber_coords(path: Path, *, atom_count: int) -> None:
    values = [
        coordinate
        for atom_index in range(atom_count)
        for coordinate in (float(atom_index), 0.0, 0.0)
    ]
    path.write_text(
        "malformed\n"
        f"{atom_count:5d}\n"
        + "".join(f"{value:12.7f}" for value in values)
        + "\n"
    )


def test_import_amber_parses_adjacent_fixed_width_numeric_fields(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop = tmp_path / "fixed-width.prmtop"
    coords = tmp_path / "fixed-width.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(2I1)
21
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(2E14.8)
0.00000000E+000.00000000E+00
%FLAG MASS
%FORMAT(2E14.8)
1.00800000E+001.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(2I1)
11
%FLAG NONBONDED_PARM_INDEX
%FORMAT(1I1)
1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(1E14.8)
4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(1E14.8)
4.00000000E+00
"""
    )
    _write_malformed_amber_coords(coords, atom_count=2)

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)

    assert prepared.atom_count == 2
    np.testing.assert_allclose(prepared.masses, [1.008, 1.008])


@pytest.mark.parametrize(
    "residue_pointers",
    [(1, 1), (1, 4)],
    ids=["nonmonotonic", "out_of_bounds"],
)
def test_import_amber_fails_closed_for_malformed_residue_pointers(
    tmp_path: Path,
    residue_pointers: tuple[int, ...],
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-residues.prmtop"
    coords = tmp_path / "bad-residues.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        residue_labels=("R1", "R2"),
        residue_pointers=residue_pointers,
    )
    _write_malformed_amber_coords(coords, atom_count=3)

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_malformed_residues"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_fails_closed_for_nonfinite_derived_lj_values(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-derived-lj.prmtop"
    coords = tmp_path / "bad-derived-lj.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1),
        lj_acoef=(1.0e-20,),
        lj_bcoef=(1.0e20,),
    )
    _write_malformed_amber_coords(coords, atom_count=2)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_lj_parameters",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize(
    ("restart_values", "atom_count"),
    [
        ((float("nan"), 0.0, 0.0, 1.0, 0.0, 0.0), 2),
        ((0.0, 0.0, 0.0, 0.1, float("inf"), 0.3), 1),
    ],
    ids=["nonfinite_position", "nonfinite_velocity"],
)
def test_import_amber_fails_closed_for_nonfinite_restart_values(
    tmp_path: Path,
    restart_values: tuple[float, ...],
    atom_count: int,
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-restart-values.prmtop"
    coords = tmp_path / "bad-restart-values.inpcrd"
    _write_malformed_amber_prmtop(prmtop, atom_type_indices=(1,) * atom_count)
    coords.write_text(
        "bad restart values\n"
        f"{atom_count:5d}\n"
        + "".join(f"{value:12.7f}" for value in restart_values)
        + "\n"
    )

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_malformed_topology"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_fails_closed_for_amber_atom_type_length_mismatch(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-atom-types.prmtop"
    coords = tmp_path / "bad-atom-types.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1),
        amber_atom_types=("H",),
    )
    _write_malformed_amber_coords(coords, atom_count=2)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_atom_arrays",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize(
    ("charges", "masses"),
    [
        ((float("nan"), 0.0), None),
        (None, (0.0, 1.008)),
    ],
    ids=["nan_charge", "nonpositive_mass"],
)
def test_import_amber_fails_closed_for_invalid_per_atom_numeric_arrays(
    tmp_path: Path,
    charges: tuple[float, ...] | None,
    masses: tuple[float, ...] | None,
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-atom-numeric.prmtop"
    coords = tmp_path / "bad-atom-numeric.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1),
        charges=charges,
        masses=masses,
    )
    _write_malformed_amber_coords(coords, atom_count=2)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_atom_arrays",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_wraps_malformed_prmtop_numeric_token(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-token.prmtop"
    coords = tmp_path / "bad-token.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       X
"""
    )
    _write_malformed_amber_coords(coords, atom_count=2)

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_malformed_topology"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize(
    ("kwargs", "match", "atom_count"),
    [
        (
            {
                "atom_type_indices": (1, 1),
                "bond_record": (0, 3, 1),
                "bond_force_constants": (float("nan"),),
            },
            "unsupported_terms:amber_malformed_bond_parameters",
            2,
        ),
        (
            {
                "angle_record": (0, 3, 6, 1),
                "angle_theta": (float("inf"),),
            },
            "unsupported_terms:amber_malformed_angle_parameters",
            3,
        ),
        (
            {
                "atom_type_indices": (1, 1, 1, 1),
                "dihedral_record": (0, 3, 6, 9, 1),
                "dihedral_phase": (float("nan"),),
            },
            "unsupported_terms:amber_malformed_dihedral_parameters",
            4,
        ),
    ],
    ids=["bond", "angle", "dihedral"],
)
def test_import_amber_fails_closed_for_nonfinite_bonded_parameter_arrays(
    tmp_path: Path,
    kwargs: dict[str, object],
    match: str,
    atom_count: int,
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-bonded-parameters.prmtop"
    coords = tmp_path / "bad-bonded-parameters.inpcrd"
    _write_malformed_amber_prmtop(prmtop, **kwargs)
    _write_malformed_amber_coords(coords, atom_count=atom_count)

    with pytest.raises(TopologyImportError, match=match):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize(
    ("scee_scale_factors", "scnb_scale_factors"),
    [
        ((-1.0,), (2.0,)),
        ((1.2,), (-2.0,)),
    ],
    ids=["negative_scee", "negative_scnb"],
)
def test_import_amber_fails_closed_for_negative_14_scale_denominators(
    tmp_path: Path,
    scee_scale_factors: tuple[float, ...],
    scnb_scale_factors: tuple[float, ...],
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-14-scale.prmtop"
    coords = tmp_path / "bad-14-scale.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1, 1, 1),
        dihedral_record=(0, 3, 6, 9, 1),
        scee_scale_factors=scee_scale_factors,
        scnb_scale_factors=scnb_scale_factors,
    )
    _write_malformed_amber_coords(coords, atom_count=4)

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_invalid_14_scaling"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize(
    ("bond_parameter_index", "match"),
    [
        (0, "unsupported_terms:amber_malformed_bond_parameters"),
        (2, "unsupported_terms:amber_malformed_bond_parameters"),
    ],
    ids=["zero", "out_of_range"],
)
def test_import_amber_fails_closed_for_malformed_bond_parameter_indices(
    tmp_path: Path,
    bond_parameter_index: int,
    match: str,
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-bond-parameter.prmtop"
    coords = tmp_path / "bad-bond-parameter.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1),
        bond_record=(0, 3, bond_parameter_index),
    )
    _write_malformed_amber_coords(coords, atom_count=2)

    with pytest.raises(TopologyImportError, match=match):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_fails_closed_for_malformed_bond_record_width(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-bond-width.prmtop"
    coords = tmp_path / "bad-bond-width.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1),
        bond_record=(0, 3),
    )
    _write_malformed_amber_coords(coords, atom_count=2)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_bond_parameters",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_fails_closed_for_invalid_bond_atom_index(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-bond-atom.prmtop"
    coords = tmp_path / "bad-bond-atom.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1),
        bond_record=(0, 6, 1),
    )
    _write_malformed_amber_coords(coords, atom_count=2)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_bond_parameters",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize(
    ("angle_parameter_index", "match"),
    [
        (0, "unsupported_terms:amber_malformed_angle_parameters"),
        (2, "unsupported_terms:amber_malformed_angle_parameters"),
    ],
    ids=["zero", "out_of_range"],
)
def test_import_amber_fails_closed_for_malformed_angle_parameter_indices(
    tmp_path: Path,
    angle_parameter_index: int,
    match: str,
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-angle-parameter.prmtop"
    coords = tmp_path / "bad-angle-parameter.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        angle_record=(0, 3, 6, angle_parameter_index),
    )
    _write_malformed_amber_coords(coords, atom_count=3)

    with pytest.raises(TopologyImportError, match=match):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_fails_closed_for_malformed_angle_record_width(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-angle-width.prmtop"
    coords = tmp_path / "bad-angle-width.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        angle_record=(0, 3, 6),
    )
    _write_malformed_amber_coords(coords, atom_count=3)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_angle_parameters",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize(
    ("dihedral_periodicity", "dihedral_phase"),
    [
        ((), (0.0,)),
        ((3.0,), ()),
    ],
    ids=["short_periodicity", "short_phase"],
)
def test_import_amber_fails_closed_for_short_dihedral_parameter_arrays(
    tmp_path: Path,
    dihedral_periodicity: tuple[float, ...],
    dihedral_phase: tuple[float, ...],
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-dihedral-parameter.prmtop"
    coords = tmp_path / "bad-dihedral-parameter.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1, 1, 1),
        dihedral_record=(0, 3, 6, 9, 1),
        dihedral_periodicity=dihedral_periodicity,
        dihedral_phase=dihedral_phase,
    )
    _write_malformed_amber_coords(coords, atom_count=4)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_dihedral_parameters",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_fails_closed_for_malformed_dihedral_record_width(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-dihedral-width.prmtop"
    coords = tmp_path / "bad-dihedral-width.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        atom_type_indices=(1, 1, 1, 1),
        dihedral_record=(0, 3, 6, 9),
    )
    _write_malformed_amber_coords(coords, atom_count=4)

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_dihedral_parameters",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize("atom_type_index", [0, 2], ids=["zero", "out_of_range"])
def test_import_amber_fails_closed_for_malformed_atom_type_indices(
    tmp_path: Path,
    atom_type_index: int,
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-atom-type.prmtop"
    coords = tmp_path / "bad-atom-type.inpcrd"
    _write_malformed_amber_prmtop(prmtop, atom_type_indices=(atom_type_index, 1))
    _write_malformed_amber_coords(coords, atom_count=2)

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_malformed_atom_types"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


@pytest.mark.parametrize(
    ("ntypes", "atom_type_indices", "nonbonded_indices", "lj_acoef", "lj_bcoef"),
    [
        (2, (1, 2), (1, 2, 2), (4.0, 4.0), (4.0, 4.0)),
        (1, (1, 1), (1, 1), (4.0,), (4.0,)),
        (1, (1, 1), (2,), (4.0,), (4.0,)),
        (1, (1, 1), (1,), (float("nan"),), (4.0,)),
    ],
    ids=[
        "short_nonbonded_table",
        "extra_nonbonded_table_entry",
        "coefficient_reference_out_of_range",
        "nonfinite_coefficient",
    ],
)
def test_import_amber_fails_closed_for_malformed_lj_tables(
    tmp_path: Path,
    ntypes: int,
    atom_type_indices: tuple[int, ...],
    nonbonded_indices: tuple[int, ...],
    lj_acoef: tuple[float, ...],
    lj_bcoef: tuple[float, ...],
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-lj.prmtop"
    coords = tmp_path / "bad-lj.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        ntypes=ntypes,
        atom_type_indices=atom_type_indices,
        nonbonded_indices=nonbonded_indices,
        lj_acoef=lj_acoef,
        lj_bcoef=lj_bcoef,
    )
    _write_malformed_amber_coords(coords, atom_count=len(atom_type_indices))

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:amber_malformed_lj_parameters",
    ):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_explicit_empty_exclusions_do_not_fallback_to_bonds_or_angles(
    tmp_path: Path,
):
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop = tmp_path / "explicit-empty-exclusions.prmtop"
    coords = tmp_path / "explicit-empty-exclusions.inpcrd"
    _write_malformed_amber_prmtop(
        prmtop,
        bond_record=(0, 3, 1),
        angle_record=(0, 3, 6, 1),
        exclusion_counts=(1, 0, 0),
        exclusion_values=(0,),
    )
    _write_malformed_amber_coords(coords, atom_count=3)

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)

    assert prepared.bonds.tolist() == [[0, 1]]
    assert prepared.angles.tolist() == [[0, 1, 2]]
    assert prepared.nonbonded_exception_pairs.shape == (0, 2)


@pytest.mark.parametrize("excluded_atom", [3, 1, -1], ids=["out_of_range", "self", "negative"])
def test_import_amber_fails_closed_for_malformed_exclusion_atom_ids(
    tmp_path: Path,
    excluded_atom: int,
):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "bad-exclusions.prmtop"
    coords = tmp_path / "bad-exclusions.inpcrd"
    prmtop.write_text(
        f"""%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG NUMBER_EXCLUDED_ATOMS
%FORMAT(10I8)
       1       0
%FLAG EXCLUDED_ATOMS_LIST
%FORMAT(10I8)
{excluded_atom:8d}
"""
    )
    coords.write_text(
        """bad exclusions
    2
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_malformed_exclusions"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_fails_closed_for_negative_exclusion_count(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "negative-exclusion-count.prmtop"
    coords = tmp_path / "negative-exclusion-count.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG NUMBER_EXCLUDED_ATOMS
%FORMAT(10I8)
      -1       0
"""
    )
    coords.write_text(
        """bad exclusion count
    2
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    with pytest.raises(TopologyImportError, match="unsupported_terms:amber_malformed_exclusions"):
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_amber_preserves_zero_exclusion_sentinel(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import import_amber_prmtop

    prmtop = tmp_path / "zero-exclusion.prmtop"
    coords = tmp_path / "zero-exclusion.inpcrd"
    prmtop.write_text(
        """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       2       1
%FLAG ATOM_NAME
%FORMAT(20a4)
H1  H2
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  0.00000000E+00
%FLAG MASS
%FORMAT(5E16.8)
  1.00800000E+00  1.00800000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00
%FLAG NUMBER_EXCLUDED_ATOMS
%FORMAT(10I8)
       1       0
%FLAG EXCLUDED_ATOMS_LIST
%FORMAT(10I8)
       0
"""
    )
    coords.write_text(
        """zero exclusion
    2
  0.0000000  0.0000000  0.0000000  1.0000000  0.0000000  0.0000000
"""
    )

    prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)

    assert prepared.atom_count == 2
    assert prepared.nonbonded_exception_pairs.shape == (0, 2)


def test_charmm_psf_mass_prelude_is_derived_from_psf_atom_masses(tmp_path: Path):
    from mlx_atomistic.prep.topology_import import build_charmm_psf_mass_prelude

    psf = tmp_path / "tiny.psf"
    prm = tmp_path / "tiny.prm"
    psf.write_text(
        "PSF EXT\n\n"
        "       2 !NATOM\n"
        "       1 SYS      1        LIG      C1       CT3     -0.270000       12.0110           0\n"
        "       2 SYS      1        LIG      H1       HA3      0.090000        1.0080           0\n"
    )
    prm.write_text("MASS     1 HA3        1.00800\n")

    prelude = build_charmm_psf_mass_prelude(psf_path=psf, params=[prm])

    assert prelude is not None
    assert prelude.source_path == str(psf)
    assert prelude.missing_atom_types == ("CT3",)
    assert "MASS" in prelude.text
    assert "CT3" in prelude.text
    assert "12.01100" in prelude.text


def test_import_charmm_psf_native_fixture_maps_supported_terms(tmp_path: Path):
    from mlx_atomistic.prep import import_charmm_psf
    from mlx_atomistic.prep.io import load_prepared_system, save_prepared_system

    fixture_root = Path("tests/fixtures/charmm")
    prepared = import_charmm_psf(
        psf_path=fixture_root / "native-mini.psf",
        params=[fixture_root / "native-mini.prm"],
        coords_path=fixture_root / "native-mini.pdb",
    )
    report = prepared.metadata.compatibility_report

    assert prepared.metadata.source["parser"] == "native_charmm_psf"
    assert prepared.metadata.parameter_source == "charmm_psf_parameters_native"
    assert prepared.atom_count == 8
    assert prepared.bonds.shape == (7, 2)
    assert prepared.angles.shape == (3, 3)
    assert prepared.dihedrals.tolist() == [[1, 0, 2, 4]]
    assert prepared.urey_bradley_terms.tolist() == [[0, 2, 4]]
    # CHARMM stores K in K (x - x0)^2 and kcal/mol, and angles in degrees. The runtime
    # uses k = 2 * 4.184 K and radians. The parameter file has NH1-CT1 337.0 1.450 and
    # CT1-HB1 309.0 1.111.
    bonds = {
        tuple(pair): (float(k), float(length))
        for pair, k, length in zip(
            prepared.bonds.tolist(), prepared.bond_k, prepared.bond_length, strict=True
        )
    }
    assert bonds[0, 2] == pytest.approx((2820.016, 1.45), rel=1.0e-6)
    assert bonds[2, 3] == pytest.approx((2585.712, 1.111), rel=1.0e-6)
    angles = {
        tuple(atoms): (float(k), float(theta))
        for atoms, k, theta in zip(
            prepared.angles.tolist(), prepared.angle_k, prepared.angle_theta, strict=True
        )
    }
    # 50.0 110.0, 45.0 109.5 and 35.0 109.5.
    assert angles[0, 2, 4] == pytest.approx((418.4, 1.9198622), rel=1.0e-6)
    assert angles[0, 2, 6] == pytest.approx((376.56, 1.9111355), rel=1.0e-6)
    assert angles[2, 6, 7] == pytest.approx((292.88, 1.9111355), rel=1.0e-6)
    # 5.0 2.300 for the Urey-Bradley term and 0.200 3 180.0 for the torsion.
    assert prepared.urey_bradley_k.tolist() == pytest.approx([41.84], rel=1.0e-6)
    assert prepared.urey_bradley_distance.tolist() == pytest.approx([2.3], rel=1.0e-6)
    assert prepared.dihedral_k.tolist() == pytest.approx([0.8368], rel=1.0e-6)
    assert prepared.dihedral_periodicity.tolist() == [3.0]
    assert prepared.dihedral_phase.tolist() == pytest.approx([3.1415927], rel=1.0e-6)
    assert prepared.charmm_cmap_terms.tolist() == [[0, 1, 2, 4, 1, 2, 4, 5]]
    assert prepared.charmm_cmap_grid_indices.tolist() == [0]
    assert prepared.charmm_cmap_grids.shape == (1, 4, 4)
    np.testing.assert_allclose(
        prepared.charmm_cmap_grids[0],
        np.asarray(
            [
                [1.0, 1.1, 0.8, 0.9],
                [1.4, 1.5, 1.2, 1.3],
                [0.2, 0.3, 0.0, 0.1],
                [0.6, 0.7, 0.4, 0.5],
            ],
            dtype=np.float32,
        )
        * 4.184,
        rtol=1.0e-6,
    )
    assert prepared.nbfix_type_pairs.tolist() == [["NH1", "O"]]
    assert prepared.nonbonded_exception_pairs.shape == (25, 2)
    np.testing.assert_allclose(
        _nonbonded_exception_parameters(prepared, (0, 1)),
        [0.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        _nonbonded_exception_parameters(prepared, (1, 4)),
        [
            0.3 * 0.5,
            (0.2245 + 2.0) * 2 ** (-1.0 / 6.0),
            np.sqrt(0.03 * 0.12) * 4.184,
        ],
        rtol=1.0e-6,
    )
    np.testing.assert_allclose(prepared.cell_lengths, [24.0, 25.0, 26.0])
    np.testing.assert_allclose(prepared.charges.sum(), 0.0, atol=1e-6)
    assert "harmonic_bond" in report["supported_terms"]
    assert "harmonic_angle" in report["supported_terms"]
    assert "periodic_dihedral" in report["supported_terms"]
    assert "urey_bradley" in report["supported_terms"]
    assert "charmm_cmap_terms" in report["supported_terms"]
    assert "nbfix_pair_overrides" in report["supported_terms"]
    assert report["term_counts"]["charmm_cmap_terms"] == 1
    assert report["term_counts"]["urey_bradley_terms"] == 1
    assert report["term_counts"]["nbfix_pair_overrides"] == 1
    assert report["term_counts"]["nonbonded_exclusions"] == 16
    assert report["term_counts"]["charmm_14_exceptions"] == 9
    assert report["term_details"]["nonbonded_exception"] == {
        "source": "CHARMM NBXMOD bond-connectivity exclusions and 1-4 pairs",
        "excluded_pair_count": 16,
        "one_four_pair_count": 9,
        "total_exception_count": 25,
        "nbxmod": 5,
        "e14fac": 1.0,
        "electrostatic_14_scale": 1.0,
        "lj_14_source": "per-type 1-4 parameters with NBFIX 1-4 overrides",
    }
    assert report["unsupported_terms"] == []
    assert report["molecule_count"] == 1
    assert prepared.metadata.selections["molecule_count"] == 1
    assert prepared.molecule_ids.tolist() == [0] * 8

    save_prepared_system(prepared, tmp_path)
    reloaded = load_prepared_system(tmp_path)
    assert reloaded.metadata.source["parser"] == "native_charmm_psf"
    assert reloaded.charmm_cmap_terms.tolist() == prepared.charmm_cmap_terms.tolist()
    assert reloaded.nbfix_type_pairs.tolist() == [["NH1", "O"]]
    np.testing.assert_array_equal(reloaded.molecule_ids, prepared.molecule_ids)


def test_import_charmm_psf_applies_e14fac_to_one_four_charge_products(
    tmp_path: Path,
):
    from mlx_atomistic.prep import import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    prm = tmp_path / "e14fac.prm"
    prm.write_text(
        (fixture_root / "native-mini.prm")
        .read_text()
        .replace("e14fac 1.0", "e14fac 0.5")
    )

    prepared = import_charmm_psf(
        psf_path=fixture_root / "native-mini.psf",
        params=[prm],
        coords_path=fixture_root / "native-mini.pdb",
    )

    parameters = _nonbonded_exception_parameters(prepared, (1, 4))
    np.testing.assert_allclose(parameters[0], 0.3 * 0.5 * 0.5, rtol=1.0e-6)
    details = prepared.metadata.compatibility_report["term_details"][
        "nonbonded_exception"
    ]
    assert details["e14fac"] == 0.5
    assert details["electrostatic_14_scale"] == 0.5


def test_import_charmm_psf_uses_distinct_per_type_one_four_lj_values(
    tmp_path: Path,
):
    from mlx_atomistic.prep import import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    prm = tmp_path / "one-four-lj.prm"
    prm.write_text(
        (fixture_root / "native-mini.prm")
        .read_text()
        .replace(
            "H      0.0  -0.0300  0.2245",
            "H      0.0  -0.0300  0.2245  0.0  -0.0123  0.5000",
        )
    )

    prepared = import_charmm_psf(
        psf_path=fixture_root / "native-mini.psf",
        params=[prm],
        coords_path=fixture_root / "native-mini.pdb",
    )

    parameters = _nonbonded_exception_parameters(prepared, (1, 4))
    np.testing.assert_allclose(
        parameters[1:],
        [
            (0.5 + 2.0) * 2 ** (-1.0 / 6.0),
            np.sqrt(0.0123 * 0.12) * 4.184,
        ],
        rtol=1.0e-6,
    )


def test_import_charmm_psf_uses_distinct_nbfix_one_four_lj_values(
    tmp_path: Path,
):
    from mlx_atomistic.prep import import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    prm = tmp_path / "nbfix-one-four.prm"
    prm.write_text(
        (fixture_root / "native-mini.prm")
        .read_text()
        .replace(
            "NH1 O -0.1000 3.0000",
            "NH1 O -0.1000 3.0000 -0.0250 3.4000",
        )
    )

    prepared = import_charmm_psf(
        psf_path=fixture_root / "native-mini.psf",
        params=[prm],
        coords_path=fixture_root / "native-mini.pdb",
    )

    np.testing.assert_allclose(
        _nonbonded_exception_parameters(prepared, (0, 5)),
        [
            -0.3 * -0.5,
            3.4 * 2 ** (-1.0 / 6.0),
            0.025 * 4.184,
        ],
        rtol=1.0e-6,
    )


def test_import_charmm_psf_ignores_title_and_charge_group_metadata(tmp_path: Path):
    from mlx_atomistic.prep import import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    source = (fixture_root / "native-mini.psf").read_text()
    source = source.replace(
        "PSF EXT CMAP\n",
        "PSF EXT CMAP\n\n       1 !NTITLE\n REMARKS source metadata\n",
        1,
    )
    source = source.replace(
        "       1 !NCRTERM: cross-terms",
        "       1       0 !NGRP\n         0         0         0\n\n"
        "       1 !NCRTERM: cross-terms",
        1,
    )
    psf = tmp_path / "metadata.psf"
    psf.write_text(source)

    prepared = import_charmm_psf(
        psf_path=psf,
        params=[fixture_root / "native-mini.prm"],
        coords_path=fixture_root / "native-mini.pdb",
    )

    assert prepared.atom_count == 8
    assert prepared.charmm_cmap_terms.shape == (1, 8)


def test_import_charmm_psf_maps_reversed_wildcard_harmonic_improper(tmp_path: Path):
    from mlx_atomistic.prep import import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    psf = tmp_path / "harmonic-improper.psf"
    psf.write_text(
        (fixture_root / "native-mini.psf").read_text().replace(
            "       0 !NIMPHI: impropers",
            "       1 !NIMPHI: impropers\n       5       3       1       6",
            1,
        )
    )
    prm = tmp_path / "harmonic-improper.prm"
    prm.write_text(
        (fixture_root / "native-mini.prm").read_text().replace(
            "CMAP\n",
            "IMPROPER\nO X X C 12.0 0 15.0\n\nCMAP\n",
            1,
        )
    )

    prepared = import_charmm_psf(
        psf_path=psf,
        params=[prm],
        coords_path=fixture_root / "native-mini.pdb",
    )

    assert prepared.impropers.tolist() == [[4, 2, 0, 5]]
    np.testing.assert_allclose(prepared.improper_k, [12.0 * 4.184])
    np.testing.assert_allclose(prepared.improper_periodicity, [0.0])
    np.testing.assert_allclose(prepared.improper_phase, [np.deg2rad(15.0)])
    assert "charmm_harmonic_improper" in prepared.metadata.compatibility_report[
        "supported_terms"
    ]


def test_import_charmm_psf_refuses_only_used_periodic_impropers(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    source = fixture_root / "native-mini.psf"
    psf = tmp_path / "improper.psf"
    psf.write_text(
        source.read_text().replace(
            "       0 !NIMPHI: impropers",
            "       1 !NIMPHI: impropers\n       5       3       1       6",
            1,
        )
    )
    prm = tmp_path / "improper.prm"
    prm.write_text(
        (fixture_root / "native-mini.prm").read_text().replace(
            "CMAP\n", "IMPROPER\nO X X C 12.0 2 180.0\n\nCMAP\n", 1
        )
    )
    coords = fixture_root / "native-mini.pdb"

    assert import_charmm_psf(psf_path=source, params=[prm], coords_path=coords).impropers.size == 0
    with pytest.raises(TopologyImportError, match="uses multiplicity 2") as caught:
        import_charmm_psf(psf_path=psf, params=[prm], coords_path=coords)
    assert caught.value.code == "charmm_unsupported_improper_multiplicity"


def test_import_charmm_psf_accepts_inactive_sites_and_placeholder_records(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    source = (fixture_root / "native-mini.prm").read_text()
    prm = tmp_path / "inactive.prm"

    def imported(*replacements: tuple[str, str]):
        text = source
        for old, new in replacements:
            assert old in text
            text = text.replace(old, new, 1)
        prm.write_text(text)
        return import_charmm_psf(
            psf_path=fixture_root / "native-mini.psf",
            params=[prm],
            coords_path=fixture_root / "native-mini.pdb",
        )

    hydrogen = "H      0.0  -0.0300  0.2245"
    placeholder = ("BONDS\n", "BONDS\nLPH  CLGR1    0.00  0.0000\n")
    prepared = imported((hydrogen, "H 0.0 -0.0 0.0 0.0 -0.0 0.0"), placeholder)
    assert (prepared.sigma[1], prepared.epsilon[1]) == (1.0, 0.0)
    exceptions = prepared.nonbonded_exception_pairs
    assert np.all(prepared.nonbonded_exception_epsilon[np.any(exceptions == 1, axis=1)] == 0.0)

    with pytest.raises(TopologyImportError, match="charmm_malformed_nonbonded_parameters"):
        imported((hydrogen, "H 0.0 -0.03 0.0"))
    with pytest.raises(TopologyImportError, match="charmm_invalid_bond_parameters"):
        imported(("NH1  H      440.0  1.010", "NH1  H      0.0  0.000"))


def test_import_charmm_psf_reads_additive_files_with_charge_equilibration_columns(
    tmp_path: Path,
):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    lines = (fixture_root / "native-mini.psf").read_text().splitlines()
    psf = tmp_path / "cheq.psf"

    def imported(columns: str, *, header: str = "PSF EXT CMAP CHEQ XPLOR", segid: str = "A"):
        atoms = [f"{line.replace(' A ', f' {segid} ', 1)}   {columns}" for line in lines[3:11]]
        psf.write_text("\n".join([header, *lines[1:3], *atoms, *lines[11:]]) + "\n")
        return import_charmm_psf(
            psf_path=psf,
            params=[fixture_root / "native-mini.prm"],
            coords_path=fixture_root / "native-mini.pdb",
        )

    # CHARMM writes these values for a fixed-charge topology.
    additive = "0.00000     -0.301140E-02"
    for segid in ("A", " "):
        prepared = imported(additive, segid=segid)
        np.testing.assert_allclose(prepared.charges[:3], [-0.3, 0.3, 0.1])
        np.testing.assert_allclose(prepared.masses[:3], [14.007, 1.008, 12.011])

    for columns, header in (
        ("-1.29800      0.895000", "PSF EXT CMAP CHEQ XPLOR"),
        (additive, "PSF EXT CMAP CHEQ DRUDE XPLOR"),
    ):
        with pytest.raises(TopologyImportError, match="charmm_polarizable_psf"):
            imported(columns, header=header)


def test_import_charmm_psf_refuses_coordinates_in_another_order(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    lines = (fixture_root / "native-mini.pdb").read_text().splitlines()
    pdb = tmp_path / "order.pdb"
    crd = tmp_path / "order.crd"

    def imported(path: Path):
        return import_charmm_psf(
            psf_path=fixture_root / "native-mini.psf",
            params=[fixture_root / "native-mini.prm"],
            coords_path=path,
        )

    def write_crd(names: list[str]) -> None:
        records = [
            f"{index:5d}{1:5d} ALA  {name:<4s}{index:10.5f}{0.0:10.5f}{0.0:10.5f} A    1"
            for index, name in enumerate(names, start=1)
        ]
        crd.write_text("\n".join(["* order", f"{len(names):5d}", *records]) + "\n")

    # Lines 3 and 7 hold CA and CB, two carbons with different bonds.
    swapped = list(lines)
    swapped[3], swapped[7] = swapped[7], swapped[3]
    pdb.write_text("\n".join(swapped) + "\n")
    with pytest.raises(TopologyImportError, match="atom 3 is CB ") as caught:
        imported(pdb)
    assert caught.value.code == "charmm_coordinate_atom_order_mismatch"

    names = ["N", "H", "CA", "HA", "C", "O", "CB", "HB1"]
    write_crd([*names[:4], "O", "C", *names[6:]])
    with pytest.raises(TopologyImportError, match="does not denote C"):
        imported(crd)

    write_crd(["N", "HN", *names[2:7], "HB3"])
    prepared = imported(crd)
    np.testing.assert_array_equal(prepared.positions[:, 0], np.arange(1, 9))
    assert prepared.atom_names.tolist() == names
    assert any("names 2 atoms differently" in warning for warning in prepared.metadata.warnings)


def test_import_charmm_psf_blocks_unsupported_virtual_site_records(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    psf = tmp_path / "virtual-site.psf"
    psf.write_text(
        (fixture_root / "native-mini.psf").read_text()
        + "\n       1 !NUMLP: lone pairs\n       1       2\n"
    )

    with pytest.raises(TopologyImportError, match="unsupported_terms:charmm_psf_numlp"):
        import_charmm_psf(
            psf_path=psf,
            params=[fixture_root / "native-mini.prm"],
            coords_path=fixture_root / "native-mini.pdb",
        )


def test_import_charmm_psf_blocks_unsupported_water_model(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    psf = tmp_path / "tip4.psf"
    psf.write_text(
        (fixture_root / "native-mini.psf")
        .read_text()
        .replace("ALA      N        NH1", "TIP4     N        NH1", 1)
    )

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:charmm_unsupported_water_model",
    ):
        import_charmm_psf(
            psf_path=psf,
            params=[fixture_root / "native-mini.prm"],
            coords_path=fixture_root / "native-mini.pdb",
        )


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("-0.300000", "NaN", "unsupported_terms:charmm_malformed_psf_atom_parameters"),
        ("14.0070", "Inf", "unsupported_terms:charmm_malformed_psf_atom_parameters"),
        ("-0.300000", "1e39", "unsupported_terms:charmm_malformed_psf_atom_parameters"),
        ("14.0070", "1e39", "unsupported_terms:charmm_malformed_psf_atom_parameters"),
        ("14.0070", "0.0000", "unsupported_terms:charmm_virtual_sites"),
    ],
)
def test_import_charmm_psf_blocks_invalid_atom_numeric_values(
    tmp_path: Path,
    old: str,
    new: str,
    match: str,
):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    psf = tmp_path / "bad-atom-numeric.psf"
    psf.write_text((fixture_root / "native-mini.psf").read_text().replace(old, new, 1))

    with pytest.raises(TopologyImportError, match=match):
        import_charmm_psf(
            psf_path=psf,
            params=[fixture_root / "native-mini.prm"],
            coords_path=fixture_root / "native-mini.pdb",
        )


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        (
            "NH1  H      440.0  1.010",
            "NH1  H      -1.0   1.010",
            "unsupported_terms:charmm_invalid_bond_parameters",
        ),
        (
            "NH1  H      440.0  1.010",
            "NH1  H      440.0  0.000",
            "unsupported_terms:charmm_invalid_bond_parameters",
        ),
        (
            "NH1  H      440.0  1.010",
            "NH1  H      1e39   1.010",
            "unsupported_terms:charmm_malformed_bond_parameters",
        ),
        (
            "NH1  H      440.0  1.010",
            "NH1  H      440.0  1e39",
            "unsupported_terms:charmm_malformed_bond_parameters",
        ),
        (
            "NH1  CT1  C       50.0  110.0  5.0  2.300",
            "NH1  CT1  C       -1.0  110.0  5.0  2.300",
            "unsupported_terms:charmm_invalid_angle_parameters",
        ),
        (
            "NH1  CT1  C       50.0  110.0  5.0  2.300",
            "NH1  CT1  C       1e39  110.0  5.0  2.300",
            "unsupported_terms:charmm_malformed_angle_parameters",
        ),
        (
            "NH1  CT1  C       50.0  110.0  5.0  2.300",
            "NH1  CT1  C       50.0  110.0  -1.0  2.300",
            "unsupported_terms:charmm_invalid_urey_bradley_parameters",
        ),
        (
            "NH1  CT1  C       50.0  110.0  5.0  2.300",
            "NH1  CT1  C       50.0  110.0  1e39  2.300",
            "unsupported_terms:charmm_malformed_angle_parameters",
        ),
        (
            "NH1  CT1  C       50.0  110.0  5.0  2.300",
            "NH1  CT1  C       50.0  110.0  5.0  0.000",
            "unsupported_terms:charmm_invalid_urey_bradley_parameters",
        ),
        (
            "NH1  CT1  C       50.0  110.0  5.0  2.300",
            "NH1  CT1  C       50.0  110.0  5.0  1e39",
            "unsupported_terms:charmm_malformed_angle_parameters",
        ),
    ],
)
def test_import_charmm_psf_blocks_invalid_bonded_parameters(
    tmp_path: Path,
    old: str,
    new: str,
    match: str,
):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    prm = tmp_path / "bad-bonded.prm"
    prm.write_text((fixture_root / "native-mini.prm").read_text().replace(old, new, 1))

    with pytest.raises(TopologyImportError, match=match):
        import_charmm_psf(
            psf_path=fixture_root / "native-mini.psf",
            params=[prm],
            coords_path=fixture_root / "native-mini.pdb",
        )


def test_import_charmm_psf_blocks_nonempty_hbond_parameters(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    prm = tmp_path / "hbond.prm"
    prm.write_text(
        (fixture_root / "native-mini.prm")
        .read_text()
        .replace("END\n", "HBOND\nNH1 O 1.0 2.0\nEND\n")
    )

    with pytest.raises(TopologyImportError, match="unsupported_terms:charmm_parameter_hbond"):
        import_charmm_psf(
            psf_path=fixture_root / "native-mini.psf",
            params=[prm],
            coords_path=fixture_root / "native-mini.pdb",
        )


def test_import_charmm_psf_blocks_cmap_float32_overflow(tmp_path: Path):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    prm = tmp_path / "bad-cmap.prm"
    prm.write_text(
        (fixture_root / "native-mini.prm")
        .read_text()
        .replace("1.2 1.3 1.4 1.5", "1.2 1.3 1.4 1e39")
    )

    with pytest.raises(TopologyImportError, match="unsupported_terms:charmm_cmap_terms"):
        import_charmm_psf(
            psf_path=fixture_root / "native-mini.psf",
            params=[prm],
            coords_path=fixture_root / "native-mini.pdb",
        )


@pytest.mark.parametrize(
    "nbfix_line",
    [
        "NH1 O -0.1000",
        "NH1 O not-a-number 3.0000",
        "NH1 O 1e38 3.0000",
    ],
)
def test_import_charmm_psf_blocks_malformed_nbfix_parameters(
    tmp_path: Path,
    nbfix_line: str,
):
    from mlx_atomistic.prep import TopologyImportError, import_charmm_psf

    fixture_root = Path("tests/fixtures/charmm")
    prm = tmp_path / "bad-nbfix.prm"
    prm.write_text(
        (fixture_root / "native-mini.prm")
        .read_text()
        .replace("NH1 O -0.1000 3.0000", nbfix_line)
    )

    with pytest.raises(
        TopologyImportError,
        match="unsupported_terms:nbfix_pair_overrides:malformed_entries",
    ):
        import_charmm_psf(
            psf_path=fixture_root / "native-mini.psf",
            params=[prm],
            coords_path=fixture_root / "native-mini.pdb",
        )


def test_gpcrmd_729_ligand_residue_is_masked_as_ligand():
    from mlx_atomistic.prep.topology_import import _ligand_mask_from_residues

    mask = _ligand_mask_from_residues(np.asarray(["SER", "P32", "TIP3"], dtype=str))

    assert mask.tolist() == [False, True, False]


def test_amber_restart_converts_akma_velocities_for_ascii_and_netcdf(tmp_path: Path):
    from scipy.io import netcdf_file

    from mlx_atomistic.prep.topology_import import (
        AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS,
        _read_amber_restart,
    )

    raw_positions = np.asarray([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]], dtype=np.float64)
    raw_velocities = np.asarray([[0.05, -0.10, 0.15], [-0.20, 0.25, -0.30]], dtype=np.float64)

    ascii_path = tmp_path / "restart.rst7"
    ascii_path.write_text(
        "akma velocity test\n"
        "    2\n"
        "  0.0000000  0.0000000  0.0000000  0.9600000  0.0000000  0.0000000\n"
        "  0.0500000 -0.1000000  0.1500000 -0.2000000  0.2500000 -0.3000000\n"
        " 12.0000000 13.0000000 14.0000000 90.0000000 90.0000000 90.0000000\n"
    )
    _, ascii_velocities, _, _ = _read_amber_restart(ascii_path, expect_periodic_box=True)
    np.testing.assert_allclose(
        ascii_velocities,
        raw_velocities * AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS,
        rtol=1e-6,
    )

    nc_default_path = tmp_path / "restart-default.ncrst"
    with netcdf_file(nc_default_path, "w") as restart:
        restart.createDimension("atom", 2)
        restart.createDimension("spatial", 3)
        restart.createDimension("cell_spatial", 3)
        restart.createDimension("cell_angular", 3)
        coords_var = restart.createVariable("coordinates", "d", ("atom", "spatial"))
        coords_var[:] = raw_positions
        vel_var = restart.createVariable("velocities", "d", ("atom", "spatial"))
        vel_var[:] = raw_velocities
        lengths_var = restart.createVariable("cell_lengths", "d", ("cell_spatial",))
        lengths_var[:] = [12.0, 13.0, 14.0]
        angles_var = restart.createVariable("cell_angles", "d", ("cell_angular",))
        angles_var[:] = [90.0, 90.0, 90.0]

    _, nc_default_velocities, _, _ = _read_amber_restart(
        nc_default_path,
        expect_periodic_box=True,
    )
    np.testing.assert_allclose(
        nc_default_velocities,
        raw_velocities * AMBER_AKMA_VELOCITY_TO_ANGSTROM_PER_PS,
        rtol=1e-6,
    )

    nc_scaled_path = tmp_path / "restart-scaled.ncrst"
    custom_scale = 10.0
    with netcdf_file(nc_scaled_path, "w") as restart:
        restart.createDimension("atom", 2)
        restart.createDimension("spatial", 3)
        coords_var = restart.createVariable("coordinates", "d", ("atom", "spatial"))
        coords_var[:] = raw_positions
        vel_var = restart.createVariable("velocities", "d", ("atom", "spatial"))
        vel_var[:] = raw_velocities
        vel_var.scale_factor = custom_scale

    _, nc_scaled_velocities, _, _ = _read_amber_restart(
        nc_scaled_path,
        expect_periodic_box=False,
    )
    np.testing.assert_allclose(
        nc_scaled_velocities,
        raw_velocities * custom_scale,
        rtol=1e-6,
    )


_FOUR_SITE_WATER_PRMTOP = """%VERSION  VERSION_STAMP = V0001.000
%FLAG POINTERS
%FORMAT(10I8)
       4       2       0       0       0       0       0       0       0       0
       0       0       0       0       0       0       0       0       0       0
       0       0       0       0       0       0       0       0       0       0
       1
%FLAG ATOM_NAME
%FORMAT(20a4)
O   H1  H2  EPW
%FLAG CHARGE
%FORMAT(5E16.8)
  0.00000000E+00  9.55220000E+00  9.55220000E+00 -1.91044000E+01
%FLAG MASS
%FORMAT(5E16.8)
  1.59990000E+01  1.00800000E+00  1.00800000E+00  3.00000000E+00
%FLAG ATOM_TYPE_INDEX
%FORMAT(10I8)
       1       2       2       2
%FLAG AMBER_ATOM_TYPE
%FORMAT(20a4)
OW  HW  HW  EP
%FLAG RESIDUE_LABEL
%FORMAT(20a4)
WAT
%FLAG RESIDUE_POINTER
%FORMAT(10I8)
       1
%FLAG NONBONDED_PARM_INDEX
%FORMAT(10I8)
       1       3       3       2
%FLAG LENNARD_JONES_ACOEF
%FORMAT(5E16.8)
  4.00000000E+00  0.00000000E+00  0.00000000E+00
%FLAG LENNARD_JONES_BCOEF
%FORMAT(5E16.8)
  4.00000000E+00  0.00000000E+00  0.00000000E+00
%FLAG BONDS_INC_HYDROGEN
%FORMAT(10I8)
       0       3       1       0       6       1
%FLAG BOND_FORCE_CONSTANT
%FORMAT(5E16.8)
  1.00000000E+02
%FLAG BOND_EQUIL_VALUE
%FORMAT(5E16.8)
  9.57200000E-01
%FLAG DIHEDRALS_WITHOUT_HYDROGEN
%FORMAT(10I8)
       0       3       6       9       1       3       0       6       9       1
%FLAG DIHEDRAL_FORCE_CONSTANT
%FORMAT(5E16.8)
  1.00000000E-01
%FLAG DIHEDRAL_PERIODICITY
%FORMAT(5E16.8)
  1.00000000E+00
%FLAG DIHEDRAL_PHASE
%FORMAT(5E16.8)
  0.00000000E+00
"""
_FOUR_SITE_WATER_INPCRD = (
    "tip4p hoist check\n"
    "    4\n"
    "  0.0000000  0.0000000  0.0000000  0.9572000  0.0000000  0.0000000\n"
    " -0.2400000  0.9270000  0.0000000  0.0800000  0.1000000  0.0000000\n"
)


def test_import_amber_hoists_lj_arrays_and_avoids_duplicate_tip4p_scan(tmp_path: Path, monkeypatch):
    from mlx_atomistic.prep import topology_import as ti

    prmtop = tmp_path / "hoist-check.prmtop"
    coords = tmp_path / "hoist-check.inpcrd"
    prmtop.write_text(_FOUR_SITE_WATER_PRMTOP)
    coords.write_text(_FOUR_SITE_WATER_INPCRD)

    tip4p_calls = 0
    lj_array_calls = 0
    orig_tip4p = ti._amber_tip4p_ew_virtual_site_arrays
    orig_lj = ti._amber_lj_arrays

    def spy_tip4p(*args, **kwargs):
        nonlocal tip4p_calls
        tip4p_calls += 1
        return orig_tip4p(*args, **kwargs)

    def spy_lj(*args, **kwargs):
        nonlocal lj_array_calls
        lj_array_calls += 1
        return orig_lj(*args, **kwargs)

    monkeypatch.setattr(ti, "_amber_tip4p_ew_virtual_site_arrays", spy_tip4p)
    monkeypatch.setattr(ti, "_amber_lj_arrays", spy_lj)

    prepared = ti.import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)

    assert prepared.virtual_site_parent_atoms.tolist() == [[0, 1, 2, 3]]
    assert tip4p_calls == 1
    # Once in _amber_lj_self_parameters, once in _amber_exceptions, once in negative pair policy.
    assert lj_array_calls <= 3


@pytest.mark.parametrize(
    ("distance", "supported"),
    [(0.1250, True), (0.1546, False), (0.1594, False)],
    ids=["TIP4P-Ew", "TIP4P/2005", "OPC"],
)
def test_import_amber_accepts_only_the_tip4p_ew_site_distance(tmp_path, distance, supported):
    """All four-site waters share residue and atom names, but not the M-site distance."""

    from mlx_atomistic.prep.topology_import import TopologyImportError, import_amber_prmtop

    prmtop = tmp_path / "water.prmtop"
    coords = tmp_path / "water.inpcrd"
    text = _FOUR_SITE_WATER_PRMTOP
    for old, new in (
        ("       0       3       1       0       6       1\n",
         "       0       3       1       0       6       1       0       9       2\n"),
        ("  1.00000000E+02\n", "  1.00000000E+02  6.00000000E+02\n"),
        ("  9.57200000E-01\n", f"  9.57200000E-01{distance:16.8E}\n"),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    prmtop.write_text(text)
    coords.write_text(_FOUR_SITE_WATER_INPCRD)
    if supported:
        prepared = import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)
        assert prepared.virtual_site_parent_atoms.tolist() == [[0, 1, 2, 3]]
    else:
        with pytest.raises(TopologyImportError, match="amber_unsupported_water_model"):
            import_amber_prmtop(prmtop_path=prmtop, coords_path=coords)


def test_import_charmm_psf_populates_connected_component_molecule_ids(tmp_path: Path):
    from mlx_atomistic.core import Cell
    from mlx_atomistic.nonbonded import molecularly_strained_positions
    from mlx_atomistic.prep import import_charmm_psf

    psf = tmp_path / "two-waters.psf"
    prm = tmp_path / "two-waters.prm"
    pdb = tmp_path / "two-waters.pdb"
    psf.write_text(
        "PSF\n\n"
        "       1 !NTITLE\n"
        " Two disconnected TIP3P water molecules\n\n"
        "       6 !NATOM\n"
        "       1 WAT  1    TIP3 OH2  OT    -0.834000       15.9994           0\n"
        "       2 WAT  1    TIP3 H1   HT     0.417000        1.0080           0\n"
        "       3 WAT  1    TIP3 H2   HT     0.417000        1.0080           0\n"
        "       4 WAT  2    TIP3 OH2  OT    -0.834000       15.9994           0\n"
        "       5 WAT  2    TIP3 H1   HT     0.417000        1.0080           0\n"
        "       6 WAT  2    TIP3 H2   HT     0.417000        1.0080           0\n\n"
        "       4 !NBOND: bonds\n"
        "       1       2       1       3       4       5       4       6\n\n"
        "       2 !NTHETA: angles\n"
        "       2       1       3       5       4       6\n\n"
        "       0 !NPHI: dihedrals\n\n"
        "       0 !NIMPHI: impropers\n\n"
    )
    prm.write_text(
        "BONDS\n"
        "OT HT 450.0 0.9572\n"
        "ANGLES\n"
        "HT OT HT 55.0 104.52\n"
        "NONBONDED nbxmod 5 atom cdiel fshift vatom vdistance vfswitch -\n"
        "cutnb 14.0 ctofnb 12.0 ctonnb 10.0 eps 1.0 e14fac 1.0 wmin 1.5\n"
        "OT 0.0 -0.1521 1.7682\n"
        "HT 0.0 -0.0460 0.2245\n"
        "END\n"
    )
    pdb.write_text(
        "CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 1           1\n"
        "ATOM      1  OH2 TIP3    1       1.000   1.000   1.000  1.00  0.00      WAT\n"
        "ATOM      2  H1  TIP3    1       1.957   1.000   1.000  1.00  0.00      WAT\n"
        "ATOM      3  H2  TIP3    1       0.760   1.927   1.000  1.00  0.00      WAT\n"
        "ATOM      4  OH2 TIP3    2       8.000   8.000   8.000  1.00  0.00      WAT\n"
        "ATOM      5  H1  TIP3    2       8.957   8.000   8.000  1.00  0.00      WAT\n"
        "ATOM      6  H2  TIP3    2       7.760   8.927   8.000  1.00  0.00      WAT\n"
        "END\n"
    )

    prepared = import_charmm_psf(psf_path=psf, params=[prm], coords_path=pdb)
    assert prepared.molecule_ids.tolist() == [0, 0, 0, 1, 1, 1]
    assert prepared.metadata.selections["molecule_count"] == 2
    assert prepared.metadata.compatibility_report["molecule_count"] == 2

    source_cell = Cell.orthorhombic(prepared.cell_lengths.tolist())
    target_cell = Cell.orthorhombic((prepared.cell_lengths * 1.05).tolist())
    strained = np.asarray(
        molecularly_strained_positions(
            prepared.positions,
            source_cell=source_cell,
            target_cell=target_cell,
            masses=prepared.masses,
            molecule_ids=prepared.molecule_ids,
        )
    )
    for left, right in prepared.bonds.tolist():
        before = np.linalg.norm(prepared.positions[left] - prepared.positions[right])
        after = np.linalg.norm(strained[left] - strained[right])
        np.testing.assert_allclose(after, before, atol=1.0e-5)
