import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic.benchmarks.dhfr_npt import (
    FINAL_TARGET_SCOPE,
    DHFRNPTValidationError,
    build_final_report,
    build_stage_report,
    contract_fingerprint,
    load_completed_stage,
    load_validation_contract,
    stage_report_path,
    validate_source_manifest,
    write_stage_report_atomic,
)


def _source_manifest(contract):
    target = contract["target"]
    workload = contract["workload"]
    return {
        "schema": "mlx-atomistic.openmm-5dfr-preparation.v1",
        "case_id": target["case_id"],
        "source": {
            "pdb": {
                "path": f"results/reference-inputs/{target['pdb_asset_id']}",
                "sha256": target["pdb_sha256"],
            },
            "vendor_benchmark": {
                "path": f"results/reference-inputs/{target['benchmark_asset_id']}",
                "sha256": target["vendor_benchmark_sha256"],
            },
            "forcefield_resources": [
                {
                    "resource": f"openmm.app/data/{name}",
                    "sha256": digest,
                }
                for name, digest in target["forcefield_resources"].items()
            ],
        },
        "identity": {
            "atom_count": target["atom_count"],
            "molecule_count": target["molecule_count"],
            "molecule_identity_sha256": target["molecule_identity_sha256"],
            "atom_order_sha256": target["atom_order_sha256"],
        },
        "forces": {
            "classes_sha256": target["force_classes_sha256"],
            "parameters_sha256": target["parameters_sha256"],
            "constraints_sha256": target["constraints_sha256"],
        },
        "construction": {
            "forcefield_files": ["amber99sb.xml", "tip3p.xml"],
            "nonbonded_method": "PME",
            "constraints": "HBonds",
            "rigid_water": True,
            "hydrogen_mass_amu": workload["hydrogen_mass_amu"],
        },
        "pme": dict(workload["pme"]),
    }


def _source_identity(contract):
    return {
        "case_id": contract["target"]["case_id"],
        "manifest_fingerprint": "a" * 64,
        "contract_fingerprint": contract_fingerprint(contract),
        "atom_count": contract["target"]["atom_count"],
        "molecule_count": contract["target"]["molecule_count"],
        "molecule_identity_sha256": contract["target"][
            "molecule_identity_sha256"
        ],
        "source_checks": {"exact_source": True},
    }


def _artifact_record(path):
    return {
        "path": path.name,
        "byte_size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _stage_report(tmp_path, contract, *, stage, seed=None, scope=FINAL_TARGET_SCOPE):
    path = stage_report_path(tmp_path, stage=stage, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = path.parent / "evidence.npz"
    artifact.write_bytes(b"bounded evidence")
    report = build_stage_report(
        contract=contract,
        source_identity=_source_identity(contract),
        stage=stage,
        seed=seed,
        scope=scope,
        evidence={"artifacts": {"evidence.npz": _artifact_record(artifact)}},
        checks={"finite": True, "scientific_gate": True},
    )
    return path, report


def test_frozen_contract_declares_exact_target_and_resource_bound():
    contract = load_validation_contract()

    assert contract["schema"] == "mlx-atomistic.dhfr-npt-validation-contract.v1"
    assert contract["target"]["atom_count"] == 23558
    assert contract["target"]["molecule_count"] == 7024
    assert contract["workload"]["seeds"] == [7, 19]
    assert contract["workload"]["barostat"] == {
        "family": "monte_carlo",
        "mode": "anisotropic",
        "interval": 25,
        "axes": [True, True, True],
        "max_log_volume_scale": 0.02,
        "expected_attempts": 10,
    }
    assert contract["resource_limits"]["process_tree_max_bytes"] == 40_000_000_000
    assert len(contract_fingerprint(contract)) == 64


def test_exact_source_manifest_accepts_5dfr_and_rejects_jac_substitution():
    contract = load_validation_contract()
    manifest = _source_manifest(contract)

    assert all(validate_source_manifest(manifest, contract).values())

    manifest["source"]["pdb"]["path"] = "results/inputs/JAC.inpcrd"
    with pytest.raises(DHFRNPTValidationError, match="pdb_filename"):
        validate_source_manifest(manifest, contract)

    bad_digest = _source_manifest(contract)
    bad_digest["source"]["pdb"]["sha256"] = "0" * 64
    with pytest.raises(DHFRNPTValidationError, match="pdb_sha256"):
        validate_source_manifest(bad_digest, contract)


def test_completed_stage_is_reused_only_with_matching_artifacts(tmp_path):
    contract = load_validation_contract()
    identity = _source_identity(contract)
    path, report = _stage_report(tmp_path, contract, stage="fixed")
    write_stage_report_atomic(path, report)

    loaded = load_completed_stage(
        path,
        contract=contract,
        source_identity=identity,
        stage="fixed",
        seed=None,
    )
    assert loaded == report

    (path.parent / "evidence.npz").write_bytes(b"tampered")
    with pytest.raises(DHFRNPTValidationError, match="byte size mismatch"):
        load_completed_stage(
            path,
            contract=contract,
            source_identity=identity,
            stage="fixed",
            seed=None,
        )


def test_failed_stage_for_same_workload_is_rerunnable(tmp_path):
    contract = load_validation_contract()
    identity = _source_identity(contract)
    path, report = _stage_report(tmp_path, contract, stage="fixed")
    report["checks"]["another_gate"] = False
    report["checks"]["scientific_gate"] = False
    report["status"] = "failed"
    report["blockers"] = ["scientific_gate", "another_gate"]
    write_stage_report_atomic(path, report)

    assert (
        load_completed_stage(
            path,
            contract=contract,
            source_identity=identity,
            stage="fixed",
            seed=None,
        )
        is None
    )


def test_incomplete_or_cross_contract_stage_fails_closed(tmp_path):
    contract = load_validation_contract()
    identity = _source_identity(contract)
    path = stage_report_path(tmp_path, stage="npt", seed=7)
    path.parent.mkdir(parents=True)
    path.write_text('{"schema":')

    with pytest.raises(DHFRNPTValidationError, match="incomplete or corrupt"):
        load_completed_stage(
            path,
            contract=contract,
            source_identity=identity,
            stage="npt",
            seed=7,
        )

    path, report = _stage_report(tmp_path / "other", contract, stage="npt", seed=7)
    report["contract_fingerprint"] = "b" * 64
    report["source_identity"]["contract_fingerprint"] = "b" * 64
    write_stage_report_atomic(path, report)
    with pytest.raises(DHFRNPTValidationError, match="contract_fingerprint"):
        load_completed_stage(
            path,
            contract=contract,
            source_identity=identity,
            stage="npt",
            seed=7,
        )


def test_final_report_refuses_fixture_or_mixed_source_evidence(tmp_path):
    contract = load_validation_contract()
    identity = _source_identity(contract)
    _, fixed = _stage_report(tmp_path / "fixed", contract, stage="fixed")
    _, seed7 = _stage_report(tmp_path / "seed7", contract, stage="npt", seed=7)
    _, seed19 = _stage_report(tmp_path / "seed19", contract, stage="npt", seed=19)

    final = build_final_report(
        contract=contract,
        source_identity=identity,
        fixed_report=fixed,
        npt_reports=[seed7, seed19],
        checks={"all_stages": True},
        evidence={"bounded": True},
    )
    assert final["status"] == "passed"

    fixture = dict(seed19)
    fixture["scope"] = "small-fixture-not-final-target"
    fixture["final_target"] = False
    with pytest.raises(DHFRNPTValidationError, match="final-target"):
        build_final_report(
            contract=contract,
            source_identity=identity,
            fixed_report=fixed,
            npt_reports=[seed7, fixture],
            checks={"all_stages": True},
            evidence={"bounded": True},
        )


def test_staged_runner_cli_requires_declared_stage_seed_pair():
    from scripts import run_openmm_mlx_dhfr_npt as runner

    fixed = runner._parse_args(
        ["--stage", "fixed", "--prepared", "prepared", "--out", "out"]
    )
    npt = runner._parse_args(
        [
            "--stage",
            "npt",
            "--seed",
            "7",
            "--prepared",
            "prepared",
            "--out",
            "out",
        ]
    )

    assert fixed.seed is None
    assert npt.seed == 7
    with pytest.raises(SystemExit):
        runner._parse_args(
            ["--stage", "npt", "--prepared", "prepared", "--out", "out"]
        )


def test_target_resume_evidence_requires_exact_continuation():
    from scripts import run_openmm_mlx_dhfr_npt as runner

    unset = object()

    def result(
        values,
        *,
        final,
        pressure_measured=True,
        virial_measured=True,
        pressure_override=unset,
    ):
        scalar = np.asarray(values, dtype=np.float32)
        vector = scalar[:, None]
        matrix = np.broadcast_to(scalar[:, None, None], (len(scalar), 3, 3))
        final_vector = np.asarray([final], dtype=np.float32)
        return SimpleNamespace(
            pressure_measured=pressure_measured,
            virial_measured=virial_measured,
            final_state=SimpleNamespace(
                positions=final_vector,
                velocities=final_vector,
                forces=final_vector,
            ),
            final_cell=SimpleNamespace(matrix=final_vector),
            sampled_positions=vector,
            sampled_velocities=vector,
            sampled_time=scalar,
            diagnostic_time=scalar,
            cell_history=matrix,
            potential_energy=scalar,
            kinetic_energy=scalar,
            total_energy=scalar,
            temperature=scalar,
            virial_tensor=matrix,
            pressure_tensor=matrix,
            pressure=scalar if pressure_override is unset else pressure_override,
            constraint_max_error=scalar,
            sampled_steps=scalar.astype(np.int32),
            diagnostic_steps=scalar.astype(np.int32),
            pair_count=scalar.astype(np.int32),
            potential_energy_by_term={"term": scalar},
            barostat_attempts=2,
            barostat_accepted=1,
            barostat_metadata={
                "proposal_history": [{"attempt": 1}, {"attempt": 2}],
                "rng_state": {"state": 3},
            },
        )

    continuous = runner._mlx_resume_snapshot(
        result([0.0, 1.0, 2.0], final=2.0)
    )
    first = runner._mlx_resume_snapshot(result([0.0, 1.0], final=1.0))
    resumed = runner._mlx_resume_snapshot(result([1.0, 2.0], final=2.0))

    evidence = runner._mlx_resume_parity_evidence(
        continuous=continuous,
        first=first,
        resumed=resumed,
        split_step=125,
    )

    assert set(evidence) == {
        "passed",
        "split_step",
        "tolerance",
        "maximum_abs_error",
        "final_state_max_abs_errors",
        "sampled_max_abs_errors",
        "energy_term_max_abs_errors",
        "index_fields_match",
        "barostat_and_rng_state_match",
    }
    assert evidence["passed"] is True
    assert evidence["maximum_abs_error"] == 0.0

    # Unmeasured pressure or virial diagnostics must fail closed on snapshot creation.
    for kwargs, match in (
        ({"pressure_measured": False}, "measured MLX pressure"),
        ({"virial_measured": False}, "measured MLX virial"),
        ({"pressure_override": None}, "non-null pressure"),
        (
            {"pressure_override": np.zeros((0,), dtype=np.float32)},
            "measured pressure samples",
        ),
    ):
        with pytest.raises(DHFRNPTValidationError, match=match):
            runner._mlx_resume_snapshot(result([0.0, 1.0], final=1.0, **kwargs))

    malformed = result([0.0, 1.0], final=1.0)
    malformed.pressure_tensor = np.zeros((2, 1, 1), dtype=np.float32)
    with pytest.raises(DHFRNPTValidationError, match="pressure_tensor"):
        runner._mlx_resume_snapshot(malformed)

    with pytest.raises(DHFRNPTValidationError, match="resumed snapshot"):
        runner._mlx_resume_parity_evidence(
            continuous=continuous,
            first=first,
            resumed={**resumed, "pressure_measured": False},
            split_step=125,
        )

    nan_resumed = runner._mlx_resume_snapshot(
        result([1.0, 2.0], final=2.0, pressure_override=np.asarray([1.0, np.nan], dtype=np.float32))
    )
    nan_evidence = runner._mlx_resume_parity_evidence(
        continuous=continuous,
        first=first,
        resumed=nan_resumed,
        split_step=125,
    )
    assert nan_evidence["passed"] is False
    assert math.isnan(nan_evidence["maximum_abs_error"])

    with pytest.raises(DHFRNPTValidationError, match="shape mismatch"):
        runner._mlx_resume_parity_evidence(
            continuous=continuous,
            first=first,
            resumed=runner._mlx_resume_snapshot(result([1.0], final=2.0)),
            split_step=125,
        )

    resumed["final_state"]["positions"][0] = 2.1
    failed = runner._mlx_resume_parity_evidence(
        continuous=continuous,
        first=first,
        resumed=resumed,
        split_step=125,
    )
    assert failed["passed"] is False


def _npt_summary_fixture(**overrides):
    base = {
        "pressure_measured": True,
        "virial_measured": True,
        "volume": np.asarray([1000.0, 1005.0], dtype=np.float32),
        "diagnostic_steps": np.arange(3),
        "temperature": np.asarray([300.0, 301.0, 299.0], dtype=np.float32),
        "pressure": np.zeros((3,), dtype=np.float32),
        "total_energy": np.asarray([-10.0, -9.5, -10.5], dtype=np.float32),
        "cell_history": np.stack(
            [np.diag([10.0, 10.0, 10.0]), np.diag([10.0, 10.0, 10.05])],
            axis=0,
        ).astype(np.float32),
        "sampled_positions": np.zeros((2, 2, 3), dtype=np.float32),
        "sampled_velocities": np.zeros((2, 2, 3), dtype=np.float32),
        "constraint_max_error": np.zeros((3,), dtype=np.float32),
        "barostat_attempts": 1,
        "barostat_accepted": 1,
        "barostat_metadata": {"final_pme_plan_fingerprints": ["fp"]},
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.parametrize(
    ("overrides", "drop_attr", "match"),
    [
        ({"pressure_measured": False}, None, "measured MLX pressure"),
        ({"virial_measured": False}, None, "measured MLX virial"),
        ({}, "pressure_measured", "measured MLX pressure"),
        ({"pressure_measured": 1}, None, "measured MLX pressure"),
        ({"pressure": None}, None, "non-null measured MLX pressure"),
        ({"pressure": np.zeros((0,), dtype=np.float32)}, None, "matching diagnostic steps"),
        ({"pressure": np.zeros((2,), dtype=np.float32)}, None, "matching diagnostic steps"),
        ({"diagnostic_steps": np.arange(2)}, None, "matching diagnostic steps"),
    ],
)
def test_mlx_npt_summary_rejects_unmeasured_or_invalid_pressure(
    overrides,
    drop_attr: str | None,
    match: str,
):
    from scripts import run_openmm_mlx_dhfr_npt as runner

    fixture = _npt_summary_fixture(**overrides)
    if drop_attr is not None:
        delattr(fixture, drop_attr)
    with pytest.raises(DHFRNPTValidationError, match=match):
        runner._mlx_npt_summary(fixture, atom_count=2)


def test_mlx_npt_summary_accepts_measured_zero_and_flags_non_finite():
    from scripts import run_openmm_mlx_dhfr_npt as runner

    zero_summary = runner._mlx_npt_summary(_npt_summary_fixture(), atom_count=2)
    assert zero_summary["pressure_measured"] is True
    assert zero_summary["finite"] is True
    assert zero_summary["mean_pressure_bar"] == 0.0
    assert zero_summary["maximum_abs_pressure_bar"] == 0.0

    nan_summary = runner._mlx_npt_summary(
        _npt_summary_fixture(pressure=np.asarray([0.0, np.nan, 0.0], dtype=np.float32)),
        atom_count=2,
    )
    assert nan_summary["pressure_measured"] is True
    assert nan_summary["finite"] is False
    assert math.isnan(nan_summary["mean_pressure_bar"])
    assert math.isnan(nan_summary["maximum_abs_pressure_bar"])


@pytest.mark.reference
def test_small_periodic_fixture_exercises_report_path_without_target_claim():
    from scripts import openmm_mlx_parity as module

    observed = module.evaluate_periodic_nonbonded_virial_parity()
    contract = load_validation_contract()
    report = build_stage_report(
        contract=contract,
        source_identity=_source_identity(contract),
        stage="fixed",
        seed=None,
        scope="small-periodic-pme-fixture-not-final-target",
        evidence={"fixture": observed},
        checks={
            "energy": observed["total_energy_abs_error_kj_mol"] < 5.0e-3,
            "force": observed["force_max_abs_error_kj_mol_nm"] < 2.0e-2,
            "virial": observed["virial_max_abs_error_kj_mol"] < 5.0e-3,
            "pressure": (
                observed["pressure_max_abs_error_kj_mol_a3"] < 1.0e-5
            ),
        },
    )
    assert report["status"] == "passed"
    assert report["final_target"] is False


@pytest.mark.reference
def test_jac_evidence_is_admitted_only_as_non_target_smell_case():
    evidence_path = Path(
        "results/scalable-charged-pme-runtime/jac-1x/"
        "charged_pme_parity_report.json"
    )
    if not evidence_path.is_file():
        pytest.skip("local JAC parity evidence is unavailable")
    observed = json.loads(evidence_path.read_text())
    contract = load_validation_contract()
    report = build_stage_report(
        contract=contract,
        source_identity=_source_identity(contract),
        stage="fixed",
        seed=None,
        scope="amber20-jac-smell-evidence-not-final-target",
        evidence={
            "fixture": observed["fixture"],
            "atom_count": observed["atom_count"],
            "checks": observed["checks"],
        },
        checks={
            "prior_parity_passed": observed["passed"] is True,
            "not_5dfr_source": observed["fixture"] != contract["target"]["case_id"],
        },
    )
    assert report["status"] == "passed"
    assert report["final_target"] is False
