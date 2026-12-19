"""Exercise the bounded q10 ladder with synthetic CPU-only point artifacts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mlx_atomistic.benchmarks import dft_mgo_eos_runner as runner
from mlx_atomistic.benchmarks.dft_mgo import _unsigned_workload
from mlx_atomistic.benchmarks.dft_mgo_eos import birch_murnaghan_energy

PROFILE = "q10-primitive-c40-k4"


@pytest.fixture
def cold_points(monkeypatch):
    manifest = _unsigned_workload(resources={}, source_sha256="0" * 64)
    manifest["workload_fingerprint"] = next(
        c["workload_fingerprint"]
        for c in runner.load_gth_transferability_contract()["candidates"]
        if c["candidate_id"] == "rocksalt-mgo-primitive-q10-q6-c40-k4"
    )
    monkeypatch.setattr(runner, "load_mgo_workload", lambda path: (manifest, {}))
    primary = runner.load_mgo_eos_references()["references"]["all_electron_average"]
    reference = runner.reference_fit(primary)
    calls = []

    def bounded(*, point_root, report_path, profile, volume_index, **options):
        assert options["initial_density_path"] is None
        assert options["memory_limit_bytes"] == 40_000_000_000
        assert options["timeout_seconds"] == 1800.0
        calls.append((profile, volume_index))
        point = runner._plan_spec(manifest, profile, volume_index)
        energy = birch_murnaghan_energy(
            point["lattice_constant_angstrom"] ** 3 / 8,
            -200.0,
            reference["equilibrium_volume_angstrom3_per_atom"],
            reference["bulk_modulus_ev_angstrom3"],
            reference["bulk_derivative"],
        )
        energy_hartree = float(energy) * 2 / runner.HARTREE_TO_EV
        reduced = profile == PROFILE
        density = runner.save_density_artifact(report_path, np.zeros((36,) * 3, np.float32))
        report = {
            "schema_version": runner.POINT_SCHEMA,
            "point": point,
            "status": "ok",
            "numerical_passed": True,
            "method": {
                "atoms": 2,
                "symbols": ["Mg", "O"],
                "electrons": 16,
                "bands": 8,
                "functional": "PBE-PW92",
                "occupation": "zero-temperature fixed occupations",
                "cell_representation": "primitive",
                "pseudopotential_mode": "q10",
                "pseudopotentials": ["Mg GTH-PBE-q10", "O GTH-PBE-q6"],
                "kpoint_sampling": "full_cubic_point_group" if reduced else "full_mesh",
                "point_group_density_reconstruction": reduced,
                "system_fingerprint": str(volume_index) * 64,
            },
            "result": {
                "total_energy_hartree": energy_hartree,
                "density_artifact": density,
                "explicit_kpoint_count": 8 if reduced else 64,
                "converged": True,
                "scf_iterations": 15,
                "final_iteration": {
                    "iteration": 15,
                    "orbital_residual_source": "direct_operator",
                    "max_orbital_residual": 2e-6,
                    "total_energy_hartree": energy_hartree,
                },
                "maximum_orbital_residual": 2e-6,
                "density_residual": 1e-7,
                "energy_delta_hartree": -1e-7,
                "electron_count_error": 1e-7,
                "maximum_orthonormality_error": 1e-7,
                "elapsed_wall_seconds": 2.0,
            },
        }
        trace = {
            "bounded_process_peak_physical_bytes": 1_000_000_000,
            "bounded_process_returncode": 0,
            "bounded_process_timed_out": False,
            "bounded_process_exceeded": False,
            "bounded_process_limit_bytes": options["memory_limit_bytes"],
            "bounded_process_timeout_seconds": options["timeout_seconds"],
        }
        runner.write_atomic(report_path, report)
        runner.write_atomic(point_root / "memory.json", trace)
        return True, None, None

    monkeypatch.setattr(runner, "run_bounded_point_subprocess", bounded)
    return manifest, calls, reference


def _run(tmp_path):
    report = runner.run_mgo_q10_eos_validation(manifest_path=tmp_path / "m.json", out=tmp_path)
    assert json.loads((tmp_path / "report.json").read_text()) == report
    return report


def test_cold_primitive_curve_recovers_per_atom_fit_and_resumes(tmp_path, cold_points):
    _, calls, reference = cold_points
    report = _run(tmp_path)
    assert calls == [(PROFILE, 3), (PROFILE + "-full", 3)] + [
        (PROFILE, i) for i in (2, 4, 1, 5, 0, 6)
    ]
    assert report["admitted"] and report["point_group_oracle"]["passed"]
    assert len(set(report["point_fingerprints"])) == 8
    assert report["accepted_workload"]["atom_count"] == 2
    fit = report["selected_fit"]
    assert fit["energy0_ev_per_atom"] == pytest.approx(-200.0)
    for key, value in reference.items():
        assert fit[key] == pytest.approx(value, rel=1e-4)
    assert _run(tmp_path) == report
    assert len(calls) == 8


@pytest.mark.parametrize(
    ("filename", "section", "key", "value"),
    [
        ("report.json", "point", "point_fingerprint", "old"),
        ("report.json", "point", "initial_density_sha256", "seed"),
        ("report.json", "method", "atoms", 8),
        ("report.json", "result", "converged", False),
        ("report.json", "result", "maximum_orbital_residual", 2.01e-6),
        ("report.json", "result", "scf_iterations", 80),
        ("memory.json", None, "bounded_process_peak_physical_bytes", 40_000_000_001),
        ("memory.json", None, "bounded_process_timed_out", True),
    ],
)
def test_q10_rechecks_cold_point_evidence(tmp_path, cold_points, filename, section, key, value):
    manifest, calls, _ = cold_points
    runner._run_bounded_point(
        manifest_path=tmp_path / "m.json",
        output=tmp_path,
        spec=runner._plan_spec(manifest, PROFILE, 3),
    )
    path = tmp_path / "points" / PROFILE / "v3" / filename
    saved = json.loads(path.read_text())
    (saved if section is None else saved[section])[key] = value
    if key == "scf_iterations":
        saved["result"]["final_iteration"]["iteration"] = value
    if key == "maximum_orbital_residual":
        saved["result"]["final_iteration"]["max_orbital_residual"] = value
    runner.write_atomic(path, saved)
    report = _run(tmp_path)
    assert not report["admitted"] and not report["validation_complete"]
    assert report["blockers"] == [f"invalid_q10_point:{PROFILE}:v3"]
    assert calls == [(PROFILE, 3)]


def test_q10_central_oracle_blocks_before_curve(tmp_path, cold_points):
    manifest, calls, _ = cold_points
    profile = PROFILE + "-full"
    report, _ = runner._run_bounded_point(
        manifest_path=tmp_path / "m.json",
        output=tmp_path,
        spec=runner._plan_spec(manifest, profile, 3),
    )
    report["result"]["total_energy_hartree"] += 1.2e-4
    report["result"]["final_iteration"]["total_energy_hartree"] += 1.2e-4
    runner.write_atomic(tmp_path / "points" / profile / "v3" / "report.json", report)
    failed = _run(tmp_path)
    assert failed["blockers"] == ["q10_point_group_oracle_failed"]
    assert failed["detail"]["oracle"]["metrics"]["energy_abs_hartree_per_atom"] == pytest.approx(
        6e-5
    )
    assert len(calls) == 2


def test_q10_does_not_inherit_q2_bulk_derivative_exception(tmp_path, cold_points):
    _, _, reference = cold_points
    reference["bulk_derivative"] *= 0.8
    failed = _run(tmp_path)
    assert failed["failed_strict_metrics"] == ["bulk_derivative_relative"]
    assert failed["known_residual_deviations"] == []
    assert not failed["admitted"] and not failed["validation_complete"]
    assert not failed["accepted_workload"]


def test_q10_rejects_unregistered_workload_before_execution(tmp_path, cold_points):
    manifest, calls, _ = cold_points
    manifest["workload_fingerprint"] = "a" * 64
    with pytest.raises(ValueError, match="registered candidate"):
        _run(tmp_path)
    assert calls == []


def test_q10_cli_reports_failed_reference_gate(tmp_path, cold_points, capsys):
    from mlx_atomistic.benchmarks.dft_mgo import main

    _, _, reference = cold_points
    reference["bulk_derivative"] *= 0.8
    with pytest.raises(SystemExit) as error:
        main(
            [
                "validate-q10-eos",
                "--manifest",
                str(tmp_path / "m.json"),
                "--out",
                str(tmp_path),
                "--json",
            ]
        )
    assert error.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["failed_strict_metrics"] == ["bulk_derivative_relative"]
    assert result == json.loads((tmp_path / "report.json").read_text())
