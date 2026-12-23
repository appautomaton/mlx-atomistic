"""CPU-only tests for scripts/compare_mgo_120g80_control.py."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import compare_mgo_120g80_control as cmp_ctrl  # noqa: E402

from mlx_atomistic.benchmarks.dft_eos import HARTREE_TO_EV  # noqa: E402
from mlx_atomistic.benchmarks.dft_gth_transferability import (  # noqa: E402
    build_gth_transferability_report,
)

LATTICE_ANG = {
    3: 4.254250040100746,
    4: 4.282424702512432,
    5: 4.310233434330437,
}
LATTICE_BOHR = {
    3: 8.039367445008391,
    4: 8.09260984064371,
    5: 8.145160727676044,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_point_payload(
    prefix: str,
    volume_index: int,
    cutoff_hartree: float,
    fft_dim: int,
    energy_ha: float,
) -> dict[str, Any]:
    bound = 56.0 if cutoff_hartree == 120.0 else 65.0
    basis_base = 8100 if cutoff_hartree == 120.0 else 12500
    basis_size = basis_base + volume_index * 100
    return {
        "evidence": "project-derived",
        "device": "cpu-numpy-scipy-complex128",
        "initial_guess": "cold-uniform-density-kinetic-orbitals",
        "thread_env": {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "MLX_ATOMISTIC_DEVICE": "cpu",
        },
        "profile": f"cpu-c128-primitive-{prefix}",
        "volume_index": volume_index,
        "lattice_constant_angstrom": LATTICE_ANG[volume_index],
        "lattice_constant_bohr": LATTICE_BOHR[volume_index],
        "cutoff_hartree": cutoff_hartree,
        "fft_shape": [fft_dim, fft_dim, fft_dim],
        "explicit_kpoint_count": 8,
        "basis_sizes": [basis_size + i for i in range(8)],
        "aliasing_check": {
            "non_aliasing_bound_4r": bound,
            "non_aliasing_margin": float(fft_dim) - bound,
            "non_aliasing_ok": True,
            "max_abs_integer_g": 14 if cutoff_hartree == 120.0 else 16,
            "density_conv_min_grid": 57 if cutoff_hartree == 120.0 else 65,
            "density_conv_ok": True,
        },
        "potential_stats": {
            "v_eff_min": -46.2,
            "v_eff_max": 0.17,
            "v_eff_rms": 1.60,
        },
        "converged": True,
        "scf_iterations": 20,
        "total_energy_hartree": energy_ha,
        "density_residual": 5e-7,
        "energy_delta_hartree": -2e-10,
        "all_finite": True,
        "max_orbital_residual": 1.9e-6,
        "max_orthonormality_error": 2e-14,
        "raw_target_electron_count": 16.0 + 1e-14,
        "raw_electron_count_error": 1e-14,
        "electron_count_error": 2e-15,
        "total_h_vector_applies": 4800,
        "timings_seconds": {
            "total_wall": 40.0 + volume_index,
            "mean_per_iteration": 2.0,
        },
        "memory": {
            "peak_rss_bytes": 1_300_000_000,
            "tracemalloc_peak_bytes": 600_000_000,
        },
    }


def _make_bounded_payload() -> dict[str, Any]:
    return {
        "bounded_process_exceeded": False,
        "bounded_process_limit_bytes": 8_000_000_000,
        "bounded_process_orphans_terminated": 0,
        "bounded_process_peak_physical_bytes": 1_200_000_000,
        "bounded_process_returncode": 0,
        "bounded_process_timed_out": False,
        "bounded_process_timeout_seconds": 300.0,
        "memory_trace_summary": {
            "peak_physical_bytes": 1_200_000_000,
            "plateau_evaluated": True,
            "plateau_passed": True,
        },
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_archive_sha256sums(archive_dir: Path) -> Path:
    lines: list[str] = []
    for path in sorted(archive_dir.iterdir()):
        if path.name == "SHA256SUMS" or not path.is_file():
            continue
        lines.append(f"{_sha256_bytes(path.read_bytes())}  ./{archive_dir.name}/{path.name}")
    sums_path = archive_dir.parent / "SHA256SUMS"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def _build_synthetic_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    archive_dir = tmp_path / "archive" / "probe"
    control_dir = tmp_path / "control"
    hash_base = tmp_path / "repo"
    archive_dir.mkdir(parents=True)
    control_dir.mkdir(parents=True)
    (hash_base / "scripts").mkdir(parents=True)

    ha_per_mev_atom = 2.0 / (HARTREE_TO_EV * 1000.0)
    energies = {
        "c120-g72": {
            3: -79.000000,
            4: -79.000000 - 4.0 * ha_per_mev_atom,
            5: -79.000000 - 12.0 * ha_per_mev_atom,
        },
        "c120-g80": {
            3: -79.000000 - 1.0 * ha_per_mev_atom,
            4: -79.000000 - 1.0 * ha_per_mev_atom - 3.5 * ha_per_mev_atom,
            5: -79.000000 - 1.0 * ha_per_mev_atom - 10.5 * ha_per_mev_atom,
        },
        "c160-g80": {
            3: -79.000000 - 100.0 * ha_per_mev_atom,
            4: -79.000000 - 100.0 * ha_per_mev_atom + 2.5 * ha_per_mev_atom,
            5: -79.000000 - 100.0 * ha_per_mev_atom + 3.0 * ha_per_mev_atom,
        },
    }

    for spec in cmp_ctrl.SERIES_SPECS:
        target_dir = archive_dir if spec.source == "archive" else control_dir
        for volume in cmp_ctrl.VOLUMES:
            stem = f"{spec.prefix}-v{volume}"
            _write_json(
                target_dir / f"{stem}.json",
                _make_point_payload(
                    spec.prefix,
                    volume,
                    spec.cutoff_hartree,
                    spec.fft_shape[0],
                    energies[spec.prefix][volume],
                ),
            )
            _write_json(target_dir / f"{stem}.bounded.log", _make_bounded_payload())

    _write_archive_sha256sums(archive_dir)

    script_file = hash_base / "scripts" / "diagnose_mgo_operator_isolation.py"
    script_file.write_text("# synthetic source\n", encoding="utf-8")
    source_hashes = control_dir / "source-hashes.txt"
    source_hashes.write_text(
        f"{_sha256_bytes(script_file.read_bytes())}  scripts/diagnose_mgo_operator_isolation.py\n",
        encoding="utf-8",
    )
    return archive_dir, control_dir, hash_base


def test_compare_synthetic_happy_path_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    archive_dir, control_dir, hash_base = _build_synthetic_fixture(tmp_path)
    out_path = tmp_path / "out" / "report.json"

    exit_code = cmp_ctrl.main(
        [
            "--archive-dir",
            str(archive_dir),
            "--control-dir",
            str(control_dir),
            "--hash-base-dir",
            str(hash_base),
            "--json",
            "--out",
            str(out_path),
        ]
    )
    assert exit_code == 0
    stdout_report = json.loads(capsys.readouterr().out)
    file_report = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_report == file_report
    assert stdout_report["verification_passed"] is True

    # Isolated shift math checks.
    grid_only = stdout_report["comparisons"]["grid_only"]
    cutoff_only = stdout_report["comparisons"]["cutoff_only"]
    total = stdout_report["comparisons"]["confounded_total"]

    assert grid_only["e_v3_shift_mev_per_atom"] == pytest.approx(-1.0, abs=1e-6)
    assert grid_only["v4_minus_v3_shift_mev_per_atom"] == pytest.approx(0.5, abs=1e-6)
    assert grid_only["v5_minus_v3_shift_mev_per_atom"] == pytest.approx(1.5, abs=1e-6)
    assert grid_only["resource_heuristic_2mev_per_atom"]["is_locked_gate"] is False
    assert grid_only["resource_heuristic_2mev_per_atom"]["v4_minus_v3_within_heuristic"] is True

    assert cutoff_only["e_v3_shift_mev_per_atom"] == pytest.approx(-99.0, abs=1e-6)
    assert cutoff_only["v4_minus_v3_shift_mev_per_atom"] == pytest.approx(6.0, abs=1e-6)
    assert cutoff_only["v5_minus_v3_shift_mev_per_atom"] == pytest.approx(13.5, abs=1e-6)
    assert cutoff_only["resource_heuristic_2mev_per_atom"]["v4_minus_v3_within_heuristic"] is False

    assert total["e_v3_shift_mev_per_atom"] == pytest.approx(-100.0, abs=1e-6)
    assert total["v4_minus_v3_shift_mev_per_atom"] == pytest.approx(6.5, abs=1e-6)
    assert total["v5_minus_v3_shift_mev_per_atom"] == pytest.approx(15.0, abs=1e-6)
    for residual in stdout_report["comparisons"]["additivity_residual_mev_per_atom"].values():
        assert abs(residual) < 1e-12

    # Reference curvature and non-conflation notes.
    ae = stdout_report["acwf_ae_pbe_reference_curvature"]
    assert ae["v4_minus_v3_mev_per_atom"] == pytest.approx(1.730729, abs=1e-6)
    assert ae["v5_minus_v3_mev_per_atom"] == pytest.approx(6.698226, abs=1e-6)
    assert stdout_report["gate_notes"]["resource_heuristic_is_locked_gate"] is False
    assert stdout_report["gate_notes"]["locked_delta_gate_mev_per_atom"] == 3.0

    # Phase 7 blockers come live from dft_gth_transferability.
    expected_p7 = build_gth_transferability_report()
    assert stdout_report["phase7_transferability"]["blockers"] == expected_p7["blockers"]
    assert stdout_report["phase7_transferability"]["production_envelope_verified"] is False

    # Plain-text formatter works cleanly.
    text = cmp_ctrl.format_report_text(stdout_report)
    assert "resource heuristic, not a locked gate" in text
    assert "never compare to 3 meV/atom Delta gate" in text


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda d: d.update({"total_energy_hartree": float("nan")}), "must be finite"),
        (lambda d: d.update({"total_energy_hartree": float("inf")}), "must be finite"),
        (lambda d: d.update({"raw_electron_count_error": float("nan")}), "must be finite"),
        (lambda d: d.update({"raw_electron_count_error": 1e-3}), "raw_electron_count_error"),
        (lambda d: d.update({"raw_electron_count_error": -1e-12}), "raw_electron_count_error"),
        (lambda d: d.update({"raw_electron_count_error": True}), "must be numeric"),
        (lambda d: d.update({"converged": False}), "converged must be True"),
        (lambda d: d.update({"all_finite": False}), "all_finite must be True"),
        (lambda d: d.update({"max_orbital_residual": 3e-6}), "max_orbital_residual"),
        (lambda d: d.update({"max_orthonormality_error": 5e-4}), "max_orthonormality_error"),
        (lambda d: d.update({"density_residual": 2e-6}), "density_residual"),
        (lambda d: d.update({"energy_delta_hartree": 1e-5}), "energy_delta_hartree"),
        (lambda d: d.update({"fft_shape": [72, 72, 72]}), "fft_shape mismatch"),
        (lambda d: d.update({"cutoff_hartree": 160.0}), "cutoff_hartree mismatch"),
        (
            lambda d: d["aliasing_check"].update({"non_aliasing_ok": False}),
            "non_aliasing_ok must be True",
        ),
        (
            lambda d: d["aliasing_check"].update({"density_conv_ok": False}),
            "density_conv_ok must be True",
        ),
        (
            lambda d: d["aliasing_check"].update(
                {"non_aliasing_bound_4r": 80.5, "non_aliasing_margin": -0.5}
            ),
            "non-aliasing bound violated",
        ),
        (
            lambda d: d["aliasing_check"].update({"non_aliasing_margin": 10.0}),
            "non_aliasing_margin",
        ),
        (
            lambda d: d["aliasing_check"].update({"density_conv_min_grid": 81}),
            "density_conv_min_grid",
        ),
    ],
)
def test_fail_closed_point_rejections(tmp_path: Path, mutator: Any, match: str):
    archive_dir, control_dir, hash_base = _build_synthetic_fixture(tmp_path)
    target = control_dir / "c120-g80-v3.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    mutator(payload)
    target.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        cmp_ctrl.compare_mgo_120g80_control(
            archive_dir,
            control_dir,
            hash_base_dir=hash_base,
        )


def test_missing_point_and_bounded_log_failures(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    archive_dir, control_dir, hash_base = _build_synthetic_fixture(tmp_path)
    (control_dir / "c120-g80-v5.json").unlink()

    exit_code = cmp_ctrl.main(
        [
            "--archive-dir",
            str(archive_dir),
            "--control-dir",
            str(control_dir),
            "--hash-base-dir",
            str(hash_base),
            "--json",
        ]
    )
    assert exit_code == 1
    err = json.loads(capsys.readouterr().err)
    assert err["verification_passed"] is False
    assert "missing file" in err["error"]

    # Restore point and break plateau_passed.
    tmp_sub = tmp_path / "case2"
    archive_dir2, control_dir2, hash_base2 = _build_synthetic_fixture(tmp_sub)
    bounded_path = control_dir2 / "c120-g80-v4.bounded.log"
    bounded = json.loads(bounded_path.read_text(encoding="utf-8"))
    bounded["memory_trace_summary"]["plateau_passed"] = False
    _write_json(bounded_path, bounded)

    with pytest.raises(ValueError, match="plateau_passed must be True"):
        cmp_ctrl.compare_mgo_120g80_control(
            archive_dir2,
            control_dir2,
            hash_base_dir=hash_base2,
        )


def test_cross_series_and_hash_failures(tmp_path: Path):
    # Basis size mismatch between c120-g72 and c120-g80.
    archive_dir, control_dir, hash_base = _build_synthetic_fixture(tmp_path / "basis")
    ctrl_v3 = control_dir / "c120-g80-v3.json"
    payload = json.loads(ctrl_v3.read_text(encoding="utf-8"))
    payload["basis_sizes"][0] += 1
    _write_json(ctrl_v3, payload)
    with pytest.raises(ValueError, match="basis_sizes differ"):
        cmp_ctrl.compare_mgo_120g80_control(
            archive_dir,
            control_dir,
            hash_base_dir=hash_base,
        )

    # Archive SHA256SUMS mismatch.
    archive_dir2, control_dir2, hash_base2 = _build_synthetic_fixture(tmp_path / "arch_hash")
    arch_v3 = archive_dir2 / "c120-g72-v3.json"
    arch_payload = json.loads(arch_v3.read_text(encoding="utf-8"))
    arch_payload["scf_iterations"] += 1
    _write_json(arch_v3, arch_payload)
    with pytest.raises(ValueError, match="archive SHA-256 mismatch"):
        cmp_ctrl.compare_mgo_120g80_control(
            archive_dir2,
            control_dir2,
            hash_base_dir=hash_base2,
        )

    # Control source-hashes.txt mismatch.
    archive_dir3, control_dir3, hash_base3 = _build_synthetic_fixture(tmp_path / "src_hash")
    (hash_base3 / "scripts" / "diagnose_mgo_operator_isolation.py").write_text(
        "# tampered\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="control source hash mismatch"):
        cmp_ctrl.compare_mgo_120g80_control(
            archive_dir3,
            control_dir3,
            hash_base_dir=hash_base3,
        )


@pytest.mark.data
def test_repo_relative_archive_read_only_if_present():
    repo_root = Path(__file__).resolve().parents[1]
    archive_dir = repo_root / "results" / "archive-a6f1022" / "mgo-iso-cutoff-probe-a6f1022"
    if not archive_dir.is_dir():
        pytest.skip("local gitignored archive not present in this checkout")

    stems: list[str] = []
    for spec in cmp_ctrl.SERIES_SPECS:
        if spec.source != "archive":
            continue
        for volume in cmp_ctrl.VOLUMES:
            verified = cmp_ctrl.verify_point_artifact(archive_dir, spec, volume)
            assert verified["converged"] is True
            assert verified["all_finite"] is True
            assert verified["aliasing_check"]["non_aliasing_ok"] is True
            assert verified["bounded"]["plateau_passed"] is True
            stems.append(verified["stem"])

    sums = cmp_ctrl.verify_archive_sha256sums(archive_dir, stems)
    assert sums["all_verified"] is True
    assert sums["verified_file_count"] == 24
