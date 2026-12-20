"""Verify and compare MgO q10 120/80^3 control against 120/72^3 and 160/80^3."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlx_atomistic.benchmarks.dft_eos import HARTREE_TO_EV, birch_murnaghan_energy
from mlx_atomistic.benchmarks.dft_gth_transferability import (
    build_gth_transferability_report,
)
from mlx_atomistic.benchmarks.dft_mgo_eos import load_mgo_eos_references

DEFAULT_ARCHIVE_DIR = Path(
    "/Users/ac/dev/ai/science/mlx-atomistic/results/archive-a6f1022/mgo-iso-cutoff-probe-a6f1022"
)
DEFAULT_CONTROL_DIR = Path(
    "/Users/ac/dev/ai/science/mlx-atomistic/results/mgo-120g80-control-824e991"
)
DEFAULT_DEVICE = "cpu-numpy-scipy-complex128"
DEFAULT_INITIAL_GUESS = "cold-uniform-density-kinetic-orbitals"
DEFAULT_EXPLICIT_KPOINTS = 8
VOLUMES = (3, 4, 5)
EXPECTED_LATTICE_TOL = 1e-12
LOCKED_DELTA_GATE_MEV_PER_ATOM = 3.0
RESOURCE_HEURISTIC_MEV_PER_ATOM = 2.0

# Locked numerical tolerances from workload-v2/manifest.json.
DEFAULT_MAX_RAW_NE_ERR = 1e-4
DEFAULT_MAX_ORTHO_ERR = 1e-4
DEFAULT_MAX_ORBITAL_RESIDUAL = 2e-6
DEFAULT_MAX_DENSITY_RESIDUAL = 1e-6
DEFAULT_MAX_ENERGY_DELTA_HA = 8e-6
DEFAULT_MAX_SCF_ITERATIONS = 80


@dataclass(frozen=True)
class SeriesSpec:
    """Expected identity of one three-volume MgO CPU complex128 series."""

    name: str
    prefix: str
    source: str
    cutoff_hartree: float
    fft_shape: tuple[int, int, int]


SERIES_SPECS: tuple[SeriesSpec, ...] = (
    SeriesSpec("c120_g72", "c120-g72", "archive", 120.0, (72, 72, 72)),
    SeriesSpec("c120_g80", "c120-g80", "control", 120.0, (80, 80, 80)),
    SeriesSpec("c160_g80", "c160-g80", "archive", 160.0, (80, 80, 80)),
)


@dataclass(frozen=True)
class VerificationThresholds:
    """Numerical thresholds applied fail-closed to every SCF artifact."""

    max_raw_ne_err: float = DEFAULT_MAX_RAW_NE_ERR
    max_ortho_err: float = DEFAULT_MAX_ORTHO_ERR
    max_orbital_residual: float = DEFAULT_MAX_ORBITAL_RESIDUAL
    max_density_residual: float = DEFAULT_MAX_DENSITY_RESIDUAL
    max_energy_delta_ha: float = DEFAULT_MAX_ENERGY_DELTA_HA
    max_scf_iterations: int = DEFAULT_MAX_SCF_ITERATIONS


DEFAULT_THRESHOLDS = VerificationThresholds()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{label}: missing file {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label}: invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label}: expected JSON object in {path}")
    return payload


def _require_bool(obj: Mapping[str, Any], key: str, expected: bool, label: str) -> bool:
    value = obj.get(key)
    if type(value) is not bool or value is not expected:
        raise ValueError(f"{label}: {key} must be {expected}, got {value!r}")
    return value


def _require_finite_float(obj: Mapping[str, Any], key: str, label: str) -> float:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: {key} must be numeric, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label}: {key} must be finite, got {value!r}")
    return result


def _require_int(
    obj: Mapping[str, Any],
    key: str,
    label: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    exact: int | None = None,
) -> int:
    value = obj.get(key)
    if type(value) is not int:
        raise ValueError(f"{label}: {key} must be int, got {value!r}")
    if exact is not None and value != exact:
        raise ValueError(f"{label}: {key} must be {exact}, got {value}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label}: {key} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label}: {key} must be <= {maximum}, got {value}")
    return value


def _require_nonempty_str(obj: Mapping[str, Any], key: str, label: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: {key} must be a non-empty string, got {value!r}")
    return value


def _require_mapping(obj: Mapping[str, Any], key: str, label: str) -> Mapping[str, Any]:
    value = obj.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{label}: {key} must be an object, got {type(value).__name__}")
    return value


def _verify_bounded_log(path: Path, label: str) -> dict[str, Any]:
    payload = _load_json_object(path, f"{label}.bounded")
    _require_bool(payload, "bounded_process_exceeded", False, f"{label}.bounded")
    _require_bool(payload, "bounded_process_timed_out", False, f"{label}.bounded")
    returncode = _require_int(
        payload,
        "bounded_process_returncode",
        f"{label}.bounded",
        exact=0,
    )
    peak_physical = _require_int(
        payload,
        "bounded_process_peak_physical_bytes",
        f"{label}.bounded",
        minimum=1,
    )
    mem_summary = _require_mapping(payload, "memory_trace_summary", f"{label}.bounded")
    plateau_evaluated = _require_bool(
        mem_summary,
        "plateau_evaluated",
        True,
        f"{label}.bounded.memory_trace_summary",
    )
    plateau_passed = _require_bool(
        mem_summary,
        "plateau_passed",
        True,
        f"{label}.bounded.memory_trace_summary",
    )
    summary_peak = _require_int(
        mem_summary,
        "peak_physical_bytes",
        f"{label}.bounded.memory_trace_summary",
        minimum=1,
    )
    return {
        "path": str(path),
        "returncode": returncode,
        "peak_physical_bytes": peak_physical,
        "summary_peak_physical_bytes": summary_peak,
        "plateau_evaluated": plateau_evaluated,
        "plateau_passed": plateau_passed,
    }


def verify_point_artifact(
    directory: Path,
    spec: SeriesSpec,
    volume_index: int,
    thresholds: VerificationThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Validate one SCF point JSON and its bounded process log fail-closed."""

    stem = f"{spec.prefix}-v{volume_index}"
    label = f"{spec.source}:{stem}"
    json_path = directory / f"{stem}.json"
    bounded_path = directory / f"{stem}.bounded.log"
    payload = _load_json_object(json_path, label)

    evidence = _require_nonempty_str(payload, "evidence", label)
    device = _require_nonempty_str(payload, "device", label)
    if device != DEFAULT_DEVICE:
        raise ValueError(f"{label}: expected device {DEFAULT_DEVICE!r}, got {device!r}")
    initial_guess = _require_nonempty_str(payload, "initial_guess", label)
    if initial_guess != DEFAULT_INITIAL_GUESS:
        raise ValueError(
            f"{label}: expected initial_guess {DEFAULT_INITIAL_GUESS!r}, got {initial_guess!r}"
        )

    obs_volume = _require_int(payload, "volume_index", label, exact=volume_index)
    cutoff = _require_finite_float(payload, "cutoff_hartree", label)
    if cutoff != spec.cutoff_hartree:
        raise ValueError(
            f"{label}: cutoff_hartree mismatch, expected {spec.cutoff_hartree}, got {cutoff}"
        )

    raw_fft_shape = payload.get("fft_shape")
    if (
        not isinstance(raw_fft_shape, list)
        or len(raw_fft_shape) != 3
        or any(type(dim) is not int or dim <= 0 for dim in raw_fft_shape)
    ):
        raise ValueError(f"{label}: fft_shape must be 3 positive ints, got {raw_fft_shape!r}")
    fft_shape = tuple(raw_fft_shape)
    if fft_shape != spec.fft_shape:
        raise ValueError(
            f"{label}: fft_shape mismatch, expected {list(spec.fft_shape)}, got {list(fft_shape)}"
        )

    lattice_ang = _require_finite_float(payload, "lattice_constant_angstrom", label)
    lattice_bohr = _require_finite_float(payload, "lattice_constant_bohr", label)
    if lattice_ang <= 0.0 or lattice_bohr <= 0.0:
        raise ValueError(f"{label}: lattice constants must be positive")

    kpoint_count = _require_int(
        payload,
        "explicit_kpoint_count",
        label,
        exact=DEFAULT_EXPLICIT_KPOINTS,
    )
    basis_sizes = payload.get("basis_sizes")
    if (
        not isinstance(basis_sizes, list)
        or len(basis_sizes) != kpoint_count
        or any(type(size) is not int or size <= 0 for size in basis_sizes)
    ):
        raise ValueError(
            f"{label}: basis_sizes must have {kpoint_count} positive ints, got {basis_sizes!r}"
        )

    _require_bool(payload, "converged", True, label)
    _require_bool(payload, "all_finite", True, label)
    scf_iterations = _require_int(
        payload,
        "scf_iterations",
        label,
        minimum=1,
        maximum=thresholds.max_scf_iterations,
    )

    total_energy_ha = _require_finite_float(payload, "total_energy_hartree", label)
    density_residual = _require_finite_float(payload, "density_residual", label)
    if density_residual < 0.0 or density_residual > thresholds.max_density_residual:
        raise ValueError(
            f"{label}: density_residual {density_residual:.3e} outside "
            f"[0, {thresholds.max_density_residual:.3e}]"
        )
    energy_delta_ha = _require_finite_float(payload, "energy_delta_hartree", label)
    if abs(energy_delta_ha) > thresholds.max_energy_delta_ha:
        raise ValueError(
            f"{label}: |energy_delta_hartree| {abs(energy_delta_ha):.3e} exceeds "
            f"{thresholds.max_energy_delta_ha:.3e}"
        )
    max_orb_res = _require_finite_float(payload, "max_orbital_residual", label)
    if max_orb_res < 0.0 or max_orb_res > thresholds.max_orbital_residual:
        raise ValueError(
            f"{label}: max_orbital_residual {max_orb_res:.3e} outside "
            f"[0, {thresholds.max_orbital_residual:.3e}]"
        )
    max_ortho_err = _require_finite_float(payload, "max_orthonormality_error", label)
    if max_ortho_err < 0.0 or max_ortho_err > thresholds.max_ortho_err:
        raise ValueError(
            f"{label}: max_orthonormality_error {max_ortho_err:.3e} outside "
            f"[0, {thresholds.max_ortho_err:.3e}]"
        )
    raw_ne = _require_finite_float(payload, "raw_target_electron_count", label)
    if raw_ne <= 0.0:
        raise ValueError(f"{label}: raw_target_electron_count must be positive, got {raw_ne!r}")
    raw_ne_err = _require_finite_float(payload, "raw_electron_count_error", label)
    if raw_ne_err < 0.0 or raw_ne_err > thresholds.max_raw_ne_err:
        raise ValueError(
            f"{label}: raw_electron_count_error {raw_ne_err:.3e} outside "
            f"[0, {thresholds.max_raw_ne_err:.3e}]"
        )
    ne_err = _require_finite_float(payload, "electron_count_error", label)
    if ne_err < 0.0 or ne_err > thresholds.max_raw_ne_err:
        raise ValueError(
            f"{label}: electron_count_error {ne_err:.3e} outside "
            f"[0, {thresholds.max_raw_ne_err:.3e}]"
        )

    pot = _require_mapping(payload, "potential_stats", label)
    v_eff_min = _require_finite_float(pot, "v_eff_min", f"{label}.potential_stats")
    v_eff_max = _require_finite_float(pot, "v_eff_max", f"{label}.potential_stats")
    v_eff_rms = _require_finite_float(pot, "v_eff_rms", f"{label}.potential_stats")
    if v_eff_min > v_eff_max or v_eff_rms < 0.0:
        raise ValueError(f"{label}: invalid potential_stats ordering/sign")

    aliasing = _require_mapping(payload, "aliasing_check", label)
    _require_bool(aliasing, "non_aliasing_ok", True, f"{label}.aliasing_check")
    _require_bool(aliasing, "density_conv_ok", True, f"{label}.aliasing_check")
    bound_4r = _require_finite_float(aliasing, "non_aliasing_bound_4r", f"{label}.aliasing_check")
    margin = _require_finite_float(aliasing, "non_aliasing_margin", f"{label}.aliasing_check")
    density_conv_min = _require_int(
        aliasing,
        "density_conv_min_grid",
        f"{label}.aliasing_check",
        minimum=1,
    )
    min_grid = min(fft_shape)
    if bound_4r <= 0.0 or margin <= 0.0 or min_grid <= bound_4r:
        raise ValueError(
            f"{label}: non-aliasing bound violated (min_grid={min_grid}, "
            f"bound_4r={bound_4r}, margin={margin})"
        )
    if abs(margin - (min_grid - bound_4r)) > 1e-9:
        raise ValueError(
            f"{label}: non_aliasing_margin {margin} disagrees with min_grid - bound_4r "
            f"({min_grid - bound_4r})"
        )
    if min_grid < density_conv_min:
        raise ValueError(
            f"{label}: min_grid {min_grid} < density_conv_min_grid {density_conv_min}"
        )

    timings = _require_mapping(payload, "timings_seconds", label)
    total_wall = _require_finite_float(timings, "total_wall", f"{label}.timings_seconds")
    mean_iter = _require_finite_float(timings, "mean_per_iteration", f"{label}.timings_seconds")
    if total_wall <= 0.0 or mean_iter < 0.0:
        raise ValueError(f"{label}: timings_seconds must be positive wall and non-negative mean")

    memory = _require_mapping(payload, "memory", label)
    peak_rss_bytes = _require_int(memory, "peak_rss_bytes", f"{label}.memory", minimum=1)
    tracemalloc_peak_bytes = _require_int(
        memory,
        "tracemalloc_peak_bytes",
        f"{label}.memory",
        minimum=0,
    )

    bounded = _verify_bounded_log(bounded_path, label)
    json_sha256 = _sha256_file(json_path)

    return {
        "stem": stem,
        "json_path": str(json_path),
        "json_sha256": json_sha256,
        "evidence": evidence,
        "device": device,
        "initial_guess": initial_guess,
        "thread_env": payload.get("thread_env"),
        "volume_index": obs_volume,
        "cutoff_hartree": cutoff,
        "fft_shape": list(fft_shape),
        "lattice_constant_angstrom": lattice_ang,
        "lattice_constant_bohr": lattice_bohr,
        "explicit_kpoint_count": kpoint_count,
        "basis_sizes": list(basis_sizes),
        "converged": True,
        "all_finite": True,
        "scf_iterations": scf_iterations,
        "total_energy_hartree": total_energy_ha,
        "density_residual": density_residual,
        "energy_delta_hartree": energy_delta_ha,
        "max_orbital_residual": max_orb_res,
        "max_orthonormality_error": max_ortho_err,
        "raw_target_electron_count": raw_ne,
        "raw_electron_count_error": raw_ne_err,
        "electron_count_error": ne_err,
        "potential_stats": {
            "v_eff_min": v_eff_min,
            "v_eff_max": v_eff_max,
            "v_eff_rms": v_eff_rms,
        },
        "aliasing_check": {
            "non_aliasing_bound_4r": bound_4r,
            "non_aliasing_margin": margin,
            "non_aliasing_ok": True,
            "density_conv_min_grid": density_conv_min,
            "density_conv_ok": True,
            "max_abs_integer_g": aliasing.get("max_abs_integer_g"),
        },
        "timings_seconds": {
            "total_wall": total_wall,
            "mean_per_iteration": mean_iter,
        },
        "memory": {
            "peak_rss_bytes": peak_rss_bytes,
            "tracemalloc_peak_bytes": tracemalloc_peak_bytes,
        },
        "bounded": bounded,
    }


def _parse_sha256_manifest(path: Path, label: str) -> dict[str, str]:
    if not path.is_file():
        raise ValueError(f"{label}: missing checksum file {path}")
    entries: dict[str, str] = {}
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"{label}: malformed line {line_no} in {path}: {raw_line!r}")
        digest, rel_path = parts[0], parts[1].strip()
        if not _is_sha256(digest):
            raise ValueError(f"{label}: invalid SHA-256 on line {line_no} in {path}: {digest!r}")
        if not rel_path:
            raise ValueError(f"{label}: empty path on line {line_no} in {path}")
        if rel_path in entries:
            raise ValueError(f"{label}: duplicate path {rel_path!r} in {path}")
        entries[rel_path] = digest
    if not entries:
        raise ValueError(f"{label}: empty checksum file {path}")
    return entries


def verify_archive_sha256sums(
    archive_dir: Path,
    stems: Sequence[str],
    sha256sums_path: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA256SUMS entries covering every selected archive artifact file."""

    resolved_archive = archive_dir.resolve()
    if sha256sums_path is None:
        local_sums = resolved_archive / "SHA256SUMS"
        parent_sums = resolved_archive.parent / "SHA256SUMS"
        if local_sums.is_file():
            sums_path = local_sums
        elif parent_sums.is_file():
            sums_path = parent_sums
        else:
            raise ValueError(
                f"archive SHA256SUMS not found in {resolved_archive} or {resolved_archive.parent}"
            )
    else:
        sums_path = sha256sums_path.resolve()

    sums_root = sums_path.parent
    manifest = _parse_sha256_manifest(sums_path, "archive SHA256SUMS")
    by_resolved: dict[Path, tuple[str, str]] = {
        (sums_root / rel).resolve(): (rel, digest) for rel, digest in manifest.items()
    }

    verified_files: list[dict[str, str]] = []
    for stem in stems:
        required_files = [
            resolved_archive / f"{stem}.json",
            resolved_archive / f"{stem}.bounded.log",
        ]
        optional_files = [
            resolved_archive / f"{stem}.memory.json",
            resolved_archive / f"{stem}.stdout.log",
        ]
        candidates = required_files + [path for path in optional_files if path.is_file()]
        for file_path in candidates:
            if not file_path.is_file():
                raise ValueError(f"archive artifact missing: {file_path}")
            entry = by_resolved.get(file_path.resolve())
            if entry is None:
                raise ValueError(
                    f"archive artifact not covered by SHA256SUMS ({sums_path}): {file_path}"
                )
            rel_name, expected_digest = entry
            actual_digest = _sha256_file(file_path)
            if actual_digest != expected_digest:
                raise ValueError(
                    f"archive SHA-256 mismatch for {rel_name}: "
                    f"expected {expected_digest}, got {actual_digest}"
                )
            verified_files.append(
                {
                    "path": rel_name,
                    "sha256": actual_digest,
                }
            )

    return {
        "sha256sums_path": str(sums_path),
        "verified_file_count": len(verified_files),
        "verified_files": verified_files,
        "all_verified": True,
    }


def verify_source_hashes(
    control_dir: Path,
    source_hashes_path: Path | None = None,
    hash_base_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify control-dir source-hashes.txt against on-disk source files."""

    resolved_control = control_dir.resolve()
    hashes_path = (
        source_hashes_path.resolve()
        if source_hashes_path is not None
        else resolved_control / "source-hashes.txt"
    )
    entries = _parse_sha256_manifest(hashes_path, "control source-hashes.txt")
    base_dir = (
        hash_base_dir.resolve()
        if hash_base_dir is not None
        else resolved_control.parent.parent
    )

    verified_entries: list[dict[str, str]] = []
    for rel_path, expected_digest in sorted(entries.items()):
        target = (base_dir / rel_path).resolve()
        if not target.is_file():
            raise ValueError(
                f"control source hash target missing under {base_dir}: {rel_path}"
            )
        actual_digest = _sha256_file(target)
        if actual_digest != expected_digest:
            raise ValueError(
                f"control source hash mismatch for {rel_path}: "
                f"expected {expected_digest}, got {actual_digest}"
            )
        verified_entries.append(
            {
                "path": rel_path,
                "expected_sha256": expected_digest,
                "actual_sha256": actual_digest,
                "status": "matched",
            }
        )

    return {
        "source_hashes_path": str(hashes_path),
        "hash_base_dir": str(base_dir),
        "entries": verified_entries,
        "all_verified": True,
    }


def _verify_cross_series_consistency(
    series_points: Mapping[str, dict[int, dict[str, Any]]],
) -> None:
    for volume_index in VOLUMES:
        ref = series_points["c120_g80"][volume_index]
        for series_name in ("c120_g72", "c160_g80"):
            other = series_points[series_name][volume_index]
            if (
                abs(
                    ref["lattice_constant_angstrom"]
                    - other["lattice_constant_angstrom"]
                )
                > EXPECTED_LATTICE_TOL
            ):
                raise ValueError(
                    f"volume v{volume_index}: lattice_constant_angstrom mismatch between "
                    f"c120_g80 and {series_name}"
                )
            if (
                abs(ref["lattice_constant_bohr"] - other["lattice_constant_bohr"])
                > EXPECTED_LATTICE_TOL
            ):
                raise ValueError(
                    f"volume v{volume_index}: lattice_constant_bohr mismatch between "
                    f"c120_g80 and {series_name}"
                )
        # Same cutoff and lattice constant must yield identical plane-wave basis sizes.
        if series_points["c120_g72"][volume_index]["basis_sizes"] != ref["basis_sizes"]:
            raise ValueError(
                f"volume v{volume_index}: basis_sizes differ between c120_g72 and c120_g80"
            )


def _compute_acwf_ae_pbe_curvature() -> dict[str, Any]:
    refs = load_mgo_eos_references()
    ae_ref = refs["references"]["all_electron_average"]
    atom_count = int(ae_ref["primitive_cell_atoms"])
    if atom_count != 2:
        raise ValueError(f"expected 2 atoms in MgO primitive cell, got {atom_count}")
    fit = ae_ref["fit"]
    v0 = float(fit["equilibrium_volume_angstrom3"])
    b0 = float(fit["bulk_modulus_ev_angstrom3"])
    bp = float(fit["bulk_derivative"])
    volume_factors = [float(v) for v in refs["protocol"]["volume_factors"]]
    e_v3 = float(birch_murnaghan_energy(v0 * volume_factors[3], 0.0, v0, b0, bp))
    e_v4 = float(birch_murnaghan_energy(v0 * volume_factors[4], 0.0, v0, b0, bp))
    e_v5 = float(birch_murnaghan_energy(v0 * volume_factors[5], 0.0, v0, b0, bp))
    return {
        "source": ae_ref["source"],
        "source_doi": ae_ref["source_doi"],
        "primitive_cell_atoms": atom_count,
        "volume_factors": {
            "v3": volume_factors[3],
            "v4": volume_factors[4],
            "v5": volume_factors[5],
        },
        "v4_minus_v3_mev_per_atom": ((e_v4 - e_v3) / atom_count) * 1000.0,
        "v5_minus_v3_mev_per_atom": ((e_v5 - e_v3) / atom_count) * 1000.0,
    }


def _summarize_series(
    points: Mapping[int, dict[str, Any]],
    ha_to_mev_per_atom: float,
    ae_ref: Mapping[str, Any],
) -> dict[str, Any]:
    e3 = points[3]["total_energy_hartree"]
    e4 = points[4]["total_energy_hartree"]
    e5 = points[5]["total_energy_hartree"]
    v4_v3 = (e4 - e3) * ha_to_mev_per_atom
    v5_v3 = (e5 - e3) * ha_to_mev_per_atom
    return {
        "cutoff_hartree": points[3]["cutoff_hartree"],
        "fft_shape": points[3]["fft_shape"],
        "energies_hartree": {"v3": e3, "v4": e4, "v5": e5},
        "v4_minus_v3_mev_per_atom": v4_v3,
        "v5_minus_v3_mev_per_atom": v5_v3,
        "diff_from_acwf_ae_pbe_curvature_mev_per_atom": {
            "v4_minus_v3": v4_v3 - float(ae_ref["v4_minus_v3_mev_per_atom"]),
            "v5_minus_v3": v5_v3 - float(ae_ref["v5_minus_v3_mev_per_atom"]),
        },
        "total_wall_seconds": sum(
            points[v]["timings_seconds"]["total_wall"] for v in VOLUMES
        ),
        "max_peak_rss_bytes": max(
            points[v]["memory"]["peak_rss_bytes"] for v in VOLUMES
        ),
        "max_bounded_peak_physical_bytes": max(
            points[v]["bounded"]["peak_physical_bytes"] for v in VOLUMES
        ),
        "max_raw_electron_count_error": max(
            points[v]["raw_electron_count_error"] for v in VOLUMES
        ),
        "max_orthonormality_error": max(
            points[v]["max_orthonormality_error"] for v in VOLUMES
        ),
        "max_orbital_residual": max(
            points[v]["max_orbital_residual"] for v in VOLUMES
        ),
        "min_non_aliasing_margin": min(
            points[v]["aliasing_check"]["non_aliasing_margin"] for v in VOLUMES
        ),
        "scf_iterations": {f"v{v}": points[v]["scf_iterations"] for v in VOLUMES},
    }


def _compute_shift(
    from_series: Mapping[str, Any],
    to_series: Mapping[str, Any],
    ha_to_mev_per_atom: float,
    label: str,
) -> dict[str, Any]:
    e3_shift = (
        to_series["energies_hartree"]["v3"] - from_series["energies_hartree"]["v3"]
    ) * ha_to_mev_per_atom
    v4_v3_shift = (
        to_series["v4_minus_v3_mev_per_atom"] - from_series["v4_minus_v3_mev_per_atom"]
    )
    v5_v3_shift = (
        to_series["v5_minus_v3_mev_per_atom"] - from_series["v5_minus_v3_mev_per_atom"]
    )
    return {
        "transition": label,
        "e_v3_shift_mev_per_atom": e3_shift,
        "e_v3_note": (
            "Single-point absolute energy offset. Never compare this value to "
            "the locked 3 meV/atom fitted Birch-Murnaghan Delta gate."
        ),
        "v4_minus_v3_shift_mev_per_atom": v4_v3_shift,
        "v5_minus_v3_shift_mev_per_atom": v5_v3_shift,
        "resource_heuristic_2mev_per_atom": {
            "threshold_mev_per_atom": RESOURCE_HEURISTIC_MEV_PER_ATOM,
            "is_locked_gate": False,
            "v4_minus_v3_within_heuristic": (
                abs(v4_v3_shift) <= RESOURCE_HEURISTIC_MEV_PER_ATOM
            ),
            "v5_minus_v3_within_heuristic": (
                abs(v5_v3_shift) <= RESOURCE_HEURISTIC_MEV_PER_ATOM
            ),
        },
    }


def compare_mgo_120g80_control(
    archive_dir: Path,
    control_dir: Path,
    *,
    archive_sha256sums: Path | None = None,
    control_source_hashes: Path | None = None,
    hash_base_dir: Path | None = None,
    thresholds: VerificationThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Verify saved archive and control runs and compute isolated comparisons."""

    series_points: dict[str, dict[int, dict[str, Any]]] = {}
    archive_stems: list[str] = []
    for spec in SERIES_SPECS:
        target_dir = archive_dir if spec.source == "archive" else control_dir
        series_points[spec.name] = {}
        for volume_index in VOLUMES:
            verified = verify_point_artifact(
                target_dir,
                spec,
                volume_index,
                thresholds=thresholds,
            )
            series_points[spec.name][volume_index] = verified
            if spec.source == "archive":
                archive_stems.append(verified["stem"])

    _verify_cross_series_consistency(series_points)

    archive_checksums = verify_archive_sha256sums(
        archive_dir,
        archive_stems,
        sha256sums_path=archive_sha256sums,
    )
    control_hashes = verify_source_hashes(
        control_dir,
        source_hashes_path=control_source_hashes,
        hash_base_dir=hash_base_dir,
    )

    optional_control_sums: dict[str, Any] | None = None
    control_sums_path = control_dir.resolve() / "SHA256SUMS"
    if control_sums_path.is_file():
        control_stems = [f"c120-g80-v{v}" for v in VOLUMES]
        optional_control_sums = verify_archive_sha256sums(
            control_dir,
            control_stems,
            sha256sums_path=control_sums_path,
        )

    ae_ref = _compute_acwf_ae_pbe_curvature()
    atom_count = int(ae_ref["primitive_cell_atoms"])
    ha_to_mev_per_atom = HARTREE_TO_EV * 1000.0 / float(atom_count)

    series_summaries = {
        spec.name: _summarize_series(series_points[spec.name], ha_to_mev_per_atom, ae_ref)
        for spec in SERIES_SPECS
    }

    grid_only = _compute_shift(
        series_summaries["c120_g72"],
        series_summaries["c120_g80"],
        ha_to_mev_per_atom,
        "120/72^3 -> 120/80^3 (grid-only)",
    )
    cutoff_only = _compute_shift(
        series_summaries["c120_g80"],
        series_summaries["c160_g80"],
        ha_to_mev_per_atom,
        "120/80^3 -> 160/80^3 (cutoff-only)",
    )
    confounded_total = _compute_shift(
        series_summaries["c120_g72"],
        series_summaries["c160_g80"],
        ha_to_mev_per_atom,
        "120/72^3 -> 160/80^3 (confounded total)",
    )

    decomp_residual = {
        field: confounded_total[field] - (grid_only[field] + cutoff_only[field])
        for field in (
            "e_v3_shift_mev_per_atom",
            "v4_minus_v3_shift_mev_per_atom",
            "v5_minus_v3_shift_mev_per_atom",
        )
    }

    phase7 = build_gth_transferability_report()

    return {
        "schema_version": "mlx-atomistic.mgo-120g80-control-comparison.v1",
        "evidence": "project-derived",
        "verification_passed": True,
        "inputs": {
            "archive_dir": str(archive_dir.resolve()),
            "control_dir": str(control_dir.resolve()),
            "archive_sha256sums": archive_checksums,
            "control_source_hashes": control_hashes,
            "control_sha256sums": optional_control_sums,
        },
        "thresholds": {
            "max_raw_ne_err": thresholds.max_raw_ne_err,
            "max_ortho_err": thresholds.max_ortho_err,
            "max_orbital_residual": thresholds.max_orbital_residual,
            "max_density_residual": thresholds.max_density_residual,
            "max_energy_delta_ha": thresholds.max_energy_delta_ha,
            "max_scf_iterations": thresholds.max_scf_iterations,
        },
        "gate_notes": {
            "locked_delta_gate_mev_per_atom": LOCKED_DELTA_GATE_MEV_PER_ATOM,
            "locked_delta_gate_scope": (
                "Applies strictly to the 7-point fitted Birch-Murnaghan Delta value. "
                "Never compare single-point E(v3) offsets or 2-point curvature "
                "differences against the 3 meV/atom Delta gate."
            ),
            "resource_heuristic_mev_per_atom": RESOURCE_HEURISTIC_MEV_PER_ATOM,
            "resource_heuristic_is_locked_gate": False,
            "resource_heuristic_note": (
                "2 meV/atom is strictly a resource heuristic for cutoff/grid "
                "decisions, not a locked scientific gate."
            ),
        },
        "acwf_ae_pbe_reference_curvature": ae_ref,
        "series": series_summaries,
        "comparisons": {
            "grid_only": grid_only,
            "cutoff_only": cutoff_only,
            "confounded_total": confounded_total,
            "additivity_residual_mev_per_atom": decomp_residual,
        },
        "points": series_points,
        "phase7_transferability": {
            "coverage_complete": phase7["coverage_complete"],
            "strict_science_passed": phase7["strict_science_passed"],
            "identity_complete": phase7["identity_complete"],
            "production_envelope_verified": phase7["production_envelope_verified"],
            "blockers": phase7["blockers"],
        },
    }


def format_report_text(report: Mapping[str, Any]) -> str:
    """Format the verified comparison report as concise plain text."""

    lines: list[str] = [
        "MgO q10 120/80^3 Control Comparison (project-derived, CPU complex128)",
        f"verification_passed={report['verification_passed']}",
        "",
        "Reference curvature (ACWF AE PBE, 2 atoms/cell):",
    ]
    ae = report["acwf_ae_pbe_reference_curvature"]
    lines.append(
        f"  v4-v3 = {ae['v4_minus_v3_mev_per_atom']:+.6f} meV/atom, "
        f"v5-v3 = {ae['v5_minus_v3_mev_per_atom']:+.6f} meV/atom"
    )
    lines.append("")
    lines.append("Series summary:")
    for name in ("c120_g72", "c120_g80", "c160_g80"):
        s = report["series"][name]
        lines.append(
            f"  {name}: v4-v3={s['v4_minus_v3_mev_per_atom']:+.6f} meV/atom "
            f"(dAE={s['diff_from_acwf_ae_pbe_curvature_mev_per_atom']['v4_minus_v3']:+.6f}), "
            f"v5-v3={s['v5_minus_v3_mev_per_atom']:+.6f} meV/atom "
            f"(dAE={s['diff_from_acwf_ae_pbe_curvature_mev_per_atom']['v5_minus_v3']:+.6f}), "
            f"wall={s['total_wall_seconds']:.2f}s, "
            f"max_rss={s['max_peak_rss_bytes']}, "
            f"max_raw_ne_err={s['max_raw_electron_count_error']:.3e}, "
            f"max_ortho={s['max_orthonormality_error']:.3e}, "
            f"min_alias_margin={s['min_non_aliasing_margin']:.3f}"
        )
    lines.append("")
    lines.append("Isolated comparisons (meV/atom):")
    lines.append(
        "  Note: E(v3) is a single-point offset (never compare to 3 meV/atom Delta gate)."
    )
    lines.append(
        "  Note: 2 meV/atom is strictly a resource heuristic, not a locked gate."
    )
    for key in ("grid_only", "cutoff_only", "confounded_total"):
        c = report["comparisons"][key]
        h = c["resource_heuristic_2mev_per_atom"]
        lines.append(
            f"  {c['transition']}: "
            f"E(v3)={c['e_v3_shift_mev_per_atom']:+.6f}, "
            f"v4-v3={c['v4_minus_v3_shift_mev_per_atom']:+.6f} "
            f"(heuristic<=2:{h['v4_minus_v3_within_heuristic']}), "
            f"v5-v3={c['v5_minus_v3_shift_mev_per_atom']:+.6f} "
            f"(heuristic<=2:{h['v5_minus_v3_within_heuristic']})"
        )
    lines.append("")
    p7 = report["phase7_transferability"]
    lines.append(
        "Phase 7 transferability: "
        f"coverage_complete={p7['coverage_complete']} "
        f"strict_science_passed={p7['strict_science_passed']} "
        f"identity_complete={p7['identity_complete']} "
        f"production_envelope_verified={p7['production_envelope_verified']}"
    )
    lines.append("Phase 7 blockers:")
    for blocker in p7["blockers"]:
        lines.append(f"  - {blocker}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument("--control-dir", type=Path, default=DEFAULT_CONTROL_DIR)
    parser.add_argument("--archive-sha256sums", type=Path, default=None)
    parser.add_argument("--control-source-hashes", type=Path, default=None)
    parser.add_argument("--hash-base-dir", type=Path, default=None)
    parser.add_argument("--max-raw-ne-err", type=float, default=DEFAULT_MAX_RAW_NE_ERR)
    parser.add_argument("--max-ortho-err", type=float, default=DEFAULT_MAX_ORTHO_ERR)
    parser.add_argument(
        "--max-orbital-residual",
        type=float,
        default=DEFAULT_MAX_ORBITAL_RESIDUAL,
    )
    parser.add_argument(
        "--max-density-residual",
        type=float,
        default=DEFAULT_MAX_DENSITY_RESIDUAL,
    )
    parser.add_argument(
        "--max-energy-delta",
        type=float,
        default=DEFAULT_MAX_ENERGY_DELTA_HA,
    )
    parser.add_argument(
        "--max-scf-iterations",
        type=int,
        default=DEFAULT_MAX_SCF_ITERATIONS,
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for MgO 120/80^3 control verification and comparison."""

    args = _build_parser().parse_args(argv)
    thresholds = VerificationThresholds(
        max_raw_ne_err=args.max_raw_ne_err,
        max_ortho_err=args.max_ortho_err,
        max_orbital_residual=args.max_orbital_residual,
        max_density_residual=args.max_density_residual,
        max_energy_delta_ha=args.max_energy_delta,
        max_scf_iterations=args.max_scf_iterations,
    )
    try:
        report = compare_mgo_120g80_control(
            args.archive_dir,
            args.control_dir,
            archive_sha256sums=args.archive_sha256sums,
            control_source_hashes=args.control_source_hashes,
            hash_base_dir=args.hash_base_dir,
            thresholds=thresholds,
        )
    except ValueError as exc:
        if args.json:
            print(
                json.dumps(
                    {"verification_passed": False, "error": str(exc)},
                    indent=2,
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2, sort_keys=True) if args.json else format_report_text(
        report
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
