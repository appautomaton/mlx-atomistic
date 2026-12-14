"""Shared bounded execution, diagnostics, and gating helpers for DFT EOS runners."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mlx_atomistic._artifact_identity import canonical_json_bytes, sha256_bytes
from mlx_atomistic.benchmarks.dft_eos import HARTREE_TO_EV

SCREEN_INDICES = (2, 3, 4)
FULL_INDICES = tuple(range(7))


def write_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write canonical JSON bytes to ``path``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(canonical_json_bytes(dict(payload)))
    temporary.replace(path)


@lru_cache(maxsize=1)
def runtime_fingerprint() -> str:
    """Return the cached source fingerprint of the periodic DFT runtime."""

    from mlx_atomistic.benchmarks.dft_runtime_contract import build_source_fingerprints

    return str(build_source_fingerprints()["runtime_fingerprint"])


def implementation_fingerprint(
    *,
    schema_version: str,
    point_schema: str,
    source_callables: Mapping[str, Any],
    profiles: Mapping[str, Any] | None = None,
) -> str:
    """Hash a runner's point-execution schema, profiles, and source callables."""

    contract: dict[str, Any] = {
        "schema_version": schema_version,
        "point_schema": point_schema,
    }
    if profiles is not None:
        contract["profiles"] = profiles
    for key, target in source_callables.items():
        contract[key] = inspect.getsource(target)
    return sha256_bytes(canonical_json_bytes(contract))


def build_point_spec(values: Mapping[str, Any]) -> dict[str, Any]:
    """Attach a canonical SHA-256 ``point_fingerprint`` to a point spec."""

    payload = dict(values)
    return {
        **payload,
        "point_fingerprint": sha256_bytes(canonical_json_bytes(payload)),
    }


def density_file_sha256(path: Path | None) -> str | None:
    """Return the SHA-256 digest of an optional density seed file."""

    return None if path is None else sha256_bytes(path.read_bytes())


def load_initial_density(
    initial_density_path: str | Path | None,
) -> tuple[np.ndarray | None, str | None]:
    """Load and hash an optional regular ``.npy`` initial density seed."""

    if initial_density_path is None:
        return None, None
    density_path = Path(initial_density_path)
    if density_path.is_symlink() or not density_path.is_file():
        raise ValueError("initial density must be a regular existing file")
    density_bytes = density_path.read_bytes()
    return np.load(density_path, allow_pickle=False), sha256_bytes(density_bytes)


def save_density_artifact(report_out: str | Path, density: Any) -> dict[str, Any]:
    """Atomically save ``density.npy`` next to ``report_out`` and describe it."""

    density_output = Path(report_out).with_name("density.npy")
    density_temporary = density_output.with_name(f".{density_output.name}.tmp")
    density_output.parent.mkdir(parents=True, exist_ok=True)
    with density_temporary.open("wb") as handle:
        np.save(handle, np.asarray(density), allow_pickle=False)
    density_temporary.replace(density_output)
    return {
        "path": density_output.name,
        "sha256": sha256_bytes(density_output.read_bytes()),
        "shape": list(density.shape),
    }


def build_scf_config(
    manifest: Mapping[str, Any],
    *,
    max_batch_transient_bytes: int,
    smearing_width_hartree: float | None = None,
    adaptive_defaults: bool = False,
) -> Any:
    """Build a ``PeriodicSCFConfig`` from a benchmark workload manifest."""

    from mlx_atomistic.dft import (
        PeriodicDavidsonConfig,
        PeriodicFermiDiracSmearing,
        PeriodicSCFConfig,
    )

    scf = manifest["solver"]["scf"]
    davidson = manifest["solver"]["davidson"]
    if adaptive_defaults:
        adaptive = bool(scf.get("adaptive_eigensolver_tolerance", True))
        initial_tol = float(scf.get("initial_eigensolver_tolerance", 1.0e-2))
        tol_scale = float(scf.get("eigensolver_tolerance_scale", 0.1))
    else:
        adaptive = bool(scf["adaptive_eigensolver_tolerance"])
        initial_tol = float(scf["initial_eigensolver_tolerance"])
        tol_scale = float(scf["eigensolver_tolerance_scale"])
    smearing = (
        None
        if smearing_width_hartree is None
        else PeriodicFermiDiracSmearing(width_hartree=float(smearing_width_hartree))
    )
    return PeriodicSCFConfig(
        max_iterations=int(scf["max_iterations"]),
        min_iterations=int(scf["min_iterations"]),
        density_tolerance=float(scf["density_tolerance"]),
        energy_tolerance=float(scf["energy_tolerance_hartree"]),
        orbital_tolerance=float(scf["orbital_tolerance"]),
        mixing_beta=float(scf["mixing_beta"]),
        mixer=str(scf["mixer"]),
        max_batch_transient_bytes=max_batch_transient_bytes,
        adaptive_eigensolver_tolerance=adaptive,
        initial_eigensolver_tolerance=initial_tol,
        eigensolver_tolerance_scale=tol_scale,
        smearing=smearing,
        davidson=PeriodicDavidsonConfig(
            max_iterations=int(davidson["max_iterations"]),
            tolerance=float(davidson["tolerance"]),
            max_subspace_size=int(davidson["max_subspace_size"]),
            preconditioner_floor=float(davidson["preconditioner_floor"]),
        ),
    )


def summarize_scf_point_result(
    result: Any,
    *,
    expected_electrons: float,
    observer: Any,
    elapsed_wall_seconds: float,
    energy_key: str = "total_energy_hartree",
    extra_result: Mapping[str, Any] | None = None,
    density_artifact: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], float, float, float]:
    """Compute core SCF convergence diagnostics and assemble a compact result dict."""

    electron_error = abs(float(result.electron_count) - float(expected_electrons))
    maximum_overlap = max(
        float(item.eigen.orthonormality_error) for item in result.owned_kpoints
    )
    maximum_residual = max(
        float(np.max(np.asarray(item.eigen.residuals))) for item in result.owned_kpoints
    )
    observation = observer.snapshot()
    payload: dict[str, Any] = {
        energy_key: float(result.total_energy),
        **(dict(extra_result) if extra_result is not None else {}),
        "converged": bool(result.converged),
        "scf_iterations": int(result.iterations),
        "electron_count": float(result.electron_count),
        "electron_count_error": electron_error,
        "maximum_orbital_residual": maximum_residual,
        "maximum_orthonormality_error": maximum_overlap,
        "density_residual": float(result.density_residual),
        "energy_delta_hartree": (
            None if result.energy_delta is None else float(result.energy_delta)
        ),
        "explicit_kpoint_count": len(result.kpoints),
        "representative_kpoint_count": len(result.owned_kpoints),
        "elapsed_wall_seconds": elapsed_wall_seconds,
        "timings_ms": dict(result.timings),
        "observation": {
            "total_elapsed_seconds": observation["total_elapsed_seconds"],
            "phase_seconds": observation["phase_seconds"],
            "work_counters": observation["work_counters"],
            "memory": observation["memory"],
        },
    }
    if density_artifact is not None:
        payload["density_artifact"] = dict(density_artifact)
    return payload, electron_error, maximum_overlap, maximum_residual


def ordered_rows(
    rows: Sequence[Mapping[str, Any]],
    profile: str,
    indices: Sequence[int],
) -> list[Mapping[str, Any]]:
    """Filter point rows by profile and volume indices in ascending index order."""

    selected = [
        row
        for row in rows
        if row["point"]["profile"] == profile
        and int(row["point"]["volume_index"]) in indices
    ]
    return sorted(selected, key=lambda row: int(row["point"]["volume_index"]))


def existing_point_rows(
    output: Path,
    *,
    point_schema: str,
) -> list[dict[str, Any]]:
    """Load persisted EOS point reports matching ``point_schema`` under ``output``."""

    rows: list[dict[str, Any]] = []
    for path in sorted((output / "points").glob("*/v*/report.json")):
        payload = json.loads(path.read_text())
        if payload.get("schema_version") == point_schema:
            rows.append(payload)
    return rows


def triad_assessment(
    rows: Sequence[Mapping[str, Any]],
    *,
    screen_indices: Sequence[int] = SCREEN_INDICES,
    energy_key: str = "total_energy_hartree",
    separate_index_mismatch_blocker: bool = False,
) -> dict[str, Any]:
    """Verify numerical health and central convexity over a three-volume triad."""

    expected = list(screen_indices)
    if len(rows) != 3:
        return {
            "status": "blocked",
            "blocker": "central_triad_incomplete",
            "passed": False,
        }
    ordered = sorted(rows, key=lambda row: int(row["point"]["volume_index"]))
    if [row["point"]["volume_index"] for row in ordered] != expected:
        blocker = (
            "central_triad_indices_mismatch"
            if separate_index_mismatch_blocker
            else "central_triad_incomplete"
        )
        return {"status": "blocked", "blocker": blocker, "passed": False}
    numerical = all(row.get("numerical_passed") is True for row in ordered)
    energies = [float(row["result"][energy_key]) for row in ordered]
    convex = energies[1] < energies[0] and energies[1] < energies[2]
    return {
        "status": "ok" if numerical and convex else "failed",
        "passed": numerical and convex,
        "numerical_passed": numerical,
        "center_is_local_minimum": convex,
        "energies_hartree": energies,
    }


def shape_comparison(
    baseline_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    *,
    atom_count: int,
    threshold_mev_per_atom: float = 1.0,
    screen_indices: Sequence[int] = SCREEN_INDICES,
    energy_key: str = "total_energy_hartree",
    scope: str | None = None,
    incomplete_blocker: str = "shape_comparison_incomplete",
) -> dict[str, Any]:
    """Compare offset-removed central three-volume energy shapes in meV/atom."""

    first = sorted(baseline_rows, key=lambda row: int(row["point"]["volume_index"]))
    second = sorted(candidate_rows, key=lambda row: int(row["point"]["volume_index"]))
    expected = list(screen_indices)
    if (
        len(first) != 3
        or len(second) != 3
        or [row["point"]["volume_index"] for row in first] != expected
        or [row["point"]["volume_index"] for row in second] != expected
        or not all(row.get("numerical_passed") is True for row in [*first, *second])
    ):
        return {
            "status": "blocked",
            "blocker": incomplete_blocker,
            "passed": False,
        }
    first_energy = np.asarray([float(row["result"][energy_key]) for row in first])
    second_energy = np.asarray([float(row["result"][energy_key]) for row in second])
    maximum = float(
        np.max(
            np.abs(
                (second_energy - second_energy[1]) - (first_energy - first_energy[1])
            )
        )
        * HARTREE_TO_EV
        * 1000.0
        / atom_count
    )
    passed = maximum <= threshold_mev_per_atom
    payload: dict[str, Any] = {
        "status": "ok" if passed else "failed",
        "passed": passed,
        "metrics": {"curve_max_mev_per_atom": maximum},
        "thresholds": {"curve_max_mev_per_atom": threshold_mev_per_atom},
    }
    if scope is not None:
        payload["scope"] = scope
    return payload


def fit_profile_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    profile: str | None,
    atom_count: int,
    energy_key: str,
    fit_fn: Callable[..., dict[str, Any]],
    full_indices: Sequence[int] = FULL_INDICES,
    incomplete_blocker: str = "seven_point_profile_incomplete_or_failed",
    failed_scf_blocker: str | None = None,
) -> dict[str, Any]:
    """Fit a seven-point EOS curve after gating completeness and SCF health."""

    if profile is None:
        ordered = sorted(rows, key=lambda row: int(row["point"]["volume_index"]))
    else:
        ordered = ordered_rows(rows, profile, full_indices)
    expected = list(full_indices)
    if len(ordered) != 7 or [row["point"]["volume_index"] for row in ordered] != expected:
        return {"status": "blocked", "blocker": incomplete_blocker}
    if not all(row.get("numerical_passed") is True for row in ordered):
        return {
            "status": "blocked",
            "blocker": incomplete_blocker if failed_scf_blocker is None else failed_scf_blocker,
        }
    return fit_fn(
        [float(row["point"]["lattice_constant_angstrom"]) for row in ordered],
        [float(row["result"][energy_key]) for row in ordered],
        atom_count=atom_count,
    )


def load_matching_point(
    path: Path,
    expected: Mapping[str, Any],
    *,
    point_schema: str,
    material_label: str,
    legacy_implementation_fingerprints: Collection[str] = (),
    legacy_match_mode: Literal["none", "carbon", "silicon"] = "none",
) -> dict[str, Any] | None:
    """Load an existing EOS point report if its identity matches ``expected``."""

    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    point = payload.get("point", {})
    if payload.get("schema_version") != point_schema or not isinstance(point, dict):
        raise ValueError(f"refusing mismatched {material_label} EOS point artifact: {path}")
    if point.get("point_fingerprint") == expected["point_fingerprint"]:
        return payload
    if legacy_match_mode == "carbon":
        identity_keys = set(expected).difference(
            {
                "eos_implementation_fingerprint",
                "point_fingerprint",
                "runtime_fingerprint",
            }
        )
        if (
            point.get("eos_implementation_fingerprint") in legacy_implementation_fingerprints
            and all(point.get(key) == expected[key] for key in identity_keys)
        ):
            return payload
    elif legacy_match_mode == "silicon":
        identity_keys = set(expected).difference(
            {"eos_implementation_fingerprint", "point_fingerprint"}
        )
        if all(point.get(key) == expected[key] for key in identity_keys):
            for legacy_fp in legacy_implementation_fingerprints:
                legacy_spec = {
                    key: value
                    for key, value in expected.items()
                    if key not in {"eos_implementation_fingerprint", "point_fingerprint"}
                }
                legacy_spec["eos_implementation_fingerprint"] = legacy_fp
                legacy_digest = sha256_bytes(canonical_json_bytes(legacy_spec))
                if point.get("point_fingerprint") == legacy_digest:
                    return payload
    raise ValueError(f"refusing mismatched {material_label} EOS point artifact: {path}")


def run_bounded_point_subprocess(
    *,
    point_root: Path,
    report_path: Path,
    module_name: str,
    manifest_path: Path,
    profile: str,
    volume_index: int,
    memory_limit_bytes: int,
    timeout_seconds: float,
    extra_point_args: Sequence[str] = (),
    initial_density_path: Path | None = None,
    include_stdout: bool = True,
    include_memory_trace: bool = False,
) -> tuple[bool, dict[str, Any] | None, subprocess.CompletedProcess[str]]:
    """Invoke one isolated EOS point inside ``scripts/run_bounded_process.py``."""

    point_root.mkdir(parents=True, exist_ok=True)
    trace_path = point_root / "memory.json"
    command = [
        sys.executable,
        "scripts/run_bounded_process.py",
        "--max-bytes",
        str(memory_limit_bytes),
        "--poll-seconds",
        "0.25",
        "--timeout-seconds",
        str(timeout_seconds),
        "--trace-out",
        str(trace_path),
        "--",
        sys.executable,
        "-m",
        module_name,
        "eos-point",
        "--manifest",
        str(manifest_path),
        *extra_point_args,
        "--profile",
        profile,
        "--volume-index",
        str(volume_index),
        "--out",
        str(report_path),
    ]
    if initial_density_path is not None:
        command.extend(["--initial-density", str(initial_density_path)])
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    (point_root / "stdout.txt").write_text(completed.stdout)
    (point_root / "stderr.txt").write_text(completed.stderr)
    if completed.returncode != 0 or not report_path.is_file():
        trace = json.loads(trace_path.read_text()) if trace_path.is_file() else {}
        failure: dict[str, Any] = {
            "blocker": f"point_execution_failed:{profile}:v{volume_index}",
            "returncode": completed.returncode,
            "timed_out": trace.get("bounded_process_timed_out"),
            "memory_exceeded": trace.get("bounded_process_exceeded"),
            "peak_physical_bytes": trace.get("bounded_process_peak_physical_bytes"),
        }
        if include_stdout:
            failure["stdout"] = str(point_root / "stdout.txt")
        failure["stderr"] = str(point_root / "stderr.txt")
        if include_memory_trace:
            failure["memory_trace"] = str(trace_path)
        return False, failure, completed
    return True, None, completed


def write_failure_report(
    output: Path,
    *,
    report_schema: str,
    blocker: str,
    rows: Sequence[Mapping[str, Any]],
    detail: Mapping[str, Any] | None = None,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist and return a standard failed EOS validation report."""

    payload: dict[str, Any] = {
        "schema_version": report_schema,
        "status": "failed",
        "admitted": False,
        **(dict(extra_fields) if extra_fields is not None else {}),
        "blockers": [blocker],
        "completed_point_count": len(rows),
        "detail": None if detail is None else dict(detail),
    }
    write_atomic(output / "report.json", payload)
    return payload
