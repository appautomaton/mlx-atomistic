"""Bounded cutoff, k-point, and EOS validation for rock-salt MgO."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from mlx_atomistic._artifact_identity import sha256_file
from mlx_atomistic.benchmarks._dft_eos_runner_core import (
    FULL_INDICES,
    SCREEN_INDICES,
    build_point_spec,
    build_scf_config,
    density_file_sha256,
    existing_point_rows,
    implementation_fingerprint,
    load_initial_density,
    load_matching_point,
    ordered_rows,
    run_bounded_point_subprocess,
    runtime_fingerprint,
    save_density_artifact,
    shape_comparison,
    summarize_scf_point_result,
    write_atomic,
    write_failure_report,
)
from mlx_atomistic.benchmarks.dft_eos import summarize_eos_point_identities
from mlx_atomistic.benchmarks.dft_gth_transferability import load_gth_transferability_contract
from mlx_atomistic.benchmarks.dft_mgo import load_mgo_workload
from mlx_atomistic.benchmarks.dft_mgo_eos import (
    EOS_REPORT_SCHEMA,
    HARTREE_TO_EV,
    REFERENCE_SHA256,
    compare_fit_to_reference,
    fit_birch_murnaghan,
    fit_cubic_mgo_eos,
    load_mgo_eos_references,
    reference_fit,
    validation_lattice_constants,
)
from mlx_atomistic.benchmarks.dft_silicon import ANGSTROM_TO_BOHR

POINT_SCHEMA = "mlx-atomistic.mgo-eos-point.v1"
MEMORY_LIMIT_BYTES = 40_000_000_000
POINT_TIMEOUT_SECONDS = 1800.0
KPOINT_SHAPE_THRESHOLD_MEV_PER_ATOM = 1.0
POINT_GROUP_ENERGY_THRESHOLD_HARTREE_PER_ATOM = 5.0e-5
_write_atomic = write_atomic
_runtime_fingerprint = runtime_fingerprint
_ordered_rows = ordered_rows
_FFT_SHAPES = {
    25: 40,
    30: 44,
    40: 48,
    50: 56,
    60: 64,
    70: 68,
    80: 72,
}

PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "smoke-q2": {
        "pseudopotential_mode": "q2",
        "cutoff_hartree": 25.0,
        "fft_shape": [40, 40, 40],
        "kpoint_mesh": [2, 2, 2],
        "max_batch_transient_bytes": 768 * 1024**2,
    },
    **{
        f"q2-c{cutoff}-k{mesh}": {
            "pseudopotential_mode": "q2",
            "cutoff_hartree": float(cutoff),
            "fft_shape": [_FFT_SHAPES[cutoff]] * 3,
            "kpoint_mesh": [mesh] * 3,
            "max_batch_transient_bytes": (
                1024 * 1024**2 if cutoff <= 50 else 1536 * 1024**2
            ),
        }
        for cutoff in _FFT_SHAPES
        for mesh in (4, 6)
    },
    **{
        f"seed-q2-c{cutoff}": {
            "pseudopotential_mode": "q2",
            "cutoff_hartree": float(cutoff),
            "fft_shape": [_FFT_SHAPES[cutoff]] * 3,
            "kpoint_mesh": [2, 2, 2],
            "max_batch_transient_bytes": 768 * 1024**2,
        }
        for cutoff in _FFT_SHAPES
        if cutoff != 25
    },
    "q2-c70-k6-point-group": {
        "pseudopotential_mode": "q2",
        "cutoff_hartree": 70.0,
        "fft_shape": [68, 68, 68],
        "kpoint_mesh": [6, 6, 6],
        "symmetry_reduction": "full_cubic_point_group",
        "max_batch_transient_bytes": 1536 * 1024**2,
    },
    "q10-feasibility": {
        "pseudopotential_mode": "q10",
        "cutoff_hartree": 40.0,
        "fft_shape": [48, 48, 48],
        "kpoint_mesh": [4, 4, 4],
        "max_batch_transient_bytes": 1024 * 1024**2,
    },
    "q10-primitive-c40-k4": {
        "pseudopotential_mode": "q10",
        "cell_representation": "primitive",
        "cutoff_hartree": 40.0,
        "fft_shape": [36, 36, 36],
        "kpoint_mesh": [4, 4, 4],
        "kpoint_centering": "gamma",
        "symmetry_reduction": "full_cubic_point_group",
        "max_batch_transient_bytes": 512 * 1024**2,
    },
    "q10-primitive-c40-k4-full": {
        "pseudopotential_mode": "q10",
        "cell_representation": "primitive",
        "cutoff_hartree": 40.0,
        "fft_shape": [36, 36, 36],
        "kpoint_mesh": [4, 4, 4],
        "kpoint_centering": "gamma",
        "max_batch_transient_bytes": 512 * 1024**2,
    },
}


def _implementation_fingerprint() -> str:
    return implementation_fingerprint(
        schema_version="mlx-atomistic.mgo-eos-point-execution.v1",
        point_schema=POINT_SCHEMA,
        profiles=PROFILE_SPECS,
        source_callables={
            "scf_config_source": _scf_config,
            "system_geometry_source": _system_geometry,
            "kpoint_mesh_source": _kpoint_mesh,
            "point_execution_source": run_mgo_eos_point,
        },
    )


def _system_geometry(
    system: Mapping[str, Any],
    lattice_bohr: float,
) -> tuple[tuple[float, ...] | np.ndarray, np.ndarray]:
    fractional = np.asarray(system["fractional_positions"], dtype=np.float64)
    representation = str(system["cell_representation"])
    if representation == "conventional":
        return (lattice_bohr, lattice_bohr, lattice_bohr), fractional * lattice_bohr
    if representation != "primitive":
        raise ValueError(f"unsupported MgO cell representation: {representation}")
    cell = np.asarray(system["fractional_cell_matrix"], dtype=np.float64) * lattice_bohr
    if cell.shape != (3, 3):
        raise ValueError("primitive MgO cell matrix must have shape (3, 3)")
    return cell, fractional @ cell


def _kpoint_mesh(settings: Mapping[str, Any], cell: Any) -> Any:
    from mlx_atomistic.core import Cell
    from mlx_atomistic.dft import (
        GammaCenteredGrid,
        MonkhorstPackGrid,
        cubic_reciprocal_symmetry_operations,
        reciprocal_symmetry_operations_for_cell,
        reduce_kpoint_mesh_by_symmetry,
    )

    centering = str(settings.get("kpoint_centering", "monkhorst_pack"))
    if centering == "gamma":
        full = GammaCenteredGrid(tuple(settings["kpoint_mesh"]))
    elif centering == "monkhorst_pack":
        full = MonkhorstPackGrid(tuple(settings["kpoint_mesh"]))
    else:
        raise ValueError(f"unsupported MgO k-point centering: {centering}")
    reduction = settings.get("symmetry_reduction")
    if reduction is None:
        return full
    if reduction != "full_cubic_point_group":
        raise ValueError(f"unsupported MgO k-point reduction: {reduction}")
    operations = reciprocal_symmetry_operations_for_cell(
        np.asarray(Cell(cell).matrix, dtype=np.float64),
        cubic_reciprocal_symmetry_operations(),
    )
    return reduce_kpoint_mesh_by_symmetry(full, operations)


def _point_spec(
    *,
    workload_fingerprint: str,
    profile: str,
    volume_index: int,
    initial_density_sha256: str | None = None,
) -> dict[str, Any]:
    return build_point_spec(
        {
            "workload_fingerprint": workload_fingerprint,
            "runtime_fingerprint": _runtime_fingerprint(),
            "eos_implementation_fingerprint": _implementation_fingerprint(),
            "reference_sha256": REFERENCE_SHA256,
            "profile": profile,
            "volume_index": volume_index,
            "lattice_constant_angstrom": validation_lattice_constants()[volume_index],
            "initial_density_sha256": initial_density_sha256,
            "timeout_seconds": POINT_TIMEOUT_SECONDS,
            **PROFILE_SPECS[profile],
        }
    )


def _scf_config(
    manifest: Mapping[str, Any],
    *,
    max_batch_transient_bytes: int,
) -> Any:
    return build_scf_config(
        manifest,
        max_batch_transient_bytes=max_batch_transient_bytes,
    )


def run_mgo_eos_point(
    *,
    manifest_path: str | Path,
    profile: str,
    volume_index: int,
    out: str | Path,
    initial_density_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run one isolated rock-salt MgO EOS point and persist compact evidence."""

    import mlx.core as mx

    from mlx_atomistic.dft import PeriodicDFTSystem, read_gth, run_periodic_scf
    from mlx_atomistic.dft._runtime_observer import RuntimeObserver

    if profile not in PROFILE_SPECS:
        raise ValueError(f"unknown MgO EOS profile: {profile}")
    if volume_index not in FULL_INDICES:
        raise ValueError("MgO EOS volume_index must lie in [0, 6]")
    manifest, resources = load_mgo_workload(manifest_path)
    settings = PROFILE_SPECS[profile]
    representation = str(settings.get("cell_representation", "conventional"))
    system_values = manifest[
        "primitive_system" if representation == "primitive" else "system"
    ]
    if system_values.get("cell_representation") != representation:
        raise ValueError("MgO profile and workload cell representations differ")
    mode = str(settings["pseudopotential_mode"])
    magnesium_id = "mg_q2" if mode == "q2" else "mg_q10"
    magnesium = read_gth(
        resources[magnesium_id],
        element="Mg",
        name="GTH-PBE-q2" if mode == "q2" else "GTH-PBE-q10",
    )
    oxygen = read_gth(resources["o_q6"], element="O", name="GTH-PBE-q6")
    species = {"Mg": magnesium, "O": oxygen}
    try:
        pseudopotentials = tuple(species[symbol] for symbol in system_values["symbols"])
    except KeyError as error:
        raise ValueError(f"unsupported MgO workload symbol: {error.args[0]}") from error
    electron_key = f"{mode}_electron_count"
    band_key = f"{mode}_occupied_band_count"

    initial_density, initial_density_sha256 = load_initial_density(initial_density_path)
    spec = _point_spec(
        workload_fingerprint=str(manifest["workload_fingerprint"]),
        profile=profile,
        volume_index=volume_index,
        initial_density_sha256=initial_density_sha256,
    )
    lattice_angstrom = float(spec["lattice_constant_angstrom"])
    lattice_bohr = lattice_angstrom * ANGSTROM_TO_BOHR
    cell, positions = _system_geometry(system_values, lattice_bohr)
    system = PeriodicDFTSystem(
        cell,
        settings["fft_shape"],
        positions,
        electron_count=float(system_values[electron_key]),
        pseudopotentials=pseudopotentials,
    )
    observer = RuntimeObserver(detail_events=False)
    started = perf_counter()
    result = run_periodic_scf(
        system,
        cutoff_hartree=float(settings["cutoff_hartree"]),
        kpoint_mesh=_kpoint_mesh(settings, cell),
        n_bands=int(system_values[band_key]),
        config=_scf_config(
            manifest,
            max_batch_transient_bytes=int(settings["max_batch_transient_bytes"]),
        ),
        observer=observer,
        initial_density=initial_density,
    )
    mx.synchronize()
    elapsed = perf_counter() - started
    density_artifact = save_density_artifact(out, result.density)
    result_payload, electron_error, maximum_overlap, maximum_residual = (
        summarize_scf_point_result(
            result,
            expected_electrons=float(system_values[electron_key]),
            observer=observer,
            elapsed_wall_seconds=elapsed,
            energy_key="total_energy_hartree",
            extra_result={"final_iteration": dict(result.history[-1])},
            density_artifact=density_artifact,
        )
    )
    gates = manifest["numerical_gates"]
    numerical_passed = bool(
        result.converged
        and np.isfinite(result.total_energy)
        and electron_error <= float(gates["electron_count_abs_per_cell"])
        and maximum_overlap <= float(gates["orthonormality_max"])
        and maximum_residual <= float(manifest["solver"]["davidson"]["tolerance"])
    )
    payload = {
        "schema_version": POINT_SCHEMA,
        "status": "ok" if numerical_passed else "failed",
        "numerical_passed": numerical_passed,
        "point": spec,
        "method": {
            "functional": manifest["physics"]["exchange_correlation"],
            "pseudopotential_mode": mode,
            "cell_representation": representation,
            "kpoint_sampling": (
                "full_mesh"
                if settings.get("symmetry_reduction") is None
                else str(settings["symmetry_reduction"])
            ),
            "point_group_density_reconstruction": (
                result.point_group_symmetry_reduced
            ),
            "pseudopotentials": manifest["physics"][
                (
                    "accepted_pseudopotentials"
                    if mode == "q2"
                    else "high_accuracy_feasibility_pseudopotentials"
                )
            ],
            "occupation": manifest["physics"]["occupation"],
            "atoms": int(system_values["atom_count"]),
            "electrons": int(system_values[electron_key]),
            "bands": int(system_values[band_key]),
            "symbols": list(system.symbols),
            "system_fingerprint": system.fingerprint,
        },
        "result": result_payload,
    }
    _write_atomic(Path(out), payload)
    return payload


def _load_matching_point(
    path: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any] | None:
    return load_matching_point(
        path,
        expected,
        point_schema=POINT_SCHEMA,
        material_label="MgO",
    )


def _run_bounded_point(
    *,
    manifest_path: Path,
    output: Path,
    spec: Mapping[str, Any],
    initial_density_path: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    profile = str(spec["profile"])
    index = int(spec["volume_index"])
    point_root = output / "points" / profile / f"v{index}"
    report_path = point_root / "report.json"
    existing = _load_matching_point(report_path, spec)
    if existing is not None:
        failure = (
            None
            if existing.get("numerical_passed") is True
            else {"blocker": f"existing_point_numerical_failure:{profile}:v{index}"}
        )
        return existing, failure
    ok, failure, _completed = run_bounded_point_subprocess(
        point_root=point_root,
        report_path=report_path,
        module_name="mlx_atomistic.benchmarks.dft_mgo",
        manifest_path=manifest_path,
        profile=profile,
        volume_index=index,
        memory_limit_bytes=MEMORY_LIMIT_BYTES,
        timeout_seconds=POINT_TIMEOUT_SECONDS,
        initial_density_path=initial_density_path,
        include_stdout=False,
        include_memory_trace=False,
    )
    if not ok:
        return None, failure
    report = _load_matching_point(report_path, spec)
    if report is None or report.get("numerical_passed") is not True:
        return report, {"blocker": f"point_numerical_failure:{profile}:v{index}"}
    return report, None


def _plan_spec(
    manifest: Mapping[str, Any],
    profile: str,
    index: int,
    initial_density_path: Path | None = None,
) -> dict[str, Any]:
    return _point_spec(
        workload_fingerprint=str(manifest["workload_fingerprint"]),
        profile=profile,
        volume_index=index,
        initial_density_sha256=density_file_sha256(initial_density_path),
    )


def _shape_comparison(
    baseline_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not baseline_rows or not candidate_rows:
        return {
            "status": "blocked",
            "blocker": "kpoint_shape_comparison_incomplete",
            "passed": False,
        }
    first = _ordered_rows(
        baseline_rows,
        str(baseline_rows[0]["point"]["profile"]),
        SCREEN_INDICES,
    )
    second = _ordered_rows(
        candidate_rows,
        str(candidate_rows[0]["point"]["profile"]),
        SCREEN_INDICES,
    )
    return shape_comparison(
        first,
        second,
        atom_count=8,
        threshold_mev_per_atom=KPOINT_SHAPE_THRESHOLD_MEV_PER_ATOM,
        screen_indices=SCREEN_INDICES,
        energy_key="total_energy_hartree",
        scope=None,
        incomplete_blocker="kpoint_shape_comparison_incomplete",
    )


def _point_group_energy_oracle(
    full: Mapping[str, Any],
    reduced: Mapping[str, Any],
    *,
    atom_count: int,
) -> dict[str, Any]:
    if atom_count <= 0:
        raise ValueError("point-group oracle atom_count must be positive")
    if not all(report.get("numerical_passed") is True for report in (full, reduced)):
        return {
            "status": "blocked",
            "blocker": "point_group_oracle_numerical_failure",
            "passed": False,
        }
    difference = abs(
        float(reduced["result"]["total_energy_hartree"])
        - float(full["result"]["total_energy_hartree"])
    ) / atom_count
    if not np.isfinite(difference):
        return {
            "status": "blocked",
            "blocker": "point_group_oracle_energy_not_finite",
            "passed": False,
        }
    passed = difference <= POINT_GROUP_ENERGY_THRESHOLD_HARTREE_PER_ATOM
    return {
        "status": "ok" if passed else "failed",
        "passed": passed,
        "metrics": {"energy_abs_hartree_per_atom": difference},
        "thresholds": {
            "energy_abs_hartree_per_atom": (
                POINT_GROUP_ENERGY_THRESHOLD_HARTREE_PER_ATOM
            )
        },
    }


def _existing_rows(output: Path) -> list[dict[str, Any]]:
    return existing_point_rows(output, point_schema=POINT_SCHEMA)


def _execute_point(
    *,
    manifest_file: Path,
    manifest: Mapping[str, Any],
    output: Path,
    rows: list[dict[str, Any]],
    profile: str,
    index: int,
    initial_density_path: Path | None = None,
) -> dict[str, Any] | None:
    existing = _ordered_rows(rows, profile, (index,))
    if existing:
        if existing[0].get("numerical_passed") is True:
            return None
        return {"blocker": f"existing_point_numerical_failure:{profile}:v{index}"}
    spec = _plan_spec(
        manifest,
        profile,
        index,
        initial_density_path=initial_density_path,
    )
    report, failure = _run_bounded_point(
        manifest_path=manifest_file,
        output=output,
        spec=spec,
        initial_density_path=initial_density_path,
    )
    if failure is not None:
        return failure
    if report is None:
        return {"blocker": f"point_artifact_missing:{profile}:v{index}"}
    rows.append(report)
    return None


def _failure_report(
    output: Path,
    *,
    rows: Sequence[Mapping[str, Any]],
    detail: Mapping[str, Any],
) -> dict[str, Any]:
    return write_failure_report(
        output,
        report_schema=EOS_REPORT_SCHEMA,
        blocker=str(detail["blocker"]),
        rows=rows,
        detail=detail,
        extra_fields={
            "validation_complete": False,
            "core_properties_validated": False,
            "strict_reference_gate_passed": False,
            "scientifically_verified": False,
        },
    )


def _completion_assessment(
    selected_fit: Mapping[str, Any],
    scientific: Mapping[str, Any],
    *,
    pseudopotential_mode: str = "q2",
) -> dict[str, Any]:
    """Classify strict verification separately from an accepted B-prime residual."""

    metrics = scientific.get("metrics", {})
    thresholds = scientific.get("verified_thresholds", {})
    strict_passed = (
        selected_fit.get("status") == "ok"
        and scientific.get("verified") is True
    )
    failed_metrics = sorted(
        key
        for key, limit in thresholds.items()
        if key not in metrics or float(metrics[key]) > float(limit)
    )
    core_metric_names = (
        "delta_mev_per_atom",
        "lattice_relative",
        "bulk_modulus_relative",
    )
    core_properties_validated = (
        selected_fit.get("status") == "ok"
        and all(
            key in metrics
            and key in thresholds
            and float(metrics[key]) <= float(thresholds[key])
            for key in core_metric_names
        )
    )
    accepted_bprime_residual = (
        pseudopotential_mode == "q2"
        and core_properties_validated
        and failed_metrics == ["bulk_derivative_relative"]
    )
    validation_complete = strict_passed or accepted_bprime_residual
    deviations: list[dict[str, Any]] = []
    if accepted_bprime_residual:
        deviations.append(
            {
                "property": "bulk_derivative",
                "candidate": float(selected_fit["bulk_derivative"]),
                "relative_error": float(metrics["bulk_derivative_relative"]),
                "strict_threshold": float(
                    thresholds["bulk_derivative_relative"]
                ),
                "status": "outside_strict_reference_gate",
                "likely_attribution": (
                    "Mg GTH-PBE-q2 pseudopotential transferability"
                ),
                "interpretation": (
                    "Known residual scientific deviation. The strict gate remains "
                    "failed and no Mg-q10 retry is required for this validation."
                ),
            }
        )
    if strict_passed:
        status = "passed"
    elif validation_complete:
        status = "complete_with_known_deviation"
    else:
        status = "failed"
    return {
        "status": status,
        "admitted": strict_passed,
        "validation_complete": validation_complete,
        "core_properties_validated": core_properties_validated,
        "strict_reference_gate_passed": strict_passed,
        "scientifically_verified": strict_passed,
        "failed_strict_metrics": failed_metrics,
        "known_residual_deviations": deviations,
        "blockers": (
            []
            if validation_complete
            else ["all_electron_reference_thresholds_failed"]
        ),
    }


def run_mgo_eos_validation(
    *,
    manifest_path: str | Path,
    out: str | Path,
    dry_run: bool = False,
    summarize_only: bool = False,
) -> dict[str, Any]:
    """Run the fail-early multi-element MgO validation ladder."""

    if dry_run and summarize_only:
        raise ValueError("--dry-run and --summarize-only are mutually exclusive")
    manifest_file = Path(manifest_path).resolve()
    manifest, _resources = load_mgo_workload(manifest_file)
    output = Path(out)
    if dry_run:
        cutoff_profiles = [f"q2-c{cutoff}-k4" for cutoff in _FFT_SHAPES]
        payload = {
            "schema_version": EOS_REPORT_SCHEMA,
            "status": "planned",
            "memory_limit_bytes": MEMORY_LIMIT_BYTES,
            "point_timeout_seconds": POINT_TIMEOUT_SECONDS,
            "maximum_point_count": 36,
            "initial_smoke_point": _plan_spec(manifest, "smoke-q2", 3),
            "cutoff_screen_points": [
                _plan_spec(manifest, profile, 3) for profile in cutoff_profiles
            ],
            "decision_ladder": [
                "run the Mg-q2/O-q6 2x2x2 equilibrium smoke point",
                "build one same-grid 2x2x2 density seed before each higher cutoff",
                (
                    "screen adjacent Mg-q2/O-q6 cutoffs with three-volume "
                    "4x4x4 energy shapes"
                ),
                "compare 4x4x4 and 6x6x6 three-volume energy shapes",
                (
                    "admit point-group reduction against the accepted full "
                    "6x6x6 central point when a reduced profile is available"
                ),
                "complete only the accepted 6x6x6 seven-point curve",
                "compare the fit with ACWF all-electron and CP2K/GTH references",
            ],
        }
        _write_atomic(output / "plan.json", payload)
        return payload

    rows = _existing_rows(output)
    if summarize_only:
        report_path = output / "report.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else {}
        admitted = report.get("admitted") is True
        validation_complete = (
            report.get("validation_complete") is True or admitted
        )
        payload = {
            "schema_version": EOS_REPORT_SCHEMA,
            "status": (
                str(report.get("status", "complete"))
                if validation_complete
                else "partial"
            ),
            "admitted": admitted,
            "validation_complete": validation_complete,
            "core_properties_validated": (
                report.get("core_properties_validated") is True or admitted
            ),
            "strict_reference_gate_passed": admitted,
            "scientifically_verified": report.get("scientifically_verified") is True,
            "evidence_status": "complete" if validation_complete else "partial",
            "completed_point_count": len(rows),
        }
        _write_atomic(output / "summary.json", payload)
        return payload

    failure = _execute_point(
        manifest_file=manifest_file,
        manifest=manifest,
        output=output,
        rows=rows,
        profile="smoke-q2",
        index=3,
    )
    if failure is not None:
        return _failure_report(output, rows=rows, detail=failure)

    cutoff_density_seeds = {
        25: output / "points" / "smoke-q2" / "v3" / "density.npy"
    }
    accepted_cutoff: int | None = None
    cutoff_evidence: dict[str, Any] | None = None
    previous_profile: str | None = None
    for cutoff in _FFT_SHAPES:
        if cutoff != 25:
            seed_profile = f"seed-q2-c{cutoff}"
            failure = _execute_point(
                manifest_file=manifest_file,
                manifest=manifest,
                output=output,
                rows=rows,
                profile=seed_profile,
                index=3,
            )
            if failure is not None:
                return _failure_report(output, rows=rows, detail=failure)
            cutoff_density_seeds[cutoff] = (
                output / "points" / seed_profile / "v3" / "density.npy"
            )
        density_seed = cutoff_density_seeds[cutoff]
        if not density_seed.is_file():
            return _failure_report(
                output,
                rows=rows,
                detail={"blocker": f"cutoff_density_seed_missing:{cutoff}"},
            )
        profile = f"q2-c{cutoff}-k4"
        failure = _execute_point(
            manifest_file=manifest_file,
            manifest=manifest,
            output=output,
            rows=rows,
            profile=profile,
            index=3,
            initial_density_path=density_seed,
        )
        if failure is not None:
            return _failure_report(output, rows=rows, detail=failure)
        if previous_profile is not None:
            for candidate_profile in (previous_profile, profile):
                center_density = (
                    output
                    / "points"
                    / candidate_profile
                    / "v3"
                    / "density.npy"
                )
                for index in (2, 4):
                    failure = _execute_point(
                        manifest_file=manifest_file,
                        manifest=manifest,
                        output=output,
                        rows=rows,
                        profile=candidate_profile,
                        index=index,
                        initial_density_path=center_density,
                    )
                    if failure is not None:
                        return _failure_report(output, rows=rows, detail=failure)
            shape = _shape_comparison(
                _ordered_rows(rows, previous_profile, SCREEN_INDICES),
                _ordered_rows(rows, profile, SCREEN_INDICES),
            )
            if shape.get("passed") is True:
                accepted_cutoff = int(
                    PROFILE_SPECS[previous_profile]["cutoff_hartree"]
                )
                cutoff_evidence = {
                    **shape,
                    "scope": "adjacent_cutoff_three_volume_energy_shape",
                    "profiles": [previous_profile, profile],
                }
                break
        previous_profile = profile
    if accepted_cutoff is None or cutoff_evidence is None:
        return _failure_report(
            output,
            rows=rows,
            detail={"blocker": "no_q2_cutoff_pair_converged_through_80_hartree"},
        )

    profile4 = f"q2-c{accepted_cutoff}-k4"
    profile6 = f"q2-c{accepted_cutoff}-k6"
    for profile, indices in (
        (profile4, SCREEN_INDICES),
        (profile6, SCREEN_INDICES),
    ):
        for index in indices:
            if profile == profile4:
                seed = output / "points" / profile4 / "v3" / "density.npy"
            else:
                seed = output / "points" / profile4 / f"v{index}" / "density.npy"
            if not seed.is_file():
                return _failure_report(
                    output,
                    rows=rows,
                    detail={
                        "blocker": f"kpoint_density_seed_missing:{profile}:v{index}"
                    },
                )
            failure = _execute_point(
                manifest_file=manifest_file,
                manifest=manifest,
                output=output,
                rows=rows,
                profile=profile,
                index=index,
                initial_density_path=None if index == 3 and profile == profile4 else seed,
            )
            if failure is not None:
                return _failure_report(output, rows=rows, detail=failure)
    kpoint = _shape_comparison(
        _ordered_rows(rows, profile4, SCREEN_INDICES),
        _ordered_rows(rows, profile6, SCREEN_INDICES),
    )
    if kpoint.get("passed") is not True:
        return _failure_report(
            output,
            rows=rows,
            detail={"blocker": "six_cubed_kpoint_shape_not_converged", **kpoint},
        )

    full_density_path = output / "points" / profile6 / "v3" / "density.npy"
    if not full_density_path.is_file():
        return _failure_report(
            output,
            rows=rows,
            detail={"blocker": "accepted_equilibrium_density_missing"},
        )
    curve_profile = profile6
    point_group_oracle: dict[str, Any] | None = None
    reduced_profile = f"{profile6}-point-group"
    if reduced_profile in PROFILE_SPECS:
        method_failure = _execute_point(
            manifest_file=manifest_file,
            manifest=manifest,
            output=output,
            rows=rows,
            profile=reduced_profile,
            index=3,
            initial_density_path=full_density_path,
        )
        if method_failure is None:
            full_center = _ordered_rows(rows, profile6, (3,))[0]
            reduced_center = _ordered_rows(rows, reduced_profile, (3,))[0]
            point_group_oracle = _point_group_energy_oracle(
                full_center,
                reduced_center,
                atom_count=int(manifest["system"]["atom_count"]),
            )
            if point_group_oracle["passed"] is True:
                curve_profile = reduced_profile
        else:
            point_group_oracle = {
                "status": "blocked",
                "passed": False,
                **method_failure,
            }
    density_path = output / "points" / curve_profile / "v3" / "density.npy"
    if not density_path.is_file():
        return _failure_report(
            output,
            rows=rows,
            detail={"blocker": "accepted_curve_density_missing"},
        )
    for index in FULL_INDICES:
        failure = _execute_point(
            manifest_file=manifest_file,
            manifest=manifest,
            output=output,
            rows=rows,
            profile=curve_profile,
            index=index,
            initial_density_path=None if index == 3 else density_path,
        )
        if failure is not None:
            return _failure_report(output, rows=rows, detail=failure)
    full_rows = _ordered_rows(rows, curve_profile, FULL_INDICES)
    selected_fit = fit_cubic_mgo_eos(
        [float(row["point"]["lattice_constant_angstrom"]) for row in full_rows],
        [float(row["result"]["total_energy_hartree"]) for row in full_rows],
    )
    references = load_mgo_eos_references()
    primary = reference_fit(references["references"]["all_electron_average"])
    scientific = compare_fit_to_reference(selected_fit, primary)
    completion = _completion_assessment(selected_fit, scientific)
    payload = {
        "schema_version": EOS_REPORT_SCHEMA,
        **completion,
        "workload_fingerprint": manifest["workload_fingerprint"],
        **summarize_eos_point_identities(rows),
        "accepted_workload": {
            "profile": curve_profile,
            "cutoff_hartree": accepted_cutoff,
            "fft_shape": PROFILE_SPECS[profile6]["fft_shape"],
            "kpoint_mesh": [6, 6, 6],
            "point_group_symmetry_reduced": curve_profile != profile6,
            "pseudopotentials": manifest["physics"][
                "accepted_pseudopotentials"
            ],
            "volume_point_count": 7,
        },
        "selected_fit": selected_fit,
        "cutoff_screen": cutoff_evidence,
        "kpoint_screen": kpoint,
        "point_group_oracle": point_group_oracle,
        "scientific_comparison": scientific,
        "reference_bundle": {
            "sha256": REFERENCE_SHA256,
            "license": references["license"],
            "primary": references["references"]["all_electron_average"],
            "gth_family_context": references["references"]["cp2k_gth"],
            "context": {"qe_sssp": references["references"]["qe_sssp"]},
        },
        "completed_point_count": len(rows),
        "point_fingerprints": sorted(
            str(row["point"]["point_fingerprint"]) for row in rows
        ),
    }
    _write_atomic(output / "report.json", payload)
    return payload


_Q10_PROFILE = "q10-primitive-c40-k4"


def _q10_point_evidence(
    directory: Path,
    report: Mapping[str, Any],
    expected: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Check cold point identity, direct residuals and persisted process bounds."""

    method = report["method"]
    result = report["result"]
    reduced = expected["profile"] == _Q10_PROFILE
    system = manifest["primitive_system"]
    physics = manifest["physics"]
    if (
        report["point"] != expected
        or method["atoms"] != system["atom_count"]
        or method["symbols"] != system["symbols"]
        or method["electrons"] != system["q10_electron_count"]
        or method["bands"] != system["q10_occupied_band_count"]
        or len(method["system_fingerprint"]) != 64
        or method["functional"] != physics["exchange_correlation"]
        or method["occupation"] != physics["occupation"]
        or method["pseudopotentials"] != physics["high_accuracy_feasibility_pseudopotentials"]
        or method["cell_representation"] != "primitive"
        or method["pseudopotential_mode"] != "q10"
        or method["kpoint_sampling"] != expected.get("symmetry_reduction", "full_mesh")
        or method["point_group_density_reconstruction"] is not reduced
        or result["explicit_kpoint_count"] != (8 if reduced else 64)
    ):
        raise ValueError("q10 point identity mismatch")

    scf = manifest["solver"]["scf"]
    gates = manifest["numerical_gates"]
    final = result["final_iteration"]
    if not (
        report["status"] == "ok"
        and report["numerical_passed"] is True
        and result["converged"] is True
        and scf["min_iterations"] <= result["scf_iterations"] < scf["max_iterations"]
        and final["iteration"] == result["scf_iterations"]
        and final["orbital_residual_source"] == "direct_operator"
        and final["max_orbital_residual"] == result["maximum_orbital_residual"]
        and final["total_energy_hartree"] == result["total_energy_hartree"]
        and np.isfinite(result["total_energy_hartree"])
        and 0 <= result["maximum_orbital_residual"] <= manifest["solver"]["davidson"]["tolerance"]
        and 0 <= result["density_residual"] <= scf["density_tolerance"]
        and abs(result["energy_delta_hartree"]) <= scf["energy_tolerance_hartree"]
        and 0 <= result["electron_count_error"] <= gates["electron_count_abs_per_cell"]
        and 0 <= result["maximum_orthonormality_error"] <= gates["orthonormality_max"]
    ):
        raise ValueError("q10 point numerical gate failed")

    density = result["density_artifact"]
    density_path = directory / "density.npy"
    if (
        density["path"] != density_path.name
        or density["shape"] != expected["fft_shape"]
        or density_path.is_symlink()
        or density_file_sha256(density_path) != density["sha256"]
    ):
        raise ValueError("q10 density artifact mismatch")
    trace = json.loads((directory / "memory.json").read_text())
    peak = trace["bounded_process_peak_physical_bytes"]
    if not (
        trace["bounded_process_limit_bytes"] == MEMORY_LIMIT_BYTES
        and trace["bounded_process_timeout_seconds"] == POINT_TIMEOUT_SECONDS
        and trace["bounded_process_returncode"] == 0
        and trace["bounded_process_timed_out"] is False
        and trace["bounded_process_exceeded"] is False
        and 0 < peak <= MEMORY_LIMIT_BYTES
        and 0 < result["elapsed_wall_seconds"] <= POINT_TIMEOUT_SECONDS
    ):
        raise ValueError("q10 point process bounds failed")
    return {
        "profile": expected["profile"],
        "volume_index": expected["volume_index"],
        "point_fingerprint": expected["point_fingerprint"],
        "system_fingerprint": method["system_fingerprint"],
        "density_sha256": density["sha256"],
        "report_sha256": sha256_file(directory / "report.json"),
        "memory_trace_sha256": sha256_file(directory / "memory.json"),
        "total_energy_hartree": result["total_energy_hartree"],
        "scf_iterations": result["scf_iterations"],
        "maximum_orbital_residual": result["maximum_orbital_residual"],
        "elapsed_wall_seconds": result["elapsed_wall_seconds"],
        "peak_physical_bytes": peak,
    }


def run_mgo_q10_eos_validation(
    *,
    manifest_path: str | Path,
    out: str | Path,
) -> dict[str, Any]:
    """Validate the registered cold, primitive Mg-q10/O-q6 curve at 40 Ha.

    Args:
        manifest_path: Prepared workload matching the GTH transferability candidate.
        out: Isolated directory for bounded points and the aggregate report.

    Returns:
        The strict seven-volume comparison or the first failed prerequisite.
    """

    manifest_file = Path(manifest_path).resolve()
    manifest, _ = load_mgo_workload(manifest_file)
    if not any(
        candidate["candidate_id"] == "rocksalt-mgo-primitive-q10-q6-c40-k4"
        and candidate["workload_fingerprint"] == manifest["workload_fingerprint"]
        for candidate in load_gth_transferability_contract()["candidates"]
    ):
        raise ValueError("MgO q10 workload does not match the registered candidate")
    output = Path(out)
    # Start empty so every resumed point passes the bounded runner's identity check.
    rows: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    primitive_atoms = manifest["primitive_system"]["atom_count"]
    full_profile = f"{_Q10_PROFILE}-full"
    plan = [(_Q10_PROFILE, 3), (full_profile, 3)]
    plan.extend((_Q10_PROFILE, index) for index in (2, 4, 1, 5, 0, 6))
    for profile, index in plan:
        try:
            failure = _execute_point(
                manifest_file=manifest_file,
                manifest=manifest,
                output=output,
                rows=rows,
                profile=profile,
                index=index,
            )
            if failure is not None:
                return _failure_report(output, rows=rows, detail=failure)
            evidence.append(
                _q10_point_evidence(
                    output / "points" / profile / f"v{index}",
                    rows[-1],
                    _plan_spec(manifest, profile, index),
                    manifest,
                )
            )
        except (KeyError, OSError, TypeError, ValueError) as error:
            return _failure_report(
                output,
                rows=rows,
                detail={"blocker": f"invalid_q10_point:{profile}:v{index}", "error": str(error)},
            )
        if profile == full_profile:
            reduced, full = rows
            if full["method"]["system_fingerprint"] != reduced["method"]["system_fingerprint"]:
                return _failure_report(
                    output, rows=rows, detail={"blocker": "q10_central_system_mismatch"}
                )
            oracle = _point_group_energy_oracle(full, reduced, atom_count=primitive_atoms)
            if not oracle["passed"]:
                return _failure_report(
                    output,
                    rows=rows,
                    detail={"blocker": "q10_point_group_oracle_failed", "oracle": oracle},
                )

    curve = _ordered_rows(rows, _Q10_PROFILE, FULL_INDICES)
    # The lattice parameter spans the cubic conventional cell, while each
    # energy is for a single MgO pair in one quarter of that cell.
    conventional_atoms = manifest["system"]["atom_count"]
    fit = fit_birch_murnaghan(
        [row["point"]["lattice_constant_angstrom"] ** 3 / conventional_atoms for row in curve],
        [row["result"]["total_energy_hartree"] * HARTREE_TO_EV / primitive_atoms for row in curve],
    )
    if fit["status"] == "ok":
        fit["equilibrium_lattice_constant_angstrom"] = (
            fit["equilibrium_volume_angstrom3_per_atom"] * conventional_atoms
        ) ** (1.0 / 3.0)
    references = load_mgo_eos_references()
    primary = references["references"]["all_electron_average"]
    scientific = compare_fit_to_reference(fit, reference_fit(primary))
    completion = _completion_assessment(fit, scientific, pseudopotential_mode="q10")
    workload = {
        "profile": _Q10_PROFILE,
        **PROFILE_SPECS[_Q10_PROFILE],
        "atom_count": primitive_atoms,
        "conventional_cell_atom_count": conventional_atoms,
        "pseudopotentials": manifest["physics"]["high_accuracy_feasibility_pseudopotentials"],
        "volume_point_count": len(curve),
        "cold_start": True,
    }
    payload = {
        "schema_version": EOS_REPORT_SCHEMA,
        **completion,
        "workload_fingerprint": manifest["workload_fingerprint"],
        **summarize_eos_point_identities(rows),
        "evidence_class": "current-verified",
        "evaluated_workload": workload,
        "accepted_workload": workload if completion["admitted"] else {},
        "point_group_oracle": oracle,
        "selected_fit": fit,
        "scientific_comparison": scientific,
        "reference_bundle": {
            "sha256": REFERENCE_SHA256,
            "license": references["license"],
            "primary": primary,
        },
        "memory_limit_bytes": MEMORY_LIMIT_BYTES,
        "point_timeout_seconds": POINT_TIMEOUT_SECONDS,
        "completed_point_count": len(rows),
        "point_fingerprints": sorted(item["point_fingerprint"] for item in evidence),
        "points": evidence,
    }
    _write_atomic(output / "report.json", payload)
    return payload
