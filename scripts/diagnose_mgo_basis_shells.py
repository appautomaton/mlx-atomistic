"""Relate MgO energy oscillations to changes in the plane-wave basis, offline.

Pass the reduced profile directory containing v0 through v6 from run_mgo_eos_point.
Each directory must contain its original report.json and density.npy. This checks
the stored identities and numerical evidence within one curve. It does not rerun
the solver, verify the current runtime, or adjust any energy used by the EOS fit.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic._artifact_identity import sha256_bytes, sha256_file
from mlx_atomistic.benchmarks._dft_eos_runner_core import build_point_spec
from mlx_atomistic.benchmarks.dft_gth_transferability import load_gth_transferability_contract
from mlx_atomistic.benchmarks.dft_mgo import _unsigned_workload
from mlx_atomistic.benchmarks.dft_mgo_eos import (
    HARTREE_TO_EV,
    REFERENCE_SHA256,
    compare_fit_to_reference,
    fit_birch_murnaghan,
    load_mgo_eos_references,
    reference_fit,
    validation_lattice_constants,
)
from mlx_atomistic.benchmarks.dft_mgo_eos_runner import POINT_SCHEMA, PROFILE_SPECS
from mlx_atomistic.benchmarks.dft_silicon import ANGSTROM_TO_BOHR

# The eight cubic orbits of the primitive FCC Gamma-centered 4³ mesh.
# Each row gives 4k in reduced coordinates followed by its multiplicity.
_ORBITS = (
    (0, 0, 0, 1),
    (0, 0, 1, 8),
    (0, 1, 1, 6),
    (0, 1, -1, 12),
    (0, 1, 2, 24),
    (0, 0, 2, 4),
    (0, 2, 2, 3),
    (1, 2, -1, 6),
)


def _basis_counts(lattice_bohr: np.ndarray, cutoff: float, shape: list[int]) -> np.ndarray:
    """Count all G satisfying |G+k|²/2 <= cutoff for each volume and orbit."""

    # |G_i + k_i| <= |a_i| sqrt(2 Ecut)/(2 pi), with |a_i| = a/sqrt(2).
    radius = lattice_bohr * math.sqrt(2 * cutoff) / (2 * math.pi)
    bound = math.floor(max(radius) / math.sqrt(2) + 0.5)
    if min(shape) <= 2 * bound:
        raise ValueError("FFT grid may truncate the kinetic sphere")
    g = np.indices((2 * bound + 1,) * 3).reshape(3, -1).T - bound
    # In units of 2 pi/(4a), the FCC reciprocal rows have -1 on the
    # diagonal and +1 elsewhere. Keep shell radii integral until comparison.
    reciprocal = np.ones((3, 3), dtype=int) - 2 * np.eye(3, dtype=int)
    counts = []
    for *k, _ in _ORBITS:
        vectors = (4 * g + k) @ reciprocal
        squared = np.sum(vectors**2, axis=1)
        counts.append(np.searchsorted(np.sort(squared), (4 * radius) ** 2, side="right"))
    return np.array(counts).T


def _check_numerics(report: dict[str, Any], workload: dict[str, Any]) -> None:
    result = report["result"]
    final = result["final_iteration"]
    scf = workload["solver"]["scf"]
    gates = workload["numerical_gates"]
    if not (
        report["status"] == "ok"
        and report["numerical_passed"] is True
        and result["converged"] is True
        and scf["min_iterations"] <= result["scf_iterations"] < scf["max_iterations"]
        and final["iteration"] == result["scf_iterations"]
        and (final["all_kpoints_converged"] is True or final["all_kpoints_converged"] == "true")
        and final["orbital_residual_source"] == "direct_operator"
        and final["total_energy_hartree"] == result["total_energy_hartree"]
        and math.isfinite(result["total_energy_hartree"])
        and final["max_orbital_residual"] == result["maximum_orbital_residual"]
        and 0 <= result["maximum_orbital_residual"] <= workload["solver"]["davidson"]["tolerance"]
        and final["density_residual"] == result["density_residual"]
        and 0 <= result["density_residual"] <= scf["density_tolerance"]
        and final["energy_delta_hartree"] == result["energy_delta_hartree"]
        and abs(result["energy_delta_hartree"]) <= scf["energy_tolerance_hartree"]
        and result["electron_count_error"] == abs(result["electron_count"] - 16)
        and 0 <= result["electron_count_error"] <= gates["electron_count_abs_per_cell"]
        and 0 <= result["maximum_orthonormality_error"] <= gates["orthonormality_max"]
    ):
        raise ValueError("q10 numerical gate failed")


def _curve_settings(spec: dict[str, Any]) -> dict[str, Any]:
    """Pin the common settings while allowing independently named cutoff studies."""

    fingerprint = next(
        item["workload_fingerprint"]
        for item in load_gth_transferability_contract()["candidates"]
        if item["candidate_id"] == "rocksalt-mgo-primitive-q10-q6-c40-k4"
    )
    if not isinstance(spec, dict):
        raise ValueError("expected a point specification")
    settings = {
        key: value
        for key, value in spec.items()
        if key not in ("volume_index", "lattice_constant_angstrom", "point_fingerprint")
    }
    profile = settings["profile"]
    shape = settings["fft_shape"]
    cutoff = settings["cutoff_hartree"]
    if not (
        isinstance(profile, str)
        and profile
        and isinstance(shape, list)
        and len(shape) == 3
        and all(type(n) is int and n > 0 for n in shape)
        and type(cutoff) in (float, int)
        and math.isfinite(cutoff)
        and cutoff > 0
        and settings["workload_fingerprint"] == fingerprint
        and settings["reference_sha256"] == REFERENCE_SHA256
        and settings["initial_density_sha256"] is None
        and settings["cell_representation"] == "primitive"
        and settings["pseudopotential_mode"] == "q10"
        and settings["symmetry_reduction"] == "full_cubic_point_group"
        and settings["kpoint_centering"] == "gamma"
        and settings["kpoint_mesh"] == [4, 4, 4]
        and re.fullmatch("[0-9a-f]{64}", settings["runtime_fingerprint"])
        and re.fullmatch("[0-9a-f]{64}", settings["eos_implementation_fingerprint"])
        and all(settings[k] == v for k, v in PROFILE_SPECS.get(profile, {}).items())
    ):
        raise ValueError("expected a cold primitive q10 Gamma 4³ reduced profile")
    return settings


def _read_curve(root: Path, lattice: list[float]) -> tuple[dict, list[dict]]:
    workload = _unsigned_workload(resources={}, source_sha256="0" * 64)
    settings = {}
    points = []
    for index, length in enumerate(lattice):
        directory = root / f"v{index}"
        try:
            raw = (directory / "report.json").read_bytes()
            report = json.loads(raw)
            spec, method, result = report["point"], report["method"], report["result"]
            if index == 0:
                settings = _curve_settings(spec)
            expected = build_point_spec(
                {**settings, "volume_index": index, "lattice_constant_angstrom": length}
            )
            if not (
                report["schema_version"] == POINT_SCHEMA
                and spec == expected
                and method["cell_representation"] == "primitive"
                and method["pseudopotential_mode"] == "q10"
                and method["symbols"] == ["Mg", "O"]
                and method["atoms"] == 2
                and method["electrons"] == 16
                and method["bands"] == 8
                and method["functional"] == workload["physics"]["exchange_correlation"]
                and method["occupation"] == workload["physics"]["occupation"]
                and method["pseudopotentials"]
                == workload["physics"]["high_accuracy_feasibility_pseudopotentials"]
                and method["kpoint_sampling"] == settings["symmetry_reduction"]
                and method["point_group_density_reconstruction"] is True
                and result["explicit_kpoint_count"] == result["representative_kpoint_count"] == 8
                and re.fullmatch("[0-9a-f]{64}", method["system_fingerprint"])
            ):
                raise ValueError("point identity mismatch")
            _check_numerics(report, workload)
            density = result["density_artifact"]
            if not (
                density["path"] == "density.npy"
                and density["shape"] == settings["fft_shape"]
                and density["sha256"] == sha256_file(directory / "density.npy")
            ):
                raise ValueError("density artifact mismatch")
            points.append(
                {
                    "volume_index": index,
                    "volume_angstrom3_per_atom": length**3 / 8,
                    "report_sha256": sha256_bytes(raw),
                    "point_fingerprint": spec["point_fingerprint"],
                    "system_fingerprint": method["system_fingerprint"],
                    "total_energy_hartree": result["total_energy_hartree"],
                    "coefficient_payload_bytes": result["observation"]["memory"][
                        "coefficient_payload_bytes"
                    ],
                }
            )
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"v{index}: {error}") from error
    if len({p["system_fingerprint"] for p in points}) != len(points):
        raise ValueError("repeated system fingerprint across volumes")
    return settings, points


def _detrend(volume: np.ndarray, values: np.ndarray) -> np.ndarray:
    centered = values - values.mean()
    x = volume / volume.mean() - 1
    return centered - np.polyval(np.polyfit(x, centered, 2), x)


def diagnose_mgo_basis_shells(root: str | Path) -> dict[str, Any]:
    """Check one saved seven-volume curve and compare quadratic residuals."""

    refs = load_mgo_eos_references()
    lattice = validation_lattice_constants(refs)
    settings, points = _read_curve(Path(root), lattice)
    a = np.asarray(lattice) * ANGSTROM_TO_BOHR
    cutoff = settings["cutoff_hartree"]
    counts = _basis_counts(a, cutoff, settings["fft_shape"])
    mean = counts @ np.array([orbit[-1] for orbit in _ORBITS]) / 64
    continuum = (a**3 / 4) * (2 * cutoff) ** 1.5 / (6 * math.pi**2)
    volume = np.array([p["volume_angstrom3_per_atom"] for p in points])
    energy = np.array([p["total_energy_hartree"] for p in points])
    error = (mean - continuum) / continuum
    de = _detrend(volume, energy)
    dn = _detrend(volume, error)
    for i, point in enumerate(points):
        # Each representative stores eight bands of complex64 coefficients.
        reduced = int(counts[i].sum())
        if reduced * 8 * np.dtype(np.complex64).itemsize != point["coefficient_payload_bytes"]:
            raise ValueError(f"v{i}: coefficient payload disagrees with the kinetic cutoff")
        point.update(
            reduced_plane_wave_sum=reduced,
            mean_plane_waves=float(mean[i]),
            continuum_plane_waves=float(continuum[i]),
            relative_count_error=float(error[i]),
            relative_count_error_residual=float(dn[i]),
            energy_residual_mev_per_atom=float(de[i] * HARTREE_TO_EV * 1000 / 2),
        )
    correlation = None
    # An exactly quadratic curve has no correlation to report. Ignore
    # residuals at the rounding scale of the original absolute energies.
    if np.linalg.norm(de) > np.finfo(float).eps * np.linalg.norm(energy) * 10 and np.any(dn):
        correlation = float(np.corrcoef(de, dn)[0, 1])
    fit = fit_birch_murnaghan(volume, energy * HARTREE_TO_EV / 2)
    if fit["status"] == "ok":
        fit["equilibrium_lattice_constant_angstrom"] = (
            fit["equilibrium_volume_angstrom3_per_atom"] * 8
        ) ** (1 / 3)
    return {
        "schema_version": "mlx-atomistic.mgo-basis-shell-diagnostic.v1",
        "evidence_class": "project-derived",
        "status": "diagnostic_only",
        "interpretation": (
            "Seven volumes leave four residual degrees of freedom after quadratic detrending. "
            "Correlation alone cannot establish causation, cutoff convergence or EOS accuracy. "
            "The fit and reference metrics use the original energies."
        ),
        "settings": settings,
        "points": points,
        "quadratic_residual_correlation": correlation,
        "raw_fit": fit,
        "raw_reference_comparison": compare_fit_to_reference(
            fit, reference_fit(refs["references"]["all_electron_average"])
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(diagnose_mgo_basis_shells(args.root), allow_nan=False, indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
