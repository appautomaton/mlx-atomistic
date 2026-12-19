"""Check off-symmetry Mg and O forces along x at the central ACWF volume.

Run this opt-in diagnostic under scripts/run_bounded_process.py. Each energy
uses a cold SCF on the full mesh. By default only Mg moves.
With --both-x, displace each ion independently around the same geometry.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from mlx_atomistic._artifact_identity import canonical_json_bytes, sha256_bytes, sha256_file
from mlx_atomistic.benchmarks._dft_eos_runner_core import (
    build_point_spec,
    runtime_fingerprint,
    save_density_artifact,
    summarize_scf_point_result,
    write_atomic,
)
from mlx_atomistic.benchmarks.dft_gth_transferability import load_gth_transferability_contract
from mlx_atomistic.benchmarks.dft_mgo import load_mgo_workload
from mlx_atomistic.benchmarks.dft_mgo_eos import REFERENCE_SHA256, validation_lattice_constants
from mlx_atomistic.benchmarks.dft_mgo_eos_runner import (
    PROFILE_SPECS,
    _kpoint_mesh,
    _system_geometry,
)
from mlx_atomistic.benchmarks.dft_mgo_forces import (
    DISPLACEMENT_BOHR,
    FORCE_THRESHOLD_HARTREE_PER_BOHR,
    _force_scf_config,
)
from mlx_atomistic.benchmarks.dft_silicon import ANGSTROM_TO_BOHR

PROFILE = "q10-primitive-c40-k4-full"
CENTER_OFFSET_BOHR = 0.05
REPORT_SCHEMA = "mlx-atomistic.mgo-q10-force-diagnostic.v1"


def _check_workload(fingerprint: str) -> None:
    candidates = load_gth_transferability_contract()["candidates"]
    if not any(
        entry["candidate_id"] == "rocksalt-mgo-primitive-q10-q6-c40-k4"
        and entry["workload_fingerprint"] == fingerprint
        for entry in candidates
    ):
        raise ValueError("expected the registered primitive MgO q10 workload")


def run_mgo_q10_force_diagnostic(
    *, manifest_path: Path, out: Path, both_x: bool = False, save_density: bool = False
) -> dict[str, Any]:
    """Compare x forces with cold finite differences around a displaced Mg atom."""

    import mlx.core as mx

    from mlx_atomistic.dft import (
        PeriodicDFTSystem,
        periodic_scf_calculation_contract,
        periodic_scf_forces,
        read_gth,
        run_periodic_scf,
    )
    from mlx_atomistic.dft._runtime_observer import RuntimeObserver

    manifest, resources = load_mgo_workload(manifest_path)
    _check_workload(manifest["workload_fingerprint"])
    settings = PROFILE_SPECS[PROFILE]
    primitive = manifest["primitive_system"]
    lattice = validation_lattice_constants()[3]
    cell, positions = _system_geometry(primitive, lattice * ANGSTROM_TO_BOHR)
    mesh = _kpoint_mesh(settings, cell)
    if (
        settings.get("kpoint_centering") != "gamma"
        or settings["kpoint_mesh"] != [4, 4, 4]
        or mesh.point_group_symmetry_reduced
        or len(mesh.points) != 64
    ):
        raise ValueError("displaced MgO requires the full 4x4x4 mesh")
    potentials = (
        read_gth(resources["mg_q10"], element="Mg", name="GTH-PBE-q10"),
        read_gth(resources["o_q6"], element="O", name="GTH-PBE-q6"),
    )
    # Keep the existing force tolerances with the primitive profile's batch budget.
    config = replace(
        _force_scf_config(manifest),
        max_batch_transient_bytes=settings["max_batch_transient_bytes"],
    )
    gates = manifest["numerical_gates"]
    spec = build_point_spec(
        {
            **settings,
            "profile": PROFILE,
            "volume_index": 3,
            "lattice_constant_angstrom": lattice,
            "reference_sha256": REFERENCE_SHA256,
            "workload_fingerprint": manifest["workload_fingerprint"],
            "runtime_fingerprint": runtime_fingerprint(),
            "implementation_sha256": sha256_file(__file__),
            "functional": manifest["physics"]["exchange_correlation"],
            "pseudopotentials": manifest["physics"]["high_accuracy_feasibility_pseudopotentials"],
            "pseudopotential_sha256": {
                key: manifest["resources"][key]["sha256"] for key in ("mg_q10", "o_q6")
            },
            "electrons": primitive["q10_electron_count"],
            "bands": primitive["q10_occupied_band_count"],
            "scf_config": asdict(config),
            "selected_device": str(mx.default_device()),
            "numerical_gates": gates,
            "mg_x_center_offset_bohr": CENTER_OFFSET_BOHR,
            "displaced_atoms": ["Mg", "O"] if both_x else ["Mg"],
            "displacement_bohr": DISPLACEMENT_BOHR,
            "force_threshold_hartree_per_bohr": FORCE_THRESHOLD_HARTREE_PER_BOHR,
        }
    )
    scf_args = {
        "cutoff_hartree": spec["cutoff_hartree"],
        "kpoint_mesh": mesh,
        "n_bands": spec["bands"],
        "config": config,
    }
    points = {}
    report = {
        "schema_version": REPORT_SCHEMA,
        "scope": (
            "Mg-x and O-x at the same displaced ACWF central geometry"
            if both_x
            else "single displaced Mg-x component at ACWF central volume"
        ),
        "validation_complete": False,
        "status": "blocked",
        "passed": False,
        "point": spec,
        "points": points,
    }
    stencil = [("center", 0, 0), ("minus", 0, -1), ("plus", 0, 1)]
    if both_x:
        stencil.extend([("o_minus", 1, -1), ("o_plus", 1, 1)])
    for label, atom, sign in stencil:
        displaced = positions.copy()
        displaced[0, 0] += CENTER_OFFSET_BOHR
        displaced[atom, 0] += sign * DISPLACEMENT_BOHR
        system = PeriodicDFTSystem(
            cell,
            spec["fft_shape"],
            displaced,
            electron_count=spec["electrons"],
            pseudopotentials=potentials,
        )
        observer = RuntimeObserver(detail_events=False)
        start = perf_counter()
        result = run_periodic_scf(system, observer=observer, **scf_args)
        mx.synchronize()
        summary, electron_error, overlap, residual = summarize_scf_point_result(
            result,
            expected_electrons=spec["electrons"],
            observer=observer,
            elapsed_wall_seconds=perf_counter() - start,
            extra_result={"final_iteration": dict(result.history[-1])},
        )
        passed = bool(
            result.converged
            and result.history[-1]["orbital_residual_source"] == "direct_operator"
            and result.system_fingerprint == system.fingerprint
            and not result.point_group_symmetry_reduced
            and len(result.kpoints) == len(mesh.points)
            and np.isfinite(result.total_energy)
            and electron_error <= gates["electron_count_abs_per_cell"]
            and overlap <= gates["orthonormality_max"]
            and residual <= config.davidson.tolerance
        )
        contract = periodic_scf_calculation_contract(system, **scf_args)
        points[label] = {
            "calculation_fingerprint": sha256_bytes(canonical_json_bytes(contract)),
            "system_fingerprint": system.fingerprint,
            "mg_x_offset_bohr": CENTER_OFFSET_BOHR + (sign * DISPLACEMENT_BOHR if atom == 0 else 0),
            "o_x_offset_bohr": sign * DISPLACEMENT_BOHR if atom == 1 else 0.0,
            "numerical_passed": passed,
            "result": summary,
        }
        if not passed:
            report["blocker"] = f"scf_gate_failed:{label}"
            write_atomic(out, report)
            return report
        if label == "center":
            report["analytic_forces"] = periodic_scf_forces(system, result).to_dict()

            if save_density:
                report["cell_bohr"] = np.asarray(system.grid.cell.matrix).tolist()
                report["density_artifact"] = save_density_artifact(out, result.density)

    comparisons = {}
    for atom, symbol in enumerate(spec["displaced_atoms"]):
        prefix = "" if atom == 0 else "o_"
        analytic = report["analytic_forces"]["forces_hartree_per_bohr"][atom][0]
        numerical = (
            points[prefix + "minus"]["result"]["total_energy_hartree"]
            - points[prefix + "plus"]["result"]["total_energy_hartree"]
        ) / (2.0 * DISPLACEMENT_BOHR)
        error = abs(analytic - numerical)
        comparisons[symbol] = {
            "analytic_hartree_per_bohr": analytic,
            "numerical_hartree_per_bohr": numerical,
            "absolute_deviation_hartree_per_bohr": error,
        }
    # Preserve the original Mg-x fields for existing readers.
    report.update(comparisons["Mg"])
    report["components_x"] = comparisons
    if both_x:
        report["numerical_net_x_hartree_per_bohr"] = sum(
            row["numerical_hartree_per_bohr"] for row in comparisons.values()
        )
    resolved = all(
        abs(row["numerical_hartree_per_bohr"]) > FORCE_THRESHOLD_HARTREE_PER_BOHR
        for row in comparisons.values()
    )
    passed = resolved and all(
        row["absolute_deviation_hartree_per_bohr"] <= FORCE_THRESHOLD_HARTREE_PER_BOHR
        for row in comparisons.values()
    )
    report.update(status="passed" if passed else "failed", passed=passed)
    if not resolved:
        report.update(status="blocked", blocker="unresolved_force_signal")
    write_atomic(out, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--both-x", action="store_true", help="Also check O at the same center")
    parser.add_argument("--save-density", action="store_true", help="Keep the displaced density")
    args = parser.parse_args()
    report = run_mgo_q10_force_diagnostic(
        manifest_path=args.manifest,
        out=args.out,
        both_x=args.both_x,
        save_density=args.save_density,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
