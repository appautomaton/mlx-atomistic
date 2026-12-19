"""Run one cold seven-volume MgO q10 diagnostic under run_bounded_process.py.

A fixed cutoff tests how the EOS changes as shells cross the kinetic sphere.
With --hold-shells, the kinetic cutoff scales as a^-2 to keep the *integer*
basis constant across isotropic strains. This changes the pressure derivative
and cannot be used for material properties or a transferability decision.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from mlx_atomistic.benchmarks._dft_eos_runner_core import write_atomic
from mlx_atomistic.benchmarks.dft_mgo import load_mgo_workload
from mlx_atomistic.benchmarks.dft_mgo_eos import HARTREE_TO_EV, validation_lattice_constants
from mlx_atomistic.benchmarks.dft_mgo_eos_runner import PROFILE_SPECS, run_mgo_eos_point
from mlx_atomistic.benchmarks.dft_mgo_q10_forces import _check_workload
from mlx_atomistic.benchmarks.dft_silicon import ANGSTROM_TO_BOHR


def _schedule(cutoff: int, grid: int, hold_shells: bool) -> list[float]:
    if cutoff <= 0 or grid <= 0:
        raise ValueError("use a positive cutoff and FFT edge")
    lattice = validation_lattice_constants()
    energies = [cutoff * (lattice[3] / a) ** 2 if hold_shells else float(cutoff) for a in lattice]
    # A product of two orbitals can have twice the single-orbital bandwidth.
    for a, energy in zip(lattice, energies, strict=True):
        radius = a * ANGSTROM_TO_BOHR * math.sqrt(energy) / (2 * math.pi)
        if grid <= 4 * radius:
            raise ValueError("FFT grid may alias the density bandwidth")
    return energies


def run_curve(manifest: Path, out: Path, cutoff: int, grid: int, hold_shells: bool) -> dict:
    """Run an isolated profile and retain the first failed point if SCF stalls."""

    import mlx.core as mx

    workload, _ = load_mgo_workload(manifest)
    _check_workload(workload["workload_fingerprint"])
    limit = workload["solver"]["scf"]["max_iterations"]
    schedule = _schedule(cutoff, grid, hold_shells)
    name = f"diagnostic-primitive-c{cutoff}-k4-grid{grid}"
    if hold_shells:
        name += "-held-shells"
    if name in PROFILE_SPECS:
        raise ValueError("diagnostic name already in use")
    root = out / name
    root.mkdir(parents=True, exist_ok=False)
    points = {}
    # The point runner fingerprints the registry. Isolate this CLI's temporary
    # profile from all preregistered validation names and restore it on error.
    try:
        for index in (3, 4, 5, 2, 1, 0, 6):
            settings = dict(
                PROFILE_SPECS["q10-primitive-c40-k4"],
                cutoff_hartree=schedule[index],
                fft_shape=[grid] * 3,
            )
            PROFILE_SPECS[name] = settings
            path = root / f"v{index}" / "report.json"
            path.parent.mkdir()
            report = run_mgo_eos_point(
                manifest_path=manifest, profile=name, volume_index=index, out=path
            )
            result = report["result"]
            passed = report["numerical_passed"] and result["scf_iterations"] < limit
            points[index] = {
                "volume_index": index,
                "point_fingerprint": report["point"]["point_fingerprint"],
                "cutoff_hartree": schedule[index],
                "total_energy_hartree": result["total_energy_hartree"],
                "coefficient_payload_bytes": result["observation"]["memory"][
                    "coefficient_payload_bytes"
                ],
                "numerical_passed": passed,
            }
            print(name, index, result["maximum_orbital_residual"], passed, flush=True)
            if not passed:
                break
            mx.clear_cache()
    finally:
        PROFILE_SPECS.pop(name, None)
    rows = [points[key] for key in sorted(points)]
    complete = len(rows) == 7 and all(row["numerical_passed"] for row in rows)
    summary = {
        "evidence": "project-derived",
        "scope": "Reduced-mesh shell diagnostic only. No transferability decision.",
        "hold_shells": hold_shells,
        "curve_complete": complete,
        "points": rows,
    }
    if complete:
        if hold_shells and len({r["coefficient_payload_bytes"] for r in rows}) != 1:
            raise ValueError("basis storage changed in the held-shell control")
        x = np.asarray(validation_lattice_constants()) ** 3
        x = x / x.mean() - 1
        energy = np.array([row["total_energy_hartree"] for row in rows])
        energy = (energy - energy[3]) * HARTREE_TO_EV * 1000 / 2
        de = energy - np.polyval(np.polyfit(x, energy, 2), x)
        summary["quadratic_rmse_mev_per_atom"] = float(np.sqrt(np.mean(de**2)))
    write_atomic(root / "curve.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cutoff", type=int, required=True, help="Central cutoff in Hartree")
    parser.add_argument("--grid", type=int, required=True, help="Cubic FFT edge")
    parser.add_argument("--hold-shells", action="store_true")
    args = parser.parse_args()
    return 0 if run_curve(**vars(args))["curve_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
