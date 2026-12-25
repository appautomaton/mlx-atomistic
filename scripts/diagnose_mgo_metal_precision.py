"""Cold-start the 60 Ha MgO q10 v5 diagnostic in a standalone Metal process.

Use the public compensated periodic SCF path.
Reapply the final Hamiltonian to all returned orbitals with NumPy
complex128. Keep the original physical inputs and outer acceptance limits.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_atomistic._artifact_identity import sha256_file
from mlx_atomistic.benchmarks._dft_eos_runner_core import runtime_fingerprint
from mlx_atomistic.benchmarks.dft_mgo import load_mgo_workload
from mlx_atomistic.benchmarks.dft_mgo_eos import validation_lattice_constants
from mlx_atomistic.benchmarks.dft_mgo_eos_runner import (
    PROFILE_SPECS,
    _kpoint_mesh,
    _scf_config,
    _system_geometry,
)
from mlx_atomistic.benchmarks.dft_mgo_q10_forces import _check_workload
from mlx_atomistic.benchmarks.dft_silicon import ANGSTROM_TO_BOHR
from mlx_atomistic.dft import PeriodicDFTSystem, read_gth, run_periodic_scf
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.periodic_gth import (
    PeriodicGTHNonlocalOperator,
    _ProjectorCache,
    gth_local_potential_grid,
)
from mlx_atomistic.dft.potentials import hartree_potential

_SYSTEM = "fe9b869c19a1073e7ee51000cbcb5809e8c01eacbf4900a2a5f407440456ac4e"
_INNER_TOL = 1.45e-6


class _ObservedPBE:
    """Keep the last input to PBE, since SCF returns the output density."""

    name = ProductionPBEExchangeCorrelation.name

    def evaluate(self, density, grid=None, *, density_floor=1e-12):
        self.density = density
        self.result = ProductionPBEExchangeCorrelation().evaluate(
            density, grid, density_floor=density_floor
        )
        return self.result


def _residuals(point, nonlocal_op, potential):
    """Check the last input potential, without rebuilding it from the output density."""
    layout = point.basis._layout
    indices = layout._active_flat_indices_np
    grid = np.asarray(point.eigen.coefficients, dtype=np.complex128)
    x = grid.reshape(8, -1)[:, indices]
    kinetic = np.asarray(layout._active_kinetic_energies, dtype=np.float64)
    beta = np.asarray(nonlocal_op._projectors_compact(), dtype=np.complex128)
    coupling = np.asarray(nonlocal_op._flattened_coupling, dtype=np.complex128)
    axes = (-3, -2, -1)
    local = np.fft.fftn(np.fft.ifftn(grid, axes=axes) * potential, axes=axes)
    action = x * kinetic + local.reshape(8, -1)[:, indices]
    action += (beta.T @ (coupling @ (beta.conj() @ x.T))).T
    return np.linalg.norm(action - x * np.asarray(point.eigen.eigenvalues)[:, None], axis=1)


def _run(manifest: Path):
    if mx.default_device().type != mx.DeviceType.gpu or not mx.metal.is_available():
        raise RuntimeError("This diagnostic requires Metal")
    workload, paths = load_mgo_workload(manifest)
    _check_workload(workload["workload_fingerprint"])
    settings = PROFILE_SPECS["q10-primitive-c40-k4"]
    cell, positions = _system_geometry(
        workload["primitive_system"], validation_lattice_constants()[5] * ANGSTROM_TO_BOHR
    )
    system = PeriodicDFTSystem(
        cell,
        [48] * 3,
        positions,
        electron_count=16,
        pseudopotentials=(
            read_gth(paths["mg_q10"], element="Mg", name="GTH-PBE-q10"),
            read_gth(paths["o_q6"], element="O", name="GTH-PBE-q6"),
        ),
    )
    if system.fingerprint != _SYSTEM:
        raise ValueError("Unexpected MgO v5 system identity")
    cfg = _scf_config(workload, max_batch_transient_bytes=settings["max_batch_transient_bytes"])
    cfg = replace(
        cfg,
        hpsi_precision="compensated",
        max_iterations=22,
        davidson=replace(cfg.davidson, tolerance=_INNER_TOL),
    )
    xc = _ObservedPBE()
    calls = 0
    max_live = 0

    def observe(event):
        nonlocal calls, max_live
        if event["event"] == "compensated_hpsi":
            calls += 1
            max_live = max(max_live, mx.get_active_memory() + mx.get_cache_memory())

    observer = RuntimeObserver(callback=observe)
    result = run_periodic_scf(
        system,
        cutoff_hartree=60.0,
        kpoint_mesh=_kpoint_mesh(settings, cell),
        n_bands=8,
        config=cfg,
        xc_functional=xc,
        observer=observer,
    )
    if (
        not calls
        or calls != observer.snapshot()["work_counters"]["hpsi_calls"]
        or len(result.owned_kpoints) != 8
    ):
        raise RuntimeError("Expected all eight explicit lanes and compensated Metal actions")
    local = gth_local_potential_grid(
        system.pseudopotentials, result.kpoints[0].basis, system.positions
    )
    potential = np.asarray(
        local + hartree_potential(xc.density, system.grid) + xc.result.potential, dtype=np.float64
    )
    lanes = []
    with _ProjectorCache() as cache_:
        for point in result.kpoints:
            op = PeriodicGTHNonlocalOperator(
                system.pseudopotentials, point.basis, system.positions, cache=cache_
            )
            residuals = _residuals(point, op, potential)
            lanes.append(
                dict(
                    kpoint=point.reduced_kpoint,
                    metal_max=float(np.max(np.asarray(point.eigen.residuals))),
                    cpu_max=float(residuals.max()),
                    orthogonality=point.eigen.orthonormality_error,
                )
            )
    gates = workload["numerical_gates"]
    passed = (
        bool(result.converged)
        and len(lanes) == 8
        and np.isfinite(result.total_energy)
        and abs(result.electron_count - 16) <= gates["electron_count_abs_per_cell"]
        and all(
            row["orthogonality"] <= gates["orthonormality_max"]
            and row["metal_max"] <= cfg.orbital_tolerance
            and row["cpu_max"] <= cfg.orbital_tolerance
            for row in lanes
        )
    )
    return dict(
        evidence="project-derived",
        scope="Cold 60 Ha v5 reduced mesh only",
        calibration_eligible=False,
        manifest_sha256=sha256_file(manifest),
        system=system.fingerprint,
        runtime=runtime_fingerprint(),
        script_sha256=sha256_file(Path(__file__)),
        device=str(mx.default_device()),
        metal_local_calls=calls,
        batch_policy=result.batch_policy,
        inner_tolerance=_INNER_TOL,
        orbital_gate=cfg.orbital_tolerance,
        max_sampled_active_plus_cache_bytes=max_live,
        iterations=result.iterations,
        final_iteration=result.history[-1],
        lanes=lanes,
        passed=bool(passed),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if not mx.metal.is_available():
        raise RuntimeError("This diagnostic requires Metal")
    mx.set_default_device(mx.gpu)
    mx.set_default_stream(mx.new_stream(mx.gpu))
    old = mx.set_cache_limit(180 << 20)
    try:
        report = _run(args.manifest)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    finally:
        mx.set_cache_limit(old)


if __name__ == "__main__":
    raise SystemExit(main())
