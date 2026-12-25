"""Cold-start the 60 Ha MgO q10 v5 diagnostic in a standalone Metal process.

Only this probe substitutes a compensated separable Fourier sum for the local
FFT pair. Reapply the final Hamiltonian to all returned orbitals with NumPy
complex128. Keep the original physical inputs and outer acceptance limits.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import cache
from math import prod
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

import mlx_atomistic.dft.periodic_gth as gth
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
from mlx_atomistic.dft import PeriodicDFTSystem, read_gth
from mlx_atomistic.dft._compact import _CompactBatch
from mlx_atomistic.dft._periodic_scf_engine import _PeriodicSCFController, _ProjectorCache

_SYSTEM = "fe9b869c19a1073e7ee51000cbcb5809e8c01eacbf4900a2a5f407440456ac4e"
_INNER_TOL = 1.45e-6
_CHUNK = 32


@cache
def _kernel():
    # One thread per Fourier coefficient. The table is rounded once from complex128.
    return mx.fast.metal_kernel(
        name="compensated_fourier",
        input_names=["x", "w", "s"],
        output_names=["out"],
        source="""
        uint i = thread_position_in_grid.x;
        uint n = s[0], stride = s[1];
        uint k = (i / stride) % n;
        uint first = i - k * stride;
        float2 acc = 0, c = 0;
        for (uint j = 0; j < n; j++) {
            uint r = 2 * ((k * j) % n), t = 2 * (first + j * stride);
            float2 a = float2(x[t], x[t+1]);
            float2 b = float2(w[r], w[r+1]);
            float2 term = a.x * b + a.y * float2(-b.y, b.x);
            float2 y = term - c;
            float2 v = acc + y;
            c = (v - acc) - y;
            acc = v;
        }
        out[i*2] = acc.x;
        out[i*2+1] = acc.y;
        """,
    )


def _transform(z, axis, roots):
    n = z.shape[axis]
    stride = prod(z.shape[z.ndim + axis + 1 :])
    (out,) = _kernel()(
        inputs=[z.view(mx.float32), roots.view(mx.float32), mx.array([n, stride])],
        output_shapes=[(*z.shape[:-1], 2 * z.shape[-1])],
        output_dtypes=[mx.float32],
        grid=(z.size, 1, 1),
        threadgroup=(128, 1, 1),
    )
    return out.view(mx.complex64)


def _local_pair(z, field, roots):
    """Return the potential action and the normalized inverse transform."""
    for axis in (-1, -2, -3):
        z = _transform(z, axis, roots)
    size = prod(z.shape[-3:])
    orbitals = z / size
    z = z * field
    forward = mx.conjugate(roots)
    for axis in (-3, -2, -1):
        z = _transform(z, axis, forward)
    return z, orbitals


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
    cfg = replace(cfg, max_iterations=22, davidson=replace(cfg.davidson, tolerance=_INNER_TOL))
    roots = mx.array(np.exp(2j * np.pi * np.arange(48) / 48).astype(np.complex64))
    calls = 0
    live = []

    def local(batch, potential):
        nonlocal calls
        calls += 1
        field = batch._batched_potential_field(potential)
        transformed, orbitals = _local_pair(batch.scatter(), field, roots)
        return batch.gather(transformed) / batch.grid_size, orbitals

    # These private hooks apply only in the dedicated CLI process and unwind on failure.
    with (
        _ProjectorCache() as cache_,
        patch.object(gth, "_GTH_OVERLAP_CHUNK_SIZE", _CHUNK),
        patch.object(_CompactBatch, "_apply_local_with_unscaled_real", local),
    ):
        ctrl = _PeriodicSCFController.create(
            system,
            cutoff_hartree=60.0,
            kpoint_mesh=_kpoint_mesh(settings, cell),
            n_bands=8,
            config=cfg,
            xc_functional=None,
            initial_density=None,
            initial_coefficients=None,
            basis_integer_g=None,
            observer=None,
            projector_cache=cache_,
            resume_state=None,
            checkpoint_callback=None,
            checkpoint_iteration=None,
        )
        original = ctrl._effective_potential
        last = None

        def capture():
            nonlocal last
            hartree, xc, last = original()
            live.append(mx.get_active_memory() + mx.get_cache_memory())
            return hartree, xc, last

        with patch.object(ctrl, "_effective_potential", capture):
            result = ctrl.run()
        if last is None or not calls or tuple(ctrl.setup.owned_indices) != tuple(range(8)):
            raise RuntimeError("Expected all eight explicit lanes and Metal local actions")
        potential = np.asarray(last, dtype=np.float64)
        lanes = []
        for i, point in enumerate(result.kpoints):
            residuals = _residuals(point, ctrl.setup.nonlocal_operators[i], potential)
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
        projector_chunk=_CHUNK,
        inner_tolerance=_INNER_TOL,
        orbital_gate=cfg.orbital_tolerance,
        max_sampled_active_plus_cache_bytes=max(live),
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
