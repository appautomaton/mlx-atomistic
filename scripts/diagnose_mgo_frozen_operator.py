"""Test a single MgO Hamiltonian at the saved density of a reduced q10 point.

Rebuild the operator on the selected device. Diagonalize its rounded inputs
in complex128, round the orbitals and eigenvalues once, then measure the
additional error of one production application on those same eigenvectors.
The reconstructed density is a probe, not the last SCF input or an EOS point.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy.linalg import eigh

from mlx_atomistic._artifact_identity import sha256_file
from mlx_atomistic.benchmarks._dft_eos_runner_core import runtime_fingerprint
from mlx_atomistic.benchmarks.dft_mgo import load_mgo_workload
from mlx_atomistic.benchmarks.dft_mgo_eos_runner import (
    _kpoint_mesh,
    _scf_config,
    _system_geometry,
)
from mlx_atomistic.benchmarks.dft_mgo_q10_forces import _check_workload
from mlx_atomistic.benchmarks.dft_silicon import ANGSTROM_TO_BOHR
from mlx_atomistic.dft import PeriodicDFTSystem, read_gth
from mlx_atomistic.dft._periodic_scf_engine import (
    PeriodicKohnShamOperator,
    _PeriodicSCFController,
    _ProjectorCache,
)


def _dense_hamiltonian(g, kinetic, potential, beta, coupling):
    """Build H[G,G'] = T + V[G-G'] + B D B†, keeping temporaries bounded."""

    vg = np.fft.fftn(np.asarray(potential, dtype=np.float64), norm="forward")
    h = np.empty((len(g), len(g)), dtype=np.complex128, order="F")
    for start in range(0, len(g), 256):
        rows = slice(start, start + 256)
        diff = g[rows, None, :] - g[None, :, :]
        h[rows] = vg[tuple(diff.transpose(2, 0, 1))] + (beta[:, rows].T @ coupling) @ beta.conj()
    h[np.diag_indices(len(g))] += kinetic
    if not np.allclose(h, h.T.conj(), atol=1e-11, rtol=0):
        raise ValueError("reconstructed Hamiltonian is not Hermitian")
    return h


def _probe(basis, potential, nonlocal_op):
    layout = basis._layout
    kinetic = np.asarray(layout._active_kinetic_energies, dtype=np.float64)
    beta = np.asarray(nonlocal_op._projectors_compact(), dtype=np.complex128)
    coupling = np.asarray(nonlocal_op._flattened_coupling, dtype=np.complex128)
    h = _dense_hamiltonian(layout._active_integer_g_np, kinetic, potential, beta, coupling)
    e, c = eigh(h, subset_by_index=(0, 7))
    cq, eq = c.astype(np.complex64), e.astype(np.float32)
    grid = layout.unpack_fresh(mx.array(cq.T.copy()), single=False)

    def action(op):
        full = np.asarray(op.apply(grid)).reshape((8, -1))
        return full[:, layout._active_flat_indices_np].T

    def norms(values):
        return np.linalg.norm(values, axis=0).tolist()

    actual = action(PeriodicKohnShamOperator(basis, potential, nonlocal_op))
    exact = h @ cq
    exact_nonlocal = beta.T @ (coupling @ (beta.conj() @ cq))
    local_kinetic = action(PeriodicKohnShamOperator(basis, potential))
    return {
        "basis_size": len(h),
        "k_cartesian": basis.kpoint_cartesian,
        "dense_residual": norms(h @ c - c * e),
        "rounded_residual": norms(exact - cq * eq),
        "mlx_residual": norms(actual - cq * eq),
        "action_error": norms(actual - exact),
        "local_plus_kinetic_error": norms(local_kinetic - (exact - exact_nonlocal)),
        "nonlocal_error": norms(action(nonlocal_op) - exact_nonlocal),
    }


def diagnose(manifest: Path, point: Path, lane: int) -> dict:
    workload, resources = load_mgo_workload(manifest)
    _check_workload(workload["workload_fingerprint"])
    report = json.loads(point.read_text())
    spec = report["point"]
    density = point.with_name("density.npy")
    if not (
        spec["workload_fingerprint"] == workload["workload_fingerprint"]
        and spec["runtime_fingerprint"] == runtime_fingerprint()
        and spec["pseudopotential_mode"] == "q10"
        and spec["cell_representation"] == "primitive"
        and spec["symmetry_reduction"] == "full_cubic_point_group"
        and report["result"]["density_artifact"]["sha256"] == sha256_file(density)
    ):
        raise ValueError("expected the original q10 point, matching runtime and saved density")
    cell, positions = _system_geometry(
        workload["primitive_system"], spec["lattice_constant_angstrom"] * ANGSTROM_TO_BOHR
    )
    system = PeriodicDFTSystem(
        cell,
        spec["fft_shape"],
        positions,
        electron_count=16,
        pseudopotentials=(
            read_gth(resources["mg_q10"], element="Mg", name="GTH-PBE-q10"),
            read_gth(resources["o_q6"], element="O", name="GTH-PBE-q6"),
        ),
    )
    if report["method"]["system_fingerprint"] != system.fingerprint:
        raise ValueError("system fingerprint mismatch")
    with _ProjectorCache() as cache:
        ctrl = _PeriodicSCFController.create(
            system,
            cutoff_hartree=spec["cutoff_hartree"],
            kpoint_mesh=_kpoint_mesh(spec, cell),
            n_bands=8,
            config=_scf_config(
                workload, max_batch_transient_bytes=spec["max_batch_transient_bytes"]
            ),
            xc_functional=None,
            initial_density=mx.array(np.load(density, allow_pickle=False)),
            initial_coefficients=None,
            basis_integer_g=None,
            observer=None,
            projector_cache=cache,
            resume_state=None,
            checkpoint_callback=None,
            checkpoint_iteration=None,
        )
        if lane not in ctrl.setup.owned_indices:
            raise ValueError("expected an explicit k-point lane")
        _, _, potential = ctrl._effective_potential()
        return {
            "evidence": "project-derived",
            "scope": "One frozen operator, eight occupied bands. No SCF or EOS decision.",
            "device": str(mx.default_device()),
            "report_sha256": sha256_file(point),
            "density_sha256": sha256_file(density),
            "lane": lane,
            **_probe(ctrl.setup.bases[lane], potential, ctrl.setup.nonlocal_operators[lane]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--point", type=Path, required=True, help="Path to one report.json")
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    device = mx.cpu if args.device == "cpu" else mx.gpu
    mx.set_default_device(device)
    mx.set_default_stream(mx.new_stream(device))
    print(json.dumps(diagnose(args.manifest, args.point, args.lane), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
