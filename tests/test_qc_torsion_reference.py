"""Independent PySCF B3LYP density-fitted RKS torsion regression on HOOH.

Compares uncorrected native B3LYP (VWN5) DF-RKS energies, signed torsion shifts,
and analytical 80-degree torsional slope against independent PySCF ``b3lyp5``
DF-RKS across three fixed HOOH dihedral angles. Shared atom-centered quadrature
checks implementation parity only, without claiming basis or grid convergence.
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc import (
    MolecularGrid,
    MolecularSystem,
    RKSConfig,
    build_molecular_grid,
    run_ri_rks,
    run_rks_gradient,
)

SYMBOLS = ("H", "O", "O", "H")
ORBITAL_BASIS, AUX_BASIS = "sto-3g", "def2-svp-jkfit"
NATIVE_FUNCTIONAL, PYSCF_XC = "b3lyp", "b3lyp5"

R_OO_BOHR, R_OH0_BOHR, R_OH3_BOHR = 2.76, 1.83, 1.87
ANGLE_HOO0_DEG, ANGLE_OOH3_DEG = 100.5, 102.5
TORSION_ANGLES_DEG = (45.0, 80.0, 180.0)
COMMON_ANGLE_DEG, NONSYMMETRIC_ANGLE_DEG = 180.0, 80.0
FD_STEP_RAD = 1e-4

ENERGY_ATOL_HA = 1e-9
SHIFT_ATOL_HA = 1e-9
SLOPE_ATOL_HA_PER_RAD = 2e-6

_RKS_CFG = RKSConfig(
    functional=NATIVE_FUNCTIONAL,
    grid_level="coarse",
    max_iterations=150,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
    backend="cpu",
    grid_backend="cpu",
)
_NATIVE_KW: dict[str, Any] = {
    "functional": NATIVE_FUNCTIONAL,
    "aux_basis": AUX_BASIS,
    "eri_backend": "cpu",
    "eri_precision": "fp64",
}


def _hooh_point(phi_rad: float) -> tuple[MolecularSystem, MolecularGrid, np.ndarray]:
    """Return asymmetric HOOH, its tiny atom-centered Becke grid, and ``dR/dphi``."""
    t0, t3 = math.radians(ANGLE_HOO0_DEG), math.radians(ANGLE_OOH3_DEG)
    rho0, z0 = R_OH0_BOHR * math.sin(t0), R_OH0_BOHR * math.cos(t0)
    rho3, z3 = R_OH3_BOHR * math.sin(t3), R_OO_BOHR - R_OH3_BOHR * math.cos(t3)
    c0, s0 = math.cos(-phi_rad / 3.0), math.sin(-phi_rad / 3.0)
    c3, s3 = math.cos((2.0 * phi_rad) / 3.0), math.sin((2.0 * phi_rad) / 3.0)
    positions = np.array(
        [
            [rho0 * c0, rho0 * s0, z0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, R_OO_BOHR],
            [rho3 * c3, rho3 * s3, z3],
        ],
        dtype=np.float64,
    )
    tangent = np.array(
        [
            [(rho0 / 3.0) * s0, -(rho0 / 3.0) * c0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-(2.0 * rho3 / 3.0) * s3, (2.0 * rho3 / 3.0) * c3, 0.0],
        ],
        dtype=np.float64,
    )
    system = MolecularSystem.from_positions(SYMBOLS, positions, charge=0, spin=0, unit="bohr")
    grid = build_molecular_grid(
        system, level="coarse", n_radial=8, angular_degree=7, weight_cutoff=0.0
    )
    return system, grid, tangent


def _pyscf_b3lyp5_df_energy(
    positions_bohr: np.ndarray, grid_coords_bohr: np.ndarray, grid_weights: np.ndarray
) -> float:
    """Solve uncorrected PySCF ``b3lyp5`` DF-RKS in RAM from raw geometry and quadrature."""
    gto_mod = importlib.import_module("pyscf.gto")
    dft_mod = importlib.import_module("pyscf.dft")
    atoms = [(sym, tuple(xyz)) for sym, xyz in zip(SYMBOLS, positions_bohr.tolist(), strict=True)]
    mol = gto_mod.M(
        atom=atoms, unit="Bohr", basis=ORBITAL_BASIS, charge=0, spin=0, cart=False, verbose=0
    )
    mol.max_memory = 256
    mf: Any = dft_mod.RKS(mol, xc=PYSCF_XC).density_fit(auxbasis=AUX_BASIS)
    mf.chkfile, mf.direct_scf, mf.max_memory = None, False, 256
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-11, 150
    mf.grids.coords = np.array(grid_coords_bohr, dtype=np.float64, copy=True)
    mf.grids.weights = np.array(grid_weights, dtype=np.float64, copy=True)
    energy = float(mf.kernel())
    assert mf.converged and mf.chkfile is None and isinstance(mf.with_df._cderi, np.ndarray)
    return energy


@pytest.mark.reference
def test_hooh_b3lyp_torsion_curve_and_slope_match_pyscf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare native B3LYP DF-RKS torsion shifts and 80-deg slope against PySCF b3lyp5."""
    pytest.importorskip("pyscf")
    scf_mod, lib_mod = importlib.import_module("pyscf.scf"), importlib.import_module("pyscf.lib")

    def _forbid_h5_tmp(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("PySCF attempted to create an HDF5 temporary file")

    monkeypatch.setattr(scf_mod.hf, "MUTE_CHKFILE", True)
    monkeypatch.setattr(lib_mod, "H5TmpFile", _forbid_h5_tmp)

    native_e, pyscf_e, grad_80, tangent_80 = {}, {}, None, None
    for angle_deg in TORSION_ANGLES_DEG:
        sys_a, grid_a, tan_a = _hooh_point(math.radians(angle_deg))
        if angle_deg == NONSYMMETRIC_ANGLE_DEG:
            grad_80 = run_rks_gradient(
                sys_a, ORBITAL_BASIS, grid=grid_a, rks_config=_RKS_CFG, backend="cpu", **_NATIVE_KW
            )
            native_e[angle_deg], tangent_80 = float(grad_80.total_energy), tan_a
        else:
            rks = run_ri_rks(sys_a, ORBITAL_BASIS, grid=grid_a, config=_RKS_CFG, **_NATIVE_KW)
            assert rks.converged and rks.backend_used == "cpu" and rks.grid_backend_used == "cpu"
            native_e[angle_deg] = float(rks.total_energy)
        pyscf_e[angle_deg] = _pyscf_b3lyp5_df_energy(
            sys_a.positions_bohr, grid_a.coords_bohr, grid_a.weights
        )
        np.testing.assert_allclose(
            native_e[angle_deg], pyscf_e[angle_deg], rtol=0.0, atol=ENERGY_ATOL_HA
        )

    assert grad_80 is not None and tangent_80 is not None
    for angle_deg in (45.0, NONSYMMETRIC_ANGLE_DEG):
        n_shift = native_e[angle_deg] - native_e[COMMON_ANGLE_DEG]
        p_shift = pyscf_e[angle_deg] - pyscf_e[COMMON_ANGLE_DEG]
        np.testing.assert_allclose(n_shift, p_shift, rtol=0.0, atol=SHIFT_ATOL_HA)

    # Reattach the same atom-centered grid recipe at displaced coordinates for PySCF central FD.
    phi0 = math.radians(NONSYMMETRIC_ANGLE_DEG)
    sys_p, grid_p, _ = _hooh_point(phi0 + FD_STEP_RAD)
    sys_m, grid_m, _ = _hooh_point(phi0 - FD_STEP_RAD)
    e_p = _pyscf_b3lyp5_df_energy(sys_p.positions_bohr, grid_p.coords_bohr, grid_p.weights)
    e_m = _pyscf_b3lyp5_df_energy(sys_m.positions_bohr, grid_m.coords_bohr, grid_m.weights)
    pyscf_slope = (e_p - e_m) / (2.0 * FD_STEP_RAD)

    native_slope = float(np.sum(grad_80.gradient * tangent_80))
    native_force = float(np.sum(grad_80.forces * tangent_80))
    np.testing.assert_allclose(native_slope, pyscf_slope, rtol=0.0, atol=SLOPE_ATOL_HA_PER_RAD)
    np.testing.assert_allclose(native_force, -pyscf_slope, rtol=0.0, atol=SLOPE_ATOL_HA_PER_RAD)
    assert abs(native_force - pyscf_slope) > 1e2 * SLOPE_ATOL_HA_PER_RAD
    assert abs(native_slope * (math.pi / 180.0) - pyscf_slope) > 1e2 * SLOPE_ATOL_HA_PER_RAD
    assert abs(float(np.sum(grad_80.gradient[[3, 1, 2, 0]] * tangent_80)) - pyscf_slope) > (
        1e2 * SLOPE_ATOL_HA_PER_RAD
    )
