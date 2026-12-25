"""Generate frozen float64 PySCF reference data for molecular Kohn-Sham DFT tests.

Runs strictly inside the persistent external reference environment via:

    python3 scripts/run_ref.py scripts/generate_pyscf_mol_dft_reference.py

Uses only the Python standard library, NumPy, and PySCF so the external
reference environment never needs ``mlx_atomistic`` installed. Supports
``--verify-live <fixture>`` to recompute a broad live cross-section in PySCF
and check every numerical value against the committed fixture within ``1e-10``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyscf
from pyscf import dft, gto, lib, qmmm
from pyscf.dft import libxc

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "tests" / "fixtures" / "qc" / "mol_dft_pyscf_reference.json"

# Exact mapping between mlx_atomistic functional names and PySCF libxc strings.
# Note that mlx_atomistic uses VWN5 in both "lda" and "b3lyp", matching
# PySCF "lda,vwn5" and "b3lyp5" rather than VWN-RPA ("svwn") or VWN3 ("b3lyp").
XC_MAP: dict[str, str] = {
    "lda": "lda,vwn5",
    "pbe": "pbe,pbe",
    "blyp": "b88,lyp",
    "pbe0": "pbe0",
    "b3lyp": "b3lyp5",
    "cam-b3lyp": "camb3lyp",
}
ALL_FUNCTIONALS: tuple[str, ...] = tuple(XC_MAP.keys())
HYBRID_AND_PBE: tuple[str, ...] = ("pbe", "pbe0", "cam-b3lyp")
TDA_GRAD_FUNCTIONALS: tuple[str, ...] = ("lda", "pbe", "pbe0", "cam-b3lyp")

# Treutler-Ahlrichs M4 radial scale factors in Bohr for the shared grid builder.
_TA_XI_BOHR: dict[int, float] = {
    1: 0.8,
    6: 1.1,
    7: 0.9,
    8: 1.1,
}

_ELEMENT_Z: dict[str, int] = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
}

# Molecular geometries in Bohr. Displaced slightly from equilibrium so every
# ground-state and excited-state nuclear gradient has nontrivial magnitude.
H2O_SYMBOLS: tuple[str, ...] = ("O", "H", "H")
H2O_POSITIONS_BOHR: list[list[float]] = [
    [0.0, 0.0, 0.22],
    [0.0, 1.44, -0.88],
    [0.0, -1.42, -0.90],
]

CH2O_SYMBOLS: tuple[str, ...] = ("C", "O", "H", "H")
CH2O_POSITIONS_BOHR: list[list[float]] = [
    [0.0, 0.0, -1.02],
    [0.0, 0.0, 1.28],
    [0.0, 1.78, -2.14],
    [0.0, -1.75, -2.16],
]

CH3_SYMBOLS: tuple[str, ...] = ("C", "H", "H", "H")
CH3_POSITIONS_BOHR: list[list[float]] = [
    [0.0, 0.0, 0.08],
    [2.06, 0.0, -0.02],
    [-1.02, 1.78, -0.03],
    [-1.03, -1.77, -0.03],
]

CH2_SYMBOLS: tuple[str, ...] = ("C", "H", "H")
CH2_POSITIONS_BOHR: list[list[float]] = [
    [0.0, 0.0, 0.12],
    [0.0, 1.92, -0.78],
    [0.0, -1.89, -0.81],
]

QMMM_COORDS_BOHR: list[list[float]] = [
    [4.5, 0.5, 0.2],
    [-3.8, -1.2, 1.5],
]
QMMM_CHARGES: list[float] = [0.45, -0.45]


def build_shared_becke_grid(
    symbols: tuple[str, ...],
    positions_bohr: list[list[float]],
    *,
    n_radial: int,
    n_theta: int,
    weight_cutoff: float = 1e-18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a deterministic atom-centered Becke-Treutler-Gauss-Legendre grid.

    Uses only NumPy (Golub-Welsch tridiagonal diagonalization for polar nodes,
    uniform azimuthal nodes, Treutler-Ahlrichs M4 radial mapping, and homonuclear
    Becke p=3 cell weights) with strictly positive weights.
    """

    positions = np.asarray(positions_bohr, dtype=np.float64)
    n_atoms = len(symbols)

    k = np.arange(1, n_theta, dtype=np.float64)
    off = k / np.sqrt(4.0 * k * k - 1.0)
    jac = np.diag(off, 1) + np.diag(off, -1)
    mu, vecs = np.linalg.eigh(jac)
    w_mu = 2.0 * (vecs[0, :] ** 2)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))

    n_phi = 2 * n_theta
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    w_phi = (2.0 * math.pi) / float(n_phi)
    ux = (sin_theta[:, None] * np.cos(phi)[None, :]).ravel()
    uy = (sin_theta[:, None] * np.sin(phi)[None, :]).ravel()
    uz = np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel()
    u_xyz = np.column_stack((ux, uy, uz))
    w_ang = np.broadcast_to(w_mu[:, None] * w_phi, (n_theta, n_phi)).ravel()

    idx = np.arange(1, n_radial + 1, dtype=np.float64)
    theta_r = idx * (math.pi / float(n_radial + 1))
    x = np.cos(theta_r)
    ln2 = math.log(2.0)
    log_t = np.log(2.0 / (1.0 - x))
    pow_t = np.power(1.0 + x, 0.6)

    diff_ab = positions[:, None, :] - positions[None, :, :]
    r_ab = np.linalg.norm(diff_ab, axis=-1)
    np.fill_diagonal(r_ab, 1.0)

    coords_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    atoms_list: list[np.ndarray] = []

    for ia, sym in enumerate(symbols):
        z = _ELEMENT_Z[sym]
        xi = _TA_XI_BOHR.get(z, 1.0)
        pref = xi / ln2
        rad = pref * pow_t * log_t
        dr_dx = pref * pow_t * ((0.6 / (1.0 + x)) * log_t + 1.0 / (1.0 - x))
        w_rad = (math.pi / float(n_radial + 1)) * np.sin(theta_r) * dr_dx * rad * rad

        pts = (positions[ia][None, None, :] + rad[:, None, None] * u_xyz[None, :, :]).reshape(-1, 3)
        w0 = (w_rad[:, None] * w_ang[None, :]).ravel()

        r_pa = np.linalg.norm(pts[:, None, :] - positions[None, :, :], axis=-1)
        p_cell = np.ones((pts.shape[0], n_atoms), dtype=np.float64)
        for a in range(n_atoms):
            for b in range(a + 1, n_atoms):
                mu_ab = (r_pa[:, a] - r_pa[:, b]) / r_ab[a, b]
                f = mu_ab
                for _ in range(3):
                    f = 1.5 * f - 0.5 * f * f * f
                p_cell[:, a] *= 0.5 * (1.0 - f)
                p_cell[:, b] *= 0.5 * (1.0 + f)
        w_becke = p_cell[:, ia] / np.sum(p_cell, axis=1)
        w = w0 * w_becke
        keep = w > weight_cutoff
        coords_list.append(pts[keep])
        weights_list.append(w[keep])
        atoms_list.append(np.full(int(np.sum(keep)), ia, dtype=np.int64))

    coords = np.ascontiguousarray(np.vstack(coords_list), dtype=np.float64)
    weights = np.ascontiguousarray(np.concatenate(weights_list), dtype=np.float64)
    atom_indices = np.ascontiguousarray(np.concatenate(atoms_list), dtype=np.int64)
    assert np.all(weights > 0.0)
    return coords, weights, atom_indices


def _grid_stats(coords: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
    return {
        "n_points": int(weights.size),
        "weight_sum": float(np.sum(weights)),
        "coord_l2_norm": float(np.linalg.norm(coords)),
    }


def _make_mol(
    symbols: tuple[str, ...],
    positions_bohr: list[list[float]],
    *,
    basis: str,
    charge: int = 0,
    spin: int = 0,
) -> gto.Mole:
    return gto.M(
        atom=[(sym, tuple(pos)) for sym, pos in zip(symbols, positions_bohr, strict=True)],
        unit="Bohr",
        basis=basis,
        charge=charge,
        spin=spin,
        cart=False,
        verbose=0,
    )


def _solve_casida_rpa_exact(
    mf: Any,
    *,
    singlet: bool,
    n_roots: int,
) -> tuple[list[float], list[float]]:
    """Solve full Casida RPA via exact symmetric reduction of PySCF's DF vind operator.

    Both the pure semilocal ``CasidaTDDFT`` operator (dimension ``n_ov``) and
    the hybrid ``TDDFT`` operator (dimension ``2 * n_ov``) are extracted
    directly from PySCF's own ``td.gen_vind(mf)`` and diagonalized with
    ``np.linalg.eigh``. This avoids Davidson convergence instability across
    OpenMP thread counts and yields machine-exact FP64 Casida excitation
    energies and length-gauge oscillator strengths.
    """

    td = mf.TDDFT()
    td.nstates = n_roots
    td.singlet = singlet
    n_occ = int(np.sum(mf.mo_occ > 0))
    n_vir = int(mf.mo_coeff.shape[1] - n_occ)
    n_ov = n_occ * n_vir
    vind, hdiag = td.gen_vind(mf)
    if len(hdiag) == n_ov:
        # Pure semilocal functional: PySCF vind applies
        # Omega = diag(sqrt(eps_diff)) (A + B) diag(sqrt(eps_diff)).
        eye = np.eye(n_ov, dtype=np.float64)
        omega2_mat = vind(eye).T
        sym_err = float(np.max(np.abs(omega2_mat - omega2_mat.T)))
        if sym_err > 1e-11:
            msg = f"asymmetric semilocal Casida operator: max diff = {sym_err:.3e}"
            raise RuntimeError(msg)
        w2, z_vecs = np.linalg.eigh(0.5 * (omega2_mat + omega2_mat.T))
        if float(w2[0]) <= 1e-12:
            msg = f"semilocal Casida operator is not positive definite: min w2 = {float(w2[0]):.3e}"
            raise RuntimeError(msg)
        eps_diff = (mf.mo_energy[n_occ:][None, :] - mf.mo_energy[:n_occ][:, None]).ravel()
        if float(np.min(eps_diff)) <= 1e-12:
            msg = f"non-positive orbital energy gap: min eps_diff = {float(np.min(eps_diff)):.3e}"
            raise RuntimeError(msg)
        omegas = np.sqrt(w2[:n_roots])
        d_half = np.sqrt(eps_diff)
        d_invh = 1.0 / d_half
        u_vecs = (d_half[:, None] * z_vecs[:, :n_roots]) / np.sqrt(omegas)[None, :]
        v_vecs = (d_invh[:, None] * z_vecs[:, :n_roots]) * np.sqrt(omegas)[None, :]
        td.e = omegas
        scale = 0.5 / math.sqrt(2.0)
        td.xy = [
            (
                (scale * (u_vecs[:, k] + v_vecs[:, k])).reshape(n_occ, n_vir),
                (scale * (u_vecs[:, k] - v_vecs[:, k])).reshape(n_occ, n_vir),
            )
            for k in range(n_roots)
        ]
        osc = td.oscillator_strength() if singlet else np.zeros(n_roots, dtype=np.float64)
        return omegas.tolist(), np.asarray(osc, dtype=np.float64).tolist()

    assert len(hdiag) == 2 * n_ov
    eye = np.eye(n_ov, dtype=np.float64)
    apb = vind(np.hstack([eye, eye]))[:, :n_ov].T
    amb = vind(np.hstack([eye, -eye]))[:, :n_ov].T
    sym_err_p = float(np.max(np.abs(apb - apb.T)))
    sym_err_m = float(np.max(np.abs(amb - amb.T)))
    if sym_err_p > 1e-11 or sym_err_m > 1e-11:
        msg = f"asymmetric Casida operator: ApB={sym_err_p:.3e}, AmB={sym_err_m:.3e}"
        raise RuntimeError(msg)

    apb_sym = 0.5 * (apb + apb.T)
    amb_sym = 0.5 * (amb + amb.T)
    evals_m, evecs_m = np.linalg.eigh(amb_sym)
    if float(evals_m[0]) <= 1e-12:
        msg = f"(A - B) is not positive definite: min eig = {float(evals_m[0]):.3e}"
        raise RuntimeError(msg)

    m_half = (evecs_m * np.sqrt(evals_m)[None, :]) @ evecs_m.T
    m_invh = (evecs_m / np.sqrt(evals_m)[None, :]) @ evecs_m.T
    omega_mat = m_half @ apb_sym @ m_half
    omega_mat = 0.5 * (omega_mat + omega_mat.T)
    w2, z_vecs = np.linalg.eigh(omega_mat)
    if float(w2[0]) <= 1e-12:
        msg = f"(A + B) is not positive definite: min omega^2 = {float(w2[0]):.3e}"
        raise RuntimeError(msg)

    omegas = np.sqrt(w2[:n_roots])
    u_vecs = (m_half @ z_vecs[:, :n_roots]) / np.sqrt(omegas)[None, :]
    v_vecs = (m_invh @ z_vecs[:, :n_roots]) * np.sqrt(omegas)[None, :]
    td.e = omegas
    # PySCF oscillator_strength expects norm(X)^2 - norm(Y)^2 = 0.5 per spin channel.
    scale = 0.5 / math.sqrt(2.0)
    td.xy = [
        (
            (scale * (u_vecs[:, k] + v_vecs[:, k])).reshape(n_occ, n_vir),
            (scale * (u_vecs[:, k] - v_vecs[:, k])).reshape(n_occ, n_vir),
        )
        for k in range(n_roots)
    ]
    osc = td.oscillator_strength() if singlet else np.zeros(n_roots, dtype=np.float64)
    return omegas.tolist(), np.asarray(osc, dtype=np.float64).tolist()


_EXACT_TDA_MAX_DIM = 300


def _run_tda_rks(
    mf: Any,
    *,
    singlet: bool,
    n_roots: int,
    conv_tol: float = 1e-6,
) -> tuple[list[float], list[float]]:
    td = mf.TDA()
    td.nstates = n_roots
    td.singlet = singlet
    vind, hdiag = td.gen_vind(mf)
    n_ov = len(hdiag)
    if n_ov <= _EXACT_TDA_MAX_DIM:
        # Exact dense diagonalization eliminates Davidson eigenvector drift across thread counts.
        amat = vind(np.eye(n_ov, dtype=np.float64)).T
        sym_err = float(np.max(np.abs(amat - amat.T)))
        if sym_err > 1e-11:
            msg = f"asymmetric RKS-TDA operator (singlet={singlet}): max diff = {sym_err:.3e}"
            raise RuntimeError(msg)
        evals, evecs = np.linalg.eigh(0.5 * (amat + amat.T))
        n_occ = int(np.sum(mf.mo_occ > 0))
        n_vir = int(mf.mo_coeff.shape[1] - n_occ)
        td.e = evals[:n_roots]
        scale = 1.0 / math.sqrt(2.0)
        td.xy = [
            ((scale * evecs[:, k]).reshape(n_occ, n_vir), 0)
            for k in range(n_roots)
        ]
        osc = td.oscillator_strength() if singlet else np.zeros(n_roots, dtype=np.float64)
        return (
            np.asarray(td.e, dtype=np.float64).tolist(),
            np.asarray(osc, dtype=np.float64).tolist(),
        )
    td.conv_tol = conv_tol
    td.lindep = 1e-14
    td.max_cycle = 200
    energies, _ = td.kernel()
    if not all(td.converged):
        msg = f"PySCF RKS-TDA did not converge (singlet={singlet}): {td.converged}"
        raise RuntimeError(msg)
    osc = td.oscillator_strength() if singlet else np.zeros(n_roots, dtype=np.float64)
    return (
        np.asarray(energies, dtype=np.float64).tolist(),
        np.asarray(osc, dtype=np.float64).tolist(),
    )


def _run_utda(
    mf: Any,
    *,
    n_roots: int,
    conv_tol: float = 1e-6,
) -> tuple[list[float], list[float]]:
    td = mf.TDA()
    td.nstates = n_roots
    vind, hdiag = td.gen_vind(mf)
    n_tot = len(hdiag)
    if n_tot <= _EXACT_TDA_MAX_DIM:
        amat = vind(np.eye(n_tot, dtype=np.float64)).T
        sym_err = float(np.max(np.abs(amat - amat.T)))
        if sym_err > 1e-11:
            msg = f"asymmetric UKS-TDA operator: max diff = {sym_err:.3e}"
            raise RuntimeError(msg)
        evals, evecs = np.linalg.eigh(0.5 * (amat + amat.T))
        na_occ = int(np.sum(mf.mo_occ[0] > 0))
        nb_occ = int(np.sum(mf.mo_occ[1] > 0))
        n_mo = int(mf.mo_coeff[0].shape[1])
        na_vir = n_mo - na_occ
        nb_vir = n_mo - nb_occ
        n_a = na_occ * na_vir
        td.e = evals[:n_roots]
        td.xy = [
            (
                (
                    evecs[:n_a, k].reshape(na_occ, na_vir),
                    evecs[n_a:, k].reshape(nb_occ, nb_vir),
                ),
                (0, 0),
            )
            for k in range(n_roots)
        ]
        osc = td.oscillator_strength()
        return (
            np.asarray(td.e, dtype=np.float64).tolist(),
            np.asarray(osc, dtype=np.float64).tolist(),
        )
    td.conv_tol = conv_tol
    td.lindep = 1e-14
    td.max_cycle = 200
    energies, _ = td.kernel()
    if not all(td.converged):
        msg = f"PySCF UKS-TDA did not converge: {td.converged}"
        raise RuntimeError(msg)
    osc = td.oscillator_strength()
    return (
        np.asarray(energies, dtype=np.float64).tolist(),
        np.asarray(osc, dtype=np.float64).tolist(),
    )


def _generate_pointwise_xc() -> dict[str, Any]:
    """Evaluate all 6 functionals on 16 deterministic spin-polarized grid points."""

    rng = np.random.default_rng(20260401)
    n_pts = 16
    rho_a = np.exp(rng.uniform(-6.0, 1.0, n_pts))
    rho_b = np.exp(rng.uniform(-6.0, 1.0, n_pts))
    grad_a = rng.normal(0.0, 0.5, (3, n_pts))
    grad_b = rng.normal(0.0, 0.5, (3, n_pts))
    rho_tot = rho_a + rho_b
    grad_tot = grad_a + grad_b

    inp_rks_gga = np.vstack([rho_tot[None, :], grad_tot])
    inp_uks_gga = (np.vstack([rho_a[None, :], grad_a]), np.vstack([rho_b[None, :], grad_b]))
    inp_uks_lda = (rho_a, rho_b)

    rks_out: dict[str, Any] = {}
    uks_out: dict[str, Any] = {}
    for name, pyscf_xc in XC_MAP.items():
        is_gga = name != "lda"
        exc_r, vxc_r, *_ = libxc.eval_xc(
            pyscf_xc, inp_rks_gga if is_gga else rho_tot, spin=0, deriv=1
        )
        vr_r = vxc_r[0]
        vs_r = vxc_r[1] if len(vxc_r) > 1 and vxc_r[1] is not None else np.zeros(n_pts)
        rks_out[name] = {
            "exc_vol": (exc_r * rho_tot).tolist(),
            "v_rho": vr_r.tolist(),
            "v_sigma": vs_r.tolist(),
        }

        exc_u, vxc_u, *_ = libxc.eval_xc(
            pyscf_xc, inp_uks_gga if is_gga else inp_uks_lda, spin=1, deriv=1
        )
        vr_u = vxc_u[0]
        vs_u = vxc_u[1] if len(vxc_u) > 1 and vxc_u[1] is not None else np.zeros((n_pts, 3))
        uks_out[name] = {
            "exc_vol": (exc_u * rho_tot).tolist(),
            "v_rho_a": vr_u[:, 0].tolist(),
            "v_rho_b": vr_u[:, 1].tolist(),
            "v_sigma_aa": vs_u[:, 0].tolist(),
            "v_sigma_ab": vs_u[:, 1].tolist(),
            "v_sigma_bb": vs_u[:, 2].tolist(),
        }

    return {
        "rho_a": rho_a.tolist(),
        "rho_b": rho_b.tolist(),
        "grad_a": grad_a.tolist(),
        "grad_b": grad_b.tolist(),
        "rks": rks_out,
        "uks": uks_out,
    }


def _generate_tier1_shared_grid() -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute Tier 1 shared-grid reference data for H2O and doublet CH3."""

    # H2O closed-shell across all 6 functionals
    mol_h2o = _make_mol(H2O_SYMBOLS, H2O_POSITIONS_BOHR, basis="def2-svp")
    h2o_grid_spec = {"n_radial": 16, "n_theta": 5, "weight_cutoff": 1e-18}
    h2o_coords, h2o_weights, _ = build_shared_becke_grid(
        H2O_SYMBOLS, H2O_POSITIONS_BOHR, **h2o_grid_spec
    )
    h2o_funcs: dict[str, Any] = {}
    for name in ALL_FUNCTIONALS:
        mf = dft.RKS(mol_h2o, xc=XC_MAP[name]).density_fit(auxbasis="def2-svp-jkfit")
        mf.grids.coords = h2o_coords
        mf.grids.weights = h2o_weights
        mf.conv_tol = 1e-12
        e_tot = float(mf.kernel())
        assert mf.converged
        tda_s, osc_tda = _run_tda_rks(mf, singlet=True, n_roots=3)
        tda_t, _ = _run_tda_rks(mf, singlet=False, n_roots=3)
        rpa_s, osc_rpa = _solve_casida_rpa_exact(mf, singlet=True, n_roots=3)
        rpa_t, _ = _solve_casida_rpa_exact(mf, singlet=False, n_roots=3)
        h2o_funcs[name] = {
            "e_tot": e_tot,
            "e_xc_plus_exx": float(mf.scf_summary["exc"]),
            "mo_energies": mf.mo_energy.tolist(),
            "tda_singlet": tda_s,
            "tda_singlet_osc": osc_tda,
            "tda_triplet": tda_t,
            "rpa_singlet": rpa_s,
            "rpa_singlet_osc": osc_rpa,
            "rpa_triplet": rpa_t,
        }

    # Quantify CAM-B3LYP DF vs exact 4-center RSH difference on identical grid.
    mf_4c = dft.RKS(mol_h2o, xc=XC_MAP["cam-b3lyp"])
    mf_4c.grids.coords = h2o_coords
    mf_4c.grids.weights = h2o_weights
    mf_4c.conv_tol = 1e-12
    e_cam_4c = float(mf_4c.kernel())
    assert mf_4c.converged
    omega, alpha_pyscf, beta_pyscf = libxc.rsh_coeff(XC_MAP["cam-b3lyp"])
    rsh_analysis = {
        "pyscf_rsh_coeff_omega_alpha_beta": [float(omega), float(alpha_pyscf), float(beta_pyscf)],
        "mlx_equiv_alpha_beta_omega": [
            float(alpha_pyscf + beta_pyscf),
            float(-beta_pyscf),
            float(omega),
        ],
        "h2o_def2svp_df_e_tot": h2o_funcs["cam-b3lyp"]["e_tot"],
        "h2o_def2svp_exact4c_e_tot": e_cam_4c,
        "h2o_def2svp_df_minus_exact4c_ha": float(h2o_funcs["cam-b3lyp"]["e_tot"] - e_cam_4c),
    }

    # CH3 doublet open-shell across pbe, pbe0, cam-b3lyp
    mol_ch3 = _make_mol(CH3_SYMBOLS, CH3_POSITIONS_BOHR, basis="def2-svp", spin=1)
    ch3_grid_spec = {"n_radial": 16, "n_theta": 5, "weight_cutoff": 1e-18}
    ch3_coords, ch3_weights, _ = build_shared_becke_grid(
        CH3_SYMBOLS, CH3_POSITIONS_BOHR, **ch3_grid_spec
    )
    ch3_funcs: dict[str, Any] = {}
    for name in HYBRID_AND_PBE:
        mf_u = dft.UKS(mol_ch3, xc=XC_MAP[name]).density_fit(auxbasis="def2-svp-jkfit")
        mf_u.grids.coords = ch3_coords
        mf_u.grids.weights = ch3_weights
        mf_u.conv_tol = 1e-12
        e_tot = float(mf_u.kernel())
        assert mf_u.converged
        s2 = float(mf_u.spin_square()[0])
        utda_e, utda_osc = _run_utda(mf_u, n_roots=3)
        ch3_funcs[name] = {
            "e_tot": e_tot,
            "s_squared": s2,
            "mo_energies_alpha": mf_u.mo_energy[0].tolist(),
            "mo_energies_beta": mf_u.mo_energy[1].tolist(),
            "utda_energies": utda_e,
            "utda_osc": utda_osc,
        }

    tier1 = {
        "scope": "same_grid_parity_only",
        "note": (
            "Coarse 16x50 (16 radial shells by 50 angular points per atom, "
            "n_theta=5, n_phi=10) shared Becke-Treutler-Gauss-Legendre quadrature "
            "grids test same-grid implementation parity only and are not "
            "grid-converged physical reference values. Use tier2_independent_grid "
            "for dense-grid physical reference observables."
        ),
        "h2o_def2svp": {
            "symbols": list(H2O_SYMBOLS),
            "positions_bohr": H2O_POSITIONS_BOHR,
            "basis": "def2-svp",
            "aux_basis": "def2-svp-jkfit",
            "charge": 0,
            "spin": 0,
            "grid_spec": h2o_grid_spec,
            "grid_stats": _grid_stats(h2o_coords, h2o_weights),
            "functionals": h2o_funcs,
        },
        "ch3_doublet_def2svp": {
            "symbols": list(CH3_SYMBOLS),
            "positions_bohr": CH3_POSITIONS_BOHR,
            "basis": "def2-svp",
            "aux_basis": "def2-svp-jkfit",
            "charge": 0,
            "spin": 1,
            "grid_spec": ch3_grid_spec,
            "grid_stats": _grid_stats(ch3_coords, ch3_weights),
            "functionals": ch3_funcs,
        },
    }
    return tier1, rsh_analysis


def _df_tda_fd_gradient(
    symbols: tuple[str, ...],
    positions_bohr: list[list[float]],
    *,
    basis: str,
    aux_basis: str,
    xc: str,
    singlet: bool,
    step_bohr: float = 1e-4,
    grid_level: int = 4,
) -> list[list[float]]:
    """Compute central finite-difference nuclear gradient of PySCF DF-TDA S1/T1."""

    coords0 = np.asarray(positions_bohr, dtype=np.float64)

    def eval_excited_energy(coords: np.ndarray) -> float:
        mol = _make_mol(symbols, coords.tolist(), basis=basis)
        mf = dft.RKS(mol, xc=xc).density_fit(auxbasis=aux_basis)
        mf.grids.level = grid_level
        mf.conv_tol = 1e-12
        e0 = float(mf.kernel())
        assert mf.converged
        es, _ = _run_tda_rks(mf, singlet=singlet, n_roots=2, conv_tol=1e-8)
        return e0 + float(es[0])

    grad = np.zeros_like(coords0)
    with lib.with_omp_threads(1):
        for ia in range(coords0.shape[0]):
            for axis in range(3):
                cp = coords0.copy()
                cm = coords0.copy()
                cp[ia, axis] += step_bohr
                cm[ia, axis] -= step_bohr
                grad[ia, axis] = (
                    eval_excited_energy(cp) - eval_excited_energy(cm)
                ) / (2.0 * step_bohr)
    return grad.tolist()


def _generate_tier2_independent_grid(*, live_subset: bool = False) -> dict[str, Any]:
    """Compute Tier 2 independent dense-grid observables across H2O, CH2O, CH3, CH2."""

    # 1. H2O RKS, analytical gradients, TDA, TDDFT, and TDA excited-state gradients
    mol_h2o = _make_mol(H2O_SYMBOLS, H2O_POSITIONS_BOHR, basis="def2-svp")
    h2o_funcs: dict[str, Any] = {}
    h2o_tda_grad_funcs = ("pbe0",) if live_subset else TDA_GRAD_FUNCTIONALS
    for name in ALL_FUNCTIONALS:
        mf = dft.RKS(mol_h2o, xc=XC_MAP[name]).density_fit(auxbasis="def2-svp-jkfit")
        mf.grids.level = 5
        mf.conv_tol = 1e-12
        e_tot = float(mf.kernel())
        assert mf.converged
        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        rks_grad = g_obj.kernel()

        entry: dict[str, Any] = {
            "e_tot": e_tot,
            "gradient": rks_grad.tolist(),
        }
        if name in HYBRID_AND_PBE:
            tda_s, osc_tda = _run_tda_rks(mf, singlet=True, n_roots=3)
            tda_t, _ = _run_tda_rks(mf, singlet=False, n_roots=3)
            rpa_s, osc_rpa = _solve_casida_rpa_exact(mf, singlet=True, n_roots=3)
            rpa_t, _ = _solve_casida_rpa_exact(mf, singlet=False, n_roots=3)
            entry.update(
                {
                    "tda_singlet": tda_s,
                    "tda_singlet_osc": osc_tda,
                    "tda_triplet": tda_t,
                    "rpa_singlet": rpa_s,
                    "rpa_singlet_osc": osc_rpa,
                    "rpa_triplet": rpa_t,
                }
            )
        if name in h2o_tda_grad_funcs:
            tda_s_df, _ = _run_tda_rks(mf, singlet=True, n_roots=2)
            tda_t_df, _ = _run_tda_rks(mf, singlet=False, n_roots=2)
            entry["tda_s1_energy"] = float(tda_s_df[0])
            entry["tda_t1_energy"] = float(tda_t_df[0])
            entry["tda_s1_grad_df_fd"] = _df_tda_fd_gradient(
                H2O_SYMBOLS,
                H2O_POSITIONS_BOHR,
                basis="def2-svp",
                aux_basis="def2-svp-jkfit",
                xc=XC_MAP[name],
                singlet=True,
            )
            entry["tda_t1_grad_df_fd"] = _df_tda_fd_gradient(
                H2O_SYMBOLS,
                H2O_POSITIONS_BOHR,
                basis="def2-svp",
                aux_basis="def2-svp-jkfit",
                xc=XC_MAP[name],
                singlet=False,
            )
            # Exact 4-center analytical TDA gradient (PySCF lacks DF-TDDFT gradients).
            mf_ex = dft.RKS(mol_h2o, xc=XC_MAP[name])
            mf_ex.grids.level = 5
            mf_ex.conv_tol = 1e-12
            mf_ex.kernel()
            assert mf_ex.converged
            td_exs = mf_ex.TDA()
            td_exs.nstates = 2
            td_exs.singlet = True
            td_exs.conv_tol = 1e-7
            td_exs.lindep = 1e-14
            es_ex, _ = td_exs.kernel()
            assert all(td_exs.converged)
            g_exs = td_exs.nuc_grad_method()
            grad_exs = g_exs.kernel(state=1)

            td_ext = mf_ex.TDA()
            td_ext.nstates = 2
            td_ext.singlet = False
            td_ext.conv_tol = 1e-7
            td_ext.lindep = 1e-14
            et_ex, _ = td_ext.kernel()
            assert all(td_ext.converged)
            g_ext = td_ext.nuc_grad_method()
            grad_ext = g_ext.kernel(state=1)

            entry["tda_s1_energy_exact4c"] = float(es_ex[0])
            entry["tda_s1_grad_exact4c"] = grad_exs.tolist()
            entry["tda_t1_energy_exact4c"] = float(et_ex[0])
            entry["tda_t1_grad_exact4c"] = grad_ext.tolist()

        h2o_funcs[name] = entry

    # 2. H2O QM/MM embedded PBE0 energy and QM + MM forces
    mm_coords = np.asarray(QMMM_COORDS_BOHR, dtype=np.float64)
    mm_charges = np.asarray(QMMM_CHARGES, dtype=np.float64)
    mf_qm = qmmm.mm_charge(
        dft.RKS(mol_h2o, xc=XC_MAP["pbe0"]).density_fit(auxbasis="def2-svp-jkfit"),
        mm_coords,
        mm_charges,
        unit="Bohr",
    )
    mf_qm.grids.level = 5
    mf_qm.conv_tol = 1e-12
    e_qmmm = float(mf_qm.kernel())
    assert mf_qm.converged
    g_qm_obj = mf_qm.nuc_grad_method()
    g_qm_obj.grid_response = True
    grad_qm = g_qm_obj.kernel()
    grad_mm = g_qm_obj.grad_nuc_mm() + g_qm_obj.grad_hcore_mm(mf_qm.make_rdm1())

    # 3. CH2O closed-shell RKS, gradients, TDA, and Casida TDDFT
    mol_ch2o = _make_mol(CH2O_SYMBOLS, CH2O_POSITIONS_BOHR, basis="def2-svp")
    ch2o_funcs: dict[str, Any] = {}
    ch2o_list = ("pbe0",) if live_subset else HYBRID_AND_PBE
    for name in ch2o_list:
        mf = dft.RKS(mol_ch2o, xc=XC_MAP[name]).density_fit(auxbasis="def2-svp-jkfit")
        mf.grids.level = 5
        mf.conv_tol = 1e-12
        e_tot = float(mf.kernel())
        assert mf.converged
        g_obj = mf.nuc_grad_method()
        g_obj.grid_response = True
        rks_grad = g_obj.kernel()
        tda_s, osc_tda = _run_tda_rks(mf, singlet=True, n_roots=3)
        tda_t, _ = _run_tda_rks(mf, singlet=False, n_roots=3)
        rpa_s, osc_rpa = _solve_casida_rpa_exact(mf, singlet=True, n_roots=3)
        rpa_t, _ = _solve_casida_rpa_exact(mf, singlet=False, n_roots=3)
        ch2o_funcs[name] = {
            "e_tot": e_tot,
            "gradient": rks_grad.tolist(),
            "tda_singlet": tda_s,
            "tda_singlet_osc": osc_tda,
            "tda_triplet": tda_t,
            "rpa_singlet": rpa_s,
            "rpa_singlet_osc": osc_rpa,
            "rpa_triplet": rpa_t,
        }

    # 4. Open-shell CH3 doublet (spin=1) and CH2 triplet (spin=2)
    def _open_shell_block(
        symbols: tuple[str, ...],
        positions_bohr: list[list[float]],
        spin: int,
        func_names: tuple[str, ...],
    ) -> dict[str, Any]:
        mol = _make_mol(symbols, positions_bohr, basis="def2-svp", spin=spin)
        funcs: dict[str, Any] = {}
        for name in func_names:
            mf_u = dft.UKS(mol, xc=XC_MAP[name]).density_fit(auxbasis="def2-svp-jkfit")
            mf_u.grids.level = 5
            mf_u.conv_tol = 1e-12
            e_tot = float(mf_u.kernel())
            assert mf_u.converged
            g_obj = mf_u.nuc_grad_method()
            g_obj.grid_response = True
            uks_grad = g_obj.kernel()
            utda_e, utda_osc = _run_utda(mf_u, n_roots=3)
            funcs[name] = {
                "e_tot": e_tot,
                "s_squared": float(mf_u.spin_square()[0]),
                "gradient": uks_grad.tolist(),
                "utda_energies": utda_e,
                "utda_osc": utda_osc,
            }
        return {
            "symbols": list(symbols),
            "positions_bohr": positions_bohr,
            "basis": "def2-svp",
            "aux_basis": "def2-svp-jkfit",
            "charge": 0,
            "spin": spin,
            "pyscf_grid_level": 5,
            "functionals": funcs,
        }

    open_list = ("pbe0",) if live_subset else HYBRID_AND_PBE
    return {
        "h2o_def2svp": {
            "symbols": list(H2O_SYMBOLS),
            "positions_bohr": H2O_POSITIONS_BOHR,
            "basis": "def2-svp",
            "aux_basis": "def2-svp-jkfit",
            "charge": 0,
            "spin": 0,
            "pyscf_grid_level": 5,
            "pyscf_tda_fd_grid_level": 4,
            "functionals": h2o_funcs,
        },
        "h2o_qmmm_pbe0_def2svp": {
            "symbols": list(H2O_SYMBOLS),
            "positions_bohr": H2O_POSITIONS_BOHR,
            "basis": "def2-svp",
            "aux_basis": "def2-svp-jkfit",
            "charge": 0,
            "spin": 0,
            "functional": "pbe0",
            "pyscf_grid_level": 5,
            "mm_coords_bohr": QMMM_COORDS_BOHR,
            "mm_charges": QMMM_CHARGES,
            "e_tot": e_qmmm,
            "qm_gradient": grad_qm.tolist(),
            "mm_gradient": grad_mm.tolist(),
        },
        "ch2o_def2svp": {
            "symbols": list(CH2O_SYMBOLS),
            "positions_bohr": CH2O_POSITIONS_BOHR,
            "basis": "def2-svp",
            "aux_basis": "def2-svp-jkfit",
            "charge": 0,
            "spin": 0,
            "pyscf_grid_level": 5,
            "functionals": ch2o_funcs,
        },
        "ch3_doublet_def2svp": _open_shell_block(CH3_SYMBOLS, CH3_POSITIONS_BOHR, 1, open_list),
        "ch2_triplet_def2svp": _open_shell_block(CH2_SYMBOLS, CH2_POSITIONS_BOHR, 2, open_list),
    }


def _build_method_metadata() -> dict[str, Any]:
    """Return exact PySCF numerical method settings used to produce this fixture."""

    return {
        "spherical_basis": True,
        "pyscf_cart": False,
        "grid_settings": {
            "shared_grid": {
                "scope": "same_grid_parity_only",
                "applies_to": ["tier1_shared_grid", "rsh_analysis"],
                "injection": (
                    "Explicit (coords_bohr, weights) arrays built with pure-NumPy "
                    "Treutler-Ahlrichs M4 radial nodes, Golub-Welsch Gauss-Legendre "
                    "polar nodes, uniform azimuthal nodes, and homonuclear Becke p=3 "
                    "cell weights are assigned directly to mf.grids.coords and "
                    "mf.grids.weights without PySCF pruning or atomic-radius scaling."
                ),
                "physical_reference_status": (
                    "Not grid-converged physical reference values. Used strictly "
                    "for same-grid implementation parity."
                ),
            },
            "independent_grid": {
                "applies_to": ["tier2_independent_grid"],
                "pyscf_grid_class": "pyscf.dft.gen_grid.Grids",
                "prune": "nwchem_prune",
                "radii_adjust": "treutler_atomic_radii_adjust",
                "atomic_radii": "Bragg-Slater (pyscf.data.radii.BRAGG)",
                "becke_scheme": "original_becke",
                "scf_grad_and_response_grid_level": 5,
                "df_tda_fd_grid_level": 4,
                "ground_state_gradient_grid_response": True,
            },
        },
        "scf_convergence": {
            "conv_tol": 1e-12,
            "conv_tol_grad": 1e-6,
            "conv_tol_grad_note": (
                "PySCF mf.conv_tol_grad is left at None, which pyscf.scf.hf.kernel "
                "sets to sqrt(conv_tol) = 1e-6."
            ),
            "max_cycle": 50,
            "density_fitting": "PySCF density_fit(auxbasis='def2-svp-jkfit') for all RI entries",
        },
        "response_convergence": {
            "ri_tda_and_ri_utda": {
                "solver": (
                    "Exact dense symmetric diagonalization (np.linalg.eigh) of "
                    "PySCF td.gen_vind(mf) for excitation dimension <= 300 "
                    "(all systems in this fixture satisfy n_dim <= 240)."
                ),
                "asymmetry_check_tol": 1e-11,
                "davidson_fallback_unused": {
                    "conv_tol": 1e-6,
                    "lindep": 1e-14,
                    "max_cycle": 200,
                },
            },
            "full_casida_tddft": {
                "solver": (
                    "Exact dense symmetric reduction (np.linalg.eigh) of PySCF "
                    "td.gen_vind(mf) for both semilocal (n_ov) and hybrid (2 * n_ov) "
                    "Casida linear-response operators."
                ),
                "asymmetry_check_tol": 1e-11,
            },
            "df_tda_nuclear_gradient": {
                "method": "Central finite differences of DF-RKS plus exact dense DF-TDA energy",
                "step_bohr": 1e-4,
                "pyscf_grid_level": 4,
                "scf_conv_tol": 1e-12,
                "omp_threads": 1,
                "reason": "PySCF 2.15.1 does not implement analytical DF-TDDFT nuclear gradients.",
            },
            "exact4c_tda_nuclear_gradient": {
                "solver": (
                    "PySCF exact 4-center RKS TDA Davidson followed by analytical "
                    "nuc_grad_method"
                ),
                "nstates": 2,
                "target_state": 1,
                "conv_tol": 1e-7,
                "lindep": 1e-14,
                "max_cycle": 100,
                "grid_response": False,
                "grid_response_note": (
                    "PySCF TDDFT gradients have no grid-response option, so their "
                    "sum over atoms is not exactly zero."
                ),
            },
        },
        "units": {
            "coordinates": "bohr",
            "energies": "hartree",
            "gradients": "hartree/bohr",
            "transition_dipoles": (
                "e*bohr (atomic units, length gauge used for oscillator strengths)"
            ),
            "oscillator_strengths": "dimensionless",
            "point_charges": "elementary charge (e)",
        },
        "field_conventions": {
            "rpa_keys": (
                "Keys prefixed with rpa_ (rpa_singlet, rpa_singlet_osc, rpa_triplet) "
                "denote full linear-response Casida TDDFT (non-Tamm-Dancoff full "
                "coupled (A, B) response including f_xc), not Hartree-Fock RPA."
            ),
            "tda_and_utda_keys": (
                "Keys prefixed with tda_ and utda_ denote Tamm-Dancoff approximation "
                "linear-response TDDFT for closed-shell RKS and open-shell UKS."
            ),
            "gradient_suffixes": (
                "Suffix _df_fd denotes density-fitted central finite-difference "
                "gradients, and _exact4c denotes exact 4-center integral references "
                "without density fitting."
            ),
        },
    }


_LIVE_VERIFY_SKIP_TOP_KEYS: frozenset[str] = frozenset({"versions", "generator_sha256"})


def _compare_nested(
    live: Any,
    committed: Any,
    *,
    path: str = "",
    tol: float = 1e-10,
    skip_top_keys: frozenset[str] = _LIVE_VERIFY_SKIP_TOP_KEYS,
) -> list[str]:
    """Compare every numeric and structural leaf in ``live`` against ``committed``.

    Top-level keys listed in ``skip_top_keys`` (``versions`` and
    ``generator_sha256``) are skipped during live physics verification so minor
    external environment patch updates do not fail when all physics values match.
    """

    failures: list[str] = []
    if isinstance(live, dict):
        for key, val in live.items():
            if not path and key in skip_top_keys:
                continue
            sub_path = f"{path}.{key}" if path else str(key)
            if key not in committed:
                failures.append(f"missing key in committed fixture: {sub_path}")
                continue
            failures.extend(
                _compare_nested(
                    val,
                    committed[key],
                    path=sub_path,
                    tol=tol,
                    skip_top_keys=skip_top_keys,
                )
            )
    elif isinstance(live, list):
        if not isinstance(committed, list) or len(live) != len(committed):
            failures.append(f"list length mismatch at {path}")
            return failures
        if live and isinstance(live[0], (int, float, list)):
            a = np.asarray(live, dtype=np.float64)
            b = np.asarray(committed, dtype=np.float64)
            err = float(np.max(np.abs(a - b)))
            if err > tol:
                failures.append(f"{path}: max abs diff {err:.3e} exceeds {tol:.1e}")
        else:
            for idx, (lv, cv) in enumerate(zip(live, committed, strict=True)):
                failures.extend(_compare_nested(lv, cv, path=f"{path}[{idx}]", tol=tol))
    elif isinstance(live, (int, float)) and not isinstance(live, bool):
        err = abs(float(live) - float(committed))
        if err > tol:
            failures.append(f"{path}: abs diff {err:.3e} exceeds {tol:.1e}")
    elif live != committed:
        failures.append(f"{path}: value mismatch live={live!r} committed={committed!r}")
    return failures


def build_report(*, live_subset: bool = False) -> dict[str, Any]:
    """Build the complete or live-verification PySCF reference dictionary."""

    pointwise_xc = _generate_pointwise_xc()
    tier1, rsh_analysis = _generate_tier1_shared_grid()
    tier2 = _generate_tier2_independent_grid(live_subset=live_subset)
    return {
        "schema": "mlx_atomistic.qc.mol_dft_pyscf_reference.v1",
        "evidence": "project-derived",
        "generator": "scripts/generate_pyscf_mol_dft_reference.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {
            "pyscf": pyscf.__version__,
            "libxc": libxc.__version__,
            "numpy": np.__version__,
        },
        "method": _build_method_metadata(),
        "xc_mapping": XC_MAP,
        "rsh_analysis": rsh_analysis,
        "pointwise_xc": pointwise_xc,
        "tier1_shared_grid": tier1,
        "tier2_independent_grid": tier2,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination JSON path when generating the committed fixture.",
    )
    parser.add_argument(
        "--verify-live",
        type=Path,
        default=None,
        help="Verify live PySCF reproduction of an existing fixture JSON within 1e-10.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-10,
        help="Absolute numerical tolerance for --verify-live checks.",
    )
    args = parser.parse_args(argv)

    if args.verify_live is not None:
        committed = json.loads(args.verify_live.read_text(encoding="utf-8"))
        live = build_report(live_subset=True)
        failures = _compare_nested(live, committed, tol=args.tol)
        if failures:
            for msg in failures:
                print(f"MISMATCH: {msg}", file=sys.stderr)
            return 1
        print(
            f"Live PySCF {pyscf.__version__} verified against {args.verify_live} "
            f"within {args.tol:.1e}"
        )
        return 0

    report = build_report(live_subset=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.output} ({args.output.stat().st_size:,} bytes) using "
        f"PySCF {pyscf.__version__} / libxc {libxc.__version__}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
