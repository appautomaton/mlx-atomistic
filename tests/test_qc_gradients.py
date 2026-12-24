"""Analytic RI-RHF and RI-MP2 nuclear gradient, QCForceTerm, and PySCF parity tests."""

from __future__ import annotations

import importlib
import math

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic.core import Cell
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.qc import (
    BasisSet,
    BasisShell,
    MolecularSystem,
    QCForceTerm,
    RHFConfig,
    RHFGradientResult,
    RHFResult,
    RIIntegrals,
    RIMP2Config,
    RIMP2GradientConfig,
    RIMP2GradientResult,
    build_ri_integrals,
    compute_eri_2c,
    compute_eri_3c,
    compute_kinetic,
    compute_nuclear_attraction,
    compute_overlap,
    load_basis,
    run_rhf,
    run_rhf_gradient,
    run_rimp2,
    run_rimp2_gradient,
)
from mlx_atomistic.qc._gto_grad_kernels import (
    compute_1e_gradient_matrices,
    contract_1e_gradients,
    contract_eri_2c_gradient,
    contract_eri_3c_gradient,
    nuclear_repulsion_gradient,
)
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM

_H2_BOHR = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.6))]
_H2O_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.757, 0.587)),
    ("H", (0.0, 0.757, 0.587)),
]
_CO_ANGSTROM = [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.15))]
_H2S_ANGSTROM = [
    ("S", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.9616, 0.9277)),
    ("H", (0.0, 0.9616, 0.9277)),
]
# Slightly bent asymmetric ZnH2 so all Cartesian gradient components are nonzero.
_ZNH2_ASYM_ANGSTROM = [
    ("Zn", (0.0, 0.0, 0.0)),
    ("H", (0.12, 0.0, 1.55)),
    ("H", (0.0, 0.18, -1.55)),
]

_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)
# At |E| ~ 1779 Ha (ZnH2), 1 float64 ULP is ~2.3e-13 Ha, so keep energy_tol
# well above the ULP floor across BLAS implementations.
_HEAVY_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-11,
    density_tol=1e-10,
    grad_tol=1e-10,
)


def _sys_from_atoms(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    unit: str = "angstrom",
) -> MolecularSystem:
    symbols = [sym for sym, _ in atoms]
    coords = [pos for _, pos in atoms]
    return MolecularSystem.from_positions(symbols, coords, unit=unit)


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = scipy.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def _load_pyscf_modules():
    pytest.importorskip("pyscf")
    return (
        importlib.import_module("pyscf.gto"),
        importlib.import_module("pyscf.mp"),
        importlib.import_module("pyscf.scf"),
    )


def _central_fd_energy_gradient(
    system: MolecularSystem,
    basis_name: str,
    *,
    aux_basis: str | None = None,
    aux_basis_mp2: str | None = None,
    spherical: bool | None = None,
    aux_spherical: bool | None = None,
    method: str = "rhf",
    mp2_config: RIMP2Config | None = None,
    lindep: float = 1e-12,
    step: float = 5e-5,
    coords_mask: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    coords0 = system.positions_bohr.copy()
    grad = np.zeros_like(coords0)
    targets = (
        coords_mask
        if coords_mask is not None
        else [(a, ax) for a in range(system.n_atoms) for ax in range(3)]
    )
    for atom_idx, axis in targets:
        energies: list[float] = []
        for sign in (-1.0, 1.0):
            coords = coords0.copy()
            coords[atom_idx, axis] += sign * step
            disp_sys = MolecularSystem.from_positions(
                system.symbols,
                coords,
                charge=system.charge,
                spin=system.spin,
                unit="bohr",
            )
            aux_arg: str | BasisSet | None = aux_basis
            if aux_basis is not None and aux_spherical is not None:
                aux_arg = load_basis(disp_sys, aux_basis, spherical=aux_spherical)
            aux2_arg: str | BasisSet | None = aux_basis_mp2
            if aux_basis_mp2 is not None and aux_spherical is not None:
                aux2_arg = load_basis(disp_sys, aux_basis_mp2, spherical=aux_spherical)
            integrals = build_ri_integrals(
                disp_sys,
                basis_name,
                aux_basis=aux_arg,
                aux_basis_mp2=aux2_arg,
                spherical=spherical,
                lindep=lindep,
            )
            rhf = run_rhf(integrals, config=_TIGHT_RHF_CFG)
            assert rhf.converged
            if method == "rhf":
                energies.append(rhf.total_energy)
            else:
                mp2 = run_rimp2(rhf, integrals, system=disp_sys, config=mp2_config)
                energies.append(mp2.total_energy)
        grad[atom_idx, axis] = (energies[1] - energies[0]) / (2.0 * step)
    return grad


def test_gto_integral_derivative_kernels_fd_invariance_and_asymmetric_kinetic():
    rng = np.random.default_rng(1234)
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    coords0 = h2o.positions_bohr.copy()
    step = 1e-5

    for orb_name, aux_name, sph_orb, sph_aux in (
        ("def2-svp", "def2-svp-jkfit", True, True),
        ("6-31g*", "def2-svp-ri", False, False),
    ):
        orb0 = load_basis(h2o, orb_name, spherical=sph_orb)
        aux0 = load_basis(h2o, aux_name, spherical=sph_aux)
        n_ao, n_aux = orb0.n_ao, aux0.n_ao

        d_mat = rng.standard_normal((n_ao, n_ao))
        d_mat = 0.5 * (d_mat + d_mat.T)
        w_mat = rng.standard_normal((n_ao, n_ao))
        w_mat = 0.5 * (w_mat + w_mat.T)
        g2 = rng.standard_normal((n_aux, n_aux))
        g2 = 0.5 * (g2 + g2.T)
        g3 = rng.standard_normal((n_aux, n_ao, n_ao))
        g3 = 0.5 * (g3 + g3.transpose(0, 2, 1))

        g_nuc = nuclear_repulsion_gradient(h2o)
        g_1e = contract_1e_gradients(h2o, orb0, d_mat, w_mat)
        g_2c = contract_eri_2c_gradient(aux0, g2, n_atoms=h2o.n_atoms)
        g_3c = contract_eri_3c_gradient(orb0, aux0, g3, n_atoms=h2o.n_atoms)

        # Element-wise dS, dT, dV matrices must match contracted 1e gradient and zero sum.
        ds, dt, dv = compute_1e_gradient_matrices(h2o, orb0)
        g_1e_mat = np.einsum("agij,ij->ag", dt + dv, d_mat) - np.einsum("agij,ij->ag", ds, w_mat)
        np.testing.assert_allclose(g_1e, g_1e_mat, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(ds, axis=0), 0.0, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(np.sum(dt, axis=0), 0.0, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(np.sum(dv, axis=0), 0.0, rtol=0.0, atol=1e-13)

        # Exact translational invariance on all contracted components.
        for g_comp in (g_nuc, g_1e, g_2c, g_3c):
            np.testing.assert_allclose(np.sum(g_comp, axis=0), 0.0, rtol=0.0, atol=1e-13)

        # Central FD verification on all 3 atoms and 3 axes.
        fd_nuc = np.zeros_like(g_nuc)
        fd_ds = np.zeros_like(ds)
        fd_dt = np.zeros_like(dt)
        fd_dv = np.zeros_like(dv)
        fd_2c = np.zeros_like(g_2c)
        fd_3c = np.zeros_like(g_3c)
        for atom_idx in range(h2o.n_atoms):
            for axis in range(3):
                cp = coords0.copy()
                cm = coords0.copy()
                cp[atom_idx, axis] += step
                cm[atom_idx, axis] -= step
                sp = MolecularSystem.from_positions(h2o.symbols, cp, unit="bohr")
                sm = MolecularSystem.from_positions(h2o.symbols, cm, unit="bohr")
                op = load_basis(sp, orb_name, spherical=sph_orb)
                om = load_basis(sm, orb_name, spherical=sph_orb)
                ap = load_basis(sp, aux_name, spherical=sph_aux)
                am = load_basis(sm, aux_name, spherical=sph_aux)

                fd_nuc[atom_idx, axis] = (
                    sp.nuclear_repulsion_energy - sm.nuclear_repulsion_energy
                ) / (2.0 * step)
                fd_ds[atom_idx, axis] = (compute_overlap(op) - compute_overlap(om)) / (2.0 * step)
                fd_dt[atom_idx, axis] = (compute_kinetic(op) - compute_kinetic(om)) / (2.0 * step)
                fd_dv[atom_idx, axis] = (
                    compute_nuclear_attraction(sp, op) - compute_nuclear_attraction(sm, om)
                ) / (2.0 * step)
                fd_2c[atom_idx, axis] = (
                    np.sum(g2 * compute_eri_2c(ap)) - np.sum(g2 * compute_eri_2c(am))
                ) / (2.0 * step)
                fd_3c[atom_idx, axis] = (
                    np.sum(g3 * compute_eri_3c(op, ap)) - np.sum(g3 * compute_eri_3c(om, am))
                ) / (2.0 * step)

        np.testing.assert_allclose(g_nuc, fd_nuc, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(ds, fd_ds, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(dt, fd_dt, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(dv, fd_dv, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(g_2c, fd_2c, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(g_3c, fd_3c, rtol=1e-8, atol=1e-8)

    # Asymmetric kinetic derivative (alpha=1e-4, beta=1e12, off-center) matches exact closed form.
    alpha_val, beta_val = 1e-4, 1e12
    r_z = 2.0
    mu_val = (alpha_val / (alpha_val + beta_val)) * beta_val
    sys_asym = MolecularSystem.from_positions(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, r_z]],
        unit="bohr",
    )
    for e0, e1 in ((alpha_val, beta_val), (beta_val, alpha_val)):
        sh0 = BasisShell.from_raw(
            atom_index=0,
            center_bohr=sys_asym.positions_bohr[0],
            angular_momentum=0,
            exponents=np.array([e0]),
            raw_coefficients=np.array([1.0]),
            spherical=True,
        )
        sh1 = BasisShell.from_raw(
            atom_index=1,
            center_bohr=sys_asym.positions_bohr[1],
            angular_momentum=0,
            exponents=np.array([e1]),
            raw_coefficients=np.array([1.0]),
            spherical=True,
        )
        bs_asym = BasisSet("asym-grad", "orbital", True, (sh0, sh1), 2, 0)
        s01 = float(compute_overlap(bs_asym)[0, 1])
        # Exact d/dA_z [mu * (3 - 2*mu*R^2) * S] for A_z=0, B_z=r_z (dR/dA_z = -1):
        expected_dt01_daz = 2.0 * mu_val * mu_val * r_z * (5.0 - 2.0 * mu_val * r_z * r_z) * s01
        _, dt_asym, _ = compute_1e_gradient_matrices(sys_asym, bs_asym)
        assert math.isclose(dt_asym[0, 2, 0, 1], expected_dt01_daz, rel_tol=1e-13, abs_tol=0.0)
        assert math.isclose(dt_asym[1, 2, 0, 1], -expected_dt01_daz, rel_tol=1e-13, abs_tol=0.0)


def test_rhf_gradient_fd_parity_rotational_equivariance_and_high_l_znh2():
    h2 = _sys_from_atoms(_H2_BOHR, unit="bohr")
    h2o = _sys_from_atoms(_H2O_ANGSTROM)

    for sys0, bas, aux, sph in (
        (h2, "sto-3g", None, None),
        (h2o, "sto-3g", None, None),
        (h2o, "6-31g*", "def2-svp-jkfit", False),
        (h2o, "6-31g*", "def2-svp-jkfit", True),
        (h2o, "def2-svp", "def2-svp-jkfit", True),
    ):
        res = run_rhf_gradient(sys0, bas, aux_basis=aux, spherical=sph)
        g_fd = _central_fd_energy_gradient(
            sys0,
            bas,
            aux_basis=aux,
            spherical=sph,
            method="rhf",
        )
        np.testing.assert_allclose(res.gradient, g_fd, rtol=0.0, atol=1e-8)
        np.testing.assert_array_equal(res.forces, -res.gradient)
        np.testing.assert_allclose(
            res.nuclear_gradient + res.one_electron_gradient + res.two_electron_gradient,
            res.gradient,
            rtol=0.0,
            atol=1e-14,
        )
        np.testing.assert_allclose(np.sum(res.gradient, axis=0), 0.0, rtol=0.0, atol=1e-13)

    # SO(3) rotational equivariance and translational invariance: g(R x + t) == R g(x).
    rot = _random_so3(2027)
    h2o_rot = MolecularSystem.from_positions(
        h2o.symbols,
        h2o.positions_bohr @ rot.T + np.array([1.9, -2.5, 0.8]),
        unit="bohr",
    )
    g0 = run_rhf_gradient(h2o, "def2-svp", aux_basis="def2-svp-jkfit")
    g1 = run_rhf_gradient(h2o_rot, "def2-svp", aux_basis="def2-svp-jkfit")
    np.testing.assert_allclose(g1.gradient, g0.gradient @ rot.T, rtol=0.0, atol=1e-12)

    # Precomputed (rhf_result, integrals) path matches autonomous path bit-for-bit.
    ri_h2o = build_ri_integrals(h2o, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf_h2o = run_rhf(ri_h2o, config=_TIGHT_RHF_CFG)
    g_pre = run_rhf_gradient(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        rhf_result=rhf_h2o,
        integrals=ri_h2o,
    )
    np.testing.assert_allclose(g_pre.gradient, g0.gradient, rtol=0.0, atol=1e-12)

    # High-l transition metal ZnH2 (l=6 spherical aux) against 4-point central FD.
    znh2 = _sys_from_atoms(_ZNH2_ASYM_ANGSTROM)
    aux_zn = load_basis(znh2, "def2-svp-jkfit", spherical=True)
    assert aux_zn.max_l == 6
    res_zn = run_rhf_gradient(
        znh2,
        "def2-svp",
        aux_basis=aux_zn,
        spherical=True,
        rhf_config=_HEAVY_TIGHT_RHF_CFG,
    )
    np.testing.assert_allclose(np.sum(res_zn.gradient, axis=0), 0.0, rtol=0.0, atol=1e-12)
    coords_zn = znh2.positions_bohr.copy()
    step_zn = 5e-4
    for axis in range(3):
        es_4: list[float] = []
        for k in (-2, -1, 1, 2):
            c = coords_zn.copy()
            c[1, axis] += k * step_zn
            s_k = MolecularSystem.from_positions(znh2.symbols, c, unit="bohr")
            ri_k = build_ri_integrals(s_k, "def2-svp", aux_basis="def2-svp-jkfit", spherical=True)
            rhf_k = run_rhf(ri_k, config=_HEAVY_TIGHT_RHF_CFG)
            assert rhf_k.converged
            es_4.append(rhf_k.total_energy)
        fd_val = (es_4[0] - 8.0 * es_4[1] + 8.0 * es_4[2] - es_4[3]) / (12.0 * step_zn)
        # ZnH2 |E| ~ 1779 Ha has an FP64 ULP FD floor near ~1.3e-8 under OpenBLAS.
        assert abs(res_zn.gradient[1, axis] - fd_val) <= 5e-8

    # High-l Cartesian aux (l=6, well-conditioned) against central FD of run_rhf.
    def _make_h2_cart_l6_aux(sys_obj: MolecularSystem) -> BasisSet:
        shells = (
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=sys_obj.positions_bohr[0],
                angular_momentum=0,
                exponents=np.array([1.2]),
                raw_coefficients=np.array([1.0]),
                spherical=False,
            ),
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=sys_obj.positions_bohr[0],
                angular_momentum=6,
                exponents=np.array([1.8]),
                raw_coefficients=np.array([1.0]),
                spherical=False,
            ),
            BasisShell.from_raw(
                atom_index=1,
                center_bohr=sys_obj.positions_bohr[1],
                angular_momentum=0,
                exponents=np.array([0.9]),
                raw_coefficients=np.array([1.0]),
                spherical=False,
            ),
        )
        return BasisSet(
            "h2-cart-l6",
            "jkfit",
            False,
            shells,
            sum(sh.n_functions for sh in shells),
            6,
        )

    aux_h2_c6 = _make_h2_cart_l6_aux(h2)
    res_h2_c6 = run_rhf_gradient(h2, "sto-3g", aux_basis=aux_h2_c6, rhf_config=_TIGHT_RHF_CFG)
    np.testing.assert_allclose(np.sum(res_h2_c6.gradient, axis=0), 0.0, rtol=0.0, atol=1e-13)
    c_h2 = h2.positions_bohr.copy()
    step_c6 = 1e-5
    es_c6: list[float] = []
    for sign in (-1.0, 1.0):
        c = c_h2.copy()
        c[1, 2] += sign * step_c6
        s_k = MolecularSystem.from_positions(h2.symbols, c, unit="bohr")
        ri_k = build_ri_integrals(s_k, "sto-3g", aux_basis=_make_h2_cart_l6_aux(s_k))
        rhf_k = run_rhf(ri_k, config=_TIGHT_RHF_CFG)
        assert rhf_k.converged
        es_c6.append(rhf_k.total_energy)
    assert abs(res_h2_c6.gradient[1, 2] - (es_c6[1] - es_c6[0]) / (2.0 * step_c6)) <= 1e-9


def test_rimp2_gradient_all_four_regimes_fd_parity_and_equivariance():
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    co = _sys_from_atoms(_CO_ANGSTROM)
    h2s = _sys_from_atoms(_H2S_ANGSTROM)

    # All 4 regimes: AE single-aux (incl. Cart & Sph 6-31g*), AE split-aux,
    # FC single-aux, FC split-aux (H2O, CO, H2S).
    cases = [
        ("AE single sto-3g", h2o, "sto-3g", "def2-svp-ri", None, None, RIMP2Config()),
        ("AE single 6-31g* cart", h2o, "6-31g*", "def2-svp-ri", None, False, RIMP2Config()),
        ("AE single 6-31g* sph", h2o, "6-31g*", "def2-svp-ri", None, True, RIMP2Config()),
        (
            "AE split def2-svp",
            h2o,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            RIMP2Config(),
        ),
        ("FC single sto-3g", h2o, "sto-3g", "def2-svp-ri", None, None, RIMP2Config(n_frozen=1)),
        (
            "FC split H2O def2-svp",
            h2o,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            RIMP2Config(frozen_core=True),
        ),
        (
            "FC split CO def2-svp",
            co,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            RIMP2Config(frozen_core=True),
        ),
    ]
    for label, sys0, bas, aux, aux2, sph, mcfg in cases:
        res = run_rimp2_gradient(
            sys0,
            bas,
            aux_basis=aux,
            aux_basis_mp2=aux2,
            spherical=sph,
            mp2_config=mcfg,
        )
        assert res.cphf_converged, f"{label}: CPHF failed"
        assert res.cphf_residual <= 1e-11
        g_fd = _central_fd_energy_gradient(
            sys0,
            bas,
            aux_basis=aux,
            aux_basis_mp2=aux2,
            spherical=sph,
            method="rimp2",
            mp2_config=mcfg,
        )
        np.testing.assert_allclose(res.gradient, g_fd, rtol=0.0, atol=1e-8, err_msg=label)
        np.testing.assert_array_equal(res.forces, -res.gradient)
        np.testing.assert_allclose(
            res.rhf_gradient + res.mp2_correlation_gradient,
            res.gradient,
            rtol=0.0,
            atol=1e-14,
        )
        np.testing.assert_allclose(np.sum(res.gradient, axis=0), 0.0, rtol=0.0, atol=1e-13)

    # H2S frozen-core split-aux (S has 5 frozen core orbitals: 1s, 2s, 2p).
    res_h2s = run_rimp2_gradient(
        h2s,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        mp2_config=RIMP2Config(frozen_core=True),
    )
    assert res_h2s.n_frozen == 5
    assert res_h2s.cphf_converged
    np.testing.assert_allclose(np.sum(res_h2s.gradient, axis=0), 0.0, rtol=0.0, atol=1e-13)
    # Check displaced H atom (all 3 axes) + S atom (z axis) against central FD (h=1e-4 for |E|~400).
    mask_h2s = [(0, 2), (1, 0), (1, 1), (1, 2)]
    g_fd_h2s = _central_fd_energy_gradient(
        h2s,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        method="rimp2",
        mp2_config=RIMP2Config(frozen_core=True),
        step=1e-4,
        coords_mask=mask_h2s,
    )
    for atom_idx, axis in mask_h2s:
        assert abs(res_h2s.gradient[atom_idx, axis] - g_fd_h2s[atom_idx, axis]) <= 1e-8

    # Rotational equivariance of split-aux frozen-core RI-MP2 gradient.
    rot = _random_so3(4242)
    h2o_rot = MolecularSystem.from_positions(
        h2o.symbols,
        h2o.positions_bohr @ rot.T + np.array([-1.4, 2.2, 0.7]),
        unit="bohr",
    )
    m0 = run_rimp2_gradient(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        mp2_config=RIMP2Config(frozen_core=True),
    )
    m1 = run_rimp2_gradient(
        h2o_rot,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        mp2_config=RIMP2Config(frozen_core=True),
    )
    np.testing.assert_allclose(m1.gradient, m0.gradient @ rot.T, rtol=0.0, atol=1e-12)

    # Precomputed (rhf_result, integrals) path and zero-active-orbital edge case.
    ri_split = build_ri_integrals(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    rhf_split = run_rhf(ri_split, config=_TIGHT_RHF_CFG)
    m_pre = run_rimp2_gradient(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        rhf_result=rhf_split,
        integrals=ri_split,
        mp2_config=RIMP2Config(frozen_core=True),
    )
    np.testing.assert_allclose(m_pre.gradient, m0.gradient, rtol=0.0, atol=1e-12)

    m_zero = run_rimp2_gradient(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-ri",
        mp2_config=RIMP2Config(n_frozen=5),
    )
    assert m_zero.correlation_energy == 0.0
    assert m_zero.cphf_converged and m_zero.cphf_iterations == 0
    np.testing.assert_array_equal(m_zero.mp2_correlation_gradient, np.zeros((3, 3)))
    np.testing.assert_array_equal(m_zero.gradient, m_zero.rhf_gradient)


def test_eigh_fallback_gradient_parity_singular_and_truncated():
    h2o = _sys_from_atoms(_H2O_ANGSTROM)

    # 1. Genuinely singular aux basis (duplicate shell) triggers eigh and matches Cholesky to 1e-13.
    base_ri = load_basis(h2o, "def2-svp-ri")
    dup_shells = (base_ri.shells[0], *base_ri.shells)
    dup_ri = BasisSet(
        name="dup-ri",
        role="rifit",
        spherical=base_ri.spherical,
        shells=dup_shells,
        n_ao=sum(sh.n_functions for sh in dup_shells),
        max_l=base_ri.max_l,
    )
    rhf_chol = run_rhf_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri")
    rhf_dup = run_rhf_gradient(h2o, "sto-3g", aux_basis=dup_ri, lindep=1e-10)
    np.testing.assert_allclose(rhf_dup.gradient, rhf_chol.gradient, rtol=0.0, atol=1e-13)

    mp2_chol = run_rimp2_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri")
    mp2_dup = run_rimp2_gradient(h2o, "sto-3g", aux_basis=dup_ri, lindep=1e-10)
    np.testing.assert_allclose(mp2_dup.gradient, mp2_chol.gradient, rtol=0.0, atol=1e-13)

    # 2. Truncated eigh (lindep=2e-4 drops small positive eigenvalues): exact FD match <= 1e-8.
    rhf_trunc = run_rhf_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri", lindep=2e-4)
    fd_rhf_trunc = _central_fd_energy_gradient(
        h2o, "sto-3g", aux_basis="def2-svp-ri", method="rhf", lindep=2e-4
    )
    np.testing.assert_allclose(rhf_trunc.gradient, fd_rhf_trunc, rtol=0.0, atol=1e-8)

    mp2_trunc = run_rimp2_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri", lindep=2e-4)
    fd_mp2_trunc = _central_fd_energy_gradient(
        h2o, "sto-3g", aux_basis="def2-svp-ri", method="rimp2", lindep=2e-4
    )
    np.testing.assert_allclose(mp2_trunc.gradient, fd_mp2_trunc, rtol=0.0, atol=1e-8)


def test_qc_force_term_units_and_lbfgs_geometry_optimization():
    # Unit conversion consistency between hartree/bohr, eV/angstrom, and kJ/mol/angstrom.
    h2_ang = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.90]], dtype=np.float64)
    h2_bohr = h2_ang / BOHR_TO_ANGSTROM

    term_ha = QCForceTerm(
        ["H", "H"],
        "sto-3g",
        method="rimp2",
        unit="bohr",
        energy_unit="hartree",
    )
    term_kj = QCForceTerm(
        ["H", "H"],
        "sto-3g",
        method="rimp2",
        unit="angstrom",
        energy_unit="kJ/mol",
    )
    term_ev = QCForceTerm(
        ["H", "H"],
        "sto-3g",
        method="rimp2",
        unit="angstrom",
        energy_unit="eV",
    )
    assert term_ha.uses_neighbor_list is False
    assert term_ha.supports_virial is False
    assert term_ha.supports_npt is False
    assert term_ha.supports_compile is False

    e_ha, f_ha = term_ha.energy_forces(mx.array(h2_bohr, dtype=mx.float64))
    e_kj, f_kj = term_kj.energy_forces(mx.array(h2_ang, dtype=mx.float64))
    e_ev, f_ev = term_ev.energy_forces(mx.array(h2_ang, dtype=mx.float64))
    assert math.isclose(
        float(np.asarray(e_ev)),
        float(np.asarray(e_ha)) * 27.211386245988,
        rel_tol=1e-12,
    )
    assert math.isclose(
        float(np.asarray(e_kj)),
        float(np.asarray(e_ev)) * 96.48533212331001,
        rel_tol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(f_ev),
        np.asarray(f_ha) * (27.211386245988 / BOHR_TO_ANGSTROM),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(f_kj),
        np.asarray(f_ev) * 96.48533212331001,
        rtol=1e-12,
        atol=1e-12,
    )

    # End-to-end L-BFGS optimization: H2 / sto-3g (RI-MP2) relaxes to ~1.41 Bohr.
    opt_h2 = minimize_energy(
        h2_bohr,
        term_ha,
        method="l-bfgs",
        max_steps=20,
        force_tolerance=1e-4,
    )
    assert opt_h2.converged
    assert float(np.asarray(opt_h2.max_force_history[-1])) < 1e-4
    pos_h2_eq = np.asarray(opt_h2.positions, dtype=np.float64)
    r_eq_h2 = float(np.linalg.norm(pos_h2_eq[1] - pos_h2_eq[0]))
    assert 1.35 < r_eq_h2 < 1.50
    assert float(np.asarray(opt_h2.energy)) < float(np.asarray(opt_h2.energy_history[0]))

    # End-to-end L-BFGS optimization: distorted H2O / sto-3g (RI-RHF) relaxes cleanly.
    h2o_distorted_bohr = np.array(
        [[0.0, 0.0, 0.0], [0.0, -1.65, 1.25], [0.0, 1.65, 1.25]],
        dtype=np.float64,
    )
    term_h2o = QCForceTerm(
        ["O", "H", "H"],
        "sto-3g",
        method="rhf",
        unit="bohr",
        energy_unit="hartree",
    )
    opt_h2o = minimize_energy(
        h2o_distorted_bohr,
        term_h2o,
        method="l-bfgs",
        max_steps=30,
        force_tolerance=1e-4,
    )
    assert opt_h2o.converged
    assert float(np.asarray(opt_h2o.max_force_history[-1])) < 1e-4
    pos_eq = np.asarray(opt_h2o.positions, dtype=np.float64)
    v1 = pos_eq[1] - pos_eq[0]
    v2 = pos_eq[2] - pos_eq[0]
    r_oh = float(np.linalg.norm(v1))
    angle_deg = math.degrees(
        math.acos(np.clip(float(np.dot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))
    )
    assert 1.80 < r_oh < 1.92
    assert 98.0 < angle_deg < 103.0
    assert float(np.asarray(opt_h2o.energy)) < float(np.asarray(opt_h2o.energy_history[0]))


def test_gradient_and_force_term_validation_and_immutability():
    h2 = _sys_from_atoms(_H2_BOHR, unit="bohr")
    h2_ri = build_ri_integrals(h2, "sto-3g")

    # Immutability and value equality of RHFGradientResult and RIMP2GradientResult.
    g_rhf_1 = run_rhf_gradient(h2, "sto-3g")
    g_rhf_2 = run_rhf_gradient(h2, "sto-3g")
    assert isinstance(g_rhf_1, RHFGradientResult)
    assert g_rhf_1 == g_rhf_2
    with pytest.raises(ValueError, match="read-only"):
        g_rhf_1.gradient[0, 0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        g_rhf_1.forces[0, 0] = 0.0

    g_mp2_1 = run_rimp2_gradient(h2, "sto-3g")
    g_mp2_2 = run_rimp2_gradient(h2, "sto-3g")
    assert isinstance(g_mp2_1, RIMP2GradientResult)
    assert g_mp2_1 == g_mp2_2
    with pytest.raises(ValueError, match="read-only"):
        g_mp2_1.gradient[0, 0] = 0.0

    # Unconverged RHFResult must be rejected.
    unconv = run_rhf(h2_ri, config=RHFConfig(max_iterations=1, energy_tol=1e-15, grad_tol=1e-15))
    assert not unconv.converged
    with pytest.raises(ValueError, match="converged"):
        run_rhf_gradient(h2, "sto-3g", rhf_result=unconv, integrals=h2_ri)
    with pytest.raises(ValueError, match="converged"):
        run_rimp2_gradient(h2, "sto-3g", rhf_result=unconv, integrals=h2_ri)

    # Open-shell rejection.
    h_open = MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], spin=1)
    with pytest.raises(ValueError, match="closed-shell"):
        run_rhf_gradient(h_open, "sto-3g")
    with pytest.raises(ValueError, match="closed-shell"):
        run_rimp2_gradient(h_open, "sto-3g")
    with pytest.raises(ValueError, match="closed-shell"):
        QCForceTerm(["H"], "sto-3g", spin=1)

    # RIMP2GradientConfig validation.
    with pytest.raises(ValueError, match="cphf_tol"):
        RIMP2GradientConfig(cphf_tol=0.0)
    with pytest.raises(ValueError, match="cphf_tol"):
        RIMP2GradientConfig(cphf_tol=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cphf_max_iter"):
        RIMP2GradientConfig(cphf_max_iter=0)

    # QCForceTerm invalid method, unit, energy_unit, and periodic cell rejection.
    with pytest.raises(ValueError, match="method"):
        QCForceTerm(["H", "H"], "sto-3g", method="ccsd")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unit"):
        QCForceTerm(["H", "H"], "sto-3g", unit="nm")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="energy_unit"):
        QCForceTerm(["H", "H"], "sto-3g", energy_unit="kcal/mol")  # type: ignore[arg-type]

    term = QCForceTerm(["H", "H"], "sto-3g", method="rhf")
    cell = Cell.orthorhombic((10.0, 10.0, 10.0))
    with pytest.raises(ValueError, match="cell must be None"):
        term.energy_forces(mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]), cell=cell)
    with pytest.raises(ValueError, match="shape"):
        term.energy_forces(mx.array([[0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="aux_basis_mp2"):
        QCForceTerm(["H", "H"], "sto-3g", method="rhf", aux_basis_mp2="def2-svp-ri")
    with pytest.raises(ValueError, match="real numeric"):
        term.energy_forces(mx.array([[True, False, False], [False, False, True]]))
    with pytest.raises(ValueError, match="real-valued"):
        term.energy_forces(np.array([[0.0 + 0.0j, 0.0, 0.0], [0.0, 0.0, 0.74]]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        term.energy_forces(mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.nan]]))
    with pytest.raises(ValueError, match="Coincident"):
        term.energy_forces(mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))

    # Result dataclasses reject bool and complex arrays or scalar fields.
    z3 = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="real numeric"):
        RHFGradientResult(
            gradient=np.zeros((2, 3), dtype=bool),
            forces=z3,
            nuclear_gradient=z3,
            one_electron_gradient=z3,
            two_electron_gradient=z3,
            total_energy=-1.0,
        )
    with pytest.raises(ValueError, match="finite real"):
        RHFGradientResult(
            gradient=z3,
            forces=z3,
            nuclear_gradient=z3,
            one_electron_gradient=z3,
            two_electron_gradient=z3,
            total_energy=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="real-valued"):
        RIMP2GradientResult(
            gradient=z3,
            forces=z3,
            rhf_gradient=z3,
            mp2_correlation_gradient=z3,
            total_energy=-1.0 + 0.0j,  # type: ignore[arg-type]
            rhf_energy=-1.0,
            correlation_energy=0.0,
            n_frozen=0,
            cphf_converged=True,
            cphf_iterations=0,
            cphf_residual=0.0,
        )

    # Low-level kernel validation: bool/complex matrices and mismatched basis.
    orb_h2 = load_basis(h2, "sto-3g")
    aux_h2 = load_basis(h2, "def2-svp-jkfit")
    h2_shift = MolecularSystem.from_positions(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    with pytest.raises(ValueError, match="disagrees"):
        compute_1e_gradient_matrices(h2_shift, orb_h2)
    with pytest.raises(ValueError, match="disagrees"):
        contract_1e_gradients(h2_shift, orb_h2, np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="real numeric"):
        contract_1e_gradients(h2, orb_h2, np.ones((2, 2), dtype=bool), np.eye(2))
    with pytest.raises(ValueError, match="real-valued"):
        contract_eri_2c_gradient(aux_h2, np.eye(aux_h2.n_ao, dtype=np.complex128))
    with pytest.raises(ValueError, match="real numeric"):
        contract_eri_3c_gradient(orb_h2, aux_h2, np.zeros((aux_h2.n_ao, 2, 2), dtype=bool))

    # Close nuclei (r = 1e-110 Bohr) must not underflow r^3 to 0 in nuclear_repulsion_gradient.
    h2_close = MolecularSystem.from_positions(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1e-110]])
    g_close = nuclear_repulsion_gradient(h2_close)
    assert np.all(np.isfinite(g_close))
    assert math.isclose(g_close[0, 2], 1e220, rel_tol=1e-12)
    assert math.isclose(g_close[1, 2], -1e220, rel_tol=1e-12)


def test_audit_hardening_ao_lindep_gauge_cancellation_monatomic_and_cphf():
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    h2 = _sys_from_atoms(_H2_BOHR, unit="bohr")

    # 1. P0-1: AO overlap linear dependence (n_mo < n_ao) in RI-RHF and FC split-aux RI-MP2.
    cfg_ao_ld = RHFConfig(
        max_iterations=150,
        energy_tol=1e-13,
        density_tol=1e-11,
        grad_tol=1e-11,
        lindep_ao=0.05,
    )
    ri_h2o = build_ri_integrals(
        h2o, "def2-svp", aux_basis="def2-svp-jkfit", aux_basis_mp2="def2-svp-ri"
    )
    rhf_ld = run_rhf(ri_h2o, config=cfg_ao_ld)
    assert rhf_ld.converged and rhf_ld.n_mo < ri_h2o.n_ao

    g_rhf_ld = run_rhf_gradient(
        h2o, "def2-svp", aux_basis="def2-svp-jkfit", rhf_config=cfg_ao_ld
    )
    g_mp2_ld = run_rimp2_gradient(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        rhf_config=cfg_ao_ld,
        mp2_config=RIMP2Config(frozen_core=True),
    )
    assert g_mp2_ld.cphf_converged
    step = 1e-5
    coords0 = h2o.positions_bohr.copy()
    for atom_idx, axis in ((0, 2), (1, 1), (1, 2)):
        e_rhf_pair: list[float] = []
        e_mp2_pair: list[float] = []
        for sign in (-1.0, 1.0):
            c = coords0.copy()
            c[atom_idx, axis] += sign * step
            s = MolecularSystem.from_positions(h2o.symbols, c, unit="bohr")
            ri = build_ri_integrals(
                s, "def2-svp", aux_basis="def2-svp-jkfit", aux_basis_mp2="def2-svp-ri"
            )
            r = run_rhf(ri, config=cfg_ao_ld)
            assert r.converged and r.n_mo == rhf_ld.n_mo
            e_rhf_pair.append(r.total_energy)
            e_mp2_pair.append(
                run_rimp2(r, ri, system=s, config=RIMP2Config(frozen_core=True)).total_energy
            )
        fd_r = (e_rhf_pair[1] - e_rhf_pair[0]) / (2.0 * step)
        fd_m = (e_mp2_pair[1] - e_mp2_pair[0]) / (2.0 * step)
        assert abs(g_rhf_ld.gradient[atom_idx, axis] - fd_r) <= 1e-8
        assert abs(g_mp2_ld.gradient[atom_idx, axis] - fd_m) <= 1e-8

    # 2. P0-2 & P1-1 & P1-2: Auxiliary gauge alignment/rejection and caller rhf_result checks.
    # Trigger eigh keeping all 76 modes (lindep=1e-6), pass integrals with default lindep=1e-12.
    ri_eigh_full = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-ri", lindep=1e-6)
    g_auto_rhf = run_rhf_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri")
    g_align_rhf = run_rhf_gradient(
        h2o, "sto-3g", aux_basis="def2-svp-ri", integrals=ri_eigh_full, lindep=1e-12
    )
    np.testing.assert_allclose(g_align_rhf.gradient, g_auto_rhf.gradient, rtol=0.0, atol=1e-12)

    g_auto_mp2 = run_rimp2_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri")
    g_align_mp2 = run_rimp2_gradient(
        h2o, "sto-3g", aux_basis="def2-svp-ri", integrals=ri_eigh_full, lindep=1e-12
    )
    np.testing.assert_allclose(g_align_mp2.gradient, g_auto_mp2.gradient, rtol=0.0, atol=1e-12)

    # Arbitrary orthogonal rotation Q @ B (not Cholesky or eigh) must fail closed.
    rng = np.random.default_rng(7)
    q_rot, _ = scipy.linalg.qr(rng.standard_normal((ri_eigh_full.n_aux, ri_eigh_full.n_aux)))
    b_rot = np.einsum("pq,quv->puv", q_rot, ri_eigh_full.b_tensor)
    ri_rot = RIIntegrals(
        overlap=ri_eigh_full.overlap,
        kinetic=ri_eigh_full.kinetic,
        nuclear=ri_eigh_full.nuclear,
        b_tensor=b_rot,
        nuclear_repulsion_energy=ri_eigh_full.nuclear_repulsion_energy,
        n_electrons=ri_eigh_full.n_electrons,
    )
    with pytest.raises(ValueError, match="gauge"):
        run_rhf_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri", integrals=ri_rot)

    # Split-aux integrals passed without aux_basis_mp2 must raise ValueError.
    with pytest.raises(ValueError, match="aux_basis_mp2"):
        run_rimp2_gradient(h2o, "def2-svp", aux_basis="def2-svp-jkfit", integrals=ri_h2o)

    # Malformed or mismatched rhf_result checks (n_mo < n_occ, complex, wrong geometry).
    rhf_h2o_ref = run_rhf(ri_eigh_full, config=_TIGHT_RHF_CFG)
    bad_nmo = RHFResult(
        converged=True,
        iterations=1,
        total_energy=rhf_h2o_ref.total_energy,
        electronic_energy=rhf_h2o_ref.electronic_energy,
        nuclear_repulsion_energy=rhf_h2o_ref.nuclear_repulsion_energy,
        orbital_energies=rhf_h2o_ref.orbital_energies[:2],
        mo_coefficients=rhf_h2o_ref.mo_coefficients[:, :2],
        density_matrix=rhf_h2o_ref.density_matrix,
        overlap_matrix=rhf_h2o_ref.overlap_matrix,
        fock_matrix=rhf_h2o_ref.fock_matrix,
        n_occ=5,
        n_mo=2,
        backend_used="cpu",
        gemm_info=(),
        max_diis_error=0.0,
    )
    with pytest.raises(ValueError, match="invalid orbital counts"):
        run_rhf_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri", rhf_result=bad_nmo)

    bad_complex = RHFResult(
        converged=True,
        iterations=1,
        total_energy=rhf_h2o_ref.total_energy,
        electronic_energy=rhf_h2o_ref.electronic_energy,
        nuclear_repulsion_energy=rhf_h2o_ref.nuclear_repulsion_energy,
        orbital_energies=rhf_h2o_ref.orbital_energies,
        mo_coefficients=rhf_h2o_ref.mo_coefficients.astype(np.complex128),
        density_matrix=rhf_h2o_ref.density_matrix,
        overlap_matrix=rhf_h2o_ref.overlap_matrix,
        fock_matrix=rhf_h2o_ref.fock_matrix,
        n_occ=rhf_h2o_ref.n_occ,
        n_mo=rhf_h2o_ref.n_mo,
        backend_used="cpu",
        gemm_info=(),
        max_diis_error=0.0,
    )
    with pytest.raises(ValueError, match="real-valued"):
        run_rhf_gradient(h2o, "sto-3g", aux_basis="def2-svp-ri", rhf_result=bad_complex)

    h2o_disp = MolecularSystem.from_positions(
        h2o.symbols,
        h2o.positions_bohr + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]]),
        unit="bohr",
    )
    with pytest.raises(ValueError, match="nuclear_repulsion_energy"):
        run_rhf_gradient(h2o_disp, "sto-3g", aux_basis="def2-svp-ri", rhf_result=rhf_h2o_ref)

    # 3. P0-3: Asymmetric-exponent p-p cancellation (alpha=1e12, beta=1e-4) on dS, dT, dV, d3c.
    sys_pp = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.6, 0.4, 1.3]], unit="bohr"
    )
    sh_hi = BasisShell.from_raw(
        atom_index=0,
        center_bohr=sys_pp.positions_bohr[0],
        angular_momentum=1,
        exponents=np.array([1e12]),
        raw_coefficients=np.array([1.0]),
        spherical=True,
    )
    sh_lo = BasisShell.from_raw(
        atom_index=1,
        center_bohr=sys_pp.positions_bohr[1],
        angular_momentum=1,
        exponents=np.array([1e-4]),
        raw_coefficients=np.array([1.0]),
        spherical=True,
    )
    bs_hl = BasisSet("pp-hl", "orbital", True, (sh_hi, sh_lo), 6, 1)
    # Mirror positions so atom 0 <-> atom 1 swaps the two shells identically.
    sys_pp_sw = MolecularSystem.from_positions(
        ["H", "H"], [sys_pp.positions_bohr[1], sys_pp.positions_bohr[0]], unit="bohr"
    )
    bs_lh_sw = BasisSet(
        "pp-lh",
        "orbital",
        True,
        (
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=sys_pp_sw.positions_bohr[0],
                angular_momentum=1,
                exponents=np.array([1e-4]),
                raw_coefficients=np.array([1.0]),
                spherical=True,
            ),
            BasisShell.from_raw(
                atom_index=1,
                center_bohr=sys_pp_sw.positions_bohr[1],
                angular_momentum=1,
                exponents=np.array([1e12]),
                raw_coefficients=np.array([1.0]),
                spherical=True,
            ),
        ),
        6,
        1,
    )
    ds_hl, dt_hl, dv_hl = compute_1e_gradient_matrices(sys_pp, bs_hl)
    ds_lh, dt_lh, dv_lh = compute_1e_gradient_matrices(sys_pp_sw, bs_lh_sw)
    # Atom 0 (hi, 0:3) in sys_pp maps to atom 1 (hi, 3:6) in sys_pp_sw.
    np.testing.assert_allclose(ds_hl[0, :, :3, 3:], ds_lh[1, :, 3:, :3], rtol=1e-12, atol=1e-25)
    np.testing.assert_allclose(dt_hl[0, :, :3, 3:], dt_lh[1, :, 3:, :3], rtol=1e-12, atol=1e-25)
    np.testing.assert_allclose(dv_hl[0, :, :3, 3:], dv_lh[1, :, 3:, :3], rtol=1e-12, atol=1e-25)
    aux_pp = BasisSet(
        "aux-pp",
        "rifit",
        True,
        (
            BasisShell.from_raw(
                atom_index=0,
                center_bohr=sys_pp.positions_bohr[0],
                angular_momentum=0,
                exponents=np.array([1.5]),
                raw_coefficients=np.array([1.0]),
                spherical=True,
            ),
        ),
        1,
        0,
    )
    aux_pp_sw = BasisSet(
        "aux-pp-sw",
        "rifit",
        True,
        (
            BasisShell.from_raw(
                atom_index=1,
                center_bohr=sys_pp_sw.positions_bohr[1],
                angular_momentum=0,
                exponents=np.array([1.5]),
                raw_coefficients=np.array([1.0]),
                spherical=True,
            ),
        ),
        1,
        0,
    )
    g3_off = np.zeros((1, 6, 6), dtype=np.float64)
    g3_off[0, :3, 3:] = np.arange(1, 10, dtype=np.float64).reshape(3, 3)
    g3_off[0, 3:, :3] = g3_off[0, :3, 3:].T
    g3_off_sw = np.zeros((1, 6, 6), dtype=np.float64)
    g3_off_sw[0, :3, 3:] = g3_off[0, 3:, :3]
    g3_off_sw[0, 3:, :3] = g3_off[0, :3, 3:]
    gc_hl = contract_eri_3c_gradient(bs_hl, aux_pp, g3_off, pair_screen_tol=0.0, n_atoms=2)
    gc_lh = contract_eri_3c_gradient(bs_lh_sw, aux_pp_sw, g3_off_sw, pair_screen_tol=0.0, n_atoms=2)
    np.testing.assert_allclose(gc_hl[0], gc_lh[1], rtol=1e-12, atol=1e-25)

    # 4. 1-atom closed-shell systems: He/sto-3g (n_virt==0), He/def2-svp, Ne/def2-svp (FC).
    atom_cases = (("He", "sto-3g", False), ("He", "def2-svp", False), ("Ne", "def2-svp", True))
    for elem, bas, fc in atom_cases:
        atom_sys = MolecularSystem.from_positions([elem], [[0.0, 0.0, 0.0]], unit="bohr")
        g_r = run_rhf_gradient(atom_sys, bas)
        g_m = run_rimp2_gradient(atom_sys, bas, mp2_config=RIMP2Config(frozen_core=fc))
        np.testing.assert_allclose(g_r.gradient, 0.0, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(g_m.gradient, 0.0, rtol=0.0, atol=1e-14)
        assert g_m.cphf_converged
        ft = QCForceTerm([elem], bas, method="rimp2", mp2_config=RIMP2Config(frozen_core=fc))
        _, f_atom = ft.energy_forces(mx.array([[0.0, 0.0, 0.0]], dtype=mx.float64))
        np.testing.assert_allclose(np.asarray(f_atom), 0.0, rtol=0.0, atol=1e-12)

    # 5. Split-aux eigh-truncated fallback (drops modes in both jkfit and ri) + Cartesian aux FC.
    g_split_eigh = run_rimp2_gradient(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        mp2_config=RIMP2Config(frozen_core=True),
        lindep=2e-4,
    )
    fd_split_eigh = _central_fd_energy_gradient(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        method="rimp2",
        mp2_config=RIMP2Config(frozen_core=True),
        lindep=2e-4,
        coords_mask=[(0, 2), (1, 1)],
    )
    for atom_idx, axis in ((0, 2), (1, 1)):
        assert abs(g_split_eigh.gradient[atom_idx, axis] - fd_split_eigh[atom_idx, axis]) <= 1e-8

    aux_jk_cart = load_basis(h2o, "def2-svp-jkfit", spherical=False)
    aux_ri_cart = load_basis(h2o, "def2-svp-ri", spherical=False)
    g_cart_split = run_rimp2_gradient(
        h2o,
        "6-31g*",
        aux_basis=aux_jk_cart,
        aux_basis_mp2=aux_ri_cart,
        spherical=False,
        mp2_config=RIMP2Config(frozen_core=True),
    )
    fd_cart_split = _central_fd_energy_gradient(
        h2o,
        "6-31g*",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        spherical=False,
        aux_spherical=False,
        method="rimp2",
        mp2_config=RIMP2Config(frozen_core=True),
        coords_mask=[(0, 2), (1, 1)],
    )
    for atom_idx, axis in ((0, 2), (1, 1)):
        assert abs(g_cart_split.gradient[atom_idx, axis] - fd_cart_split[atom_idx, axis]) <= 1e-8

    # 6. Unconverged CPHF (cphf_max_iter=1) and QCForceTerm split-aux FC repeated geometry calls.
    res_unconv_cphf = run_rimp2_gradient(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        grad_config=RIMP2GradientConfig(cphf_max_iter=1, cphf_tol=1e-15),
    )
    assert not res_unconv_cphf.cphf_converged
    term_unconv = QCForceTerm(
        ["O", "H", "H"],
        "def2-svp",
        method="rimp2",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        grad_config=RIMP2GradientConfig(cphf_max_iter=1, cphf_tol=1e-15),
    )
    with pytest.raises(RuntimeError, match="CPHF"):
        term_unconv.energy_forces(mx.array(h2o.positions_bohr * BOHR_TO_ANGSTROM, dtype=mx.float64))

    term_mp2_fc = QCForceTerm(
        ["O", "H", "H"],
        "sto-3g",
        method="rimp2",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        mp2_config=RIMP2Config(frozen_core=True),
        unit="bohr",
        energy_unit="hartree",
    )
    e1, f1 = term_mp2_fc.energy_forces(mx.array(h2o.positions_bohr, dtype=mx.float64))
    e2, f2 = term_mp2_fc.energy_forces(mx.array(h2o_disp.positions_bohr, dtype=mx.float64))
    assert float(np.asarray(e1)) != float(np.asarray(e2))
    assert not np.allclose(np.asarray(f1), np.asarray(f2))
    _ = h2


@pytest.mark.reference
@pytest.mark.parametrize(
    ("atoms", "basis_name", "aux_name", "spherical", "aux_spherical"),
    [
        (_H2O_ANGSTROM, "sto-3g", "def2-svp-jkfit", True, True),
        (_H2O_ANGSTROM, "6-31g*", "def2-svp-jkfit", False, False),
        (_H2O_ANGSTROM, "6-31g*", "def2-svp-jkfit", True, True),
        (_H2O_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
        (_H2O_ANGSTROM, "def2-tzvp", "def2-tzvp-jkfit", True, True),
        (_CO_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
        (_H2S_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
        (_ZNH2_ASYM_ANGSTROM, "def2-svp", "def2-svp-jkfit", True, True),
    ],
)
def test_pyscf_reference_rhf_gradient_parity(
    atoms,
    basis_name,
    aux_name,
    spherical,
    aux_spherical,
):
    gto_mod, _, scf_mod = _load_pyscf_modules()
    mol = gto_mod.M(
        atom=atoms,
        basis=basis_name,
        unit="Angstrom",
        cart=not spherical,
        verbose=0,
    )
    mf = scf_mod.RHF(mol).density_fit(auxbasis=aux_name)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 150
    mf.kernel()
    assert mf.converged
    g_pyscf = mf.nuc_grad_method().kernel()

    coords_bohr = mol.atom_coords(unit="Bohr")
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    system = MolecularSystem.from_positions(symbols, coords_bohr, unit="bohr")
    aux_obj = load_basis(system, aux_name, spherical=aux_spherical)
    res = run_rhf_gradient(system, basis_name, aux_basis=aux_obj, spherical=spherical)
    np.testing.assert_allclose(res.gradient, g_pyscf, rtol=0.0, atol=1e-10)


@pytest.mark.reference
@pytest.mark.parametrize(
    ("atoms", "frozen_core", "step"),
    [
        (_H2O_ANGSTROM, False, 1e-4),
        (_H2O_ANGSTROM, True, 1e-4),
        (_CO_ANGSTROM, True, 3e-5),
    ],
    ids=["H2O-AE-split", "H2O-FC-split", "CO-FC-split"],
)
def test_pyscf_reference_rimp2_gradient_fd_parity(atoms, frozen_core, step):
    gto_mod, mp_mod, scf_mod = _load_pyscf_modules()
    mol0 = gto_mod.M(atom=atoms, basis="def2-svp", unit="Angstrom", verbose=0)
    coords0 = mol0.atom_coords(unit="Bohr")
    symbols = [mol0.atom_symbol(i) for i in range(mol0.natm)]
    system = MolecularSystem.from_positions(symbols, coords0, unit="bohr")

    res = run_rimp2_gradient(
        system,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        mp2_config=RIMP2Config(frozen_core=frozen_core),
    )
    assert res.cphf_converged

    g_fd = np.zeros_like(coords0)
    for atom_idx in range(len(symbols)):
        for axis in range(3):
            energies: list[float] = []
            for sign in (-1.0, 1.0):
                coords = coords0.copy()
                coords[atom_idx, axis] += sign * step
                mol = gto_mod.M(
                    atom=[(symbols[i], tuple(coords[i])) for i in range(len(symbols))],
                    basis="def2-svp",
                    unit="Bohr",
                    verbose=0,
                )
                mf = scf_mod.RHF(mol).density_fit(auxbasis="def2-svp-jkfit")
                mf.conv_tol = 1e-14
                mf.conv_tol_grad = 1e-12
                mf.max_cycle = 200
                mf.kernel()
                assert mf.converged
                m2 = mp_mod.MP2(mf).density_fit(auxbasis="def2-svp-ri")
                if frozen_core:
                    m2 = m2.set_frozen()
                m2.kernel()
                energies.append(float(mf.e_tot + m2.e_corr))
            g_fd[atom_idx, axis] = (energies[1] - energies[0]) / (2.0 * step)

    np.testing.assert_allclose(res.gradient, g_fd, rtol=0.0, atol=1e-8)
