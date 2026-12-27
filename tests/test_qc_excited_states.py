"""Closed-shell and open-shell RI excited-state, dipole, and CIS gradient tests."""

from __future__ import annotations

import importlib
import io
import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic.core import Cell
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.qc import (
    MolecularSystem,
    PointChargeField,
    QCForceTerm,
    RHFConfig,
    RIMP2GradientConfig,
    UHFConfig,
    build_ri_integrals,
    compute_overlap,
    load_basis,
    run_rhf,
    run_rohf,
    run_uhf,
)
from mlx_atomistic.qc.excited import (
    ADC2Result,
    CISDResult,
    CISResult,
    UADC2Result,
    UCISResult,
    _ClosedShellADC2Context,
    compute_dipole_integrals,
    davidson_eigensolver,
    run_ri_adc2,
    run_ri_cis,
    run_ri_cis_d,
    run_ri_uadc2,
    run_ri_ucis,
)
from mlx_atomistic.qc.excited_grad import (
    CISForceTerm,
    RICISGradientResult,
    ri_cis_gradient,
    run_ri_cis_gradient,
)
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM

_H2O_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -0.757, 0.587)),
    ("H", (0.0, 0.757, 0.587)),
]
_H2CO_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.21)),
    ("H", (0.0, 0.94, -0.58)),
    ("H", (0.0, -0.94, -0.58)),
]
# Slightly broken-symmetry H2CO so every Cartesian gradient component is nonzero.
_H2CO_ASYM_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.21)),
    ("H", (0.0, 0.94, -0.58)),
    ("H", (0.10, -0.94, -0.58)),
]
_CH2_TRIPLET_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.86, 0.65)),
    ("H", (0.0, -0.86, 0.65)),
]
_H2CO_TRIPLET_ANGSTROM = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 1.25)),
    ("H", (0.0, 0.94, -0.58)),
    ("H", (0.0, -0.94, -0.58)),
]
_OH_DOUBLET_ANGSTROM = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 0.97)),
]

_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
)
_TIGHT_UHF_CFG = UHFConfig(
    max_iterations=150,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
)


@dataclass(frozen=True)
class _DuckPointCharges:
    """Duck-typed MM point-charge container matching PointChargeField protocol."""

    coords_bohr: np.ndarray
    charges: np.ndarray
    include_nuc_mm: bool = True


def _sys_from_atoms(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    spin: int = 0,
    unit: str = "angstrom",
) -> MolecularSystem:
    symbols = [sym for sym, _ in atoms]
    coords = [pos for _, pos in atoms]
    return MolecularSystem.from_positions(symbols, coords, spin=spin, unit=unit)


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
        importlib.import_module("pyscf.scf"),
        importlib.import_module("pyscf.tdscf"),
        importlib.import_module("pyscf.adc"),
    )


def test_davidson_eigensolver_random_degenerate_and_small():
    rng = np.random.default_rng(2026)

    # 1. Small matrix direct eigh fast path (n_dim <= 64).
    n_small = 30
    a_small = rng.standard_normal((n_small, n_small))
    a_small = 0.5 * (a_small + a_small.T) + np.diag(np.linspace(1.0, 15.0, n_small))
    evals_ref, _ = scipy.linalg.eigh(a_small)
    evals, evecs, conv, iters = davidson_eigensolver(
        lambda v: a_small @ v,
        np.diag(a_small),
        5,
        tol=1e-11,
    )
    assert conv and iters == 1
    np.testing.assert_allclose(evals, evals_ref[:5], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(evecs.T @ evecs, np.eye(5), rtol=0.0, atol=1e-12)

    # 2. Larger diagonally dominant symmetric matrix with exact 3-fold degeneracy.
    n_big = 140
    q_orth, _ = scipy.linalg.qr(rng.standard_normal((n_big, n_big)))
    # Build diagonally dominant matrix with degenerate lowest cluster.
    diag_vals = np.linspace(0.5, 25.0, n_big)
    diag_vals[0] = 0.4
    diag_vals[1] = 0.4
    diag_vals[2] = 0.4
    diag_vals[3] = 0.4001
    # Small orthogonal mixing so diagonal preconditioner is nontrivial.
    rot_small = scipy.linalg.expm(0.08 * (q_orth - q_orth.T))
    a_big = rot_small @ np.diag(diag_vals) @ rot_small.T
    a_big = 0.5 * (a_big + a_big.T)
    evals_big, evecs_big, conv_big, iters_big = davidson_eigensolver(
        lambda v: a_big @ v,
        np.diag(a_big),
        6,
        tol=1e-10,
        max_iter=200,
        max_subspace=36,
    )
    assert conv_big
    assert iters_big >= 1
    np.testing.assert_allclose(evals_big, np.sort(diag_vals)[:6], rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(evecs_big.T @ evecs_big, np.eye(6), rtol=0.0, atol=1e-10)
    res_big = a_big @ evecs_big - evecs_big * evals_big[None, :]
    assert float(np.max(np.linalg.norm(res_big, axis=0))) <= 1e-10

    # Validation checks.
    with pytest.raises(ValueError, match="n_roots"):
        davidson_eigensolver(lambda v: a_small @ v, np.diag(a_small), n_small + 1)
    with pytest.raises(ValueError, match="tol"):
        davidson_eigensolver(lambda v: a_small @ v, np.diag(a_small), 2, tol=0.0)


def test_dipole_integrals_properties_and_h2o_molecular_dipole():
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    for bas_name, sph in (("def2-svp", True), ("6-31g*", False)):
        bas = load_basis(h2o, bas_name, spherical=sph)
        ovlp = compute_overlap(bas)
        dip0 = compute_dipole_integrals(bas)
        assert dip0.shape == (3, bas.n_ao, bas.n_ao)
        # Exact symmetry of every component matrix.
        np.testing.assert_allclose(dip0, dip0.transpose(0, 2, 1), rtol=0.0, atol=1e-14)
        # Exact gauge-origin translation identity: <mu|r - O|nu> == <mu|r|nu> - O * S.
        origin = np.array([1.3, -0.7, 2.1], dtype=np.float64)
        dip_o = compute_dipole_integrals(bas, origin_bohr=origin)
        for axis in range(3):
            np.testing.assert_allclose(
                dip_o[axis],
                dip0[axis] - origin[axis] * ovlp,
                rtol=0.0,
                atol=1e-13,
            )

    # Physical H2O molecular dipole moment (in Debye, 1 a.u. = 2.541746473 D).
    bas_svp = load_basis(h2o, "def2-svp")
    ints = build_ri_integrals(h2o, bas_svp)
    rhf = run_rhf(ints, config=_TIGHT_RHF_CFG)
    dip0 = compute_dipole_integrals(bas_svp)
    mu_elec = -np.einsum("uv,xuv->x", rhf.density_matrix, dip0)
    mu_nuc = np.sum(
        np.asarray(h2o.atomic_numbers, dtype=np.float64)[:, None] * h2o.positions_bohr,
        axis=0,
    )
    mu_tot = mu_nuc + mu_elec
    # Water lies in the yz plane with C2 axis along z, so mu_x == mu_y == 0.
    assert abs(mu_tot[0]) < 1e-12
    assert abs(mu_tot[1]) < 1e-12
    mu_debye = float(np.linalg.norm(mu_tot)) * 2.541746473
    assert 1.8 < mu_debye < 2.4


def test_closed_shell_cis_cisd_adc2_h2o_h2co_and_point_charges():
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    h2co = _sys_from_atoms(_H2CO_ANGSTROM)

    # 1. H2O / def2-svp singlet and triplet CIS, CIS(D), ADC(2).
    bas_h2o = load_basis(h2o, "def2-svp")
    ints_h2o = build_ri_integrals(h2o, bas_h2o)
    rhf_h2o = run_rhf(ints_h2o, config=_TIGHT_RHF_CFG)

    cis_s = run_ri_cis(rhf_h2o, ints_h2o, n_roots=4, spin_state="singlet", basis=bas_h2o)
    cis_t = run_ri_cis(rhf_h2o, ints_h2o, n_roots=4, spin_state="triplet", basis=bas_h2o)
    assert isinstance(cis_s, CISResult)
    assert cis_s.converged and cis_t.converged
    assert cis_s == run_ri_cis(rhf_h2o, ints_h2o, n_roots=4, spin_state="singlet", basis=bas_h2o)
    # Triplet S0->T1 sits below Singlet S0->S1 (Hund / exchange stabilization).
    assert cis_t.excitation_energies[0] < cis_s.excitation_energies[0]
    # Frobenius normalization of CIS amplitudes.
    for k in range(4):
        assert math.isclose(float(np.linalg.norm(cis_s.amplitudes[k])), 1.0, rel_tol=1e-12)
        assert math.isclose(float(np.linalg.norm(cis_t.amplitudes[k])), 1.0, rel_tol=1e-12)
    # Triplet dipole transitions are spin-forbidden.
    assert cis_t.transition_dipoles is not None and cis_t.oscillator_strengths is not None
    np.testing.assert_array_equal(cis_t.transition_dipoles, np.zeros((4, 3)))
    np.testing.assert_array_equal(cis_t.oscillator_strengths, np.zeros(4))
    assert cis_s.oscillator_strengths is not None and cis_s.oscillator_strengths[0] > 0.01

    cisd_s = run_ri_cis_d(rhf_h2o, ints_h2o, n_roots=4, spin_state="singlet", basis=bas_h2o)
    cisd_t = run_ri_cis_d(rhf_h2o, ints_h2o, n_roots=4, spin_state="triplet", basis=bas_h2o)
    assert isinstance(cisd_s, CISDResult)
    assert np.all(cisd_s.doubles_direct_corrections < 0.0)
    assert np.all(cisd_t.doubles_direct_corrections < 0.0)
    # Doubles correlation lowers H2O valence excitation energies vs CIS.
    assert cisd_s.excitation_energies[0] < cis_s.excitation_energies[0]
    assert cisd_t.excitation_energies[0] < cis_t.excitation_energies[0]

    adc_s = run_ri_adc2(rhf_h2o, ints_h2o, n_roots=4, spin_state="singlet", basis=bas_h2o, tol=1e-8)
    adc_t = run_ri_adc2(rhf_h2o, ints_h2o, n_roots=4, spin_state="triplet", basis=bas_h2o, tol=1e-8)
    assert isinstance(adc_s, ADC2Result)
    assert adc_s.converged and adc_t.converged
    assert np.all((adc_s.singles_norm_sq > 0.85) & (adc_s.singles_norm_sq < 1.0))
    for k in range(4):
        assert math.isclose(
            float(np.sum(adc_s.amplitudes[k] ** 2)),
            float(adc_s.singles_norm_sq[k]),
            rel_tol=1e-12,
        )
    assert adc_t.excitation_energies[0] < adc_s.excitation_energies[0]
    assert abs(adc_s.excitation_energies[0] - cisd_s.excitation_energies[0]) < 0.02

    # Verify streaming ADC(2) path matches dense 4-index path to machine precision.
    ctx_dense = _ClosedShellADC2Context(rhf_h2o, ints_h2o, n_frozen=0, spin_state="singlet")
    ctx_stream = _ClosedShellADC2Context(rhf_h2o, ints_h2o, n_frozen=0, spin_state="singlet")
    ctx_stream._dense_4index = False
    ctx_stream.g_4d = None
    ctx_stream.t2_4d = None
    ctx_stream.g_tilde_4d = None
    ctx_stream.t2_tilde_4d = None
    ctx_stream._precompute_mp2_and_self_energies()
    np.testing.assert_allclose(ctx_stream.e_mp2_corr, ctx_dense.e_mp2_corr, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(ctx_stream.sigma_oo, ctx_dense.sigma_oo, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(ctx_stream.sigma_vv, ctx_dense.sigma_vv, rtol=0.0, atol=1e-13)
    v_test = cis_s.amplitudes[0].ravel()
    sig_d, x2_d = ctx_dense.m_eff_matvec(v_test, 0.28)
    sig_s, x2_s = ctx_stream.m_eff_matvec(v_test, 0.28)
    np.testing.assert_allclose(sig_s, sig_d, rtol=0.0, atol=1e-13)
    assert abs(x2_s - x2_d) <= 1e-13
    dip_ao_h2o = compute_dipole_integrals(bas_h2o)
    td_d = ctx_dense.isr1_transition_dipole(
        adc_s.amplitudes[0], float(adc_s.excitation_energies[0]), dip_ao_h2o
    )
    td_s = ctx_stream.isr1_transition_dipole(
        adc_s.amplitudes[0], float(adc_s.excitation_energies[0]), dip_ao_h2o
    )
    np.testing.assert_allclose(td_s, td_d, rtol=0.0, atol=1e-13)

    # 2. H2CO high-level (system, basis) convenience path with and without point_charges.
    pc = _DuckPointCharges(
        coords_bohr=np.array([[0.0, 0.0, 6.0], [0.0, 0.0, -5.0]], dtype=np.float64),
        charges=np.array([-0.6, 0.6], dtype=np.float64),
    )
    cis_gas = run_ri_cis(h2co, "sto-3g", n_roots=3, spin_state="singlet")
    cis_qmmm = run_ri_cis(h2co, "sto-3g", n_roots=3, spin_state="singlet", point_charges=pc)
    adc_gas = run_ri_adc2(h2co, "sto-3g", n_roots=2, spin_state="singlet", tol=1e-8)
    adc_qmmm = run_ri_adc2(
        h2co, "sto-3g", n_roots=2, spin_state="singlet", point_charges=pc, tol=1e-8
    )
    assert cis_gas.converged and cis_qmmm.converged
    assert adc_gas.converged and adc_qmmm.converged
    # External dipolar field shifts n->pi* S1 excitation energy (solvatochromic shift).
    assert abs(cis_qmmm.excitation_energies[0] - cis_gas.excitation_energies[0]) > 1e-3
    assert abs(adc_qmmm.excitation_energies[0] - adc_gas.excitation_energies[0]) > 1e-3

    # Immutability check.
    with pytest.raises(ValueError, match="read-only"):
        cis_gas.excitation_energies[0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        adc_gas.singles_norm_sq[0] = 0.0


def test_open_shell_ucis_and_uadc2_closed_shell_parity_and_triplets():
    # 1. Closed-shell H2O: UCIS and UADC(2) must reproduce BOTH RHF singlets and triplets!
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    bas_h2o = load_basis(h2o, "sto-3g")
    ints_h2o = build_ri_integrals(h2o, bas_h2o)
    rhf_h2o = run_rhf(ints_h2o, config=_TIGHT_RHF_CFG)
    uhf_h2o = run_uhf(ints_h2o, spin=0, config=_TIGHT_UHF_CFG)

    cis_s = run_ri_cis(rhf_h2o, ints_h2o, n_roots=6, spin_state="singlet", basis=bas_h2o)
    cis_t = run_ri_cis(rhf_h2o, ints_h2o, n_roots=6, spin_state="triplet", basis=bas_h2o)
    ucis_cs = run_ri_ucis(uhf_h2o, ints_h2o, n_roots=8, basis=bas_h2o)
    assert isinstance(ucis_cs, UCISResult)
    assert ucis_cs.converged
    expected_cis = np.sort(np.concatenate([cis_s.excitation_energies, cis_t.excitation_energies]))[
        :8
    ]
    np.testing.assert_allclose(ucis_cs.excitation_energies, expected_cis, rtol=0.0, atol=1e-9)
    # Closed-shell <S^2> must be exactly 0 (singlets) or 2 (triplets).
    for s2_val in ucis_cs.excited_s_squared:
        assert min(abs(s2_val - 0.0), abs(s2_val - 2.0)) < 1e-9

    adc_s = run_ri_adc2(rhf_h2o, ints_h2o, n_roots=5, spin_state="singlet", basis=bas_h2o, tol=1e-8)
    adc_t = run_ri_adc2(rhf_h2o, ints_h2o, n_roots=5, spin_state="triplet", basis=bas_h2o, tol=1e-8)
    uadc_cs = run_ri_uadc2(uhf_h2o, ints_h2o, n_roots=6, basis=bas_h2o, tol=1e-8)
    assert isinstance(uadc_cs, UADC2Result)
    assert uadc_cs.converged
    expected_adc = np.sort(np.concatenate([adc_s.excitation_energies, adc_t.excitation_energies]))[
        :6
    ]
    np.testing.assert_allclose(uadc_cs.excitation_energies, expected_adc, rtol=0.0, atol=1e-7)
    # Match singlet ISR(1) oscillator strengths between RADC(2) and UADC(2).
    assert adc_s.oscillator_strengths is not None and uadc_cs.oscillator_strengths is not None
    u_sing_idx = [k for k in range(6) if uadc_cs.excited_s_squared[k] < 0.5]
    np.testing.assert_allclose(
        uadc_cs.oscillator_strengths[u_sing_idx],
        adc_s.oscillator_strengths[: len(u_sing_idx)],
        rtol=0.0,
        atol=1e-7,
    )

    # 2. Open-shell triplet CH2 and H2CO T1 (spin=2): triplet-triplet excitations and <S^2>.
    for atoms in (_CH2_TRIPLET_ANGSTROM, _H2CO_TRIPLET_ANGSTROM):
        sys_t = _sys_from_atoms(atoms, spin=2)
        ucis_t = run_ri_ucis(sys_t, "sto-3g", n_roots=4)
        uadc_t = run_ri_uadc2(sys_t, "sto-3g", n_roots=4, tol=1e-8)
        assert ucis_t.converged and uadc_t.converged
        assert ucis_t.oscillator_strengths is not None
        assert uadc_t.oscillator_strengths is not None
        # At least one dipole-allowed triplet-triplet absorption has f > 0.
        assert float(np.max(ucis_t.oscillator_strengths)) > 1e-4
        assert float(np.max(uadc_t.oscillator_strengths)) > 1e-4
        # Lowest triplet-triplet root stays close to S=1 (<S^2> ~ 2).
        assert 1.9 < ucis_t.excited_s_squared[0] < 2.2
        assert 1.9 < uadc_t.excited_s_squared[0] < 2.2
        assert np.all((uadc_t.singles_norm_sq > 0.85) & (uadc_t.singles_norm_sq <= 1.0))


def _central_fd_cis_qm_gradient(
    system: MolecularSystem,
    basis_name: str,
    *,
    state_index: int = 1,
    spin_state: str = "singlet",
    n_frozen: int = 0,
    aux_basis: str | None = None,
    point_charges: _DuckPointCharges | None = None,
    lindep: float = 1e-12,
    step: float = 5e-5,
) -> np.ndarray:
    c0 = system.positions_bohr.copy()
    grad = np.zeros_like(c0)
    n_solve = max(state_index + 2, 4)
    for atom_idx in range(system.n_atoms):
        for axis in range(3):
            vals: list[float] = []
            for sign in (-1.0, 1.0):
                coords = c0.copy()
                coords[atom_idx, axis] += sign * step
                disp_sys = MolecularSystem.from_positions(
                    system.symbols,
                    coords,
                    charge=system.charge,
                    spin=system.spin,
                    unit="bohr",
                )
                res = run_ri_cis(
                    disp_sys,
                    basis_name,
                    n_roots=n_solve,
                    spin_state=spin_state,
                    n_frozen=n_frozen,
                    aux_basis=aux_basis,
                    point_charges=point_charges,
                    rhf_config=_TIGHT_RHF_CFG,
                    lindep=lindep,
                    tol=1e-11,
                )
                vals.append(float(res.excited_total_energies[state_index - 1]))
            grad[atom_idx, axis] = (vals[1] - vals[0]) / (2.0 * step)
    return grad


def test_ri_cis_gradient_central_fd_singlet_triplet_frozen_eigh_and_qmmm():
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    h2co = _sys_from_atoms(_H2CO_ASYM_ANGSTROM)

    # 1. H2O / def2-svp singlet S1 and triplet T1 + alias check + rotational equivariance.
    for sp in ("singlet", "triplet"):
        res = ri_cis_gradient(h2o, "def2-svp", state_index=1, spin_state=sp)
        assert isinstance(res, RICISGradientResult)
        assert res.cphf_converged and res.cphf_residual <= 1e-11
        g_fd = _central_fd_cis_qm_gradient(h2o, "def2-svp", state_index=1, spin_state=sp)
        np.testing.assert_allclose(res.gradient, g_fd, rtol=0.0, atol=1e-7)
        np.testing.assert_array_equal(res.forces, -res.gradient)
        np.testing.assert_allclose(
            res.rhf_gradient + res.cis_excitation_gradient, res.gradient, rtol=0.0, atol=1e-14
        )
        np.testing.assert_allclose(np.sum(res.gradient, axis=0), 0.0, rtol=0.0, atol=1e-13)

    rot = _random_so3(1337)
    h2o_rot = MolecularSystem.from_positions(
        h2o.symbols,
        h2o.positions_bohr @ rot.T + np.array([1.2, -0.8, 0.5]),
        unit="bohr",
    )
    g0 = run_ri_cis_gradient(h2o, "def2-svp", state_index=1, spin_state="singlet")
    g1 = run_ri_cis_gradient(h2o_rot, "def2-svp", state_index=1, spin_state="singlet")
    np.testing.assert_allclose(g1.gradient, g0.gradient @ rot.T, rtol=0.0, atol=1e-11)

    # 2. H2CO / sto-3g singlet S1, triplet T1, and frozen-core n_frozen=2.
    for sp, n_frz in (("singlet", 0), ("triplet", 0), ("singlet", 2)):
        res_co = run_ri_cis_gradient(
            h2co,
            "sto-3g",
            state_index=1,
            spin_state=sp,
            n_frozen=n_frz,
        )
        assert res_co.cphf_converged
        g_fd_co = _central_fd_cis_qm_gradient(
            h2co,
            "sto-3g",
            state_index=1,
            spin_state=sp,
            n_frozen=n_frz,
        )
        np.testing.assert_allclose(res_co.gradient, g_fd_co, rtol=0.0, atol=1e-7)

    # 3. Truncated eigh aux-metric path (lindep=2e-4 drops small aux eigenvalues).
    res_trunc = run_ri_cis_gradient(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-ri",
        state_index=1,
        spin_state="singlet",
        lindep=2e-4,
    )
    g_fd_trunc = _central_fd_cis_qm_gradient(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-ri",
        state_index=1,
        spin_state="singlet",
        lindep=2e-4,
    )
    np.testing.assert_allclose(res_trunc.gradient, g_fd_trunc, rtol=0.0, atol=1e-7)

    # 4. QM/MM electrostatic embedding: verify BOTH QM and MM gradients vs central FD!
    pc = _DuckPointCharges(
        coords_bohr=np.array([[3.4, 1.1, -1.2], [-2.7, -1.6, 2.3]], dtype=np.float64),
        charges=np.array([-0.834, 0.417], dtype=np.float64),
        include_nuc_mm=True,
    )
    for sp in ("singlet", "triplet"):
        res_mm = run_ri_cis_gradient(
            h2o,
            "def2-svp",
            state_index=1,
            spin_state=sp,
            point_charges=pc,
        )
        assert res_mm.mm_gradient is not None and res_mm.mm_forces is not None
        np.testing.assert_array_equal(res_mm.mm_forces, -res_mm.mm_gradient)
        # Exact Newton's third law across QM + MM subsystem.
        np.testing.assert_allclose(
            np.sum(res_mm.gradient, axis=0) + np.sum(res_mm.mm_gradient, axis=0),
            0.0,
            rtol=0.0,
            atol=1e-13,
        )
        g_qm_fd = _central_fd_cis_qm_gradient(
            h2o, "def2-svp", state_index=1, spin_state=sp, point_charges=pc
        )
        np.testing.assert_allclose(res_mm.gradient, g_qm_fd, rtol=0.0, atol=1e-7)

        step = 5e-5
        g_mm_fd = np.zeros_like(res_mm.mm_gradient)
        for m_idx in range(pc.coords_bohr.shape[0]):
            for axis in range(3):
                vals: list[float] = []
                for sign in (-1.0, 1.0):
                    cm = pc.coords_bohr.copy()
                    cm[m_idx, axis] += sign * step
                    pc_d = _DuckPointCharges(
                        coords_bohr=cm,
                        charges=pc.charges,
                        include_nuc_mm=pc.include_nuc_mm,
                    )
                    r_d = run_ri_cis(
                        h2o,
                        "def2-svp",
                        n_roots=4,
                        spin_state=sp,
                        point_charges=pc_d,
                        rhf_config=_TIGHT_RHF_CFG,
                        tol=1e-11,
                    )
                    vals.append(float(r_d.excited_total_energies[0]))
                g_mm_fd[m_idx, axis] = (vals[1] - vals[0]) / (2.0 * step)
        np.testing.assert_allclose(res_mm.mm_gradient, g_mm_fd, rtol=0.0, atol=1e-7)


def test_cis_force_term_units_and_h2co_s1_geometry_optimization_stokes_shift():
    # 1. Unit conversion consistency across hartree/bohr, eV/angstrom, and kJ/mol/angstrom.
    h2o_ang = np.array([[0.0, 0.0, 0.0], [0.0, -0.757, 0.587], [0.0, 0.757, 0.587]])
    h2o_bohr = h2o_ang / BOHR_TO_ANGSTROM
    term_ha = CISForceTerm(
        ["O", "H", "H"], "sto-3g", state_index=1, unit="bohr", energy_unit="hartree"
    )
    term_ev = CISForceTerm(
        ["O", "H", "H"], "sto-3g", state_index=1, unit="angstrom", energy_unit="eV"
    )
    term_kj = CISForceTerm(
        ["O", "H", "H"], "sto-3g", state_index=1, unit="angstrom", energy_unit="kJ/mol"
    )

    e_ha, f_ha = term_ha.energy_forces(mx.array(h2o_bohr, dtype=mx.float64))
    e_ev, f_ev = term_ev.energy_forces(mx.array(h2o_ang, dtype=mx.float64))
    e_kj, f_kj = term_kj.energy_forces(mx.array(h2o_ang, dtype=mx.float64))
    assert math.isclose(
        float(np.asarray(e_ev)), float(np.asarray(e_ha)) * 27.211386245988, rel_tol=1e-12
    )
    assert math.isclose(
        float(np.asarray(e_kj)), float(np.asarray(e_ev)) * 96.48533212331001, rel_tol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(f_ev),
        np.asarray(f_ha) * (27.211386245988 / BOHR_TO_ANGSTROM),
        rtol=1e-11,
        atol=1e-11,
    )

    with pytest.raises(ValueError, match="cell must be None"):
        term_ha.energy_forces(
            mx.array(h2o_bohr, dtype=mx.float64),
            cell=Cell.orthorhombic((10.0, 10.0, 10.0)),
        )

    # 2. H2CO S0 vs S1 L-BFGS optimization: pyramidalization, C=O stretch, Stokes shift.
    h2co_init_ang = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.21], [0.0, 0.94, -0.58], [0.0, -0.94, -0.58]],
        dtype=np.float64,
    )
    s0_term = QCForceTerm(
        ["C", "O", "H", "H"],
        "sto-3g",
        method="rhf",
        unit="angstrom",
        energy_unit="hartree",
    )
    opt_s0 = minimize_energy(
        h2co_init_ang, s0_term, method="l-bfgs", max_steps=30, force_tolerance=1e-4
    )
    assert opt_s0.converged
    pos_s0 = np.asarray(opt_s0.positions, dtype=np.float64)
    r_co_s0 = float(np.linalg.norm(pos_s0[1] - pos_s0[0]))
    sys_s0 = MolecularSystem.from_positions(["C", "O", "H", "H"], pos_s0, unit="angstrom")
    abs_s1 = run_ri_cis(sys_s0, "sto-3g", n_roots=3, spin_state="singlet")

    # Slightly break C2v planarity to leave the planar S1 saddle point.
    pos_s1_init = pos_s0.copy()
    pos_s1_init[1, 0] += 0.12
    s1_term = CISForceTerm(
        ["C", "O", "H", "H"],
        "sto-3g",
        state_index=1,
        spin_state="singlet",
        unit="angstrom",
        energy_unit="hartree",
    )
    # The first trial step stretches C=O to 2.6 Angstrom, where S1 lies below the RHF reference.
    # The optimizer steps back from there. SciPy then stops at a relative energy change of 2e-9,
    # which can come before a tighter force tolerance.
    opt_s1 = minimize_energy(
        pos_s1_init, s1_term, method="l-bfgs", max_steps=80, force_tolerance=3e-4
    )
    assert opt_s1.converged
    assert float(np.asarray(opt_s1.energy)) < float(np.asarray(opt_s1.energy_history[0]))
    pos_s1 = np.asarray(opt_s1.positions, dtype=np.float64)
    r_co_s1 = float(np.linalg.norm(pos_s1[1] - pos_s1[0]))
    # n->pi* weakens the C=O bond and pyramidalizes formaldehyde.
    assert r_co_s1 > r_co_s0 + 0.05
    n_ch2 = np.cross(pos_s1[2] - pos_s1[0], pos_s1[3] - pos_s1[0])
    n_ch2 /= np.linalg.norm(n_ch2)
    v_co = (pos_s1[1] - pos_s1[0]) / r_co_s1
    oop_deg = math.degrees(math.asin(min(1.0, abs(float(np.dot(n_ch2, v_co))))))
    assert oop_deg > 15.0

    assert s1_term.last_result is not None
    de_abs_ev = float(abs_s1.excitation_energies_ev[0])
    de_em_ev = s1_term.last_result.excitation_energy_ev
    stokes_shift_ev = de_abs_ev - de_em_ev
    assert stokes_shift_ev > 0.5
    assert s1_term.last_result.wavelength_nm > float(abs_s1.wavelengths_nm[0])


def test_excited_state_validation_and_error_handling():
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    with pytest.raises(ValueError, match="spin_state"):
        run_ri_cis(h2o, "sto-3g", spin_state="doublet")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_roots"):
        run_ri_cis(h2o, "sto-3g", n_roots=0)
    with pytest.raises(ValueError, match="n_roots"):
        run_ri_cis(h2o, "sto-3g", n_roots=100)
    with pytest.raises(ValueError, match="state_index"):
        run_ri_cis_gradient(h2o, "sto-3g", state_index=0)
    with pytest.raises(RuntimeError, match="CPHF"):
        term_fail = CISForceTerm(
            ["O", "H", "H"],
            "def2-svp",
            grad_config=RIMP2GradientConfig(cphf_max_iter=1, cphf_tol=1e-15),
        )
        term_fail.energy_forces(mx.array(h2o.positions_bohr * BOHR_TO_ANGSTROM, dtype=mx.float64))


@pytest.mark.reference
@pytest.mark.parametrize("spherical", [True, False], ids=["spherical", "cartesian"])
def test_pyscf_reference_dipole_integrals_parity(spherical):
    gto_mod, _, _, _ = _load_pyscf_modules()
    mol = gto_mod.M(
        atom=_H2O_ANGSTROM,
        basis="def2-tzvp",
        unit="Angstrom",
        cart=not spherical,
        verbose=0,
    )
    sys_h2o = MolecularSystem.from_positions(
        ["O", "H", "H"],
        mol.atom_coords(unit="Bohr"),
        unit="bohr",
    )
    bas = load_basis(sys_h2o, "def2-tzvp", spherical=spherical)
    assert bas.max_l == 3
    r_ours = compute_dipole_integrals(bas)
    r_ref = mol.intor("int1e_r")
    np.testing.assert_allclose(r_ours, r_ref, rtol=0.0, atol=1e-12)

    origin = [0.65, -1.15, 0.35]
    r_ours_shift = compute_dipole_integrals(bas, origin_bohr=origin)
    with mol.with_common_orig(origin):
        r_ref_shift = mol.intor("int1e_r")
    np.testing.assert_allclose(r_ours_shift, r_ref_shift, rtol=0.0, atol=1e-12)


@pytest.mark.reference
@pytest.mark.parametrize(
    ("atoms", "basis_name", "aux_name"),
    [
        (_H2O_ANGSTROM, "def2-svp", "def2-svp-jkfit"),
        (_H2CO_ANGSTROM, "def2-svp", "def2-svp-jkfit"),
    ],
    ids=["H2O-def2-svp", "H2CO-def2-svp"],
)
def test_pyscf_reference_closed_shell_cis_and_adc2_parity(atoms, basis_name, aux_name):
    gto_mod, scf_mod, tdscf_mod, adc_mod = _load_pyscf_modules()
    mol = gto_mod.M(atom=atoms, basis=basis_name, unit="Angstrom", verbose=0)
    mf = scf_mod.RHF(mol).density_fit(auxbasis=aux_name)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 150
    mf.run()
    assert mf.converged

    syms = [mol.atom_symbol(i) for i in range(mol.natm)]
    sys_m = MolecularSystem.from_positions(syms, mol.atom_coords(unit="Bohr"), unit="bohr")
    bas = load_basis(sys_m, basis_name)
    ints = build_ri_integrals(sys_m, bas, aux_basis=aux_name)
    rhf = run_rhf(ints, config=_TIGHT_RHF_CFG)
    assert rhf.converged

    # 1. Singlet and triplet RI-CIS vs PySCF DF-TDA.
    n_roots = 4
    td_s = tdscf_mod.TDA(mf)
    td_s.nstates = n_roots + 2
    td_s.singlet = True
    td_s.conv_tol = 1e-12
    e_ts, _ = td_s.kernel()
    osc_ts = td_s.oscillator_strength()[:n_roots]

    cis_s = run_ri_cis(rhf, ints, n_roots=n_roots, spin_state="singlet", basis=bas, tol=1e-10)
    assert cis_s.converged
    np.testing.assert_allclose(cis_s.excitation_energies, e_ts[:n_roots], rtol=0.0, atol=1e-7)
    assert cis_s.oscillator_strengths is not None
    np.testing.assert_allclose(cis_s.oscillator_strengths, osc_ts, rtol=0.0, atol=1e-6)

    td_t = tdscf_mod.TDA(mf)
    td_t.nstates = n_roots + 2
    td_t.singlet = False
    td_t.conv_tol = 1e-12
    e_tt, _ = td_t.kernel()
    cis_t = run_ri_cis(rhf, ints, n_roots=n_roots, spin_state="triplet", basis=bas, tol=1e-10)
    assert cis_t.converged
    np.testing.assert_allclose(cis_t.excitation_energies, e_tt[:n_roots], rtol=0.0, atol=1e-7)

    # 2. Strict all-electron singlet RI-ADC(2) vs PySCF DF-ADC(2).
    myadc = adc_mod.ADC(mf)
    myadc.method = "adc(2)"
    myadc.method_type = "ee"
    myadc.conv_tol = 1e-12
    myadc.tol_residual = 1e-10
    # Ask PySCF for extra roots so its small initial Davidson guess does not skip an irrep.
    e_adc_ref, _, _, _ = myadc.kernel(nroots=n_roots + 3)

    adc_s = run_ri_adc2(rhf, ints, n_roots=n_roots, spin_state="singlet", basis=bas, tol=1e-8)
    assert adc_s.converged
    np.testing.assert_allclose(adc_s.excitation_energies, e_adc_ref[:n_roots], rtol=0.0, atol=1e-6)

    # 3. Also verify triplet ADC(2) against PySCF DF-UADC(2) on closed-shell H2O.
    if len(syms) == 3:
        umf = scf_mod.UHF(mol).density_fit(auxbasis=aux_name)
        umf.conv_tol = 1e-13
        umf.conv_tol_grad = 1e-10
        umf.max_cycle = 150
        umf.run()
        uadc_ref = adc_mod.UADC(umf)
        uadc_ref.method = "adc(2)"
        uadc_ref.method_type = "ee"
        uadc_ref.conv_tol = 1e-12
        uadc_ref.tol_residual = 1e-10
        e_uadc_all, _, _, _ = uadc_ref.kernel(nroots=8)
        # Remove the singlet roots to isolate the 4 triplet roots.
        trip_ref = []
        for ev in e_uadc_all:
            if not any(abs(ev - es) < 1e-5 for es in e_adc_ref):
                trip_ref.append(ev)
        adc_t = run_ri_adc2(rhf, ints, n_roots=4, spin_state="triplet", basis=bas, tol=1e-8)
        assert adc_t.converged
        np.testing.assert_allclose(adc_t.excitation_energies, trip_ref[:4], rtol=0.0, atol=1e-6)


@pytest.mark.reference
def test_pyscf_reference_frozen_core_adc2_in_point_charges(monkeypatch):
    """Compare singlet ADC(2) with a frozen core and external charges against PySCF.

    PySCF builds its own integrals, orbitals and ADC matrix. It receives only the geometry,
    basis names, charges and number of frozen orbitals.
    """

    gto_mod, scf_mod, _, adc_mod = _load_pyscf_modules()
    qmmm_mod = importlib.import_module("pyscf.qmmm")
    lib_mod = importlib.import_module("pyscf.lib")
    h5py = importlib.import_module("h5py")

    # PySCF 2.15.1 writes SCF checkpoints, ADC integrals and amplitudes to temporary files.
    # Skip the checkpoints and keep the others in memory.
    def in_memory():
        return h5py.File(io.BytesIO(), "w")

    monkeypatch.setattr(scf_mod.hf, "MUTE_CHKFILE", True)
    monkeypatch.setattr(lib_mod, "H5TmpFile", in_memory)
    monkeypatch.setattr(adc_mod.radc_amplitudes, "_create_t2_h5cache", in_memory)

    # The charges break both mirror planes of water and have a nonzero sum.
    field = PointChargeField(
        [[3.1, -1.2, 4.0], [-2.7, 3.3, -1.9], [1.4, 2.2, -4.1]], [0.6, -0.4, 0.25]
    )
    basis_name, aux_name = "sto-3g", "def2-svp-jkfit"
    n_roots, tol = 3, 1e-7
    system = _sys_from_atoms(_H2O_ANGSTROM)
    basis = load_basis(system, basis_name)
    vacuum = build_ri_integrals(system, basis, aux_basis=aux_name, eri_backend="cpu")
    embedded = vacuum.with_point_charges(system, basis, field)
    assert embedded.b_tensor is vacuum.b_tensor

    mol = gto_mod.M(
        atom=list(zip(system.symbols, system.positions_bohr.tolist(), strict=True)),
        basis=basis_name,
        unit="Bohr",
        verbose=0,
    )
    energies = {}
    for name, ints, n_frozen in (
        ("vacuum", vacuum, 1),
        ("embedded", embedded, 1),
        ("embedded, all electrons", embedded, 0),
    ):
        mf = scf_mod.RHF(mol).density_fit(auxbasis=aux_name)
        if ints is embedded:
            mf = qmmm_mod.mm_charge(mf, field.coords_bohr, field.charges, unit="Bohr")
        mf.conv_tol = 1e-13
        mf.conv_tol_grad = 1e-10
        mf.kernel()
        assert mf.converged and mf.chkfile is None
        ref = adc_mod.ADC(mf, frozen=n_frozen or None)
        ref.method_type = "ee"
        ref.kernel_gs()

        # PySCF's Davidson solver only logs unconverged roots and stops above a residual of 1e-10.
        # Diagonalize PySCF's full ADC matrix instead, so that no root is missed or unconverged.
        solver = adc_mod.radc_ee.RADCEE(ref)
        eris = ref.transform_integrals()
        apply, diagonal = solver.gen_matvec(solver.get_imds(eris), eris)
        matrix = np.column_stack([apply(row) for row in np.eye(diagonal.size)])
        spectrum, vectors = np.linalg.eig(matrix)
        lowest = np.argsort(spectrum.real)[: n_roots + 1]
        spectrum, vectors = spectrum[lowest], vectors[:, lowest]
        assert np.max(np.abs(spectrum.imag)) == 0.0 and np.min(np.diff(spectrum.real)) > 1e-3
        np.testing.assert_allclose(matrix @ vectors, vectors * spectrum, rtol=0.0, atol=1e-12)
        e_ref = spectrum.real[:n_roots]

        rhf = run_rhf(ints, config=_TIGHT_RHF_CFG)
        assert rhf.converged
        ours = run_ri_adc2(rhf, ints, n_roots=n_roots, n_frozen=n_frozen, tol=1e-8, backend="cpu")
        assert ours.converged and ours.n_occ_active == ref._nocc == 5 - n_frozen
        # The total energy includes the interaction of the nuclei with the charges.
        assert ours.rhf_energy == pytest.approx(mf.e_tot, rel=0.0, abs=1e-9)
        assert ours.mp2_correlation_energy == pytest.approx(ref.e_corr, rel=0.0, abs=1e-9)
        np.testing.assert_allclose(ours.excitation_energies, e_ref, rtol=0.0, atol=tol)
        # Orbital signs are arbitrary, so compare the size of each normalized singles amplitude.
        x_ours = np.abs(ours.amplitudes.reshape(n_roots, -1))
        x_ref = np.abs(vectors[: x_ours.shape[1], :n_roots].T)
        x_ours /= np.linalg.norm(x_ours, axis=1, keepdims=True)
        x_ref /= np.linalg.norm(x_ref, axis=1, keepdims=True)
        np.testing.assert_allclose(x_ours, x_ref, rtol=0.0, atol=1e-5)
        energies[name] = e_ref

    # Ignoring the charges or the frozen core would exceed the tolerance for every root.
    for other in ("vacuum", "embedded, all electrons"):
        assert np.min(np.abs(energies["embedded"] - energies[other])) > 100 * tol


@pytest.mark.reference
@pytest.mark.parametrize(
    ("atoms", "spin", "basis_name"),
    [
        (_CH2_TRIPLET_ANGSTROM, 2, "def2-svp"),
        (_H2CO_TRIPLET_ANGSTROM, 2, "sto-3g"),
        (_OH_DOUBLET_ANGSTROM, 1, "def2-svp"),
    ],
    ids=["CH2-triplet-def2-svp", "H2CO-T1-sto-3g", "OH-doublet-def2-svp"],
)
def test_pyscf_reference_open_shell_ucis_and_uadc2_parity(atoms, spin, basis_name):
    gto_mod, scf_mod, tdscf_mod, adc_mod = _load_pyscf_modules()
    aux_name = "def2-svp-jkfit"
    mol = gto_mod.M(atom=atoms, basis=basis_name, spin=spin, unit="Angstrom", verbose=0)
    umf = scf_mod.UHF(mol).density_fit(auxbasis=aux_name)
    umf.conv_tol = 1e-13
    umf.conv_tol_grad = 1e-10
    umf.max_cycle = 150
    umf.run()
    assert umf.converged

    syms = [mol.atom_symbol(i) for i in range(mol.natm)]
    sys_m = MolecularSystem.from_positions(
        syms, mol.atom_coords(unit="Bohr"), spin=spin, unit="bohr"
    )
    bas = load_basis(sys_m, basis_name)
    ints = build_ri_integrals(sys_m, bas, aux_basis=aux_name)
    uhf = run_uhf(ints, spin=spin, config=_TIGHT_UHF_CFG)
    assert uhf.converged

    n_roots = 4
    utd = tdscf_mod.TDA(umf)
    utd.nstates = n_roots + 4
    utd.conv_tol = 1e-12
    e_utd, _ = utd.kernel()
    osc_utd = utd.oscillator_strength()[:n_roots]

    ucis = run_ri_ucis(uhf, ints, n_roots=n_roots, basis=bas, tol=1e-10)
    assert ucis.converged
    np.testing.assert_allclose(ucis.excitation_energies, e_utd[:n_roots], rtol=0.0, atol=1e-7)
    assert ucis.oscillator_strengths is not None
    np.testing.assert_allclose(ucis.oscillator_strengths, osc_utd, rtol=0.0, atol=1e-6)

    uadc_ref = adc_mod.UADC(umf)
    uadc_ref.method = "adc(2)"
    uadc_ref.method_type = "ee"
    uadc_ref.conv_tol = 1e-12
    uadc_ref.tol_residual = 1e-10
    e_uadc_ref, _, _, _ = uadc_ref.kernel(nroots=n_roots)

    uadc = run_ri_uadc2(uhf, ints, n_roots=n_roots, basis=bas, tol=1e-8)
    assert uadc.converged
    np.testing.assert_allclose(uadc.excitation_energies, e_uadc_ref[:n_roots], rtol=0.0, atol=1e-6)


@pytest.mark.reference
@pytest.mark.parametrize("spin_state", ["singlet", "triplet"])
def test_pyscf_reference_ri_cis_gradient_fd_parity(spin_state):
    gto_mod, scf_mod, tdscf_mod, _ = _load_pyscf_modules()
    mol0 = gto_mod.M(atom=_H2O_ANGSTROM, basis="def2-svp", unit="Angstrom", verbose=0)
    coords0 = mol0.atom_coords(unit="Bohr")
    syms = [mol0.atom_symbol(i) for i in range(mol0.natm)]
    sys_h2o = MolecularSystem.from_positions(syms, coords0, unit="bohr")

    res = run_ri_cis_gradient(
        sys_h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        state_index=1,
        spin_state=spin_state,
    )
    assert res.cphf_converged

    step = 1e-4
    g_fd = np.zeros_like(coords0)
    for atom_idx in range(len(syms)):
        for axis in range(3):
            energies: list[float] = []
            for sign in (-1.0, 1.0):
                coords = coords0.copy()
                coords[atom_idx, axis] += sign * step
                mol = gto_mod.M(
                    atom=[(syms[i], tuple(coords[i])) for i in range(len(syms))],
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
                td = tdscf_mod.TDA(mf)
                td.nstates = 4
                td.singlet = spin_state == "singlet"
                td.conv_tol = 1e-12
                e_exc, _ = td.kernel()
                energies.append(float(mf.e_tot + e_exc[0]))
            g_fd[atom_idx, axis] = (energies[1] - energies[0]) / (2.0 * step)

    np.testing.assert_allclose(res.gradient, g_fd, rtol=0.0, atol=1e-7)


def test_folded_adc2_triplet_d2_min_early_exit_and_validation_guards():
    import warnings
    from dataclasses import replace

    # 1. Minimal-basis H2/STO-3G triplet has zero doubles poles (no false singlet clamp).
    h2_eq = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=np.float64),
        unit="bohr",
    )
    adc_h2_t = run_ri_adc2(h2_eq, "sto-3g", n_roots=1, spin_state="triplet", tol=1e-9)
    assert adc_h2_t.converged

    # 2. Stretched H2/def2-svp (R = 6.0 Bohr) collapses the HOMO-LUMO gap so upper
    # singlet roots exceed d2_min. Verify early boundary exit and zero RuntimeWarnings.
    h2_stretched = MolecularSystem.from_positions(
        ["H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 6.0]], dtype=np.float64),
        unit="bohr",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        adc_str = run_ri_adc2(
            h2_stretched,
            "def2-svp",
            n_roots=5,
            spin_state="singlet",
            max_iter=40,
            tol=1e-7,
        )
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert not adc_str.converged
    # Early boundary probe avoids burning all 40 iterations per root above d2_min.
    assert adc_str.iterations < 25

    # 3. Davidson tight max_subspace enforces strict subspace cap during thick restart.
    rng = np.random.default_rng(77)
    n_dim = 80
    diag = np.linspace(1.0, 40.0, n_dim, dtype=np.float64)
    perturb = 0.05 * rng.standard_normal((n_dim, n_dim))
    mat = np.diag(diag) + 0.5 * (perturb + perturb.T)
    evals_ref, _ = np.linalg.eigh(mat)
    evals_dav, evecs_dav, conv, _ = davidson_eigensolver(
        lambda v: mat @ v,
        np.diag(mat),
        n_roots=3,
        max_subspace=5,
        tol=1e-7,
        max_iter=200,
    )
    assert conv
    np.testing.assert_allclose(evals_dav, evals_ref[:3], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(evecs_dav.T @ evecs_dav, np.eye(3), rtol=0.0, atol=1e-11)

    # 4. run_ri_cis_d and run_ri_cis_gradient reject mismatched or unconverged CISResult.
    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    bas = load_basis(h2o, "sto-3g")
    ints = build_ri_integrals(h2o, bas)
    rhf = run_rhf(ints, config=_TIGHT_RHF_CFG)
    cis = run_ri_cis(rhf, ints, n_roots=2, spin_state="singlet", tol=1e-10)

    cis_unconv = replace(cis, converged=False)
    with pytest.raises(ValueError, match="converged CISResult"):
        run_ri_cis_d(rhf, ints, n_roots=1, cis_result=cis_unconv)
    with pytest.raises(ValueError, match="converged CISResult"):
        run_ri_cis_gradient(
            h2o, bas, rhf_result=rhf, integrals=ints, state_index=1, cis_result=cis_unconv
        )

    cis_wrong_e = replace(cis, ground_energy=cis.ground_energy + 1e-3)
    with pytest.raises(ValueError, match="ground_energy"):
        run_ri_cis_d(rhf, ints, n_roots=1, cis_result=cis_wrong_e)
    with pytest.raises(ValueError, match="ground_energy"):
        run_ri_cis_gradient(
            h2o, bas, rhf_result=rhf, integrals=ints, state_index=1, cis_result=cis_wrong_e
        )

    # 5. Native PointChargeField integration across RI-CIS, ADC(2), CIS grad, and CISForceTerm.
    from mlx_atomistic.qc import PointChargeField

    pc_field = PointChargeField(
        coords_bohr=np.array([[3.4, 1.1, -1.2], [-2.7, -1.6, 2.3]], dtype=np.float64),
        charges=np.array([-0.834, 0.417], dtype=np.float64),
        include_nuc_mm=True,
    )
    cis_pc = run_ri_cis(h2o, "sto-3g", n_roots=2, point_charges=pc_field, tol=1e-10)
    adc_pc = run_ri_adc2(h2o, "sto-3g", n_roots=1, point_charges=pc_field, tol=1e-7)
    grad_pc = run_ri_cis_gradient(
        h2o, "sto-3g", state_index=1, spin_state="singlet", point_charges=pc_field
    )
    assert cis_pc.converged and adc_pc.converged and grad_pc.cphf_converged
    assert grad_pc.mm_gradient is not None and grad_pc.mm_forces is not None
    # Passing unembedded integrals alongside point_charges must fail closed.
    with pytest.raises(ValueError, match="point_charges"):
        run_ri_cis_gradient(
            h2o,
            bas,
            integrals=ints,
            state_index=1,
            point_charges=pc_field,
        )
    # Matching embedded integrals with PointChargeField must agree to machine precision.
    ints_pc = build_ri_integrals(h2o, bas, point_charges=pc_field)
    assert ints_pc.point_charges == pc_field
    grad_pc_pre = run_ri_cis_gradient(
        h2o,
        bas,
        integrals=ints_pc,
        state_index=1,
        spin_state="singlet",
        point_charges=pc_field,
    )
    np.testing.assert_allclose(grad_pc_pre.gradient, grad_pc.gradient, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(grad_pc_pre.mm_gradient, grad_pc.mm_gradient, rtol=0.0, atol=1e-12)

    term_pc = CISForceTerm(
        h2o.symbols,
        "sto-3g",
        state_index=1,
        point_charges=pc_field,
        unit="bohr",
        energy_unit="hartree",
    )
    assert term_pc.point_charges == pc_field
    e_term, f_term = term_pc.energy_forces(h2o.positions_bohr)
    assert float(e_term) == pytest.approx(grad_pc.total_energy, rel=0.0, abs=1e-10)
    np.testing.assert_allclose(np.asarray(f_term), grad_pc.forces, rtol=0.0, atol=1e-10)


def test_ri_cis_gradient_fails_closed_on_degenerate_tetrahedral_ch4():
    # Exact Td methane has triply degenerate S1 = S2 = S3 and T1 = T2 = T3 states.
    d_ch = 1.185
    ch4_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [d_ch, d_ch, d_ch],
            [d_ch, -d_ch, -d_ch],
            [-d_ch, d_ch, -d_ch],
            [-d_ch, -d_ch, d_ch],
        ],
        dtype=np.float64,
    )
    ch4 = MolecularSystem.from_positions(["C", "H", "H", "H", "H"], ch4_coords, unit="bohr")

    # In Td CH4/STO-3G, S1 = S2 = S3 (1T2) and T2 = T3 = T4 (3T2) are triply degenerate,
    # whereas T1 (3A1) is non-degenerate.
    with pytest.raises(ValueError, match="degenerate"):
        run_ri_cis_gradient(ch4, "sto-3g", state_index=1, spin_state="singlet")
    with pytest.raises(ValueError, match="degenerate"):
        run_ri_cis_gradient(ch4, "sto-3g", state_index=1, n_roots=1, spin_state="singlet")
    with pytest.raises(ValueError, match="degenerate"):
        run_ri_cis_gradient(ch4, "sto-3g", state_index=2, spin_state="singlet")
    with pytest.raises(ValueError, match="degenerate"):
        run_ri_cis_gradient(ch4, "sto-3g", state_index=2, n_roots=2, spin_state="triplet")
    # Precomputed cis_result with only 1 root must fail closed (cannot bypass upper-neighbor check).
    bas_ch4 = load_basis(ch4, "sto-3g")
    ints_ch4 = build_ri_integrals(ch4, bas_ch4)
    rhf_ch4 = run_rhf(ints_ch4, config=_TIGHT_RHF_CFG)
    cis1_ch4 = run_ri_cis(rhf_ch4, ints_ch4, n_roots=1, spin_state="singlet", tol=1e-10)
    with pytest.raises(ValueError, match="non-degeneracy"):
        run_ri_cis_gradient(
            ch4,
            bas_ch4,
            state_index=1,
            rhf_result=rhf_ch4,
            cis_result=cis1_ch4,
            integrals=ints_ch4,
        )
    res_t1 = run_ri_cis_gradient(ch4, "sto-3g", state_index=1, spin_state="triplet")
    assert res_t1.cphf_converged

    # CISForceTerm inherits the exact degeneracy guard.
    term = CISForceTerm(ch4.symbols, "sto-3g", state_index=1, unit="bohr", energy_unit="hartree")
    with pytest.raises(ValueError, match="degenerate"):
        term.energy_forces(ch4.positions_bohr)

    # Breaking Td symmetry lifts S1 degeneracy and restores exact analytic gradients.
    distorted = ch4_coords.copy()
    distorted[1, 0] += 0.25
    ch4_dist = MolecularSystem.from_positions(["C", "H", "H", "H", "H"], distorted, unit="bohr")
    res = run_ri_cis_gradient(ch4_dist, "sto-3g", state_index=1, spin_state="singlet")
    assert res.cphf_converged
    g_fd = _central_fd_cis_qm_gradient(ch4_dist, "sto-3g", state_index=1, spin_state="singlet")
    np.testing.assert_allclose(res.gradient, g_fd, rtol=0.0, atol=1e-7)


def test_ri_cis_gradient_verifies_supplied_results() -> None:
    """Verify supplied RHF and CIS results must be accurate for the current inputs."""

    from dataclasses import replace

    h2o = _sys_from_atoms(_H2O_ANGSTROM)
    bas = load_basis(h2o, "sto-3g")
    ints = build_ri_integrals(h2o, bas)
    rhf = run_rhf(ints)
    cis = run_ri_cis(rhf, ints, n_roots=4, basis=bas)

    def gradient(rhf_result=rhf, cis_result=cis, state_index=2, **options):
        return run_ri_cis_gradient(
            h2o,
            bas,
            rhf_result=rhf_result,
            cis_result=cis_result,
            integrals=ints,
            state_index=state_index,
            backend="cpu",
            **options,
        )

    # Default solver thresholds pass and agree with a fresh calculation.
    fresh = run_ri_cis_gradient(h2o, bas, integrals=ints, state_index=2, backend="cpu")
    accepted = gradient()
    np.testing.assert_allclose(accepted.gradient, fresh.gradient, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(
        accepted.transition_dipole, cis.transition_dipoles[1], rtol=0.0, atol=1e-12
    )
    # Edited dipoles in a supplied result are not passed on.
    edited = gradient(
        cis_result=replace(
            cis,
            transition_dipoles=5.0 * cis.transition_dipoles,
            oscillator_strengths=25.0 * cis.oscillator_strengths,
        )
    )
    np.testing.assert_array_equal(edited.transition_dipole, accepted.transition_dipole)
    assert edited.oscillator_strength == accepted.oscillator_strength

    amps = cis.amplitudes
    mixed = np.array(amps)
    cos, sin = np.cos(0.01), np.sin(0.01)
    mixed[1], mixed[2] = cos * amps[1] + sin * amps[2], cos * amps[2] - sin * amps[1]
    without_lowest = replace(
        cis,
        **{
            name: getattr(cis, name)[1:]
            for name in (
                "excitation_energies",
                "excitation_energies_ev",
                "wavelengths_nm",
                "amplitudes",
                "transition_dipoles",
                "oscillator_strengths",
                "excited_total_energies",
            )
        },
    )
    for bad_cis, pattern in (
        (replace(cis, amplitudes=2.0 * amps), "orthonormal"),
        (replace(cis, amplitudes=0.0 * amps), "orthonormal"),
        (replace(cis, amplitudes=mixed), "not an accurate eigenpair"),
        (
            replace(cis, excitation_energies=cis.excitation_energies + 1e-3),
            "not an accurate eigenpair",
        ),
        (without_lowest, "missing a root below"),
    ):
        with pytest.raises(ValueError, match=pattern):
            gradient(cis_result=bad_cis)

    # A degenerate pair is reported as such, not as an inaccurate root.
    hf = MolecularSystem.from_positions(("H", "F"), [[0, 0, 0], [0, 0, 1.75]], unit="bohr")
    hf_rhf = run_rhf(build_ri_integrals(hf, "sto-3g"))
    hf_cis = run_ri_cis(hf_rhf, build_ri_integrals(hf, "sto-3g"), n_roots=4)
    with pytest.raises(ValueError, match="state 1 is degenerate with state 2"):
        run_ri_cis_gradient(hf, "sto-3g", rhf_result=hf_rhf, cis_result=hf_cis, backend="cpu")

    shifted = rhf.orbital_energies + 1e-3 * np.arange(rhf.n_mo)
    with pytest.raises(ValueError, match="max Fock residual"):
        gradient(rhf_result=replace(rhf, orbital_energies=shifted))
    with pytest.raises(ValueError, match="non-degeneracy cannot be verified"):
        gradient(state_index=1, reference_amplitudes=amps[3])
    with pytest.raises(ValueError, match="reference_amplitudes must be a converged CISResult"):
        gradient(reference_amplitudes=replace(cis, converged=False))
    for bad_reference, pattern in (
        (replace(cis, ground_energy=cis.ground_energy + 1e-3), "ground_energy"),
        (replace(cis, converged=False), "converged CISResult"),
    ):
        with pytest.raises(ValueError, match=f"initial_reference_amplitudes.*{pattern}"):
            CISForceTerm(
                h2o.symbols,
                "sto-3g",
                unit="bohr",
                track_state=True,
                initial_reference_amplitudes=bad_reference,
                initial_reference_rhf=rhf,
                initial_reference_positions=h2o.positions_bohr,
            )


def _lithium_states():
    """Return the default UHF state of Li, which is a 2p saddle here, and the 2s state."""

    lithium = MolecularSystem.from_positions(["Li"], [[0.0, 0.0, 0.0]], spin=1)
    integrals = build_ri_integrals(lithium, "def2-svp", eri_backend="cpu")
    rohf = run_rohf(integrals, spin=1)
    start = tuple(
        rohf.mo_coefficients[:, :n] @ rohf.mo_coefficients[:, :n].T
        for n in (rohf.n_alpha, rohf.n_beta)
    )
    config = UHFConfig(backend="cpu")
    saddle = run_uhf(integrals, spin=1, config=config)
    return integrals, saddle, run_uhf(integrals, spin=1, config=config, initial_density=start)


def test_ucis_refuses_a_state_below_the_uhf_reference() -> None:
    """The default refuses a saddle point. On request the negative root keeps its sign."""

    integrals, saddle, ground = _lithium_states()
    assert saddle.converged and ground.converged
    assert ground.total_energy < saddle.total_energy - 0.05

    with pytest.raises(ValueError, match="at or below the UHF reference") as caught:
        run_ri_ucis(saddle, integrals, n_roots=3, backend="cpu")
    message = str(caught.value)
    for hint in (
        "-0.0833024",
        "intentionally excited",
        "analyze_uhf_stability",
        "mix_homo_lumo",
        "ROHF",
        "allow_unstable_reference=True",
    ):
        assert hint in message

    result = run_ri_ucis(
        saddle, integrals, n_roots=3, backend="cpu", allow_unstable_reference=True
    )
    assert result.converged
    assert result.reference_stable_in_subspace is False
    assert result.excitation_energies[0] == pytest.approx(-0.0833024, abs=1e-6)
    # Turning the open p shell costs nothing. These roots are zero within rounding.
    np.testing.assert_allclose(result.excitation_energies[1:], 0.0, atol=1e-10)
    assert result.excited_total_energies[0] < saddle.total_energy

    positive = run_ri_ucis(ground, integrals, n_roots=3, backend="cpu")
    assert positive.reference_stable_in_subspace is True
    assert positive.excitation_energies[0] > 0.05


@pytest.mark.parametrize(
    ("root", "converged", "backend", "stable"),
    [
        (-0.05, True, "cpu", False),
        (-1e-12, True, "cpu", False),
        (0.0, True, "cpu", False),
        (1e-12, True, "cpu", False),  # The sign of a zero root is only rounding.
        (2e-6, True, "cpu", True),
        (-0.05, False, "cpu", False),  # A Ritz value is an upper bound of the lowest root.
        (-0.05, True, "metal", False),
    ],
)
def test_ucis_refusal_does_not_depend_on_the_sign_of_a_zero_root(
    monkeypatch: pytest.MonkeyPatch, root: float, converged: bool, backend: str, stable: bool
) -> None:
    """Zero roots, unconverged negative roots and the Metal path are all refused."""

    excited = importlib.import_module("mlx_atomistic.qc.excited")
    integrals, _, ground = _lithium_states()
    solve = excited._solve_open_shell_ucis_from_blocks

    def solved(*args, **kwargs):
        evals, amps_a, amps_b, _, iterations = solve(*args, **(kwargs | {"backend": "cpu"}))
        evals[0] = root
        return evals, amps_a, amps_b, converged, iterations

    blocks = excited._open_shell_cis_blocks
    monkeypatch.setattr(excited, "_solve_open_shell_ucis_from_blocks", solved)
    monkeypatch.setattr(excited, "resolve_excited_backend", lambda *args, **kwargs: backend)
    monkeypatch.setattr(
        excited, "_open_shell_cis_blocks", lambda *args, **kwargs: blocks(*args, backend="cpu")
    )
    result = run_ri_ucis(ground, integrals, n_roots=1, allow_unstable_reference=True)
    assert result.excitation_energies[0] == root
    assert result.converged is converged
    assert result.reference_stable_in_subspace is stable
    if stable:
        assert run_ri_ucis(ground, integrals, n_roots=1).excitation_energies[0] == root
    else:
        with pytest.raises(ValueError, match="at or below the UHF reference"):
            run_ri_ucis(ground, integrals, n_roots=1)


@pytest.mark.gpu
def test_ri_cis_gradient_accepts_metal_solver_result() -> None:
    """Verify a CIS result from the Metal FP32 solver passes the supplied-result checks."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    ch2o = MolecularSystem.from_positions(
        ("C", "O", "H", "H"),
        [[0.02, -0.01, 0.0], [0.03, 0.04, 2.28], [0.05, 1.77, -1.10], [-0.04, -1.80, -1.06]],
        unit="bohr",
    )
    bas = load_basis(ch2o, "def2-svp")
    ints = build_ri_integrals(ch2o, bas)
    rhf = run_rhf(ints)
    for spin_state in ("singlet", "triplet"):
        cis = run_ri_cis(rhf, ints, n_roots=4, spin_state=spin_state, basis=bas, backend="metal")
        for state_index in (1, 3):
            options = {
                "spin_state": spin_state,
                "state_index": state_index,
                "integrals": ints,
                "rhf_result": rhf,
                "backend": "cpu",
            }
            supplied = run_ri_cis_gradient(ch2o, bas, cis_result=cis, **options)
            fresh = run_ri_cis_gradient(ch2o, bas, **options)
            np.testing.assert_allclose(supplied.gradient, fresh.gradient, rtol=0.0, atol=5e-5)
