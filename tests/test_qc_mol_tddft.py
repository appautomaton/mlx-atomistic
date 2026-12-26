"""Deterministic tests for molecular RI-TDA, RI-TDDFT, RI-UTDA, and RI-SF-TDA."""

from __future__ import annotations

import math
import warnings
from contextlib import nullcontext
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc.mol_tddft as mol_tddft
import mlx_atomistic.qc.mol_xc as mol_xc
from mlx_atomistic.qc.basis import default_aux_basis, load_basis
from mlx_atomistic.qc.excited import run_ri_cis, run_ri_ucis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import (
    build_molecular_grid,
    prepare_grid_ao_cache,
)
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    UKSConfig,
    build_ri_b_lr_tensor,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_tddft import (
    SFTDAResult,
    _solve_casida_rpa,
    build_fxc_contraction_rks,
    build_fxc_contraction_sf,
    build_fxc_contraction_uks,
    resolve_tddft_backend,
    run_ri_sftda,
    run_ri_tda,
    run_ri_tddft,
    run_ri_utda,
)
from mlx_atomistic.qc.mol_xc import (
    FunctionalSpec,
    build_vxc_matrix,
    build_vxc_matrix_uks,
    resolve_functional,
)
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf
from mlx_atomistic.qc.state_tracking import match_excited_states
from mlx_atomistic.qc.uhf import UHFConfig, run_uhf

ALL_DFT_FUNCTIONALS = ("lda", "pbe", "blyp", "pbe0", "b3lyp", "cam-b3lyp")


def _h2o_molecule() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["O", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.430428, 1.107157],
            [0.0, -1.430428, 1.107157],
        ],
        unit="bohr",
    )


def _h2_eq_molecule() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
        unit="bohr",
    )


def _h2_stretched_molecule(*, spin: int = 0) -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]],
        spin=spin,
        unit="angstrom",
    )


def _o2_triplet_molecule() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["O", "O"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.21]],
        spin=2,
        unit="angstrom",
    )


def _ch3_radical_molecule() -> MolecularSystem:
    r_ch = 1.079
    return MolecularSystem.from_positions(
        ["C", "H", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [r_ch, 0.0, 0.0],
            [-0.5 * r_ch, 0.5 * math.sqrt(3.0) * r_ch, 0.0],
            [-0.5 * r_ch, -0.5 * math.sqrt(3.0) * r_ch, 0.0],
        ],
        spin=1,
        unit="angstrom",
    )


@pytest.fixture(scope="module")
def h2o_sto3g_bundle():
    mol = _h2o_molecule()
    basis = load_basis(mol, "sto-3g")
    aux = load_basis(mol, default_aux_basis("sto-3g", role="jkfit"))
    ints = build_ri_integrals(mol, basis, aux_basis=aux)
    b_lr = build_ri_b_lr_tensor(basis, aux, 0.33)
    grid = build_molecular_grid(mol, level="coarse", n_radial=12, angular_degree=7)
    cache = prepare_grid_ao_cache(basis, grid, deriv=1)
    return mol, basis, aux, ints, b_lr, grid, cache


@pytest.fixture(scope="module")
def h2o_svp_cam_bundle():
    mol = _h2o_molecule()
    basis = load_basis(mol, "def2-svp")
    aux = load_basis(mol, default_aux_basis("def2-svp", role="jkfit"))
    ints = build_ri_integrals(mol, basis, aux_basis=aux)
    b_lr = build_ri_b_lr_tensor(basis, aux, 0.33)
    grid = build_molecular_grid(mol, level="coarse", n_radial=12, angular_degree=7)
    cache = prepare_grid_ao_cache(basis, grid, deriv=1)
    rks_cam = run_rks(
        ints,
        basis,
        grid,
        functional="cam-b3lyp",
        b_tensor_lr=b_lr,
        config=RKSConfig(backend="cpu"),
    )
    assert rks_cam.converged
    return mol, basis, aux, ints, b_lr, grid, cache, rks_cam


def _dense_rks_ab_matrices(
    rks_res,
    ints,
    basis,
    grid,
    cache,
    spec,
    *,
    spin_state: str,
    b_lr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble explicit dense Casida A and B matrices for small-molecule verification."""

    n_occ = rks_res.n_occ
    n_mo = rks_res.n_mo
    c_o = rks_res.mo_coefficients[:, :n_occ]
    c_v = rks_res.mo_coefficients[:, n_occ:n_mo]
    e_o = rks_res.orbital_energies[:n_occ]
    e_v = rks_res.orbital_energies[n_occ:n_mo]
    no, nv = c_o.shape[1], c_v.shape[1]
    n_dim = no * nv

    b_oo = np.einsum("ui,puv,vj->pij", c_o, ints.b_tensor, c_o)
    b_ov = np.einsum("ui,puv,va->pia", c_o, ints.b_tensor, c_v)
    b_vv = np.einsum("ua,puv,vb->pab", c_v, ints.b_tensor, c_v)

    j_mat = np.einsum("pia,pjb->iajb", b_ov, b_ov).reshape(n_dim, n_dim)
    k1_mat = np.einsum("pij,pab->iajb", b_oo, b_vv).reshape(n_dim, n_dim)
    k2_mat = np.einsum("pib,pja->iajb", b_ov, b_ov).reshape(n_dim, n_dim)

    a_mat = np.diag((e_v[None, :] - e_o[:, None]).ravel())
    b_mat = np.zeros((n_dim, n_dim), dtype=np.float64)
    if spin_state == "singlet":
        a_mat += 2.0 * j_mat
        b_mat += 2.0 * j_mat
    if spec.hf_exchange_alpha != 0.0:
        a_mat -= spec.hf_exchange_alpha * k1_mat
        b_mat -= spec.hf_exchange_alpha * k2_mat
    if spec.lr_exchange_beta != 0.0 and b_lr is not None and b_lr.shape[0] > 0:
        b_lr_oo = np.einsum("ui,puv,vj->pij", c_o, b_lr, c_o)
        b_lr_ov = np.einsum("ui,puv,va->pia", c_o, b_lr, c_v)
        b_lr_vv = np.einsum("ua,puv,vb->pab", c_v, b_lr, c_v)
        a_mat -= spec.lr_exchange_beta * np.einsum("pij,pab->iajb", b_lr_oo, b_lr_vv).reshape(
            n_dim, n_dim
        )
        b_mat -= spec.lr_exchange_beta * np.einsum("pib,pja->iajb", b_lr_ov, b_lr_ov).reshape(
            n_dim, n_dim
        )

    if spec.has_dft_xc:
        fxc_mat = np.empty((n_dim, n_dim), dtype=np.float64)
        for col in range(n_dim):
            x_mo = np.zeros((no, nv), dtype=np.float64)
            x_mo.ravel()[col] = 1.0
            t_ao = c_o @ x_mo @ c_v.T
            f_ao = build_fxc_contraction_rks(
                basis,
                grid,
                rks_res.density_matrix,
                t_ao + t_ao.T,
                spec,
                spin_state=spin_state,
                ao_cache=cache,
            )
            fxc_mat[:, col] = (c_o.T @ f_ao @ c_v).ravel()
        a_mat += fxc_mat
        b_mat += fxc_mat

    return 0.5 * (a_mat + a_mat.T), 0.5 * (b_mat + b_mat.T)


@pytest.mark.parametrize("functional", ALL_DFT_FUNCTIONALS)
def test_fxc_contraction_matches_vxc_finite_differences_all_functionals(
    functional: str,
    h2o_sto3g_bundle,
) -> None:
    """Verify singlet, triplet, open-shell, and spin-flip f_xc match V_xc FD (< 1e-8 Ha)."""

    _, basis, _, ints, b_lr, grid, cache = h2o_sto3g_bundle
    spec = resolve_functional(functional)
    rks = run_rks(
        ints,
        basis,
        grid,
        functional=spec,
        b_tensor_lr=b_lr if spec.lr_exchange_beta != 0.0 else None,
        config=RKSConfig(backend="cpu"),
    )
    assert rks.converged

    n_occ = rks.n_occ
    c_o = rks.mo_coefficients[:, :n_occ]
    c_v = rks.mo_coefficients[:, n_occ : rks.n_mo]
    rng = np.random.default_rng(1234)
    x1_mo = rng.standard_normal((n_occ, rks.n_mo - n_occ))
    x2_mo = rng.standard_normal((n_occ, rks.n_mo - n_occ))
    t1 = c_o @ x1_mo @ c_v.T
    t2 = c_o @ x2_mo @ c_v.T
    p1 = t1 + t1.T
    p2 = t2 + t2.T

    d0 = rks.density_matrix
    step = 1e-6

    # Closed-shell singlet: d V_xc(D_0 + t * P_1) / dt
    _, vp_s, _ = build_vxc_matrix(basis, grid, d0 + step * p1, spec, ao_cache=cache)
    _, vm_s, _ = build_vxc_matrix(basis, grid, d0 - step * p1, spec, ao_cache=cache)
    fd_singlet = (vp_s - vm_s) / (2.0 * step)
    ana_singlet = build_fxc_contraction_rks(
        basis, grid, d0, p1, spec, spin_state="singlet", ao_cache=cache
    )
    assert float(np.max(np.abs(ana_singlet - fd_singlet))) < 1e-8

    # Directional linearity and bilinear symmetry <P_2 | f_xc[P_1]> == <P_1 | f_xc[P_2]>
    ana_singlet_2 = build_fxc_contraction_rks(
        basis, grid, d0, p2, spec, spin_state="singlet", ao_cache=cache
    )
    ana_singlet_scaled = build_fxc_contraction_rks(
        basis, grid, d0, 3.5 * p1, spec, spin_state="singlet", ao_cache=cache
    )
    assert float(np.max(np.abs(ana_singlet_scaled - 3.5 * ana_singlet))) < 1e-13
    assert abs(float(np.sum(p2 * ana_singlet)) - float(np.sum(p1 * ana_singlet_2))) < 1e-13

    # Closed-shell triplet: d V_xc_alpha(D_0/2 + t * P_1/2, D_0/2 - t * P_1/2) / dt
    pa0 = 0.5 * d0
    _, vp_t, _, _ = build_vxc_matrix_uks(
        basis, grid, pa0 + 0.5 * step * p1, pa0 - 0.5 * step * p1, spec, ao_cache=cache
    )
    _, vm_t, _, _ = build_vxc_matrix_uks(
        basis, grid, pa0 - 0.5 * step * p1, pa0 + 0.5 * step * p1, spec, ao_cache=cache
    )
    fd_triplet = (vp_t - vm_t) / (2.0 * step)
    ana_triplet = build_fxc_contraction_rks(
        basis, grid, d0, p1, spec, spin_state="triplet", ao_cache=cache
    )
    assert float(np.max(np.abs(ana_triplet - fd_triplet))) < 1e-8

    # Spin-flip unpolarized limit matches triplet kernel identically
    ana_sf_unpol = build_fxc_contraction_sf(
        basis, grid, pa0, pa0, 0.5 * p1, spec, ao_cache=cache
    )
    assert float(np.max(np.abs(ana_sf_unpol - ana_triplet))) < 1e-12

    # Open-shell spin-polarized UKS f_xc check
    n_ao = basis.n_ao
    raw_a = rng.standard_normal((n_ao, n_ao))
    raw_b = rng.standard_normal((n_ao, n_ao))
    pa_pol = 0.57 * d0 + 0.03 * (raw_a @ raw_a.T) + 0.02 * np.eye(n_ao)
    pb_pol = 0.43 * d0 + 0.02 * (raw_b @ raw_b.T) + 0.02 * np.eye(n_ao)
    _, vap, vbp, _ = build_vxc_matrix_uks(
        basis, grid, pa_pol + step * p1, pb_pol + step * p2, spec, ao_cache=cache
    )
    _, vam, vbm, _ = build_vxc_matrix_uks(
        basis, grid, pa_pol - step * p1, pb_pol - step * p2, spec, ao_cache=cache
    )
    fd_ua = (vap - vam) / (2.0 * step)
    fd_ub = (vbp - vbm) / (2.0 * step)
    ana_ua, ana_ub = build_fxc_contraction_uks(
        basis, grid, pa_pol, pb_pol, p1, p2, spec, ao_cache=cache
    )
    assert float(np.max(np.abs(ana_ua - fd_ua))) < 1e-8
    assert float(np.max(np.abs(ana_ub - fd_ub))) < 1e-8


def test_hf_limit_parity_with_ri_cis_and_ri_ucis(h2o_sto3g_bundle) -> None:
    """Verify functional='hf' reproduces RI-CIS (< 1e-10 Ha) and RI-UCIS (< 1e-9 Ha)."""

    mol, basis_sto, _, ints_sto, _, grid_sto, _ = h2o_sto3g_bundle
    for basis_obj, ints_obj, grid_obj in (
        (basis_sto, ints_sto, grid_sto),
        (
            load_basis(mol, "def2-svp"),
            build_ri_integrals(mol, load_basis(mol, "def2-svp")),
            grid_sto,
        ),
    ):
        rhf = run_rhf(
            ints_obj,
            config=RHFConfig(
                backend="cpu",
                max_iterations=150,
                energy_tol=1e-12,
                density_tol=1e-10,
                grad_tol=1e-10,
            ),
        )
        rks_hf = run_rks(
            ints_obj,
            basis_obj,
            grid_obj,
            functional="hf",
            config=RKSConfig(
                backend="cpu",
                max_iterations=150,
                energy_tol=1e-12,
                density_tol=1e-10,
                grad_tol=1e-10,
            ),
        )
        assert rhf.converged and rks_hf.converged

        for spin_state in ("singlet", "triplet"):
            cis = run_ri_cis(
                rhf,
                ints_obj,
                basis=basis_obj,
                n_roots=4,
                spin_state=spin_state,
                tol=1e-11,
                backend="cpu",
            )
            tda = run_ri_tda(
                rks_hf,
                ints_obj,
                system=mol,
                basis=basis_obj,
                grid=grid_obj,
                n_roots=4,
                spin_state=spin_state,
                tol=1e-11,
                backend="cpu",
                grid_backend="cpu",
            )
            assert cis.converged and tda.converged
            assert float(np.max(np.abs(tda.excitation_energies - cis.excitation_energies))) < 1e-10
            assert cis.oscillator_strengths is not None and tda.oscillator_strengths is not None
            assert (
                float(np.max(np.abs(tda.oscillator_strengths - cis.oscillator_strengths))) < 1e-9
            )

    # Frozen-core HF limit check on H2O (STO-3G, n_frozen=1)
    rhf_sto = run_rhf(
        ints_sto,
        config=RHFConfig(
            backend="cpu",
            max_iterations=150,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
        ),
    )
    rks_sto = run_rks(
        ints_sto,
        basis_sto,
        grid_sto,
        functional="hf",
        config=RKSConfig(
            backend="cpu",
            max_iterations=150,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
        ),
    )
    cis_fc = run_ri_cis(rhf_sto, ints_sto, basis=basis_sto, n_roots=3, n_frozen=1, tol=1e-11)
    tda_fc = run_ri_tda(
        rks_sto,
        ints_sto,
        system=mol,
        basis=basis_sto,
        grid=grid_sto,
        n_roots=3,
        n_frozen=1,
        tol=1e-11,
    )
    assert tda_fc.n_frozen == 1 and tda_fc.n_occ_active == 4
    assert float(np.max(np.abs(tda_fc.excitation_energies - cis_fc.excitation_energies))) < 1e-10

    # Open-shell HF limit: RI-UTDA vs RI-UCIS on triplet O2 (STO-3G)
    o2 = _o2_triplet_molecule()
    o2_basis = load_basis(o2, "sto-3g")
    o2_ints = build_ri_integrals(o2, o2_basis)
    o2_grid = build_molecular_grid(o2, level="coarse", n_radial=12, angular_degree=7)
    uhf = run_uhf(
        o2_ints,
        spin=2,
        config=UHFConfig(
            backend="cpu",
            max_iterations=150,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
        ),
    )
    uks_hf = run_uks(
        o2_ints,
        o2_basis,
        o2_grid,
        spin=2,
        functional="hf",
        config=UKSConfig(
            backend="cpu",
            max_iterations=150,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
        ),
    )
    assert uhf.converged and uks_hf.converged
    ucis = run_ri_ucis(uhf, o2_ints, basis=o2_basis, n_roots=4, tol=1e-10, backend="cpu")
    utda = run_ri_utda(
        uks_hf,
        o2_ints,
        system=o2,
        basis=o2_basis,
        grid=o2_grid,
        n_roots=4,
        tol=1e-10,
        backend="cpu",
    )
    assert ucis.converged and utda.converged
    assert float(np.max(np.abs(utda.excitation_energies - ucis.excitation_energies))) < 1e-9
    assert float(np.max(np.abs(utda.excited_s_squared - ucis.excited_s_squared))) < 1e-8
    assert ucis.oscillator_strengths is not None and utda.oscillator_strengths is not None
    assert float(np.max(np.abs(utda.oscillator_strengths - ucis.oscillator_strengths))) < 1e-8


@pytest.mark.parametrize("functional", ("pbe", "b3lyp", "cam-b3lyp"))
def test_tda_and_casida_tddft_dense_parity_and_state_tracking(
    functional: str,
    h2o_sto3g_bundle,
) -> None:
    """Verify TDA, Casida RPA, biorthogonality, TRK tendency, and state tracking."""

    mol, basis, aux, ints, b_lr, grid, cache = h2o_sto3g_bundle
    spec = resolve_functional(functional)
    rks = run_rks(
        ints,
        basis,
        grid,
        functional=spec,
        b_tensor_lr=b_lr if spec.lr_exchange_beta != 0.0 else None,
        config=RKSConfig(backend="cpu"),
    )
    assert rks.converged

    for spin_state in ("singlet", "triplet"):
        tda = run_ri_tda(
            rks,
            ints,
            system=mol,
            basis=basis,
            b_lr_tensor=b_lr if spec.lr_exchange_beta != 0.0 else None,
            aux_basis=aux,
            grid=grid,
            n_roots=4,
            spin_state=spin_state,
            tol=1e-11,
            ao_cache=cache,
        )
        rpa = run_ri_tddft(
            rks,
            ints,
            system=mol,
            basis=basis,
            b_lr_tensor=b_lr if spec.lr_exchange_beta != 0.0 else None,
            aux_basis=aux,
            grid=grid,
            n_roots=4,
            spin_state=spin_state,
            tol=1e-11,
            ao_cache=cache,
        )
        assert tda.converged and rpa.converged
        assert tda.method == "tda" and rpa.method == "rpa"
        assert tda == tda and rpa == rpa
        assert np.all(tda.y_amplitudes == 0.0)

        a_mat, b_mat = _dense_rks_ab_matrices(
            rks,
            ints,
            basis,
            grid,
            cache,
            spec,
            spin_state=spin_state,
            b_lr=b_lr if spec.lr_exchange_beta != 0.0 else None,
        )
        ev_tda_ref = scipy.linalg.eigvalsh(a_mat)[:4]
        assert float(np.max(np.abs(tda.excitation_energies - ev_tda_ref))) < 1e-10

        m_plus = a_mat + b_mat
        m_minus = a_mat - b_mat
        ev_mm, q_mm = scipy.linalg.eigh(m_minus)
        mm_half = (q_mm * np.sqrt(ev_mm)[None, :]) @ q_mm.T
        ev_w2_ref = scipy.linalg.eigvalsh(mm_half @ m_plus @ mm_half)[:4]
        ev_rpa_ref = np.sqrt(ev_w2_ref)
        assert float(np.max(np.abs(rpa.excitation_energies - ev_rpa_ref))) < 1e-10

        # Verify exact Casida bi-orthogonal normalization X^T X - Y^T Y == I
        x_flat = rpa.x_amplitudes.reshape(4, -1)
        y_flat = rpa.y_amplitudes.reshape(4, -1)
        metric = x_flat @ x_flat.T - y_flat @ y_flat.T
        assert float(np.max(np.abs(metric - np.eye(4)))) < 1e-10

        # Verify state_tracking compatibility via normalized 3D amplitudes
        norms = np.linalg.norm(rpa.amplitudes.reshape(4, -1), axis=1)
        assert np.allclose(norms, 1.0, atol=1e-13)
        track = match_excited_states(
            tda.amplitudes,
            rpa.amplitudes,
            target_energies_ev=rpa.excitation_energies_ev,
        )
        assert track.min_assigned_overlap > 0.9

        if spin_state == "singlet":
            # Full RPA excitation energies lie at or below TDA on singlet valence roots
            assert np.all(rpa.excitation_energies <= tda.excitation_energies + 1e-10)
            assert tda.oscillator_strengths is not None and rpa.oscillator_strengths is not None
            # De-excitation Y reduces oscillator sum toward TRK sum rule
            assert float(np.sum(rpa.oscillator_strengths)) <= (
                float(np.sum(tda.oscillator_strengths)) + 1e-8
            )


def test_iterative_casida_davidson_and_instability_rejection(
    h2o_svp_cam_bundle,
) -> None:
    """Exercise iterative paired-subspace Casida Davidson (n_dim > 64) and instability guard."""

    # H2O / def2-SVP has n_occ=5, n_virt=19, n_dim=95 > _DIRECT_CASIDA_MAX_DIM (64).
    h2o, basis_svp, _, ints_svp, b_lr_svp, grid_svp, cache_svp, rks_cam = h2o_svp_cam_bundle
    tda_cam = run_ri_tda(
        rks_cam,
        ints_svp,
        system=h2o,
        basis=basis_svp,
        b_lr_tensor=b_lr_svp,
        grid=grid_svp,
        n_roots=3,
        spin_state="singlet",
        tol=1e-9,
        ao_cache=cache_svp,
    )
    rpa_cam = run_ri_tddft(
        rks_cam,
        ints_svp,
        system=h2o,
        basis=basis_svp,
        b_lr_tensor=b_lr_svp,
        grid=grid_svp,
        n_roots=3,
        spin_state="singlet",
        tol=1e-9,
        ao_cache=cache_svp,
    )
    assert tda_cam.converged and rpa_cam.converged
    assert rpa_cam.iterations >= 1
    assert np.all(rpa_cam.excitation_energies <= tda_cam.excitation_energies + 1e-9)
    x_f = rpa_cam.x_amplitudes.reshape(3, -1)
    y_f = rpa_cam.y_amplitudes.reshape(3, -1)
    assert float(np.max(np.abs(x_f @ x_f.T - y_f @ y_f.T - np.eye(3)))) < 1e-9

    # Verify iterative Casida eigenvectors satisfy exact (A - B)(X - Y) = omega (X + Y)
    c_o = rks_cam.mo_coefficients[:, : rks_cam.n_occ]
    c_v = rks_cam.mo_coefficients[:, rks_cam.n_occ : rks_cam.n_mo]
    eps_d = (
        rks_cam.orbital_energies[rks_cam.n_occ : rks_cam.n_mo][None, :]
        - rks_cam.orbital_energies[: rks_cam.n_occ, None]
    )
    spec_cam = resolve_functional("cam-b3lyp")
    boo = np.einsum("ui,puv,vj->pij", c_o, ints_svp.b_tensor, c_o)
    bov = np.einsum("ui,puv,va->pia", c_o, ints_svp.b_tensor, c_v)
    bvv = np.einsum("ua,puv,vb->pab", c_v, ints_svp.b_tensor, c_v)
    boo_lr = np.einsum("ui,puv,vj->pij", c_o, b_lr_svp, c_o)
    bov_lr = np.einsum("ui,puv,va->pia", c_o, b_lr_svp, c_v)
    bvv_lr = np.einsum("ua,puv,vb->pab", c_v, b_lr_svp, c_v)
    for k in range(3):
        u_k = rpa_cam.x_amplitudes[k] + rpa_cam.y_amplitudes[k]
        v_k = rpa_cam.x_amplitudes[k] - rpa_cam.y_amplitudes[k]
        k1 = np.einsum("pij,jb,pab->ia", boo, v_k, bvv)
        k2 = np.einsum("pib,jb,pja->ia", bov, v_k, bov)
        k1_lr = np.einsum("pij,jb,pab->ia", boo_lr, v_k, bvv_lr)
        k2_lr = np.einsum("pib,jb,pja->ia", bov_lr, v_k, bov_lr)
        mm_v = (
            eps_d * v_k
            - spec_cam.hf_exchange_alpha * (k1 - k2)
            - spec_cam.lr_exchange_beta * (k1_lr - k2_lr)
        )
        res_m = float(np.linalg.norm(mm_v - rpa_cam.excitation_energies[k] * u_k))
        assert res_m < 1e-8

    # Stretched H2 at R = 2.5 Angstrom has a triplet Kohn-Sham instability
    h2_str = _h2_stretched_molecule(spin=0)
    b_h2 = load_basis(h2_str, "def2-svp")
    ints_h2 = build_ri_integrals(h2_str, b_h2)
    grid_h2 = build_molecular_grid(h2_str, level="coarse", n_radial=12, angular_degree=7)

    for fn in ("pbe", "b3lyp"):
        rks_str = run_rks(
            ints_h2,
            b_h2,
            grid_h2,
            functional=fn,
            config=RKSConfig(backend="cpu"),
        )
        assert rks_str.converged
        with pytest.raises(ValueError, match="instability"):
            run_ri_tddft(
                rks_str,
                ints_h2,
                system=h2_str,
                basis=b_h2,
                grid=grid_h2,
                n_roots=2,
                spin_state="triplet",
            )


def test_closed_shell_sftda_equals_triplet_tda(h2o_sto3g_bundle) -> None:
    """Verify SF-TDA on spin=0 UKS reproduces closed-shell triplet TDA (< 1e-8 Ha)."""

    mol, basis, aux, ints, b_lr, grid, cache = h2o_sto3g_bundle
    for fn in ("lda", "pbe", "b3lyp", "cam-b3lyp"):
        spec = resolve_functional(fn)
        lr_arg = b_lr if spec.lr_exchange_beta != 0.0 else None
        rks = run_rks(
            ints,
            basis,
            grid,
            functional=spec,
            b_tensor_lr=lr_arg,
            config=RKSConfig(backend="cpu"),
        )
        uks = run_uks(
            ints,
            basis,
            grid,
            spin=0,
            functional=spec,
            b_tensor_lr=lr_arg,
            config=UKSConfig(backend="cpu"),
        )
        assert rks.converged and uks.converged

        tda_t = run_ri_tda(
            rks,
            ints,
            system=mol,
            basis=basis,
            b_lr_tensor=lr_arg,
            aux_basis=aux,
            grid=grid,
            n_roots=4,
            spin_state="triplet",
            tol=1e-10,
            ao_cache=cache,
        )
        sftda = run_ri_sftda(
            uks,
            ints,
            system=mol,
            basis=basis,
            b_lr_tensor=lr_arg,
            aux_basis=aux,
            grid=grid,
            n_roots=4,
            tol=1e-10,
            ao_cache=cache,
        )
        assert tda_t.converged and sftda.converged
        assert sftda.delta_ms == -1
        assert float(np.max(np.abs(sftda.excitation_energies - tda_t.excitation_energies))) < 1e-8
        assert float(np.max(np.abs(sftda.excited_s_squared - 2.0))) < 1e-8

    # Also verify on closed-shell H2 (def2-SVP)
    h2 = _h2_eq_molecule()
    b_h2 = load_basis(h2, "def2-svp")
    ints_h2 = build_ri_integrals(h2, b_h2)
    grid_h2 = build_molecular_grid(h2, level="coarse", n_radial=12, angular_degree=7)
    rks_h2 = run_rks(ints_h2, b_h2, grid_h2, functional="b3lyp", config=RKSConfig(backend="cpu"))
    uks_h2 = run_uks(
        ints_h2, b_h2, grid_h2, spin=0, functional="b3lyp", config=UKSConfig(backend="cpu")
    )
    tda_h2 = run_ri_tda(
        rks_h2, ints_h2, system=h2, basis=b_h2, grid=grid_h2, n_roots=3, spin_state="triplet"
    )
    sf_h2 = run_ri_sftda(uks_h2, ints_h2, system=h2, basis=b_h2, grid=grid_h2, n_roots=3)
    assert float(np.max(np.abs(sf_h2.excitation_energies - tda_h2.excitation_energies))) < 1e-8


def test_open_shell_utda_and_sftda_match_dense_matrices() -> None:
    """Verify triplet O2 and stretched H2 UTDA and SF-TDA match dense matrix diagonalization."""

    # 1. High-spin triplet O2 (STO-3G, B3LYP)
    o2 = _o2_triplet_molecule()
    b_o2 = load_basis(o2, "sto-3g")
    ints_o2 = build_ri_integrals(o2, b_o2)
    grid_o2 = build_molecular_grid(o2, level="coarse", n_radial=12, angular_degree=7)
    cache_o2 = prepare_grid_ao_cache(b_o2, grid_o2, deriv=1)
    spec = resolve_functional("b3lyp")

    uks_o2 = run_uks(
        ints_o2, b_o2, grid_o2, spin=2, functional=spec, config=UKSConfig(backend="cpu")
    )
    assert uks_o2.converged

    utda = run_ri_utda(
        uks_o2,
        ints_o2,
        system=o2,
        basis=b_o2,
        grid=grid_o2,
        n_roots=4,
        tol=1e-11,
        ao_cache=cache_o2,
    )
    sftda = run_ri_sftda(
        uks_o2,
        ints_o2,
        system=o2,
        basis=b_o2,
        grid=grid_o2,
        n_roots=4,
        tol=1e-11,
        ao_cache=cache_o2,
    )
    assert utda.converged and sftda.converged
    assert utda == utda and sftda == sftda

    # Dense UTDA matrix check
    noa, nva = uks_o2.n_alpha, uks_o2.n_mo - uks_o2.n_alpha
    nob, nvb = uks_o2.n_beta, uks_o2.n_mo - uks_o2.n_beta
    na1, nb1 = noa * nva, nob * nvb
    c_oa = uks_o2.mo_coefficients_alpha[:, :noa]
    c_va = uks_o2.mo_coefficients_alpha[:, noa : uks_o2.n_mo]
    c_ob = uks_o2.mo_coefficients_beta[:, :nob]
    c_vb = uks_o2.mo_coefficients_beta[:, nob : uks_o2.n_mo]
    boo_a = np.einsum("ui,puv,vj->pij", c_oa, ints_o2.b_tensor, c_oa)
    bov_a = np.einsum("ui,puv,va->pia", c_oa, ints_o2.b_tensor, c_va)
    bvv_a = np.einsum("ua,puv,vb->pab", c_va, ints_o2.b_tensor, c_va)
    boo_b = np.einsum("ui,puv,vj->pij", c_ob, ints_o2.b_tensor, c_ob)
    bov_b = np.einsum("ui,puv,va->pia", c_ob, ints_o2.b_tensor, c_vb)
    bvv_b = np.einsum("ua,puv,vb->pab", c_vb, ints_o2.b_tensor, c_vb)

    n_utda = na1 + nb1
    a_utda = np.zeros((n_utda, n_utda), dtype=np.float64)
    a_utda[:na1, :na1] = (
        np.diag((uks_o2.mo_energies_alpha[noa:] - uks_o2.mo_energies_alpha[:noa, None]).ravel())
        + np.einsum("pia,pjb->iajb", bov_a, bov_a).reshape(na1, na1)
        - spec.hf_exchange_alpha * np.einsum("pij,pab->iajb", boo_a, bvv_a).reshape(na1, na1)
    )
    a_utda[na1:, na1:] = (
        np.diag((uks_o2.mo_energies_beta[nob:] - uks_o2.mo_energies_beta[:nob, None]).ravel())
        + np.einsum("pia,pjb->iajb", bov_b, bov_b).reshape(nb1, nb1)
        - spec.hf_exchange_alpha * np.einsum("pij,pab->iajb", boo_b, bvv_b).reshape(nb1, nb1)
    )
    j_ab = np.einsum("pia,pjb->iajb", bov_a, bov_b).reshape(na1, nb1)
    a_utda[:na1, na1:] = j_ab
    a_utda[na1:, :na1] = j_ab.T
    zeros_ao = np.zeros((b_o2.n_ao, b_o2.n_ao), dtype=np.float64)
    for col in range(n_utda):
        if col < na1:
            xa = np.zeros((noa, nva), dtype=np.float64)
            xa.ravel()[col] = 1.0
            ta = c_oa @ xa @ c_va.T
            fa, fb = build_fxc_contraction_uks(
                b_o2,
                grid_o2,
                uks_o2.density_matrix_alpha,
                uks_o2.density_matrix_beta,
                0.5 * (ta + ta.T),
                zeros_ao,
                spec,
                ao_cache=cache_o2,
            )
        else:
            xb = np.zeros((nob, nvb), dtype=np.float64)
            xb.ravel()[col - na1] = 1.0
            tb = c_ob @ xb @ c_vb.T
            fa, fb = build_fxc_contraction_uks(
                b_o2,
                grid_o2,
                uks_o2.density_matrix_alpha,
                uks_o2.density_matrix_beta,
                zeros_ao,
                0.5 * (tb + tb.T),
                spec,
                ao_cache=cache_o2,
            )
        a_utda[:na1, col] += (c_oa.T @ fa @ c_va).ravel()
        a_utda[na1:, col] += (c_ob.T @ fb @ c_vb).ravel()
    ev_utda_ref = scipy.linalg.eigvalsh(0.5 * (a_utda + a_utda.T))[:4]
    assert float(np.max(np.abs(utda.excitation_energies - ev_utda_ref))) < 1e-10

    # Dense SF-TDA matrix check on O2
    n_sf = noa * nvb
    a_sf = (
        np.diag((uks_o2.mo_energies_beta[nob:] - uks_o2.mo_energies_alpha[:noa, None]).ravel())
        - spec.hf_exchange_alpha * np.einsum("pij,pab->iajb", boo_a, bvv_b).reshape(n_sf, n_sf)
    )
    for col in range(n_sf):
        x_sf = np.zeros((noa, nvb), dtype=np.float64)
        x_sf.ravel()[col] = 1.0
        t_sf = c_oa @ x_sf @ c_vb.T
        f_sf = build_fxc_contraction_sf(
            b_o2,
            grid_o2,
            uks_o2.density_matrix_alpha,
            uks_o2.density_matrix_beta,
            0.5 * (t_sf + t_sf.T),
            spec,
            ao_cache=cache_o2,
        )
        a_sf[:, col] += (c_oa.T @ f_sf @ c_vb).ravel()
    ev_sf_ref = scipy.linalg.eigvalsh(0.5 * (a_sf + a_sf.T))[:4]
    assert float(np.max(np.abs(sftda.excitation_energies - ev_sf_ref))) < 1e-10
    # O2 low-lying M_S=0 spectrum: ^3Sigma_g^- near 0, doubly degenerate ^1Delta_g above
    assert abs(float(sftda.excitation_energies[0])) < 0.02
    assert abs(float(sftda.excited_s_squared[0]) - 2.0) < 0.05
    assert abs(float(sftda.excitation_energies[1] - sftda.excitation_energies[2])) < 1e-6
    assert float(sftda.excited_s_squared[1]) < 0.05

    # 2. Stretched H2 (R = 2.5 Angstrom, high-spin M_S = +1 triplet reference, B3LYP)
    h2_t = _h2_stretched_molecule(spin=2)
    b_h2 = load_basis(h2_t, "def2-svp")
    ints_h2 = build_ri_integrals(h2_t, b_h2)
    grid_h2 = build_molecular_grid(h2_t, level="coarse", n_radial=12, angular_degree=7)
    uks_h2 = run_uks(
        ints_h2, b_h2, grid_h2, spin=2, functional="b3lyp", config=UKSConfig(backend="cpu")
    )
    assert uks_h2.converged
    sf_h2 = run_ri_sftda(uks_h2, ints_h2, system=h2_t, basis=b_h2, grid=grid_h2, n_roots=3)
    assert sf_h2.converged
    # S0 diradical singlet lies below the T1 (M_S=0) Goldstone zero mode
    assert float(sf_h2.excitation_energies[0]) < 0.0
    assert float(sf_h2.excited_s_squared[0]) < 1e-3
    assert abs(float(sf_h2.excitation_energies[1])) < 1e-5
    assert abs(float(sf_h2.excited_s_squared[1]) - 2.0) < 1e-3
    assert np.isinf(sf_h2.wavelengths_nm[0])


def test_gga_sftda_nodal_surface_stability_ch3_and_o2() -> None:
    """Verify GGA SF-TDA spin-node screening prevents nodal poles and preserves symmetry."""

    # Planar CH3 radical (spin=1, def2-SVP, B3LYP) has spin-density nodal surfaces.
    # angular_degree=11 gives n_phi=12 (divisible by 3 for exact C3 degeneracy).
    ch3 = _ch3_radical_molecule()
    b_ch3 = load_basis(ch3, "def2-svp")
    ints_ch3 = build_ri_integrals(ch3, b_ch3)
    grid_ch3 = build_molecular_grid(ch3, level="coarse", n_radial=20, angular_degree=11)
    cache_ch3 = prepare_grid_ao_cache(b_ch3, grid_ch3, deriv=1)
    uks_ch3 = run_uks(
        ints_ch3, b_ch3, grid_ch3, spin=1, functional="b3lyp", config=UKSConfig(backend="cpu")
    )
    assert uks_ch3.converged

    sf_ch3 = run_ri_sftda(
        uks_ch3,
        ints_ch3,
        system=ch3,
        basis=b_ch3,
        grid=grid_ch3,
        n_roots=4,
        tol=1e-9,
        ao_cache=cache_ch3,
    )
    assert sf_ch3.converged
    assert np.all(np.isfinite(sf_ch3.excitation_energies))
    # Goldstone doublet mode lies near 0 Ha with no spurious deep-negative nodal root
    assert -0.02 < float(sf_ch3.excitation_energies[0]) < 0.02
    assert abs(float(sf_ch3.excited_s_squared[0]) - 0.75) < 0.05
    assert float(sf_ch3.excitation_energies[1]) > 0.15
    assert abs(float(sf_ch3.excitation_energies[2] - sf_ch3.excitation_energies[3])) < 1e-6

    # Exact bilinear symmetry (Hermiticity) of f_xc^{SF} on CH3
    rng = np.random.default_rng(77)
    m1 = rng.standard_normal((b_ch3.n_ao, b_ch3.n_ao))
    m2 = rng.standard_normal((b_ch3.n_ao, b_ch3.n_ao))
    m1 = 0.5 * (m1 + m1.T)
    m2 = 0.5 * (m2 + m2.T)
    f1 = build_fxc_contraction_sf(
        b_ch3,
        grid_ch3,
        uks_ch3.density_matrix_alpha,
        uks_ch3.density_matrix_beta,
        m1,
        "b3lyp",
        ao_cache=cache_ch3,
    )
    f2 = build_fxc_contraction_sf(
        b_ch3,
        grid_ch3,
        uks_ch3.density_matrix_alpha,
        uks_ch3.density_matrix_beta,
        m2,
        "b3lyp",
        ao_cache=cache_ch3,
    )
    assert abs(float(np.sum(m2 * f1)) - float(np.sum(m1 * f2))) < 1e-13

    # O2 (def2-SVP, PBE): coarse vs refined grid convergence and exact ^1Delta_g degeneracy
    o2 = _o2_triplet_molecule()
    b_o2 = load_basis(o2, "def2-svp")
    ints_o2 = build_ri_integrals(o2, b_o2)
    g_coarse = build_molecular_grid(o2, level="coarse", n_radial=24, angular_degree=13)
    g_refined = build_molecular_grid(o2, level="coarse", n_radial=38, angular_degree=23)
    u_coarse = run_uks(
        ints_o2, b_o2, g_coarse, spin=2, functional="pbe", config=UKSConfig(backend="cpu")
    )
    u_refined = run_uks(
        ints_o2, b_o2, g_refined, spin=2, functional="pbe", config=UKSConfig(backend="cpu")
    )
    sf_coarse = run_ri_sftda(u_coarse, ints_o2, system=o2, basis=b_o2, grid=g_coarse, n_roots=4)
    sf_refined = run_ri_sftda(
        u_refined, ints_o2, system=o2, basis=b_o2, grid=g_refined, n_roots=4
    )
    assert sf_coarse.converged and sf_refined.converged
    assert abs(float(sf_refined.excitation_energies[0])) < 0.01
    assert abs(float(sf_refined.excitation_energies[1] - sf_refined.excitation_energies[2])) < 1e-6
    assert abs(float(sf_refined.excitation_energies[1] - sf_coarse.excitation_energies[1])) < 1e-3


@pytest.mark.parametrize(
    ("symbols", "z_bohr", "spin", "functional", "floor_roots"),
    [
        (["H", "H"], [0.0, 2.5], 2, "pbe", [1, 2]),
        (["H", "H"], [0.0, 2.5], 2, "pbe0", [1, 2]),
        (["H", "H", "He"], [0.0, 2.5, 22.5], 2, "pbe", [1, 2]),
        (["H", "H"], [0.0, 2.5], 2, "blyp", []),
        (["H"], [0.0], 1, "pbe", []),
        (["H", "He"], [0.0, 16.0], 1, "pbe", []),
        (["H", "He"], [0.0, 11.0], 1, "pbe0", []),
        (["H", "Ne"], [0.0, 11.0], 1, "pbe", []),
        (["Li", "H"], [0.0, 6.0], 2, "pbe", []),
    ],
)
def test_sftda_flags_only_roots_that_depend_on_the_density_floor(
    symbols: list[str], z_bohr: list[float], spin: int, functional: str, floor_roots: list[int]
) -> None:
    """Verify PBE roots set by the density floor are never reported as converged."""

    mol = MolecularSystem.from_positions(
        symbols, [[0.0, 0.0, z] for z in z_bohr], spin=spin, unit="bohr"
    )
    basis = load_basis(mol, "def2-svp")
    ints = build_ri_integrals(mol, basis)
    grid = build_molecular_grid(mol, level="coarse")

    def solve(floor: float, n_roots: int) -> tuple[SFTDAResult, list[str]]:
        uks = run_uks(
            ints,
            basis,
            grid,
            spin=spin,
            functional=functional,
            config=UKSConfig(backend="cpu", density_floor=floor),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = run_ri_sftda(
                uks,
                ints,
                system=mol,
                basis=basis,
                grid=grid,
                n_roots=n_roots,
                density_floor=floor,
            )
        return result, [str(w.message) for w in caught if w.category is RuntimeWarning]

    result, messages = solve(1e-15, 3)
    shifted, _ = solve(1e-14, 3)
    change = np.abs(result.excitation_energies - shifted.excitation_energies)
    assert np.flatnonzero(change > 1e-6).tolist() == floor_roots
    assert result.converged is (not floor_roots)
    assert len(messages) == bool(floor_roots)
    if floor_roots:
        assert f"roots {floor_roots}" in messages[0]
        # The spin-rotated reference is unaffected and stays available on its own.
        lowest, lowest_messages = solve(1e-15, 1)
        assert lowest.converged is True and lowest_messages == []
        assert abs(float(lowest.excitation_energies[0])) < 1e-6
        assert abs(float(lowest.excited_s_squared[0]) - 2.0) < 1e-3


def test_sftda_floor_check_ignores_functionals_without_gradients() -> None:
    """Verify PBE correlation used without gradients does not reach the gradient-based check."""

    mol = MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], spin=1, unit="bohr")
    basis = load_basis(mol, "def2-svp")
    ints = build_ri_integrals(mol, basis)
    grid = build_molecular_grid(mol, level="coarse")
    spec = FunctionalSpec("local_pbe_c", False, 0.0, 0.0, 0.0, pbe_c_weight=1.0)
    uks = run_uks(
        ints, basis, grid, spin=1, functional=spec, config=UKSConfig(backend="cpu")
    )
    result = run_ri_sftda(
        uks, ints, system=mol, basis=basis, grid=grid, n_roots=1, functional=spec
    )
    assert result.converged is True


def test_iterative_casida_fp32_asymmetry_convergence_and_p2_guards(
    h2o_sto3g_bundle,
    h2o_svp_cam_bundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify iterative Casida FP32 residual projection and strict input guards."""

    # 1. Iterative hybrid Casida (n_dim=95 > 64) on H2O/def2-SVP/CAM-B3LYP under 2e-5 asymmetry
    h2o, b_svp, _, ints_svp, b_lr_svp, grid_svp, cache_svp, rks_cam = h2o_svp_cam_bundle
    ref_rpa = run_ri_tddft(
        rks_cam,
        ints_svp,
        system=h2o,
        basis=b_svp,
        b_lr_tensor=b_lr_svp,
        grid=grid_svp,
        n_roots=3,
        tol=1e-9,
        ao_cache=cache_svp,
    )
    assert ref_rpa.converged

    c_o = rks_cam.mo_coefficients[:, : rks_cam.n_occ]
    c_v = rks_cam.mo_coefficients[:, rks_cam.n_occ : rks_cam.n_mo]
    no, nv = c_o.shape[1], c_v.shape[1]
    n_dim = no * nv
    eps_d = (
        rks_cam.orbital_energies[rks_cam.n_occ : rks_cam.n_mo][None, :]
        - rks_cam.orbital_energies[: rks_cam.n_occ, None]
    )
    spec = resolve_functional("cam-b3lyp")
    boo = mol_tddft._transform_b_mo_block(ints_svp.b_tensor, c_o, c_o)
    bov = mol_tddft._transform_b_mo_block(ints_svp.b_tensor, c_o, c_v)
    bvv = mol_tddft._transform_b_mo_block(ints_svp.b_tensor, c_v, c_v)
    boo_lr = mol_tddft._transform_b_mo_block(b_lr_svp, c_o, c_o)
    bov_lr = mol_tddft._transform_b_mo_block(b_lr_svp, c_o, c_v)
    bvv_lr = mol_tddft._transform_b_mo_block(b_lr_svp, c_v, c_v)
    xc_kern = mol_tddft._RKSGridKernel(
        b_svp,
        grid_svp,
        rks_cam.density_matrix,
        spec,
        is_singlet=True,
        ao_cache=cache_svp,
    )

    rng = np.random.default_rng(2026)
    raw_skew = rng.standard_normal((n_dim, n_dim))
    skew = raw_skew - raw_skew.T
    skew /= float(np.linalg.norm(skew, ord=2))
    asym_small = 2e-5 * skew

    def mv_plus_base(vec: np.ndarray) -> np.ndarray:
        xm = vec.reshape(no, nv)
        sig = eps_d * xm + 4.0 * mol_tddft._ri_coulomb_action(bov, xm, backend="cpu")
        k1 = mol_tddft._ri_exchange_k1_action(boo, bvv, xm, backend="cpu")
        k2 = mol_tddft._ri_exchange_k2_action(bov, xm, backend="cpu")
        k1_lr = mol_tddft._ri_exchange_k1_action(boo_lr, bvv_lr, xm, backend="cpu")
        k2_lr = mol_tddft._ri_exchange_k2_action(bov_lr, xm, backend="cpu")
        sig -= spec.hf_exchange_alpha * (k1 + k2) + spec.lr_exchange_beta * (k1_lr + k2_lr)
        t_ao = c_o @ xm @ c_v.T
        sig += 2.0 * (c_o.T @ xc_kern.contract(t_ao + t_ao.T) @ c_v)
        return np.ascontiguousarray(sig.ravel(), dtype=np.float64)

    def mv_minus_base(vec: np.ndarray) -> np.ndarray:
        xm = vec.reshape(no, nv)
        k1 = mol_tddft._ri_exchange_k1_action(boo, bvv, xm, backend="cpu")
        k2 = mol_tddft._ri_exchange_k2_action(bov, xm, backend="cpu")
        k1_lr = mol_tddft._ri_exchange_k1_action(boo_lr, bvv_lr, xm, backend="cpu")
        k2_lr = mol_tddft._ri_exchange_k2_action(bov_lr, xm, backend="cpu")
        sig = (
            eps_d * xm
            - spec.hf_exchange_alpha * (k1 - k2)
            - spec.lr_exchange_beta * (k1_lr - k2_lr)
        )
        return np.ascontiguousarray(sig.ravel(), dtype=np.float64)

    diag_p = np.ascontiguousarray(eps_d.ravel(), dtype=np.float64)
    diag_m = np.ascontiguousarray(eps_d.ravel(), dtype=np.float64)
    omegas_fp32, _, _, conv_fp32, iters_fp32 = _solve_casida_rpa(
        lambda v: mv_plus_base(v) + asym_small @ v,
        lambda v: mv_minus_base(v) + asym_small @ v,
        diag_p,
        diag_m,
        3,
        spin_label="singlet",
        tol=1e-7,
        max_iter=40,
        fp32_operator=True,
    )
    assert conv_fp32 is True
    assert iters_fp32 < 40
    assert float(np.max(np.abs(omegas_fp32 - ref_rpa.excitation_energies))) < 1e-4

    # Excessive asymmetry (> _FP32_ANTISYMMETRY_TOL) fails closed
    asym_bad = 5e-3 * skew
    _, _, _, conv_bad, _ = _solve_casida_rpa(
        lambda v: mv_plus_base(v) + asym_bad @ v,
        lambda v: mv_minus_base(v) + asym_bad @ v,
        diag_p,
        diag_m,
        3,
        spin_label="singlet",
        tol=1e-7,
        max_iter=15,
        fp32_operator=True,
    )
    assert conv_bad is False

    # 2. Empty b_lr_tensor rejected, invalid ao_cache rejected, HF grid=None skips grid build
    mol, basis, _, ints, _, grid, _ = h2o_sto3g_bundle
    rks_cam_sto = run_rks(
        ints,
        basis,
        grid,
        functional="cam-b3lyp",
        b_tensor_lr=build_ri_b_lr_tensor(
            basis, load_basis(mol, default_aux_basis("sto-3g", role="jkfit")), 0.33
        ),
        config=RKSConfig(backend="cpu"),
    )
    empty_b_lr = np.zeros((0, basis.n_ao, basis.n_ao), dtype=np.float64)
    with pytest.raises(ValueError, match="nonempty finite float64 array"):
        run_ri_tda(rks_cam_sto, ints, system=mol, basis=basis, b_lr_tensor=empty_b_lr, grid=grid)

    rks_hf = run_rks(ints, basis, grid, functional="hf", config=RKSConfig(backend="cpu"))
    with pytest.raises(ValueError, match="ao_cache must be a GridAOCache or None"):
        run_ri_tda(rks_hf, ints, system=mol, basis=basis, ao_cache="invalid")  # type: ignore[arg-type]

    def _forbid_grid(*_args, **_kwargs):
        msg = "build_molecular_grid should not be called when functional has no DFT XC"
        raise AssertionError(msg)

    monkeypatch.setattr(mol_tddft, "build_molecular_grid", _forbid_grid)
    hf_no_grid = run_ri_tda(rks_hf, ints, system=mol, basis=basis, grid=None, n_roots=3)
    assert hf_no_grid.converged


def test_validation_guards_and_backend_resolution(
    h2o_sto3g_bundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unconverged SCF fail-closed guards, argument checks, and backend resolution."""

    mol, basis, _, ints, _, grid, _ = h2o_sto3g_bundle
    rks = run_rks(ints, basis, grid, functional="pbe", config=RKSConfig(backend="cpu"))
    uks = run_uks(ints, basis, grid, spin=0, functional="pbe", config=UKSConfig(backend="cpu"))

    rks_unconv = replace(rks, converged=False)
    uks_unconv = replace(uks, converged=False)

    with pytest.raises(ValueError, match="converged RKSResult"):
        run_ri_tda(rks_unconv, ints, system=mol, basis=basis, grid=grid)
    with pytest.raises(ValueError, match="converged RKSResult"):
        run_ri_tddft(rks_unconv, ints, system=mol, basis=basis, grid=grid)
    with pytest.raises(ValueError, match="converged UKSResult"):
        run_ri_utda(uks_unconv, ints, system=mol, basis=basis, grid=grid)
    with pytest.raises(ValueError, match="converged UKSResult"):
        run_ri_sftda(uks_unconv, ints, system=mol, basis=basis, grid=grid)

    rks_cam = run_rks(
        ints,
        basis,
        grid,
        functional="cam-b3lyp",
        b_tensor_lr=build_ri_b_lr_tensor(
            basis, load_basis(mol, default_aux_basis("sto-3g", role="jkfit")), 0.33
        ),
        config=RKSConfig(backend="cpu"),
    )
    with pytest.raises(ValueError, match="requires b_lr_tensor or aux_basis"):
        run_ri_tda(rks_cam, ints, system=mol, basis=basis, grid=grid)

    with pytest.raises(ValueError, match="spin_state must be 'singlet' or 'triplet'"):
        run_ri_tda(rks, ints, system=mol, basis=basis, grid=grid, spin_state="quintet")  # type: ignore[arg-type]

    assert resolve_tddft_backend("cpu") == "cpu"
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "cpu")
    with monkeypatch.context() as mp:
        mp.setattr(mx.metal, "is_available", lambda: False)
        assert resolve_tddft_backend("mlx_fp32") == "cpu"
    with monkeypatch.context() as mp:
        mp.setattr(mx.metal, "is_available", lambda: True)
        mp.setattr(mx, "get_active_memory", lambda: 0)
        assert resolve_tddft_backend("mlx_fp32") == "mlx_fp32"


@pytest.fixture
def fp32_on_cpu(monkeypatch):
    """Exercise FP32 preparation and slicing with CPU MLX, without probing Metal."""

    assert mx.default_device() == mx.Device(mx.cpu, 0)
    monkeypatch.setattr(mx, "stream", lambda _: nullcontext())
    monkeypatch.setattr(mx, "set_cache_limit", lambda _: 0)
    monkeypatch.setattr(mol_tddft, "resolve_tddft_backend", lambda backend: backend)
    for module in (mol_tddft, mol_xc):
        monkeypatch.setattr(module, "resolve_grid_backend", lambda backend: backend)
        monkeypatch.setattr(module, "_gpu_gemm_fp32_nn", mx.matmul)
    monkeypatch.setattr(mol_tddft, "_gpu_gemm_fp32_nt", lambda a, b: mx.matmul(a, b.T))
    sizes = []
    upload = mol_tddft._upload_ri_factor

    def count_upload(factor):
        sizes.append(factor.size * 4)
        return upload(factor)

    monkeypatch.setattr(mol_tddft, "_upload_ri_factor", count_upload)
    return sizes


@pytest.mark.parametrize(
    ("solve", "functional", "n_factors"),
    [
        (run_ri_tda, "cam-b3lyp", 5),
        (run_ri_tddft, "cam-b3lyp", 6),
        (run_ri_tddft, "pbe", 1),
        (run_ri_utda, "b3lyp", 6),
        (run_ri_sftda, "b3lyp", 2),
    ],
)
def test_ri_factors_converted_once_per_solve(
    h2o_sto3g_bundle, fp32_on_cpu, solve, functional, n_factors
):
    mol, basis, _, ints, b_lr, grid, cache = h2o_sto3g_bundle
    if solve in (run_ri_utda, run_ri_sftda):
        state = run_uks(
            ints, basis, grid, spin=0, functional=functional, config=UKSConfig(backend="cpu")
        )
        lr = None
    else:
        lr = b_lr if functional == "cam-b3lyp" else None
        state = run_rks(
            ints, basis, grid, functional=functional, b_tensor_lr=lr,
            config=RKSConfig(backend="cpu"),
        )
    assert state.converged
    opts = dict(system=mol, basis=basis, grid=grid, n_roots=2, ao_cache=cache, b_lr_tensor=lr)
    reference = solve(state, ints, backend="cpu", **opts)
    assert fp32_on_cpu == []
    result = solve(state, ints, backend="mlx_fp32", **opts)
    assert len(fp32_on_cpu) == n_factors
    assert sum(fp32_on_cpu) <= mol_tddft._RI_CHUNK_CAP_BYTES
    assert reference.converged and result.converged
    np.testing.assert_allclose(
        result.excitation_energies, reference.excitation_energies, rtol=0, atol=1e-4
    )


def test_ri_factors_share_one_cap_and_keep_slab_fallback(monkeypatch, fp32_on_cpu):
    rng = np.random.default_rng(12)
    oo = rng.normal(size=(4, 2, 2))
    vv = rng.normal(size=(4, 3, 3))
    ov = rng.normal(size=(4, 2, 3))
    x = rng.normal(size=(2, 3))
    cap = ov.size * 4
    monkeypatch.setattr(mol_tddft, "_RI_CHUNK_CAP_BYTES", cap)
    stored, host, absent = mol_tddft._prepare_metal_ri_factors(ov, oo, None)
    assert stored.dtype == mx.float32 and host is oo and absent is None
    assert fp32_on_cpu == [cap]
    for action in (mol_tddft._ri_coulomb_action, mol_tddft._ri_exchange_k2_action):
        reference = action(ov, x, backend="mlx_fp32")
        fp32_on_cpu.clear()
        np.testing.assert_array_equal(action(stored, x, backend="mlx_fp32"), reference)
        assert not fp32_on_cpu

    large, small = mol_tddft._prepare_metal_ri_factors(vv, oo)
    assert large is vv and small.dtype == mx.float32
    reference = mol_tddft._ri_exchange_k1_action(oo, vv, x, backend="mlx_fp32")
    fp32_on_cpu.clear()
    actual = mol_tddft._ri_exchange_k1_action(small, large, x, backend="mlx_fp32")
    np.testing.assert_array_equal(actual, reference)
    assert sum(fp32_on_cpu) == vv.size * 4
    assert max(fp32_on_cpu) <= cap


def test_uks_reuses_one_ao_transpose_per_grid_batch(
    h2o_sto3g_bundle, fp32_on_cpu, monkeypatch
):
    _, basis, _, _, _, grid, cache = h2o_sto3g_bundle
    n_batches = sum(1 for _ in cache.iter_batches())
    density = np.eye(basis.n_ao)
    calls = 0
    transpose = mx.transpose

    def count_transpose(*args, **kwargs):
        nonlocal calls
        calls += 1
        return transpose(*args, **kwargs)

    monkeypatch.setattr(mx, "transpose", count_transpose)
    for build, args in (
        (build_vxc_matrix_uks, (density, density)),
        (build_fxc_contraction_uks, (density, density, density, -density)),
    ):
        calls = 0
        opts = dict(functional="pbe", ao_cache=cache)
        expected = build(basis, grid, *args, grid_backend="cpu", **opts)
        actual = build(basis, grid, *args, grid_backend="mlx_fp32", **opts)
        assert calls == n_batches
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
def test_metal_fp32_tddft_route_parity_and_cache_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit mlx_fp32 runs on Metal, restores cache limit, and matches CPU (< 1e-4 Ha)."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    nn_calls = 0
    nt_calls = 0
    orig_nn = mol_tddft._gpu_gemm_fp32_nn
    orig_nt = mol_tddft._gpu_gemm_fp32_nt

    def _spy_nn(lhs: mx.array, rhs: mx.array) -> mx.array:
        nonlocal nn_calls
        nn_calls += 1
        return orig_nn(lhs, rhs)

    def _spy_nt(lhs: mx.array, rhs: mx.array) -> mx.array:
        nonlocal nt_calls
        nt_calls += 1
        return orig_nt(lhs, rhs)

    monkeypatch.setattr(mol_tddft, "_gpu_gemm_fp32_nn", _spy_nn)
    monkeypatch.setattr(mol_tddft, "_gpu_gemm_fp32_nt", _spy_nt)

    mol = _h2o_molecule()
    basis = load_basis(mol, "sto-3g")
    aux = load_basis(mol, default_aux_basis("sto-3g", role="jkfit"))
    ints = build_ri_integrals(mol, basis, aux_basis=aux)
    b_lr = build_ri_b_lr_tensor(basis, aux, 0.33)
    grid = build_molecular_grid(mol, level="coarse", n_radial=12, angular_degree=7)
    cache = prepare_grid_ao_cache(basis, grid, deriv=1)

    rks = run_rks(
        ints,
        basis,
        grid,
        functional="cam-b3lyp",
        b_tensor_lr=b_lr,
        config=RKSConfig(backend="cpu"),
    )
    uks = run_uks(
        ints,
        basis,
        grid,
        spin=0,
        functional="b3lyp",
        config=UKSConfig(backend="cpu"),
    )
    assert rks.converged and uks.converged

    sentinel_cache = 512 << 20
    orig_cache = mx.set_cache_limit(sentinel_cache)
    try:
        spin_args = (basis, grid, uks.density_matrix_alpha, uks.density_matrix_beta, "b3lyp")
        spin_cpu = build_vxc_matrix_uks(*spin_args, ao_cache=cache, grid_backend="cpu")
        spin_gpu = build_vxc_matrix_uks(*spin_args, ao_cache=cache, grid_backend="mlx_fp32")
        for result, expected in zip(spin_gpu, spin_cpu, strict=True):
            np.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-5)
        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache

        tda_cpu = run_ri_tda(
            rks,
            ints,
            system=mol,
            basis=basis,
            b_lr_tensor=b_lr,
            grid=grid,
            n_roots=4,
            backend="cpu",
            grid_backend="cpu",
            ao_cache=cache,
        )
        tda_gpu = run_ri_tda(
            rks,
            ints,
            system=mol,
            basis=basis,
            b_lr_tensor=b_lr,
            grid=grid,
            n_roots=4,
            backend="mlx_fp32",
            grid_backend="mlx_fp32",
            ao_cache=cache,
        )
        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        assert tda_gpu.converged
        assert tda_gpu.backend_used == "mlx_fp32"
        assert tda_gpu.grid_backend_used == "mlx_fp32"
        assert (
            float(np.max(np.abs(tda_gpu.excitation_energies - tda_cpu.excitation_energies)))
            < 1e-4
        )

        rpa_cpu = run_ri_tddft(
            rks,
            ints,
            system=mol,
            basis=basis,
            b_lr_tensor=b_lr,
            grid=grid,
            n_roots=4,
            backend="cpu",
            grid_backend="cpu",
            ao_cache=cache,
        )
        rpa_gpu = run_ri_tddft(
            rks,
            ints,
            system=mol,
            basis=basis,
            b_lr_tensor=b_lr,
            grid=grid,
            n_roots=4,
            backend="mlx_fp32",
            grid_backend="mlx_fp32",
            ao_cache=cache,
        )
        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        assert rpa_gpu.converged
        assert rpa_gpu.backend_used == "mlx_fp32"
        assert rpa_gpu.grid_backend_used == "mlx_fp32"
        assert (
            float(np.max(np.abs(rpa_gpu.excitation_energies - rpa_cpu.excitation_energies)))
            < 1e-4
        )

        utda_cpu = run_ri_utda(
            uks,
            ints,
            system=mol,
            basis=basis,
            grid=grid,
            n_roots=4,
            backend="cpu",
            grid_backend="cpu",
            ao_cache=cache,
        )
        utda_gpu = run_ri_utda(
            uks,
            ints,
            system=mol,
            basis=basis,
            grid=grid,
            n_roots=4,
            backend="mlx_fp32",
            grid_backend="mlx_fp32",
            ao_cache=cache,
        )
        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        assert utda_gpu.converged
        assert utda_gpu.backend_used == "mlx_fp32"
        assert utda_gpu.grid_backend_used == "mlx_fp32"
        assert (
            float(np.max(np.abs(utda_gpu.excitation_energies - utda_cpu.excitation_energies)))
            < 1e-4
        )

        sf_cpu = run_ri_sftda(
            uks,
            ints,
            system=mol,
            basis=basis,
            grid=grid,
            n_roots=4,
            backend="cpu",
            grid_backend="cpu",
            ao_cache=cache,
        )
        sf_gpu = run_ri_sftda(
            uks,
            ints,
            system=mol,
            basis=basis,
            grid=grid,
            n_roots=4,
            backend="mlx_fp32",
            grid_backend="mlx_fp32",
            ao_cache=cache,
        )
        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        assert sf_gpu.converged
        assert sf_gpu.backend_used == "mlx_fp32"
        assert sf_gpu.grid_backend_used == "mlx_fp32"
        assert float(np.max(np.abs(sf_gpu.excitation_energies - sf_cpu.excitation_energies))) < 1e-4

        # Exercise iterative hybrid Casida (n_dim = 95 > 64) on Metal FP32
        b_svp = load_basis(mol, "def2-svp")
        aux_svp = load_basis(mol, default_aux_basis("def2-svp", role="jkfit"))
        ints_svp = build_ri_integrals(mol, b_svp, aux_basis=aux_svp)
        b_lr_svp = build_ri_b_lr_tensor(b_svp, aux_svp, 0.33)
        cache_svp = prepare_grid_ao_cache(b_svp, grid, deriv=1)
        rks_svp = run_rks(
            ints_svp,
            b_svp,
            grid,
            functional="cam-b3lyp",
            b_tensor_lr=b_lr_svp,
            config=RKSConfig(backend="cpu"),
        )
        rpa_svp_cpu = run_ri_tddft(
            rks_svp,
            ints_svp,
            system=mol,
            basis=b_svp,
            b_lr_tensor=b_lr_svp,
            grid=grid,
            n_roots=3,
            backend="cpu",
            grid_backend="cpu",
            ao_cache=cache_svp,
        )
        rpa_svp_gpu = run_ri_tddft(
            rks_svp,
            ints_svp,
            system=mol,
            basis=b_svp,
            b_lr_tensor=b_lr_svp,
            grid=grid,
            n_roots=3,
            backend="mlx_fp32",
            grid_backend="mlx_fp32",
            ao_cache=cache_svp,
        )
        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
        assert rpa_svp_gpu.converged
        assert rpa_svp_gpu.backend_used == "mlx_fp32"
        assert rpa_svp_gpu.grid_backend_used == "mlx_fp32"
        assert (
            float(
                np.max(np.abs(rpa_svp_gpu.excitation_energies - rpa_svp_cpu.excitation_energies))
            )
            < 1e-4
        )
        assert nn_calls > 0
        assert nt_calls > 0
    finally:
        mx.set_cache_limit(orig_cache)
