"""Deterministic tests for analytical molecular RI-TDA gradients and TDAForceTerm."""

from __future__ import annotations

import ast
import inspect
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc.excited_grad as excited_grad
import mlx_atomistic.qc.mol_tda_grad as mol_tda_grad
from mlx_atomistic.core import Cell
from mlx_atomistic.qc._gto_kernels import compute_overlap_matrix
from mlx_atomistic.qc.basis import default_aux_basis, load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.excited import run_ri_cis
from mlx_atomistic.qc.excited_grad import CISForceTerm, run_ri_cis_gradient
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid, prepare_grid_ao_cache
from mlx_atomistic.qc.mol_ks import RKSConfig, build_ri_b_lr_tensor, run_rks
from mlx_atomistic.qc.mol_tda_grad import (
    RITDAGradientResult,
    TDAForceTerm,
    build_gxc_contraction_rks,
    resolve_tda_grad_backend,
    resolve_tda_grid_backend,
    ri_tda_gradient,
    run_ri_tda_gradient,
)
from mlx_atomistic.qc.mol_tddft import (
    build_fxc_contraction_rks,
    run_ri_tda,
    run_ri_tddft,
)
from mlx_atomistic.qc.mol_xc import resolve_functional
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem
from mlx_atomistic.qc.rhf import run_rhf
from mlx_atomistic.qc.state_tracking import StateTrackingError

_H2O_SYMBOLS = ("O", "H", "H")
_H2O_POS_BOHR = np.array(
    [
        [0.02, -0.03, 0.01],
        [0.05, 1.48, 1.07],
        [-0.04, -1.39, 1.15],
    ],
    dtype=np.float64,
)
_FD_STEP_BOHR = 1e-4
_TEST_GRID_RADIAL = 10
_TEST_GRID_ANGULAR = 7
_ALL_DFT_FUNCTIONALS = ("svwn", "pbe", "blyp", "pbe0", "b3lyp", "cam-b3lyp")


def _make_h2o(pos_bohr: np.ndarray | None = None) -> MolecularSystem:
    coords = _H2O_POS_BOHR if pos_bohr is None else pos_bohr
    return MolecularSystem.from_positions(_H2O_SYMBOLS, coords, unit="bohr")


def _make_fast_grid(system: MolecularSystem):
    return build_molecular_grid(
        system,
        level="coarse",
        n_radial=_TEST_GRID_RADIAL,
        angular_degree=_TEST_GRID_ANGULAR,
    )


def _tight_rks_config(functional: str) -> RKSConfig:
    return RKSConfig(
        functional=functional,
        grid_level="coarse",
        grid_backend="cpu",
        max_iterations=150,
        energy_tol=1e-12,
        density_tol=1e-10,
        grad_tol=1e-10,
        backend="cpu",
    )


def _build_geom_bundle(
    pos_bohr: np.ndarray,
    basis_name: str,
    *,
    point_charges: PointChargeField | None = None,
    need_lr: bool = True,
    n_radial: int = _TEST_GRID_RADIAL,
    angular_degree: int = _TEST_GRID_ANGULAR,
):
    sys = _make_h2o(pos_bohr)
    orb = load_basis(sys, basis_name)
    aux = load_basis(sys, default_aux_basis(basis_name, role="jkfit"))
    ints = build_ri_integrals(sys, orb, aux_basis=aux, point_charges=point_charges)
    grid = build_molecular_grid(
        sys,
        level="coarse",
        n_radial=n_radial,
        angular_degree=angular_degree,
    )
    ao_cache = prepare_grid_ao_cache(orb, grid, deriv=1)
    b_lr = build_ri_b_lr_tensor(orb, aux, 0.33) if need_lr else None
    return sys, orb, aux, ints, grid, ao_cache, b_lr


_H2O_DIRECTIONS: tuple[np.ndarray, ...] = tuple(
    v / float(np.linalg.norm(v))
    for v in (
        np.array([[0.5, -0.3, 0.2], [-0.4, 0.6, -0.1], [-0.1, -0.3, -0.1]], dtype=np.float64),
        np.array([[-0.2, 0.5, -0.4], [0.3, -0.2, 0.5], [-0.1, -0.3, -0.1]], dtype=np.float64),
        np.array([[0.1, 0.2, 0.6], [0.5, 0.1, -0.4], [-0.6, -0.3, -0.2]], dtype=np.float64),
    )
)


@pytest.fixture(scope="module")
def h2o_sto3g_fd_bundles():
    """Precompute displaced STO-3G geometry bundles once for all functional FD checks."""

    base = _build_geom_bundle(_H2O_POS_BOHR, "sto-3g", need_lr=True)
    displaced = []
    for u in _H2O_DIRECTIONS[:2]:
        displaced.append(
            (
                u,
                _build_geom_bundle(_H2O_POS_BOHR + _FD_STEP_BOHR * u, "sto-3g", need_lr=True),
                _build_geom_bundle(_H2O_POS_BOHR - _FD_STEP_BOHR * u, "sto-3g", need_lr=True),
            )
        )
    return base, displaced


def test_gxc_hyperkernel_matches_finite_difference(h2o_sto3g_fd_bundles):
    """Verify V_gxc matches central FD of <X | f_xc[D + eps * M] | X> to <= 1e-10."""

    sys0, orb0, _, ints0, grid0, cache0, b_lr0 = h2o_sto3g_fd_bundles[0]
    rng = np.random.default_rng(17)

    for func in ("lda", "pbe", "blyp", "pbe0", "b3lyp", "cam-b3lyp"):
        spec = resolve_functional(func)
        b_lr_use = b_lr0 if spec.lr_exchange_beta != 0.0 else None
        rks = run_rks(
            ints0,
            orb0,
            grid0,
            functional=spec,
            b_tensor_lr=b_lr_use,
            config=_tight_rks_config(spec.name),
        )
        d0 = rks.density_matrix
        c_occ = rks.mo_coefficients[:, : rks.n_occ]
        c_vir = rks.mo_coefficients[:, rks.n_occ :]
        k_vo = rng.standard_normal((c_vir.shape[1], c_occ.shape[1])) * 0.2
        delta_p = c_vir @ k_vo @ c_occ.T
        delta_p = delta_p + delta_p.T

        for spin in ("singlet", "triplet"):
            tda = run_ri_tda(
                rks,
                ints0,
                system=sys0,
                basis=orb0,
                b_lr_tensor=b_lr_use,
                grid=grid0,
                n_roots=2,
                spin_state=spin,
                tol=1e-11,
                ao_cache=cache0,
            )
            r_ao = c_occ @ tda.amplitudes[0] @ c_vir.T
            p_r = r_ao + r_ao.T

            v_gxc = build_gxc_contraction_rks(
                orb0,
                grid0,
                d0,
                p_r,
                spec,
                spin_state=spin,
                ao_cache=cache0,
                grid_backend="cpu",
            )
            assert np.allclose(v_gxc, v_gxc.T, atol=1e-14)
            ana = float(np.sum(delta_p * v_gxc))

            # Rounding dominates below this step: at 5e-4 the difference can pass 1e-10.
            eps = 2e-3
            f_p1 = build_fxc_contraction_rks(
                orb0, grid0, d0 + eps * delta_p, p_r, spec, spin_state=spin, ao_cache=cache0
            )
            f_m1 = build_fxc_contraction_rks(
                orb0, grid0, d0 - eps * delta_p, p_r, spec, spin_state=spin, ao_cache=cache0
            )
            f_p2 = build_fxc_contraction_rks(
                orb0, grid0, d0 + 2.0 * eps * delta_p, p_r, spec, spin_state=spin, ao_cache=cache0
            )
            f_m2 = build_fxc_contraction_rks(
                orb0, grid0, d0 - 2.0 * eps * delta_p, p_r, spec, spin_state=spin, ao_cache=cache0
            )
            e_p1 = 0.5 * float(np.sum(p_r * f_p1))
            e_m1 = 0.5 * float(np.sum(p_r * f_m1))
            e_p2 = 0.5 * float(np.sum(p_r * f_p2))
            e_m2 = 0.5 * float(np.sum(p_r * f_m2))
            fd = (-e_p2 + 8.0 * e_p1 - 8.0 * e_m1 + e_m2) / (12.0 * eps)
            assert abs(ana - fd) <= 1e-10, (
                f"{func} {spin}: ana={ana}, fd={fd}, diff={abs(ana - fd)}"
            )


@pytest.mark.parametrize("functional", ("lda", "pbe"))
@pytest.mark.parametrize("spin_state", ("singlet", "triplet"))
def test_gxc_hyperkernel_vanishing_perturbation(functional, spin_state, h2o_sto3g_fd_bundles):
    """Verify vanishing transition densities give a finite V_gxc without overflow."""

    _, orb0, _, _, grid0, cache0, _ = h2o_sto3g_fd_bundles[0]
    density = np.eye(orb0.n_ao)
    perturbation = np.ones((orb0.n_ao, orb0.n_ao))
    for factor in (1e-160, 1e-310):
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            v_gxc = build_gxc_contraction_rks(
                orb0,
                grid0,
                density,
                factor * perturbation,
                functional,
                spin_state=spin_state,
                ao_cache=cache0,
            )
        assert np.all(np.isfinite(v_gxc))
        assert float(np.max(np.abs(v_gxc))) <= 1e-290


def test_hf_parity_with_ri_cis_gradient(h2o_sto3g_fd_bundles):
    """Verify functional='hf' reproduces run_ri_cis_gradient to machine precision."""

    sys0, orb0, aux0, ints0, grid0, _, _ = h2o_sto3g_fd_bundles[0]
    for spin in ("singlet", "triplet"):
        cis_res = run_ri_cis_gradient(
            sys0,
            orb0,
            state_index=1,
            spin_state=spin,
            aux_basis=aux0,
            integrals=ints0,
            backend="cpu",
        )
        tda_res = run_ri_tda_gradient(
            sys0,
            orb0,
            functional="hf",
            state_index=1,
            spin_state=spin,
            aux_basis=aux0,
            grid=grid0,
            integrals=ints0,
            backend="cpu",
            # HF has no grid work, so this request must not be reported as executed.
            grid_backend="mlx_fp32",
        )
        assert tda_res.grid_backend_used == "cpu"
        assert ri_tda_gradient is run_ri_tda_gradient
        assert tda_res.functional == "hf"
        assert tda_res.cpks_converged
        assert np.allclose(tda_res.gradient, cis_res.gradient, atol=1e-12, rtol=0.0)
        assert np.allclose(tda_res.rks_gradient, cis_res.rhf_gradient, atol=1e-12, rtol=0.0)
        assert np.allclose(
            tda_res.tda_excitation_gradient,
            cis_res.cis_excitation_gradient,
            atol=1e-12,
            rtol=0.0,
        )


@pytest.mark.parametrize("functional", _ALL_DFT_FUNCTIONALS)
def test_dft_nuclear_gradient_fd_parity(functional, h2o_sto3g_fd_bundles):
    """Verify FD parity along two mixed 9-coordinate directions for S1 and T1."""

    base, displaced = h2o_sto3g_fd_bundles
    sys0, orb0, aux0, ints0, grid0, cache0, b_lr0 = base
    spec = resolve_functional(functional)
    b_lr_use = b_lr0 if spec.lr_exchange_beta != 0.0 else None
    cfg = _tight_rks_config(spec.name)

    rks0 = run_rks(ints0, orb0, grid0, functional=spec, b_tensor_lr=b_lr_use, config=cfg)

    disp_rks: list[tuple[np.ndarray, object, object]] = []
    for u, bp, bm in displaced:
        rks_p = run_rks(
            bp[3],
            bp[1],
            bp[4],
            functional=spec,
            b_tensor_lr=bp[6] if spec.lr_exchange_beta != 0.0 else None,
            config=cfg,
            initial_density=rks0.density_matrix,
        )
        rks_m = run_rks(
            bm[3],
            bm[1],
            bm[4],
            functional=spec,
            b_tensor_lr=bm[6] if spec.lr_exchange_beta != 0.0 else None,
            config=cfg,
            initial_density=rks0.density_matrix,
        )
        disp_rks.append((u, (bp, rks_p), (bm, rks_m)))

    for spin in ("singlet", "triplet"):
        res = run_ri_tda_gradient(
            sys0,
            orb0,
            functional=functional,
            spin_state=spin,
            state_index=1,
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks0,
            integrals=ints0,
            b_tensor_lr=b_lr_use,
            backend="cpu",
            grid_backend="cpu",
        )
        assert res.cpks_converged
        assert res.functional == spec.name
        assert res.spin_state == spin
        assert res.state_index == 1
        assert res.backend_used == "cpu"
        assert res.grid_backend_used == "cpu"
        assert float(np.max(np.abs(np.sum(res.gradient, axis=0)))) <= 1e-12

        max_err = 0.0
        for u, (bp, rks_p), (bm, rks_m) in disp_rks:
            tda_p = run_ri_tda(
                rks_p,
                bp[3],
                system=bp[0],
                basis=bp[1],
                b_lr_tensor=bp[6] if spec.lr_exchange_beta != 0.0 else None,
                grid=bp[4],
                n_roots=2,
                spin_state=spin,
                tol=1e-11,
                ao_cache=bp[5],
            )
            tda_m = run_ri_tda(
                rks_m,
                bm[3],
                system=bm[0],
                basis=bm[1],
                b_lr_tensor=bm[6] if spec.lr_exchange_beta != 0.0 else None,
                grid=bm[4],
                n_roots=2,
                spin_state=spin,
                tol=1e-11,
                ao_cache=bm[5],
            )
            ep = float(rks_p.total_energy) + float(tda_p.excitation_energies[0])
            em = float(rks_m.total_energy) + float(tda_m.excitation_energies[0])
            fd_val = (ep - em) / (2.0 * _FD_STEP_BOHR)
            ana_val = float(np.sum(res.gradient * u))
            max_err = max(max_err, abs(ana_val - fd_val))

        assert max_err <= 2e-5, f"{functional} {spin} max_fd_err={max_err:.3e}"
        assert max_err <= 1e-6, f"{functional} {spin} exceeded tight 1e-6 target: {max_err:.3e}"


def test_cam_b3lyp_631gs_frozen_core_fd_parity():
    """Verify CAM-B3LYP H2O / 6-31G* with n_frozen=2 matches central FD for S1 and T1.

    Freezing the O 2s orbital makes the frozen-active density about 2.6e-5
    Hartree/bohr of the gradient. With only O 1s frozen it is 7e-7, too small to test.
    """

    spec = resolve_functional("cam-b3lyp")
    cfg = _tight_rks_config("cam-b3lyp")
    sys0, orb0, aux0, ints0, grid0, _, b_lr0 = _build_geom_bundle(
        _H2O_POS_BOHR, "6-31g*", need_lr=True, n_radial=8, angular_degree=5
    )
    rks0 = run_rks(ints0, orb0, grid0, functional=spec, b_tensor_lr=b_lr0, config=cfg)

    disp_dirs = []
    for u in _H2O_DIRECTIONS[:2]:
        bp = _build_geom_bundle(
            _H2O_POS_BOHR + _FD_STEP_BOHR * u,
            "6-31g*",
            need_lr=True,
            n_radial=8,
            angular_degree=5,
        )
        bm = _build_geom_bundle(
            _H2O_POS_BOHR - _FD_STEP_BOHR * u,
            "6-31g*",
            need_lr=True,
            n_radial=8,
            angular_degree=5,
        )
        rks_p = run_rks(
            bp[3],
            bp[1],
            bp[4],
            functional=spec,
            b_tensor_lr=bp[6],
            config=cfg,
            initial_density=rks0.density_matrix,
        )
        rks_m = run_rks(
            bm[3],
            bm[1],
            bm[4],
            functional=spec,
            b_tensor_lr=bm[6],
            config=cfg,
            initial_density=rks0.density_matrix,
        )
        disp_dirs.append((u, bp, rks_p, bm, rks_m))

    for spin in ("singlet", "triplet"):
        res = run_ri_tda_gradient(
            sys0,
            orb0,
            functional="cam-b3lyp",
            spin_state=spin,
            state_index=1,
            n_frozen=2,
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks0,
            integrals=ints0,
            b_tensor_lr=b_lr0,
            backend="cpu",
            grid_backend="cpu",
        )
        assert res.cpks_converged
        assert res.n_frozen == 2
        assert float(np.max(np.abs(np.sum(res.gradient, axis=0)))) <= 1e-12

        for u, bp, rks_p, bm, rks_m in disp_dirs:
            tda_p = run_ri_tda(
                rks_p,
                bp[3],
                system=bp[0],
                basis=bp[1],
                b_lr_tensor=bp[6],
                grid=bp[4],
                n_roots=2,
                spin_state=spin,
                n_frozen=2,
                tol=1e-11,
                ao_cache=bp[5],
            )
            tda_m = run_ri_tda(
                rks_m,
                bm[3],
                system=bm[0],
                basis=bm[1],
                b_lr_tensor=bm[6],
                grid=bm[4],
                n_roots=2,
                spin_state=spin,
                n_frozen=2,
                tol=1e-11,
                ao_cache=bm[5],
            )
            ep = float(rks_p.total_energy) + float(tda_p.excitation_energies[0])
            em = float(rks_m.total_energy) + float(tda_m.excitation_energies[0])
            fd_dir = (ep - em) / (2.0 * _FD_STEP_BOHR)
            ana_dir = float(np.sum(res.gradient * u))
            assert abs(ana_dir - fd_dir) <= 2e-6


def test_qmmm_point_charge_gradient_fd_parity_and_translational_invariance():
    """Verify QM and MM gradients match central FD and satisfy sum(F_QM + F_MM) == 0."""

    from mlx_atomistic.qc._gto_kernels import compute_nuclear_matrix
    from mlx_atomistic.qc.embedding import (
        compute_point_charge_attraction,
        nuclear_mm_repulsion_energy,
    )
    from mlx_atomistic.qc.grad import _make_local_ri_integrals

    pc = PointChargeField(
        coords_bohr=np.array(
            [[3.2, -0.8, 1.5], [-2.7, 2.1, -1.3], [0.9, -3.1, -2.2]],
            dtype=np.float64,
        ),
        charges=np.array([0.45, -0.35, 0.25], dtype=np.float64),
    )
    spec = resolve_functional("cam-b3lyp")
    cfg = _tight_rks_config("cam-b3lyp")
    sys0, orb0, aux0, ints0, grid0, cache0, b_lr0 = _build_geom_bundle(
        _H2O_POS_BOHR, "sto-3g", point_charges=pc, need_lr=True
    )
    nuc_qm0 = compute_nuclear_matrix(sys0.atomic_numbers, sys0.positions_bohr, orb0)

    rks0_mm = run_rks(ints0, orb0, grid0, functional=spec, b_tensor_lr=b_lr0, config=cfg)
    res = run_ri_tda_gradient(
        sys0,
        orb0,
        functional="cam-b3lyp",
        spin_state="singlet",
        state_index=1,
        aux_basis=aux0,
        grid=grid0,
        point_charges=pc,
        rks_result=rks0_mm,
        integrals=ints0,
        b_tensor_lr=b_lr0,
        backend="cpu",
        grid_backend="cpu",
    )
    assert res.cpks_converged
    assert res.mm_gradient is not None and res.mm_forces is not None
    assert res.mm_gradient.shape == (3, 3)

    net_force = np.sum(res.forces, axis=0) + np.sum(res.mm_forces, axis=0)
    assert float(np.max(np.abs(net_force))) <= 1e-11

    def _eval_qm_displaced(pos_qm: np.ndarray) -> float:
        s, orb, _, ints, grid, cache, b_lr = _build_geom_bundle(
            pos_qm, "sto-3g", point_charges=pc, need_lr=True
        )
        rks = run_rks(
            ints,
            orb,
            grid,
            functional=spec,
            b_tensor_lr=b_lr,
            config=cfg,
            initial_density=rks0_mm.density_matrix,
        )
        tda = run_ri_tda(
            rks,
            ints,
            system=s,
            basis=orb,
            b_lr_tensor=b_lr,
            grid=grid,
            n_roots=2,
            spin_state="singlet",
            tol=1e-11,
            ao_cache=cache,
        )
        return float(rks.total_energy) + float(tda.excitation_energies[0])

    def _eval_mm_displaced(pc_cur: PointChargeField) -> float:
        v_mm = compute_point_charge_attraction(pc_cur, orb0, backend="cpu")
        e_nuc_tot = sys0.nuclear_repulsion_energy + nuclear_mm_repulsion_energy(sys0, pc_cur)
        ints_cur = _make_local_ri_integrals(
            sys0,
            orb0,
            aux0,
            overlap=ints0.overlap,
            kinetic=ints0.kinetic,
            nuclear=nuc_qm0 + v_mm,
            b_scf=ints0.b_tensor,
            nuclear_repulsion_energy=e_nuc_tot,
            point_charges=pc_cur,
            eri_precision=ints0.eri_precision,
            eri_schwarz_tol=ints0.eri_schwarz_tol,
        )
        rks = run_rks(
            ints_cur,
            orb0,
            grid0,
            functional=spec,
            b_tensor_lr=b_lr0,
            config=cfg,
            initial_density=rks0_mm.density_matrix,
        )
        tda = run_ri_tda(
            rks,
            ints_cur,
            system=sys0,
            basis=orb0,
            b_lr_tensor=b_lr0,
            grid=grid0,
            n_roots=2,
            spin_state="singlet",
            tol=1e-11,
            ao_cache=cache0,
        )
        return float(rks.total_energy) + float(tda.excitation_energies[0])

    # Check QM forces across two independent full-molecule directions.
    for u in _H2O_DIRECTIONS[:2]:
        ep = _eval_qm_displaced(_H2O_POS_BOHR + _FD_STEP_BOHR * u)
        em = _eval_qm_displaced(_H2O_POS_BOHR - _FD_STEP_BOHR * u)
        fd_qm = (ep - em) / (2.0 * _FD_STEP_BOHR)
        ana_qm = float(np.sum(res.gradient * u))
        assert abs(ana_qm - fd_qm) <= 2e-5

    # Check MM point-charge forces across three independent full-MM directions.
    for u_mm in _H2O_DIRECTIONS:
        ep = _eval_mm_displaced(PointChargeField(pc.coords_bohr + _FD_STEP_BOHR * u_mm, pc.charges))
        em = _eval_mm_displaced(PointChargeField(pc.coords_bohr - _FD_STEP_BOHR * u_mm, pc.charges))
        fd_mm = (ep - em) / (2.0 * _FD_STEP_BOHR)
        ana_mm = float(np.sum(res.mm_gradient * u_mm))
        assert abs(ana_mm - fd_mm) <= 2e-5


def test_grid_level_aliases_and_backend_resolution(monkeypatch, h2o_sto3g_fd_bundles):
    """Verify string and integer grid_level aliases and backend fallback rules."""

    sys0, orb0, aux0, ints0, grid0, _, _ = h2o_sto3g_fd_bundles[0]
    res_str = run_ri_tda_gradient(
        sys0,
        orb0,
        functional="lda",
        aux_basis=aux0,
        integrals=ints0,
        grid_level="coarse",
        backend="cpu",
        grid_backend="cpu",
    )
    res_int = run_ri_tda_gradient(
        sys0,
        orb0,
        functional="lda",
        aux_basis=aux0,
        integrals=ints0,
        grid_level=1,
        backend="cpu",
        grid_backend="cpu",
    )
    assert res_str == res_int

    for bad_level in (0, 4, True, "ultra"):
        with pytest.raises(ValueError, match="grid_level"):
            run_ri_tda_gradient(sys0, orb0, functional="lda", grid_level=bad_level)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="either grid or grid_level"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="lda",
            grid=grid0,
            grid_level=1,
        )

    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert resolve_tda_grad_backend("mlx_fp32", n_ao=7, n_aux=56) == "cpu"
    assert resolve_tda_grid_backend("mlx_fp32", n_ao=7, n_grid=256) == "cpu"
    with pytest.raises(RuntimeError, match="Metal GPU"):
        resolve_tda_grad_backend("metal", n_ao=7, n_aux=56)


def test_tda_force_term_state_tracking_orbital_flip_and_energy_consistency():
    """Verify TDAForceTerm cross-geometry orbital-frame tracking, guards, and forces."""

    pos_ang = _H2O_POS_BOHR * BOHR_TO_ANGSTROM
    sys0 = _make_h2o()
    orb0 = load_basis(sys0, "sto-3g")
    aux0 = load_basis(sys0, default_aux_basis("sto-3g", role="jkfit"))
    ints0 = build_ri_integrals(sys0, orb0, aux_basis=aux0)
    grid0 = build_molecular_grid(sys0, level="coarse")
    rks0 = run_rks(ints0, orb0, grid0, functional="lda", config=_tight_rks_config("lda"))
    tda_s = run_ri_tda(
        rks0, ints0, system=sys0, basis=orb0, grid=grid0, n_roots=3, spin_state="singlet", tol=1e-10
    )
    tda_t = run_ri_tda(
        rks0, ints0, system=sys0, basis=orb0, grid=grid0, n_roots=3, spin_state="triplet", tol=1e-10
    )

    # Reject spin-state mismatch, missing orbital frame, missing reference, unconverged RKS.
    with pytest.raises(ValueError, match="spin_state"):
        TDAForceTerm(
            _H2O_SYMBOLS,
            "sto-3g",
            functional="lda",
            spin_state="singlet",
            grid_level=1,
            track_state=True,
            initial_reference_amplitudes=tda_t,
            initial_reference_rks=rks0,
            initial_reference_positions=pos_ang,
        )

    # Reject reference results from another functional or another SCF solution.
    for bad_ref, pattern in (
        (replace(tda_s, functional="cam-b3lyp"), "functional"),
        (replace(tda_s, ground_energy=tda_s.ground_energy + 1e-6), "ground_energy"),
        (replace(tda_s, converged=False), "converged TDDFTResult"),
    ):
        with pytest.raises(ValueError, match=rf"initial_reference_amplitudes.*{pattern}"):
            TDAForceTerm(
                _H2O_SYMBOLS,
                "sto-3g",
                functional="lda",
                grid_level=1,
                track_state=True,
                initial_reference_amplitudes=bad_ref,
                initial_reference_rks=rks0,
                initial_reference_positions=pos_ang,
            )

    with pytest.raises(StateTrackingError, match="initial_reference_rks"):
        TDAForceTerm(
            _H2O_SYMBOLS,
            "sto-3g",
            functional="lda",
            grid_level=1,
            track_state=True,
            initial_reference_amplitudes=tda_s,
            initial_reference_positions=pos_ang,
        )

    with pytest.raises(StateTrackingError, match="initial_reference_positions"):
        TDAForceTerm(
            _H2O_SYMBOLS,
            "sto-3g",
            functional="lda",
            grid_level=1,
            track_state=True,
            initial_reference_amplitudes=tda_s,
            initial_reference_rks=rks0,
        )

    with pytest.raises(StateTrackingError, match="require_reference_on_track"):
        TDAForceTerm(
            _H2O_SYMBOLS,
            "sto-3g",
            functional="lda",
            grid_level=1,
            track_state=True,
            require_reference_on_track=True,
        )

    rks_unconv = replace(rks0, converged=False)
    with pytest.raises(ValueError, match="converged RKSResult"):
        TDAForceTerm(
            _H2O_SYMBOLS,
            "sto-3g",
            functional="lda",
            grid_level=1,
            track_state=True,
            initial_reference_amplitudes=tda_s,
            initial_reference_rks=rks_unconv,
            initial_reference_positions=pos_ang,
        )

    # Swap the two highest occupied reference MOs, flip one of them, and flip the state phase.
    # S1 is HOMO to LUMO, so its amplitudes are unreadable without orbital transport.
    mo_flipped = np.array(rks0.mo_coefficients, dtype=np.float64, copy=True)
    mo_flipped[:, [3, 4]] = mo_flipped[:, [4, 3]]
    mo_flipped[:, 3] *= -1.0
    rks_flipped = replace(rks0, mo_coefficients=mo_flipped)
    amps_flipped = np.array(tda_s.amplitudes, dtype=np.float64, copy=True)
    amps_flipped[:, [3, 4], :] = amps_flipped[:, [4, 3], :]
    amps_flipped[:, 3, :] *= -1.0
    amps_flipped[0] *= -1.0

    ft = TDAForceTerm(
        _H2O_SYMBOLS,
        "sto-3g",
        functional="lda",
        state_index=1,
        spin_state="singlet",
        grid_level=1,
        unit="angstrom",
        energy_unit="kJ/mol",
        backend="cpu",
        grid_backend="cpu",
        track_state=True,
        initial_reference_amplitudes=amps_flipped,
        initial_reference_rks=rks_flipped,
        initial_reference_positions=pos_ang,
    )

    with pytest.raises(ValueError, match="cell must be None"):
        ft.energy_forces(
            mx.array(pos_ang, dtype=mx.float64),
            cell=Cell.orthorhombic([10.0, 10.0, 10.0]),
        )

    # Displace slightly and evaluate tracked forces.
    pos_disp = pos_ang.copy()
    pos_disp[1, 0] += 0.015
    pos_disp[2, 2] -= 0.010
    e_disp, f_disp = ft.energy_forces(mx.array(pos_disp, dtype=mx.float64))
    assert ft.last_result is not None and ft.last_tracking is not None
    assert ft.last_result.state_index == 1
    assert float(ft.last_tracking.assigned_overlaps[0]) > 0.99

    # Verify TDAForceTerm forces match directional numerical derivative of TDAForceTerm energy.
    ft_fd = TDAForceTerm(
        _H2O_SYMBOLS,
        "sto-3g",
        functional="lda",
        state_index=1,
        spin_state="singlet",
        grid_level=1,
        unit="angstrom",
        energy_unit="kJ/mol",
        backend="cpu",
        grid_backend="cpu",
    )
    h_ang = 1e-4
    f_disp_np = np.asarray(f_disp, dtype=np.float64)
    u_dir = _H2O_DIRECTIONS[0]
    ep, _ = ft_fd.energy_forces(mx.array(pos_disp + h_ang * u_dir, dtype=mx.float64))
    em, _ = ft_fd.energy_forces(mx.array(pos_disp - h_ang * u_dir, dtype=mx.float64))
    f_num_dir = -(float(ep.item()) - float(em.item())) / (2.0 * h_ang)
    f_ana_dir = float(np.sum(f_disp_np * u_dir))
    assert abs(f_ana_dir - f_num_dir) <= 1e-2  # <= 2e-6 Ha/bohr in kJ/(mol*A)

    assert np.isfinite(float(e_disp.item()))


def test_tda_force_term_follows_target_across_root_crossing():
    """Verify tracking through the crossing of roots 2 and 3 near 0.017 bohr."""

    term = TDAForceTerm(
        _H2O_SYMBOLS,
        "sto-3g",
        functional="lda",
        state_index=2,
        grid_level=1,
        unit="bohr",
        energy_unit="hartree",
        backend="cpu",
        grid_backend="cpu",
        track_state=True,
    )
    for step_bohr, expected_root in ((0.0, 2), (0.03, 3)):
        pos = _H2O_POS_BOHR + step_bohr * _H2O_DIRECTIONS[0]
        _, forces = term.energy_forces(mx.array(pos, dtype=mx.float64))
        assert term.last_result is not None
        assert term.last_result.state_index == expected_root

    # Repeating a geometry gives unit overlap only if the last step updated the reference.
    term.energy_forces(mx.array(pos, dtype=mx.float64))
    assert term.last_tracking is not None
    assert float(term.last_tracking.assigned_overlaps[1]) > 1.0 - 1e-9

    fixed = run_ri_tda_gradient(
        _make_h2o(pos),
        "sto-3g",
        functional="lda",
        state_index=3,
        grid_level=1,
        backend="cpu",
        grid_backend="cpu",
    )
    np.testing.assert_allclose(np.asarray(forces), fixed.forces, rtol=0.0, atol=1e-9)


def test_tda_single_reference_survives_a_change_in_virtual_orbital_count():
    # The smallest overlap eigenvalue crosses the cutoff under a short contraction.
    pos = np.array([[0.0, 0.0, 0.0], [0.0, -0.757, 0.587], [0.0, 0.757, 0.587]])
    system = MolecularSystem.from_positions(_H2O_SYMBOLS, pos, unit="angstrom")
    basis = load_basis(system, "6-31g*")
    ints = build_ri_integrals(system, basis)
    grid = _make_fast_grid(system)
    config = replace(_tight_rks_config("hf"), lindep_ao=0.023)
    rks = run_rks(ints, basis, grid, config=config)
    roots = run_ri_tda(
        rks, ints, system=system, basis=basis, grid=grid, n_roots=4, backend="cpu"
    )
    term = TDAForceTerm(
        _H2O_SYMBOLS,
        "6-31g*",
        state_index=2,
        rks_config=config,
        unit="angstrom",
        backend="cpu",
        grid_backend="cpu",
        track_state=True,
        initial_reference_amplitudes=-roots.amplitudes[1],
        initial_reference_rks=rks,
        initial_reference_positions=pos,
    )
    assert term.reference_amplitudes.shape == (5, 14)
    for scale, n_virt, state in ((0.95, 13, 1), (1.05, 14, 2)):
        term.energy_forces(mx.array(pos * scale, dtype=mx.float64))
        assert term.last_result.state_index == state
        assert term.last_tracking.min_assigned_overlap > 0.99
        assert term.reference_amplitudes.shape == (5, n_virt)
        assert not term.reference_amplitudes.flags.writeable
        np.testing.assert_array_equal(term.reference_amplitudes, term.last_result.state_amplitudes)


@pytest.mark.parametrize("method", ["cis", "tda"])
def test_tracking_preserves_phase_and_normalizes_unmatched_projections(method):
    system = _make_h2o()
    basis = load_basis(system, "sto-3g")
    ints = build_ri_integrals(system, basis)
    if method == "cis":
        scf = run_rhf(ints)
        roots = run_ri_cis(scf, ints, n_roots=3, backend="cpu")
        term_type = CISForceTerm
        options = {"initial_reference_rhf": scf}
    else:
        grid = _make_fast_grid(system)
        scf = run_rks(ints, basis, grid, config=_tight_rks_config("hf"))
        roots = run_ri_tda(
            scf, ints, system=system, basis=basis, grid=grid, n_roots=3, backend="cpu"
        )
        term_type = TDAForceTerm
        options = {"initial_reference_rks": scf, "functional": "hf", "grid_backend": "cpu"}

    initial = roots.amplitudes.copy()
    initial[0] *= -1
    initial[2] *= 0.25
    term = term_type(
        _H2O_SYMBOLS,
        "sto-3g",
        unit="bohr",
        backend="cpu",
        n_roots=2,
        track_state=True,
        initial_reference_amplitudes=initial.reshape(3, -1),
        initial_reference_positions=_H2O_POS_BOHR,
        **options,
    )
    _, old_occ, old_vir = term._reference_orbital_frame
    term.energy_forces(mx.array(_H2O_POS_BOHR, dtype=mx.float64))
    tracked = term.reference_amplitudes
    assert tracked.shape == initial.shape
    assert not tracked.flags.writeable
    np.testing.assert_array_equal(term.last_tracking.reference_to_target, [0, 1, -1])
    np.testing.assert_allclose(np.linalg.norm(tracked, axis=(1, 2)), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(tracked[0], term.last_result.state_amplitudes)
    _, occ, vir = term._reference_orbital_frame
    occupied_map = occ.T @ ints.overlap @ old_occ
    virtual_map = vir.T @ ints.overlap @ old_vir
    projected = occupied_map @ initial[2] @ virtual_map.T
    np.testing.assert_allclose(tracked[2], projected / np.linalg.norm(projected), atol=1e-12)


@pytest.mark.parametrize("invalid", [0.0, np.nan, np.inf])
def test_tracking_refuses_invalid_unmatched_rows(invalid):
    previous = np.eye(2).reshape(2, 1, 2)
    solved = previous[:1]
    tracking = excited_grad.match_excited_states(previous, solved)
    projected = previous.copy()
    projected[1] = invalid
    with pytest.raises(StateTrackingError, match="unmatched reference 1"):
        excited_grad._next_reference_amplitudes(
            previous, None, solved, selected=solved[0], projected=projected, tracking=tracking
        )


def test_tda_force_term_inherits_omitted_settings_from_rks_config():
    """Verify omitted functional and grid level come from rks_config, explicit ones win."""

    cfg = _tight_rks_config("cam-b3lyp")
    inherited = TDAForceTerm(_H2O_SYMBOLS, "sto-3g", rks_config=cfg)
    assert inherited.functional.name == "cam-b3lyp"
    assert inherited.grid_level == "coarse"

    explicit = TDAForceTerm(
        _H2O_SYMBOLS, "sto-3g", functional="blyp", grid_level="fine", rks_config=cfg
    )
    assert explicit.functional.name == "blyp"
    assert explicit.grid_level == "fine"

    default = TDAForceTerm(_H2O_SYMBOLS, "sto-3g")
    assert default.functional.name == "pbe"
    assert default.grid_level == "medium"


def test_cpks_iteration_cap_bounds_gmres_fallback(h2o_sto3g_fd_bundles):
    """Verify cpks_max_iter also bounds the GMRES fallback and reports nonconvergence."""

    sys0, orb0, aux0, ints0, grid0, _, _ = h2o_sto3g_fd_bundles[0]
    res = run_ri_tda_gradient(
        sys0,
        orb0,
        functional="lda",
        aux_basis=aux0,
        grid=grid0,
        integrals=ints0,
        cpks_max_iter=1,
        backend="cpu",
        grid_backend="cpu",
    )
    assert not res.cpks_converged
    assert res.cpks_residual > 1e-10
    # One CG step, one GMRES step, and the GMRES initial and final residual products.
    assert res.cpks_iterations <= 4

    term = TDAForceTerm(
        _H2O_SYMBOLS,
        "sto-3g",
        functional="lda",
        grid_level=1,
        unit="bohr",
        cpks_max_iter=1,
        backend="cpu",
        grid_backend="cpu",
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        term.energy_forces(mx.array(_H2O_POS_BOHR, dtype=mx.float64))


def test_supplied_rks_result_must_satisfy_current_fock(h2o_sto3g_fd_bundles):
    """Verify results from another quadrature or with edited orbital energies are rejected."""

    sys0, orb0, aux0, ints0, _, _, _ = h2o_sto3g_fd_bundles[0]
    # Two quadratures with the same level and point count.
    grid_a, grid_b = (
        build_molecular_grid(
            sys0,
            level="coarse",
            n_radial=n_radial,
            angular_degree=degree,
            prune=False,
            weight_cutoff=0.0,
        )
        for n_radial, degree in ((25, 7), (16, 9))
    )
    assert grid_a.n_grid == grid_b.n_grid
    options = {
        "functional": "lda",
        "aux_basis": aux0,
        "integrals": ints0,
        "backend": "cpu",
        "grid_backend": "cpu",
    }
    # Default SCF thresholds must pass.
    config = RKSConfig(functional="lda", grid_level="coarse", backend="cpu")
    rks_a = run_rks(ints0, orb0, grid_a, functional="lda", config=config)
    assert run_ri_tda_gradient(sys0, orb0, grid=grid_a, rks_result=rks_a, **options).cpks_converged

    shifted = rks_a.orbital_energies + 1e-3 * np.arange(rks_a.n_mo)
    # One Fock build from the core guess, marked converged. Its fields agree with the guess
    # density, but the occupied orbitals do not reproduce that density.
    first = run_rks(
        ints0, orb0, grid_a, functional="lda", config=replace(config, max_iterations=1)
    )
    _, guess = scipy.linalg.eigh(ints0.kinetic + ints0.nuclear, ints0.overlap)
    guess_density = 2.0 * guess[:, : first.n_occ] @ guess[:, : first.n_occ].T
    for grid, result, pattern in (
        (grid_b, rks_a, "max Fock residual"),
        (grid_a, replace(rks_a, orbital_energies=shifted), "max Fock residual"),
        (grid_a, replace(rks_a, fock_matrix=rks_a.fock_matrix + 1e-3), "max Fock residual"),
        (grid_a, replace(first, converged=True), "max Fock residual"),
        (
            grid_a,
            replace(first, converged=True, density_matrix=guess_density),
            "does not match its occupied orbitals",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            run_ri_tda_gradient(sys0, orb0, grid=grid, rks_result=result, **options)


def test_supplied_tda_result_accuracy_near_crossing():
    """Verify near-crossing solver output is accepted and inaccurate roots are rejected."""

    # Roots 2 and 3 are 7e-4 Hartree apart here.
    system = _make_h2o(_H2O_POS_BOHR + 0.02 * _H2O_DIRECTIONS[0])
    orb = load_basis(system, "sto-3g")
    aux = load_basis(system, default_aux_basis("sto-3g", role="jkfit"))
    ints = build_ri_integrals(system, orb, aux_basis=aux)
    grid = build_molecular_grid(system, level="coarse")
    rks = run_rks(ints, orb, grid, functional="lda", config=_tight_rks_config("lda"))
    tda = run_ri_tda(rks, ints, system=system, basis=orb, grid=grid, n_roots=4)
    gap = float(tda.excitation_energies[2] - tda.excitation_energies[1])
    assert gap < 1e-3

    def gradient(result, state_index=2):
        return run_ri_tda_gradient(
            system,
            orb,
            functional="lda",
            state_index=state_index,
            aux_basis=aux,
            grid=grid,
            integrals=ints,
            rks_result=rks,
            tda_result=result,
            backend="cpu",
            grid_backend="cpu",
        )

    res = gradient(tda)
    assert res.cpks_converged
    np.testing.assert_allclose(res.transition_dipole, tda.transition_dipoles[1], atol=1e-12)
    np.testing.assert_allclose(res.oscillator_strength, tda.oscillator_strengths[1], atol=1e-12)
    # Edited dipoles in a supplied result are not passed on.
    edited = gradient(replace(tda, transition_dipoles=5.0 * tda.transition_dipoles))
    np.testing.assert_array_equal(edited.transition_dipole, res.transition_dipole)

    def rotated(first, second, angle):
        amps = np.array(tda.amplitudes)
        cos, sin = np.cos(angle), np.sin(angle)
        amps[first], amps[second] = (
            cos * tda.amplitudes[first] + sin * tda.amplitudes[second],
            cos * tda.amplitudes[second] - sin * tda.amplitudes[first],
        )
        return replace(tda, amplitudes=amps, x_amplitudes=amps)

    def without(result, *roots):
        keep = [k for k in range(result.excitation_energies.shape[0]) if k not in roots]
        names = (
            "excitation_energies",
            "excitation_energies_ev",
            "wavelengths_nm",
            "amplitudes",
            "x_amplitudes",
            "y_amplitudes",
            "transition_dipoles",
            "oscillator_strengths",
            "excited_total_energies",
        )
        return replace(result, **{name: getattr(result, name)[keep] for name in names})

    energies = tda.excitation_energies + 5e-5
    inaccurate = "not an accurate eigenpair"
    for bad, pattern in (
        # This rotation leaves a residual of only 7e-6 Hartree.
        (rotated(1, 2, 0.01), inaccurate),
        # The mixed-in root is not part of the result. Its residual of about 1.4e-5 Hartree is
        # rejected only because the limit shrinks with the gap to the highest supplied root.
        (without(rotated(1, 3, 1e-4), 3), inaccurate),
        (replace(tda, excitation_energies=energies), inaccurate),
        (without(tda, 0), "missing a root below"),
    ):
        with pytest.raises(ValueError, match=pattern):
            gradient(bad)


def test_reference_phase_sets_state_phase(h2o_sto3g_fd_bundles):
    """Verify amplitudes and transition dipole follow the sign of the reference state."""

    sys0, orb0, aux0, ints0, grid0, _, _ = h2o_sto3g_fd_bundles[0]
    options = {
        "functional": "lda",
        "aux_basis": aux0,
        "grid": grid0,
        "integrals": ints0,
        "backend": "cpu",
        "grid_backend": "cpu",
    }
    base = run_ri_tda_gradient(sys0, orb0, **options)
    assert base.state_amplitudes is not None
    for sign in (1.0, -1.0):
        res = run_ri_tda_gradient(
            sys0, orb0, reference_amplitudes=sign * base.state_amplitudes, **options
        )
        np.testing.assert_allclose(res.state_amplitudes, sign * base.state_amplitudes, atol=1e-10)
        np.testing.assert_allclose(res.transition_dipole, sign * base.transition_dipole, atol=1e-10)
        np.testing.assert_allclose(res.gradient, base.gradient, atol=1e-10)


def test_dropped_ao_subspace_gradient_fd_parity():
    """Verify the gradient matches central FD when the SCF drops an AO combination."""

    overlap_evals = np.linalg.eigvalsh(compute_overlap_matrix(load_basis(_make_h2o(), "sto-3g")))
    config = replace(
        _tight_rks_config("pbe"), lindep_ao=float(np.sqrt(overlap_evals[0] * overlap_evals[1]))
    )

    def evaluate(pos):
        system = _make_h2o(pos)
        return run_ri_tda_gradient(
            system,
            "sto-3g",
            functional="pbe",
            grid=_make_fast_grid(system),
            rks_config=config,
            backend="cpu",
            grid_backend="cpu",
        )

    direction = _H2O_DIRECTIONS[1]
    res = evaluate(_H2O_POS_BOHR)
    assert res.state_amplitudes is not None
    assert res.state_amplitudes.shape == (5, 1)
    plus = evaluate(_H2O_POS_BOHR + _FD_STEP_BOHR * direction).total_energy
    minus = evaluate(_H2O_POS_BOHR - _FD_STEP_BOHR * direction).total_energy
    fd_val = (plus - minus) / (2.0 * _FD_STEP_BOHR)
    assert abs(float(np.sum(res.gradient * direction)) - fd_val) <= 1e-6


def test_gpu_blocks_use_only_fp32_gemm_helpers():
    """Verify Metal blocks avoid every product that can reach the reduced-precision path."""

    forbidden = {"matmul", "tensordot", "einsum", "inner", "addmm"}

    def is_gpu_block(node):
        if isinstance(node, ast.FunctionDef):
            return "metal" in node.name
        return isinstance(node, ast.With) and any(
            ast.unparse(item.context_expr) == "mx.stream(mx.gpu)" for item in node.items
        )

    tree = ast.parse(inspect.getsource(mol_tda_grad))
    blocks = [node for node in ast.walk(tree) if is_gpu_block(node)]
    assert len(blocks) >= 5
    for node in (inner for block in blocks for inner in ast.walk(block)):
        assert not isinstance(node, ast.MatMult), "matrix operator @ inside a Metal block"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "mx":
            assert node.attr not in forbidden, f"mx.{node.attr} at line {node.lineno}"


def test_metal_cache_guard_restores_limit_after_exception(monkeypatch):
    """Verify the cache limit is restored when guarded Metal work raises."""

    limits = [123]

    def set_cache_limit(limit):
        limits.append(limit)
        return limits[-2]

    monkeypatch.setattr(mol_tda_grad.mx, "set_cache_limit", set_cache_limit)
    with pytest.raises(RuntimeError, match="boom"), mol_tda_grad._metal_cache_guard(456):
        assert limits[-1] == 456
        raise RuntimeError("boom")
    assert limits == [123, 456, 123]


def test_validation_guards_degeneracy_and_immutability(h2o_sto3g_fd_bundles):
    """Verify fail-closed guards on inputs, degeneracy, identity, and read-only outputs."""

    sys0, orb0, aux0, ints0, grid0, cache0, _ = h2o_sto3g_fd_bundles[0]
    pc = PointChargeField(
        coords_bohr=np.array([[3.0, 0.0, 0.0]], dtype=np.float64),
        charges=np.array([0.3], dtype=np.float64),
    )

    rks_pbe = run_rks(ints0, orb0, grid0, functional="pbe", config=_tight_rks_config("pbe"))
    tda_pbe = run_ri_tda(
        rks_pbe,
        ints0,
        system=sys0,
        basis=orb0,
        grid=grid0,
        n_roots=2,
        spin_state="singlet",
        tol=1e-10,
        ao_cache=cache0,
    )
    rpa_pbe = run_ri_tddft(
        rks_pbe,
        ints0,
        system=sys0,
        basis=orb0,
        grid=grid0,
        n_roots=2,
        spin_state="singlet",
        tol=1e-10,
        ao_cache=cache0,
    )

    # Unconverged RKSResult rejected.
    with pytest.raises(ValueError, match="converged RKSResult"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            aux_basis=aux0,
            grid=grid0,
            rks_result=replace(rks_pbe, converged=False),
            integrals=ints0,
        )

    # Mismatched functional between rks_result and gradient arguments rejected.
    with pytest.raises(ValueError, match="functional"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="blyp",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            integrals=ints0,
        )

    # Mismatched point_charges between rks_result and gradient arguments rejected.
    with pytest.raises(ValueError, match="point_charges|nuclear_repulsion|embedding"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            point_charges=pc,
        )

    # Casida RPA result rejected when tda_result is supplied.
    with pytest.raises(ValueError, match="method='tda'"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            tda_result=rpa_pbe,
            integrals=ints0,
        )

    # Unconverged TDDFTResult rejected.
    with pytest.raises(ValueError, match="converged TDDFTResult"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            tda_result=replace(tda_pbe, converged=False),
            integrals=ints0,
        )

    # Mismatched spin_state between tda_result and gradient arguments rejected.
    with pytest.raises(ValueError, match="spin_state"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            spin_state="triplet",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            tda_result=tda_pbe,
            integrals=ints0,
        )

    # Supplied results from another functional or SCF solution, or not orthonormal, rejected.
    for bad_tda, pattern in (
        (replace(tda_pbe, functional="blyp"), "functional"),
        (replace(tda_pbe, ground_energy=tda_pbe.ground_energy + 1e-6), "ground_energy"),
        (replace(tda_pbe, amplitudes=2.0 * tda_pbe.amplitudes), "orthonormal"),
        (replace(tda_pbe, amplitudes=tda_pbe.amplitudes / np.sqrt(2.0)), "orthonormal"),
        (replace(tda_pbe, amplitudes=0.0 * tda_pbe.amplitudes), "orthonormal"),
    ):
        with pytest.raises(ValueError, match=pattern):
            run_ri_tda_gradient(
                sys0,
                orb0,
                functional="pbe",
                aux_basis=aux0,
                grid=grid0,
                rks_result=rks_pbe,
                tda_result=bad_tda,
                integrals=ints0,
            )

    # A tracked root without a higher neighbor cannot be certified non-degenerate.
    with pytest.raises(ValueError, match="non-degeneracy cannot be verified"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            tda_result=tda_pbe,
            reference_amplitudes=tda_pbe.amplitudes[1],
            integrals=ints0,
        )

    # A reference result from another functional is not in the current MO frame.
    with pytest.raises(ValueError, match=r"reference_amplitudes\.functional"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            tda_result=tda_pbe,
            reference_amplitudes=replace(tda_pbe, functional="lda"),
            integrals=ints0,
        )
    with pytest.raises(ValueError, match="reference_amplitudes must be a converged"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            tda_result=tda_pbe,
            reference_amplitudes=replace(tda_pbe, converged=False),
            integrals=ints0,
        )

    # Invalid state_index rejected.
    with pytest.raises(ValueError, match="state_index"):
        run_ri_tda_gradient(sys0, orb0, functional="pbe", state_index=0, grid=grid0)
    with pytest.raises(ValueError, match="n_roots"):
        run_ri_tda_gradient(sys0, orb0, functional="pbe", state_index=3, n_roots=2, grid=grid0)

    # Degenerate target root within _EXCITED_STATE_DEGENERACY_TOL rejected.
    e_deg = np.array(tda_pbe.excitation_energies, dtype=np.float64, copy=True)
    e_deg[1] = e_deg[0] + 1e-7
    tda_deg = replace(tda_pbe, excitation_energies=e_deg)
    with pytest.raises(ValueError, match="degenerate"):
        run_ri_tda_gradient(
            sys0,
            orb0,
            functional="pbe",
            aux_basis=aux0,
            grid=grid0,
            rks_result=rks_pbe,
            tda_result=tda_deg,
            integrals=ints0,
        )

    # Returned arrays are read-only float64.
    res_mm = run_ri_tda_gradient(
        sys0,
        orb0,
        functional="pbe",
        aux_basis=aux0,
        grid=grid0,
        point_charges=pc,
        backend="cpu",
        grid_backend="cpu",
    )
    assert isinstance(res_mm, RITDAGradientResult)
    for arr in (
        res_mm.gradient,
        res_mm.forces,
        res_mm.rks_gradient,
        res_mm.tda_excitation_gradient,
        res_mm.mm_gradient,
        res_mm.mm_forces,
        res_mm.transition_dipole,
        res_mm.state_amplitudes,
    ):
        assert arr is not None
        assert arr.dtype == np.float64
        assert arr.flags.writeable is False


@pytest.mark.parametrize("method", ("cis", "tda"))
def test_tracked_highest_root_solves_one_more(method, monkeypatch, h2o_sto3g_fd_bundles):
    """Verify tracking onto the highest solved root adds a root only for the degeneracy check."""

    sys0, orb0, aux0, ints0, grid0, _, _ = h2o_sto3g_fd_bundles[0]
    if method == "cis":
        module, solver, run = excited_grad, "run_ri_cis", run_ri_cis_gradient
        options = {"aux_basis": aux0, "integrals": ints0, "backend": "cpu"}
    else:
        module, solver, run = mol_tda_grad, "run_ri_tda", run_ri_tda_gradient
        options = {
            "functional": "lda",
            "aux_basis": aux0,
            "integrals": ints0,
            "grid": grid0,
            "backend": "cpu",
            "grid_backend": "cpu",
        }
    original = getattr(module, solver)
    requested = []
    degenerate = False

    def spy(*args, **kwargs):
        requested.append(kwargs["n_roots"])
        result = original(*args, **kwargs)
        if degenerate and len(requested) == 2:
            energies = np.array(result.excitation_energies)
            energies[-1] = energies[-2] + 1e-8
            result = replace(result, excitation_energies=energies)
        return result

    monkeypatch.setattr(module, solver, spy)
    root2 = run(sys0, orb0, state_index=2, n_roots=3, **options)
    assert requested == [3]
    root4 = run(sys0, orb0, state_index=4, n_roots=5, **options)

    # The reference is the second root and only two are requested, or the last of the default four.
    for reference, extra, expected, solves in (
        (root2, {"n_roots": 2}, 2, [2, 3]),
        (root4, {}, 4, [4, 5]),
    ):
        requested.clear()
        res = run(sys0, orb0, reference_amplitudes=reference.state_amplitudes, **extra, **options)
        assert requested == solves
        assert res.state_index == expected
        assert res.excitation_energy == pytest.approx(reference.excitation_energy, abs=1e-12)
        np.testing.assert_allclose(res.gradient, reference.gradient, rtol=0.0, atol=1e-9)

    # The added root still has to be separated from the tracked one.
    requested.clear()
    degenerate = True
    with pytest.raises(ValueError, match="state 2 is degenerate with state 3"):
        run(sys0, orb0, n_roots=2, reference_amplitudes=root2.state_amplitudes, **options)

    # H2 in a minimal basis has one singles state, so there is no further root to solve.
    degenerate = False
    h2 = MolecularSystem.from_positions(("H", "H"), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], unit="bohr")
    h2_options = {"backend": "cpu"}
    if method == "tda":
        h2_options |= {"functional": "lda", "grid": _make_fast_grid(h2), "grid_backend": "cpu"}
    requested.clear()
    run(h2, "sto-3g", reference_amplitudes=np.ones((1, 1)), **h2_options)
    assert requested == [1]


def test_force_terms_follow_target_onto_highest_root():
    """Verify tracked trajectories continue when the target becomes the highest solved root."""

    # LDA roots 2 and 3 cross near 0.017 bohr, so root 3 of 3 is the target afterwards.
    options = {"unit": "bohr", "energy_unit": "hartree", "backend": "cpu", "track_state": True}
    tda_term = TDAForceTerm(
        _H2O_SYMBOLS,
        "sto-3g",
        functional="lda",
        state_index=2,
        n_roots=3,
        grid_level=1,
        grid_backend="cpu",
        **options,
    )
    for step_bohr, expected_root in ((0.0, 2), (0.03, 3)):
        pos = _H2O_POS_BOHR + step_bohr * _H2O_DIRECTIONS[0]
        tda_term.energy_forces(mx.array(pos, dtype=mx.float64))
        assert tda_term.last_result.state_index == expected_root

    sys0 = _make_h2o()
    orb0 = load_basis(sys0, "sto-3g")
    ints0 = build_ri_integrals(sys0, orb0)
    rhf = run_rhf(ints0)
    cis = run_ri_cis(rhf, ints0, n_roots=2)
    cis_term = CISForceTerm(
        _H2O_SYMBOLS,
        "sto-3g",
        n_roots=2,
        initial_reference_amplitudes=cis.amplitudes[1],
        initial_reference_rhf=rhf,
        initial_reference_positions=_H2O_POS_BOHR,
        **options,
    )
    for step_bohr in (0.0, 0.01):
        pos = _H2O_POS_BOHR + step_bohr * _H2O_DIRECTIONS[0]
        cis_term.energy_forces(mx.array(pos, dtype=mx.float64))
        assert cis_term.last_result.state_index == 2


@pytest.mark.gpu
def test_metal_fp32_cam_b3lyp_parity_and_gemm_route(monkeypatch):
    """Verify Metal FP32 route executes IEEE-754 GEMMs and matches CPU FP64 within 5e-5."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    sys0 = _make_h2o()
    grid0 = _make_fast_grid(sys0)

    res_cpu = run_ri_tda_gradient(
        sys0,
        "sto-3g",
        functional="cam-b3lyp",
        spin_state="singlet",
        state_index=1,
        grid=grid0,
        backend="cpu",
        grid_backend="cpu",
    )

    orig_nn = mol_tda_grad._gpu_gemm_fp32_nn
    orig_nt = mol_tda_grad._gpu_gemm_fp32_nt
    nn_calls = 0
    nt_calls = 0

    def spy_nn(lhs, rhs):
        nonlocal nn_calls
        nn_calls += 1
        return orig_nn(lhs, rhs)

    def spy_nt(lhs, rhs):
        nonlocal nt_calls
        nt_calls += 1
        return orig_nt(lhs, rhs)

    monkeypatch.setattr(mol_tda_grad, "_gpu_gemm_fp32_nn", spy_nn)
    monkeypatch.setattr(mol_tda_grad, "_gpu_gemm_fp32_nt", spy_nt)

    sentinel_cache = 96 << 20
    orig_cache = mx.set_cache_limit(sentinel_cache)
    try:
        res_gpu = run_ri_tda_gradient(
            sys0,
            "sto-3g",
            functional="cam-b3lyp",
            spin_state="singlet",
            state_index=1,
            grid=grid0,
            backend="mlx_fp32",
            grid_backend="mlx_fp32",
        )
        assert mx.set_cache_limit(sentinel_cache) == sentinel_cache
    finally:
        mx.set_cache_limit(orig_cache)

    assert res_gpu.cpks_converged
    assert res_gpu.backend_used == "mlx_fp32"
    assert res_gpu.grid_backend_used == "mlx_fp32"
    assert nn_calls > 0
    assert nt_calls > 0
    max_diff = float(np.max(np.abs(res_gpu.forces - res_cpu.forces)))
    assert max_diff <= 5e-5, f"Metal FP32 force diff vs CPU FP64: {max_diff:.3e} Ha/bohr"


@pytest.mark.gpu
@pytest.mark.parametrize("spin_state", ("singlet", "triplet"))
@pytest.mark.parametrize(
    ("basis_name", "ri_backend"),
    (("def2-svp", "cpu"), ("def2-tzvp", "mlx_fp32")),
)
def test_auto_backend_metal_route_matches_cpu(monkeypatch, basis_name, ri_backend, spin_state):
    """Verify the default ``"auto"`` Metal routes match CPU FP64 forces within 5e-5.

    CH2O has 38 AOs in def2-SVP, which moves only the grid work to Metal, and 74
    AOs in def2-TZVP, which also moves the RI contractions.
    """

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    system = MolecularSystem.from_positions(
        ("C", "O", "H", "H"),
        [[0.02, -0.01, 0.0], [0.03, 0.04, 2.28], [0.05, 1.77, -1.10], [-0.04, -1.80, -1.06]],
        unit="bohr",
    )
    grid = build_molecular_grid(system, level="coarse", n_radial=20, angular_degree=13)
    assert load_basis(system, basis_name).n_ao >= 32
    assert grid.n_grid >= 4096

    options = {"functional": "cam-b3lyp", "spin_state": spin_state, "grid": grid}
    res_cpu = run_ri_tda_gradient(
        system, basis_name, backend="cpu", grid_backend="cpu", **options
    )

    # RI contractions are the only callers of the NT product, so it separates the routes.
    calls = {"_gpu_gemm_fp32_nn": 0, "_gpu_gemm_fp32_nt": 0}

    def _spy(name):
        original = getattr(mol_tda_grad, name)

        def wrapped(lhs, rhs):
            calls[name] += 1
            return original(lhs, rhs)

        return wrapped

    for name in calls:
        monkeypatch.setattr(mol_tda_grad, name, _spy(name))
    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE")
    previous_device = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        res_auto = run_ri_tda_gradient(system, basis_name, **options)
    finally:
        mx.set_default_device(previous_device)

    assert res_auto.grid_backend_used == "mlx_fp32"
    assert res_auto.backend_used == ri_backend
    assert calls["_gpu_gemm_fp32_nn"] > 0
    assert (calls["_gpu_gemm_fp32_nt"] > 0) == (ri_backend == "mlx_fp32")
    assert res_auto.cpks_converged
    assert abs(res_auto.total_energy - res_cpu.total_energy) <= 5e-5
    max_diff = float(np.max(np.abs(res_auto.forces - res_cpu.forces)))
    assert max_diff <= 5e-5, f"auto Metal force diff vs CPU FP64: {max_diff:.3e} Ha/bohr"


@pytest.mark.gpu
def test_supplied_fp32_results_are_accepted():
    """Verify FP32 RKS and TDA results pass the supplied-result checks on both routes."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    system = MolecularSystem.from_positions(
        ("C", "O", "H", "H"),
        [[0.02, -0.01, 0.0], [0.03, 0.04, 2.28], [0.05, 1.77, -1.10], [-0.04, -1.80, -1.06]],
        unit="bohr",
    )
    orb = load_basis(system, "def2-svp")
    aux = load_basis(system, default_aux_basis("def2-svp", role="jkfit"))
    ints = build_ri_integrals(system, orb, aux_basis=aux)
    grid = build_molecular_grid(system, level="coarse", n_radial=20, angular_degree=13)
    spec = resolve_functional("cam-b3lyp")
    b_lr = build_ri_b_lr_tensor(orb, aux, spec.range_sep_omega_bohr_inv)
    rks = run_rks(
        ints,
        orb,
        grid,
        functional=spec,
        b_tensor_lr=b_lr,
        config=RKSConfig(
            functional=spec,
            grid_level="coarse",
            backend="mlx_fp32",
            grid_backend="mlx_fp32",
            energy_tol=1e-6,
            density_tol=1e-5,
            grad_tol=1e-5,
        ),
    )
    tda = run_ri_tda(
        rks,
        ints,
        system=system,
        basis=orb,
        b_lr_tensor=b_lr,
        aux_basis=aux,
        grid=grid,
        n_roots=4,
        functional=spec,
        backend="mlx_fp32",
        grid_backend="mlx_fp32",
    )
    assert rks.backend_used == tda.backend_used == tda.grid_backend_used == "mlx_fp32"

    options = {
        "functional": spec,
        "aux_basis": aux,
        "grid": grid,
        "integrals": ints,
        "b_tensor_lr": b_lr,
    }
    reference = run_ri_tda_gradient(system, orb, backend="cpu", grid_backend="cpu", **options)
    for route in ("cpu", "mlx_fp32"):
        res = run_ri_tda_gradient(
            system,
            orb,
            rks_result=rks,
            tda_result=tda,
            backend=route,
            grid_backend=route,
            **options,
        )
        assert res.backend_used == res.grid_backend_used == route
        max_diff = float(np.max(np.abs(res.forces - reference.forces)))
        assert max_diff <= 5e-5, f"{route} force diff vs CPU FP64: {max_diff:.3e} Ha/bohr"
