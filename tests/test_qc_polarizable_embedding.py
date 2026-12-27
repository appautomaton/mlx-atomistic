"""Unit tests for responsive Thole-damped polarizable QM/MM embedding."""

from __future__ import annotations

import math
import subprocess
import sys
import tracemalloc
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic.qc import polarizable_embedding as _pe_mod
from mlx_atomistic.qc import stability as _stability_mod
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.embedding import PointChargeField, compute_point_charge_attraction
from mlx_atomistic.qc.excited import run_ri_cis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem
from mlx_atomistic.qc.polarizable_embedding import (
    PolarizableSiteField,
    _PolarizableDipoleSolver,
    _thole_reduced_kernels_mlx_fp32,
    _tiled_dipole_matvec_cpu,
    compute_electric_field_integrals,
    compute_permanent_mm_field,
    compute_state_specific_polarization_shift,
    run_polarizable_ri_rhf,
    solve_induced_dipoles,
    thole_damping_factors,
)
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf, run_ri_rhf
from mlx_atomistic.qc.stability import analyze_rhf_stability, build_rhf_stability_hvp


def _solve_pcg(
    pos_pol: np.ndarray,
    alpha_pol: np.ndarray,
    thole_a: float,
    e_pol: np.ndarray,
    *,
    tol: float,
    max_iter: int,
    backend: str,
) -> np.ndarray:
    """Solve with the iterative path even below the direct Cholesky site limit."""

    solver = _PolarizableDipoleSolver(
        pos_pol, alpha_pol, thole_a, backend=backend, force_pcg=True
    )
    try:
        return solver.solve(e_pol, tol=tol, max_iter=max_iter)[0]
    finally:
        solver.close()


def _water_system() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["O", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.757, 0.586, 0.0],
            [-0.757, 0.586, 0.0],
        ],
        unit="angstrom",
    )


@pytest.mark.parametrize("spherical", [True, False])
def test_electric_field_integrals_match_finite_difference_of_point_charge_attraction(
    spherical: bool,
) -> None:
    system = _water_system()
    basis = load_basis(system, "def2-svp", spherical=spherical)
    sites = np.array(
        [
            [3.2, -1.7, 2.4],
            [-2.6, 2.9, -1.8],
        ],
        dtype=np.float64,
    )

    f_ints = compute_electric_field_integrals(basis, sites)
    assert f_ints.shape == (2, 3, basis.n_ao, basis.n_ao)
    for m in range(2):
        for axis in range(3):
            np.testing.assert_allclose(
                f_ints[m, axis], f_ints[m, axis].T, atol=1e-14, rtol=0.0
            )

    step = 1e-5
    for m in range(2):
        for axis in range(3):
            r_plus = sites[m].copy()
            r_minus = sites[m].copy()
            r_plus[axis] += step
            r_minus[axis] -= step
            v_plus = compute_point_charge_attraction(
                PointChargeField(r_plus[None, :], np.array([1.0])),
                basis,
                backend="cpu",
            )
            v_minus = compute_point_charge_attraction(
                PointChargeField(r_minus[None, :], np.array([1.0])),
                basis,
                backend="cpu",
            )
            # V_mm(R_m, q=+1) = -<mu | 1/|r - R_m| | nu>, so
            # -d/dR_m V_mm == +d/dR_m <mu | 1/|r - R_m| | nu> == <mu | (r - R_m)/|r - R_m|^3 | nu>.
            fd = -(v_plus - v_minus) / (2.0 * step)
            np.testing.assert_allclose(f_ints[m, axis], fd, atol=1e-10, rtol=1e-9)

    empty = compute_electric_field_integrals(basis, np.empty((0, 3), dtype=np.float64))
    assert empty.shape == (0, 3, basis.n_ao, basis.n_ao)


def test_field_tensor_budget_counts_all_sites_before_ri_or_tensor_build(monkeypatch):
    system = _water_system()
    basis = load_basis(system, "sto-3g")
    field = PolarizableSiteField(
        np.array([[0.0, 4.8, 0.0], [2.5, -3.5, 1.2]]),
        np.array([-0.5, 0.5]),
        np.array([5.0, 0.0]),
    )
    sites = field.positions_bohr
    shape = (field.n_sites, 3, basis.n_ao, basis.n_ao)
    required = math.prod(shape) * np.dtype(np.float64).itemsize
    expected = compute_electric_field_integrals(basis, sites)
    result = run_polarizable_ri_rhf(
        system, basis, polarizable_field=field, rhf_config=RHFConfig(backend="cpu"),
        eri_backend="cpu", max_field_integral_bytes=required,
    )
    assert result.converged
    assert result.electric_field_integrals.nbytes == required
    assert not result.electric_field_integrals.flags.writeable
    np.testing.assert_array_equal(result.electric_field_integrals, expected)
    assert np.any(expected[1])

    original = np.zeros

    def guard_tensor(size, *args, **kwargs):
        if isinstance(size, tuple) and size == shape:
            pytest.fail("allocated the over-budget field tensor")
        return original(size, *args, **kwargs)

    def guard_ri(*args, **kwargs):
        pytest.fail("started the RI build before admitting the field tensor")

    monkeypatch.setattr(_pe_mod.np, "zeros", guard_tensor)
    monkeypatch.setattr(_pe_mod, "build_ri_integrals", guard_ri)
    with pytest.raises(MemoryError, match=f"{required} bytes"):
        compute_electric_field_integrals(basis, sites, max_field_integral_bytes=required - 1)
    with pytest.raises(MemoryError, match=f"{required} bytes"):
        run_polarizable_ri_rhf(
            system, basis, polarizable_field=field, max_field_integral_bytes=required - 1
        )


def test_field_tensor_default_budget_precedes_coordinate_copy(monkeypatch):
    basis = load_basis(_water_system(), "def2-svp")
    n_sites = (512 << 20) // (24 * basis.n_ao**2) + 1
    sites = np.broadcast_to(np.zeros(3), (n_sites, 3))

    def guard_copy(*args, **kwargs):
        pytest.fail("copied coordinates before checking the field tensor size")

    monkeypatch.setattr(_pe_mod.np, "ascontiguousarray", guard_copy)
    monkeypatch.setattr(_pe_mod.np, "zeros", guard_copy)
    with pytest.raises(MemoryError, match="max_field_integral_bytes"):
        compute_electric_field_integrals(basis, sites)


@pytest.mark.parametrize("limit", [False, -1, 0, 1.5])
def test_field_tensor_requires_a_positive_integer_budget(limit):
    basis = load_basis(_water_system(), "sto-3g")
    with pytest.raises(ValueError, match="max_field_integral_bytes"):
        compute_electric_field_integrals(basis, [], max_field_integral_bytes=limit)


def test_thole_damping_derivative_consistency_and_two_site_analytic_polarizability() -> None:
    alpha = 8.5
    thole_a = 0.39
    r_vec = np.array([1.4, -2.1, 3.3], dtype=np.float64)
    r_norm = float(np.linalg.norm(r_vec))
    f_e, f_t = thole_damping_factors(r_norm, alpha, alpha, thole_damping=thole_a)

    # Analytic tensor T = 3 f_t r r^T / r^5 - f_e I / r^3 must equal d(-f_e r / r^3) / dr.
    t_analytic = (3.0 * float(f_t) / (r_norm**5)) * np.outer(r_vec, r_vec) - (
        float(f_e) / (r_norm**3)
    ) * np.eye(3)
    np.testing.assert_allclose(t_analytic, t_analytic.T, atol=1e-15)

    step = 1e-6
    t_fd = np.zeros((3, 3), dtype=np.float64)
    for beta in range(3):
        rp = r_vec.copy()
        rm = r_vec.copy()
        rp[beta] += step
        rm[beta] -= step
        np_norm = float(np.linalg.norm(rp))
        nm_norm = float(np.linalg.norm(rm))
        fe_p, _ = thole_damping_factors(np_norm, alpha, alpha, thole_damping=thole_a)
        fe_m, _ = thole_damping_factors(nm_norm, alpha, alpha, thole_damping=thole_a)
        gp = -float(fe_p) * rp / (np_norm**3)
        gm = -float(fe_m) * rm / (nm_norm**3)
        t_fd[:, beta] = (gp - gm) / (2.0 * step)
    np.testing.assert_allclose(t_analytic, t_fd, atol=1e-10, rtol=1e-9)

    # Two identical sites separated by R along z.
    sep = 4.5
    field = PolarizableSiteField(
        positions_bohr=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, sep]], dtype=np.float64),
        charges=np.zeros(2, dtype=np.float64),
        polarizabilities_bohr3=np.array([alpha, alpha], dtype=np.float64),
        thole_damping=thole_a,
    )
    fe_pair, ft_pair = thole_damping_factors(sep, alpha, alpha, thole_damping=thole_a)

    # Perpendicular uniform field along x: alpha_perp = alpha / (1 + alpha * f_e / R^3).
    e_perp = np.array([[0.15, 0.0, 0.0], [0.15, 0.0, 0.0]], dtype=np.float64)
    mu_perp = solve_induced_dipoles(field, e_perp, backend="cpu")
    alpha_perp_expected = alpha / (1.0 + alpha * float(fe_pair) / (sep**3))
    np.testing.assert_allclose(
        mu_perp[:, 0], alpha_perp_expected * e_perp[:, 0], atol=1e-13, rtol=1e-13
    )
    np.testing.assert_allclose(mu_perp[:, 1:], 0.0, atol=1e-14)

    # Parallel uniform field along z: alpha_par = alpha / (1 - alpha * (3 f_t - f_e) / R^3).
    e_par = np.array([[0.0, 0.0, 0.15], [0.0, 0.0, 0.15]], dtype=np.float64)
    mu_par = solve_induced_dipoles(field, e_par, backend="cpu")
    alpha_par_expected = alpha / (
        1.0 - alpha * (3.0 * float(ft_pair) - float(fe_pair)) / (sep**3)
    )
    np.testing.assert_allclose(
        mu_par[:, 2], alpha_par_expected * e_par[:, 2], atol=1e-13, rtol=1e-13
    )

    # Far-field undamped limit (f_e -> 1, f_t -> 1): alpha_par -> alpha / (1 - 2*alpha/R^3).
    sep_far = 10.0
    field_far = PolarizableSiteField(
        positions_bohr=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, sep_far]], dtype=np.float64),
        charges=np.zeros(2, dtype=np.float64),
        polarizabilities_bohr3=np.array([alpha, alpha], dtype=np.float64),
        thole_damping=thole_a,
    )
    mu_par_far = solve_induced_dipoles(field_far, e_par, backend="cpu")
    alpha_par_undamped = alpha / (1.0 - 2.0 * alpha / (sep_far**3))
    np.testing.assert_allclose(
        mu_par_far[:, 2], alpha_par_undamped * e_par[:, 2], atol=1e-12, rtol=1e-12
    )

    # Polarization catastrophe guard on both direct Cholesky and iterative PCG paths.
    cat_field = PolarizableSiteField(
        positions_bohr=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64),
        charges=np.zeros(2, dtype=np.float64),
        polarizabilities_bohr3=np.array([10.0, 10.0], dtype=np.float64),
        thole_damping=10.0,
    )
    with pytest.raises(ValueError, match="polarization catastrophe"):
        solve_induced_dipoles(cat_field, e_par, backend="cpu")
    with pytest.raises(ValueError, match="polarization catastrophe"):
        _solve_pcg(
            cat_field.positions_bohr,
            cat_field.polarizabilities_bohr3,
            cat_field.thole_damping,
            e_par,
            tol=1e-11,
            max_iter=100,
            backend="cpu",
        )


def test_tiled_pcg_matches_direct_cholesky_and_exclusion_groups() -> None:
    rng = np.random.default_rng(42)
    n_sites = 24
    # Place sites on a spaced 3D lattice with random jitter to avoid close contacts.
    grid = np.array(
        [[4.5 * ix, 4.5 * iy, 4.5 * iz] for ix in range(3) for iy in range(4) for iz in range(2)],
        dtype=np.float64,
    )
    positions = grid + rng.uniform(-0.4, 0.4, size=(n_sites, 3))
    charges = rng.uniform(-0.8, 0.8, size=n_sites)
    alphas = rng.uniform(2.0, 10.0, size=n_sites)
    # Mark several sites as nonpolarizable to verify exact zero induced dipoles.
    alphas[[0, 7, 15]] = 0.0
    excl = np.repeat(np.arange(n_sites // 3, dtype=np.int64), 3)

    field = PolarizableSiteField(
        positions_bohr=positions,
        charges=charges,
        polarizabilities_bohr3=alphas,
        thole_damping=0.39,
        exclusion_groups=excl,
    )
    e_perm = compute_permanent_mm_field(field)
    e_ext = e_perm + rng.uniform(-0.05, 0.05, size=(n_sites, 3))

    mu_direct = solve_induced_dipoles(field, e_ext, backend="cpu")
    np.testing.assert_allclose(mu_direct[[0, 7, 15]], 0.0, atol=0.0)

    pol_idx = np.flatnonzero(alphas > 0.0)
    mu_pcg = _solve_pcg(
        positions[pol_idx],
        alphas[pol_idx],
        field.thole_damping,
        e_ext[pol_idx],
        tol=1e-12,
        max_iter=200,
        backend="cpu",
    )
    np.testing.assert_allclose(mu_pcg, mu_direct[pol_idx], atol=1e-11, rtol=1e-11)

    # Two sites in the same exclusion group produce zero intra-group permanent field.
    two_same = PolarizableSiteField(
        positions_bohr=np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        charges=np.array([-0.8, 0.4]),
        polarizabilities_bohr3=np.array([5.0, 2.0]),
        exclusion_groups=np.array([1, 1]),
    )
    np.testing.assert_allclose(compute_permanent_mm_field(two_same), 0.0, atol=1e-15)

    # Check from_angstrom conversion matches Bohr positions.
    pos_ang = positions[:3] * BOHR_TO_ANGSTROM
    field_ang = PolarizableSiteField.from_angstrom(pos_ang, charges[:3], alphas[:3])
    np.testing.assert_allclose(field_ang.positions_bohr, positions[:3], atol=1e-13)


def test_polarizable_ri_rhf_variational_charge_and_field_derivatives() -> None:
    system = _water_system()
    basis = load_basis(system, "sto-3g")
    rhf_cfg = RHFConfig(backend="cpu", energy_tol=1e-13, density_tol=1e-11, grad_tol=1e-11)

    site_pos = np.array(
        [
            [0.0, 5.2, 0.4],
            [1.4, 6.2, -0.3],
            [-4.8, -1.5, 2.0],
        ],
        dtype=np.float64,
    )
    charges = np.array([-0.7, 0.35, 0.35], dtype=np.float64)
    alphas = np.array([8.0, 3.0, 6.5], dtype=np.float64)
    excl = np.array([0, 0, 1], dtype=np.int64)

    field = PolarizableSiteField(
        positions_bohr=site_pos,
        charges=charges,
        polarizabilities_bohr3=alphas,
        thole_damping=0.39,
        exclusion_groups=excl,
    )
    res = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=field,
        rhf_config=rhf_cfg,
        dipole_tol=1e-13,
    )
    assert res.converged
    assert res.polarization_energy < 0.0

    # 1) Variational derivative wrt perturbing external site charge q_k -> q_k +- h:
    # dE_total / dq_k = phi_qm(R_k) - sum_{m != k, not excl} mu_ind_m . (dE_perm_m / dq_k).
    k_site = 2
    h_q = 1e-4
    q_plus = charges.copy()
    q_minus = charges.copy()
    q_plus[k_site] += h_q
    q_minus[k_site] -= h_q

    res_p = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=PolarizableSiteField(
            site_pos, q_plus, alphas, thole_damping=0.39, exclusion_groups=excl
        ),
        rhf_config=rhf_cfg,
        dipole_tol=1e-13,
    )
    res_m = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=PolarizableSiteField(
            site_pos, q_minus, alphas, thole_damping=0.39, exclusion_groups=excl
        ),
        rhf_config=rhf_cfg,
        dipole_tol=1e-13,
    )
    de_dq_fd = (res_p.total_energy - res_m.total_energy) / (2.0 * h_q)

    # Exact QM electrostatic potential at site k: nuclear + electronic.
    dists_qm = np.linalg.norm(system.positions_bohr - site_pos[k_site][None, :], axis=1)
    phi_nuc = float(np.sum(np.asarray(system.atomic_numbers, dtype=np.float64) / dists_qm))
    v_unit = compute_point_charge_attraction(
        PointChargeField(site_pos[k_site][None, :], np.array([1.0])),
        basis,
        backend="cpu",
    )
    phi_elec = float(np.sum(res.rhf.density_matrix * v_unit))
    phi_qm = phi_nuc + phi_elec

    # Exact derivative of permanent MM field wrt q_k (unit charge at site k only).
    unit_q = np.zeros_like(charges)
    unit_q[k_site] = 1.0
    de_perm_dqk = compute_permanent_mm_field(
        PolarizableSiteField(
            site_pos, unit_q, alphas, thole_damping=0.39, exclusion_groups=excl
        )
    )
    de_pol_dqk = -float(np.sum(res.induced_dipoles_au * de_perm_dqk))
    de_dq_exact = phi_qm + de_pol_dqk
    assert abs(de_dq_fd - de_dq_exact) < 1e-8

    # 2) Variational derivative wrt external field E_ext[m, a]:
    # dE_total / dE_ext[m, a] == -mu_ind[m, a].
    h_e = 1e-4
    e_plus = np.zeros((3, 3), dtype=np.float64)
    e_minus = np.zeros((3, 3), dtype=np.float64)
    e_plus[0, 1] = h_e
    e_minus[0, 1] = -h_e
    res_ep = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=field,
        rhf_config=rhf_cfg,
        dipole_tol=1e-13,
        external_field_at_sites=e_plus,
    )
    res_em = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=field,
        rhf_config=rhf_cfg,
        dipole_tol=1e-13,
        external_field_at_sites=e_minus,
    )
    de_de_fd = (res_ep.total_energy - res_em.total_energy) / (2.0 * h_e)
    assert abs(de_de_fd - (-float(res.induced_dipoles_au[0, 1]))) < 1e-9

    # 3) Zero-polarizability limit reproduces standard permanent-charge RI-RHF exactly.
    zero_field = PolarizableSiteField(
        positions_bohr=site_pos,
        charges=charges,
        polarizabilities_bohr3=np.zeros_like(alphas),
        thole_damping=0.39,
    )
    res_zero = run_polarizable_ri_rhf(
        system, basis, polarizable_field=zero_field, rhf_config=rhf_cfg
    )
    ref_rhf = run_ri_rhf(
        system,
        basis,
        config=rhf_cfg,
        point_charges=zero_field.to_point_charge_field(),
    )
    assert res_zero.polarization_energy == 0.0
    np.testing.assert_allclose(res_zero.induced_dipoles_au, 0.0, atol=0.0)
    assert abs(res_zero.total_energy - ref_rhf.total_energy) < 1e-12


def test_state_specific_s0_to_s1_reaction_field_shift() -> None:
    system = _water_system()
    basis = load_basis(system, "sto-3g")
    rhf_cfg = RHFConfig(backend="cpu", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)

    site_pos = np.array([[0.0, 4.8, 0.0], [2.5, -3.5, 1.2]], dtype=np.float64)
    charges = np.array([-0.5, 0.5], dtype=np.float64)
    alphas = np.array([9.0, 6.0], dtype=np.float64)

    field = PolarizableSiteField(site_pos, charges, alphas, thole_damping=0.39)
    pol_res = run_polarizable_ri_rhf(
        system, basis, polarizable_field=field, rhf_config=rhf_cfg
    )
    integrals = build_ri_integrals(
        system, basis, point_charges=field.to_point_charge_field()
    )
    cis = run_ri_cis(
        pol_res.rhf,
        integrals,
        n_roots=2,
        spin_state="singlet",
        tol=1e-10,
        backend="cpu",
    )

    # Construct S0 -> S1 unrelaxed AO difference density
    # Delta D = C_v (X^T X) C_v^T - C_o (X X^T) C_o^T.
    x_s1 = cis.amplitudes[0]
    n_occ = pol_res.rhf.n_occ
    c_occ = pol_res.rhf.mo_coefficients[:, :n_occ]
    c_vir = pol_res.rhf.mo_coefficients[:, n_occ:]
    delta_d = c_vir @ (x_s1.T @ x_s1) @ c_vir.T - c_occ @ (x_s1 @ x_s1.T) @ c_occ.T
    delta_d = 0.5 * (delta_d + delta_d.T)
    assert abs(float(np.sum(delta_d * pol_res.rhf.overlap_matrix))) < 1e-13

    shift_reorg = compute_state_specific_polarization_shift(pol_res, delta_d)
    assert shift_reorg < 0.0

    # Verify exact match to -0.5 * Delta E^T A^{-1} Delta E and frozen cross term.
    delta_e = np.einsum("ij,maij->ma", delta_d, pol_res.electric_field_integrals)
    delta_mu = solve_induced_dipoles(field, delta_e, backend="cpu")
    expected_reorg = -0.5 * float(np.sum(delta_e * delta_mu))
    assert abs(shift_reorg - expected_reorg) < 1e-14

    shift_full = compute_state_specific_polarization_shift(
        pol_res, delta_d, include_frozen_ground_shift=True
    )
    expected_full = expected_reorg - float(np.sum(pol_res.induced_dipoles_au * delta_e))
    assert abs(shift_full - expected_full) < 1e-14

    # Vanishes identically when all site polarizabilities are zero.
    zero_field = PolarizableSiteField(site_pos, charges, np.zeros_like(alphas))
    pol_zero = run_polarizable_ri_rhf(
        system, basis, polarizable_field=zero_field, rhf_config=rhf_cfg
    )
    assert compute_state_specific_polarization_shift(pol_zero, delta_d) == 0.0


# Water between four sites, one without a polarizability. All values are in atomic units.
_SITES = PolarizableSiteField(
    np.array([[0.14, 5.10, 0.31], [1.40, 6.15, -0.27], [-4.40, -1.85, 2.20], [3.18, -1.20, 4.68]]),
    np.array([-0.75, 0.30, 0.15, 0.30]),
    np.array([8.2, 4.1, 0.0, 6.4]),
    exclusion_groups=np.array([0, 0, 1, 2]),
)


_WATER = MolecularSystem.from_positions(
    ["O", "H", "H"],
    [[0.0, 0.0, 0.0], [-1.381, 0.122, 1.106], [1.442, -0.069, 1.143]],
    unit="bohr",
)


def _bent_water(sites: PolarizableSiteField, **config):
    options = {"backend": "cpu", "energy_tol": 1e-12, "density_tol": 1e-10, "grad_tol": 1e-10}
    return run_polarizable_ri_rhf(
        _WATER,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        polarizable_field=sites,
        rhf_config=RHFConfig(**(options | config)),
        dipole_tol=1e-13,
    )


def _response_matrix(sites: PolarizableSiteField) -> tuple[np.ndarray, np.ndarray]:
    """Return the polarizable sites and their response matrix, written out pair by pair."""

    active = np.flatnonzero(sites.polarizabilities_bohr3 > 0.0)
    alpha = sites.polarizabilities_bohr3[active]
    matrix = np.kron(np.diag(1.0 / alpha), np.eye(3))
    for i, j in ((i, j) for i in range(len(active)) for j in range(len(active)) if i != j):
        gap = sites.positions_bohr[active[i]] - sites.positions_bohr[active[j]]
        distance = np.linalg.norm(gap)
        v = sites.thole_damping * distance**3 / math.sqrt(alpha[i] * alpha[j])
        tensor = 3.0 * (1.0 - (1.0 + v) * math.exp(-v)) * np.outer(gap, gap) / distance**5
        tensor -= (1.0 - math.exp(-v)) * np.eye(3) / distance**3
        matrix[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = -tensor
    return active, matrix


def _polarization_energy(sites: PolarizableSiteField, fields: np.ndarray) -> float:
    """Return -E A^-1 E / 2, the energy after the dipoles relax in the given fields."""

    active, matrix = _response_matrix(sites)
    values = fields[active].ravel()
    return -0.5 * float(values @ np.linalg.solve(matrix, values))


def test_shift_needs_the_converged_state_and_its_site_model(monkeypatch) -> None:
    result = _bent_water(_SITES)
    # Move one electron from the highest occupied to the lowest empty orbital.
    donor, acceptor = result.rhf.mo_coefficients[:, 4:6].T
    delta = np.outer(acceptor, acceptor) - np.outer(donor, donor)
    change = np.einsum("maij,ij->ma", result.electric_field_integrals, delta)
    expected = _polarization_energy(_SITES, result.total_field_au + change) - _polarization_energy(
        _SITES, result.total_field_au
    )
    full = compute_state_specific_polarization_shift(
        result, delta, include_frozen_ground_shift=True
    )
    assert full == pytest.approx(expected, abs=1e-12)
    legacy = replace(result, site_model_fingerprint=None)
    assert (
        compute_state_specific_polarization_shift(legacy, delta, include_frozen_ground_shift=True)
        == full
    )

    # One step leaves dipoles that do not belong to the density. The number would be wrong.
    early = _bent_water(_SITES, max_iterations=1)
    assert not early.converged and not early.rhf.converged
    reorganization = compute_state_specific_polarization_shift(result, delta)
    stale = reorganization - float(np.sum(early.induced_dipoles_au * change))
    assert abs(stale - expected) > 1e-3

    for name in ("_as_real_f64_contiguous", "_PolarizableDipoleSolver"):
        monkeypatch.setattr(_pe_mod, name, lambda *_, **__: pytest.fail("work on a bad state"))
    plain = replace(result.rhf, polarizable=False)
    stiffer = replace(_SITES, polarizabilities_bohr3=1.01 * _SITES.polarizabilities_bohr3)
    edits = {
        "converged coupled reference": (
            early,
            replace(result, converged=False),
            replace(result, rhf=replace(result.rhf, converged=False)),
            replace(early, converged=True),
        ),
        "come from the coupled calculation": (replace(result, rhf=plain),),
        "different total energies": (replace(result, total_energy=result.total_energy + 1e-9),),
        "not the site model": (
            replace(result, polarizable_field=stiffer),
            replace(result, polarizable_field=replace(_SITES, thole_damping=0.4)),
            replace(result, polarizable_field=replace(_SITES, exclusion_groups=None)),
            replace(result, polarizable_field=replace(_SITES, charges=2.0 * _SITES.charges)),
            # An older result still knows its permanent charges.
            replace(legacy, polarizable_field=replace(_SITES, charges=2.0 * _SITES.charges)),
        ),
    }
    for message, results in edits.items():
        for edited in results:
            for frozen in (False, True):
                with pytest.raises(ValueError, match=message):
                    compute_state_specific_polarization_shift(
                        edited, delta, include_frozen_ground_shift=frozen
                    )


def test_state_without_a_field_or_a_response_is_still_checked() -> None:
    # Without a response all dipoles are zero, so they cannot reveal another polarizability.
    quiet = PolarizableSiteField(_SITES.positions_bohr, np.zeros(4), np.zeros(4))
    result = _bent_water(quiet)
    delta = np.zeros_like(result.rhf.density_matrix)
    assert compute_state_specific_polarization_shift(result, delta) == 0.0
    softer = replace(quiet, polarizabilities_bohr3=np.ones(4))
    with pytest.raises(ValueError, match="not the site model"):
        compute_state_specific_polarization_shift(replace(result, polarizable_field=softer), delta)
    with pytest.raises(ValueError, match="converged coupled reference"):
        compute_state_specific_polarization_shift(_bent_water(quiet, max_iterations=1), delta)


def _site_lattice(n_sites: int) -> tuple[PolarizableSiteField, np.ndarray]:
    """Return jittered sites 4 bohr apart, close enough to need the full stability check."""

    rng = np.random.default_rng(3)
    grid = np.stack(np.meshgrid(*[np.arange(4.0)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    positions = 4.0 * grid[:n_sites] + rng.normal(scale=0.2, size=(n_sites, 3))
    sites = PolarizableSiteField(positions, rng.normal(size=n_sites), np.full(n_sites, 3.0))
    return sites, 0.01 * rng.normal(size=(n_sites, 3))


def _peak_bytes(call) -> int:
    call()
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("direct", [True, False])
def test_one_request_covers_the_measured_response_workspace(monkeypatch, direct) -> None:
    sites, field = _site_lattice(60)
    # Only the sizes of this state matter. Its field integrals are plain numbers.
    delta = np.eye(20)
    water = _bent_water(PolarizableSiteField(np.zeros((0, 3)), np.zeros(0), np.zeros(0)))
    state = replace(
        water,
        rhf=replace(water.rhf, overlap_matrix=np.eye(20)),
        polarizable_field=sites,
        electric_field_integrals=1e-3 * np.ones((60, 3, 20, 20)),
        induced_dipoles_au=np.zeros((60, 3)),
        site_model_fingerprint=_pe_mod._site_model_fingerprint(sites),
    )
    requests: list[int] = []
    monkeypatch.setattr(
        _pe_mod._admission, "admit", lambda *, additional_bytes: requests.append(additional_bytes)
    )
    if not direct:
        # Nine tiles of 20 x 20 sites, a small stability basis and more than one CG step.
        monkeypatch.setattr(_pe_mod, "_DIRECT_SOLVE_MAX_SITES", 0)
        monkeypatch.setattr(_pe_mod, "_MATVEC_SCRATCH_CAP_BYTES", 256 * 20**2)
    calls = {
        "dipoles": lambda: solve_induced_dipoles(sites, field),
        "dipoles from a sequence": lambda: solve_induced_dipoles(sites, field.tolist()),
        "permanent field": lambda: compute_permanent_mm_field(sites),
        "shift": lambda: compute_state_specific_polarization_shift(state, delta),
    }
    for name, call in calls.items():
        requests.clear()
        peak = _peak_bytes(call)
        assert len(requests) == 2 and requests[0] == requests[1], name  # One for each call.
        assert peak <= requests[0] <= 1.7 * peak, (name, peak, requests[0])


def test_tiled_forecast_grows_with_the_sites_and_not_with_their_pairs() -> None:
    limit = _pe_mod._DIRECT_SOLVE_MAX_SITES
    forecast = _pe_mod._dipole_response_bytes
    assert forecast(limit, limit, "cpu") > 512 * limit**2 > forecast(limit + 1, limit + 1, "cpu")
    for backend in ("cpu", "mlx_fp32"):
        sizes = [forecast(n, n, backend) for n in (10_000, 20_000, 30_000)]
        assert sizes[2] - sizes[1] == sizes[1] - sizes[0] < 20_000 * 10_000
    # Without a response only vectors remain.
    assert forecast(30_000, 0, "cpu") == forecast(30_000, 0, "mlx_fp32") < 32 * 2**20


def test_denied_response_memory_stops_before_conversion_and_work(monkeypatch) -> None:
    sites, field = _site_lattice(6)
    result = _bent_water(_SITES)
    delta = np.zeros_like(result.rhf.density_matrix)

    def refuse(*_, **__):
        raise MemoryError("no room")

    def fail(*_, **__):
        pytest.fail("work after a refusal")

    monkeypatch.setattr(_pe_mod._admission, "admit", refuse)
    for name in (
        "_as_real_f64_copy",
        "_as_real_f64_contiguous",
        "_permanent_mm_field",
        "_build_dipole_response_matrix",
        "_scan_dipole_stability_cpu",
        "_scan_dipole_stability_mlx_fp32",
    ):
        monkeypatch.setattr(_pe_mod, name, fail)
    for limit in (512, 0):
        monkeypatch.setattr(_pe_mod, "_DIRECT_SOLVE_MAX_SITES", limit)
        for backend in ("cpu", "mlx_fp32"):
            with pytest.raises(MemoryError, match="no room"):
                solve_induced_dipoles(sites, field, backend=backend)
            with pytest.raises(MemoryError, match="no room"):
                compute_state_specific_polarization_shift(result, delta, backend=backend)
    with pytest.raises(MemoryError, match="no room"):
        compute_permanent_mm_field(sites)
    # A wrong shape is reported before any request.
    for wrong in (field[:5], field[:, :2], field[:5].tolist()):
        with pytest.raises(ValueError, match="external_field_at_sites must have shape"):
            solve_induced_dipoles(sites, wrong)
    for wrong in (delta[1:], delta[1:].tolist()):
        with pytest.raises(ValueError, match="delta_density_ao must have shape"):
            compute_state_specific_polarization_shift(result, wrong)


def test_coupled_scf_requests_the_response_with_its_own_arrays(monkeypatch) -> None:
    requests: list[int] = []

    def record(planned=None, *, additional_bytes):
        requests.append(additional_bytes)

    monkeypatch.setattr(_pe_mod._admission, "admit", record)
    empty = PolarizableSiteField(np.zeros((0, 3)), np.zeros(0), np.zeros(0))
    _bent_water(empty, max_iterations=2)
    alone = requests.copy()
    requests.clear()
    result = _bent_water(_SITES, max_iterations=2)
    short = requests.copy()
    requests.clear()
    _bent_water(_SITES, max_iterations=6, diis_space=2)
    # The RI build, the SCF with its response, and the field tensor. No step adds a request.
    assert len(short) == len(requests) == 3 and len(alone) == 2
    assert short[0] == alone[0]
    held = result.electric_field_integrals.nbytes + _pe_mod._FIELD_INT_SCRATCH_CAP_BYTES
    assert held <= short[1] - alone[1] < held + 2**20

    def refuse_scf(planned=None, *, additional_bytes):
        if additional_bytes == short[1]:
            raise MemoryError("no room")

    def fail(*_, **__):
        pytest.fail("work after a refusal")

    monkeypatch.setattr(_pe_mod._admission, "admit", refuse_scf)
    for name in ("compute_electric_field_integrals", "_permanent_mm_field", "_diagonalize_fock"):
        monkeypatch.setattr(_pe_mod, name, fail)
    with pytest.raises(MemoryError, match="no room"):
        _bent_water(_SITES, max_iterations=2)


def test_large_site_matrix_free_tiled_pcg_and_validation_guards() -> None:
    # Exercise n_pol > 512 automatic tiled Jacobi-PCG path on CPU float64.
    rng = np.random.default_rng(7)
    grid = np.array(
        [
            [6.0 * ix, 6.0 * iy, 6.0 * iz]
            for ix in range(9)
            for iy in range(10)
            for iz in range(6)
        ],
        dtype=np.float64,
    )
    n_sites = grid.shape[0]
    assert n_sites == 540
    alphas = rng.uniform(3.0, 8.0, size=n_sites)
    field = PolarizableSiteField(
        positions_bohr=grid,
        charges=np.zeros(n_sites, dtype=np.float64),
        polarizabilities_bohr3=alphas,
        thole_damping=0.39,
    )
    e_ext = rng.uniform(-0.05, 0.05, size=(n_sites, 3))
    mu = solve_induced_dipoles(field, e_ext, tol=1e-11, max_iter=200, backend="cpu")
    assert mu.shape == (n_sites, 3)
    assert np.all(np.isfinite(mu))
    # Verify exact linear-system residual and positive polarization energy.
    t_mu = _tiled_dipole_matvec_cpu(grid, np.sqrt(alphas), 0.39, mu)
    residual = mu / alphas[:, None] - t_mu - e_ext
    assert float(np.linalg.norm(residual)) / float(np.linalg.norm(e_ext)) < 1e-11
    assert float(np.sum(mu * e_ext)) > 0.0

    # Empty field matches gas-phase RI-RHF cleanly.
    system = _water_system()
    basis = load_basis(system, "sto-3g")
    cfg = RHFConfig(backend="cpu", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    empty_field = PolarizableSiteField.from_positions([], [], [])
    pol_empty = run_polarizable_ri_rhf(
        system, basis, polarizable_field=empty_field, rhf_config=cfg
    )
    gas_rhf = run_ri_rhf(system, basis, config=cfg)
    assert abs(pol_empty.total_energy - gas_rhf.total_energy) < 1e-12
    assert pol_empty.polarization_energy == 0.0

    # Validation guards.
    with pytest.raises(ValueError, match="nonnegative"):
        PolarizableSiteField(
            positions_bohr=np.zeros((1, 3)),
            charges=np.zeros(1),
            polarizabilities_bohr3=np.array([-1.0]),
        )
    with pytest.raises(ValueError, match="positive"):
        PolarizableSiteField(
            positions_bohr=np.zeros((1, 3)),
            charges=np.zeros(1),
            polarizabilities_bohr3=np.array([1.0]),
            thole_damping=0.0,
        )
    coinc_field = PolarizableSiteField(
        positions_bohr=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        charges=np.array([0.0, 0.0]),
        polarizabilities_bohr3=np.array([5.0, 5.0]),
    )
    with pytest.raises(ValueError, match="coincident"):
        solve_induced_dipoles(coinc_field, np.ones((2, 3)), backend="cpu")


@pytest.mark.gpu
def test_solve_induced_dipoles_mlx_fp32_parity_and_cache_limit_restoration() -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    rng = np.random.default_rng(123)
    n_sites = 32
    grid = np.array(
        [
            [4.5 * ix, 4.5 * iy, 4.5 * iz]
            for ix in range(4)
            for iy in range(4)
            for iz in range(2)
        ],
        dtype=np.float64,
    )
    positions = grid + rng.uniform(-0.3, 0.3, size=(n_sites, 3))
    charges = rng.uniform(-0.5, 0.5, size=n_sites)
    alphas = rng.uniform(3.0, 9.0, size=n_sites)
    field = PolarizableSiteField(positions, charges, alphas, thole_damping=0.39)
    e_ext = rng.uniform(-0.1, 0.1, size=(n_sites, 3))

    mu_cpu = solve_induced_dipoles(field, e_ext, tol=1e-12, backend="cpu")

    sentinel_limit = 128 << 20
    orig_limit = mx.set_cache_limit(sentinel_limit)
    try:
        mu_gpu = solve_induced_dipoles(field, e_ext, tol=1e-5, backend="mlx_fp32")
        after_limit = mx.set_cache_limit(sentinel_limit)
        assert after_limit == sentinel_limit
    finally:
        mx.set_cache_limit(orig_limit)

    np.testing.assert_allclose(mu_gpu, mu_cpu, atol=1e-4, rtol=1e-4)


def test_pcg_catastrophe_guard_catches_zero_orthogonal_and_collective_modes() -> None:
    """Iterative PCG must fail closed on indefinite A regardless of E_pol direction."""

    # 1. Two-site z-aligned catastrophe fails closed under zero field and perpendicular x-field.
    pos2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64)
    alpha2 = np.array([10.0, 10.0], dtype=np.float64)
    for e_vec in (
        np.zeros((2, 3), dtype=np.float64),
        np.array([[0.15, 0.0, 0.0], [0.15, 0.0, 0.0]], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="polarization catastrophe"):
            _solve_pcg(
                pos2, alpha2, 10.0, e_vec, tol=1e-11, max_iter=100, backend="cpu"
            )

    # 2. Small-r antisymmetric perpendicular catastrophe (thole_a = 1.5, 3*f_t - f_e < 0
    # while alpha * f_e / r^3 > 1) fails closed on both direct Cholesky and PCG.
    pos_perp = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]], dtype=np.float64)
    field_perp = PolarizableSiteField(
        pos_perp, np.zeros(2), alpha2, thole_damping=1.5
    )
    with pytest.raises(ValueError, match="polarization catastrophe"):
        solve_induced_dipoles(field_perp, np.zeros((2, 3)), backend="cpu")
    with pytest.raises(ValueError, match="polarization catastrophe"):
        _solve_pcg(
            pos_perp, alpha2, 1.5, np.zeros((2, 3)), tol=1e-11, max_iter=100, backend="cpu"
        )

    # 3. Three-site collinear collective catastrophe where every individual pair is stable
    # (||D_mn||_2 < 1) yet collective min_eig(S) < 0 fails closed even for orthogonal E_pol.
    sep = 2.95
    pos3 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, sep], [0.0, 0.0, 2.0 * sep]], dtype=np.float64)
    alpha3 = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    fe3, ft3 = thole_damping_factors(sep, 10.0, 10.0, thole_damping=10.0)
    assert 10.0 * (3.0 * float(ft3) - float(fe3)) / (sep**3) < 1.0
    for e3 in (
        np.zeros((3, 3), dtype=np.float64),
        np.array([[0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="polarization catastrophe"):
            _solve_pcg(
                pos3, alpha3, 10.0, e3, tol=1e-11, max_iter=100, backend="cpu"
            )

    # 4. Hidden collective 3-site catastrophe embedded in a > 512-site system (auto PCG path)
    # fails closed under an orthogonal x-polarized field.
    rng = np.random.default_rng(19)
    grid = np.array(
        [
            [6.0 * ix, 6.0 * iy, 6.0 * iz]
            for ix in range(9)
            for iy in range(10)
            for iz in range(6)
        ],
        dtype=np.float64,
    )
    alphas_540 = rng.uniform(3.0, 8.0, size=540)
    grid[:3] = pos3 + np.array([400.0, 400.0, 400.0])
    alphas_540[:3] = 10.0
    e_orth = np.zeros((540, 3), dtype=np.float64)
    e_orth[:, 0] = 0.05
    with pytest.raises(ValueError, match="polarization catastrophe"):
        solve_induced_dipoles(
            PolarizableSiteField(grid, np.zeros(540), alphas_540, thole_damping=10.0),
            e_orth,
            tol=1e-11,
            max_iter=100,
            backend="cpu",
        )


def _trio_min_eigenvalue(sep: float) -> float:
    fe, ft = thole_damping_factors(
        np.array([sep, 2.0 * sep]), 10.0, 10.0, thole_damping=10.0
    )
    near, far = 10.0 * (3.0 * ft - fe) / np.array([sep, 2.0 * sep]) ** 3
    s_par = np.array([[1.0, -near, -far], [-near, 1.0, -near], [-far, -near, 1.0]])
    return float(np.linalg.eigvalsh(s_par)[0])


def _trio_separation(min_eigenvalue: float) -> float:
    """Return the collinear trio spacing whose scaled response has this minimum."""

    lo, hi = 2.0, 4.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _trio_min_eigenvalue(mid) < min_eigenvalue:
            lo = mid
        else:
            hi = mid
    return hi


def _near_singular_trios(
    first_min_eigenvalue: float, others: tuple[float, float]
) -> PolarizableSiteField:
    """Build 200 isolated trios whose near-singular modes crowd the spectrum edge."""

    rng = np.random.default_rng(5)
    targets = [first_min_eigenvalue, *rng.uniform(*others, size=199)]
    pos = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, sep], [0.0, 0.0, 2.0 * sep]])
        + 300.0 * np.array([i % 6, (i // 6) % 6, i // 36])
        for i, sep in enumerate(_trio_separation(t) for t in targets)
    ]
    return PolarizableSiteField(
        np.concatenate(pos), np.zeros(600), np.full(600, 10.0), thole_damping=10.0
    )


def test_iterative_guard_does_not_certify_unconverged_or_near_singular_matrices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-field solves have no CG curvature check, so only the certificate protects them."""

    zero = np.zeros((600, 3), dtype=np.float64)

    # The unstable mode at -1e-4 hides behind 199 stable modes from 1e-3 to 0.05, so the
    # smallest Ritz value is still positive after 48 steps.
    with pytest.raises(ValueError, match="polarization catastrophe"):
        solve_induced_dipoles(_near_singular_trios(-1.0e-4, (1.0e-3, 0.05)), zero, backend="cpu")

    # A crowded but stable spectrum is accepted.
    stable = _near_singular_trios(0.02, (0.02, 0.2))
    np.testing.assert_array_equal(
        solve_induced_dipoles(stable, zero, backend="cpu"), zero
    )

    # Running out of steps rejects the matrix instead of silently accepting it.
    monkeypatch.setattr(_pe_mod, "_LANCZOS_MAX_STEPS", 8)
    with pytest.raises(ValueError, match="too close to singular to certify"):
        solve_induced_dipoles(stable, zero, backend="cpu")


def test_small_r_reduced_thole_kernels_and_fp32_coordinate_centering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Small-r Thole pairs stay finite and accurate in FP64 and centered MLX FP32."""

    # 1. FP64 extreme small-r (1e-62 Bohr where r^5 underflows) matches exact r -> 0 limit.
    pos_tiny64 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1e-62]], dtype=np.float64)
    alpha2 = np.array([10.0, 10.0], dtype=np.float64)
    field_tiny64 = PolarizableSiteField(
        pos_tiny64, np.array([-0.5, 0.5]), alpha2, thole_damping=0.39
    )
    e_z = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.1]], dtype=np.float64)
    expected_lim = (10.0 / (1.0 + 0.39)) * 0.1
    mu_direct = solve_induced_dipoles(field_tiny64, e_z, backend="cpu")
    mu_pcg = _solve_pcg(
        pos_tiny64, alpha2, 0.39, e_z, tol=1e-12, max_iter=100, backend="cpu"
    )
    e_perm = compute_permanent_mm_field(field_tiny64)
    assert np.all(np.isfinite(mu_direct))
    assert np.all(np.isfinite(mu_pcg))
    assert np.all(np.isfinite(e_perm))
    np.testing.assert_allclose(mu_direct[:, 2], expected_lim, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(mu_pcg[:, 2], expected_lim, atol=1e-12, rtol=1e-12)

    # Large-r v -> inf in thole_damping_factors yields exact (1.0, 1.0) without NaN.
    fe_inf, ft_inf = thole_damping_factors(1e110, 10.0, 10.0, thole_damping=0.39)
    assert float(fe_inf) == 1.0 and float(ft_inf) == 1.0

    # 2. MLX FP32 reduced kernels on mx.cpu stream (no Metal GPU contention):
    # r = 1e-8 Bohr (< 1.24e-8 where 1/r^5 overflows FP32) and v in [0.005, 0.3] accuracy.
    with mx.stream(mx.cpu):
        vs_f64 = np.logspace(-3, -0.5, 64, dtype=np.float64)
        rs_f64 = np.cbrt(vs_f64 * 10.0 / 0.39)
        r2_m = mx.array((rs_f64**2).astype(np.float32), dtype=mx.float32)
        r_m = mx.sqrt(r2_m)
        isa_m = mx.full(r2_m.shape, np.float32(0.1), dtype=mx.float32)
        fe_r3_m, ft3_r5_m = _thole_reduced_kernels_mlx_fp32(r2_m, r_m, isa_m, 0.39, None)
        mx.eval(fe_r3_m, ft3_r5_m)
        fe_ref, ft_ref = thole_damping_factors(rs_f64, 10.0, 10.0, thole_damping=0.39)
        rel_fe = np.max(
            np.abs(np.asarray(fe_r3_m, dtype=np.float64) * (rs_f64**3) - fe_ref) / fe_ref
        )
        rel_ft = np.max(
            np.abs(np.asarray(ft3_r5_m, dtype=np.float64) * (rs_f64**5) / 3.0 - ft_ref) / ft_ref
        )
        assert rel_fe < 5e-6
        assert rel_ft < 5e-6

    # 3. Exercise full mlx_fp32 solver code path on mx.cpu stream via monkeypatch:
    # shifted origin (1e5 Bohr) + r = 1e-8 Bohr SPD pair succeeds without NaN or false catastrophe.
    orig_stream = mx.stream
    monkeypatch.setattr(_pe_mod.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(_pe_mod.mx, "set_cache_limit", lambda limit: limit)
    monkeypatch.setattr(_pe_mod.mx, "stream", lambda _dev: orig_stream(mx.cpu))
    monkeypatch.setattr(_pe_mod, "_gpu_gemm_fp32_nn", lambda a, b: mx.matmul(a, b))

    pos_shifted = np.array(
        [[1.0e5, -2.0e5, 3.0e5], [1.0e5, -2.0e5, 3.0e5 + 1.0e-8]],
        dtype=np.float64,
    )
    field_shifted = PolarizableSiteField(pos_shifted, np.zeros(2), alpha2, thole_damping=0.39)
    mu_fp32_shifted = solve_induced_dipoles(field_shifted, e_z, tol=1e-5, backend="mlx_fp32")
    assert np.all(np.isfinite(mu_fp32_shifted))
    np.testing.assert_allclose(mu_fp32_shifted[:, 2], expected_lim, atol=1e-5, rtol=1e-5)

    # Catastrophe guard on mlx_fp32 path also catches orthogonal-field 2-site and 3-site modes.
    pos2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="polarization catastrophe"):
        _solve_pcg(
            pos2,
            alpha2,
            10.0,
            np.array([[0.15, 0.0, 0.0], [0.15, 0.0, 0.0]], dtype=np.float64),
            tol=1e-5,
            max_iter=100,
            backend="mlx_fp32",
        )
    sep = 2.95
    pos3 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, sep], [0.0, 0.0, 2.0 * sep]], dtype=np.float64)
    with pytest.raises(ValueError, match="polarization catastrophe"):
        _solve_pcg(
            pos3,
            np.array([10.0, 10.0, 10.0]),
            10.0,
            np.array([[0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64),
            tol=1e-5,
            max_iter=100,
            backend="mlx_fp32",
        )


def test_variational_polarization_energy_and_scf_solver_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify O(tol^2) variational energy, single Cholesky per SCF, and FP32 warm-start."""

    # 1. Variational energy 0.5 * mu.(A mu) - mu.E is O(tol^2) accurate vs O(tol) for -0.5 * mu.E.
    rng = np.random.default_rng(7)
    n = 24
    grid = np.array(
        [[4.2 * ix, 4.2 * iy, 4.2 * iz] for ix in range(3) for iy in range(4) for iz in range(2)],
        dtype=np.float64,
    )
    pos = grid + rng.uniform(-0.3, 0.3, size=(n, 3))
    alpha = rng.uniform(3.0, 9.0, size=n)
    e_ext = rng.uniform(-0.1, 0.1, size=(n, 3))

    direct_solver = _PolarizableDipoleSolver(pos, alpha, 0.39, backend="cpu", force_pcg=False)
    _, e_exact = direct_solver.solve(e_ext, tol=1e-13, max_iter=200)
    direct_solver.close()

    pcg_solver = _PolarizableDipoleSolver(pos, alpha, 0.39, backend="cpu", force_pcg=True)
    mu_loose, e_var_loose = pcg_solver.solve(e_ext, tol=1e-3, max_iter=200)
    pcg_solver.close()

    e_nonvar_loose = -0.5 * float(np.sum(mu_loose * e_ext))
    err_nonvar = abs(e_nonvar_loose - e_exact)
    err_var = abs(e_var_loose - e_exact)
    assert err_nonvar > 1e-6
    assert err_var < 0.02 * err_nonvar

    # 2. run_polarizable_ri_rhf factorizes Cholesky exactly once across all SCF iterations.
    system = _water_system()
    basis = load_basis(system, "sto-3g")
    field = PolarizableSiteField(
        positions_bohr=np.array(
            [[0.0, 5.2, 0.4], [1.4, 6.2, -0.3], [-4.8, -1.5, 2.0]], dtype=np.float64
        ),
        charges=np.array([-0.7, 0.35, 0.35], dtype=np.float64),
        polarizabilities_bohr3=np.array([8.0, 3.0, 6.5], dtype=np.float64),
        thole_damping=0.39,
    )
    factor_calls = 0
    solve_calls = 0
    orig_factor = scipy.linalg.cho_factor
    orig_solve = scipy.linalg.cho_solve

    def _spy_factor(*args, **kwargs):
        nonlocal factor_calls
        factor_calls += 1
        return orig_factor(*args, **kwargs)

    def _spy_solve(*args, **kwargs):
        nonlocal solve_calls
        solve_calls += 1
        return orig_solve(*args, **kwargs)

    monkeypatch.setattr(_pe_mod.scipy.linalg, "cho_factor", _spy_factor)
    monkeypatch.setattr(_pe_mod.scipy.linalg, "cho_solve", _spy_solve)
    res_cpu = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=field,
        rhf_config=RHFConfig(backend="cpu", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10),
    )
    assert res_cpu.converged
    assert res_cpu.iterations >= 3
    assert factor_calls == 1
    assert solve_calls == res_cpu.iterations

    # 3. SCF with dipole_backend="mlx_fp32" (on mx.cpu stream via monkeypatch):
    # keeps GPU site tensors resident once, warm-starts PCG across SCF steps, and respects
    # _METAL_FP32_CG_TOL_FLOOR in mu_conv_tol so SCF converges cleanly even when dipole_tol=1e-11.
    orig_stream = mx.stream
    monkeypatch.setattr(_pe_mod.scipy.linalg, "cho_factor", orig_factor)
    monkeypatch.setattr(_pe_mod.scipy.linalg, "cho_solve", orig_solve)
    monkeypatch.setattr(_pe_mod.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(_pe_mod.mx, "set_cache_limit", lambda limit: limit)
    monkeypatch.setattr(_pe_mod.mx, "stream", lambda _dev: orig_stream(mx.cpu))
    monkeypatch.setattr(_pe_mod, "_gpu_gemm_fp32_nn", lambda a, b: mx.matmul(a, b))

    init_calls = 0
    matvec_calls_per_step: list[int] = []
    cur_step_mv = 0
    orig_init = _PolarizableDipoleSolver.__init__
    orig_solve_method = _PolarizableDipoleSolver.solve
    orig_gpu_mv = _pe_mod._tiled_dipole_matvec_mlx_fp32

    def _spy_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    def _spy_gpu_mv(*args, **kwargs):
        nonlocal cur_step_mv
        cur_step_mv += 1
        return orig_gpu_mv(*args, **kwargs)

    def _spy_solver_solve(self, *args, **kwargs):
        nonlocal cur_step_mv
        cur_step_mv = 0
        out = orig_solve_method(self, *args, **kwargs)
        matvec_calls_per_step.append(cur_step_mv)
        return out

    monkeypatch.setattr(_PolarizableDipoleSolver, "__init__", _spy_init)
    monkeypatch.setattr(_PolarizableDipoleSolver, "solve", _spy_solver_solve)
    monkeypatch.setattr(_pe_mod, "_tiled_dipole_matvec_mlx_fp32", _spy_gpu_mv)

    res_fp32 = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=field,
        rhf_config=RHFConfig(backend="cpu", energy_tol=1e-8, density_tol=1e-7, grad_tol=1e-7),
        dipole_tol=1e-11,
        dipole_backend="mlx_fp32",
    )
    assert res_fp32.converged
    assert init_calls == 1
    assert len(matvec_calls_per_step) == res_fp32.iterations
    # Near SCF convergence, warm-starting converges in a single verification matvec.
    assert matvec_calls_per_step[-1] <= matvec_calls_per_step[0]
    assert matvec_calls_per_step[-1] == 1
    assert abs(res_fp32.total_energy - res_cpu.total_energy) < 1e-6


@pytest.mark.gpu
def test_mlx_fp32_small_r_shifted_coords_and_catastrophe_guard_on_metal() -> None:
    """Verify small-r FP32 safety, coordinate centering, and catastrophe guard on Metal."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    alpha2 = np.array([10.0, 10.0], dtype=np.float64)
    e_z = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.1]], dtype=np.float64)
    pos_shifted = np.array(
        [[1.0e5, -2.0e5, 3.0e5], [1.0e5, -2.0e5, 3.0e5 + 1.0e-8]],
        dtype=np.float64,
    )
    field_shifted = PolarizableSiteField(pos_shifted, np.zeros(2), alpha2, thole_damping=0.39)
    expected_lim = (10.0 / (1.0 + 0.39)) * 0.1

    mu_gpu = solve_induced_dipoles(field_shifted, e_z, tol=1e-5, backend="mlx_fp32")
    assert np.all(np.isfinite(mu_gpu))
    np.testing.assert_allclose(mu_gpu[:, 2], expected_lim, atol=1e-5, rtol=1e-5)

    # Catastrophe guard on real Metal GPU for zero-field and orthogonal-field pairs and 3-site mode.
    pos2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]], dtype=np.float64)
    field_cat2 = PolarizableSiteField(pos2, np.zeros(2), alpha2, thole_damping=10.0)
    for e_vec in (
        np.zeros((2, 3), dtype=np.float64),
        np.array([[0.15, 0.0, 0.0], [0.15, 0.0, 0.0]], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="polarization catastrophe"):
            solve_induced_dipoles(field_cat2, e_vec, tol=1e-5, backend="mlx_fp32")

    sep = 2.95
    pos3 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, sep], [0.0, 0.0, 2.0 * sep]], dtype=np.float64)
    field_cat3 = PolarizableSiteField(
        pos3, np.zeros(3), np.array([10.0, 10.0, 10.0]), thole_damping=10.0
    )
    with pytest.raises(ValueError, match="polarization catastrophe"):
        solve_induced_dipoles(
            field_cat3,
            np.array([[0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64),
            tol=1e-5,
            backend="mlx_fp32",
        )

    # Coupled SCF with resident warm-started Metal FP32 solver converges cleanly.
    system = _water_system()
    basis = load_basis(system, "sto-3g")
    field = PolarizableSiteField(
        positions_bohr=np.array(
            [[0.0, 5.2, 0.4], [1.4, 6.2, -0.3], [-4.8, -1.5, 2.0]], dtype=np.float64
        ),
        charges=np.array([-0.7, 0.35, 0.35], dtype=np.float64),
        polarizabilities_bohr3=np.array([8.0, 3.0, 6.5], dtype=np.float64),
        thole_damping=0.39,
    )
    res_cpu = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=field,
        rhf_config=RHFConfig(backend="cpu", energy_tol=1e-10, density_tol=1e-9, grad_tol=1e-9),
    )
    res_gpu = run_polarizable_ri_rhf(
        system,
        basis,
        polarizable_field=field,
        rhf_config=RHFConfig(backend="cpu", energy_tol=1e-8, density_tol=1e-7, grad_tol=1e-7),
        dipole_tol=1e-11,
        dipole_backend="mlx_fp32",
    )
    assert res_gpu.converged
    assert abs(res_gpu.total_energy - res_cpu.total_energy) < 1e-6


@pytest.mark.gpu
def test_mlx_fp32_multi_tile_scratch_stays_within_documented_cap() -> None:
    """Keep one tile of Metal scratch in flight when sites span several tiles."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    tile = int(math.sqrt(_pe_mod._MATVEC_SCRATCH_CAP_BYTES / 256.0))
    n_pol = 3 * tile
    side = math.ceil(n_pol ** (1.0 / 3.0))
    grid = 6.0 * np.stack(np.unravel_index(np.arange(n_pol), (side,) * 3), axis=1)
    alpha = np.full(n_pol, 6.0)
    e_ext = np.random.default_rng(3).uniform(-0.05, 0.05, size=(n_pol, 3))

    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    solver = _PolarizableDipoleSolver(grid, alpha, 0.39, backend="mlx_fp32")
    try:
        mu_gpu, _ = solver.solve(e_ext, tol=1e-5, max_iter=100)
        # Peak active memory excludes the cache, so check the bounded cache separately.
        assert mx.get_peak_memory() - base <= _pe_mod._MATVEC_SCRATCH_CAP_BYTES
        assert mx.get_cache_memory() <= _pe_mod._POL_METAL_CACHE_LIMIT_BYTES
    finally:
        solver.close()
    mu_cpu = _solve_pcg(grid, alpha, 0.39, e_ext, tol=1e-11, max_iter=100, backend="cpu")
    np.testing.assert_allclose(mu_gpu, mu_cpu, rtol=0.0, atol=2e-5 * np.max(np.abs(mu_cpu)))


def _permanent_integrals(system: MolecularSystem, sites: PolarizableSiteField, **options):
    defaults = {"point_charges": sites.to_point_charge_field(), "aux_basis": "def2-svp-jkfit"}
    return build_ri_integrals(system, "sto-3g", **(defaults | options))


def _relaxed_curvature(result, integrals, direction, *, opposite: bool) -> float:
    """Differentiate the energy of rotated orbitals, with new dipoles at every rotation."""

    rhf = result.rhf
    n_occ = rhf.n_occ
    outside = result.total_field_au - np.einsum(
        "maij,ij->ma", result.electric_field_integrals, rhf.density_matrix
    )
    generator = np.zeros((rhf.n_mo, rhf.n_mo))
    generator[:n_occ, n_occ:] = direction
    generator[n_occ:, :n_occ] = -direction.T

    def energy(step: float) -> float:
        densities = []
        for sign in (1.0, -1.0 if opposite else 1.0):
            occupied = (rhf.mo_coefficients @ scipy.linalg.expm(sign * step * generator))[:, :n_occ]
            densities.append(occupied @ occupied.T)
        total = densities[0] + densities[1]
        coulomb = np.einsum("pij,ij->p", integrals.b_tensor, total)
        value = np.sum(total * (integrals.kinetic + integrals.nuclear)) + 0.5 * coulomb @ coulomb
        for density in densities:
            half = integrals.b_tensor @ density
            value -= 0.5 * np.einsum("pij,pji->", half, half)
        fields = outside + np.einsum("maij,ij->ma", result.electric_field_integrals, total)
        return float(value) + _polarization_energy(result.polarizable_field, fields)

    def second(step: float) -> float:
        return (energy(step) - 2.0 * energy(0.0) + energy(-step)) / step**2

    return (4.0 * second(2e-3) - second(4e-3)) / 3.0


@pytest.mark.parametrize(
    ("polarizability", "singlet"), [(0.0, 1.12837124), (0.25, 0.65022735), (4.0, -6.52193088)]
)
def test_relaxing_dipoles_change_stability_without_a_dipole(polarizability, singlet) -> None:
    system = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]], unit="bohr"
    )
    site = PolarizableSiteField(np.zeros((1, 3)), np.zeros(1), np.array([polarizability]))
    integrals = _permanent_integrals(system, site)
    config = RHFConfig(backend="cpu", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    fixed = run_rhf(integrals, config=config)
    result = run_polarizable_ri_rhf(
        system,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        polarizable_field=site,
        rhf_config=config,
        initial_density=fixed.density_matrix,
    )
    # The state of fixed charges is stationary with the site too. Only its curvature differs.
    assert np.max(np.abs(result.induced_dipoles_au)) < 1e-12
    np.testing.assert_allclose(result.rhf.fock_matrix, fixed.fock_matrix, atol=1e-12)

    found = analyze_rhf_stability(result, integrals)
    values = {name: channel.min_eigenvalue for name, channel in found.items()}
    assert values["rhf_internal_singlet"] == pytest.approx(singlet, abs=1e-7)
    assert values["rhf_to_uhf_triplet"] == pytest.approx(0.40371871, abs=1e-7)
    assert found["rhf_internal_singlet"].is_stable is (singlet > 0.0)
    for name, opposite in (("rhf_internal_singlet", False), ("rhf_to_uhf_triplet", True)):
        curvature = _relaxed_curvature(result, integrals, np.ones((1, 1)), opposite=opposite)
        assert curvature / 4.0 == pytest.approx(values[name], abs=1e-6)


def test_coupled_stability_matches_a_dense_matrix_and_relaxed_energies() -> None:
    result = _bent_water(_SITES)
    integrals = _permanent_integrals(_WATER, _SITES)
    rhf = result.rhf
    n_occ, n_virt = rhf.n_occ, rhf.n_mo - rhf.n_occ
    occupied, empty = rhf.mo_coefficients[:, :n_occ], rhf.mo_coefficients[:, n_occ:]
    oo, ov, vv = (
        np.einsum("pmn,mi,nj->pij", integrals.b_tensor, left, right)
        for left, right in ((occupied, occupied), (occupied, empty), (empty, empty))
    )
    gaps = (rhf.orbital_energies[None, n_occ:] - rhf.orbital_energies[:n_occ, None]).ravel()
    size = n_occ * n_virt
    exchange = np.einsum("pij,pab->iajb", oo, vv) + np.einsum("pib,pja->iajb", ov, ov)
    triplet = np.diag(gaps) - exchange.reshape(size, size)
    active, matrix = _response_matrix(_SITES)
    projected = np.einsum(
        "maij,ib,jc->mabc", result.electric_field_integrals[active], occupied, empty
    ).reshape(3 * active.size, size)
    response = 4.0 * projected.T @ np.linalg.solve(matrix, projected)
    singlet = triplet + 4.0 * np.einsum("pia,pjb->iajb", ov, ov).reshape(size, size) - response

    dense = {"rhf_internal_singlet": singlet, "rhf_to_uhf_triplet": triplet}
    found = analyze_rhf_stability(result, integrals, n_roots=2, tol=1e-9)
    rng = np.random.default_rng(20261227)
    normal = rng.standard_normal(size)
    directions = (np.linalg.eigh(response)[1][:, -1], normal / np.linalg.norm(normal))
    for name, expected in dense.items():
        product, diagonal = build_rhf_stability_hvp(result, integrals, channel=name)
        applied = np.stack([product(unit) for unit in np.eye(size)])
        np.testing.assert_allclose(applied, expected, atol=1e-11)
        np.testing.assert_allclose(applied, applied.T, atol=1e-12)
        np.testing.assert_allclose(diagonal, np.diag(expected), atol=1e-11)
        np.testing.assert_allclose(
            found[name].lowest_eigenvalues, np.linalg.eigvalsh(expected)[:2], atol=1e-9
        )
        for direction in directions:
            curvature = _relaxed_curvature(
                result,
                integrals,
                direction.reshape(n_occ, n_virt),
                opposite=name == "rhf_to_uhf_triplet",
            )
            assert curvature / 4.0 == pytest.approx(direction @ expected @ direction, abs=1e-6)
    # Without the response the first direction would be off by far more than the tolerance.
    assert directions[0] @ response @ directions[0] > 1e-3


def test_coupled_stability_without_polarizabilities_is_the_ordinary_one() -> None:
    inert = replace(_SITES, polarizabilities_bohr3=np.zeros(4))
    integrals = _permanent_integrals(_WATER, inert)
    result = _bent_water(inert)
    ordinary = replace(result.rhf, polarizable=False)
    assert analyze_rhf_stability(result, integrals) == analyze_rhf_stability(ordinary, integrals)
    nothing = PolarizableSiteField(np.zeros((0, 3)), np.zeros(0), np.zeros(0))
    vacuum = _permanent_integrals(_WATER, nothing)
    isolated = _bent_water(nothing)
    assert analyze_rhf_stability(isolated, vacuum) == analyze_rhf_stability(
        replace(isolated.rhf, polarizable=False), vacuum
    )


def test_coupled_stability_refuses_other_problems_before_any_work(monkeypatch) -> None:
    result = _bent_water(_SITES)
    integrals = _permanent_integrals(_WATER, _SITES)
    softer = replace(_SITES, polarizabilities_bohr3=0.5 * _SITES.polarizabilities_bohr3)
    moved = MolecularSystem.from_positions(
        _WATER.symbols, _WATER.positions_bohr + 0.01, unit="bohr"
    )
    rejected = (
        ("complete PolarizableRHFResult", result.rhf, integrals),
        ("converged coupled reference", _bent_water(_SITES, max_iterations=1), integrals),
        ("not the site model", replace(result, polarizable_field=softer), integrals),
        ("does not record its site model", replace(result, site_model_fingerprint=None), integrals),
        ("dipole_backend='cpu'", replace(result, dipole_backend="mlx_fp32"), integrals),
        (
            "float64 SCF",
            replace(result, rhf=replace(result.rhf, backend_used="mlx_fp32")),
            integrals,
        ),
        ("float64 integrals", result, replace(integrals, eri_precision="fp32")),
        ("match", result, _permanent_integrals(_WATER, _SITES, point_charges=None)),
        (
            "do not fit the sites",
            replace(result, electric_field_integrals=result.electric_field_integrals[:3]),
            integrals,
        ),
        ("match", result, _permanent_integrals(moved, _SITES)),
        ("match", result, _permanent_integrals(_WATER, _SITES, aux_basis="def2-svp-rifit")),
    )
    def fail(*_, **__):
        pytest.fail("work before the checks")

    monkeypatch.setattr(_pe_mod, "_orbital_response_factor", fail)
    monkeypatch.setattr(_stability_mod, "_build_spin_mo_blocks", fail)
    for message, state, factors in rejected:
        for call in (analyze_rhf_stability, build_rhf_stability_hvp):
            with pytest.raises(ValueError, match=message):
                call(state, factors)
    with monkeypatch.context() as patch:
        patch.setattr(_pe_mod, "_DIRECT_SOLVE_MAX_SITES", 2)
        with pytest.raises(ValueError, match="polarizable sites"):
            analyze_rhf_stability(result, integrals)

    def refuse(*_, **__):
        raise MemoryError("no room")

    monkeypatch.setattr(_pe_mod._admission, "admit", refuse)
    for call in (analyze_rhf_stability, build_rhf_stability_hvp):
        with pytest.raises(MemoryError, match="no room"):
            call(result, integrals)


def test_ordinary_stability_does_not_need_the_embedding_module() -> None:
    code = """
import sys
import numpy as np

NAME = "mlx_atomistic.qc.polarizable_embedding"

class Broken:
    def find_spec(self, name, path=None, target=None):
        if name == NAME:
            raise ImportError("embedding is broken")

broken = Broken()
sys.meta_path.insert(0, broken)
from mlx_atomistic import qc

config = qc.RHFConfig(backend="cpu", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)

def molecule(symbols, positions):
    system = qc.MolecularSystem.from_positions(symbols, positions, unit="bohr")
    ri = qc.build_ri_integrals(system, "sto-3g", aux_basis="def2-svp-jkfit")
    return system, ri

h2, ri = molecule(["H", "H"], [[0, 0, -0.7], [0, 0, 0.7]])
rhf = qc.run_rhf(ri, config=config)
found = qc.analyze_rhf_stability(rhf, ri)["rhf_internal_singlet"]
assert abs(found.min_eigenvalue - 1.12837124) < 1e-7
qc.build_rhf_stability_hvp(rhf, ri)[0](np.ones(1))
assert qc.analyze_uhf_stability(qc.run_uhf(ri, spin=0), ri).converged
qc.analyze_rks_stability
_, helium = molecule(["He"], [[0, 0, 0]])
empty = qc.analyze_rhf_stability(qc.run_rhf(helium, config=config), helium)
assert all(channel.lowest_eigenvalues.size == 0 for channel in empty.values())
try:
    qc.analyze_rhf_stability("no result", ri)
except ValueError:
    assert NAME not in sys.modules
else:
    raise AssertionError("a string was accepted")

# The same process can use the module once it works.
sys.meta_path.remove(broken)
site = qc.PolarizableSiteField(np.zeros((1, 3)), np.zeros(1), np.array([0.25]))
coupled = qc.run_polarizable_ri_rhf(
    h2, "sto-3g", aux_basis="def2-svp-jkfit", polarizable_field=site, rhf_config=config
)
charged = qc.build_ri_integrals(
    h2, "sto-3g", aux_basis="def2-svp-jkfit", point_charges=site.to_point_charge_field()
)
found = qc.analyze_rhf_stability(coupled, charged)["rhf_internal_singlet"]
assert abs(found.min_eigenvalue - 0.65022735) < 1e-7
"""
    done = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr


def test_coupled_stability_factors_once_and_requests_its_peak(monkeypatch) -> None:
    result = _bent_water(_SITES)
    integrals = _permanent_integrals(_WATER, _SITES)
    requests: list[int] = []
    built: list[int] = []
    build = _pe_mod._build_dipole_response_matrix

    def count(positions, *args):
        built.append(len(positions))
        return build(positions, *args)

    monkeypatch.setattr(
        _pe_mod._admission,
        "admit",
        lambda *, additional_bytes, refresh=False: requests.append(additional_bytes),
    )
    monkeypatch.setattr(_pe_mod, "_build_dipole_response_matrix", count)
    peak = _peak_bytes(lambda: analyze_rhf_stability(result, integrals))
    assert built == [3, 3] and len(requests) == 2  # One factor and one request for each call.
    assert peak <= requests[0]
    requests.clear()
    build_rhf_stability_hvp(result, integrals, channel="rhf_to_uhf_triplet")
    assert built == [3, 3] and len(requests) == 1
