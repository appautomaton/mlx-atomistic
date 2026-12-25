"""Unit tests for time-derivative NACs and Tully FSSH surface hopping."""

from __future__ import annotations

import functools
import inspect
import itertools
import math
import textwrap
from dataclasses import replace

import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic.qc import nonadiabatic
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.excited import run_ri_cis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.nonadiabatic import (
    FSSHState,
    align_overlap_signs,
    compute_cis_wavefunction_overlaps,
    compute_time_derivative_nac,
    fssh_step,
)
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf
from mlx_atomistic.qc.state_tracking import compute_cross_ao_overlap


def _brute_force_closed_shell_cis_overlaps(
    c_occ_prev: np.ndarray,
    c_vir_prev: np.ndarray,
    x_prev_full: np.ndarray,
    c_occ_curr: np.ndarray,
    c_vir_curr: np.ndarray,
    x_curr_full: np.ndarray,
    s_ao: np.ndarray,
) -> np.ndarray:
    """Explicitly evaluate 2N-electron Slater determinant overlaps for S0 and singlet CIS."""

    n_occ = c_occ_prev.shape[1]
    n_virt = c_vir_prev.shape[1]
    n_roots = x_prev_full.shape[0]
    m_oo = c_occ_prev.T @ s_ao @ c_occ_curr
    m_ov = c_occ_prev.T @ s_ao @ c_vir_curr
    m_vo = c_vir_prev.T @ s_ao @ c_occ_curr
    m_vv = c_vir_prev.T @ s_ao @ c_vir_curr

    def det_oo() -> float:
        return float(np.linalg.det(m_oo))

    def det_ket_exc(j: int, b: int) -> float:
        mat = m_oo.copy()
        mat[:, j] = m_ov[:, b]
        return float(np.linalg.det(mat))

    def det_bra_exc(i: int, a: int) -> float:
        mat = m_oo.copy()
        mat[i, :] = m_vo[a, :]
        return float(np.linalg.det(mat))

    def det_both_exc(i: int, a: int, j: int, b: int) -> float:
        mat = m_oo.copy()
        mat[i, :] = m_vo[a, :]
        mat[:, j] = m_ov[:, b]
        mat[i, j] = m_vv[a, b]
        return float(np.linalg.det(mat))

    d0 = det_oo()
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    # Precompute individual configuration determinants.
    bra_det = np.zeros((n_occ, n_virt), dtype=np.float64)
    ket_det = np.zeros((n_occ, n_virt), dtype=np.float64)
    for i in range(n_occ):
        for a in range(n_virt):
            bra_det[i, a] = det_bra_exc(i, a)
            ket_det[i, a] = det_ket_exc(i, a)

    u_ref = np.zeros((1 + n_roots, 1 + n_roots), dtype=np.float64)
    u_ref[0, 0] = d0 * d0

    for root_j in range(n_roots):
        val = 0.0
        for j in range(n_occ):
            for b in range(n_virt):
                coeff = x_curr_full[root_j, j, b]
                if coeff != 0.0:
                    # Alpha excitation + beta excitation with spin-adapted 1/sqrt(2).
                    val += inv_sqrt2 * coeff * (ket_det[j, b] * d0 + d0 * ket_det[j, b])
        u_ref[0, 1 + root_j] = val

    for root_i in range(n_roots):
        val = 0.0
        for i in range(n_occ):
            for a in range(n_virt):
                coeff = x_prev_full[root_i, i, a]
                if coeff != 0.0:
                    val += inv_sqrt2 * coeff * (bra_det[i, a] * d0 + d0 * bra_det[i, a])
        u_ref[1 + root_i, 0] = val

    both_det = np.zeros((n_occ, n_virt, n_occ, n_virt), dtype=np.float64)
    for i in range(n_occ):
        for a in range(n_virt):
            for j in range(n_occ):
                for b in range(n_virt):
                    both_det[i, a, j, b] = det_both_exc(i, a, j, b)

    for root_i in range(n_roots):
        for root_j in range(n_roots):
            val = 0.0
            for i in range(n_occ):
                for a in range(n_virt):
                    xi = x_prev_full[root_i, i, a]
                    if xi == 0.0:
                        continue
                    for j in range(n_occ):
                        for b in range(n_virt):
                            yj = x_curr_full[root_j, j, b]
                            if yj == 0.0:
                                continue
                            same_spin = both_det[i, a, j, b] * d0
                            opp_spin = bra_det[i, a] * ket_det[j, b]
                            val += 0.5 * xi * yj * (2.0 * same_spin + 2.0 * opp_spin)
            u_ref[1 + root_i, 1 + root_j] = val

    return u_ref


def _run_rhf_and_cis(
    system: MolecularSystem,
    basis_name: str,
    *,
    n_roots: int,
    n_frozen: int = 0,
):
    basis = load_basis(system, basis_name)
    integrals = build_ri_integrals(system, basis)
    cfg = RHFConfig(backend="cpu", energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    rhf = run_rhf(integrals, config=cfg)
    cis = run_ri_cis(
        rhf,
        integrals,
        n_roots=n_roots,
        spin_state="singlet",
        n_frozen=n_frozen,
        tol=1e-10,
        backend="cpu",
    )
    return basis, rhf, cis


def _flip_mo_signs(rhf, cis, occ_signs: np.ndarray, vir_signs: np.ndarray):
    """Apply consistent per-orbital MO sign flips to RHF orbitals and CIS amplitudes."""

    mo = rhf.mo_coefficients.copy()
    n_occ = rhf.n_occ
    mo[:, :n_occ] *= occ_signs[None, :]
    mo[:, n_occ : rhf.n_mo] *= vir_signs[None, :]
    rhf_flipped = replace(rhf, mo_coefficients=mo)

    amps = cis.amplitudes.copy()
    amps *= occ_signs[None, cis.n_frozen :, None]
    amps *= vir_signs[None, None, :]
    cis_flipped = replace(cis, amplitudes=amps)
    return rhf_flipped, cis_flipped


def test_cis_slater_overlaps_h2_def2_svp_matches_bruteforce_and_mo_sign_invariance() -> None:
    sys_prev = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], unit="angstrom"
    )
    sys_curr = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.80]], unit="angstrom"
    )

    b1, rhf1, cis1 = _run_rhf_and_cis(sys_prev, "def2-svp", n_roots=3)
    b2, rhf2, cis2 = _run_rhf_and_cis(sys_curr, "def2-svp", n_roots=3)

    u_raw = compute_cis_wavefunction_overlaps(
        b1, rhf1, cis1, b2, rhf2, cis2, phase_align=False
    )
    s_ao = compute_cross_ao_overlap(b1, b2)
    u_ref = _brute_force_closed_shell_cis_overlaps(
        rhf1.mo_coefficients[:, : rhf1.n_occ],
        rhf1.mo_coefficients[:, rhf1.n_occ :],
        cis1.amplitudes,
        rhf2.mo_coefficients[:, : rhf2.n_occ],
        rhf2.mo_coefficients[:, rhf2.n_occ :],
        cis2.amplitudes,
        s_ao,
    )
    np.testing.assert_allclose(u_raw, u_ref, atol=1e-13, rtol=0.0)

    u_aligned = compute_cis_wavefunction_overlaps(
        b1, rhf1, cis1, b2, rhf2, cis2, phase_align=True
    )
    assert np.all(np.diag(u_aligned) > 0.0)
    np.testing.assert_allclose(np.abs(u_aligned), np.abs(u_ref), atol=1e-13, rtol=0.0)

    # Arbitrary per-orbital MO sign flips must leave raw and aligned overlaps invariant.
    rng = np.random.default_rng(7)
    occ_s1 = rng.choice([-1.0, 1.0], size=rhf1.n_occ)
    vir_s1 = rng.choice([-1.0, 1.0], size=rhf1.n_mo - rhf1.n_occ)
    occ_s2 = rng.choice([-1.0, 1.0], size=rhf2.n_occ)
    vir_s2 = rng.choice([-1.0, 1.0], size=rhf2.n_mo - rhf2.n_occ)

    rhf1_f, cis1_f = _flip_mo_signs(rhf1, cis1, occ_s1, vir_s1)
    rhf2_f, cis2_f = _flip_mo_signs(rhf2, cis2, occ_s2, vir_s2)

    u_raw_flipped = compute_cis_wavefunction_overlaps(
        b1, rhf1_f, cis1_f, b2, rhf2_f, cis2_f, phase_align=False
    )
    u_aligned_flipped = compute_cis_wavefunction_overlaps(
        b1, rhf1_f, cis1_f, b2, rhf2_f, cis2_f, phase_align=True
    )
    np.testing.assert_allclose(u_raw_flipped, u_raw, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(u_aligned_flipped, u_aligned, atol=1e-13, rtol=0.0)


@pytest.mark.parametrize("n_frozen", [0, 1])
def test_cis_slater_overlaps_lih_sto3g_matches_bruteforce(n_frozen: int) -> None:
    sys_prev = MolecularSystem.from_positions(
        ["Li", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.55]], unit="angstrom"
    )
    sys_curr = MolecularSystem.from_positions(
        ["Li", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.68]], unit="angstrom"
    )

    b1, rhf1, cis1 = _run_rhf_and_cis(sys_prev, "sto-3g", n_roots=3, n_frozen=n_frozen)
    b2, rhf2, cis2 = _run_rhf_and_cis(sys_curr, "sto-3g", n_roots=3, n_frozen=n_frozen)

    u_raw = compute_cis_wavefunction_overlaps(
        b1, rhf1, cis1, b2, rhf2, cis2, phase_align=False
    )
    s_ao = compute_cross_ao_overlap(b1, b2)

    x1_full = np.zeros((3, rhf1.n_occ, cis1.n_virt), dtype=np.float64)
    x2_full = np.zeros((3, rhf2.n_occ, cis2.n_virt), dtype=np.float64)
    x1_full[:, n_frozen:, :] = cis1.amplitudes
    x2_full[:, n_frozen:, :] = cis2.amplitudes

    u_ref = _brute_force_closed_shell_cis_overlaps(
        rhf1.mo_coefficients[:, : rhf1.n_occ],
        rhf1.mo_coefficients[:, rhf1.n_occ :],
        x1_full,
        rhf2.mo_coefficients[:, : rhf2.n_occ],
        rhf2.mo_coefficients[:, rhf2.n_occ :],
        x2_full,
        s_ao,
    )
    np.testing.assert_allclose(u_raw, u_ref, atol=1e-13, rtol=0.0)

    # Verify MO sign-flip invariance on 4-electron LiH.
    occ_s1 = np.array([-1.0, 1.0])
    vir_s1 = np.array([1.0, -1.0, 1.0, -1.0])
    occ_s2 = np.array([1.0, -1.0])
    vir_s2 = np.array([-1.0, -1.0, 1.0, 1.0])
    rhf1_f, cis1_f = _flip_mo_signs(rhf1, cis1, occ_s1, vir_s1)
    rhf2_f, cis2_f = _flip_mo_signs(rhf2, cis2, occ_s2, vir_s2)
    u_flipped = compute_cis_wavefunction_overlaps(
        b1, rhf1_f, cis1_f, b2, rhf2_f, cis2_f, phase_align=False
    )
    np.testing.assert_allclose(u_flipped, u_raw, atol=1e-13, rtol=0.0)


def test_h2o_cross_geometry_td_nac_antisymmetry_and_mo_sign_invariance() -> None:
    sys_prev = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
        unit="angstrom",
    )
    sys_curr = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.780, 0.575, 0.0], [-0.740, 0.595, 0.0]],
        unit="angstrom",
    )
    b1, rhf1, cis1 = _run_rhf_and_cis(sys_prev, "sto-3g", n_roots=3)
    b2, rhf2, cis2 = _run_rhf_and_cis(sys_curr, "sto-3g", n_roots=3)

    u_step = compute_cis_wavefunction_overlaps(b1, rhf1, cis1, b2, rhf2, cis2)
    assert np.all(np.diag(u_step) > 0.9)

    dt_au = 20.0
    t_logm = compute_time_derivative_nac(u_step, dt_au, scheme="logm")
    t_hst = compute_time_derivative_nac(u_step, dt_au, scheme="hst")
    assert float(np.max(np.abs(t_logm + t_logm.T))) < 1e-13
    assert float(np.max(np.abs(t_hst + t_hst.T))) < 1e-13
    np.testing.assert_allclose(t_logm, t_hst, atol=5e-4, rtol=5e-2)

    # Flip random MO signs and also flip entire CIS root signs at step 2.
    rng = np.random.default_rng(19)
    rhf2_f, cis2_f = _flip_mo_signs(
        rhf2,
        cis2,
        rng.choice([-1.0, 1.0], size=rhf2.n_occ),
        rng.choice([-1.0, 1.0], size=rhf2.n_mo - rhf2.n_occ),
    )
    cis2_root_flipped = replace(
        cis2_f, amplitudes=cis2_f.amplitudes * np.array([-1.0, 1.0, -1.0])[:, None, None]
    )
    u_step_2 = compute_cis_wavefunction_overlaps(
        b1, rhf1, cis1, b2, rhf2_f, cis2_root_flipped, phase_align=True
    )
    np.testing.assert_allclose(u_step_2, u_step, atol=1e-13, rtol=0.0)


def test_time_derivative_nac_analytic_avoided_crossing_and_trivial_crossing() -> None:
    # Linear avoided-crossing diabatic model: V11 = alpha*x, V22 = -alpha*x, V12 = c.
    alpha = 0.05
    coupling = 0.004
    vel = 0.002
    dt_au = 0.25

    def adiabatic_basis(x: float) -> np.ndarray:
        theta = 0.5 * math.atan2(2.0 * coupling, 2.0 * alpha * x)
        return np.array(
            [[-math.sin(theta), math.cos(theta)], [math.cos(theta), math.sin(theta)]],
            dtype=np.float64,
        )

    xs = np.linspace(-0.2, 0.2, 21)
    peak_err_logm = 0.0
    for x in xs:
        x_prev = x - 0.5 * vel * dt_au
        x_curr = x + 0.5 * vel * dt_au
        u_step = adiabatic_basis(x_prev).T @ adiabatic_basis(x_curr)
        t_logm = compute_time_derivative_nac(u_step, dt_au, scheme="logm")
        t_hst = compute_time_derivative_nac(u_step, dt_au, scheme="hst")

        # Exact analytic Lorentzian NAC: d_{01}(x) = -alpha * c / (2 * (alpha^2 * x^2 + c^2)).
        d01_exact = -(alpha * coupling) / (2.0 * (alpha * alpha * x * x + coupling * coupling))
        t01_exact = d01_exact * vel

        assert abs(t_logm[0, 1] + t_logm[1, 0]) < 1e-15
        assert abs(t_hst[0, 1] + t_hst[1, 0]) < 1e-15
        peak_err_logm = max(peak_err_logm, abs(t_logm[0, 1] - t01_exact))
        np.testing.assert_allclose(t_hst[0, 1], t01_exact, rtol=1e-3, atol=1e-6)

    assert peak_err_logm < 1e-5

    # Exact pi/2 trivial diabatic crossing in a single step: both det=+1 and det=-1 forms.
    for u_swap in (
        np.array([[0.0, -1.0], [1.0, 0.0]]),
        np.array([[0.0, 1.0], [1.0, 0.0]]),
    ):
        t_logm = compute_time_derivative_nac(u_swap, dt_au, scheme="logm")
        assert abs(abs(t_logm[0, 1]) - (0.5 * math.pi / dt_au)) < 1e-13
        c_final = scipy.linalg.expm(-t_logm * dt_au) @ np.array([1.0, 0.0])
        assert abs(abs(c_final[1]) ** 2 - 1.0) < 1e-14
        assert abs(abs(c_final[0]) ** 2) < 1e-14

    # Under HST, an exact pi/2 swap underestimates the rotation angle (1 < pi/2).
    t_hst_swap = compute_time_derivative_nac(
        np.array([[0.0, -1.0], [1.0, 0.0]]), dt_au, scheme="hst"
    )
    c_hst = scipy.linalg.expm(-t_hst_swap * dt_au) @ np.array([1.0, 0.0])
    assert abs(c_hst[1]) ** 2 < 0.75

    # Spectator state S0 remains decoupled during an S1/S2 trivial crossing.
    u_three = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    t_three = compute_time_derivative_nac(u_three, dt_au, scheme="logm")
    np.testing.assert_allclose(t_three[0, :], 0.0, atol=1e-14)
    np.testing.assert_allclose(t_three[:, 0], 0.0, atol=1e-14)
    assert abs(abs(t_three[1, 2]) - (0.5 * math.pi / dt_au)) < 1e-13

    # Fail closed on severely truncated / near-singular subspace overlap.
    u_trunc = np.array([[1.0, 0.0], [0.0, 1e-4]], dtype=np.float64)
    with pytest.raises(ValueError, match="minimum singular value"):
        compute_time_derivative_nac(u_trunc, dt_au, scheme="logm")


def test_fssh_single_state_and_uncoupled_limits_no_spurious_hops() -> None:
    masses = np.array([1836.0, 1836.0], dtype=np.float64)
    vel = np.array([[0.002, 0.0, 0.0], [-0.002, 0.0, 0.0]], dtype=np.float64)
    rng = np.random.default_rng(0)

    state_1 = FSSHState(
        active_state=0,
        amplitudes=np.array([1.0 + 0.0j]),
        energies_ha=np.array([-1.1]),
    )
    res_1 = fssh_step(
        state_1,
        energies_prev_ha=np.array([-1.1]),
        energies_curr_ha=np.array([-1.09]),
        td_nac_au=np.zeros((1, 1)),
        velocities_au=vel,
        masses_au=masses,
        dt_au=10.0,
        rng=rng,
    )
    assert not res_1.hopped
    assert not res_1.frustrated_hop
    assert res_1.attempted_target_state is None
    assert float(res_1.hopping_probabilities[0]) == 0.0
    assert abs(np.sum(np.abs(res_1.next_state.amplitudes) ** 2) - 1.0) < 1e-14
    assert abs(res_1.total_energy_after_ha - res_1.total_energy_before_ha) < 1e-14

    state_2 = FSSHState(
        active_state=0,
        amplitudes=np.array([1.0 + 0.0j, 0.0 + 0.0j]),
        energies_ha=np.array([-1.1, -0.9]),
    )
    res_2 = fssh_step(
        state_2,
        energies_prev_ha=np.array([-1.1, -0.9]),
        energies_curr_ha=np.array([-1.1, -0.9]),
        td_nac_au=np.zeros((2, 2)),
        velocities_au=vel,
        masses_au=masses,
        dt_au=10.0,
        rng=rng,
    )
    assert not res_2.hopped
    assert not res_2.frustrated_hop
    np.testing.assert_allclose(res_2.hopping_probabilities, 0.0, atol=1e-15)


def test_fssh_allowed_upward_and_downward_hops_conserve_energy_and_norm() -> None:
    masses = np.array([1836.0, 3672.0], dtype=np.float64)
    vel = np.array([[0.015, 0.004, -0.002], [-0.006, 0.003, 0.001]], dtype=np.float64)
    nac_dir = np.array([[1.0, 0.25, 0.0], [-0.5, 0.1, 0.2]], dtype=np.float64)

    # Strong coupling transfers almost all population from state 0 to state 1 in one step.
    dt_au = 2.0
    omega = 0.45 * math.pi / dt_au
    t_mat = np.array([[0.0, -omega], [omega, 0.0]], dtype=np.float64)

    # Upward hop: E_1 - E_0 = +0.02 Ha, plenty of parallel kinetic energy.
    state_up = FSSHState(
        active_state=0,
        amplitudes=np.array([1.0 + 0.0j, 0.0 + 0.0j]),
        energies_ha=np.array([0.0, 0.02]),
    )
    res_up = fssh_step(
        state_up,
        energies_prev_ha=np.array([0.0, 0.02]),
        energies_curr_ha=np.array([0.0, 0.02]),
        td_nac_au=t_mat,
        velocities_au=vel,
        masses_au=masses,
        dt_au=dt_au,
        rng=np.random.default_rng(1),
        rescaling_direction=nac_dir,
        decoherence_c_ha=0.0,
    )
    assert res_up.hopped
    assert not res_up.frustrated_hop
    assert res_up.attempted_target_state == 1
    assert res_up.next_state.active_state == 1
    assert res_up.hopping_probabilities[1] > 0.9
    assert abs(res_up.total_energy_after_ha - res_up.total_energy_before_ha) < 1e-12
    assert abs(np.sum(np.abs(res_up.next_state.amplitudes) ** 2) - 1.0) < 1e-14

    # Verify velocity impulse is strictly along n_A / m_A.
    delta_p = masses[:, None] * (res_up.velocities_au - vel)
    ratio = delta_p[0, 0] / nac_dir[0, 0]
    np.testing.assert_allclose(delta_p, ratio * nac_dir, atol=1e-13, rtol=1e-12)

    # Downward hop with isotropic rescaling (rescaling_direction=None): E_0 - E_1 = -0.05 Ha.
    state_down = FSSHState(
        active_state=1,
        amplitudes=np.array([0.0 + 0.0j, 1.0 + 0.0j]),
        energies_ha=np.array([0.0, 0.05]),
    )
    res_down = fssh_step(
        state_down,
        energies_prev_ha=np.array([0.0, 0.05]),
        energies_curr_ha=np.array([0.0, 0.05]),
        td_nac_au=t_mat,
        velocities_au=vel,
        masses_au=masses,
        dt_au=dt_au,
        rng=np.random.default_rng(1),
        rescaling_direction=None,
        decoherence_c_ha=0.0,
    )
    assert res_down.hopped
    assert res_down.next_state.active_state == 0
    assert abs(res_down.total_energy_after_ha - res_down.total_energy_before_ha) < 1e-12
    assert abs(np.sum(np.abs(res_down.next_state.amplitudes) ** 2) - 1.0) < 1e-14
    scale = float(np.linalg.norm(res_down.velocities_au) / np.linalg.norm(vel))
    np.testing.assert_allclose(res_down.velocities_au, scale * vel, atol=1e-13, rtol=1e-12)


def test_fssh_frustrated_hop_keep_and_reverse_policies() -> None:
    masses = np.array([1836.0], dtype=np.float64)
    # Parallel kinetic energy along x is 0.5 * 1836 * 0.001^2 = 9.18e-4 Ha,
    # whereas perpendicular kinetic energy along y is large (0.0918 Ha).
    vel = np.array([[0.001, 0.01, 0.0]], dtype=np.float64)
    nac_dir = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)

    dt_au = 1.0
    omega = 0.49 * math.pi / dt_au
    t_mat = np.array([[0.0, -omega], [omega, 0.0]], dtype=np.float64)

    # Gap 0.05 Ha exceeds parallel kinetic energy along x, forcing a frustrated hop.
    state = FSSHState(
        active_state=0,
        amplitudes=np.array([1.0 + 0.0j, 0.0 + 0.0j]),
        energies_ha=np.array([0.0, 0.05]),
    )

    res_keep = fssh_step(
        state,
        energies_prev_ha=np.array([0.0, 0.05]),
        energies_curr_ha=np.array([0.0, 0.05]),
        td_nac_au=t_mat,
        velocities_au=vel,
        masses_au=masses,
        dt_au=dt_au,
        rng=np.random.default_rng(2),
        rescaling_direction=nac_dir,
        frustrated_hop_policy="keep",
        decoherence_c_ha=0.0,
    )
    assert not res_keep.hopped
    assert res_keep.frustrated_hop
    assert res_keep.attempted_target_state == 1
    assert res_keep.next_state.active_state == 0
    np.testing.assert_allclose(res_keep.velocities_au, vel, atol=1e-15)
    assert abs(res_keep.total_energy_after_ha - res_keep.total_energy_before_ha) < 1e-14

    res_rev = fssh_step(
        state,
        energies_prev_ha=np.array([0.0, 0.05]),
        energies_curr_ha=np.array([0.0, 0.05]),
        td_nac_au=t_mat,
        velocities_au=vel,
        masses_au=masses,
        dt_au=dt_au,
        rng=np.random.default_rng(2),
        rescaling_direction=nac_dir,
        frustrated_hop_policy="reverse",
        decoherence_c_ha=0.0,
    )
    assert not res_rev.hopped
    assert res_rev.frustrated_hop
    assert res_rev.next_state.active_state == 0
    expected_rev = np.array([[-0.001, 0.01, 0.0]], dtype=np.float64)
    np.testing.assert_allclose(res_rev.velocities_au, expected_rev, atol=1e-14)
    assert abs(res_rev.total_energy_after_ha - res_rev.total_energy_before_ha) < 1e-14

    # Same-sign forces suppress reflection under Jasper-Truhlar force check.
    res_rev_same_f = fssh_step(
        state,
        energies_prev_ha=np.array([0.0, 0.05]),
        energies_curr_ha=np.array([0.0, 0.05]),
        td_nac_au=t_mat,
        velocities_au=vel,
        masses_au=masses,
        dt_au=dt_au,
        rng=np.random.default_rng(2),
        rescaling_direction=nac_dir,
        frustrated_hop_policy="reverse",
        forces_active_au=np.array([[0.1, 0.0, 0.0]]),
        forces_target_au=np.array([[0.2, 0.0, 0.0]]),
        decoherence_c_ha=0.0,
    )
    np.testing.assert_allclose(res_rev_same_f.velocities_au, vel, atol=1e-15)


def test_fssh_granucci_persico_decoherence_damping_and_phase_preservation() -> None:
    masses = np.array([1836.0], dtype=np.float64)
    vel = np.array([[0.01, 0.0, 0.0]], dtype=np.float64)
    e_kin = 0.5 * 1836.0 * (0.01**2)
    energies = np.array([0.0, 0.12], dtype=np.float64)
    dt_au = 20.0
    c_ha = 0.1

    c0_init = math.sqrt(0.6) * np.exp(1j * 0.7)
    c1_init = math.sqrt(0.4) * np.exp(-1j * 0.4)
    state = FSSHState(
        active_state=0,
        amplitudes=np.array([c0_init, c1_init], dtype=np.complex128),
        energies_ha=energies,
    )

    res = fssh_step(
        state,
        energies_prev_ha=energies,
        energies_curr_ha=energies,
        td_nac_au=np.zeros((2, 2)),
        velocities_au=vel,
        masses_au=masses,
        dt_au=dt_au,
        rng=np.random.default_rng(5),
        decoherence_c_ha=c_ha,
    )
    tau_1 = (1.0 / abs(energies[1] - energies[0])) * (1.0 + c_ha / e_kin)
    expected_c1_mag = abs(c1_init) * math.exp(-dt_au / tau_1)
    expected_c0_mag = math.sqrt(1.0 - expected_c1_mag * expected_c1_mag)

    assert abs(abs(res.next_state.amplitudes[1]) - expected_c1_mag) < 1e-13
    assert abs(abs(res.next_state.amplitudes[0]) - expected_c0_mag) < 1e-13
    assert abs(np.sum(np.abs(res.next_state.amplitudes) ** 2) - 1.0) < 1e-14

    # Active-state phase evolves purely by -i E_0 dt (zero here, so phase == 0.7).
    phase_after = float(np.angle(res.next_state.amplitudes[0]))
    assert abs(phase_after - 0.7) < 1e-13


def test_nonadiabatic_validation_guards() -> None:
    with pytest.raises(ValueError, match="normalized"):
        FSSHState(
            active_state=0,
            amplitudes=np.array([0.5, 0.5]),
            energies_ha=np.array([0.0, 0.1]),
        )

    state = FSSHState(
        active_state=0,
        amplitudes=np.array([1.0, 0.0]),
        energies_ha=np.array([0.0, 0.1]),
    )
    with pytest.raises(ValueError, match="skew-symmetric"):
        fssh_step(
            state,
            energies_prev_ha=np.array([0.0, 0.1]),
            energies_curr_ha=np.array([0.0, 0.1]),
            td_nac_au=np.array([[0.0, 0.1], [0.1, 0.0]]),
            velocities_au=np.array([[0.01, 0.0, 0.0]]),
            masses_au=np.array([1836.0]),
            dt_au=1.0,
            rng=np.random.default_rng(0),
        )

    sys_h2 = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], unit="angstrom"
    )
    basis = load_basis(sys_h2, "sto-3g")
    integrals = build_ri_integrals(sys_h2, basis)
    rhf = run_rhf(integrals, config=RHFConfig(backend="cpu"))
    cis_triplet = run_ri_cis(
        rhf, integrals, n_roots=1, spin_state="triplet", backend="cpu"
    )
    with pytest.raises(ValueError, match="singlet"):
        compute_cis_wavefunction_overlaps(
            basis, rhf, cis_triplet, basis, rhf, cis_triplet
        )


def test_cis_slater_overlaps_singular_occupied_block_no_zero_division() -> None:
    sys_lih = MolecularSystem.from_positions(
        ["Li", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.60]], unit="angstrom"
    )
    basis, rhf1, cis1 = _run_rhf_and_cis(sys_lih, "sto-3g", n_roots=3)

    # Rotate HOMO (index 1) by 90 degrees into LUMO (index 2) so M_oo is rank-1 (det == 0).
    mo_rot = rhf1.mo_coefficients.copy()
    homo = mo_rot[:, 1].copy()
    lumo = mo_rot[:, 2].copy()
    mo_rot[:, 1] = lumo
    mo_rot[:, 2] = -homo
    rhf_rot = replace(rhf1, mo_coefficients=mo_rot)

    u_raw = compute_cis_wavefunction_overlaps(
        basis, rhf1, cis1, basis, rhf_rot, cis1, phase_align=False
    )
    s_ao = compute_cross_ao_overlap(basis, basis)
    u_ref = _brute_force_closed_shell_cis_overlaps(
        rhf1.mo_coefficients[:, : rhf1.n_occ],
        rhf1.mo_coefficients[:, rhf1.n_occ :],
        cis1.amplitudes,
        rhf_rot.mo_coefficients[:, : rhf_rot.n_occ],
        rhf_rot.mo_coefficients[:, rhf_rot.n_occ :],
        cis1.amplitudes,
        s_ao,
    )
    assert abs(u_raw[0, 0]) < 1e-14
    np.testing.assert_allclose(u_raw, u_ref, atol=1e-13, rtol=0.0)


def test_fssh_step_linear_td_nac_interpolation_matches_analytic_rotation() -> None:
    # Degenerate states with T_{01}(tau) linearly ramping from 0 to omega_max:
    # integrated angle is 0.5 * omega_max * dt.
    dt_au = 4.0
    omega_max = 0.25 * math.pi / dt_au
    t_prev = np.zeros((2, 2), dtype=np.float64)
    t_curr = np.array([[0.0, -omega_max], [omega_max, 0.0]], dtype=np.float64)
    energies = np.array([0.0, 0.0], dtype=np.float64)
    state = FSSHState(
        active_state=0,
        amplitudes=np.array([1.0 + 0.0j, 0.0 + 0.0j]),
        energies_ha=energies,
    )
    res = fssh_step(
        state,
        energies_prev_ha=energies,
        energies_curr_ha=energies,
        td_nac_prev_au=t_prev,
        td_nac_au=t_curr,
        velocities_au=np.array([[0.01, 0.0, 0.0]]),
        masses_au=np.array([1836.0]),
        dt_au=dt_au,
        rng=np.random.default_rng(99),
        substeps=40,
        decoherence_c_ha=0.0,
    )
    angle = 0.5 * omega_max * dt_au
    assert abs(abs(res.next_state.amplitudes[0]) ** 2 - math.cos(angle) ** 2) < 1e-12
    assert abs(abs(res.next_state.amplitudes[1]) ** 2 - math.sin(angle) ** 2) < 1e-12
    assert abs(res.hopping_probabilities[1] - math.sin(angle) ** 2) < 1e-6


def test_nonadiabatic_even_cycle_double_crossing_and_pi_rotation_no_logm_collapse() -> None:
    from mlx_atomistic.qc.nonadiabatic import _phase_align_overlap_columns

    dt_au = 0.25
    swap_2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    u_dbl = scipy.linalg.block_diag(np.array([[1.0]]), swap_2, swap_2)

    # 1. Phase alignment decomposes disjoint even cycles so each 2-cycle becomes SO(2).
    u_aligned = _phase_align_overlap_columns(u_dbl)
    assert np.linalg.det(u_aligned) == pytest.approx(1.0, abs=1e-14)
    t_aligned = compute_time_derivative_nac(u_aligned, dt_au, scheme="logm")
    assert float(np.max(np.abs(t_aligned + t_aligned.T))) < 1e-14
    np.testing.assert_allclose(t_aligned[0, :], 0.0, atol=1e-14)
    np.testing.assert_allclose(t_aligned[:, 0], 0.0, atol=1e-14)
    np.testing.assert_allclose(t_aligned[1:3, 3:5], 0.0, atol=1e-14)
    np.testing.assert_allclose(t_aligned[3:5, 1:3], 0.0, atol=1e-14)
    assert abs(abs(t_aligned[1, 2]) - (0.5 * math.pi / dt_au)) < 1e-13
    assert abs(abs(t_aligned[3, 4]) - (0.5 * math.pi / dt_au)) < 1e-13
    np.testing.assert_allclose(scipy.linalg.expm(t_aligned * dt_au), u_aligned, atol=1e-13)

    # Arbitrary excited column sign flips leave aligned overlaps invariant.
    u_dbl_flipped = u_dbl * np.array([1.0, -1.0, 1.0, -1.0, -1.0])[None, :]
    np.testing.assert_allclose(_phase_align_overlap_columns(u_dbl_flipped), u_aligned, atol=1e-15)

    # 2. A raw double crossing couples the states that swap, with random column signs
    # and mixing noise. expm(T * dt) reproduces the overlap up to column signs, which
    # alone would also accept couplings between unrelated pairs.
    rng = np.random.default_rng(11)
    for _ in range(200):
        noise = rng.standard_normal((5, 5)) * 0.01
        signs = rng.choice([-1.0, 1.0], size=5)
        u_noisy = (u_dbl @ scipy.linalg.expm(noise - noise.T)) * signs[None, :]
        t_direct = compute_time_derivative_nac(u_noisy, dt_au, scheme="logm")
        assert abs(t_direct[1, 2]) * dt_au == pytest.approx(0.5 * math.pi, abs=0.1)
        assert abs(t_direct[3, 4]) * dt_au == pytest.approx(0.5 * math.pi, abs=0.1)
        assert float(np.max(np.abs(t_direct[1:3, 3:5]))) * dt_au < 0.1
        assert float(np.max(np.abs(t_direct[0]))) * dt_au < 0.1
        np.testing.assert_allclose(
            np.abs(scipy.linalg.expm(t_direct * dt_au)), np.abs(u_noisy), rtol=0.0, atol=1e-12
        )

    # Weak unswapped overlaps keep a positive diagonal even when det(U) < 0.
    weak = np.array([[0.65, 0.64, 0.6], [0.64, 0.65, -0.1], [0.6, -0.1, 0.65]])
    u_weak = scipy.linalg.block_diag(np.array([[1.0]]), weak)
    assert np.linalg.det(u_weak) < 0.0
    assert np.all(np.diag(_phase_align_overlap_columns(u_weak)) > 0.0)

    # 3. Single 4-cycle excited permutation becomes proper SO(4) with no -1 eigenvalues.
    p4 = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    u_c4 = scipy.linalg.block_diag(np.array([[1.0]]), p4)
    u_c4_aligned = _phase_align_overlap_columns(u_c4)
    assert np.linalg.det(u_c4_aligned) == pytest.approx(1.0, abs=1e-14)
    t_c4 = compute_time_derivative_nac(u_c4_aligned, dt_au, scheme="logm")
    np.testing.assert_allclose(scipy.linalg.expm(t_c4 * dt_au), u_c4_aligned, atol=1e-13)


def test_logm_coupling_is_the_smallest_rotation_for_any_column_signs() -> None:
    """Raw column signs are arbitrary, so they must not change the coupling."""

    # Both columns negated used to turn 60 degrees into -120 without an error.
    for degrees in (30.0, 44.9, 45.1, 60.0, 80.0, 89.0):
        angle = math.radians(degrees)
        rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        for signs in itertools.product((1.0, -1.0), repeat=2):
            t_mat = compute_time_derivative_nac(rot * np.array(signs), 1.0)
            assert t_mat[1, 0] == pytest.approx(angle, abs=1e-13)

    # Several mixed states: compare with every sign choice that gives a rotation.
    rng = np.random.default_rng(23)
    all_signs = np.array(list(itertools.product((1.0, -1.0), repeat=5)))
    for case in range(60):
        gen = np.triu(rng.normal(0.0, 0.4 if case % 2 else 0.02, size=(5, 5)), 1)
        if case % 2 == 0:
            gen[1, 2], gen[3, 4] = rng.uniform(0.0, 0.5 * math.pi, size=2)
        overlap = scipy.linalg.expm(gen - gen.T)
        choices = overlap[None, :, :] * all_signs[:, None, :]
        rotations = choices[np.linalg.det(choices) > 0.0]
        angles = np.angle(np.linalg.eigvals(rotations))
        smallest = math.sqrt(float(np.min(np.sum(angles * angles, axis=1))))

        t_ref = compute_time_derivative_nac(overlap, 1.0)
        assert float(np.linalg.norm(t_ref)) == pytest.approx(smallest, abs=1e-10)
        for signs in all_signs[rng.integers(0, len(all_signs), size=3)]:
            np.testing.assert_allclose(
                compute_time_derivative_nac(overlap * signs, 1.0), t_ref, rtol=0.0, atol=1e-11
            )

    # A three-state pi rotation about (1, 1, 1) has a smaller equivalent, never zero.
    u_pi = np.full((3, 3), 2.0 / 3.0) - np.eye(3)
    t_pi = compute_time_derivative_nac(u_pi, 1.0)
    assert float(np.linalg.norm(t_pi)) == pytest.approx(math.sqrt(2.0) * math.acos(-1.0 / 3.0))


@pytest.mark.parametrize("degrees", [(90.0, 20.0, 90.0), (88.0, 40.0, 80.0)])
def test_logm_sign_search_improves_on_the_positive_diagonal_choice(
    degrees: tuple[float, float, float],
) -> None:
    """Strongly mixed chains need the pair-flip search, not only its starting signs."""

    gen = np.zeros((4, 4))
    gen[[0, 1, 2], [1, 2, 3]] = np.radians(degrees)
    overlap = scipy.linalg.expm(gen.T - gen)
    all_signs = np.array(list(itertools.product((1.0, -1.0), repeat=4)))
    choices = overlap[None, :, :] * all_signs[:, None, :]
    angles = np.angle(np.linalg.eigvals(choices[np.linalg.det(choices) > 0.0]))
    smallest = math.sqrt(float(np.min(np.sum(angles * angles, axis=1))))
    for signs in all_signs:
        t_mat = compute_time_derivative_nac(overlap * signs, 1.0)
        assert float(np.linalg.norm(t_mat)) == pytest.approx(smallest, abs=1e-10)


def test_real_orthogonal_logm_is_exact_up_to_pi() -> None:
    from mlx_atomistic.qc.nonadiabatic import _real_orthogonal_logm

    for axis in (np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.05, -0.95])):
        v = axis / float(np.linalg.norm(axis))
        u_pi = 2.0 * np.outer(v, v) - np.eye(3, dtype=np.float64)
        log_pi = _real_orthogonal_logm(u_pi)
        assert float(np.linalg.norm(log_pi)) == pytest.approx(math.sqrt(2.0) * math.pi, rel=1e-13)
        np.testing.assert_allclose(scipy.linalg.expm(log_pi), u_pi, rtol=0.0, atol=1e-13)

    # The logarithm stays accurate across angles approaching and at pi.
    for angle in (math.pi - 1e-12, math.pi - 1e-15, math.pi):
        r_near = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
            dtype=np.float64,
        )
        log_r = _real_orthogonal_logm(r_near)
        assert float(np.max(np.abs(log_r + log_r.T))) < 1e-14
        np.testing.assert_allclose(scipy.linalg.expm(log_r), r_near, atol=1e-13)


def _three_state_scan(
    n_steps: int,
) -> tuple[float, np.ndarray, list[np.ndarray], np.ndarray]:
    """Return ``(dt, energies, raw overlaps, exact final populations)`` for a crossing model."""

    def hamiltonian(x: float) -> np.ndarray:
        ham = np.diag([-0.3, 0.02 * x, 0.0, -0.02 * x])
        ham[1, 2] = ham[2, 1] = ham[2, 3] = ham[3, 2] = 0.004
        return ham

    dt_au = 800.0 / n_steps
    grid = np.linspace(-1.0, 1.0, n_steps + 1)
    energies, states = zip(*(np.linalg.eigh(hamiltonian(x)) for x in grid), strict=True)
    overlaps = [states[k].T @ states[k + 1] for k in range(n_steps)]

    # Propagate in the fixed diabatic basis, where no state signs are involved.
    fine = 200
    psi = states[0][:, 1].astype(np.complex128)
    for k in range(n_steps * fine):
        w, q = np.linalg.eigh(hamiltonian(-1.0 + 2.0 * (k + 0.5) / (n_steps * fine)))
        psi = q @ (np.exp(-1j * w * dt_au / fine) * (q.T @ psi))
    return dt_au, np.array(energies), overlaps, np.abs(states[-1].T @ psi) ** 2


def _propagate_with_carried_signs(
    overlaps: list[np.ndarray], energies: np.ndarray, dt_au: float, amplitudes: np.ndarray
) -> np.ndarray:
    active = int(np.argmax(np.abs(amplitudes)))
    state = FSSHState(active, amplitudes, energies[0])
    signs = None
    td_nac_prev = None
    for k, raw in enumerate(overlaps):
        overlap, signs = align_overlap_signs(raw, signs)
        td_nac = compute_time_derivative_nac(overlap, dt_au)
        result = fssh_step(
            state,
            energies_prev_ha=energies[k],
            energies_curr_ha=energies[k + 1],
            td_nac_au=td_nac,
            td_nac_prev_au=td_nac_prev,
            velocities_au=np.ones((1, 3)),
            masses_au=np.array([1.0e6]),
            dt_au=dt_au,
            rng=np.random.default_rng(0),
            decoherence_c_ha=0.0,
        )
        state = replace(result.next_state, active_state=active)
        td_nac_prev = td_nac
    return np.abs(state.amplitudes) ** 2


def _flip_step_signs(
    overlaps: list[np.ndarray], rng: np.random.Generator
) -> list[np.ndarray]:
    """Give every geometry after the first new random excited-state signs."""

    n_states = overlaps[0].shape[0]
    signs = np.ones((len(overlaps) + 1, n_states))
    signs[1:, 1:] = rng.choice([-1.0, 1.0], size=(len(overlaps), n_states - 1))
    return [signs[k][:, None] * u * signs[k + 1] for k, u in enumerate(overlaps)]


def test_multi_step_populations_do_not_depend_on_state_signs() -> None:
    """Carried signs reproduce exact three-state propagation for any solver signs."""

    dt_au, energies, overlaps, exact = _three_state_scan(40)
    start = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128)
    reference = _propagate_with_carried_signs(overlaps, energies, dt_au, start)
    np.testing.assert_allclose(reference, exact, rtol=0.0, atol=0.01)
    assert np.count_nonzero(exact > 0.1) == 3

    rng = np.random.default_rng(3)
    for _ in range(6):
        flipped = _flip_step_signs(overlaps, rng)
        populations = _propagate_with_carried_signs(flipped, energies, dt_au, start)
        np.testing.assert_allclose(populations, reference, rtol=0.0, atol=1e-12)


def test_documented_multi_step_loop_matches_exact_propagation() -> None:
    """Run the loop printed in the module docstring, so it cannot drift from the code."""

    doc = inspect.getdoc(nonadiabatic)
    assert doc is not None
    after_marker = doc.split("::\n\n", 1)[1]
    lines = itertools.takewhile(lambda line: not line or line[0] == " ", after_marker.split("\n"))
    loop = textwrap.dedent("\n".join(lines))

    dt_au, energies, overlaps, exact = _three_state_scan(40)
    rng = np.random.default_rng(17)
    for raw_overlaps in (overlaps, _flip_step_signs(overlaps, rng)):
        # Each model solution is its step index. The overlap lookup stands in for CIS.
        def model_overlaps(
            previous: int, _current: int, *, phase_align: bool, raw: list = raw_overlaps
        ) -> np.ndarray:
            assert phase_align is False
            return raw[previous]

        namespace = {
            **vars(nonadiabatic),
            "itertools": itertools,
            "compute_cis_wavefunction_overlaps": model_overlaps,
            "fssh_step": functools.partial(fssh_step, decoherence_c_ha=0.0),
            "solutions": [(k,) for k in range(len(overlaps) + 1)],
            "energies_ha": energies,
            "state": FSSHState(1, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128), energies[0]),
            "velocities_au": np.array([[0.0025, 0.0, 0.0]]),
            "masses_au": np.array([16000.0]),
            "dt_au": dt_au,
            "rng": np.random.default_rng(0),
        }
        exec(compile(loop, "nonadiabatic module docstring", "exec"), namespace)
        populations = np.abs(namespace["state"].amplitudes) ** 2
        np.testing.assert_allclose(populations, exact, rtol=0.0, atol=0.01)


def test_multi_step_cis_run_does_not_depend_on_root_signs() -> None:
    """Flipping real CIS root vectors at every geometry leaves populations unchanged."""

    geometries = []
    for t in np.linspace(0.0, 1.0, 7):
        xyz = [[0.0, 0.0, 0.0], [0.757 + 0.3 * t, 0.586, 0.1 * t], [-0.757, 0.586, 0.0]]
        system = MolecularSystem.from_positions(["O", "H", "H"], xyz, unit="angstrom")
        geometries.append(_run_rhf_and_cis(system, "sto-3g", n_roots=3))
    energies = np.array(
        [np.r_[rhf.total_energy, rhf.total_energy + cis.excitation_energies]
         for _, rhf, cis in geometries]
    )
    start = np.array([0.0, 1.0, 1.0j, 1.0], dtype=np.complex128) / math.sqrt(3.0)

    def run(rng: np.random.Generator | None) -> np.ndarray:
        steps = list(geometries)
        if rng is not None:
            for k in range(1, len(steps)):
                basis, rhf, cis = steps[k]
                signs = rng.choice([-1.0, 1.0], size=3)[:, None, None]
                steps[k] = (basis, rhf, replace(cis, amplitudes=cis.amplitudes * signs))
        overlaps = [
            compute_cis_wavefunction_overlaps(*prev, *curr, phase_align=False)
            for prev, curr in itertools.pairwise(steps)
        ]
        return _propagate_with_carried_signs(overlaps, energies, 5.0, start)

    reference = run(None)
    assert float(np.max(np.abs(reference - np.abs(start) ** 2))) > 1e-3
    rng = np.random.default_rng(8)
    for _ in range(4):
        np.testing.assert_allclose(run(rng), reference, rtol=0.0, atol=1e-12)


def test_aligned_signs_and_coupling_agree_at_exact_ties() -> None:
    """Special angles create ties, where two separate searches could pick different signs."""

    rng = np.random.default_rng(41)
    for _ in range(500):
        overlap = np.eye(6)
        for _ in range(8):
            i, j = rng.choice(6, size=2, replace=False)
            angle = math.radians(float(rng.choice([30.0, 60.0, 90.0])))
            turn = np.eye(6)
            turn[[i, j], [i, j]] = math.cos(angle)
            turn[i, j], turn[j, i] = -math.sin(angle), math.sin(angle)
            overlap = overlap @ turn
        aligned, _ = align_overlap_signs(overlap * rng.choice([-1.0, 1.0], size=6))
        _, repeated = align_overlap_signs(aligned)
        np.testing.assert_array_equal(repeated, np.ones(6))

        # Neither the solver signs nor rounding may choose between tied candidates.
        noisy = overlap * rng.choice([-1.0, 1.0], size=6) + rng.normal(0.0, 1e-15, size=(6, 6))
        np.testing.assert_allclose(align_overlap_signs(noisy)[0], aligned, rtol=0.0, atol=1e-12)
        td_nac = compute_time_derivative_nac(aligned, 1.0)
        np.testing.assert_allclose(scipy.linalg.expm(td_nac), aligned, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(
            compute_time_derivative_nac(noisy, 1.0), td_nac, rtol=0.0, atol=1e-10
        )


def test_exact_swap_populations_depend_only_on_the_first_state_signs() -> None:
    """An exact swap has two valid paths, and later solver signs must not choose one."""

    mix = np.eye(4)
    mix[1:3, 1:3] = [[math.cos(0.7), -math.sin(0.7)], [math.sin(0.7), math.cos(0.7)]]
    swap = np.eye(4)[[0, 2, 1, 3]]
    overlaps = [mix, swap, mix]
    energies = np.tile([-0.3, 0.0, 0.01, 0.03], (4, 1))
    start = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128)
    reference = _propagate_with_carried_signs(overlaps, energies, 40.0, start)

    rng = np.random.default_rng(5)
    for _ in range(12):
        flipped = _flip_step_signs(overlaps, rng)
        populations = _propagate_with_carried_signs(flipped, energies, 40.0, start)
        np.testing.assert_allclose(populations, reference, rtol=0.0, atol=1e-12)

    # The documented limit: the first geometry defines the amplitudes, so its signs remain.
    first = np.array([1.0, 1.0, -1.0, 1.0])
    other = _propagate_with_carried_signs(
        [first[:, None] * mix, swap, mix], energies, 40.0, start * first
    )
    assert float(np.max(np.abs(other - reference))) > 0.01


def test_align_overlap_signs_matches_the_coupling_rule_and_validates() -> None:
    """Aligned overlaps pass through again unchanged and generate the coupling exactly."""

    rng = np.random.default_rng(29)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    exact_swaps = scipy.linalg.block_diag(np.array([[1.0]]), swap, swap)
    cases = [exact_swaps]
    for case in range(40):
        gen = np.triu(rng.normal(0.0, 0.4 if case % 2 else 0.02, size=(5, 5)), 1)
        base = exact_swaps if case % 4 == 0 else np.eye(5)
        cases.append(base @ scipy.linalg.expm(gen - gen.T))
    for overlap in cases:
        rows = rng.choice([-1.0, 1.0], size=5)
        raw = rows[:, None] * overlap * rng.choice([-1.0, 1.0], size=5)
        aligned, signs = align_overlap_signs(raw, rows)
        np.testing.assert_array_equal(aligned, rows[:, None] * raw * signs)
        again, unchanged = align_overlap_signs(aligned)
        np.testing.assert_array_equal(unchanged, np.ones(5))
        np.testing.assert_array_equal(again, aligned)
        td_nac = compute_time_derivative_nac(aligned, 1.0)
        np.testing.assert_allclose(scipy.linalg.expm(td_nac), aligned, rtol=0.0, atol=1e-12)

    aligned, signs = align_overlap_signs(np.array([[-0.9]]))
    assert aligned[0, 0] == 0.9 and signs[0] == -1.0
    for bad in (np.ones(3), np.array([1.0, 0.0]), np.array([1.0, np.nan])):
        with pytest.raises(ValueError, match="previous_signs"):
            align_overlap_signs(np.eye(2), bad)
    with pytest.raises(ValueError, match="square"):
        align_overlap_signs(np.ones((2, 3)))


def test_smallest_rotation_signs_fastpath_parity_and_no_candidate_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove fast-path parity across ties/boundaries and verify O(n^4) tensor bypass."""

    from mlx_atomistic.qc.nonadiabatic import (
        _ROTATION_TIE_TOL,
        _first_smallest,
        _smallest_rotation_signs,
        _standard_column_signs,
    )

    def _reference_search(u_orth: np.ndarray) -> np.ndarray:
        n_states = int(u_orth.shape[0])
        first, second = np.triu_indices(n_states, 1)
        flips = np.ones((first.size, n_states), dtype=np.float64)
        flips[np.arange(first.size), first] = -1.0
        flips[np.arange(first.size), second] = -1.0

        def squared_angles(mats: np.ndarray) -> np.ndarray:
            return np.sum(np.angle(np.linalg.eigvals(mats)) ** 2, axis=-1)

        diag = np.diag(u_orth)
        signs = np.where(diag < -_ROTATION_TIE_TOL, -1.0, 1.0)
        if float(np.linalg.det(u_orth * signs)) < 0.0:
            signs[_first_smallest(diag * signs)] *= -1.0
        size = float(squared_angles(u_orth * signs))
        while first.size:
            sizes = squared_angles((u_orth * signs)[None, :, :] * flips[:, None, :])
            best = _first_smallest(sizes)
            if float(sizes[best]) >= size - _ROTATION_TIE_TOL:
                break
            signs = signs * flips[best]
            size = float(sizes[best])
        return signs

    rng = np.random.default_rng(202604)

    # 1. Exact parity across identity, near-90 deg boundaries, exact ties, and strong mixing.
    for delta in (-1e-5, -1e-8, -1e-10, -1e-12, 0.0, 1e-12, 1e-10, 1e-8, 1e-5):
        angle = 0.5 * math.pi + delta
        for n_states in (2, 3, 5):
            rot = np.eye(n_states)
            rot[0, 0] = math.cos(angle)
            rot[0, 1] = -math.sin(angle)
            rot[1, 0] = math.sin(angle)
            rot[1, 1] = math.cos(angle)
            q_mat, _ = np.linalg.qr(rng.normal(size=(n_states, n_states)))
            u_case = q_mat @ rot @ q_mat.T
            u_case = u_case * _standard_column_signs(u_case)
            np.testing.assert_array_equal(
                _smallest_rotation_signs(u_case), _reference_search(u_case)
            )

    for n_states in (2, 3, 4, 6):
        for _ in range(120):
            u_tie = np.eye(n_states)
            for _ in range(int(rng.integers(1, 8))):
                i, j = rng.choice(n_states, size=2, replace=False)
                ang = math.radians(float(rng.choice([15.0, 30.0, 45.0, 60.0, 90.0])))
                turn = np.eye(n_states)
                turn[[i, j], [i, j]] = math.cos(ang)
                turn[i, j], turn[j, i] = -math.sin(ang), math.sin(ang)
                u_tie = u_tie @ turn
            u_tie = u_tie * rng.choice([-1.0, 1.0], size=n_states)
            u_tie = u_tie * _standard_column_signs(u_tie)
            np.testing.assert_array_equal(
                _smallest_rotation_signs(u_tie), _reference_search(u_tie)
            )

    # 2. Structural verification: fast path skips the 3D O(n^4) candidate tensor when
    #    size <= pi^2 / 2, while strongly mixed rotations (size > pi^2 / 2) still search.
    eigvals_shapes: list[tuple[int, ...]] = []
    orig_eigvals = np.linalg.eigvals

    def _spy_eigvals(arr: np.ndarray) -> np.ndarray:
        eigvals_shapes.append(tuple(arr.shape))
        return orig_eigvals(arr)

    small_gen = np.triu(rng.normal(0.0, 0.05, size=(10, 10)), 1)
    u_adiabatic = scipy.linalg.expm(small_gen - small_gen.T)
    u_swap = np.eye(6)
    u_swap[1:3, 1:3] = [[0.0, -1.0], [1.0, 0.0]]

    chain_gen = np.zeros((4, 4))
    chain_gen[[0, 1, 2], [1, 2, 3]] = np.radians((90.0, 20.0, 90.0))
    u_strong = scipy.linalg.expm(chain_gen.T - chain_gen)

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "eigvals", _spy_eigvals)

        eigvals_shapes.clear()
        s_adiab = _smallest_rotation_signs(u_adiabatic)
        assert eigvals_shapes == [(10, 10)]
        np.testing.assert_array_equal(s_adiab, np.ones(10))

        eigvals_shapes.clear()
        s_swap = _smallest_rotation_signs(u_swap)
        assert eigvals_shapes == [(6, 6)]
        np.testing.assert_array_equal(s_swap, np.ones(6))

        eigvals_shapes.clear()
        s_strong = _smallest_rotation_signs(u_strong)
        assert any(len(shape) == 3 and shape == (6, 4, 4) for shape in eigvals_shapes)
        np.testing.assert_array_equal(s_strong, _reference_search(u_strong))
