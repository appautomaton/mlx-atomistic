"""Deterministic CPU unit tests for one-to-one excited-state tracking and CIS gradient wiring."""

from __future__ import annotations

import math
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc as qc_pkg
import mlx_atomistic.qc.state_tracking as state_tracking_mod
from mlx_atomistic.qc import (
    CISForceTerm,
    MolecularSystem,
    StateTrackingError,
    StateTrackingResult,
    compute_overlap,
    load_basis,
    match_excited_states,
    project_cis_amplitudes_across_geometries,
    resolve_tracked_root,
    run_ri_adc2,
    run_ri_cis,
    run_ri_cis_gradient,
    run_ri_uadc2,
    run_ri_ucis,
)


def _lih_system(bond_angstrom: float = 1.60) -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["Li", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, bond_angstrom]],
        unit="angstrom",
    )


def test_oracle_counterexample1_one_to_one_assignment_and_ambiguity():
    # Oracle Counterexample #1: reference I_3, target with two orthonormal states.
    # Greedy row-wise matching would collide on target 0, while global one-to-one
    # assignment matches two distinct targets and flags ambiguity between refs 1 and 2.
    ref = np.eye(3, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    target = np.array(
        [
            [0.8, 0.6 * inv_sqrt2, 0.6 * inv_sqrt2],
            [0.6, -0.8 * inv_sqrt2, -0.8 * inv_sqrt2],
        ],
        dtype=np.float64,
    )

    res = match_excited_states(ref, target)
    assert isinstance(res, StateTrackingResult)
    assert res.overlap_matrix.shape == (3, 2)
    assert res.signed_overlap_matrix.shape == (3, 2)
    assert res.reference_to_target.shape == (3,)
    assert res.target_to_reference.shape == (2,)

    # Strict one-to-one assignment: exactly two distinct targets assigned, never both 0.
    assigned_targets = [int(t) for t in res.reference_to_target if int(t) >= 0]
    assert sorted(assigned_targets) == [0, 1]
    assert int(res.reference_to_target[0]) == 0
    assert int(res.target_to_reference[0]) == 0
    assert int(res.target_to_reference[1]) in (1, 2)

    # Equal 0.565685 support between references 1 and 2 triggers ambiguity.
    matched_ambig_ref = int(res.target_to_reference[1])
    unmatched_ref = 3 - matched_ambig_ref
    assert int(res.reference_to_target[unmatched_ref]) == -1
    assert res.assigned_overlaps[0] == pytest.approx(0.8, rel=1e-14)
    assert res.assigned_overlaps[matched_ambig_ref] == pytest.approx(
        0.8 * inv_sqrt2, rel=1e-14
    )
    assert res.assigned_overlaps[unmatched_ref] == 0.0
    assert res.min_assigned_overlap == pytest.approx(0.8 * inv_sqrt2, rel=1e-14)
    assert res.is_ambiguous is True
    assert matched_ambig_ref in res.ambiguous_reference_states
    assert 0 not in res.ambiguous_reference_states
    np.testing.assert_allclose(res.subspace_singular_values, [1.0, 1.0], atol=1e-14)

    # Phase sign aligns negative signed overlap on target 1 to positive.
    assert res.phase_signs[0] == 1.0
    assert res.phase_signs[1] == -1.0

    # fail_on_ambiguous raises StateTrackingError.
    with pytest.raises(StateTrackingError, match="ambiguous"):
        match_excited_states(ref, target, fail_on_ambiguous=True)

    # resolve_tracked_root succeeds for unambiguous ref 0, fails for ambiguous and unmatched refs.
    assert resolve_tracked_root(0, res) == (0, 1.0)
    with pytest.raises(StateTrackingError, match="ambiguous"):
        resolve_tracked_root(matched_ambig_ref, res)
    assert resolve_tracked_root(matched_ambig_ref, res, allow_ambiguous=True) == (1, -1.0)
    with pytest.raises(StateTrackingError, match="no matched target"):
        resolve_tracked_root(unmatched_ref, res, allow_ambiguous=True)

    # Equality and read-only enforcement.
    res_dup = match_excited_states(ref, target)
    assert res == res_dup
    assert not res.overlap_matrix.flags.writeable
    assert not res.reference_to_target.flags.writeable


def test_state_tracking_swap_ambiguity_near_degeneracy_and_thresholds():
    # 1. Near-tied 2-cycle swap (W_sq diff == 0.02 <= 0.05) flagged ambiguous.
    theta = math.radians(44.0)
    ref_2 = np.eye(2, dtype=np.float64)
    rot_44 = np.array(
        [[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]],
        dtype=np.float64,
    )
    res_swap = match_excited_states(ref_2, rot_44, ambiguity_margin=0.05)
    assert res_swap.is_ambiguous is True
    assert res_swap.ambiguous_reference_states == (0, 1)

    # 2. Well-separated 15-degree rotation is unambiguous and phase-aligned.
    theta_clean = math.radians(15.0)
    rot_15 = np.array(
        [
            [-math.cos(theta_clean), -math.sin(theta_clean)],
            [-math.sin(theta_clean), math.cos(theta_clean)],
        ],
        dtype=np.float64,
    )
    res_clean = match_excited_states(ref_2, rot_15)
    assert res_clean.is_ambiguous is False
    np.testing.assert_array_equal(res_clean.reference_to_target, [0, 1])
    np.testing.assert_array_equal(res_clean.phase_signs, [-1.0, 1.0])

    # 3. Near-degenerate cluster mixing vs symmetry-pure non-mixing.
    ref_3 = np.eye(3, dtype=np.float64)
    # Mixing 0.90 / 0.4359 inside a degenerate cluster [0, 1] is well above ambiguity_margin
    # on overlaps alone, yet triggers near-degenerate subspace mixing (>= 0.2 on both partners).
    c_mix = 0.9
    s_mix = math.sqrt(1.0 - c_mix * c_mix)
    tgt_mix = np.array(
        [
            [c_mix, s_mix, 0.0],
            [-s_mix, c_mix, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    res_deg_mix = match_excited_states(
        ref_3,
        tgt_mix,
        target_energies_ev=[3.0000, 3.0004, 5.0000],
        degeneracy_tol_ev=1.0e-3,
    )
    assert res_deg_mix.near_degenerate_clusters == ((0, 1),)
    assert res_deg_mix.is_ambiguous is True
    assert res_deg_mix.ambiguous_reference_states == (0, 1)
    assert resolve_tracked_root(2, res_deg_mix) == (2, 1.0)

    # Symmetry-pure states inside a degenerate cluster have no cross-mixing and stay unambiguous.
    res_deg_pure = match_excited_states(
        ref_3,
        ref_3,
        target_energies_ev=[3.0000, 3.0004, 5.0000],
        degeneracy_tol_ev=1.0e-3,
    )
    assert res_deg_pure.near_degenerate_clusters == ((0, 1),)
    assert res_deg_pure.is_ambiguous is False

    # 4. Low-overlap fail-closed check.
    with pytest.raises(StateTrackingError, match="min_overlap"):
        match_excited_states(ref_2, rot_44, min_overlap=0.8, fail_on_low_overlap=True)
    with pytest.raises(StateTrackingError, match="below min_overlap"):
        resolve_tracked_root(0, res_clean, min_overlap=0.99)


def test_project_cis_amplitudes_across_geometries_mo_rotation_invariance():
    rng = np.random.default_rng(2026)
    lih = _lih_system()
    orb = load_basis(lih, "sto-3g")
    s_ao = compute_overlap(orb)
    cis = run_ri_cis(lih, orb, n_roots=3)

    # Build orthonormal occupied and virtual MO subspaces at the same geometry.
    evals, evecs = scipy.linalg.eigh(s_ao)
    s_inv_sqrt = (evecs / np.sqrt(evals)[None, :]) @ evecs.T
    q_orth, _ = scipy.linalg.qr(rng.standard_normal((orb.n_ao, orb.n_ao)))
    c_mo = s_inv_sqrt @ q_orth
    n_occ = cis.n_occ_active
    n_vir = cis.n_virt
    c_occ_ref = c_mo[:, :n_occ]
    c_vir_ref = c_mo[:, n_occ : n_occ + n_vir]

    # Apply random orthogonal rotations and sign flips inside occupied and virtual blocks.
    u_o, _ = scipy.linalg.qr(rng.standard_normal((n_occ, n_occ)))
    u_v, _ = scipy.linalg.qr(rng.standard_normal((n_vir, n_vir)))
    c_occ_tgt = c_occ_ref @ u_o
    c_vir_tgt = c_vir_ref @ u_v

    # Physical excited state amplitudes transform as T_target = U_o^T @ T_ref @ U_v.
    t_target_3d = np.einsum("ij,rja,ab->rib", u_o.T, cis.amplitudes, u_v)
    t_proj_3d = project_cis_amplitudes_across_geometries(
        cis.amplitudes,
        c_occ_ref=c_occ_ref,
        c_vir_ref=c_vir_ref,
        c_occ_target=c_occ_tgt,
        c_vir_target=c_vir_tgt,
        ao_overlap_ref_target=s_ao,
    )
    np.testing.assert_allclose(t_proj_3d, t_target_3d, rtol=1e-12, atol=1e-13)

    trk = match_excited_states(t_proj_3d, t_target_3d)
    np.testing.assert_array_equal(trk.reference_to_target, [0, 1, 2])
    np.testing.assert_allclose(trk.assigned_overlaps, [1.0, 1.0, 1.0], atol=1e-13)

    # 2D single-state projection matches slice 0 of 3D projection.
    t_proj_2d = project_cis_amplitudes_across_geometries(
        cis.amplitudes[0],
        c_occ_ref=c_occ_ref,
        c_vir_ref=c_vir_ref,
        c_occ_target=c_occ_tgt,
        c_vir_target=c_vir_tgt,
        ao_overlap_ref_target=s_ao,
    )
    np.testing.assert_allclose(t_proj_2d, t_proj_3d[0], rtol=1e-14, atol=1e-14)


def test_state_tracking_supported_result_types_and_validation():
    # Closed-shell CISResult and ADC2Result on LiH / STO-3G.
    lih = _lih_system()
    cis = run_ri_cis(lih, "sto-3g", n_roots=3)
    adc2 = run_ri_adc2(lih, "sto-3g", n_roots=3)
    trk_ca = match_excited_states(cis, adc2)
    assert trk_ca.overlap_matrix.shape == (3, 3)
    assert trk_ca.min_assigned_overlap > 0.9

    # Open-shell UCISResult and UADC2Result on H2+ / 6-31G* (minimal open-shell doublet).
    h2_plus = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.05]], charge=1, spin=1, unit="angstrom"
    )
    ucis = run_ri_ucis(h2_plus, "6-31g*", n_roots=2)
    uadc2 = run_ri_uadc2(h2_plus, "6-31g*", n_roots=2)
    trk_u = match_excited_states(ucis, uadc2)
    assert trk_u.overlap_matrix.shape == (2, 2)
    assert trk_u.min_assigned_overlap > 0.99

    # Cross-type closed-shell vs open-shell rejection and zero-norm vector rejection.
    with pytest.raises(ValueError, match="open-shell"):
        match_excited_states(cis, ucis)
    with pytest.raises(ValueError, match="zero-norm"):
        match_excited_states(np.array([[1.0, 0.0], [0.0, 0.0]]), np.eye(2))
    with pytest.raises(ValueError, match="min_overlap"):
        match_excited_states(np.eye(2), np.eye(2), min_overlap=1.5)


def test_ri_cis_gradient_permutation_sign_flip_invariance_and_force_term_restart_safety():
    lih = _lih_system(1.60)
    cis_orig = run_ri_cis(lih, "sto-3g", n_roots=4)
    g_ref = run_ri_cis_gradient(lih, "sto-3g", state_index=1, cis_result=cis_orig)
    assert g_ref.state_index == 1
    assert g_ref.state_amplitudes is not None
    assert g_ref.tracking_result is None

    # Permute roots so S1 moves from slot 0 to slot 2, and flip signs on slot 2.
    perm = np.array([1, 3, 0, 2], dtype=np.int64)
    signs = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
    amps_perm = cis_orig.amplitudes[perm] * signs[:, None, None]
    tdip_perm = (
        None
        if cis_orig.transition_dipoles is None
        else cis_orig.transition_dipoles[perm] * signs[:, None]
    )
    osc_perm = (
        None
        if cis_orig.oscillator_strengths is None
        else cis_orig.oscillator_strengths[perm]
    )
    cis_perm = replace(
        cis_orig,
        excitation_energies=cis_orig.excitation_energies[perm],
        excitation_energies_ev=cis_orig.excitation_energies_ev[perm],
        wavelengths_nm=cis_orig.wavelengths_nm[perm],
        amplitudes=amps_perm,
        transition_dipoles=tdip_perm,
        oscillator_strengths=osc_perm,
        excited_total_energies=cis_orig.excited_total_energies[perm],
    )

    # Full 3D reference amplitudes select permuted root 3 (zero-based 2) with exact parity.
    g_tracked_3d = run_ri_cis_gradient(
        lih,
        "sto-3g",
        state_index=1,
        cis_result=cis_perm,
        reference_amplitudes=cis_orig.amplitudes,
    )
    assert g_tracked_3d.state_index == 3
    assert g_tracked_3d.tracking_result is not None
    assert g_tracked_3d.tracking_result.is_ambiguous is False
    assert g_tracked_3d.excitation_energy == pytest.approx(g_ref.excitation_energy, rel=1e-14)
    np.testing.assert_allclose(g_tracked_3d.gradient, g_ref.gradient, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(
        g_tracked_3d.transition_dipole, g_ref.transition_dipole, rtol=0.0, atol=1e-13
    )
    assert g_tracked_3d.state_amplitudes is not None
    np.testing.assert_allclose(
        g_tracked_3d.state_amplitudes, g_ref.state_amplitudes, rtol=0.0, atol=1e-13
    )

    # Single-state 2D reference amplitude also selects the exact same physical state.
    g_tracked_2d = run_ri_cis_gradient(
        lih,
        "sto-3g",
        state_index=1,
        cis_result=cis_perm,
        reference_amplitudes=cis_orig.amplitudes[0],
    )
    assert g_tracked_2d.state_index == 3
    np.testing.assert_allclose(g_tracked_2d.gradient, g_ref.gradient, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(
        g_tracked_2d.transition_dipole, g_ref.transition_dipole, rtol=0.0, atol=1e-13
    )

    # Restart safety: CISForceTerm fails closed without initial_reference_amplitudes.
    with pytest.raises(StateTrackingError, match="initial_reference_amplitudes"):
        CISForceTerm(
            ["Li", "H"],
            "sto-3g",
            state_index=1,
            track_state=True,
            require_reference_on_track=True,
        )

    # Multi-step tracking initializes on step 0, tracks step 1, and supports safe restart.
    term = CISForceTerm(
        ["Li", "H"],
        "sto-3g",
        state_index=1,
        unit="angstrom",
        energy_unit="hartree",
        track_state=True,
        require_reference_on_track=False,
    )
    pos0 = mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.60]], dtype=mx.float64)
    pos1 = mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.63]], dtype=mx.float64)
    e0, f0 = term.energy_forces(pos0)
    assert term.reference_amplitudes is not None
    e1, f1 = term.energy_forces(pos1)
    assert term.last_tracking is not None
    assert term.last_tracking.min_assigned_overlap > 0.9
    assert float(np.asarray(e0)) != float(np.asarray(e1))
    assert np.all(np.isfinite(np.asarray(f0))) and np.all(np.isfinite(np.asarray(f1)))

    # Restarting with require_reference_on_track=True succeeds using saved reference amplitudes.
    term_restart = CISForceTerm(
        ["Li", "H"],
        "sto-3g",
        state_index=1,
        unit="angstrom",
        energy_unit="hartree",
        track_state=True,
        initial_reference_amplitudes=term.reference_amplitudes,
        require_reference_on_track=True,
    )
    e1_r, f1_r = term_restart.energy_forces(pos1)
    assert float(np.asarray(e1_r)) == pytest.approx(float(np.asarray(e1)), rel=1e-13)
    np.testing.assert_allclose(np.asarray(f1_r), np.asarray(f1), rtol=0.0, atol=1e-13)

    # Export parity between state_tracking.__all__ and mlx_atomistic.qc.__all__.
    for name in state_tracking_mod.__all__:
        assert name in qc_pkg.__all__, f"{name} missing from mlx_atomistic.qc.__all__"
        assert getattr(qc_pkg, name) is getattr(state_tracking_mod, name)
