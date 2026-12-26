"""Deterministic CPU unit tests for one-to-one excited-state tracking and CIS gradient wiring."""

from __future__ import annotations

import itertools
import math
import tracemalloc
import weakref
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
    compute_cross_ao_overlap,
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
from mlx_atomistic.qc._spherical import n_cart
from mlx_atomistic.qc.basis import BasisSet, BasisShell


def _lih_system(bond_angstrom: float = 1.60) -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["Li", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, bond_angstrom]],
        unit="angstrom",
    )


def test_one_to_one_assignment_rejects_ambiguous_symmetric_overlap():
    # Three-state orthonormal reference I_3 matched against two orthonormal target states.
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
    assert float(term.last_tracking.assigned_overlaps[0]) > 0.99
    assert 0 not in term.last_tracking.ambiguous_reference_states
    assert float(np.asarray(e0)) != float(np.asarray(e1))
    assert np.all(np.isfinite(np.asarray(f0))) and np.all(np.isfinite(np.asarray(f1)))

    # Restarting with initial_reference_amplitudes requires both RHF and positions.
    with pytest.raises(StateTrackingError, match="initial_reference_rhf"):
        CISForceTerm(
            ["Li", "H"],
            "sto-3g",
            state_index=1,
            unit="angstrom",
            energy_unit="hartree",
            track_state=True,
            initial_reference_amplitudes=term.reference_amplitudes,
            require_reference_on_track=True,
        )
    with pytest.raises(StateTrackingError, match="initial_reference_positions"):
        CISForceTerm(
            ["Li", "H"],
            "sto-3g",
            state_index=1,
            unit="angstrom",
            energy_unit="hartree",
            track_state=True,
            initial_reference_amplitudes=term.reference_amplitudes,
            initial_reference_rhf=term.reference_rhf,
            require_reference_on_track=True,
        )

    # Restarting with require_reference_on_track=True succeeds with full reference orbital frame.
    assert term.reference_rhf is not None and term.reference_positions is not None
    term_restart = CISForceTerm(
        ["Li", "H"],
        "sto-3g",
        state_index=1,
        unit="angstrom",
        energy_unit="hartree",
        track_state=True,
        initial_reference_amplitudes=term.reference_amplitudes,
        initial_reference_rhf=term.reference_rhf,
        initial_reference_positions=term.reference_positions,
        require_reference_on_track=True,
    )
    e1_r, f1_r = term_restart.energy_forces(pos1)
    assert float(np.asarray(e1_r)) == pytest.approx(float(np.asarray(e1)), rel=1e-13)
    np.testing.assert_allclose(np.asarray(f1_r), np.asarray(f1), rtol=0.0, atol=1e-13)

    # Export parity between state_tracking.__all__ and mlx_atomistic.qc.__all__.
    for name in state_tracking_mod.__all__:
        assert name in qc_pkg.__all__, f"{name} missing from mlx_atomistic.qc.__all__"
        assert getattr(qc_pkg, name) is getattr(state_tracking_mod, name)


def test_typed_spin_state_mismatch_rejection_and_cross_ao_orbital_frame_transport():
    # (a) H2 / STO-3G singlet vs triplet CISResult share identical spatial amplitude [[1.0]]
    #     yet must be rejected with ValueError across match_excited_states, run_ri_cis_gradient,
    #     and CISForceTerm.
    h2 = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], unit="angstrom"
    )
    cis_s = run_ri_cis(h2, "sto-3g", n_roots=1, spin_state="singlet")
    cis_t = run_ri_cis(h2, "sto-3g", n_roots=1, spin_state="triplet")

    with pytest.raises(ValueError, match="spin_state"):
        match_excited_states(cis_s, cis_t)
    with pytest.raises(ValueError, match="spin_state"):
        run_ri_cis_gradient(
            h2,
            "sto-3g",
            state_index=1,
            spin_state="singlet",
            cis_result=cis_s,
            reference_amplitudes=cis_t,
        )
    with pytest.raises(ValueError, match="spin_state"):
        CISForceTerm(
            ["H", "H"],
            "sto-3g",
            state_index=1,
            spin_state="singlet",
            track_state=True,
            initial_reference_amplitudes=cis_t,
        )

    # (b) compute_cross_ao_overlap parity with compute_overlap for spherical and Cartesian bases,
    #     plus spherical mismatch rejection.
    h2o = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, -0.757, 0.587], [0.0, 0.757, 0.587]],
        unit="angstrom",
    )
    for bname, sph in (("def2-svp", True), ("6-31g*", False)):
        bs = load_basis(h2o, bname, spherical=sph)
        s_same = compute_overlap(bs)
        s_cross = compute_cross_ao_overlap(bs, bs)
        assert s_cross.shape == s_same.shape
        np.testing.assert_allclose(s_cross, s_same, rtol=1e-13, atol=1e-14)

    bs_sph = load_basis(h2o, "6-31g*", spherical=True)
    bs_cart = load_basis(h2o, "6-31g*", spherical=False)
    with pytest.raises(ValueError, match="spherical"):
        compute_cross_ao_overlap(bs_sph, bs_cart)

    # Virtual-orbital column sign flip: A = [[[1, 1]], [[1, -1]]] / sqrt(2) vs B = A * [1, -1].
    # Unprojected matching misassigns [1, 0], while orbital-frame transport recovers exact [0, 1].
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    amps_a = np.array([[[1.0, 1.0]], [[1.0, -1.0]]], dtype=np.float64) * inv_sqrt2
    amps_b = amps_a * np.array([1.0, -1.0], dtype=np.float64)[None, None, :]

    trk_unproj = match_excited_states(amps_a, amps_b)
    np.testing.assert_array_equal(trk_unproj.reference_to_target, [1, 0])

    # Build orthonormal occupied (1) and virtual (2) MOs on H2O / STO-3G (or H2 / 6-31G*).
    h2_631 = load_basis(h2, "6-31g*", spherical=False)
    s_h2 = compute_cross_ao_overlap(h2_631, h2_631)
    evals, evecs = scipy.linalg.eigh(s_h2)
    s_inv_sqrt = (evecs / np.sqrt(evals)[None, :]) @ evecs.T
    c_occ_ref = s_inv_sqrt[:, :1]
    c_vir_ref = s_inv_sqrt[:, 1:3]
    c_occ_tgt = c_occ_ref.copy()
    c_vir_tgt = c_vir_ref * np.array([1.0, -1.0], dtype=np.float64)[None, :]

    amps_a_proj = project_cis_amplitudes_across_geometries(
        amps_a,
        c_occ_ref=c_occ_ref,
        c_vir_ref=c_vir_ref,
        c_occ_target=c_occ_tgt,
        c_vir_target=c_vir_tgt,
        ao_overlap_ref_target=s_h2,
    )
    trk_proj = match_excited_states(amps_a_proj, amps_b)
    np.testing.assert_array_equal(trk_proj.reference_to_target, [0, 1])
    np.testing.assert_allclose(trk_proj.assigned_overlaps, [1.0, 1.0], atol=1e-13)

    # (c) CISForceTerm cross-step tracking with an injected per-orbital MO sign flip on LiH.
    pos0 = mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.60]], dtype=mx.float64)
    pos1 = mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.64]], dtype=mx.float64)

    term_base = CISForceTerm(
        ["Li", "H"],
        "sto-3g",
        state_index=1,
        unit="angstrom",
        energy_unit="hartree",
        track_state=True,
    )
    term_base.energy_forces(pos0)
    assert (
        term_base.reference_amplitudes is not None
        and term_base.reference_rhf is not None
        and term_base.reference_positions is not None
    )
    ref_amps_0 = term_base.reference_amplitudes.copy()
    ref_rhf_0 = term_base.reference_rhf
    ref_pos_0 = term_base.reference_positions.copy()

    e1_base, f1_base = term_base.energy_forces(pos1)
    assert term_base.last_tracking is not None
    assert term_base.last_result is not None

    # Inject arbitrary per-orbital sign flips on occupied orbital 1 and virtual orbitals 0, 2.
    # Both MO columns and amplitudes transform covariantly, representing the exact same state.
    n_occ = ref_rhf_0.n_occ
    n_mo = ref_rhf_0.n_mo
    n_vir = n_mo - n_occ
    occ_signs = np.ones(n_occ, dtype=np.float64)
    occ_signs[1] = -1.0
    vir_signs = np.ones(n_vir, dtype=np.float64)
    vir_signs[0] = -1.0
    if n_vir > 2:
        vir_signs[2] = -1.0

    c_mo_flip = ref_rhf_0.mo_coefficients.copy()
    c_mo_flip[:, :n_occ] *= occ_signs[None, :]
    c_mo_flip[:, n_occ:n_mo] *= vir_signs[None, :]
    rhf_flip = replace(ref_rhf_0, mo_coefficients=c_mo_flip)
    amps_flip = ref_amps_0 * occ_signs[None, :, None] * vir_signs[None, None, :]

    term_flip = CISForceTerm(
        ["Li", "H"],
        "sto-3g",
        state_index=1,
        unit="angstrom",
        energy_unit="hartree",
        track_state=True,
        initial_reference_amplitudes=amps_flip,
        initial_reference_rhf=rhf_flip,
        initial_reference_positions=ref_pos_0,
        require_reference_on_track=True,
    )
    e1_flip, f1_flip = term_flip.energy_forces(pos1)
    assert term_flip.last_tracking is not None
    assert term_flip.last_result is not None
    assert term_flip.last_result.state_index == term_base.last_result.state_index
    np.testing.assert_array_equal(
        term_flip.last_tracking.reference_to_target,
        term_base.last_tracking.reference_to_target,
    )
    np.testing.assert_allclose(
        term_flip.last_tracking.assigned_overlaps,
        term_base.last_tracking.assigned_overlaps,
        rtol=1e-12,
        atol=1e-13,
    )
    assert float(np.asarray(e1_flip)) == pytest.approx(float(np.asarray(e1_base)), rel=1e-13)
    np.testing.assert_allclose(np.asarray(f1_flip), np.asarray(f1_base), rtol=0.0, atol=1e-13)


def test_excited_grad_reuses_supplied_states_and_releases_raw_integrals(
    monkeypatch: pytest.MonkeyPatch,
):
    import mlx_atomistic.qc.excited_grad as excited_grad_mod
    from mlx_atomistic.qc.basis import BasisSet
    from mlx_atomistic.qc.integrals import build_ri_integrals
    from mlx_atomistic.qc.rhf import run_rhf

    # 1. run_ri_cis_gradient accepts supplied rhf_result and cis_result without integrals,
    #    matches the full gradient, fills in missing transition dipoles, and preserves
    #    dropped-eigenvalue auxiliary parity.
    lih = _lih_system(1.60)
    orb = load_basis(lih, "sto-3g")
    ints = build_ri_integrals(lih, orb)
    rhf = run_rhf(ints)
    cis = run_ri_cis(rhf, ints, n_roots=4)
    g_full = run_ri_cis_gradient(
        lih, orb, state_index=1, integrals=ints, rhf_result=rhf, cis_result=cis
    )

    density_kwargs: list[dict[str, object]] = []
    orig_densities = excited_grad_mod._build_cis_r_2e_densities

    def _spy_densities(*args, **kwargs):
        density_kwargs.append(kwargs)
        return orig_densities(*args, **kwargs)

    cis_no_tdip = replace(cis, transition_dipoles=None, oscillator_strengths=None)
    with monkeypatch.context() as patch:
        patch.setattr(excited_grad_mod, "_build_cis_r_2e_densities", _spy_densities)
        g_fast = run_ri_cis_gradient(
            lih,
            orb,
            state_index=1,
            rhf_result=rhf,
            cis_result=cis_no_tdip,
        )
    # The raw three-center tensor is released, and densities accumulate in place.
    assert len(density_kwargs) == 1
    assert density_kwargs[0]["eri_3c_scf_raw"] is None
    assert density_kwargs[0]["gamma_3c_out"] is not None
    assert density_kwargs[0]["gamma_2c_out"] is not None
    np.testing.assert_allclose(g_fast.gradient, g_full.gradient, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(
        g_fast.transition_dipole, g_full.transition_dipole, rtol=0.0, atol=1e-13
    )
    assert g_fast.oscillator_strength == pytest.approx(g_full.oscillator_strength, rel=1e-13)

    # Verify dropped auxiliary eigenvalue path (has_dropped=True) matches finite differences.
    h2 = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], unit="bohr"
    )
    orb_h2 = load_basis(h2, "sto-3g")
    aux_base = load_basis(h2, "sto-3g")
    aux_dup = BasisSet(
        name="sto-3g-dup",
        role="jkfit",
        spherical=aux_base.spherical,
        shells=aux_base.shells + (aux_base.shells[0],),
        n_ao=aux_base.n_ao + aux_base.shells[0].n_functions,
        max_l=aux_base.max_l,
    )
    g_base = run_ri_cis_gradient(h2, orb_h2, aux_basis=aux_base, state_index=1, backend="cpu")
    g_dup = run_ri_cis_gradient(h2, orb_h2, aux_basis=aux_dup, state_index=1, backend="cpu")
    np.testing.assert_allclose(g_dup.gradient, g_base.gradient, rtol=0.0, atol=1e-11)

    # 2. CISForceTerm renormalizes unmatched reference rows (t_j == -1) across displaced steps.
    pos0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.60]], dtype=np.float64)
    term = CISForceTerm(
        ["Li", "H"],
        "sto-3g",
        state_index=1,
        n_roots=2,
        unit="angstrom",
        energy_unit="hartree",
        track_state=True,
        initial_reference_amplitudes=cis.amplitudes,
        initial_reference_rhf=rhf,
        initial_reference_positions=pos0,
        require_reference_on_track=True,
    )
    saw_unmatched = False
    for step in range(1, 5):
        pos = mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.60 + 0.12 * step]], dtype=mx.float64)
        term.energy_forces(pos)
        assert term.last_tracking is not None
        assert term.reference_amplitudes is not None
        if np.any(term.last_tracking.reference_to_target < 0):
            saw_unmatched = True
        row_norms = np.linalg.norm(
            term.reference_amplitudes.reshape(term.reference_amplitudes.shape[0], -1), axis=1
        )
        np.testing.assert_allclose(row_norms, 1.0, rtol=0.0, atol=1e-13)
    assert saw_unmatched is True


def _basis(*shapes: tuple[int, int, int]) -> BasisSet:
    """Build shells from angular momentum, primitive count and contraction count."""
    shells = tuple(
        BasisShell.from_raw(
            atom_index=index,
            center_bohr=np.array([0.4 * index, 0.0, 0.1]),
            angular_momentum=ang,
            exponents=0.3 * 2.0 ** np.arange(n_prim),
            raw_coefficients=np.eye(n_prim, n_contr) + 0.1,
        )
        for index, (ang, n_prim, n_contr) in enumerate(shapes)
    )
    n_ao = sum(shell.n_functions for shell in shells)
    max_l = max(ang for ang, _, _ in shapes)
    return BasisSet("test", "orbital", True, shells, n_ao, max_l)


def test_cross_overlap_forecast_takes_the_result_and_its_largest_bucket():
    def bucket(ref, target):
        return state_tracking_mod._cross_overlap_bytes(ref, target) - 8 * ref.n_ao * target.n_ao

    shapes = ((0, 6, 3), (1, 4, 2), (4, 3, 2))
    pairs = itertools.product(map(_basis, shapes), repeat=2)
    assert bucket(_basis(*shapes), _basis(*shapes)) == max(bucket(*pair) for pair in pairs)
    # Two shells of one kind share a bucket, so four times as many pairs are alive.
    assert bucket(_basis(shapes[2], shapes[2]), _basis(shapes[2], shapes[2])) == 4 * bucket(
        _basis(shapes[2]), _basis(shapes[2])
    )


def test_cross_overlap_is_refused_before_any_array_exists(monkeypatch):
    basis, requests = _basis((0, 6, 3), (4, 3, 2)), []

    def deny(*, additional_bytes):
        requests.append(additional_bytes)
        raise MemoryError("insufficient headroom")

    monkeypatch.setattr(state_tracking_mod._admission, "admit", deny)
    monkeypatch.setattr(state_tracking_mod, "_expand_basis", None)
    monkeypatch.setattr(state_tracking_mod, "np", None)
    with pytest.raises(MemoryError, match="insufficient headroom"):
        compute_cross_ao_overlap(basis, basis)
    assert requests == [state_tracking_mod._cross_overlap_bytes(basis, basis)]


@pytest.mark.parametrize("target_ang", [0, 5])
def test_cross_overlap_request_covers_the_scratch_of_one_large_shell_pair(target_ang, monkeypatch):
    # A single pair fills its bucket, so arrays that outlive the pair loop cannot hide.
    ref, target = _basis((0, 64, 1)), _basis((target_ang, 64, 1))
    ref, target = (
        replace(basis, shells=(replace(basis.shells[0], exponents=np.geomspace(0.1, 20.0, 64)),))
        for basis in (ref, target)
    )
    requests = []
    monkeypatch.setattr(
        state_tracking_mod._admission, "admit", lambda **request: requests.append(request)
    )
    tracemalloc.start()
    try:
        compute_cross_ao_overlap(ref, target)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= requests[0]["additional_bytes"]


@pytest.mark.parametrize(
    ("ref_shapes", "target_shapes"),
    [
        # The largest bucket peaks in its products, contracted blocks or Hermite tables.
        (((0, 6, 3), (4, 3, 2)), ((1, 4, 2), (4, 3, 2))),
        (((2, 1, 1),) * 6, ((2, 1, 1),) * 5),
        (((5, 6, 1),), ((0, 6, 1),)),
    ],
    ids=["contracted-and-g", "single-primitive-d", "h-and-s"],
)
def test_cross_overlap_request_covers_its_live_arrays(ref_shapes, target_shapes, monkeypatch):
    union, split = _basis(*ref_shapes, *target_shapes), len(ref_shapes)
    ref, target = (
        replace(
            union,
            shells=shells,
            n_ao=sum(shell.n_functions for shell in shells),
            max_l=max(shell.angular_momentum for shell in shells),
        )
        for shells in (union.shells[:split], union.shells[split:])
    )
    requests, live, tables, products = [], [], [], []
    hermite, transform = state_tracking_mod._hermite_e_1d, state_tracking_mod._transform_2d_block

    def table_bytes():
        return sum(table.nbytes for alive in tables if (table := alive()) is not None)

    def watched_hermite(l_a, l_b, p, pa, pb):
        # Exponent, coefficient and two displacement vectors coexist with every table.
        table = hermite(l_a, l_b, p, pa, pb)
        tables.append(weakref.ref(table))
        pairs, kept = 8 * p.nbytes, table[:, :, 0].nbytes
        live.append(pairs + table_bytes() + 2 * kept)
        products[:] = [pairs + 3 * kept + p.nbytes * n_cart(l_a) * n_cart(l_b)]
        return table

    def watched_transform(block, *args, **kwargs):
        result = transform(block, *args, **kwargs)
        blocks = block.nbytes + (result is not block) * result.nbytes
        live.append(products[0] + table_bytes() + blocks)
        return result

    monkeypatch.setattr(
        state_tracking_mod._admission, "admit", lambda **request: requests.append(request)
    )
    monkeypatch.setattr(state_tracking_mod, "_hermite_e_1d", watched_hermite)
    monkeypatch.setattr(state_tracking_mod, "_transform_2d_block", watched_transform)
    overlap = compute_cross_ao_overlap(ref, target)

    held = overlap.nbytes + max(live)
    assert [list(request) for request in requests] == [["additional_bytes"]]
    assert held <= requests[0]["additional_bytes"] < 1.6 * held
    expected = compute_overlap(union)[: ref.n_ao, ref.n_ao :]
    np.testing.assert_allclose(overlap, expected, rtol=1e-12, atol=1e-13)
