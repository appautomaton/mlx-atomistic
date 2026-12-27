"""CPU float64 Karplus coupling and periodic basin observable tests.

Reference Karplus coefficients for the two-angle control (Vogeli et al.,
J. Am. Chem. Soc. 2007, 129, 9377-9385 and Graf et al., J. Am. Chem. Soc. 2007,
129, 1179-1189) are cited directly from OpenFF ProteinBenchmark at commit
561c6b1239f21fcad547245243a8b0344a0d7066:
- https://github.com/openforcefield/proteinbenchmark/blob/561c6b1239f21fcad547245243a8b0344a0d7066/proteinbenchmark/analysis_parameters.py#L383-L389
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import mlx_atomistic
from mlx_atomistic import _admission
from mlx_atomistic.analysis import compute_dihedrals
from mlx_atomistic.dihedral_observables import (
    BasinSummary,
    KarplusAverage,
    KarplusParameters,
    average_karplus_coupling,
    karplus_coupling_hz,
    periodic_basin_mask,
    summarize_basin,
)
from mlx_atomistic.enhanced_sampling.analysis import basin_free_energy_difference
from mlx_atomistic.enhanced_sampling.mbar import solve_mbar

# Explicit Vogeli 3J(HN, Ha) Karplus parameters: J(phi) = 7.97 c^2 - 1.26 c + 0.63 Hz
# with c = cos(phi - 60 deg), passed explicitly by the caller (no runtime tables).
VOGELI_PARAMS = KarplusParameters(
    a_hz=7.97,
    b_hz=-1.26,
    c_hz=0.63,
    phase_rad=-math.pi / 3.0,
)


def _four_atom_coords_for_dihedrals(angles_rad: np.ndarray) -> np.ndarray:
    """Build 4-atom Cartesian frames with exact IUPAC signed dihedrals."""
    # Atoms i=(1, 0, 0), j=(0, 0, 0), k=(0, 1, 0), l=(cos(theta), 1, -sin(theta)).
    # Looking down j->k (+y), front bond j->i is +x and rear bond k->l at
    # (cos(theta), -sin(theta)) rotates clockwise around +y by +theta (IUPAC).
    thetas = np.asarray(angles_rad, dtype=np.float64)
    coords = np.zeros((thetas.shape[0], 4, 3), dtype=np.float64)
    coords[:, 0, 0] = 1.0
    coords[:, 2, 1] = 1.0
    coords[:, 3, 0] = np.cos(thetas)
    coords[:, 3, 1] = 1.0
    coords[:, 3, 2] = -np.sin(thetas)
    return coords


def test_two_angle_reference_matches_6_55625_hz_and_catches_mean_angle_trap():
    angles_rad = np.deg2rad([-60.0, -120.0])

    per_frame = karplus_coupling_hz(angles_rad, VOGELI_PARAMS)
    assert per_frame.dtype == np.float64
    assert per_frame.shape == (2,)
    assert not per_frame.flags.writeable
    assert per_frame == pytest.approx([3.2525, 9.86], abs=1e-13)

    avg = average_karplus_coupling(angles_rad, VOGELI_PARAMS)
    assert isinstance(avg, KarplusAverage)
    assert avg.mean_hz.shape == (1,)
    assert not avg.mean_hz.flags.writeable
    assert avg.mean_hz[0] == pytest.approx(6.55625, abs=1e-13)
    assert avg.kish_neff == pytest.approx(2.0, abs=1e-15)
    assert avg.n_frames == 2

    # Mean-angle trap: evaluating J at mean(-60, -120) = -90 deg gives ~7.69869 Hz,
    # differing from the true observable average by 1.14244 Hz.
    expected_trap = 7.97 * 0.75 + 1.26 * (math.sqrt(3.0) / 2.0) + 0.63
    j_at_mean = karplus_coupling_hz([math.radians(-90.0)], VOGELI_PARAMS)[0]
    assert j_at_mean == pytest.approx(expected_trap, abs=1e-13)
    assert abs(j_at_mean - avg.mean_hz[0]) == pytest.approx(expected_trap - 6.55625, abs=1e-13)


def test_coordinates_through_compute_dihedrals_to_observables_and_phase_sign_discriminator():
    target_deg = np.array([-60.0, -120.0, -90.0, 180.0])
    coords = _four_atom_coords_for_dihedrals(np.deg2rad(target_deg))
    dihedrals_rad = compute_dihedrals(coords, [[0, 1, 2, 3]])
    assert dihedrals_rad.shape == (4, 1)
    assert np.rad2deg(dihedrals_rad[:, 0]) == pytest.approx(target_deg, abs=1e-12)

    # First two frames reproduce 6.55625 Hz end to end from Cartesian coordinates.
    two_frame_avg = average_karplus_coupling(dihedrals_rad[:2], VOGELI_PARAMS)
    assert two_frame_avg.mean_hz[0] == pytest.approx(6.55625, abs=1e-12)

    # Phase/sign discriminator: flipping phase_rad or reversing angle sign changes
    # the two-angle mean from 6.55625 Hz to 4.66625 Hz (1.89 Hz difference).
    flipped_phase = KarplusParameters(
        a_hz=VOGELI_PARAMS.a_hz,
        b_hz=VOGELI_PARAMS.b_hz,
        c_hz=VOGELI_PARAMS.c_hz,
        phase_rad=-VOGELI_PARAMS.phase_rad,
    )
    wrong_phase_avg = average_karplus_coupling(dihedrals_rad[:2], flipped_phase)
    wrong_sign_avg = average_karplus_coupling(-dihedrals_rad[:2], VOGELI_PARAMS)
    assert wrong_phase_avg.mean_hz[0] == pytest.approx(4.66625, abs=1e-12)
    assert wrong_sign_avg.mean_hz[0] == pytest.approx(4.66625, abs=1e-12)
    assert abs(wrong_phase_avg.mean_hz[0] - two_frame_avg.mean_hz[0]) == pytest.approx(
        1.89, abs=1e-12
    )

    # Trans planar +pi from compute_dihedrals sits cleanly inside a seam-crossing basin.
    seam_bounds = (5.0 * math.pi / 6.0, -5.0 * math.pi / 6.0)
    seam_mask = periodic_basin_mask(dihedrals_rad[:, 0], seam_bounds)
    assert seam_mask.tolist() == [False, False, False, True]


def test_weighted_karplus_normalization_log_shifts_zero_weights_and_periodic_equivalence():
    angles = np.deg2rad([-60.0, -120.0, 0.0])
    # Unnormalized log weights [ln(1), ln(3), -inf] -> normalized [0.25, 0.75, 0.0].
    # Exact mean = 0.25 * 3.2525 + 0.75 * 9.86 = 8.208125 Hz, Kish N_eff = 1.6.
    log_w = np.array([0.0, math.log(3.0), -math.inf])
    res = average_karplus_coupling(angles, VOGELI_PARAMS, log_weights=log_w)
    assert res.mean_hz[0] == pytest.approx(8.208125, abs=1e-13)
    assert res.kish_neff == pytest.approx(1.6, abs=1e-13)
    assert res.n_frames == 3

    # Invariance under large common additive log shifts past float64 exp overflow/underflow.
    for shift in (1000.0, -1000.0):
        shifted_lw = np.where(np.isfinite(log_w), log_w + shift, -math.inf)
        shifted = average_karplus_coupling(angles, VOGELI_PARAMS, log_weights=shifted_lw)
        assert shifted.mean_hz[0] == pytest.approx(res.mean_hz[0], abs=1e-11)
        assert shifted.kish_neff == pytest.approx(res.kish_neff, abs=1e-11)

    # Exact float64 shifts at +/-1e9 on exact-difference log weights stay accurate.
    exact_lw = np.array([0.0, 2.0, -math.inf])
    base_exact = average_karplus_coupling(angles, VOGELI_PARAMS, log_weights=exact_lw)
    for shift in (1e9, -1e9):
        shifted_exact_lw = np.where(np.isfinite(exact_lw), exact_lw + shift, -math.inf)
        shifted_exact = average_karplus_coupling(
            angles, VOGELI_PARAMS, log_weights=shifted_exact_lw
        )
        assert shifted_exact.mean_hz[0] == pytest.approx(base_exact.mean_hz[0], abs=1e-13)
        assert shifted_exact.kish_neff == pytest.approx(base_exact.kish_neff, abs=1e-13)

    # Periodic equivalence under integer multiples of 2*pi.
    shifted_angles = angles + 2.0 * math.pi * np.array([-3.0, 5.0, -1.0])
    per_res = average_karplus_coupling(shifted_angles, VOGELI_PARAMS, log_weights=log_w)
    assert per_res.mean_hz[0] == pytest.approx(res.mean_hz[0], abs=1e-12)

    # Highly unequal weights stay finite without underflow or NaN.
    extreme = average_karplus_coupling(
        angles, VOGELI_PARAMS, log_weights=np.array([0.0, -1000.0, -2000.0])
    )
    assert extreme.mean_hz[0] == pytest.approx(3.2525, abs=1e-13)
    assert extreme.kish_neff == pytest.approx(1.0, abs=1e-15)

    # Frame-by-torsion 2D array returns one mean per torsion matching 1D columns.
    angles_2d = np.column_stack([angles, -angles, angles + math.pi / 4.0])
    res_2d = average_karplus_coupling(angles_2d, VOGELI_PARAMS, log_weights=log_w)
    assert res_2d.mean_hz.shape == (3,)
    assert res_2d.kish_neff == pytest.approx(1.6, abs=1e-13)
    for col in range(3):
        col_res = average_karplus_coupling(angles_2d[:, col], VOGELI_PARAMS, log_weights=log_w)
        assert res_2d.mean_hz[col] == pytest.approx(col_res.mean_hz[0], abs=1e-14)


def test_analytic_mbar_reweighting_seam_basin_free_energy_and_empty_basin():
    # Bias-only two-state ensemble targeting u = 0 on two discrete angular basins:
    # - Basin A (seam-crossing [5*pi/6, -5*pi/6)): phi = pi
    # - Basin B ([-5*pi/6, 0)): phi = -2*pi/3 (-120 deg)
    # - Basin C ([0, 5*pi/6)): empty
    # Unbiased target (u = 0) has equilibrium populations P_A = 0.75, P_B = 0.25.
    # State 0 is unbiased (bias u_0 = 0): 15 frames in A, 5 frames in B.
    # State 1 lowers Basin B by bias u_1(B) = -ln(3) so P_1(A) = P_1(B) = 0.5:
    # 10 frames in A, 10 frames in B.
    n_a0, n_b0 = 15, 5
    n_a1, n_b1 = 10, 10
    n_k = np.array([n_a0 + n_b0, n_a1 + n_b1], dtype=np.int64)
    n_total = int(n_k.sum())

    phi_a = math.pi
    phi_b = -2.0 * math.pi / 3.0
    angles_phi = np.array(
        [phi_a] * n_a0 + [phi_b] * n_b0 + [phi_a] * n_a1 + [phi_b] * n_b1,
        dtype=np.float64,
    )
    is_b = np.isclose(angles_phi, phi_b)

    u_kn = np.zeros((2, n_total), dtype=np.float64)
    u_kn[1, is_b] = -math.log(3.0)

    mbar = solve_mbar(u_kn, n_k)
    assert mbar.converged
    assert mbar.overlap_eigenvalues[1] < 1.0

    # Periodic basin masks: Basin A crosses +/-pi, Basin B is interior, Basin C is empty.
    mask_a = periodic_basin_mask(angles_phi, (5.0 * math.pi / 6.0, -5.0 * math.pi / 6.0))
    mask_b = periodic_basin_mask(angles_phi, (-5.0 * math.pi / 6.0, 0.0))
    mask_c = periodic_basin_mask(angles_phi, (0.0, 5.0 * math.pi / 6.0))

    assert int(np.count_nonzero(mask_a)) == n_a0 + n_a1
    assert int(np.count_nonzero(mask_b)) == n_b0 + n_b1
    assert int(np.count_nonzero(mask_c)) == 0
    assert not np.any(mask_a & mask_b)
    assert np.all(mask_a | mask_b)

    # Pass explicit normalized mbar.log_weights after verifying convergence and overlap.
    sum_a = summarize_basin(mask_a, log_weights=mbar.log_weights)
    sum_b = summarize_basin(mask_b, log_weights=mbar.log_weights)
    sum_c = summarize_basin(mask_c, log_weights=mbar.log_weights)

    assert isinstance(sum_a, BasinSummary)
    assert sum_a.raw_count == 25
    assert sum_a.population == pytest.approx(0.75, abs=1e-12)
    assert sum_a.conditional_kish_neff == pytest.approx(25.0, abs=1e-12)

    assert sum_b.raw_count == 15
    assert sum_b.population == pytest.approx(0.25, abs=1e-12)
    assert sum_b.conditional_kish_neff == pytest.approx(15.0, abs=1e-12)

    # Empty basin reports zero count, zero population, and zero conditional Kish N_eff.
    assert sum_c == BasinSummary(raw_count=0, population=0.0, conditional_kish_neff=0.0)

    # Reuse existing basin_free_energy_difference directly on periodic_basin_mask outputs.
    kbt = 2.494339  # kJ/mol at 300 K
    delta_f, se = basin_free_energy_difference(
        mbar, u_kn, n_k, mask_a=mask_a, mask_b=mask_b, kbt=kbt
    )
    expected_df = kbt * math.log(3.0)
    assert delta_f == pytest.approx(expected_df, abs=1e-12)
    assert delta_f == pytest.approx(-kbt * math.log(sum_b.population / sum_a.population), abs=1e-12)
    assert se > 0.0

    # Empty basin never yields a fictitious free energy or fictitious conditional J.
    with pytest.raises(ValueError, match="at least one sample"):
        basin_free_energy_difference(mbar, u_kn, n_k, mask_a=mask_a, mask_b=mask_c, kbt=kbt)
    with pytest.raises(ValueError, match="positive mass"):
        average_karplus_coupling(
            angles_phi,
            VOGELI_PARAMS,
            log_weights=np.where(mask_c, mbar.log_weights, -math.inf),
        )

    # MBAR-weighted Karplus mean matches exact 0.75 * J(pi) + 0.25 * J(-2*pi/3),
    # whereas naive uniform pooling across biased states gives 0.625 * J(pi) + 0.375 * J(-2*pi/3).
    j_a = karplus_coupling_hz([phi_a], VOGELI_PARAMS)[0]
    j_b = karplus_coupling_hz([phi_b], VOGELI_PARAMS)[0]
    expected_mean = 0.75 * j_a + 0.25 * j_b
    naive_mean = 0.625 * j_a + 0.375 * j_b

    avg = average_karplus_coupling(angles_phi, VOGELI_PARAMS, log_weights=mbar.log_weights)
    assert avg.mean_hz[0] == pytest.approx(expected_mean, abs=1e-12)
    assert abs(avg.mean_hz[0] - naive_mean) > 0.6

    # Raw MBARResult object is not accepted directly: caller must validate and pass log_weights.
    with pytest.raises(TypeError, match="real numbers"):
        average_karplus_coupling(angles_phi, VOGELI_PARAMS, log_weights=mbar)  # type: ignore[arg-type]


def test_half_open_periodic_edges_full_turns_narrow_arcs_and_2d_basins():
    # Full-turn-equivalent samples and exact upper exclusion on [0, pi).
    full_turn_pts = np.array(
        [0.0, math.pi / 2.0, -math.pi / 2.0, -math.pi, math.pi, 2.0 * math.pi, 4.0 * math.pi]
    )
    half_circle = periodic_basin_mask(full_turn_pts, (0.0, math.pi))
    assert not half_circle.flags.writeable
    assert half_circle.tolist() == [True, True, False, False, False, True, True]

    # Equivalent endpoints modulo 2*pi must be rejected rather than producing a broken seam.
    with pytest.raises(ValueError, match="equivalent modulo 2\\*pi"):
        periodic_basin_mask(full_turn_pts, (0.0, 2.0 * math.pi))
    with pytest.raises(ValueError, match="equivalent modulo 2\\*pi"):
        periodic_basin_mask(full_turn_pts, (0.0, 4.0 * math.pi))
    with pytest.raises(ValueError, match="equivalent modulo 2\\*pi"):
        periodic_basin_mask(full_turn_pts, (-math.pi, math.pi))

    # Seam-crossing [5*pi/6, -5*pi/6): full-turn equivalents of lo included, hi excluded.
    lo = 5.0 * math.pi / 6.0
    hi = -5.0 * math.pi / 6.0
    seam_pts = np.array(
        [
            lo,
            lo + 2.0 * math.pi,
            lo - 2.0 * math.pi,
            math.pi,
            -math.pi,
            hi,
            hi + 2.0 * math.pi,
            hi - 2.0 * math.pi,
            0.0,
        ]
    )
    seam_arc = periodic_basin_mask(seam_pts, (lo, hi))
    comp_arc = periodic_basin_mask(seam_pts, (hi, lo))
    assert seam_arc.tolist() == [True, True, True, True, True, False, False, False, False]
    assert np.array_equal(comp_arc, ~seam_arc)

    # Narrow basin of width 1e-10 rad must not be swallowed by any broad tolerance.
    narrow_pts = np.array(
        [1.0, 1.0 + 2.0 * math.pi, 1.0 + 5e-11, 1.0 + 1e-10, 1.0 + 1e-10 + 2.0 * math.pi]
    )
    narrow_mask = periodic_basin_mask(narrow_pts, (1.0, 1.0 + 1e-10))
    assert narrow_mask.tolist() == [True, True, True, False, False]

    # 2D (phi, psi) periodic basin combining a seam-crossing phi arc and interior psi arc.
    phi_psi = np.array(
        [
            [math.pi, 0.0],
            [-math.pi, -0.2],
            [0.0, 0.0],
            [math.pi, 1.5],
        ],
        dtype=np.float64,
    )
    mask_2d = periodic_basin_mask(phi_psi, [(lo, hi), (-0.5, 0.5)])
    assert mask_2d.tolist() == [True, True, False, False]

    # Rare basin with tiny population retains exact conditional Kish N_eff, and
    # large common log shifts cancel cleanly without catastrophic precision loss.
    rare_mask = np.array([False, True, True, False], dtype=np.bool_)
    rare_lw = np.array([0.0, -500.0, -500.0, -math.inf])
    rare_summary = summarize_basin(rare_mask, log_weights=rare_lw)
    assert rare_summary.raw_count == 2
    assert rare_summary.population == pytest.approx(2.0 * math.exp(-500.0), rel=1e-12)
    assert rare_summary.conditional_kish_neff == pytest.approx(2.0, abs=1e-13)

    base_shift_lw = np.array([0.0, 2.0, 0.0, -math.inf])
    base_summary = summarize_basin(rare_mask, log_weights=base_shift_lw)
    shifted_summary = summarize_basin(
        rare_mask,
        log_weights=np.where(np.isfinite(base_shift_lw), base_shift_lw + 1e12, -math.inf),
    )
    assert shifted_summary.population == pytest.approx(base_summary.population, abs=1e-13)
    assert shifted_summary.conditional_kish_neff == pytest.approx(
        base_summary.conditional_kish_neff, abs=1e-13
    )

    # Non-empty raw mask carrying only -inf weight has zero population and zero Kish N_eff.
    zero_mass_basin = summarize_basin(
        np.array([True, False], dtype=np.bool_),
        log_weights=np.array([-math.inf, 0.0]),
    )
    assert zero_mass_basin == BasinSummary(raw_count=1, population=0.0, conditional_kish_neff=0.0)


def test_validation_rejects_invalid_inputs():
    valid_angles = np.array([-1.0, 1.0], dtype=np.float64)

    # Invalid KarplusParameters.
    with pytest.raises(ValueError, match="finite"):
        KarplusParameters(math.nan, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        KarplusParameters(1.0, math.inf, 0.0)
    with pytest.raises(TypeError, match="real scalar"):
        KarplusParameters(True, 0.0, 0.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="KarplusParameters"):
        karplus_coupling_hz(valid_angles, (1.0, 0.0, 0.0))  # type: ignore[arg-type]

    # Empty, wrong-rank, non-finite, bool, or complex angles.
    with pytest.raises(ValueError, match="non-empty"):
        karplus_coupling_hz([], VOGELI_PARAMS)
    with pytest.raises(ValueError, match="non-empty"):
        average_karplus_coupling(np.empty((2, 0)), VOGELI_PARAMS)
    with pytest.raises(ValueError, match="1D or 2D"):
        karplus_coupling_hz(np.zeros((2, 2, 2)), VOGELI_PARAMS)
    with pytest.raises(ValueError, match="finite"):
        average_karplus_coupling([0.0, math.nan], VOGELI_PARAMS)
    with pytest.raises(ValueError, match="finite"):
        periodic_basin_mask([0.0, math.inf], (-1.0, 1.0))
    with pytest.raises(TypeError, match="bool"):
        karplus_coupling_hz([True, 1.0], VOGELI_PARAMS)
    with pytest.raises(TypeError, match="complex"):
        karplus_coupling_hz(np.array([1.0 + 0j]), VOGELI_PARAMS)

    # Invalid log_weights: NaN, +inf, all -inf, mismatched length, bool.
    with pytest.raises(ValueError, match="NaN or \\+inf"):
        average_karplus_coupling(valid_angles, VOGELI_PARAMS, log_weights=[0.0, math.nan])
    with pytest.raises(ValueError, match="NaN or \\+inf"):
        average_karplus_coupling(valid_angles, VOGELI_PARAMS, log_weights=[0.0, math.inf])
    with pytest.raises(ValueError, match="positive mass"):
        average_karplus_coupling(valid_angles, VOGELI_PARAMS, log_weights=[-math.inf, -math.inf])
    with pytest.raises(ValueError, match="shape \\(2,\\)"):
        average_karplus_coupling(valid_angles, VOGELI_PARAMS, log_weights=[0.0, 0.0, 0.0])
    with pytest.raises(TypeError, match="bool"):
        average_karplus_coupling(valid_angles, VOGELI_PARAMS, log_weights=[True, False])

    # Invalid basin bounds and masks.
    with pytest.raises(ValueError, match="equivalent modulo 2\\*pi"):
        periodic_basin_mask(valid_angles, (1.0, 1.0))
    with pytest.raises(ValueError, match="one \\(low_rad, high_rad\\) pair per torsion"):
        periodic_basin_mask(np.zeros((2, 2)), [(-1.0, 1.0)])
    with pytest.raises(TypeError, match="boolean"):
        summarize_basin(np.array([1, 0]))
    with pytest.raises(ValueError, match="non-empty"):
        summarize_basin(np.array([], dtype=np.bool_))

    # Float64 overflow in Karplus coefficients fails closed.
    huge_params = KarplusParameters(a_hz=1e308, b_hz=1e308, c_hz=1e308)
    with pytest.raises(ValueError, match="overflowed float64"):
        karplus_coupling_hz([0.0], huge_params)


def test_admission_checked_once_no_top_level_reexport_and_no_solver_imports(monkeypatch):
    for name in (
        "BasinSummary",
        "KarplusAverage",
        "KarplusParameters",
        "average_karplus_coupling",
        "karplus_coupling_hz",
        "periodic_basin_mask",
        "summarize_basin",
    ):
        assert name not in mlx_atomistic.__all__

    calls: list[int] = []

    def record_admit(*, additional_bytes: int = 0) -> None:
        calls.append(additional_bytes)

    monkeypatch.setattr(_admission, "admit", record_admit)

    angles = np.linspace(-math.pi, math.pi, 100, dtype=np.float64).reshape(50, 2)
    lw = np.zeros(50, dtype=np.float64)

    karplus_coupling_hz(angles, VOGELI_PARAMS)
    assert len(calls) == 1 and calls[-1] > 0

    average_karplus_coupling(angles, VOGELI_PARAMS, log_weights=lw)
    assert len(calls) == 2 and calls[-1] > 0

    mask = periodic_basin_mask(angles, [(-1.0, 1.0), (2.0, -2.0)])
    assert len(calls) == 3 and calls[-1] > 0

    summarize_basin(mask, log_weights=lw)
    assert len(calls) == 4 and calls[-1] > 0

    # Structural bounded-scratch checks (load-invariant, no tracemalloc in CI):
    # - Unweighted average and periodic_basin_mask scratch stays independent of T (no N*T copy)
    #   and bounded by chunk size rather than scaling linearly with huge N.
    # - Weighted summarize_basin scratch is strictly bounded by chunk size (no full-N temporaries).
    # - Multi-chunk inputs (> 65536 frames) still check admission once and match exact values.
    n_large = 70_000
    base_col = np.zeros((n_large, 1), dtype=np.float64)
    wide_view = np.broadcast_to(base_col, (n_large, 16))
    calls.clear()
    avg_1 = average_karplus_coupling(base_col, VOGELI_PARAMS)
    req_avg_1 = calls[-1]
    avg_16 = average_karplus_coupling(wide_view, VOGELI_PARAMS)
    req_avg_16 = calls[-1]
    assert len(calls) == 2
    assert avg_16.mean_hz.shape == (16,)
    assert np.allclose(avg_16.mean_hz, avg_1.mean_hz[0], atol=1e-13)
    # Only the 1D output grows by 15 * 8 = 120 bytes (zero N*T scratch).
    assert req_avg_16 - req_avg_1 == 15 * 8

    calls.clear()
    m1 = periodic_basin_mask(base_col, [(-1.0, 1.0)])
    req_m1 = calls[-1]
    m16 = periodic_basin_mask(wide_view, [(-1.0, 1.0)] * 16)
    req_m16 = calls[-1]
    assert len(calls) == 2
    assert req_m16 == req_m1
    assert np.array_equal(m1, m16)

    large_lw = np.zeros(n_large, dtype=np.float64)
    calls.clear()
    s_large = summarize_basin(m1, log_weights=large_lw)
    req_s_large = calls[-1]
    assert len(calls) == 1
    assert s_large == BasinSummary(
        raw_count=n_large, population=1.0, conditional_kish_neff=float(n_large)
    )
    # Weighted summarize_basin stays bounded by _CHUNK_FRAMES even when N > _CHUNK_FRAMES.
    calls.clear()
    summarize_basin(
        np.broadcast_to(m1[:1], (2 * n_large,)),
        log_weights=np.broadcast_to(large_lw[:1], (2 * n_large,)),
    )
    assert len(calls) == 1 and calls[-1] == req_s_large

    # Admission refusal propagates MemoryError before allocating.
    def refuse(*, additional_bytes: int = 0) -> None:
        raise MemoryError(f"refused {additional_bytes}")

    monkeypatch.setattr(_admission, "admit", refuse)
    with pytest.raises(MemoryError, match="refused"):
        average_karplus_coupling(angles, VOGELI_PARAMS, log_weights=lw)

    # Fresh subprocess confirms dihedral_observables does not import MLX or MBAR solvers.
    script = """
import math, sys
from mlx_atomistic.dihedral_observables import (
    KarplusParameters,
    average_karplus_coupling,
    periodic_basin_mask,
    summarize_basin,
)
p = KarplusParameters(7.97, -1.26, 0.63, -math.pi / 3.0)
avg = average_karplus_coupling([-math.pi / 3.0, -2.0 * math.pi / 3.0], p)
assert abs(avg.mean_hz[0] - 6.55625) < 1e-12
m = periodic_basin_mask([0.0, 2.0 * math.pi, math.pi], (0.0, math.pi))
assert m.tolist() == [True, True, False]
assert summarize_basin(m).raw_count == 2
bad = sorted(
    mod for mod in sys.modules
    if mod in ("mlx", "scipy")
    or mod.startswith(("mlx.", "scipy.", "mlx_atomistic.enhanced_sampling"))
)
assert not bad, f"unexpected solver/runtime imports: {bad}"
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.data
def test_historical_101_frame_smoke_bundle_replay_when_digest_matches():
    bundle = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "enhanced-sampling-metadynamics"
        / "smoke-obc2"
        / "unbiased_trajectory.npz"
    )
    if not bundle.exists():
        pytest.skip("historical smoke-obc2 bundle is not present in this checkout")

    expected_sha256 = "74457132331d56d94a788512ff5a9325380469cfab4ebf9988cf876ce827ce02"
    actual_sha256 = hashlib.sha256(bundle.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        pytest.skip(f"bundle digest mismatch: {actual_sha256}")

    with np.load(bundle) as data:
        positions = np.asarray(data["positions_angstrom"], dtype=np.float64)

    angles = compute_dihedrals(positions, [(4, 6, 8, 14), (6, 8, 14, 16)])
    phi = angles[:, 0]
    psi = angles[:, 1]

    # Historical-input replay only (not equilibrium sampling or an Ala5 comparison).
    phi_avg = average_karplus_coupling(phi, VOGELI_PARAMS)
    assert phi_avg.mean_hz[0] == pytest.approx(8.2308053, abs=1e-6)
    assert phi_avg.kish_neff == pytest.approx(101.0, abs=1e-12)

    phi_cmean = math.atan2(float(np.mean(np.sin(phi))), float(np.mean(np.cos(phi))))
    assert karplus_coupling_hz([phi_cmean], VOGELI_PARAMS)[0] == pytest.approx(8.5716878, abs=1e-6)
    assert average_karplus_coupling(-phi, VOGELI_PARAMS).mean_hz[0] == pytest.approx(
        1.0753389, abs=1e-6
    )

    seam_bounds = (math.pi - math.pi / 6.0, math.pi + math.pi / 6.0)
    phi_seam = summarize_basin(periodic_basin_mask(phi, seam_bounds))
    psi_seam = summarize_basin(periodic_basin_mask(psi, seam_bounds))
    assert phi_seam.raw_count == 30
    assert psi_seam.raw_count == 62
