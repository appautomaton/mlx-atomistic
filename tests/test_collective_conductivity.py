"""Tests for weighted drift references and collective ionic conductivity window fits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell
from mlx_atomistic.displacement import (
    CollectiveChargeDisplacement,
    CollectiveConductivityFit,
    collective_charge_mean_squared_displacement,
    fit_collective_conductivity_window,
    multi_origin_tracer_mean_squared_displacement,
)

CUBIC = np.diag([10.0, 10.0, 10.0])
SKEWED = np.array([[10.0, 0.0, 0.0], [4.0, 9.0, 0.0], [-2.0, 3.0, 8.0]])

# Exact 2019 SI definitions for independent conversion verification.
SI_E_C = 1.602176634e-19
SI_KB_J_PER_K = 1.380649e-23


def _wrap(positions: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    fractional = positions @ np.linalg.inv(matrix)
    return (fractional - np.floor(fractional)) @ matrix


def _direct_weighted_collective_msd(
    unwrapped: np.ndarray,
    charges: Sequence[float] | np.ndarray,
    lags: list[int],
    *,
    particles: list[int] | None = None,
    drift_reference: list[int] | None = None,
    drift_reference_weights: Sequence[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = unwrapped if particles is None else unwrapped[:, particles, :]
    if drift_reference is not None:
        ref = unwrapped[:, drift_reference, :]
        if drift_reference_weights is None:
            ref_pos = np.mean(ref, axis=1, keepdims=True)
        else:
            w = np.asarray(drift_reference_weights, dtype=np.float64)
            w = w / np.sum(w)
            ref_pos = np.einsum("i,tik->tk", w, ref)[:, None, :]
        selected = selected - ref_pos
    q = np.asarray(charges, dtype=np.float64)
    q_sq = q * q
    total = np.empty(len(lags), dtype=np.float64)
    self_term = np.empty(len(lags), dtype=np.float64)
    cross = np.empty(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        if lag == 0:
            total[idx] = 0.0
            self_term[idx] = 0.0
            cross[idx] = 0.0
        else:
            diffs = selected[lag:] - selected[:-lag]
            collective = np.einsum("i,tik->tk", q, diffs)
            total[idx] = float(np.mean(np.sum(collective * collective, axis=-1)))
            self_term[idx] = float(
                np.mean(np.sum(q_sq[None, :] * np.sum(diffs * diffs, axis=-1), axis=-1))
            )
            cross[idx] = total[idx] - self_term[idx]
    return total, self_term, cross


def _make_curve(
    lag_times: np.ndarray,
    total: np.ndarray,
    self_msd: np.ndarray,
    cross: np.ndarray | None = None,
    *,
    origin_counts: np.ndarray | None = None,
    net_charge: float = 0.0,
    largest_step: float = 0.1,
) -> CollectiveChargeDisplacement:
    t = np.asarray(lag_times)
    tot = np.asarray(total)
    slf = np.asarray(self_msd)
    crs = (tot - slf) if cross is None else np.asarray(cross)
    cnt = (
        np.arange(t.size, 0, -1, dtype=np.int64)
        if origin_counts is None
        else np.asarray(origin_counts)
    )
    return CollectiveChargeDisplacement(
        lag_times=t,
        origin_counts=cnt,
        total_mean_squared=tot,
        self_mean_squared=slf,
        cross_mean_squared=crs,
        net_charge=net_charge,
        largest_step=largest_step,
    )


def test_weighted_reference_shifts_charged_subgroup_and_leaves_neutral_total_invariant():
    # Atom 0: Na+ (+1) moving at v = (1.0, 0, 0).
    # Atom 1: negative partner (-1) for neutral control moving at v = (-0.5, 0, 0).
    # Atom 2: heavy host Ga (mass 70) moving at v_Ga = (0.6, 0, 0).
    # Atom 3: light host Cl (mass 35) stationary at v_Cl = (0.0, 0, 0).
    n_frames = 10
    lags = [0, 1, 2, 4]
    lag_arr = np.array(lags, dtype=np.float64)
    velocities = np.array(
        [[1.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    frames = [velocities * t for t in range(n_frames)]

    # Arithmetic centroid of {2, 3}: v_arith = 0.3 -> Na+ relative v = 0.7 -> MSD = 0.49 * lag^2.
    # Mass-weighted COM (70, 35): v_com = 0.4 -> Na+ relative v = 0.6 -> MSD = 0.36 * lag^2 < 0.49.
    # Reversed masses (35, 70): v_com = 0.2 -> Na+ relative v = 0.8 -> MSD = 0.64 * lag^2 > 0.49.
    arith = collective_charge_mean_squared_displacement(
        frames,
        charges=[1.0],
        frame_interval=1.0,
        lags=lags,
        cell=None,
        particles=[0],
        drift_reference=[2, 3],
    )
    heavy_com = collective_charge_mean_squared_displacement(
        frames,
        charges=[1.0],
        frame_interval=1.0,
        lags=lags,
        cell=None,
        particles=[0],
        drift_reference=[2, 3],
        drift_reference_weights=[70.0, 35.0],
    )
    light_com = collective_charge_mean_squared_displacement(
        frames,
        charges=[1.0],
        frame_interval=1.0,
        lags=lags,
        cell=None,
        particles=[0],
        drift_reference=[2, 3],
        drift_reference_weights=[35.0, 70.0],
    )
    np.testing.assert_allclose(arith.total_mean_squared, 0.49 * lag_arr**2, rtol=1e-12)
    np.testing.assert_allclose(heavy_com.total_mean_squared, 0.36 * lag_arr**2, rtol=1e-12)
    np.testing.assert_allclose(light_com.total_mean_squared, 0.64 * lag_arr**2, rtol=1e-12)
    assert heavy_com.total_mean_squared[-1] < arith.total_mean_squared[-1]
    assert light_com.total_mean_squared[-1] > arith.total_mean_squared[-1]

    # Tracer multi-origin MSD shares the exact same weighted reference frame.
    tracer_heavy = multi_origin_tracer_mean_squared_displacement(
        frames,
        frame_interval=1.0,
        lags=lags,
        cell=None,
        particles=[0],
        drift_reference=[2, 3],
        drift_reference_weights=[70.0, 35.0],
    )
    np.testing.assert_allclose(tracer_heavy.mean_squared, 0.36 * lag_arr**2, rtol=1e-12)

    # Equal weights reproduce the default arithmetic centroid exactly.
    equal_w = collective_charge_mean_squared_displacement(
        frames,
        charges=[1.0],
        frame_interval=1.0,
        lags=lags,
        cell=None,
        particles=[0],
        drift_reference=[2, 3],
        drift_reference_weights=[42.0, 42.0],
    )
    np.testing.assert_allclose(equal_w.total_mean_squared, arith.total_mean_squared, rtol=1e-14)

    # Neutral group [+1, -1]: total MSD is invariant to reference weights, while self/cross shift.
    neutral_arith = collective_charge_mean_squared_displacement(
        frames,
        charges=[1.0, -1.0],
        frame_interval=1.0,
        lags=lags,
        cell=None,
        particles=[0, 1],
        drift_reference=[2, 3],
    )
    neutral_com = collective_charge_mean_squared_displacement(
        frames,
        charges=[1.0, -1.0],
        frame_interval=1.0,
        lags=lags,
        cell=None,
        particles=[0, 1],
        drift_reference=[2, 3],
        drift_reference_weights=[70.0, 35.0],
    )
    assert neutral_arith.net_charge == 0.0
    np.testing.assert_allclose(neutral_com.total_mean_squared, 2.25 * lag_arr**2, rtol=1e-12)
    np.testing.assert_allclose(
        neutral_com.total_mean_squared, neutral_arith.total_mean_squared, rtol=1e-12
    )
    assert not np.allclose(neutral_com.self_mean_squared, neutral_arith.self_mean_squared)
    np.testing.assert_allclose(
        neutral_com.self_mean_squared + neutral_com.cross_mean_squared,
        neutral_com.total_mean_squared,
        rtol=1e-12,
    )


@pytest.mark.parametrize("matrix", [CUBIC, SKEWED], ids=["cubic", "skewed"])
@pytest.mark.parametrize("as_mlx", [False, True], ids=["numpy", "mlx"])
def test_weighted_reference_permutation_rescaling_and_periodic_crossings(matrix, as_mlx):
    rng = np.random.default_rng(41)
    n_frames = 30
    # Atoms 0 and 1 are charged ions (+1, +1) while atoms 2, 3, and 4 form an unequal-mass host.
    steps = np.zeros((n_frames - 1, 5, 3), dtype=np.float64)
    steps[:, 0, :] = np.array([1.1, -0.6, 0.4]) + rng.uniform(-0.2, 0.2, size=(n_frames - 1, 3))
    steps[:, 1, :] = np.array([0.8, -0.4, 0.5]) + rng.uniform(-0.2, 0.2, size=(n_frames - 1, 3))
    steps[:, 2, :] = np.array([0.9, 0.3, -0.2]) + rng.uniform(-0.1, 0.1, size=(n_frames - 1, 3))
    steps[:, 3, :] = np.array([-0.5, 0.7, 0.6]) + rng.uniform(-0.1, 0.1, size=(n_frames - 1, 3))
    steps[:, 4, :] = np.array([0.1, -0.8, -0.5]) + rng.uniform(-0.1, 0.1, size=(n_frames - 1, 3))

    base = np.array(
        [[9.3, 1.2, 8.7], [0.4, 8.9, 2.1], [9.6, 9.1, 0.3], [0.2, 0.4, 9.5], [5.0, 5.0, 5.0]]
    )
    path = base + np.concatenate([np.zeros((1, 5, 3)), np.cumsum(steps, axis=0)], axis=0)
    # Confirm every reference atom crosses periodic boundaries.
    assert np.ptp(np.floor(path[:, 2:5, :] @ np.linalg.inv(matrix)), axis=0).max() >= 2

    wrapped = [
        mx.array(_wrap(frame, matrix), dtype=mx.float32) if as_mlx else _wrap(frame, matrix)
        for frame in path
    ]
    lags = [0, 1, 4, 9]
    ref_sorted = [2, 3, 4]
    masses_sorted = [69.723, 35.45, 12.011]
    ref_perm = [4, 2, 3]
    masses_perm = [12.011, 69.723, 35.45]

    exp_tot, exp_self, exp_cross = _direct_weighted_collective_msd(
        path,
        [1.0, 1.0],
        lags,
        particles=[0, 1],
        drift_reference=ref_sorted,
        drift_reference_weights=masses_sorted,
    )
    tol = 1e-3 if as_mlx else 1e-11

    res_sorted = collective_charge_mean_squared_displacement(
        wrapped,
        charges=[1.0, 1.0],
        frame_interval=0.5,
        lags=lags,
        cell=Cell(matrix),
        particles=[0, 1],
        drift_reference=ref_sorted,
        drift_reference_weights=masses_sorted,
    )
    res_perm = collective_charge_mean_squared_displacement(
        wrapped,
        charges=[1.0, 1.0],
        frame_interval=0.5,
        lags=lags,
        cell=Cell(matrix),
        particles=[0, 1],
        drift_reference=ref_perm,
        drift_reference_weights=masses_perm,
    )
    res_wrong_order = collective_charge_mean_squared_displacement(
        wrapped,
        charges=[1.0, 1.0],
        frame_interval=0.5,
        lags=lags,
        cell=Cell(matrix),
        particles=[0, 1],
        drift_reference=ref_perm,
        drift_reference_weights=masses_sorted,
    )

    np.testing.assert_allclose(res_sorted.total_mean_squared, exp_tot, rtol=tol, atol=tol)
    np.testing.assert_allclose(res_sorted.self_mean_squared, exp_self, rtol=tol, atol=tol)
    np.testing.assert_allclose(res_sorted.cross_mean_squared, exp_cross, rtol=tol, atol=tol)
    np.testing.assert_allclose(
        res_perm.total_mean_squared, res_sorted.total_mean_squared, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        res_perm.self_mean_squared, res_sorted.self_mean_squared, rtol=1e-12, atol=1e-12
    )
    assert not np.allclose(res_wrong_order.total_mean_squared, res_sorted.total_mean_squared)

    # Also verify particles=None with unsorted drift_reference and permuted weights.
    all_perm = multi_origin_tracer_mean_squared_displacement(
        wrapped,
        frame_interval=0.5,
        lags=lags,
        cell=Cell(matrix),
        particles=None,
        drift_reference=ref_perm,
        drift_reference_weights=masses_perm,
    )
    all_sorted = multi_origin_tracer_mean_squared_displacement(
        wrapped,
        frame_interval=0.5,
        lags=lags,
        cell=Cell(matrix),
        particles=None,
        drift_reference=ref_sorted,
        drift_reference_weights=masses_sorted,
    )
    np.testing.assert_allclose(all_perm.mean_squared, all_sorted.mean_squared, rtol=1e-12)

    # Common positive rescaling across 600 orders of magnitude is invariant without overflow.
    if not as_mlx:
        for factor in (1e-300, 1e-100, 1e100, 1e300):
            rescaled = collective_charge_mean_squared_displacement(
                wrapped,
                charges=[1.0, 1.0],
                frame_interval=0.5,
                lags=lags,
                cell=Cell(matrix),
                particles=[0, 1],
                drift_reference=ref_perm,
                drift_reference_weights=[m * factor for m in masses_perm],
            )
            np.testing.assert_allclose(
                rescaled.total_mean_squared, res_sorted.total_mean_squared, rtol=1e-12
            )


def test_weighted_reference_validation_and_pre_admission_refusal(monkeypatch):
    frame = np.zeros((4, 3), dtype=np.float64)

    # Missing drift_reference is rejected on both tracer and collective entry points.
    with pytest.raises(ValueError, match="drift_reference is required"):
        multi_origin_tracer_mean_squared_displacement(
            [frame, frame],
            frame_interval=1.0,
            lags=[0, 1],
            cell=None,
            drift_reference_weights=[1.0, 2.0],
        )
    with pytest.raises(ValueError, match="drift_reference is required"):
        collective_charge_mean_squared_displacement(
            [frame, frame],
            charges=[1.0, -1.0],
            frame_interval=1.0,
            lags=[0, 1],
            cell=None,
            particles=[0, 1],
            drift_reference_weights=[1.0, 2.0],
        )

    for bad_type in (
        1.0,
        "12",
        [True, False],
        [1.0, True],
        np.array([True, True]),
        mx.array([True, True]),
        [1.0 + 0j, 2.0],
        ["1.0", "2.0"],
    ):
        with pytest.raises(TypeError, match="drift_reference_weights"):
            multi_origin_tracer_mean_squared_displacement(
                [frame, frame],
                frame_interval=1.0,
                lags=[0, 1],
                cell=None,
                drift_reference=[2, 3],
                drift_reference_weights=bad_type,  # type: ignore[arg-type]
            )

    for bad_val in (
        [],
        range(0),
        range(0, 2),
        range(-2, 0),
        [[1.0, 2.0]],
        [0.0, 1.0],
        [-1.0, 2.0],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [10**400, 1.0],
        [1.0],
        [1.0, 2.0, 3.0],
        np.array([0.0, 1.0]),
        mx.array([-1.0, 1.0]),
    ):
        with pytest.raises(ValueError, match="drift_reference_weights"):
            collective_charge_mean_squared_displacement(
                [frame, frame],
                charges=[1.0, -1.0],
                frame_interval=1.0,
                lags=[0, 1],
                cell=None,
                particles=[0, 1],
                drift_reference=[2, 3],
                drift_reference_weights=bad_val,
            )

    # Valid range and mx.array weights work.
    res_range = multi_origin_tracer_mean_squared_displacement(
        [frame, frame + 1.0],
        frame_interval=1.0,
        lags=[0, 1],
        cell=None,
        particles=[0],
        drift_reference=[2, 3],
        drift_reference_weights=range(1, 3),
    )
    res_mx = multi_origin_tracer_mean_squared_displacement(
        [frame, frame + 1.0],
        frame_interval=1.0,
        lags=[0, 1],
        cell=None,
        particles=[0],
        drift_reference=[2, 3],
        drift_reference_weights=mx.array([1.0, 2.0], dtype=mx.float32),
    )
    np.testing.assert_allclose(res_range.mean_squared, [0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(res_mx.mean_squared, [0.0, 0.0], atol=1e-14)

    # Weights with a wrong length fail before the memory request. Only short ones are read first.
    class _UnreadWeights(Sequence):
        def __len__(self) -> int:
            return 2_000

        def __getitem__(self, index):
            pytest.fail(f"read weight {index} before the memory request")

    def deny(*, additional_bytes: int) -> int:
        raise MemoryError("budget exhausted")

    monkeypatch.setattr(_admission, "admit", deny)
    with pytest.raises(ValueError, match="drift_reference_weights has length"):
        multi_origin_tracer_mean_squared_displacement(
            [frame],
            frame_interval=1.0,
            lags=[0],
            cell=None,
            particles=[0],
            drift_reference=[2, 3],
            drift_reference_weights=_UnreadWeights(),
        )


def test_conductivity_si_conversion_intercept_origin_order_and_reference_scale():
    # Independent SI conversion check matching Na3GaCl6 450 K geometry and window
    # (81 Na+, V = 7009.250496334958 A^3, T = 450 K, 500..2000 ps every 10 ps).
    volume = 7009.250496334958
    temperature = 450.0
    n_ions = 81
    slope_total = n_ions * 0.02022785
    slope_self = n_ions * 0.01104197
    slope_cross = slope_total - slope_self

    # Independent SI arithmetic: (e^2 * 1e-20 / 1e-12) / (6 * V * 1e-30 * k_B * T).
    si_factor = (SI_E_C**2 * 1e-20 / 1e-12) / (6.0 * (volume * 1e-30) * SI_KB_J_PER_K * temperature)
    expected_total = slope_total * si_factor
    expected_self = slope_self * si_factor
    expected_distinct = slope_cross * si_factor
    assert expected_total == pytest.approx(1.60967034, rel=1e-6)
    assert expected_self == pytest.approx(0.87868590, rel=1e-6)
    assert expected_distinct == pytest.approx(0.73098443, rel=1e-6)

    # Full grid 0..2500 ps every 10 ps with nonlinear distortion strictly outside 500..2000 ps.
    t = np.arange(0.0, 2501.0, 10.0, dtype=np.float64)
    tot = 123.4 + slope_total * t
    slf = 45.6 + slope_self * t
    crs = tot - slf
    outside = (t < 500.0) | (t > 2000.0)
    tot[outside] = np.where(t[outside] == 0.0, 0.0, 5000.0 + 3.0 * t[outside])
    slf[outside] = np.where(t[outside] == 0.0, 0.0, 4000.0 + 1.0 * t[outside])
    crs[outside] = tot[outside] - slf[outside]

    curve_a = _make_curve(t, tot, slf, crs, net_charge=81.0)
    # Reordered lags, wildly unequal origin_counts, and shifted nonzero intercepts.
    rng = np.random.default_rng(7)
    perm = rng.permutation(t.size)
    unequal_counts = rng.integers(1, 50_000, size=t.size, dtype=np.int64)
    tot_b = tot.copy()
    slf_b = slf.copy()
    tot_b[~outside] += 700.0
    slf_b[~outside] += 250.0
    crs_b = tot_b - slf_b
    curve_b = _make_curve(
        t[perm],
        tot_b[perm],
        slf_b[perm],
        crs_b[perm],
        origin_counts=unequal_counts,
        net_charge=81.0,
    )

    fit_single = fit_collective_conductivity_window(
        [curve_a],
        time_window=(500.0, 2000.0),
        volume_angstrom3=volume,
        temperature_k=temperature,
        reference_frame="mass-weighted Ga/Cl framework COM",
    )
    assert isinstance(fit_single, CollectiveConductivityFit)
    assert fit_single.lag_times.size == 151
    assert fit_single.lag_times[0] == 500.0 and fit_single.lag_times[-1] == 2000.0
    assert fit_single.volume_angstrom3 == volume
    assert fit_single.temperature_k == temperature
    assert fit_single.reference_frame == "mass-weighted Ga/Cl framework COM"
    assert fit_single.standard_error is None
    assert fit_single.self_standard_error is None
    assert fit_single.distinct_standard_error is None
    assert fit_single.mean_apparent_conductivity == pytest.approx(expected_total, rel=1e-12)
    assert fit_single.mean_self_conductivity == pytest.approx(expected_self, rel=1e-12)
    assert fit_single.mean_distinct_conductivity == pytest.approx(expected_distinct, rel=1e-12)
    assert fit_single.total_intercepts[0] == pytest.approx(123.4, rel=1e-11)
    assert fit_single.self_intercepts[0] == pytest.approx(45.6, rel=1e-11)
    assert fit_single.distinct_intercepts[0] == pytest.approx(123.4 - 45.6, rel=1e-11)
    assert fit_single.mean_early_apparent_conductivity == pytest.approx(expected_total, rel=1e-12)
    assert fit_single.mean_late_apparent_conductivity == pytest.approx(expected_total, rel=1e-12)

    fit_reordered = fit_collective_conductivity_window(
        [curve_b],
        time_window=(500.0, 2000.0),
        volume_angstrom3=volume,
        temperature_k=temperature,
        reference_frame="mass-weighted Ga/Cl framework COM",
    )
    assert fit_reordered.mean_apparent_conductivity == pytest.approx(expected_total, rel=1e-12)
    assert fit_reordered.mean_self_conductivity == pytest.approx(expected_self, rel=1e-12)
    assert fit_reordered.mean_distinct_conductivity == pytest.approx(expected_distinct, rel=1e-12)
    assert fit_reordered.total_intercepts[0] == pytest.approx(823.4, rel=1e-11)
    assert fit_reordered.self_intercepts[0] == pytest.approx(295.6, rel=1e-11)

    for arr in (
        fit_single.lag_times,
        fit_single.apparent_conductivities,
        fit_single.self_conductivities,
        fit_single.distinct_conductivities,
        fit_single.total_intercepts,
        fit_single.self_intercepts,
        fit_single.distinct_intercepts,
        fit_single.early_apparent_conductivities,
        fit_single.late_apparent_conductivities,
    ):
        assert not arr.flags.writeable


def test_canceling_reinforcing_negative_cross_replicated_and_early_late():
    t = np.arange(0.0, 21.0, 1.0, dtype=np.float64)
    volume = 1000.0
    temperature = 300.0
    si_factor = (SI_E_C**2 * 1e22) / (6.0 * volume * SI_KB_J_PER_K * temperature)

    # Equal self slope (2.0) with canceling (cross = -self) vs reinforcing (cross = +self) currents.
    self_y = 2.0 * t
    cancel = _make_curve(t, np.zeros_like(t), self_y, -self_y, net_charge=0.0)
    reinforce = _make_curve(t, 4.0 * t, self_y, self_y, net_charge=0.0)
    neg_cross = _make_curve(t, 1.4 * t, self_y, -0.6 * t, net_charge=0.0)

    fit_cancel = fit_collective_conductivity_window(
        [cancel], time_window=(2.0, 18.0), volume_angstrom3=volume, temperature_k=temperature
    )
    fit_reinforce = fit_collective_conductivity_window(
        [reinforce], time_window=(2.0, 18.0), volume_angstrom3=volume, temperature_k=temperature
    )
    fit_neg = fit_collective_conductivity_window(
        [neg_cross], time_window=(2.0, 18.0), volume_angstrom3=volume, temperature_k=temperature
    )

    assert fit_cancel.reference_frame is None
    assert fit_cancel.mean_apparent_conductivity == pytest.approx(0.0, abs=1e-15)
    assert fit_cancel.mean_self_conductivity == pytest.approx(2.0 * si_factor, rel=1e-12)
    assert fit_cancel.mean_distinct_conductivity == pytest.approx(-2.0 * si_factor, rel=1e-12)

    assert fit_reinforce.mean_apparent_conductivity == pytest.approx(4.0 * si_factor, rel=1e-12)
    assert fit_reinforce.mean_self_conductivity == pytest.approx(2.0 * si_factor, rel=1e-12)
    assert fit_reinforce.mean_distinct_conductivity == pytest.approx(2.0 * si_factor, rel=1e-12)

    assert fit_neg.mean_apparent_conductivity == pytest.approx(1.4 * si_factor, rel=1e-12)
    assert fit_neg.mean_distinct_conductivity == pytest.approx(-0.6 * si_factor, rel=1e-12)
    assert fit_neg.mean_apparent_conductivity == pytest.approx(
        fit_neg.mean_self_conductivity + fit_neg.mean_distinct_conductivity, rel=1e-12
    )

    # Negative fitted slopes on decreasing nonnegative curves remain signed.
    decreasing_tot = np.maximum(50.0 - 1.5 * t, 0.0)
    decreasing_self = np.maximum(60.0 - 2.0 * t, 0.0)
    dec_curve = _make_curve(t, decreasing_tot, decreasing_self, decreasing_tot - decreasing_self)
    fit_dec = fit_collective_conductivity_window(
        [dec_curve], time_window=(2.0, 10.0), volume_angstrom3=volume, temperature_k=temperature
    )
    assert fit_dec.mean_apparent_conductivity == pytest.approx(-1.5 * si_factor, rel=1e-12)
    assert fit_dec.mean_self_conductivity == pytest.approx(-2.0 * si_factor, rel=1e-12)
    assert fit_dec.mean_distinct_conductivity == pytest.approx(0.5 * si_factor, rel=1e-12)

    # Replicated statistics across 3 independent replicas with piecewise early/late curvature.
    # Window [1..8] splits into early [1, 2, 3, 4] and late [5, 6, 7, 8].
    t_pw = np.arange(0.0, 10.0, 1.0, dtype=np.float64)
    replicas = []
    early_slopes = [1.0, 2.0, 3.0]
    late_slopes = [4.0, 5.0, 6.0]
    self_slopes = [2.0, 2.5, 3.0]
    for e_s, l_s, s_s in zip(early_slopes, late_slopes, self_slopes, strict=True):
        tot_pw = np.where(t_pw <= 4.0, e_s * t_pw, e_s * 4.0 + l_s * (t_pw - 4.0))
        slf_pw = s_s * t_pw
        replicas.append(_make_curve(t_pw, tot_pw, slf_pw, tot_pw - slf_pw))

    fit_rep = fit_collective_conductivity_window(
        replicas, time_window=(1.0, 8.0), volume_angstrom3=volume, temperature_k=temperature
    )
    np.testing.assert_allclose(
        fit_rep.early_apparent_conductivities, np.array(early_slopes) * si_factor, rtol=1e-12
    )
    np.testing.assert_allclose(
        fit_rep.late_apparent_conductivities, np.array(late_slopes) * si_factor, rtol=1e-12
    )
    assert fit_rep.mean_early_apparent_conductivity == pytest.approx(2.0 * si_factor, rel=1e-12)
    assert fit_rep.mean_late_apparent_conductivity == pytest.approx(5.0 * si_factor, rel=1e-12)

    np.testing.assert_allclose(
        fit_rep.apparent_conductivities,
        fit_rep.self_conductivities + fit_rep.distinct_conductivities,
        rtol=1e-12,
    )
    assert fit_rep.standard_error == pytest.approx(
        float(np.std(fit_rep.apparent_conductivities, ddof=1)) / np.sqrt(3.0), rel=1e-12
    )
    assert fit_rep.self_standard_error == pytest.approx(
        float(np.std(fit_rep.self_conductivities, ddof=1)) / np.sqrt(3.0), rel=1e-12
    )
    assert fit_rep.distinct_standard_error == pytest.approx(
        float(np.std(fit_rep.distinct_conductivities, ddof=1)) / np.sqrt(3.0), rel=1e-12
    )


def test_end_to_end_tiny_coordinate_chain_with_weighted_reference():
    # Two wrapped periodic replicas: 2 mobile +1 ions + 2 host atoms of masses (70, 35)
    # drifting across periodic boundaries. Use ballistic velocities in host COM frame so the
    # analytic total, self, and cross MSDs are exact polynomials on a tiny trajectory.
    cell = Cell(CUBIC)
    lags = list(range(0, 9))
    v_host_a = np.array([0.6, 0.0, 0.0])
    v_host_b = np.array([0.0, 0.0, 0.0])
    v_com = (70.0 * v_host_a + 35.0 * v_host_b) / 105.0  # (0.4, 0, 0)

    replicas = []
    # Replica 0: co-moving ions in COM frame -> positive distinct conductivity.
    # Replica 1: counter-moving ions in COM frame -> negative distinct conductivity canceling total.
    for v_ion0_rel, v_ion1_rel in (
        (np.array([0.3, 0.0, 0.0]), np.array([0.3, 0.0, 0.0])),
        (np.array([0.3, 0.0, 0.0]), np.array([-0.3, 0.0, 0.0])),
    ):
        vel = np.stack([v_ion0_rel + v_com, v_ion1_rel + v_com, v_host_a, v_host_b])
        start = np.array([[9.5, 1.0, 2.0], [0.5, 2.0, 3.0], [9.2, 5.0, 5.0], [1.0, 6.0, 7.0]])
        frames = [_wrap(start + vel * t, CUBIC) for t in range(14)]
        replicas.append(
            collective_charge_mean_squared_displacement(
                frames,
                charges=[1.0, 1.0],
                frame_interval=0.5,
                lags=lags,
                cell=cell,
                particles=[0, 1],
                drift_reference=[3, 2],
                drift_reference_weights=[35.0, 70.0],
            )
        )

    # Charged subgroup requires explicit reference_frame.
    with pytest.raises(ValueError, match="reference_frame"):
        fit_collective_conductivity_window(
            replicas,
            time_window=(1.0, 4.0),
            volume_angstrom3=1000.0,
            temperature_k=300.0,
        )

    fit = fit_collective_conductivity_window(
        replicas,
        time_window=(1.0, 4.0),
        volume_angstrom3=1000.0,
        temperature_k=300.0,
        reference_frame="mass-weighted host COM",
    )
    assert fit.reference_frame == "mass-weighted host COM"
    # Replica 0: co-moving -> total = 2 * self, distinct = +self > 0.
    assert fit.apparent_conductivities[0] == pytest.approx(
        2.0 * fit.self_conductivities[0], rel=1e-11
    )
    assert fit.distinct_conductivities[0] == pytest.approx(fit.self_conductivities[0], rel=1e-11)
    # Replica 1: counter-moving -> total = 0, distinct = -self < 0.
    assert fit.apparent_conductivities[1] == pytest.approx(0.0, abs=1e-12)
    assert fit.self_conductivities[1] == pytest.approx(fit.self_conductivities[0], rel=1e-11)
    assert fit.distinct_conductivities[1] == pytest.approx(-fit.self_conductivities[1], rel=1e-11)
    assert fit.standard_error is not None and fit.standard_error > 0.0
    assert fit.self_standard_error == pytest.approx(0.0, abs=1e-12)


def test_conductivity_validation_decomposition_tolerance_and_refusal_before_work(monkeypatch):
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    tot = 2.0 * t
    slf = 1.2 * t
    crs = tot - slf
    good = _make_curve(t, tot, slf, crs)

    # Cancellation with float64 machine rounding is accepted.
    canceled_tiny_round = _make_curve(
        t,
        np.full_like(t, 2.6e-30),
        np.full_like(t, 6.75),
        np.full_like(t, -6.75 + 1e-15),
    )
    fit_ok = fit_collective_conductivity_window(
        [canceled_tiny_round], time_window=(1.0, 4.0), volume_angstrom3=1000.0, temperature_k=300.0
    )
    assert fit_ok.mean_apparent_conductivity == pytest.approx(0.0, abs=1e-15)

    # Float32 rounding is accepted within dtype precision.
    f32_curve = _make_curve(
        t.astype(np.float32),
        (10.0 * t + 1.0).astype(np.float32),
        (6.7 * t + 0.3).astype(np.float32),
        (3.3 * t + 0.7).astype(np.float32),
    )
    fit_f32 = fit_collective_conductivity_window(
        [f32_curve], time_window=(1.0, 4.0), volume_angstrom3=1000.0, temperature_k=300.0
    )
    assert np.isfinite(fit_f32.mean_apparent_conductivity)

    # Incompatible decompositions are rejected (including at tiny scale and on canceled curves).
    for bad_curve in (
        _make_curve(t, tot, slf, crs + 1e-5),
        _make_curve(t, np.zeros_like(t), np.full_like(t, 6.75), np.full_like(t, -6.74)),
        _make_curve(t, np.full_like(t, 1e-14), np.full_like(t, 1e-14), np.full_like(t, 1e-14)),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            fit_collective_conductivity_window(
                [bad_curve], time_window=(1.0, 4.0), volume_angstrom3=1000.0, temperature_k=300.0
            )

    # Negative total or self MSD, nonfinite values, bad grids, bad windows, bad scalars/frames.
    neg_tot = tot.copy()
    neg_tot[2] = -1e-6
    neg_slf = slf.copy()
    neg_slf[2] = -1e-6
    nan_crs = crs.copy()
    nan_crs[2] = np.nan
    for bad_curve, match in (
        (_make_curve(t, neg_tot, slf, neg_tot - slf), "total_mean_squared"),
        (_make_curve(t, tot, neg_slf, tot - neg_slf), "self_mean_squared"),
        (_make_curve(t, tot, slf, nan_crs), "cross_mean_squared"),
        (_make_curve(t, tot, slf, crs, origin_counts=np.zeros(t.size, dtype=np.int64)), "origin"),
        (_make_curve(np.array([0.0, 1.0, 1.0, 2.0, 3.0, 4.0]), tot, slf, crs), "duplicate"),
        (_make_curve(t, tot, slf, crs, net_charge=float("nan")), "net_charge"),
        (_make_curve(t, tot, slf, crs, net_charge=1.0), "reference_frame"),
    ):
        with pytest.raises(ValueError, match=match):
            fit_collective_conductivity_window(
                [bad_curve], time_window=(1.0, 4.0), volume_angstrom3=1000.0, temperature_k=300.0
            )

    with pytest.raises(ValueError, match="common lag_times"):
        fit_collective_conductivity_window(
            [good, _make_curve(t + 0.5, tot, slf, crs)],
            time_window=(1.0, 4.0),
            volume_angstrom3=1000.0,
            temperature_k=300.0,
        )
    for bad_window in ((0.0, 4.0), (-1.0, 4.0), (4.0, 4.0), (4.0, 2.0), (1.0, 3.0)):
        with pytest.raises(ValueError, match="time_window"):
            fit_collective_conductivity_window(
                [good], time_window=bad_window, volume_angstrom3=1000.0, temperature_k=300.0
            )
    with pytest.raises(ValueError, match="volume_angstrom3"):
        fit_collective_conductivity_window(
            [good], time_window=(1.0, 4.0), volume_angstrom3=0.0, temperature_k=300.0
        )
    with pytest.raises(ValueError, match="temperature_k"):
        fit_collective_conductivity_window(
            [good], time_window=(1.0, 4.0), volume_angstrom3=1000.0, temperature_k=-10.0
        )
    with pytest.raises(ValueError, match="reference_frame"):
        fit_collective_conductivity_window(
            [good],
            time_window=(1.0, 4.0),
            volume_angstrom3=1000.0,
            temperature_k=300.0,
            reference_frame="   ",
        )
    with pytest.raises(TypeError, match="reference_frame"):
        fit_collective_conductivity_window(
            [good],
            time_window=(1.0, 4.0),
            volume_angstrom3=1000.0,
            temperature_k=300.0,
            reference_frame=123,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="replicas"):
        fit_collective_conductivity_window(
            good,  # type: ignore[arg-type]
            time_window=(1.0, 4.0),
            volume_angstrom3=1000.0,
            temperature_k=300.0,
        )
    with pytest.raises(ValueError, match="at least one"):
        fit_collective_conductivity_window(
            [], time_window=(1.0, 4.0), volume_angstrom3=1000.0, temperature_k=300.0
        )

    # Single admission preflight per call, and refusal propagates before sorting or large staging.
    calls: list[int] = []

    def record(*, additional_bytes: int) -> int:
        calls.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", record)
    fit_collective_conductivity_window(
        [good, good, good], time_window=(1.0, 4.0), volume_angstrom3=1000.0, temperature_k=300.0
    )
    assert len(calls) == 1 and calls[0] > 0

    requests: list[int] = []

    def deny(*, additional_bytes: int) -> int:
        requests.append(additional_bytes)
        raise MemoryError("budget exhausted")

    orig_empty = np.empty

    def guarded_empty(shape, *args, **kwargs):
        if int(np.prod(shape)) > 1024:
            pytest.fail(f"allocated large buffer {shape} before admission")
        return orig_empty(shape, *args, **kwargs)

    def forbid_sort(*args, **kwargs):
        pytest.fail("sorted curve before admission")

    monkeypatch.setattr(_admission, "admit", deny)
    monkeypatch.setattr(np, "empty", guarded_empty)
    monkeypatch.setattr(np, "argsort", forbid_sort)
    # Long enough to exceed the guard above, and harmless if the request came too late.
    n_long = 2_000
    for n_times, n_replicas in ((n_long, 1), (2 * n_long, 1), (n_long, 3)):
        curve = CollectiveChargeDisplacement(
            lag_times=np.broadcast_to(np.float32(1.0), (n_times,)),
            origin_counts=np.broadcast_to(np.int64(1), (n_times,)),
            total_mean_squared=np.broadcast_to(np.float32(2.0), (n_times,)),
            self_mean_squared=np.broadcast_to(np.float32(1.0), (n_times,)),
            cross_mean_squared=np.broadcast_to(np.float32(1.0), (n_times,)),
            net_charge=0.0,
            largest_step=0.1,
        )
        with pytest.raises(MemoryError, match="budget exhausted"):
            fit_collective_conductivity_window(
                [curve] * n_replicas,
                time_window=(1.0, 4.0),
                volume_angstrom3=1000.0,
                temperature_k=300.0,
            )
    # One curve needs at least its times, three displacements and their order in float64.
    assert requests[0] >= 5 * 8 * n_long
    assert requests[1] - requests[0] >= 5 * 8 * n_long
    assert requests[2] > requests[0]


def _marker_record(cell, **options) -> CollectiveChargeDisplacement:
    """Return the record of two opposite charges that move apart along x."""

    steps = np.arange(7.0)
    frames = np.zeros((7, 2, 3))
    frames[:, 0, 0] = 0.125 * steps
    frames[:, 1, 0] = 1.0 - 0.0625 * steps
    return collective_charge_mean_squared_displacement(
        frames,
        charges=[1.0, -1.0],
        frame_interval=1.0,
        lags=range(1, 6),
        cell=None if cell is None else Cell(cell),
        **options,
    )


def _marker_fit(records, volume, **options) -> CollectiveConductivityFit:
    return fit_collective_conductivity_window(
        records, time_window=(1.0, 5.0), volume_angstrom3=volume, temperature_k=298.0, **options
    )


def test_recorded_cells_decide_which_volume_a_fit_may_use(monkeypatch):
    small, large, unknown = (_marker_record(cell) for cell in ([10.0] * 3, [11.0] * 3, None))
    assert (small.cell_volume, unknown.cell_volume) == (1000.0, None)
    assert large.cell_volume == pytest.approx(1331.0, rel=1e-15)
    assert _marker_fit([small], 1000.0).mean_apparent_conductivity == pytest.approx(
        2.193430, abs=6e-7
    )
    assert _marker_fit([large, large], 1331.0).mean_apparent_conductivity == pytest.approx(
        1.647956, abs=6e-7
    )
    # An unknown volume is the statement of the caller, alone and next to a known one.
    for records in ([unknown], [unknown, small]):
        fit = _marker_fit(records, 1000.0)
        np.testing.assert_array_equal(
            fit.apparent_conductivities, _marker_fit([small], 1000.0).apparent_conductivities[0]
        )
    np.testing.assert_allclose(
        _marker_fit([unknown], 2000.0).apparent_conductivities, 0.5 * 2.193430, atol=6e-7
    )

    monkeypatch.setattr(_admission, "admit", lambda **_: pytest.fail("a request came first"))
    for records, volume, index in (
        ([large], 1000.0, 0),
        ([small, large], 1000.0, 1),
        ([large, small], 1000.0, 0),
        ([small, large], 1331.0, 0),
        ([unknown, large], 1000.0, 1),
        ([unknown, small, large], 1000.0, 2),
    ):
        with pytest.raises(ValueError, match=f"replica {index} was recorded in a cell of 1"):
            _marker_fit(records, volume)
    for value in (np.nan, np.inf, 0.0):
        with pytest.raises(ValueError, match="replica 1 cell_volume"):
            _marker_fit([small, replace(small, cell_volume=value)], 1000.0)
    for value in (True, "1000"):
        with pytest.raises(TypeError, match="replica 1 cell_volume"):
            _marker_fit([unknown, replace(small, cell_volume=value)], 1000.0)


def test_volume_check_allows_the_rounding_of_a_cell_and_not_more():
    # The vectors reach the cell in single precision, and the caller has the exact volume.
    edges = np.array([19.1234567, 20.7654321, 23.4567891])
    volume = float(np.prod(edges))
    record = _marker_record(edges.tolist())
    assert record.cell_volume != volume
    assert _marker_fit([record], volume).volume_angstrom3 == volume
    for factor in (1.0 - 2e-5, 1.0 + 2e-5):
        with pytest.raises(ValueError, match="was recorded in a cell"):
            _marker_fit([record], factor * volume)
    # Other vectors of the same lattice have the same volume.
    for change in (
        np.eye(3),
        [[1, 0, 0], [7, 1, 0], [-3, 5, 1]],
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    ):
        cell = np.asarray(change, dtype=float) @ SKEWED
        assert _marker_record(cell.tolist()).cell_volume == pytest.approx(720.0, rel=1e-12)


def test_volume_check_covers_the_parts_of_the_species():
    options = {"species": [3, 11]}
    small, large = (_marker_record([edge] * 3, **options) for edge in (10.0, 11.0))
    fit = _marker_fit([small], 1000.0, reference_frame="cell")
    assert np.sum(fit.species.mean_total_conductivities) == pytest.approx(
        fit.mean_apparent_conductivity, rel=1e-12
    )
    for records in ([small, large], [large, small], [replace(large, cell_volume=None), large]):
        with pytest.raises(ValueError, match="was recorded in a cell of 1331"):
            _marker_fit(records, 1000.0, reference_frame="cell")


def test_drift_correction_blocks_mixed_frame_fits_with_and_without_species(monkeypatch):
    """Refuse conflicting recorded drift frames across aggregate and species records."""

    import itertools

    steps = np.arange(5.0)
    frames = np.zeros((5, 3, 3), dtype=np.float64)
    frames[:, 0, 0] = 3.0 * steps
    frames[:, 1, 0] = 1.0 * steps
    frames[:, 2, 0] = 2.0 * steps
    lags = [1, 2, 3, 4]
    fit_kwargs = {"time_window": (1.0, 4.0), "volume_angstrom3": 1000.0, "temperature_k": 300.0}

    def _run(*, drift_reference=None, drift_reference_weights=None, species=None):
        return collective_charge_mean_squared_displacement(
            frames,
            charges=[1.0, -1.0],
            frame_interval=1.0,
            lags=lags,
            cell=None,
            particles=[0, 1],
            drift_reference=drift_reference,
            drift_reference_weights=drift_reference_weights,
            species=species,
        )

    sub_plain = _run(drift_reference=[2])
    raw_plain = _run(drift_reference=None)
    wt_plain = _run(drift_reference=[2], drift_reference_weights=[10.0])
    assert sub_plain.drift_correction == "mean of 1 particles"
    assert raw_plain.drift_correction == "none"
    assert wt_plain.drift_correction == "weighted mean of 1 particles"
    np.testing.assert_allclose(
        [
            sub_plain.total_mean_squared[0],
            sub_plain.self_mean_squared[0],
            sub_plain.cross_mean_squared[0],
        ],
        [4.0, 2.0, 2.0],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        [
            raw_plain.total_mean_squared[0],
            raw_plain.self_mean_squared[0],
            raw_plain.cross_mean_squared[0],
        ],
        [4.0, 10.0, -6.0],
        atol=1e-14,
    )

    # Consistent frames fit cleanly and preserve exact distinct/total ratios.
    fit_sub = fit_collective_conductivity_window([sub_plain, sub_plain], **fit_kwargs)
    fit_raw = fit_collective_conductivity_window([raw_plain, raw_plain], **fit_kwargs)
    assert fit_sub.mean_distinct_conductivity == pytest.approx(
        0.5 * fit_sub.mean_apparent_conductivity, rel=1e-12
    )
    assert fit_raw.mean_distinct_conductivity == pytest.approx(
        -1.5 * fit_raw.mean_apparent_conductivity, rel=1e-12
    )

    # Legacy 7-argument positional records default to drift_correction=None and stay usable.
    legacy = CollectiveChargeDisplacement(
        sub_plain.lag_times,
        sub_plain.origin_counts,
        sub_plain.total_mean_squared,
        sub_plain.self_mean_squared,
        sub_plain.cross_mean_squared,
        sub_plain.net_charge,
        sub_plain.largest_step,
    )
    assert legacy.drift_correction is None
    for ok_records in ([legacy], [legacy, sub_plain], [raw_plain, legacy]):
        fit_collective_conductivity_window(ok_records, **fit_kwargs)

    # Species records carry identical aggregate and species drift descriptions.
    sub_sp = _run(drift_reference=[2], species=[0, 1])
    raw_sp = _run(drift_reference=None, species=[0, 1])
    assert sub_sp.drift_correction == sub_sp.species.drift_correction == "mean of 1 particles"
    assert raw_sp.drift_correction == raw_sp.species.drift_correction == "none"
    legacy_sp_unknown = replace(
        sub_sp,
        drift_correction=None,
        species=replace(sub_sp.species, drift_correction=None),
    )
    legacy_sp_only = replace(sub_sp, drift_correction=None)
    assert legacy_sp_only.drift_correction is None
    assert legacy_sp_only.species.drift_correction == "mean of 1 particles"
    fit_collective_conductivity_window(
        [legacy_sp_only, sub_sp], reference_frame="site2", **fit_kwargs
    )

    # All conflicting combinations fail before _admission.admit (with or without reference_frame).
    monkeypatch.setattr(
        _admission, "admit", lambda **_: pytest.fail("admission ran after conflict")
    )
    for pair in ([sub_plain, raw_plain], [raw_plain, sub_plain], [sub_plain, wt_plain]):
        with pytest.raises(ValueError, match="another reference frame"):
            fit_collective_conductivity_window(pair, reference_frame="common", **fit_kwargs)
        with pytest.raises(ValueError, match="another reference frame"):
            fit_collective_conductivity_window(pair, **fit_kwargs)

    # Missing provenance never hides two conflicting known frames in any order.
    for order in itertools.permutations((legacy, sub_plain, raw_plain)):
        with pytest.raises(ValueError, match="another reference frame"):
            fit_collective_conductivity_window(list(order), reference_frame="common", **fit_kwargs)
    for order in itertools.permutations((legacy_sp_unknown, sub_sp, raw_sp)):
        with pytest.raises(ValueError, match="another reference frame"):
            fit_collective_conductivity_window(list(order), reference_frame="common", **fit_kwargs)

    # Older species-only metadata conflicts with a different known record in either order.
    for pair in ([legacy_sp_only, raw_sp], [raw_sp, legacy_sp_only]):
        with pytest.raises(ValueError, match="another reference frame"):
            fit_collective_conductivity_window(pair, reference_frame="common", **fit_kwargs)

    # Contradictory aggregate and species descriptions on one record are refused.
    contradictory = replace(sub_sp, drift_correction="none")
    with pytest.raises(ValueError, match="conflicting drift corrections"):
        fit_collective_conductivity_window([contradictory], reference_frame="common", **fit_kwargs)

    # Invalid drift_correction types or empty strings fail before admission.
    with pytest.raises(TypeError, match="drift_correction must be a string or None"):
        fit_collective_conductivity_window(
            [replace(sub_plain, drift_correction=123)], **fit_kwargs  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="drift_correction must be a non-empty string"):
        fit_collective_conductivity_window(
            [replace(sub_plain, drift_correction="  ")], **fit_kwargs
        )
