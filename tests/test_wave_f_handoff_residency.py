"""Regression and GPU-residency tests for Wave F precision-handoff fixes."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.analysis as analysis_mod
import mlx_atomistic.forcefields as ff_mod
from mlx_atomistic.analysis import compute_hbonds, compute_local_electric_field
from mlx_atomistic.core import Cell
from mlx_atomistic.dft import _periodic_scf_engine as scf_engine
from mlx_atomistic.dft.xc import (
    _float64_grid_dot,
    _float64_grid_integral,
    _float64_scaled_diff_norm,
)
from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology


def test_dft_xc_compensated_grid_integral_and_dot_parity() -> None:
    rng = np.random.default_rng(123)
    a = rng.normal(size=(32, 32, 32)).astype(np.float32)
    b = rng.normal(size=(32, 32, 32)).astype(np.float32)
    dv = 0.0137
    a_mx = mx.array(a, dtype=mx.float32)
    b_mx = mx.array(b, dtype=mx.float32)

    ref_sum = float(np.sum(a.astype(np.float64), dtype=np.float64) * dv)
    ref_dot = float(np.dot(a.astype(np.float64).ravel(), b.astype(np.float64).ravel()) * dv)
    got_sum = _float64_grid_integral(a_mx, dv)
    got_dot = _float64_grid_dot(a_mx, b_mx, dv)

    assert abs(got_sum - ref_sum) <= 1e-13 * max(abs(ref_sum), 1.0)
    assert abs(got_dot - ref_dot) <= 1e-12 * max(abs(ref_dot), 1.0)
    assert _float64_grid_integral(mx.zeros((0,), dtype=mx.float32), dv) == 0.0
    assert _float64_grid_dot(
        mx.zeros((0,), dtype=mx.float32), mx.zeros((0,), dtype=mx.float32), dv
    ) == 0.0

    # Tiny subnormal-product regime (|a| = |b| = 1e-19) must not flush to zero.
    tiny = mx.full((16,), 1.0e-19, dtype=mx.float32)
    tiny_f64 = np.asarray(tiny, dtype=np.float64)
    ref_tiny = float(np.dot(tiny_f64, tiny_f64) * dv)
    got_tiny = _float64_grid_dot(tiny, tiny, dv)
    assert abs(got_tiny - ref_tiny) <= 1e-12 * ref_tiny

    # Mismatched lengths must raise ValueError rather than broadcasting or returning 0.
    with pytest.raises(ValueError, match="matching sizes"):
        _float64_grid_dot(mx.zeros((0,), dtype=mx.float32), mx.ones((5,), dtype=mx.float32), dv)
    with pytest.raises(ValueError, match="matching sizes"):
        _float64_grid_dot(mx.ones((1,), dtype=mx.float32), mx.ones((5,), dtype=mx.float32), dv)


def test_dft_scf_scaled_diff_norm_preserves_density_gate_boundary() -> None:
    """Verify on-device scaled residual matches FP64 at the default 1e-5 SCF gate."""

    cfg = scf_engine.PeriodicSCFConfig()
    raw = np.empty((8, 8, 8), dtype=np.float32)
    raw[:4] = 0.031250886619091034
    raw[4:] = 0.031249117106199265
    current = np.full_like(raw, 0.03125)
    dv, electrons = 0.25, 4.0

    old_scale = electrons / (raw.astype(np.float64).sum() * dv)
    old_delta = raw.astype(np.float64) * old_scale - current.astype(np.float64)
    old_res = float(np.sqrt(np.sum(old_delta * old_delta, dtype=np.float64) * dv))

    target_mx = mx.array(raw, dtype=mx.float32)
    current_mx = mx.array(current, dtype=mx.float32)
    new_scale = electrons / _float64_grid_integral(target_mx, dv)
    new_res = _float64_scaled_diff_norm(target_mx, new_scale, current_mx, dv)
    assert abs(new_res - old_res) <= 1e-12 * max(old_res, 1.0)

    controller = SimpleNamespace(setup=SimpleNamespace(config=cfg), progress=SimpleNamespace())

    def _accepts(res_val: float) -> bool:
        outcome = SimpleNamespace(
            density_residual=res_val,
            energy_delta=0.0,
            eigen_residuals_directly_validated=True,
            all_eigen_converged=True,
            max_orbital_residual=0.0,
            target_density=target_mx * new_scale,
            spin_densities=None,
            target_spin_densities=None,
        )
        return bool(
            scf_engine._PeriodicSCFController._accept_converged(
                controller, cfg.min_iterations + 1, outcome
            )
        )

    assert _accepts(old_res) is False
    assert _accepts(new_res) is False


def test_hbonds_chunking_cutoff_inclusivity_and_skewed_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell = Cell.triclinic([[18.0, 0.0, 0.0], [3.5, 17.0, 0.0], [1.0, 2.0, 16.0]])
    # Frame 0: exact dyadic distance=3.5 A and collinear angle=180 deg -> must bind.
    # Frame 1: exact dyadic angle=90.0 deg at distance=sqrt(5) < 3.5 A -> must bind.
    # Frame 2: distance=3.502 A -> must not bind.
    d0 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    h0 = d0 + np.array([1.0, 0.0, 0.0], dtype=np.float64)
    a0 = d0 + np.array([3.5, 0.0, 0.0], dtype=np.float64)
    a1 = h0 + np.array([0.0, 2.0, 0.0], dtype=np.float64)
    a2 = d0 + np.array([3.502, 0.0, 0.0], dtype=np.float64)

    traj = np.stack(
        [
            np.stack([d0, h0, a0, d0 + np.array([7.0, 7.0, 7.0])], axis=0),
            np.stack([d0, h0, a1, d0 + np.array([7.0, 7.0, 7.0])], axis=0),
            np.stack([d0, h0, a2, d0 + np.array([7.0, 7.0, 7.0])], axis=0),
        ],
        axis=0,
    )
    # Apply large periodic offset and tiny chunk cap to exercise chunking + FP64 refine.
    offset = 256.0 * np.asarray(cell.matrix, dtype=np.float64).sum(axis=0)
    monkeypatch.setattr(analysis_mod, "_HBOND_SCRATCH_CAP_BYTES", 256)
    res = compute_hbonds(
        traj + offset[None, None, :],
        donor_hydrogen_pairs=[[0, 1]],
        acceptors=[2, 3],
        cell=cell,
        distance_cutoff=3.5,
        angle_cutoff_deg=90.0,
        distance_mode="donor_acceptor",
    )
    assert res.triplets.tolist() == [[0, 1, 2], [0, 1, 3]]
    assert res.contacts.shape == (3, 2)
    assert res.contacts[:, 0].tolist() == [True, True, False]
    assert res.contacts[:, 1].tolist() == [False, False, False]
    np.testing.assert_allclose(res.occupancy, [2.0 / 3.0, 0.0], atol=1e-12)

    # Non-periodic large coordinate span (5e4 A) must still decide 3.4003 > 3.4 accurately.
    large_span = np.array(
        [
            [5.0e4, 0.0, 0.0],
            [5.0e4 + 1.0, 0.0, 0.0],
            [5.0e4 + 3.4003, 0.0, 0.0],
            [-5.0e4, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    res_span = compute_hbonds(
        large_span,
        donor_hydrogen_pairs=[[0, 1]],
        acceptors=[2],
        cell=None,
        distance_cutoff=3.4,
        angle_cutoff_deg=120.0,
    )
    assert res_span.contacts.tolist() == [[False]]

    # Near-zero H-A vector across PBC (2e-7 A) must refine in FP64 and keep exact 180 deg.
    pbc_near = np.array(
        [[19.0, 0.0, 0.0], [20.0 - 1.0e-7, 0.0, 0.0], [1.0e-7, 0.0, 0.0]],
        dtype=np.float64,
    )
    res_pbc_near = compute_hbonds(
        pbc_near,
        donor_hydrogen_pairs=[[0, 1]],
        acceptors=[2],
        cell=Cell.cubic(20.0),
        distance_cutoff=3.5,
        angle_cutoff_deg=120.0,
    )
    assert res_pbc_near.contacts.tolist() == [[True]]


def test_ewald_tiled_reciprocal_and_pme_direct_mlx_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell = Cell.triclinic([[22.0, 0.0, 0.0], [4.0, 21.0, 0.0], [1.5, 2.5, 20.0]])
    positions = np.array(
        [
            [2.0, 3.0, 4.0],
            [5.5, 6.0, 7.0],
            [11.0, 9.0, 8.0],
            [14.0, 15.0, 12.0],
        ],
        dtype=np.float64,
    )
    charges = np.array([0.8, -0.8, 0.5, -0.5], dtype=np.float64)
    probes = np.array([[8.0, 7.5, 9.0], [13.0, 4.0, 6.0]], dtype=np.float64)

    ref_ewald = compute_local_electric_field(
        positions,
        charges,
        probes,
        exclude_indices=[[0], [3]],
        cell=cell,
        mode="ewald",
        cutoff=8.0,
        alpha=0.35,
        kmax=6,
    )

    # Force aggressive chunking on both Ewald reciprocal and PME real-space MLX paths.
    monkeypatch.setattr(analysis_mod, "_EWALD_SCRATCH_CAP_BYTES", 256)
    tiled_ewald = compute_local_electric_field(
        positions,
        charges,
        probes,
        exclude_indices=[[0], [3]],
        cell=cell,
        mode="ewald",
        cutoff=8.0,
        alpha=0.35,
        kmax=6,
    )
    np.testing.assert_allclose(
        tiled_ewald.field_mv_cm, ref_ewald.field_mv_cm, rtol=1e-12, atol=1e-12
    )

    pme_res = compute_local_electric_field(
        positions + 1.0e4,
        charges,
        probes + 1.0e4,
        exclude_indices=[[0], [3]],
        cell=cell,
        mode="pme",
        cutoff=8.0,
        alpha=0.35,
        pme_mesh_shape=(48, 48, 48),
        pme_order=5,
    )
    np.testing.assert_allclose(pme_res.field_mv_cm, ref_ewald.field_mv_cm, rtol=5e-3, atol=5e-2)

    with pytest.raises(ValueError, match="coincides"):
        compute_local_electric_field(
            positions,
            charges,
            positions[:1],
            cell=cell,
            mode="pme",
            cutoff=8.0,
            alpha=0.35,
            pme_mesh_shape=(32, 32, 32),
            pme_order=5,
        )

    # Close non-coincident probe (r = 1e-7 A, 1e-24 <= r^2 < 1e-12) must not be clamped.
    close_probe = positions[:1] + np.array([[1.0e-7, 0.0, 0.0]], dtype=np.float64)
    close_ewald = compute_local_electric_field(
        positions,
        charges,
        close_probe,
        cell=cell,
        mode="ewald",
        cutoff=8.0,
        alpha=0.35,
        kmax=6,
    )
    close_pme = compute_local_electric_field(
        positions,
        charges,
        close_probe,
        cell=cell,
        mode="pme",
        cutoff=8.0,
        alpha=0.35,
        pme_mesh_shape=(32, 32, 32),
        pme_order=5,
    )
    np.testing.assert_allclose(close_pme.field_mv_cm, close_ewald.field_mv_cm, rtol=1e-4)


def test_bind_pme_plan_reuses_static_state_without_rebuilding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topology = Topology.from_sequences(n_atoms=4, bonds=[(0, 1), (2, 3)])
    pme_cfg = PMEConfig(real_cutoff=6.0, alpha=0.34, mesh_shape=(16, 16, 16))
    cell_a = Cell.cubic(18.0)
    cell_b = Cell.cubic(19.2)
    base = NonbondedPotential(
        sigma=[3.1, 1.0, 3.1, 1.0],
        epsilon=[0.6, 0.1, 0.6, 0.1],
        charges=[-0.5, 0.5, -0.5, 0.5],
        cutoff=6.0,
        electrostatics="pme",
        pme_config=pme_cfg,
        topology=topology,
    ).bind_pme_plan(cell_a)

    build_calls = 0
    orig_prepare = ff_mod._prepare_nonbonded_state

    def _counting_prepare(*args: object, **kwargs: object) -> object:
        nonlocal build_calls
        build_calls += 1
        return orig_prepare(*args, **kwargs)

    monkeypatch.setattr(ff_mod, "_prepare_nonbonded_state", _counting_prepare)
    rebound = base.bind_pme_plan(cell_b)

    assert build_calls == 0
    assert rebound is not base
    assert rebound.sigma is base.sigma
    assert rebound.charges is base.charges
    assert rebound._sparse_correction_pairs is base._sparse_correction_pairs
    assert rebound.pme_plan is not None and base.pme_plan is not None
    assert rebound.pme_plan.cell is cell_b
    # Original instance stays intact (critical for rejected Monte Carlo NPT proposals).
    assert base.pme_plan.cell is cell_a
    assert rebound._pme_direct_space_cache is None
    assert rebound._force_binding_cache is None
    assert rebound._prepared_box_cache is None

    pos = mx.array(
        [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [6.0, 6.0, 6.0], [7.0, 6.0, 6.0]],
        dtype=mx.float32,
    )
    e_rebound, f_rebound = rebound.energy_forces(pos, cell=cell_b)
    fresh = NonbondedPotential(
        sigma=[3.1, 1.0, 3.1, 1.0],
        epsilon=[0.6, 0.1, 0.6, 0.1],
        charges=[-0.5, 0.5, -0.5, 0.5],
        cutoff=6.0,
        electrostatics="pme",
        pme_config=pme_cfg,
        topology=topology,
        pme_plan=base.build_pme_plan(cell_b),
    )
    e_fresh, f_fresh = fresh.energy_forces(pos, cell=cell_b)
    mx.eval(e_rebound, f_rebound, e_fresh, f_fresh)
    np.testing.assert_allclose(np.asarray(e_rebound), np.asarray(e_fresh), atol=1e-6)
    np.testing.assert_allclose(np.asarray(f_rebound), np.asarray(f_fresh), atol=1e-6)


def test_steepest_descent_minimizer_scalar_finite_guards() -> None:
    term = HarmonicBondPotential(bonds=[[0, 1]], k=[100.0], length=[1.5])
    pos = mx.array([[0.0, 0.0, 0.0], [2.2, 0.0, 0.0]], dtype=mx.float32)
    res = minimize_energy(
        pos,
        [term],
        method="steepest_descent",
        max_steps=50,
        step_size=0.005,
        force_tolerance=1e-2,
        record_trajectory=True,
    )
    assert res.converged
    assert res.convergence_reason == "force_tolerance"
    assert res.positions_history is not None
    assert res.positions_history.shape[0] == res.steps + 1

    nan_pos = mx.array([[np.nan, 0.0, 0.0], [2.2, 0.0, 0.0]], dtype=mx.float32)
    nan_res = minimize_energy(nan_pos, [term], method="steepest_descent", max_steps=5)
    assert not nan_res.converged
    assert nan_res.convergence_reason == "non_finite"


@pytest.mark.gpu
def test_wave_f_metal_gpu_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    prev_device = mx.default_device()
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    gpu_device = mx.Device(mx.gpu, 0)
    mx.set_default_device(gpu_device)
    mx.set_default_stream(mx.new_stream(gpu_device))
    old_cache = mx.set_cache_limit(256 * 1024 * 1024)
    try:
        rng = np.random.default_rng(7)
        a = rng.normal(size=(32, 32, 32)).astype(np.float32)
        b = rng.normal(size=(32, 32, 32)).astype(np.float32)
        dv = 0.021
        ref_dot = float(np.dot(a.astype(np.float64).ravel(), b.astype(np.float64).ravel()) * dv)
        got_dot = _float64_grid_dot(
            mx.array(a, dtype=mx.float32), mx.array(b, dtype=mx.float32), dv
        )
        assert abs(got_dot - ref_dot) <= 1e-12 * max(abs(ref_dot), 1.0)

        cell = Cell.triclinic([[22.0, 0.0, 0.0], [4.0, 21.0, 0.0], [1.5, 2.5, 20.0]])
        positions = np.array(
            [[2.0, 3.0, 4.0], [5.5, 6.0, 7.0], [11.0, 9.0, 8.0], [14.0, 15.0, 12.0]],
            dtype=np.float64,
        )
        charges = np.array([0.8, -0.8, 0.5, -0.5], dtype=np.float64)
        probes = np.array([[8.0, 7.5, 9.0]], dtype=np.float64)
        ewald = compute_local_electric_field(
            positions, charges, probes, cell=cell, mode="ewald", cutoff=8.0, alpha=0.35, kmax=6
        )
        pme = compute_local_electric_field(
            positions,
            charges,
            probes,
            cell=cell,
            mode="pme",
            cutoff=8.0,
            alpha=0.35,
            pme_mesh_shape=(48, 48, 48),
            pme_order=5,
        )
        np.testing.assert_allclose(pme.field_mv_cm, ewald.field_mv_cm, rtol=5e-3, atol=5e-2)
    finally:
        mx.set_cache_limit(old_cache)
        mx.clear_cache()
        mx.set_default_device(prev_device)
