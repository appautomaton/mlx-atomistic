"""Tests for Well-Tempered Metadynamics and enhanced-sampling artifact bundles."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._md_langevin import _LangevinBlockExecutor
from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling import (
    ENHANCED_SAMPLING_BUNDLE_SCHEMA,
    DihedralCV,
    DistanceCV,
    WellTemperedMetadynamicsBias,
    pmf_2d_from_mbar,
    simulate_metadynamics_nvt,
    solve_mbar,
    verify_enhanced_sampling_bundle,
    wrap_periodic_angle,
    write_enhanced_sampling_bundle,
)
from mlx_atomistic.enhanced_sampling import metadynamics as metadynamics_mod
from mlx_atomistic.forcefields import HarmonicAnglePotential, HarmonicBondPotential
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import LangevinThermostat, NoseHooverThermostat, SimulationConfig
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.runner import configure_prepared_pme
from mlx_atomistic.prep.topology_import import import_amber_prmtop
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K, DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL
from tests.helpers.metal import metal_device

AMBER_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "amber"
EXPLICIT_PRMTOP = AMBER_FIXTURES / "alanine-dipeptide-explicit.prmtop"
EXPLICIT_INPCRD = AMBER_FIXTURES / "alanine-dipeptide-explicit.inpcrd"


def _chain(degrees: float, *, rotated: bool = True, seed: int = 11) -> np.ndarray:
    """Build five atoms whose first IUPAC torsion equals ``degrees``."""

    def place(a, b, c, length, bend, torsion):
        axis = (c - b) / np.linalg.norm(c - b)
        normal = np.cross(b - a, axis)
        normal /= np.linalg.norm(normal)
        side = np.cross(normal, axis)
        around = np.cos(torsion) * side + np.sin(torsion) * normal
        return c + length * (-np.cos(bend) * axis + np.sin(bend) * around)

    points = [np.array([0.0, 1.4, 0.0]), np.zeros(3), np.array([1.5, 0.0, 0.0])]
    points.append(place(*points, 1.35, np.radians(115.0), np.radians(degrees)))
    points.append(place(*points[1:], 1.45, np.radians(110.0), np.pi / 3.0))
    chain = np.asarray(points, dtype=np.float64)
    if rotated:
        matrix, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
        if np.linalg.det(matrix) < 0.0:
            matrix[:, 0] *= -1.0
        chain = chain @ matrix.T
    return (chain + 5.0).astype(np.float32)


def _fd_forces(energy_fn, positions: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    forces = np.zeros_like(positions, dtype=np.float64)
    for idx in np.ndindex(positions.shape):
        shift = np.zeros_like(positions, dtype=np.float64)
        shift[idx] = eps
        forces[idx] = -(energy_fn(positions + shift) - energy_fn(positions - shift)) / (2.0 * eps)
    return forces


def test_metadynamics_validation_and_classvars():
    cv1 = DihedralCV([0, 1, 2, 3])
    bias = WellTemperedMetadynamicsBias(
        cv1,
        height=1.5,
        sigmas=0.35,
        bias_factor=6.0,
        temperature=300.0,
    )
    assert bias.uses_neighbor_list is False
    assert bias._neighbor_tile_diagnostic_policy == "ignore"
    assert bias.supports_compile is False
    assert not hasattr(bias, "_prepare_force_binding")

    with pytest.raises(TypeError):
        WellTemperedMetadynamicsBias(
            [0, 1, 2, 3], height=1.0, sigmas=0.3, bias_factor=5.0, temperature=300.0
        )
    with pytest.raises(ValueError, match="1D or 2D"):
        WellTemperedMetadynamicsBias(
            DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]]),
            height=1.0,
            sigmas=0.3,
            bias_factor=5.0,
            temperature=300.0,
        )
    with pytest.raises(ValueError, match="bias_factor"):
        WellTemperedMetadynamicsBias(
            cv1, height=1.0, sigmas=0.3, bias_factor=1.0, temperature=300.0
        )
    with pytest.raises(ValueError, match="grid_widths"):
        WellTemperedMetadynamicsBias(
            cv1, height=1.0, sigmas=0.3, bias_factor=5.0, temperature=300.0, grid_widths=4
        )


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("degrees", [0.0, 60.0, -90.0, 180.0])
def test_spline_energy_and_analytic_forces_match_fd_and_autograd(dim, degrees):
    atoms = [0, 1, 2, 3] if dim == 1 else [[0, 1, 2, 3], [1, 2, 3, 4]]
    cv = DihedralCV(atoms)
    widths = 32 if dim == 1 else (28, 36)
    bias = WellTemperedMetadynamicsBias(
        cv,
        height=2.0,
        sigmas=0.4,
        bias_factor=8.0,
        temperature=300.0,
        grid_widths=widths,
    )
    bias.deposit([0.2] if dim == 1 else [0.2, -0.5], step=10, time=0.02)
    bias.deposit([-2.9] if dim == 1 else [np.pi - 0.15, 0.8], step=20, time=0.04)

    coords = mx.array(_chain(degrees, rotated=True, seed=17))
    energy, forces = bias.energy_forces(coords)
    pot = bias.potential_energy(coords)
    grad_forces = -mx.grad(lambda x: bias.potential_energy(x))(coords)

    assert float(energy) == pytest.approx(float(pot), abs=1e-5)
    np.testing.assert_allclose(np.asarray(forces), np.asarray(grad_forces), atol=2e-3)

    theta = np.asarray(cv.evaluate(coords), dtype=np.float64)
    np_energy = float(bias.evaluate_bias_from_cv(theta))
    assert float(energy) == pytest.approx(np_energy, abs=1e-4)

    def ref_e(p: np.ndarray) -> float:
        t = np.asarray(cv.evaluate(mx.array(p, dtype=mx.float32)), dtype=np.float64)
        return float(bias.evaluate_bias_from_cv(t))

    # Compare FP64 spline FD against analytic MLX forces with modest step for FP32 coords.
    fd = _fd_forces(ref_e, np.asarray(coords, dtype=np.float64), eps=2e-3)
    np.testing.assert_allclose(np.asarray(forces), fd, atol=2e-2)


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("offset", [0.0, 1e-7, 1e-10, 1e-15])
def test_collinear_and_near_collinear_metadynamics_zero_force(dim, offset):
    atoms = [0, 1, 2, 3] if dim == 1 else [[0, 1, 2, 3], [1, 2, 3, 4]]
    cv = DihedralCV(atoms)
    bias = WellTemperedMetadynamicsBias(
        cv, height=1.5, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=24
    )
    bias.deposit([0.3] * dim, step=1, time=0.002)
    coords = mx.array(
        np.array(
            [
                [0.0, offset, 0.0],
                [1.5, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.5, 0.0, offset],
                [6.0, offset, 0.0],
            ],
            dtype=np.float32,
        )
    )
    energy, forces = bias.energy_forces(coords)
    grad_forces = -mx.grad(lambda x: bias.potential_energy(x))(coords)
    assert np.isfinite(float(energy))
    np.testing.assert_array_equal(np.asarray(forces), 0.0)
    np.testing.assert_array_equal(np.asarray(grad_forces), 0.0)


def test_periodic_continuity_and_zero_force_at_hill_center():
    cv = DihedralCV([0, 1, 2, 3])
    bias = WellTemperedMetadynamicsBias(
        cv, height=2.5, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=64
    )
    # Deposit exactly on a grid node so symmetry enforces exact zero slope.
    node_idx = 20
    s0 = float(bias.grid_centers[0][node_idx])
    bias.deposit([s0], step=1, time=0.002)

    eps = 1e-4
    v_left = float(bias.evaluate_bias_from_cv(np.array([-np.pi + eps])))
    v_right = float(bias.evaluate_bias_from_cv(np.array([np.pi - eps])))
    assert v_left == pytest.approx(v_right, abs=1e-6)

    coords_s0 = mx.array(_chain(math.degrees(s0), rotated=True, seed=5))
    _, forces_s0 = bias.energy_forces(coords_s0)
    assert float(np.max(np.abs(np.asarray(forces_s0)))) <= 1e-4

    # Deposit directly on -pi to confirm periodic wrap continuity.
    bias_seam = WellTemperedMetadynamicsBias(
        cv, height=2.0, sigmas=0.4, bias_factor=6.0, temperature=300.0, grid_widths=64
    )
    bias_seam.deposit([-np.pi], step=1, time=0.002)
    e_lo = float(bias_seam.evaluate_bias_from_cv(np.array([-np.pi + 1e-3])))
    e_hi = float(bias_seam.evaluate_bias_from_cv(np.array([np.pi - 1e-3])))
    assert e_lo == pytest.approx(e_hi, abs=1e-6)


def test_well_tempered_height_decay_and_untempered_mode():
    cv = DihedralCV([0, 1, 2, 3])
    height = 2.0
    gamma = 5.0
    temp = 300.0
    bias = WellTemperedMetadynamicsBias(
        cv,
        height=height,
        sigmas=0.35,
        bias_factor=gamma,
        temperature=temp,
        grid_widths=64,
    )
    node = float(bias.grid_centers[0][32])
    w0 = bias.deposit([node], step=1, time=0.002)
    w1 = bias.deposit([node], step=2, time=0.004)
    assert w0 == pytest.approx(height, abs=1e-12)
    expected_w1 = height * math.exp(-height / (BOLTZMANN_CONSTANT_KJ_MOL_K * temp * (gamma - 1.0)))
    assert w1 == pytest.approx(expected_w1, rel=1e-12, abs=1e-12)

    untempered = WellTemperedMetadynamicsBias(
        cv,
        height=height,
        sigmas=0.35,
        bias_factor=math.inf,
        temperature=temp,
        grid_widths=64,
    )
    uw0 = untempered.deposit([node], step=1, time=0.002)
    uw1 = untempered.deposit([node], step=2, time=0.004)
    assert uw0 == pytest.approx(height, abs=1e-12)
    assert uw1 == pytest.approx(height, abs=1e-12)
    fe_inf = untempered.estimated_free_energy_grid()
    assert float(np.min(fe_inf)) == 0.0
    assert float(fe_inf[32]) == 0.0


def test_deposit_clamps_negative_spline_gibbs_undershoot_without_overflow():
    """Negative cubic-spline Gibbs undershoot must never amplify or overflow hill height."""

    # 1D steep narrow hill on a coarse grid creates negative spline undershoot.
    cv1 = DihedralCV([0, 1, 2, 3])
    height = 50.0
    bias_factor = 1.001
    temperature = 300.0
    bias1 = WellTemperedMetadynamicsBias(
        cv1,
        height=height,
        sigmas=0.05,
        bias_factor=bias_factor,
        temperature=temperature,
        grid_widths=16,
    )
    node = float(bias1.grid_centers[0][8])
    bias1.deposit([node], step=1, time=0.002)

    spacing = 2.0 * math.pi / 16.0
    undershoot_theta = float(bias1.grid_centers[0][9] + 0.5 * spacing)
    v_undershoot = float(bias1.evaluate_bias_from_cv(np.array([undershoot_theta])))
    delta_t = temperature * (bias_factor - 1.0)
    # Confirm unclamped math.exp(-v_undershoot / (kB * delta_t)) would overflow.
    assert v_undershoot < -1.0
    assert -v_undershoot / (bias1.boltzmann_constant * delta_t) > 710.0

    eff_undershoot = bias1.deposit([undershoot_theta], step=2, time=0.004)
    assert math.isfinite(eff_undershoot)
    assert eff_undershoot <= height
    assert eff_undershoot == pytest.approx(height, rel=1e-12, abs=1e-12)

    # 2D bicubic spline undershoot also clamps cleanly without amplification or overflow.
    cv2 = DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4]])
    bias2 = WellTemperedMetadynamicsBias(
        cv2,
        height=height,
        sigmas=(0.05, 0.05),
        bias_factor=bias_factor,
        temperature=temperature,
        grid_widths=(16, 16),
    )
    bias2.deposit([node, node], step=1, time=0.002)
    undershoot_2d = np.array([undershoot_theta, node], dtype=np.float64)
    v_undershoot_2d = float(bias2.evaluate_bias_from_cv(undershoot_2d))
    assert v_undershoot_2d < -1.0
    assert -v_undershoot_2d / (bias2.boltzmann_constant * delta_t) > 710.0

    eff_undershoot_2d = bias2.deposit(undershoot_2d, step=2, time=0.004)
    assert math.isfinite(eff_undershoot_2d)
    assert eff_undershoot_2d <= height
    assert eff_undershoot_2d == pytest.approx(height, rel=1e-12, abs=1e-12)

    # Positive-v_curr control still applies exact well-tempered attenuation.
    control = WellTemperedMetadynamicsBias(
        cv1,
        height=2.0,
        sigmas=0.35,
        bias_factor=4.0,
        temperature=temperature,
        grid_widths=32,
    )
    center = float(control.grid_centers[0][16])
    control.deposit([center], step=1, time=0.002)
    flank = center + 0.2
    v_pos = float(control.evaluate_bias_from_cv(np.array([flank])))
    assert v_pos > 0.0
    expected = 2.0 * math.exp(
        -v_pos / (control.boltzmann_constant * temperature * (control.bias_factor - 1.0))
    )
    eff_pos = control.deposit([flank], step=2, time=0.004)
    assert 0.0 < eff_pos < control.height
    assert eff_pos == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_simulate_metadynamics_nvt_cadences_compile_safety_and_reporters():
    positions = mx.array(_chain(40.0, rotated=True))
    velocities = mx.zeros_like(positions)
    masses = mx.full((5,), 12.0, dtype=mx.float32)
    bonds = HarmonicBondPotential([[0, 1], [1, 2], [2, 3], [3, 4]], k=400.0, length=1.45)
    angles = HarmonicAnglePotential([[0, 1, 2], [1, 2, 3], [2, 3, 4]], k=80.0, angle=1.95)
    cv = DihedralCV([0, 1, 2, 3])
    bias = WellTemperedMetadynamicsBias(
        cv, height=1.5, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )

    sample_events: list[int] = []
    diag_events: list[int] = []

    def user_reporter(event):
        if event.event_type == "sample":
            sample_events.append(int(event.step))
        elif event.event_type == "diagnostic":
            diag_events.append(int(event.step))

    config = SimulationConfig(
        dt=0.001,
        steps=18,
        sample_interval=6,
        diagnostic_interval=9,
        compile_force_evaluator=True,
        block_size=4,
        retain_sampled_frames=False,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    out = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=(bonds, angles),
        bias=bias,
        pace=4,
        masses=masses,
        config=config,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=13),
        reporters=(user_reporter,),
        grid_snapshot_interval=9,
    )

    assert out.result.sampled_positions.shape == (0, 5, 3)
    assert out.cv_steps.tolist() == [0, 6, 12, 18]
    assert sample_events == [0, 6, 12, 18]
    assert diag_events == [0, 9, 18]
    assert out.hill_steps.tolist() == [4, 8, 12, 16]
    assert out.bias_snapshot_steps.tolist() == [0, 9, 18]
    assert np.all((out.cv_trajectory >= -np.pi) & (out.cv_trajectory < np.pi))

    # Verify forces actually reflect deposited hills (no stale compiled cache).
    _, forces_after = bias.energy_forces(mx.array(_chain(60.0, rotated=True)))
    assert float(np.max(np.abs(np.asarray(forces_after)))) > 1e-3


@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize("bias_factor", [6.0, math.inf])
def test_metadynamics_bias_state_dict_zero_ulp_roundtrip_and_isolation(dim, bias_factor):
    atoms = [0, 1, 2, 3] if dim == 1 else [[0, 1, 2, 3], [1, 2, 3, 4]]
    cv = DihedralCV(atoms, name="phi" if dim == 1 else "phi_psi")
    widths = 32 if dim == 1 else (24, 36)
    sigmas = 0.35 if dim == 1 else (0.35, 0.42)
    bias = WellTemperedMetadynamicsBias(
        cv,
        height=1.75,
        sigmas=sigmas,
        bias_factor=bias_factor,
        temperature=310.0,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        grid_widths=widths,
        name="custom_metad",
        supports_virial=True,
        analytic_virial_supported=True,
    )

    # Empty (zero-hill) bias roundtrip matches 0-ULP.
    empty_state = bias.to_state_dict()
    assert empty_state["schema"] == WellTemperedMetadynamicsBias.STATE_SCHEMA
    assert empty_state["bias_grid"].dtype == np.float64
    empty_restored = WellTemperedMetadynamicsBias.from_state_dict(empty_state)
    np.testing.assert_array_equal(empty_restored._bias_grid, bias._bias_grid)
    np.testing.assert_array_equal(empty_restored._coefficients_fp64, bias._coefficients_fp64)
    np.testing.assert_array_equal(
        np.asarray(empty_restored._coefficients),
        np.asarray(bias._coefficients),
    )
    assert empty_restored.hill_history()["steps"].shape == (0,)

    # Deposit multiple hills including a seam crossing, then roundtrip.
    if dim == 1:
        bias.deposit([0.25], step=4, time=0.008)
        bias.deposit([-np.pi + 0.05], step=8, time=0.016)
        bias.deposit([1.1], step=12, time=0.024)
    else:
        bias.deposit([0.25, -0.6], step=4, time=0.008)
        bias.deposit([-np.pi + 0.05, np.pi - 0.08], step=8, time=0.016)
        bias.deposit([1.1, -1.4], step=12, time=0.024)

    state = bias.to_state_dict()
    coords = mx.array(_chain(55.0, rotated=True, seed=31))
    cell = Cell.cubic(20.0)
    theta = np.asarray(cv.evaluate(coords, cell=cell), dtype=np.float64)

    for restored in (
        WellTemperedMetadynamicsBias.from_state_dict(state),
        WellTemperedMetadynamicsBias.from_state_dict(state, cv=cv),
    ):
        assert restored.cv.dim == bias.cv.dim
        assert restored.cv.name == bias.cv.name
        assert restored.cv.periodic is True
        np.testing.assert_array_equal(
            np.asarray(restored.cv.atoms, dtype=np.int32),
            np.asarray(bias.cv.atoms, dtype=np.int32),
        )
        assert restored.height == bias.height
        assert restored.sigmas == bias.sigmas
        assert restored.bias_factor == bias.bias_factor
        assert restored.temperature == bias.temperature
        assert restored.boltzmann_constant == bias.boltzmann_constant
        assert restored.grid_widths == bias.grid_widths
        assert restored.name == bias.name
        assert restored.supports_virial is bias.supports_virial
        assert restored.analytic_virial_supported is bias.analytic_virial_supported

        # Exact 0-ULP grid, spline coefficients, energy, forces, and free energy.
        np.testing.assert_array_equal(restored._bias_grid, bias._bias_grid)
        np.testing.assert_array_equal(restored._coefficients_fp64, bias._coefficients_fp64)
        np.testing.assert_array_equal(
            np.asarray(restored._coefficients),
            np.asarray(bias._coefficients),
        )
        np.testing.assert_array_equal(
            restored.evaluate_bias_from_cv(theta),
            bias.evaluate_bias_from_cv(theta),
        )
        np.testing.assert_array_equal(
            restored.estimated_free_energy_grid(),
            bias.estimated_free_energy_grid(),
        )
        e_ref, f_ref = bias.energy_forces(coords, cell=cell)
        e_res, f_res = restored.energy_forces(coords, cell=cell)
        assert np.asarray(e_res).tobytes() == np.asarray(e_ref).tobytes()
        assert np.asarray(f_res).tobytes() == np.asarray(f_ref).tobytes()
        p_ref = bias.potential_energy(coords, cell=cell)
        p_res = restored.potential_energy(coords, cell=cell)
        assert np.asarray(p_res).tobytes() == np.asarray(p_ref).tobytes()

        hist_ref = bias.hill_history()
        hist_res = restored.hill_history()
        assert set(hist_res.keys()) == set(hist_ref.keys())
        for key in hist_ref:
            np.testing.assert_array_equal(hist_res[key], hist_ref[key])

    # Mutation isolation: mutating snapshot never affects original or restored bias.
    restored_isolated = WellTemperedMetadynamicsBias.from_state_dict(state)
    grid_before = bias.bias_grid.copy()
    state["bias_grid"][...] = 999.0
    state["sigmas"][...] = 42.0
    state["cv"]["atoms"][...] = 99
    state["hill_history"]["heights"][...] = 777.0
    np.testing.assert_array_equal(bias._bias_grid, grid_before)
    np.testing.assert_array_equal(restored_isolated._bias_grid, grid_before)
    assert bias.hill_history()["heights"][0] != 777.0
    assert restored_isolated.hill_history()["heights"][0] != 777.0

    # Continuing deposits on original never mutates prior snapshots or restored copies.
    fresh_snapshot = bias.to_state_dict()
    next_center = [0.6] if dim == 1 else [0.6, -0.3]
    bias.deposit(next_center, step=16, time=0.032)
    np.testing.assert_array_equal(fresh_snapshot["bias_grid"], grid_before)
    assert fresh_snapshot["hill_history"]["steps"].tolist() == [4, 8, 12]
    np.testing.assert_array_equal(restored_isolated._bias_grid, grid_before)
    assert restored_isolated.hill_history()["steps"].tolist() == [4, 8, 12]

    # Depositing the same next hill on restored matches original to 0-ULP.
    restored_isolated.deposit(next_center, step=16, time=0.032)
    np.testing.assert_array_equal(restored_isolated._bias_grid, bias._bias_grid)
    np.testing.assert_array_equal(
        restored_isolated._coefficients_fp64,
        bias._coefficients_fp64,
    )


def test_metadynamics_bias_from_state_dict_refuses_malformed_inputs():
    cv = DihedralCV([0, 1, 2, 3], name="phi")
    bias = WellTemperedMetadynamicsBias(
        cv,
        height=1.2,
        sigmas=0.35,
        bias_factor=5.0,
        temperature=300.0,
        grid_widths=24,
    )
    bias.deposit([0.2], step=5, time=0.01)
    bias.deposit([-0.4], step=10, time=0.02)
    valid = bias.to_state_dict()

    with pytest.raises(TypeError, match="mapping"):
        WellTemperedMetadynamicsBias.from_state_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    # Missing required key and unexpected extra key.
    for key in ("schema", "cv", "bias_grid", "hill_history", "height"):
        bad = copy.deepcopy(valid)
        del bad[key]
        with pytest.raises(ValueError, match="missing required keys"):
            WellTemperedMetadynamicsBias.from_state_dict(bad)

    extra = copy.deepcopy(valid)
    extra["unexpected"] = 1
    with pytest.raises(ValueError, match="unexpected keys"):
        WellTemperedMetadynamicsBias.from_state_dict(extra)

    # Wrong schema tag.
    bad_schema = copy.deepcopy(valid)
    bad_schema["schema"] = "mlx-atomistic.well-tempered-metadynamics-bias.v99"
    with pytest.raises(ValueError, match="schema"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_schema)

    # Wrong grid shape and non-finite grid values.
    bad_shape = copy.deepcopy(valid)
    bad_shape["bias_grid"] = np.zeros((16,), dtype=np.float64)
    with pytest.raises(ValueError, match="bias_grid"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_shape)

    for bad_val in (math.nan, math.inf, -math.inf):
        bad_grid = copy.deepcopy(valid)
        bad_grid["bias_grid"][0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            WellTemperedMetadynamicsBias.from_state_dict(bad_grid)

    # Boolean scalars and arrays where numbers or ints are required.
    for key, bad_val in (
        ("height", True),
        ("bias_factor", True),
        ("temperature", True),
        ("boltzmann_constant", False),
        ("sigmas", [True]),
        ("grid_widths", [True]),
        ("bias_grid", np.zeros((24,), dtype=bool)),
        ("supports_virial", 1),
        ("analytic_virial_supported", 0),
    ):
        bad = copy.deepcopy(valid)
        bad[key] = bad_val
        with pytest.raises(ValueError):
            WellTemperedMetadynamicsBias.from_state_dict(bad)

    # Out-of-range parameters.
    for key, bad_val in (
        ("height", -0.5),
        ("bias_factor", 1.0),
        ("bias_factor", -math.inf),
        ("temperature", 0.0),
        ("boltzmann_constant", -1.0),
        ("sigmas", [0.0]),
        ("grid_widths", [4]),
    ):
        bad = copy.deepcopy(valid)
        bad[key] = bad_val
        with pytest.raises(ValueError):
            WellTemperedMetadynamicsBias.from_state_dict(bad)

    # Mismatched explicit CV (wrong atoms, wrong dimension, wrong type).
    with pytest.raises(ValueError, match="atom indices"):
        WellTemperedMetadynamicsBias.from_state_dict(valid, cv=DihedralCV([1, 2, 3, 4]))
    with pytest.raises(ValueError, match="dimension"):
        WellTemperedMetadynamicsBias.from_state_dict(
            valid,
            cv=DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4]]),
        )
    with pytest.raises(ValueError, match="DihedralCV"):
        WellTemperedMetadynamicsBias.from_state_dict(
            valid,
            cv=DistanceCV([0, 1]),  # type: ignore[arg-type]
        )

    # Corrupted CV spec fields.
    bad_cv_type = copy.deepcopy(valid)
    bad_cv_type["cv"]["type"] = "DistanceCV"
    with pytest.raises(ValueError, match="CV type"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_cv_type)

    bad_cv_periodic = copy.deepcopy(valid)
    bad_cv_periodic["cv"]["periodic"] = False
    with pytest.raises(ValueError, match="periodic"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_cv_periodic)

    bad_cv_dim = copy.deepcopy(valid)
    bad_cv_dim["cv"]["dim"] = True
    with pytest.raises(ValueError, match="cv.dim"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_cv_dim)

    # Corrupted hill history (mismatched lengths, invalid bounds, bools).
    bad_len = copy.deepcopy(valid)
    bad_len["hill_history"]["heights"] = np.array([1.2], dtype=np.float64)
    with pytest.raises(ValueError, match="hill_history.heights"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_len)

    bad_steps_neg = copy.deepcopy(valid)
    bad_steps_neg["hill_history"]["steps"] = np.array([-1, 5], dtype=np.int64)
    with pytest.raises(ValueError, match="non-negative"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_steps_neg)

    bad_time_neg = copy.deepcopy(valid)
    bad_time_neg["hill_history"]["time"] = np.array([0.0, -0.01], dtype=np.float64)
    with pytest.raises(ValueError, match="non-negative"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_time_neg)

    bad_steps_bool = copy.deepcopy(valid)
    bad_steps_bool["hill_history"]["steps"] = np.array([False, True], dtype=bool)
    with pytest.raises(ValueError, match="non-boolean"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_steps_bool)

    bad_center = copy.deepcopy(valid)
    bad_center["hill_history"]["centers"] = np.array([[0.1], [np.pi]], dtype=np.float64)
    with pytest.raises(ValueError, match="centers"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_center)

    bad_height = copy.deepcopy(valid)
    bad_height["hill_history"]["heights"] = np.array([1.0, -0.1], dtype=np.float64)
    with pytest.raises(ValueError, match="heights"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_height)

    bad_sigma = copy.deepcopy(valid)
    bad_sigma["hill_history"]["sigmas"] = np.array([[0.35], [0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="sigmas"):
        WellTemperedMetadynamicsBias.from_state_dict(bad_sigma)


def test_bias_state_dict_roundtrip_after_two_default_initial_step_zero_runs():
    """Reusing one bias across two initial_step=0 runs must round-trip at 0 ULP."""

    positions = mx.array(_chain(40.0, rotated=True, seed=19))
    velocities = mx.zeros_like(positions)
    masses = mx.full((5,), 12.0, dtype=mx.float32)
    bonds = HarmonicBondPotential([[0, 1], [1, 2], [2, 3], [3, 4]], k=400.0, length=1.45)
    angles = HarmonicAnglePotential([[0, 1, 2], [1, 2, 3], [2, 3, 4]], k=80.0, angle=1.95)
    cv = DihedralCV([0, 1, 2, 3], name="phi")
    bias = WellTemperedMetadynamicsBias(
        cv, height=1.5, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )
    cfg = SimulationConfig(
        dt=0.001,
        steps=20,
        sample_interval=10,
        diagnostic_interval=10,
        evaluation_interval=10,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )

    out1 = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=(bonds, angles),
        bias=bias,
        pace=10,
        masses=masses,
        config=cfg,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=19),
    )
    out2 = simulate_metadynamics_nvt(
        out1.result.final_state.positions,
        out1.result.final_state.velocities,
        base_force_terms=(bonds, angles),
        bias=bias,
        pace=10,
        masses=masses,
        config=cfg,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=23),
    )

    hist_orig = out2.bias.hill_history()
    assert hist_orig["steps"].tolist() == [10, 20, 10, 20]
    assert hist_orig["time"][2] < hist_orig["time"][1]

    state_dict = bias.to_state_dict()
    json_state = json.loads(
        json.dumps(
            state_dict,
            default=lambda obj: obj.tolist() if isinstance(obj, np.ndarray) else obj,
        )
    )
    probe = mx.array(_chain(-25.0, rotated=True, seed=31))
    e_orig, f_orig = bias.energy_forces(probe)

    for restored in (
        WellTemperedMetadynamicsBias.from_state_dict(state_dict),
        WellTemperedMetadynamicsBias.from_state_dict(json_state),
    ):
        np.testing.assert_array_equal(restored._bias_grid, bias._bias_grid)
        np.testing.assert_array_equal(restored._coefficients_fp64, bias._coefficients_fp64)
        np.testing.assert_array_equal(
            np.asarray(restored._coefficients),
            np.asarray(bias._coefficients),
        )
        hist_rest = restored.hill_history()
        for key in hist_orig:
            np.testing.assert_array_equal(hist_rest[key], hist_orig[key])
        e_rest, f_rest = restored.energy_forces(probe)
        assert np.asarray(e_rest).tobytes() == np.asarray(e_orig).tobytes()
        assert np.asarray(f_rest).tobytes() == np.asarray(f_orig).tobytes()


def test_simulate_metadynamics_nvt_split_two_segment_continuation_parity():
    positions = mx.array(_chain(40.0, rotated=True, seed=19))
    velocities = mx.zeros_like(positions)
    masses = mx.full((5,), 12.0, dtype=mx.float32)
    bonds = HarmonicBondPotential([[0, 1], [1, 2], [2, 3], [3, 4]], k=400.0, length=1.45)
    angles = HarmonicAnglePotential([[0, 1, 2], [1, 2, 3], [2, 3, 4]], k=80.0, angle=1.95)
    cv = DihedralCV([0, 1, 2, 3], name="phi")

    base_cfg = SimulationConfig(
        dt=0.001,
        steps=24,
        sample_interval=6,
        diagnostic_interval=6,
        compile_force_evaluator=True,
        retain_sampled_frames=True,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    thermostat = LangevinThermostat(temperature=300.0, friction=1.0, seed=41)

    bias_full = WellTemperedMetadynamicsBias(
        cv, height=2.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )
    out_full = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=(bonds, angles),
        bias=bias_full,
        pace=4,
        masses=masses,
        config=base_cfg,
        thermostat=thermostat,
        grid_snapshot_interval=8,
    )

    # Split into two 12-step segments using exact state serialization.
    bias_seg1 = WellTemperedMetadynamicsBias(
        cv, height=2.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )
    out_seg1 = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=(bonds, angles),
        bias=bias_seg1,
        pace=4,
        masses=masses,
        config=replace(base_cfg, steps=12, initial_step=0, initial_time=0.0),
        thermostat=thermostat,
        grid_snapshot_interval=8,
    )
    restored_bias = WellTemperedMetadynamicsBias.from_state_dict(out_seg1.bias.to_state_dict())
    resumed_step = int(out_seg1.result.final_state.step)
    resumed_time = float(out_seg1.result.final_state.time)
    resumed_offset = int(out_seg1.result.thermostat_metadata["rng_step_offset"])
    assert resumed_step == 12
    assert resumed_offset == 12

    out_seg2 = simulate_metadynamics_nvt(
        out_seg1.result.final_state.positions,
        out_seg1.result.final_state.velocities,
        base_force_terms=(bonds, angles),
        bias=restored_bias,
        pace=4,
        masses=masses,
        config=replace(
            base_cfg,
            steps=12,
            initial_step=resumed_step,
            initial_time=resumed_time,
        ),
        thermostat=LangevinThermostat(
            temperature=300.0,
            friction=1.0,
            seed=41,
            rng_step_offset=resumed_offset,
        ),
        grid_snapshot_interval=8,
    )

    assert out_seg2.hill_steps.tolist() == out_full.hill_steps.tolist() == [4, 8, 12, 16, 20, 24]
    np.testing.assert_array_equal(
        np.asarray(out_seg2.result.final_state.positions),
        np.asarray(out_full.result.final_state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(out_seg2.result.final_state.velocities),
        np.asarray(out_full.result.final_state.velocities),
    )
    np.testing.assert_array_equal(out_seg2.hill_centers, out_full.hill_centers)
    np.testing.assert_array_equal(out_seg2.hill_heights, out_full.hill_heights)
    np.testing.assert_array_equal(out_seg2.final_bias_grid, out_full.final_bias_grid)

    merged_cv_steps = np.concatenate([out_seg1.cv_steps[:-1], out_seg2.cv_steps])
    merged_cv_traj = np.concatenate([out_seg1.cv_trajectory[:-1], out_seg2.cv_trajectory], axis=0)
    np.testing.assert_array_equal(merged_cv_steps, out_full.cv_steps)
    np.testing.assert_array_equal(merged_cv_traj, out_full.cv_trajectory)

    # Also check Nose-Hoover thermostat chain continuity across deposit chunks.
    nh_bias = WellTemperedMetadynamicsBias(
        cv, height=1.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=32
    )
    nh_vel = mx.array(np.random.default_rng(7).normal(0.0, 0.5, size=(5, 3)).astype(np.float32))
    nh_out = simulate_metadynamics_nvt(
        positions,
        nh_vel,
        base_force_terms=(bonds, angles),
        bias=nh_bias,
        pace=4,
        masses=masses,
        config=replace(base_cfg, steps=12, sample_interval=4, diagnostic_interval=4),
        thermostat=NoseHooverThermostat(temperature=300.0, relaxation_time=0.1),
    )
    assert nh_out.hill_steps.tolist() == [4, 8, 12]
    assert np.all(np.isfinite(np.asarray(nh_out.result.final_state.positions)))
    assert abs(float(nh_out.result.thermostat_metadata["chain_position"])) > 0.0


def test_simulate_metadynamics_nvt_multistep_block_size_parity_and_fresh_splines(monkeypatch):
    cell = Cell.cubic(20.0)
    positions = mx.array(_chain(45.0, rotated=True, seed=23))
    velocities = mx.zeros_like(positions)
    masses = mx.full((5,), 12.0, dtype=mx.float32)
    bonds = HarmonicBondPotential([[0, 1], [1, 2], [2, 3], [3, 4]], k=400.0, length=1.45)
    angles = HarmonicAnglePotential([[0, 1, 2], [1, 2, 3], [2, 3, 4]], k=80.0, angle=1.95)
    lj = LennardJonesPotential(epsilon=0.2, sigma=2.5, cutoff=6.0)
    base_terms = (bonds, angles, lj)
    cv = DihedralCV([0, 1, 2, 3], name="phi")

    base_cfg = SimulationConfig(
        dt=0.001,
        steps=24,
        sample_interval=6,
        diagnostic_interval=12,
        retain_sampled_frames=True,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    thermostat = LangevinThermostat(temperature=300.0, friction=1.0, seed=29)

    # 1. Reference block_size=1 run.
    step1_samples: list[int] = []
    step1_diags: list[int] = []

    def step1_reporter(event):
        if event.event_type == "sample":
            step1_samples.append(int(event.step))
        elif event.event_type == "diagnostic":
            step1_diags.append(int(event.step))

    bias_step1 = WellTemperedMetadynamicsBias(
        cv, height=12.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )
    nm_step1 = NeighborListManager(cell, cutoff=6.0, skin=1.5)
    out_step1 = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=base_terms,
        bias=bias_step1,
        pace=8,
        masses=masses,
        cell=cell,
        neighbor_manager=nm_step1,
        config=replace(base_cfg, block_size=1),
        thermostat=thermostat,
        reporters=(step1_reporter,),
        grid_snapshot_interval=10,
    )

    # 2. Multi-step block_size=4 run with spies on _LangevinBlockExecutor.advance and admission.
    recorded_substeps: list[int] = []
    orig_advance = _LangevinBlockExecutor.advance

    def spy_advance(self, state, n_substeps):
        recorded_substeps.append(int(n_substeps))
        return orig_advance(self, state, n_substeps)

    admit_calls = 0
    orig_admit = metadynamics_mod._admit_direct_md

    def spy_admit(*args, **kwargs):
        nonlocal admit_calls
        admit_calls += 1
        return orig_admit(*args, **kwargs)

    monkeypatch.setattr(_LangevinBlockExecutor, "advance", spy_advance)
    monkeypatch.setattr(metadynamics_mod, "_admit_direct_md", spy_admit)

    blocked_samples: list[int] = []
    blocked_diags: list[int] = []

    def blocked_reporter(event):
        if event.event_type == "sample":
            blocked_samples.append(int(event.step))
        elif event.event_type == "diagnostic":
            blocked_diags.append(int(event.step))

    bias_blocked = WellTemperedMetadynamicsBias(
        cv, height=12.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )
    nm_blocked = NeighborListManager(cell, cutoff=6.0, skin=1.5)
    out_blocked = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=base_terms,
        bias=bias_blocked,
        pace=8,
        masses=masses,
        cell=cell,
        neighbor_manager=nm_blocked,
        config=replace(base_cfg, block_size=4),
        thermostat=thermostat,
        reporters=(blocked_reporter,),
        grid_snapshot_interval=10,
    )

    # Multi-step compiled blocks genuinely ran between pace/sample boundaries, and
    # direct MD admission ran once for the whole run rather than per chunk.
    assert admit_calls == 1
    assert recorded_substeps == [4, 2, 2, 4, 4, 2, 4, 2]
    assert sum(recorded_substeps) == 24
    assert max(recorded_substeps) == 4
    assert out_blocked.result.nonbonded_report["langevin_block_size"] == 4
    assert out_blocked.result.nonbonded_report["langevin_block_fallback_reason"] is None

    # Exact event cadences and PRNG offset match block_size=1.
    assert blocked_samples == step1_samples == [0, 6, 12, 18, 24]
    assert blocked_diags == step1_diags == [0, 12, 24]
    assert out_blocked.cv_steps.tolist() == out_step1.cv_steps.tolist() == [0, 6, 12, 18, 24]
    assert out_blocked.hill_steps.tolist() == out_step1.hill_steps.tolist() == [8, 16, 24]
    assert (
        out_blocked.bias_snapshot_steps.tolist()
        == out_step1.bias_snapshot_steps.tolist()
        == [0, 10, 20, 24]
    )
    assert out_blocked.result.sampled_steps.tolist() == [0, 6, 12, 18, 24]
    assert out_blocked.result.diagnostic_steps.tolist() == [0, 12, 24]
    assert (
        out_blocked.result.thermostat_metadata["rng_step_offset"]
        == out_step1.result.thermostat_metadata["rng_step_offset"]
        == 24
    )

    # Numerical parity against block_size=1 across trajectory, hills, and snapshots.
    np.testing.assert_allclose(
        np.asarray(out_blocked.result.final_state.positions),
        np.asarray(out_step1.result.final_state.positions),
        atol=2e-4,
    )
    np.testing.assert_allclose(
        np.asarray(out_blocked.result.final_state.velocities),
        np.asarray(out_step1.result.final_state.velocities),
        atol=5e-4,
    )
    np.testing.assert_allclose(out_blocked.cv_trajectory, out_step1.cv_trajectory, atol=2e-4)
    np.testing.assert_allclose(out_blocked.hill_centers, out_step1.hill_centers, atol=2e-4)
    np.testing.assert_allclose(out_blocked.hill_heights, out_step1.hill_heights, atol=1e-3)
    np.testing.assert_allclose(out_blocked.final_bias_grid, out_step1.final_bias_grid, atol=2e-3)
    np.testing.assert_allclose(out_blocked.bias_snapshots, out_step1.bias_snapshots, atol=2e-3)
    np.testing.assert_allclose(
        np.asarray(out_blocked.result.potential_energy_by_term["metadynamics_bias"]),
        np.asarray(out_step1.result.potential_energy_by_term["metadynamics_bias"]),
        atol=2e-3,
    )

    # 3. Unbiased control (height=0.0) with block_size=4 proves deposited hills
    # actually changed the compiled block dynamics after step 8 (zero stale cache).
    bias_zero = WellTemperedMetadynamicsBias(
        cv, height=0.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )
    nm_zero = NeighborListManager(cell, cutoff=6.0, skin=1.5)
    out_zero = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=base_terms,
        bias=bias_zero,
        pace=8,
        masses=masses,
        cell=cell,
        neighbor_manager=nm_zero,
        config=replace(base_cfg, block_size=4),
        thermostat=thermostat,
    )
    bias_effect = float(
        np.max(
            np.abs(
                np.asarray(out_blocked.result.final_state.positions)
                - np.asarray(out_zero.result.final_state.positions)
            )
        )
    )
    parity_diff = float(
        np.max(
            np.abs(
                np.asarray(out_blocked.result.final_state.positions)
                - np.asarray(out_step1.result.final_state.positions)
            )
        )
    )
    assert bias_effect > 1e-4
    assert parity_diff < 0.05 * bias_effect

    # 4. Split two-segment continuation with block_size=4 matches continuous block_size=4.
    bias_p1 = WellTemperedMetadynamicsBias(
        cv, height=12.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )
    nm_p1 = NeighborListManager(cell, cutoff=6.0, skin=1.5)
    out_p1 = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=base_terms,
        bias=bias_p1,
        pace=8,
        masses=masses,
        cell=cell,
        neighbor_manager=nm_p1,
        config=replace(base_cfg, steps=16, block_size=4),
        thermostat=thermostat,
    )
    bias_p2 = WellTemperedMetadynamicsBias.from_state_dict(out_p1.bias.to_state_dict())
    out_p2 = simulate_metadynamics_nvt(
        out_p1.result.final_state.positions,
        out_p1.result.final_state.velocities,
        base_force_terms=base_terms,
        bias=bias_p2,
        pace=8,
        masses=masses,
        cell=cell,
        neighbor_manager=nm_p1,
        config=replace(
            base_cfg,
            steps=8,
            initial_step=int(out_p1.result.final_state.step),
            initial_time=float(out_p1.result.final_state.time),
            block_size=4,
        ),
        thermostat=LangevinThermostat(
            temperature=300.0,
            friction=1.0,
            seed=29,
            rng_step_offset=int(out_p1.result.thermostat_metadata["rng_step_offset"]),
        ),
    )
    assert out_p2.result.nonbonded_report["langevin_block_size"] == 4
    assert out_p2.hill_steps.tolist() == [8, 16, 24]
    np.testing.assert_array_equal(
        np.asarray(out_p2.result.final_state.positions),
        np.asarray(out_blocked.result.final_state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(out_p2.result.final_state.velocities),
        np.asarray(out_blocked.result.final_state.velocities),
    )
    np.testing.assert_array_equal(out_p2.final_bias_grid, out_blocked.final_bias_grid)

    # 5. Streaming mode (retain_sampled_frames=False, retain_diagnostics=False) with
    # 2D bias and block_size=4 retains only the latest diagnostic row and empty frames.
    cv2 = DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4]], name="phi_psi")
    bias_2d = WellTemperedMetadynamicsBias(
        cv2,
        height=4.0,
        sigmas=(0.35, 0.35),
        bias_factor=6.0,
        temperature=300.0,
        grid_widths=(24, 24),
    )
    recorded_substeps.clear()
    out_2d = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=base_terms,
        bias=bias_2d,
        pace=6,
        masses=masses,
        cell=cell,
        neighbor_manager=NeighborListManager(cell, cutoff=6.0, skin=1.5),
        config=replace(
            base_cfg,
            steps=12,
            sample_interval=6,
            diagnostic_interval=6,
            block_size=4,
            retain_sampled_frames=False,
            retain_diagnostics=False,
        ),
        thermostat=thermostat,
    )
    assert recorded_substeps == [4, 2, 4, 2]
    assert out_2d.result.nonbonded_report["langevin_block_size"] == 4
    assert out_2d.result.sampled_positions.shape == (0, 5, 3)
    assert out_2d.result.diagnostic_steps.tolist() == [12]
    assert out_2d.cv_steps.tolist() == [0, 6, 12]
    assert out_2d.hill_steps.tolist() == [6, 12]

    # 6. Edge cases: pace=1 falls back to block_size=1 and steps=0 succeeds cleanly.
    recorded_substeps.clear()
    bias_pace1 = WellTemperedMetadynamicsBias(
        cv, height=1.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=24
    )
    out_pace1 = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=base_terms,
        bias=bias_pace1,
        pace=1,
        masses=masses,
        cell=cell,
        neighbor_manager=NeighborListManager(cell, cutoff=6.0, skin=1.5),
        config=replace(base_cfg, steps=3, sample_interval=2, diagnostic_interval=2, block_size=4),
        thermostat=thermostat,
    )
    assert recorded_substeps == []
    assert out_pace1.result.nonbonded_report["langevin_block_size"] == 1
    assert out_pace1.hill_steps.tolist() == [1, 2, 3]

    bias_zero_steps = WellTemperedMetadynamicsBias(
        cv, height=1.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=24
    )
    out_zero_steps = simulate_metadynamics_nvt(
        positions,
        velocities,
        base_force_terms=base_terms,
        bias=bias_zero_steps,
        pace=4,
        masses=masses,
        cell=cell,
        neighbor_manager=NeighborListManager(cell, cutoff=6.0, skin=1.5),
        config=replace(base_cfg, steps=0, block_size=4),
        thermostat=thermostat,
    )
    assert out_zero_steps.cv_steps.tolist() == [0]
    assert out_zero_steps.hill_steps.tolist() == []
    assert out_zero_steps.bias_snapshot_steps.tolist() == [0]


def _paced_parts(split, *, pace=4, start=0, mode="eager", interval=1, reporter=None):
    """Run one seeded chain in the parts of ``split``, storing the bias between them."""

    positions = mx.array(_chain(40.0, rotated=True, seed=19))
    bias = WellTemperedMetadynamicsBias(
        DihedralCV([0, 1, 2, 3], name="phi"),
        height=2.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48,
    )
    config = SimulationConfig(
        dt=0.001,
        sample_interval=interval,
        diagnostic_interval=interval,
        compile_force_evaluator=mode == "compiled",
        block_size=4 if mode == "blocks" else 1,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    cell = Cell.cubic(20.0) if mode == "blocks" else None
    manager = None if cell is None else NeighborListManager(cell, cutoff=6.0, skin=1.5)
    velocities, step, time = mx.zeros_like(positions), start, 0.001 * start
    parts = []
    for steps in split:
        out = simulate_metadynamics_nvt(
            positions,
            velocities,
            base_force_terms=(
                HarmonicBondPotential([[0, 1], [1, 2], [2, 3], [3, 4]], k=400.0, length=1.45),
                HarmonicAnglePotential([[0, 1, 2], [1, 2, 3], [2, 3, 4]], k=80.0, angle=1.95),
            ),
            bias=bias,
            pace=pace,
            masses=mx.full((5,), 12.0, dtype=mx.float32),
            cell=cell,
            neighbor_manager=manager,
            config=replace(config, steps=steps, initial_step=step, initial_time=time),
            thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=41),
            reporters=reporter,
            grid_snapshot_interval=pace,
        )
        parts.append(out)
        bias = WellTemperedMetadynamicsBias.from_state_dict(out.bias.to_state_dict())
        final = out.result.final_state
        positions, velocities = final.positions, final.velocities
        step, time = int(final.step), float(final.time)
    return parts


@pytest.mark.parametrize("mode", ["eager", "compiled"])
@pytest.mark.parametrize("start", [0, 3, 4])
@pytest.mark.parametrize("split", [(4, 4), (3, 5), (5, 3), (2, 2, 2, 2)])
def test_split_metadynamics_reproduces_the_continuous_run(split, start, mode):
    """Hills follow the absolute step, so a stored bias continues the same trajectory."""

    (full,) = _paced_parts((8,), start=start, mode=mode)
    parts = _paced_parts(split, start=start, mode=mode)
    last = parts[-1]
    end = start + 8

    expected = [step for step in range(start + 1, end + 1) if step % 4 == 0]
    assert full.hill_steps.tolist() == last.hill_steps.tolist() == expected
    # Every step is a diagnostic step, so both runs evaluate the same force route
    # from the same FP32 state and the FP64 grid. Only the clock is summed differently.
    for name in ("hill_centers", "hill_heights", "final_bias_grid"):
        np.testing.assert_array_equal(getattr(last, name), getattr(full, name))
    np.testing.assert_allclose(last.hill_time, full.hill_time, rtol=1e-12)
    for name in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(
            np.asarray(getattr(last.result.final_state, name)),
            np.asarray(getattr(full.result.final_state, name)),
        )

    # A part repeats the last frame of the part before it.
    steps = np.concatenate([parts[0].cv_steps, *(part.cv_steps[1:] for part in parts[1:])])
    series = np.concatenate(
        [parts[0].cv_trajectory, *(part.cv_trajectory[1:] for part in parts[1:])]
    )
    np.testing.assert_array_equal(steps, full.cv_steps)
    np.testing.assert_array_equal(series, full.cv_trajectory)
    edges = full.grid_edges[0]
    np.testing.assert_array_equal(
        np.histogram(series, bins=edges)[0], np.histogram(full.cv_trajectory, bins=edges)[0]
    )
    stored = {
        int(step): grid
        for part in parts
        for step, grid in zip(part.bias_snapshot_steps, part.bias_snapshots, strict=True)
    }
    assert set(expected) <= set(full.bias_snapshot_steps.tolist())
    for step, grid in zip(full.bias_snapshot_steps, full.bias_snapshots, strict=True):
        np.testing.assert_array_equal(stored[int(step)], grid)


@pytest.mark.parametrize("mode", ["eager", "compiled"])
@pytest.mark.parametrize(
    ("split", "start", "pace", "expected"),
    [
        ((3,), 0, 4, []),
        ((3,), 3, 4, [4]),
        ((6,), 0, 10, []),
        ((6,), 7, 10, [10]),
        ((3, 3, 3, 3), 0, 10, [10]),
        ((1, 2), 5, 1, [6, 7, 8]),
        ((0, 4), 4, 4, [8]),
    ],
)
def test_metadynamics_pace_counts_absolute_steps(split, start, pace, expected, mode):
    out = _paced_parts(split, start=start, pace=pace, mode=mode)[-1]
    assert out.hill_steps.tolist() == expected
    np.testing.assert_allclose(out.hill_time, 0.001 * np.asarray(expected), rtol=1e-12)


@pytest.mark.parametrize("mode", ["eager", "compiled"])
@pytest.mark.parametrize("stop", [4, 5])
def test_metadynamics_continuation_starts_from_the_deposited_bias(stop, mode):
    """A stop on or just after a deposit resumes with the force of the grown bias."""

    seen: dict[int, list[np.ndarray]] = {}

    def record(event):
        if event.event_type == "sample":
            seen.setdefault(int(event.step), []).append(np.asarray(event.state.forces).copy())

    _paced_parts((8,), mode=mode, reporter=record)
    continuous = {step: forces for step, (forces,) in seen.items()}
    seen.clear()
    _, last = _paced_parts((stop, 8 - stop), mode=mode, reporter=record)
    before, first = seen[stop]
    np.testing.assert_array_equal(before, continuous[stop])
    if stop == 4:
        # The hill at this step is newer than the force that ends the first part.
        assert np.any(first != before)
    else:
        np.testing.assert_array_equal(first, before)
    np.testing.assert_array_equal(seen[8][0], continuous[8])
    assert last.hill_steps.tolist() == [4, 8]


@pytest.mark.parametrize(
    ("start", "steps", "blocks", "size"),
    [(0, 8, [4, 4], 4), (3, 8, [1, 4, 3], 4), (3, 4, [1, 3], 3), (3, 2, [], 1)],
)
def test_metadynamics_blocks_end_at_absolute_deposits(monkeypatch, start, steps, blocks, size):
    advanced: list[int] = []
    advance = _LangevinBlockExecutor.advance

    def spy(self, state, n_substeps):
        advanced.append(int(n_substeps))
        return advance(self, state, n_substeps)

    monkeypatch.setattr(_LangevinBlockExecutor, "advance", spy)
    (out,) = _paced_parts((steps,), start=start, mode="blocks", interval=100)
    assert advanced == blocks
    assert out.result.nonbonded_report["langevin_block_size"] == size


@pytest.mark.parametrize("mode", ["eager", "compiled", "blocks"])
@pytest.mark.parametrize("split", [(4, 4), (3, 5), (5, 3), (2, 2, 2, 2)])
def test_split_metadynamics_keeps_parity_without_inner_output(split, mode):
    (full,) = _paced_parts((8,), start=3, mode=mode, interval=100)
    last = _paced_parts(split, start=3, mode=mode, interval=100)[-1]
    assert full.hill_steps.tolist() == last.hill_steps.tolist() == [4, 8]
    # A part made only of single-step chunks declines compiled blocks and takes the
    # per-step path. Its FP32 velocity update is ordered differently and rounds apart.
    atol = 2e-6 if mode == "blocks" else 0.0
    for actual, expected in (
        (last.result.final_state.positions, full.result.final_state.positions),
        (last.result.final_state.velocities, full.result.final_state.velocities),
        (last.hill_centers, full.hill_centers),
        (last.hill_heights, full.hill_heights),
        (last.final_bias_grid, full.final_bias_grid),
    ):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=0.0, atol=atol)


@pytest.mark.parametrize(
    ("start", "steps", "pace", "interval"),
    [(0, 8, 4, 4), (3, 8, 4, 4), (3, 2, 4, 4), (3, 2, 4, 100), (4, 3, 4, 2), (5, 3, 1, 2)],
)
def test_metadynamics_forecast_covers_shifted_hills(monkeypatch, start, steps, pace, interval):
    (out,) = _paced_parts((steps,), start=start, pace=pace, interval=interval)
    requests: list[int] = []
    monkeypatch.setattr(metadynamics_mod, "_admit_direct_md", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        metadynamics_mod._admission,
        "admit",
        lambda **kwargs: requests.append(kwargs["additional_bytes"]),
    )
    empty = WellTemperedMetadynamicsBias(
        out.bias.cv, height=2.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=48
    )
    metadynamics_mod._admit_metadynamics_md(
        mx.zeros((5, 3)),
        SimulationConfig(steps=steps, sample_interval=interval, initial_step=start),
        (),
        (),
        bias=empty,
        pace=pace,
        grid_snapshot_interval=pace,
        neighbor_manager=None,
        cell=None,
    )
    hills = (out.hill_steps, out.hill_time, out.hill_centers, out.hill_heights, out.hill_sigmas)
    frames = (out.cv_steps, out.cv_time, out.cv_trajectory)
    # Snapshots exist twice while the returned stack is built.
    needed = 2 * out.bias_snapshots.nbytes + sum(array.nbytes for array in (*hills, *frames))
    assert requests[0] >= needed


@pytest.mark.parametrize(("bias_factor", "scale"), [(2.0, 2.0), (5.0, 1.25), (math.inf, 1.0)])
def test_free_energy_estimate_rescales_the_bias(bias_factor, scale):
    """The well-tempered bias converges to -(1 - 1/gamma) F, so F = -V gamma/(gamma - 1)."""

    bias = WellTemperedMetadynamicsBias(
        DihedralCV([0, 1, 2, 3]),
        height=0.8,
        sigmas=0.2,
        bias_factor=bias_factor,
        temperature=300.0,
        grid_widths=64,
    )
    center = float(bias.grid_centers[0][20])
    bias.deposit([center], step=1, time=1.0)
    estimate = bias.estimated_free_energy_grid()
    # A single hill of height 0.8 is a well of depth 0.8 gamma/(gamma - 1).
    assert int(np.argmin(estimate)) == 20
    assert estimate.max() - estimate.min() == pytest.approx(0.8 * scale, rel=1.0e-6)


def test_1d_double_well_wt_metadynamics_recovers_profile():
    # Fast 1D periodic Langevin dynamics directly on the torsion CV (no full MD overhead).
    rng = np.random.default_rng(7)
    cv = DihedralCV([0, 1, 2, 3])
    temp = 300.0
    kbt = BOLTZMANN_CONSTANT_KJ_MOL_K * temp
    barrier = 8.0

    def true_u(theta: float) -> float:
        return barrier * (0.5 * (1.0 + math.cos(2.0 * theta)) + 0.12 * math.sin(theta))

    def true_du(theta: float) -> float:
        return barrier * (-math.sin(2.0 * theta) + 0.12 * math.cos(theta))

    bias = WellTemperedMetadynamicsBias(
        cv,
        height=0.8,
        sigmas=0.35,
        # A small bias factor separates F from -V by a factor of two.
        bias_factor=2.0,
        temperature=temp,
        grid_widths=64,
    )
    grid = bias.grid_centers[0]
    true_grid = np.asarray([true_u(float(x)) for x in grid], dtype=np.float64)
    true_grid -= float(np.min(true_grid))

    theta = -math.pi / 2.0
    step_size = 0.05
    noise_scale = math.sqrt(2.0 * step_size * kbt)
    h = 1e-4
    for step in range(1, 4001):
        v_p = float(bias.evaluate_bias_from_cv(np.array([theta + h])))
        v_m = float(bias.evaluate_bias_from_cv(np.array([theta - h])))
        grad_bias = (v_p - v_m) / (2.0 * h)
        grad_tot = true_du(theta) + grad_bias
        next_theta = theta - step_size * grad_tot + noise_scale * rng.normal()
        theta = float(wrap_periodic_angle(next_theta))
        if step % 10 == 0:
            bias.deposit([theta], step=step, time=float(step))

    est = bias.estimated_free_energy_grid()
    corr = float(np.corrcoef(est, true_grid)[0, 1])
    assert corr > 0.90
    # Correlation ignores the scale. A regression slope does not. Sixteen seeds gave slopes
    # from 0.73 to 0.90, and reporting -V instead of F would halve them.
    slope = float(np.polyfit(true_grid, est, 1)[0])
    assert 0.58 < slope < 1.3


def test_enhanced_sampling_bundle_roundtrip_and_tamper_detection(tmp_path):
    rng = np.random.default_rng(19)
    n_k = np.array([15, 15], dtype=np.int64)
    xs = np.concatenate([rng.normal(-0.5, 0.5, size=15), rng.normal(0.5, 0.5, size=15)])
    ys = rng.uniform(-np.pi, np.pi, size=30)
    u_kn = np.vstack([2.0 * (1.0 - np.cos(xs + 0.5)), 2.0 * (1.0 - np.cos(xs - 0.5))])
    mbar_res = solve_mbar(u_kn, n_k, tol=1e-12)
    pmf = pmf_2d_from_mbar(np.column_stack([xs, ys]), mbar_res, u_kn, n_k, bins=4, kbt=2.5)

    cv = DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4]])
    bias = WellTemperedMetadynamicsBias(
        cv, height=1.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=16
    )
    bias.deposit([0.1, -0.2], step=5, time=0.01)
    config = SimulationConfig(dt=0.001, steps=4, sample_interval=2, diagnostic_interval=2)
    bonds = HarmonicBondPotential([[0, 1], [1, 2], [2, 3], [3, 4]], k=300.0, length=1.45)
    metad = simulate_metadynamics_nvt(
        mx.array(_chain(45.0, rotated=True)),
        mx.zeros((5, 3), dtype=mx.float32),
        base_force_terms=(bonds,),
        bias=bias,
        pace=2,
        masses=mx.full((5,), 12.0, dtype=mx.float32),
        config=config,
        thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=2),
    )

    bundle_dir = tmp_path / "bundle"
    write_enhanced_sampling_bundle(
        bundle_dir,
        metadata={"system": "toy", "seed": 19},
        umbrella_pmf=pmf,
        umbrella_mbar=mbar_res,
        umbrella_window_centers=np.array([[-0.5, 0.0], [0.5, 0.0]]),
        umbrella_window_k=np.full((2, 2), 2.0),
        umbrella_window_g=np.ones(2),
        umbrella_window_counts=n_k,
        unbiased_trajectory={"steps": np.array([0, 1], dtype=np.int64), "phi_rad": xs[:2]},
        metadynamics=metad,
    )
    manifest = verify_enhanced_sampling_bundle(bundle_dir)
    assert manifest["schema"] == ENHANCED_SAMPLING_BUNDLE_SCHEMA
    assert set(manifest["artifacts"]) == {
        "umbrella_pmf.npz",
        "unbiased_trajectory.npz",
        "metadynamics.npz",
    }

    # Corrupted byte must fail SHA-256 verification.
    target = bundle_dir / "metadynamics.npz"
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 0xFF
    target.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_enhanced_sampling_bundle(bundle_dir)

    # Path traversal in manifest must be rejected.
    tampered_manifest = dict(manifest)
    tampered_manifest["artifacts"] = {
        "escape": {"path": "../escape.npz", "byte_size": 1, "sha256": "0" * 64}
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(tampered_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes bundle"):
        verify_enhanced_sampling_bundle(bundle_dir)

    # Object dtype must be rejected to keep allow_pickle=False.
    with pytest.raises(ValueError, match="object dtype"):
        write_enhanced_sampling_bundle(
            tmp_path / "bad_bundle",
            metadata={},
            unbiased_trajectory={"bad": np.array([{"a": 1}], dtype=object)},
        )


def test_enhanced_sampling_bundle_strict_json_symlink_and_validation(tmp_path):
    # 1. NaN / Infinity metadata rejected before creating any .npz files.
    orphan_dir = tmp_path / "nan_bundle"
    with pytest.raises(ValueError, match="RFC 8259"):
        write_enhanced_sampling_bundle(
            orphan_dir,
            metadata={"bad": float("nan")},
            unbiased_trajectory={"steps": np.array([0], dtype=np.int64)},
        )
    assert not orphan_dir.exists()

    inf_dir = tmp_path / "inf_bundle"
    with pytest.raises(ValueError, match="RFC 8259"):
        write_enhanced_sampling_bundle(
            inf_dir,
            metadata={"bad": float("inf")},
            unbiased_trajectory={"steps": np.array([0], dtype=np.int64)},
        )
    assert not inf_dir.exists()

    # 2. Umbrella companion arguments without umbrella_pmf rejected.
    with pytest.raises(ValueError, match="require umbrella_pmf"):
        write_enhanced_sampling_bundle(
            tmp_path / "orphan_umbrella",
            metadata={},
            umbrella_window_counts=np.array([10], dtype=np.int64),
            unbiased_trajectory={"steps": np.array([0], dtype=np.int64)},
        )

    # 3. Verify rejects NaN/Infinity, bool byte_size, extra keys, and non-dict metadata.
    valid_dir = tmp_path / "valid_bundle"
    write_enhanced_sampling_bundle(
        valid_dir,
        metadata={"ok": 1},
        unbiased_trajectory={"steps": np.array([0, 1], dtype=np.int64)},
    )
    base_manifest = verify_enhanced_sampling_bundle(valid_dir)

    (valid_dir / "manifest.json").write_text(
        json.dumps(base_manifest).replace('"ok": 1', '"ok": NaN'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-standard JSON constant"):
        verify_enhanced_sampling_bundle(valid_dir)

    bad_bool = json.loads(json.dumps(base_manifest))
    bad_bool["artifacts"]["unbiased_trajectory.npz"]["byte_size"] = True
    (valid_dir / "manifest.json").write_text(json.dumps(bad_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="byte_size mismatch"):
        verify_enhanced_sampling_bundle(valid_dir)

    bad_keys = dict(base_manifest, extra="nope")
    (valid_dir / "manifest.json").write_text(json.dumps(bad_keys), encoding="utf-8")
    with pytest.raises(ValueError, match="keys must be exactly"):
        verify_enhanced_sampling_bundle(valid_dir)

    bad_units = dict(base_manifest, units=["radian"])
    (valid_dir / "manifest.json").write_text(json.dumps(bad_units), encoding="utf-8")
    with pytest.raises(ValueError, match="units must be a JSON object"):
        verify_enhanced_sampling_bundle(valid_dir)

    # 4. Symlinked manifest.json rejected.
    sym_dir = tmp_path / "symlink_bundle"
    sym_dir.mkdir()
    outside = tmp_path / "outside_manifest.json"
    outside.write_text(json.dumps(base_manifest), encoding="utf-8")
    (sym_dir / "manifest.json").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        verify_enhanced_sampling_bundle(sym_dir)

    # 5. Uppercase .NPZ with pickled object array rejected by allow_pickle=False.
    import hashlib

    upper_dir = tmp_path / "upper_npz_bundle"
    upper_dir.mkdir()
    upper_file = upper_dir / "PAYLOAD.NPZ"
    with upper_file.open("wb") as fh:
        np.savez(fh, bad=np.array([{"x": 1}], dtype=object))
    raw_bytes = upper_file.read_bytes()
    upper_manifest = {
        "schema": ENHANCED_SAMPLING_BUNDLE_SCHEMA,
        "units": {},
        "metadata": {},
        "artifacts": {
            "PAYLOAD.NPZ": {
                "path": "PAYLOAD.NPZ",
                "byte_size": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
        },
    }
    (upper_dir / "manifest.json").write_text(json.dumps(upper_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="allow_pickle=False"):
        verify_enhanced_sampling_bundle(upper_dir)


def test_runner_consistency_diagnostics_handles_empty_pmf():
    import importlib.util

    from mlx_atomistic.enhanced_sampling.mbar import PMF2DResult

    runner_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "run_alanine_dipeptide_enhanced_sampling.py"
    )
    spec = importlib.util.spec_from_file_location(
        "run_alanine_dipeptide_enhanced_sampling",
        runner_path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)

    cv = DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4]])
    bias = WellTemperedMetadynamicsBias(
        cv, height=1.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=(16, 16)
    )
    empty_pmf = PMF2DResult(
        phi_edges=np.linspace(-np.pi, np.pi, 5),
        psi_edges=np.linspace(-np.pi, np.pi, 5),
        phi_centers=np.linspace(-np.pi, np.pi, 4, endpoint=False),
        psi_centers=np.linspace(-np.pi, np.pi, 4, endpoint=False),
        free_energy=np.full((4, 4), np.nan),
        uncertainty=np.full((4, 4), np.nan),
        counts=np.zeros((4, 4), dtype=np.int64),
        neff=np.zeros((4, 4), dtype=np.float64),
        ref_bin=(0, 0),
        kbt=2.5,
        window_histograms=None,
    )
    diag = module._consistency_diagnostics(empty_pmf, bias, bias.estimated_free_energy_grid())
    assert diag["occupied_bin_count"] == 0
    assert diag["low_energy_bin_count"] == 0
    assert diag["correlation"] is None
    assert diag["mean_aligned_rmse_kj_mol"] is None
    assert diag["global_basin_distance_rad"] is None
    assert diag["mbar_global_basin_rad"] is None
    assert diag["metad_global_basin_rad"] is None


@pytest.mark.gpu
@pytest.mark.parametrize("dim", [1, 2])
def test_metadynamics_metal_matches_cpu(monkeypatch, dim):
    atoms = [0, 1, 2, 3] if dim == 1 else [[0, 1, 2, 3], [1, 2, 3, 4]]
    cv = DihedralCV(atoms)
    bias = WellTemperedMetadynamicsBias(
        cv, height=2.0, sigmas=0.35, bias_factor=6.0, temperature=300.0, grid_widths=32
    )
    bias.deposit([0.3] * dim, step=1, time=0.002)
    bias.deposit([-1.2] * dim, step=2, time=0.004)
    coords = mx.array(_chain(70.0, rotated=True, seed=29))
    cell = Cell.cubic(25.0)
    with mx.stream(mx.cpu):
        e_cpu, f_cpu = bias.energy_forces(coords, cell=cell)
        mx.eval(e_cpu, f_cpu)
    with metal_device(monkeypatch):
        e_gpu, f_gpu = bias.energy_forces(coords, cell=cell)
        mx.eval(e_gpu, f_gpu)
    assert float(e_gpu) == pytest.approx(float(e_cpu), abs=1e-4)
    np.testing.assert_allclose(np.asarray(f_gpu), np.asarray(f_cpu), atol=1e-3)


@pytest.mark.gpu
def test_explicit_water_alanine_dipeptide_metal_metadynamics_smoke(monkeypatch, tmp_path):
    prepared = configure_prepared_pme(
        import_amber_prmtop(prmtop_path=EXPLICIT_PRMTOP, coords_path=EXPLICIT_INPCRD),
        cutoff=9.0,
        alpha=0.34,
        grid_shape=(32, 32, 32),
        interpolation_order=4,
    )
    save_prepared_system(prepared, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    system, terms, constraints = build_mlx_system_from_artifact(artifact)
    (nb_term,) = [term for term in terms if term.name == "nonbonded"]

    cv = DihedralCV([[4, 6, 8, 14], [6, 8, 14, 16]], name="phi_psi")
    bias = WellTemperedMetadynamicsBias(
        cv,
        height=1.5,
        sigmas=(0.35, 0.35),
        bias_factor=6.0,
        temperature=300.0,
        grid_widths=(48, 48),
    )
    config = SimulationConfig(
        dt=0.002,
        steps=30,
        sample_interval=10,
        diagnostic_interval=10,
        compile_force_evaluator=True,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    with metal_device(monkeypatch):
        manager = NeighborListManager(
            system.cell,
            cutoff=9.0,
            skin=1.0,
            backend="mlx_interaction32",
            interaction32_exclusion_pairs=nb_term._aligned_lj_exclusion_pairs,
            interaction32_one_four_pairs=nb_term._aligned_lj_one_four_pairs,
        )
        out = simulate_metadynamics_nvt(
            mx.array(prepared.positions, dtype=mx.float32),
            mx.zeros_like(mx.array(prepared.positions, dtype=mx.float32)),
            base_force_terms=terms,
            bias=bias,
            pace=10,
            masses=mx.array(prepared.masses, dtype=mx.float32),
            cell=system.cell,
            neighbor_manager=manager,
            config=config,
            thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=11),
            constraints=constraints,
            grid_snapshot_interval=15,
        )

    assert out.hill_steps.tolist() == [10, 20, 30]
    assert np.all(np.isfinite(out.cv_trajectory))
    assert np.all((out.cv_trajectory >= -np.pi) & (out.cv_trajectory < np.pi))
    assert np.all(np.isfinite(np.asarray(out.result.potential_energy)))
    assert float(np.max(np.asarray(out.result.constraint_max_error))) < 1e-3


@pytest.mark.reference
def test_metadynamics_2d_bias_matches_openmm_metadynamics():
    mm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    unit = pytest.importorskip("openmm.unit")

    sigma = 0.35
    grid_w = 64
    hills = [
        (-1.2, 2.1, 1.5),
        (0.9, -0.8, 1.1),
        (-np.pi + 0.12, np.pi - 0.18, 0.9),
    ]

    cv = DihedralCV([[0, 1, 2, 3], [1, 2, 3, 4]], name="phi_psi")
    mlx_bias = WellTemperedMetadynamicsBias(
        cv,
        height=1.0,
        sigmas=(sigma, sigma),
        bias_factor=math.inf,
        temperature=300.0,
        grid_widths=(grid_w, grid_w),
    )
    for idx, (phi_c, psi_c, w) in enumerate(hills):
        mlx_bias.height = float(w)
        mlx_bias.deposit([phi_c, psi_c], step=idx + 1, time=float(idx + 1))

    system = mm.System()
    for _ in range(5):
        system.addParticle(12.0)
    phi_force = mm.CustomTorsionForce("theta")
    phi_force.addTorsion(0, 1, 2, 3)
    psi_force = mm.CustomTorsionForce("theta")
    psi_force.addTorsion(1, 2, 3, 4)
    # OpenMM uses endpoint=True (gridWidth = G + 1) to match MLX 2*pi/G node spacing.
    phi_var = app.BiasVariable(
        phi_force, -np.pi, np.pi, sigma, periodic=True, gridWidth=grid_w + 1
    )
    psi_var = app.BiasVariable(
        psi_force, -np.pi, np.pi, sigma, periodic=True, gridWidth=grid_w + 1
    )
    omm_meta = app.Metadynamics(
        system,
        [phi_var, psi_var],
        300.0 * unit.kelvin,
        10.0,
        1.0 * unit.kilojoule_per_mole,
        100,
    )
    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("Reference"),
    )
    for phi_c, psi_c, w in hills:
        omm_meta._addGaussian([phi_c, psi_c], w * unit.kilojoule_per_mole, context)

    # Compare across hill peaks, flanks, and the +-pi seam (OpenMM uses 1/(G-1) spacing).
    def _chain_phi_psi(phi_rad: float, psi_rad: float) -> np.ndarray:
        def place(a, b, c, length, bend, torsion):
            axis = (c - b) / np.linalg.norm(c - b)
            normal = np.cross(b - a, axis)
            normal /= np.linalg.norm(normal)
            side = np.cross(normal, axis)
            around = np.cos(torsion) * side + np.sin(torsion) * normal
            return c + length * (-np.cos(bend) * axis + np.sin(bend) * around)

        pts = [np.array([0.0, 1.4, 0.0]), np.zeros(3), np.array([1.5, 0.0, 0.0])]
        pts.append(place(*pts, 1.35, np.radians(115.0), phi_rad))
        pts.append(place(*pts[1:], 1.45, np.radians(110.0), psi_rad))
        arr = np.asarray(pts, dtype=np.float64)
        mat, _ = np.linalg.qr(np.random.default_rng(41).normal(size=(3, 3)))
        if np.linalg.det(mat) < 0.0:
            mat[:, 0] *= -1.0
        return (arr @ mat.T + 5.0).astype(np.float32)

    for phi_t, psi_t in (
        (-1.2, 2.1),
        (-1.0, 1.9),
        (0.9, -0.8),
        (0.7, -0.6),
        (-np.pi + 0.12, np.pi - 0.18),
        (-np.pi + 0.02, np.pi - 0.02),
    ):
        coords = _chain_phi_psi(phi_t, psi_t)
        context.setPositions(coords.astype(np.float64) * unit.angstrom)
        state = context.getState(getEnergy=True, getForces=True)
        e_omm = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        f_omm = state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.angstrom
        )
        e_mlx, f_mlx = mlx_bias.energy_forces(mx.array(coords))
        assert abs(float(e_mlx) - e_omm) <= 1e-5
        assert float(np.max(np.abs(np.asarray(f_mlx) - f_omm))) <= 1e-4
