"""Tests for 1D CVs, generic umbrella bias, 1D MBAR PMF, and relative COM steering."""

from __future__ import annotations

import tracemalloc
import warnings
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling import (
    CollectiveVariable,
    COMDistanceCV,
    DihedralCV,
    DistanceCombinationCV,
    DistanceCV,
    HarmonicCVBiasPotential,
    PeriodicTorsionBiasPotential,
    PMF1DResult,
    UmbrellaBias,
    basin_free_energy_difference,
    binding_free_energy_from_1d_pmf,
    evaluate_umbrella_bias_matrix,
    pmf_1d_from_mbar,
    run_umbrella_window,
    solve_mbar,
    statistical_inefficiency,
    wrap_periodic_angle,
)
from mlx_atomistic.enhanced_sampling.mbar import _weights_from_free_energies
from mlx_atomistic.force_runtime import _PreparedForcePipeline
from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
from mlx_atomistic.interaction_engine import _DeviceFusedHalfSchedule32
from mlx_atomistic.md import LangevinThermostat, SimulationConfig
from mlx_atomistic.neighbors import NeighborListManager, NeighborTiles
from mlx_atomistic.nonbonded import diagonal_strain_virial
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.steering import SteeredCOMBiasPotential, simulate_steered_nvt
from mlx_atomistic.units import (
    BOLTZMANN_CONSTANT_KJ_MOL_K,
    DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
)


def _minimum_image_fp64(dr: np.ndarray, cell_matrix: np.ndarray | None) -> np.ndarray:
    """Exact FP64 minimum-image vector for orthorhombic or triclinic cells."""

    if cell_matrix is None:
        return dr
    inv = np.linalg.inv(cell_matrix)
    frac = dr @ inv
    base_offset = np.round(frac)
    base = dr - base_offset @ cell_matrix
    offsets = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=np.float64,
    )
    shifts = offsets @ cell_matrix
    candidates = base[..., None, :] + shifts
    best = np.argmin(np.sum(candidates * candidates, axis=-1), axis=-1)
    chosen = offsets[best]
    return dr + (chosen - base_offset) @ cell_matrix


def _group_com_fp64(
    positions: np.ndarray,
    indices: list[int],
    masses: np.ndarray,
    cell_matrix: np.ndarray | None,
) -> np.ndarray:
    idx = np.asarray(indices, dtype=np.int64)
    w = masses[idx] / np.sum(masses[idx])
    pts = positions[idx]
    if cell_matrix is None:
        return np.sum(pts * w[:, None], axis=0)
    anchor = pts[0]
    rel = _minimum_image_fp64(pts - anchor[None, :], cell_matrix)
    return anchor + np.sum(rel * w[:, None], axis=0)


def _fd_forces(energy_fn, positions: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    forces = np.zeros_like(positions, dtype=np.float64)
    for idx in np.ndindex(positions.shape):
        shift = np.zeros_like(positions, dtype=np.float64)
        shift[idx] = eps
        forces[idx] = -(energy_fn(positions + shift) - energy_fn(positions - shift)) / (2.0 * eps)
    return forces


def _fd_virial_fp64(
    energy_fn,
    positions: np.ndarray,
    cell_matrix: np.ndarray | None,
    eps: float = 1e-5,
) -> np.ndarray:
    virial = np.zeros((3, 3), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for a in range(3):
        for b in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[a, b] = eps
            pos_p = positions @ (eye + delta)
            pos_m = positions @ (eye - delta)
            cell_p = None if cell_matrix is None else cell_matrix @ (eye + delta)
            cell_m = None if cell_matrix is None else cell_matrix @ (eye - delta)
            virial[a, b] = -(energy_fn(pos_p, cell_p) - energy_fn(pos_m, cell_m)) / (2.0 * eps)
    return virial


def _triclinic_cell_matrix() -> np.ndarray:
    return np.array(
        [
            [12.0, 0.0, 0.0],
            [2.4, 11.5, 0.0],
            [1.1, -1.7, 13.0],
        ],
        dtype=np.float64,
    )


def test_1d_cv_protocols_properties_and_validation():
    dist_single = DistanceCV((0, 1), name="d01")
    assert isinstance(dist_single, CollectiveVariable)
    assert dist_single.dim == 1
    assert dist_single.periodic is False
    assert dist_single.period is None
    assert dist_single.active_atoms == (0, 1)

    dist_multi = DistanceCV([(0, 2), (2, 1)], name="d_pair")
    assert dist_multi.dim == 2
    assert dist_multi.active_atoms == (0, 1, 2)

    for bad in (
        [],
        [0],
        [0, 1, 2],
        [(0, 0)],
        [(-1, 1)],
        [(True, 1)],
        [(0.0, 1.0)],
        [[0, 1, 2]],
    ):
        with pytest.raises(ValueError):
            DistanceCV(bad)

    with pytest.raises(ValueError):
        dist_multi.evaluate(mx.zeros((2, 3), dtype=mx.float32))
    with pytest.raises(ValueError):
        dist_multi.evaluate(mx.zeros((3, 2), dtype=mx.float32))
    with pytest.raises(ValueError):
        dist_multi.evaluate_trajectory(mx.zeros((3, 3), dtype=mx.float32))
    assert dist_multi.evaluate_trajectory(mx.zeros((0, 3, 3), dtype=mx.float32)).shape == (0, 2)

    comb = DistanceCombinationCV([(0, 1), (1, 2)], [1.0, -1.0], name="bond_diff")
    assert isinstance(comb, CollectiveVariable)
    assert comb.dim == 1
    assert comb.periodic is False
    assert comb.period is None
    assert comb.active_atoms == (0, 1, 2)

    for bad_weights in (
        [1.0],
        [0.0, 0.0],
        [True, -1.0],
        [np.nan, 1.0],
        [np.inf, -1.0],
        [1.0 + 0.0j, -1.0],
    ):
        with pytest.raises(ValueError):
            DistanceCombinationCV([(0, 1), (1, 2)], bad_weights)

    masses = np.array([12.0, 1.0, 14.0, 16.0, 0.0], dtype=np.float64)
    com_cv = COMDistanceCV([0, 1], [2, 3], masses, name="pocket_lig")
    assert isinstance(com_cv, CollectiveVariable)
    assert com_cv.dim == 1
    assert com_cv.periodic is False
    assert com_cv.period is None
    assert com_cv.active_atoms == (0, 1, 2, 3)

    for bad_args in (
        ([], [2, 3], masses),
        ([0, 0], [2, 3], masses),
        ([0, 2], [2, 3], masses),
        ([-1, 0], [2, 3], masses),
        ([True, 1], [2, 3], masses),
        ([0, 1], [2, 4], masses),
        ([0, 1], [2, 3], masses[:3]),
        ([0, 1], [2, 3], np.array([12.0, -1.0, 14.0, 16.0])),
        ([0, 1], [2, 3], np.array([12.0, np.nan, 14.0, 16.0])),
        ([0, 1], [2, 3], [True, 1.0, 14.0, 16.0]),
    ):
        with pytest.raises(ValueError):
            COMDistanceCV(*bad_args)


def test_harmonic_cv_bias_validation_and_protocol():
    cv1 = DistanceCV([(0, 1)])
    cv2 = DistanceCV([(0, 1), (1, 2)])
    bias = HarmonicCVBiasPotential(cv1, center=2.0, spring_constant=15.0, flat_bottom_radius=0.2)
    assert isinstance(bias, UmbrellaBias)
    assert bias.uses_neighbor_list is False
    assert bias._neighbor_tile_diagnostic_policy == "ignore"
    assert bias.supports_compile is True
    assert bias.supports_virial is True

    torsion_bias = PeriodicTorsionBiasPotential(
        cv=DihedralCV([0, 1, 2, 3]),
        centers=[0.0],
        force_constants=[10.0],
    )
    assert isinstance(torsion_bias, UmbrellaBias)

    with pytest.raises(TypeError):
        HarmonicCVBiasPotential("not_a_cv", center=1.0, spring_constant=10.0)
    with pytest.raises(ValueError):
        HarmonicCVBiasPotential(cv1, center=True, spring_constant=10.0)
    with pytest.raises(ValueError):
        HarmonicCVBiasPotential(cv1, center=np.nan, spring_constant=10.0)
    with pytest.raises(ValueError):
        HarmonicCVBiasPotential(cv1, center=1.0, spring_constant=-1.0)
    with pytest.raises(ValueError):
        HarmonicCVBiasPotential(cv1, center=1.0, spring_constant=10.0, flat_bottom_radius=-0.1)
    with pytest.raises(ValueError):
        HarmonicCVBiasPotential(cv2, center=[1.0, 2.0, 3.0], spring_constant=10.0)
    with pytest.raises(ValueError):
        HarmonicCVBiasPotential(cv1, center=1.0, spring_constant=10.0, supports_virial="yes")

    bias_no_vir = HarmonicCVBiasPotential(
        cv1, center=1.0, spring_constant=10.0, supports_virial=False
    )
    assert bias_no_vir.supports_virial is False
    assert bias_no_vir.analytic_virial_supported is False

    # bias_energy_from_cv supports both (N,) and (N, 1) for dim == 1, and rejects bad inputs.
    vals_1d = np.array([1.5, 2.0, 2.1, 2.6], dtype=np.float64)
    e_1d = bias.bias_energy_from_cv(vals_1d)
    e_2d = bias.bias_energy_from_cv(vals_1d[:, None])
    expected = 0.5 * 15.0 * np.maximum(np.abs(vals_1d - 2.0) - 0.2, 0.0) ** 2
    assert e_1d.shape == (4,)
    assert e_1d.dtype == np.float64
    np.testing.assert_allclose(e_1d, expected, atol=1e-14)
    np.testing.assert_allclose(e_2d, expected, atol=1e-14)

    for bad_vals in (1.5, [True, 2.0], [np.nan], np.ones((3, 2))):
        with pytest.raises(ValueError):
            bias.bias_energy_from_cv(bad_vals)

    with pytest.raises(TypeError):
        evaluate_umbrella_bias_matrix(vals_1d, ["not_a_bias"], kbt=2.5)
    with pytest.raises(ValueError):
        evaluate_umbrella_bias_matrix(vals_1d, [bias], kbt=True)
    with pytest.raises(ValueError):
        evaluate_umbrella_bias_matrix(vals_1d, [bias], kbt=-1.0)
    with pytest.raises(ValueError):
        evaluate_umbrella_bias_matrix([True, False], [bias], kbt=2.5)


@pytest.mark.parametrize("cell_kind", ["none", "cubic", "triclinic"])
@pytest.mark.parametrize("flat_bottom_radius", [0.0, 0.35])
def test_distance_and_combination_cv_forces_match_fd(cell_kind, flat_bottom_radius):
    cell_mat = (
        None
        if cell_kind == "none"
        else np.diag([12.0, 12.0, 12.0])
        if cell_kind == "cubic"
        else _triclinic_cell_matrix()
    )
    cell = None if cell_mat is None else Cell(cell_mat)

    positions = np.array(
        [
            [0.4, 0.3, 0.2],
            [1.6, 0.9, 1.1] if cell_kind == "none" else [11.3, 0.9, 1.1],
            [1.9, 2.2, 0.5] if cell_kind == "none" else [1.9, 11.4, 0.5],
            [4.2, 3.1, 2.7],
        ],
        dtype=np.float64,
    )
    if cell_kind == "triclinic":
        positions[1] = positions[0] + np.array([1.2, 0.7, 0.9]) + cell_mat[0]
        positions[2] = positions[1] + np.array([-0.8, 1.4, -0.6]) - cell_mat[1]
    pos_mx = mx.array(positions.astype(np.float32))

    # Multi-pair DistanceCV with shared atom 1.
    pairs = [(0, 1), (1, 2)]
    centers = [1.0, 1.1]
    ks = [22.0, 18.0]
    cv_dist = DistanceCV(pairs)
    bias_dist = HarmonicCVBiasPotential(
        cv_dist,
        center=centers,
        spring_constant=ks,
        flat_bottom_radius=flat_bottom_radius,
    )

    def ref_dist_energy(p: np.ndarray, cmat: np.ndarray | None = cell_mat) -> float:
        total = 0.0
        for (i, j), c, k in zip(pairs, centers, ks, strict=True):
            dr = _minimum_image_fp64(p[j] - p[i], cmat)
            d = np.sqrt(np.dot(dr, dr) + 1e-24)
            excess = max(0.0, abs(d - c) - flat_bottom_radius)
            total += 0.5 * k * excess * excess
        return float(total)

    e, f = bias_dist.energy_forces(pos_mx, cell=cell)
    e_vir, f_vir, w = bias_dist.energy_forces_virial(pos_mx, cell=cell)
    grad_f = -mx.grad(lambda x: bias_dist.potential_energy(x, cell=cell))(pos_mx)
    fd_f = _fd_forces(ref_dist_energy, positions)
    fd_w = _fd_virial_fp64(ref_dist_energy, positions, cell_mat)

    assert float(e) == pytest.approx(ref_dist_energy(positions), abs=1e-4)
    assert float(e_vir) == pytest.approx(float(e), abs=1e-6)
    np.testing.assert_allclose(np.asarray(f), fd_f, atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_vir), np.asarray(f), atol=1e-6)
    np.testing.assert_allclose(np.asarray(grad_f), np.asarray(f), atol=1e-5)
    np.testing.assert_allclose(np.asarray(w), fd_w, atol=1e-3)
    np.testing.assert_allclose(np.sum(np.asarray(f), axis=0), 0.0, atol=1e-4)

    # DistanceCombinationCV bond-difference q = d(0,1) - d(1,2).
    weights = [1.0, -1.0]
    cv_comb = DistanceCombinationCV(pairs, weights)
    bias_comb = HarmonicCVBiasPotential(
        cv_comb,
        center=0.45,
        spring_constant=30.0,
        flat_bottom_radius=flat_bottom_radius,
    )

    def ref_comb_energy(p: np.ndarray, cmat: np.ndarray | None = cell_mat) -> float:
        q = 0.0
        for (i, j), wt in zip(pairs, weights, strict=True):
            dr = _minimum_image_fp64(p[j] - p[i], cmat)
            q += wt * np.sqrt(np.dot(dr, dr) + 1e-24)
        excess = max(0.0, abs(q - 0.45) - flat_bottom_radius)
        return float(0.5 * 30.0 * excess * excess)

    ec, fc, wc = bias_comb.energy_forces_virial(pos_mx, cell=cell)
    assert float(ec) == pytest.approx(ref_comb_energy(positions), abs=1e-4)
    np.testing.assert_allclose(np.asarray(fc), _fd_forces(ref_comb_energy, positions), atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(wc),
        _fd_virial_fp64(ref_comb_energy, positions, cell_mat),
        atol=1e-3,
    )


@pytest.mark.parametrize("cell_kind", ["none", "cubic", "triclinic"])
@pytest.mark.parametrize("flat_bottom_radius", [0.0, 0.25])
def test_com_distance_cv_periodic_unwrapping_forces_and_virial(cell_kind, flat_bottom_radius):
    cell_mat = (
        None
        if cell_kind == "none"
        else np.diag([12.0, 12.0, 12.0])
        if cell_kind == "cubic"
        else _triclinic_cell_matrix()
    )
    cell = None if cell_mat is None else Cell(cell_mat)

    # Multi-atom group A straddles x=0/L boundary and group B straddles y=0/L boundary.
    positions = np.array(
        [
            [0.2, 2.0, 2.0],
            [-0.5, 2.4, 2.2],
            [0.6, 1.5, 2.5],
            [3.2, 0.1, 3.4],
            [3.8, -0.6, 3.1],
            [2.9, 0.5, 3.9],
        ],
        dtype=np.float64,
    )
    if cell_mat is not None:
        # Wrap individual atoms into the primary periodic cell so molecules are split.
        inv = np.linalg.inv(cell_mat)
        frac = positions @ inv
        positions = (frac - np.floor(frac)) @ cell_mat

    masses = np.array([12.0, 1.0, 16.0, 14.0, 12.0, 1.0], dtype=np.float64)
    group_a = [0, 1, 2]
    group_b = [3, 4, 5]
    cv = COMDistanceCV(group_a, group_b, masses)
    bias = HarmonicCVBiasPotential(
        cv,
        center=2.6,
        spring_constant=25.0,
        flat_bottom_radius=flat_bottom_radius,
    )

    def ref_com_energy(p: np.ndarray, cmat: np.ndarray | None = cell_mat) -> float:
        com_a = _group_com_fp64(p, group_a, masses, cmat)
        com_b = _group_com_fp64(p, group_b, masses, cmat)
        dr = _minimum_image_fp64(com_b - com_a, cmat)
        d = np.sqrt(np.dot(dr, dr) + 1e-24)
        excess = max(0.0, abs(d - 2.6) - flat_bottom_radius)
        return float(0.5 * 25.0 * excess * excess)

    pos_mx = mx.array(positions.astype(np.float32))
    e, f = bias.energy_forces(pos_mx, cell=cell)
    e_vir, f_vir, w = bias.energy_forces_virial(pos_mx, cell=cell)
    grad_f = -mx.grad(lambda x: bias.potential_energy(x, cell=cell))(pos_mx)

    assert float(e) == pytest.approx(ref_com_energy(positions), abs=1e-4)
    assert float(e_vir) == pytest.approx(float(e), abs=1e-6)
    np.testing.assert_allclose(np.asarray(f), _fd_forces(ref_com_energy, positions), atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_vir), np.asarray(f), atol=1e-6)
    np.testing.assert_allclose(np.asarray(grad_f), np.asarray(f), atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(w),
        _fd_virial_fp64(ref_com_energy, positions, cell_mat),
        atol=1e-3,
    )
    np.testing.assert_allclose(np.sum(np.asarray(f), axis=0), 0.0, atol=1e-5)

    # Shifting one molecule by a lattice vector leaves COMDistanceCV invariant.
    if cell_mat is not None:
        shifted = positions.copy()
        shifted[group_a] += cell_mat[0]
        shifted[group_b] -= cell_mat[2]
        d_orig = float(np.asarray(cv.evaluate(pos_mx, cell=cell))[0])
        d_shift = float(np.asarray(cv.evaluate(mx.array(shifted.astype(np.float32)), cell=cell))[0])
        assert d_shift == pytest.approx(d_orig, abs=1e-5)

        traj = np.stack([positions, shifted], axis=0).astype(np.float32)
        traj_vals = cv.evaluate_trajectory(traj, cell=cell)
        assert traj_vals.shape == (2, 1)
        assert traj_vals.dtype == np.float64
        np.testing.assert_allclose(traj_vals[:, 0], [d_orig, d_orig], atol=1e-5)


def test_safe_norm_zero_distance_is_finite_and_nan_free():
    coincident = mx.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=mx.float32)
    for cv in (
        DistanceCV([(0, 1)]),
        COMDistanceCV([0], [1], [12.0, 16.0]),
    ):
        bias = HarmonicCVBiasPotential(cv, center=1.5, spring_constant=20.0)
        e, f, w = bias.energy_forces_virial(coincident)
        grad_f = -mx.grad(lambda x, term=bias: term.potential_energy(x))(coincident)
        assert np.isfinite(float(e))
        assert np.all(np.isfinite(np.asarray(f)))
        assert np.all(np.isfinite(np.asarray(w)))
        assert np.all(np.isfinite(np.asarray(grad_f)))
        np.testing.assert_array_equal(np.asarray(f), 0.0)


def test_harmonic_cv_bias_periodic_dihedral_parity_and_virial():
    cv = DihedralCV([0, 1, 2, 3])
    positions = np.array(
        [
            [0.0, 1.4, 0.0],
            [0.2, 0.1, 0.3],
            [1.6, 0.2, 0.1],
            [1.8, -1.1, 0.4],
        ],
        dtype=np.float64,
    )
    pos_mx = mx.array(positions.astype(np.float32))
    cell_mat = _triclinic_cell_matrix()
    cell = Cell(cell_mat)

    # Zero flat-bottom matches PeriodicTorsionBiasPotential(form="harmonic").
    hb = HarmonicCVBiasPotential(cv, center=2.7, spring_constant=30.0, flat_bottom_radius=0.0)
    ptb = PeriodicTorsionBiasPotential(
        cv=cv, centers=[2.7], force_constants=[30.0], form="harmonic"
    )
    e_h, f_h = hb.energy_forces(pos_mx, cell=cell)
    e_p, f_p = ptb.energy_forces(pos_mx, cell=cell)
    assert float(e_h) == pytest.approx(float(e_p), abs=1e-4)
    np.testing.assert_allclose(np.asarray(f_h), np.asarray(f_p), atol=1e-4)

    # Flat-bottom periodic restraint matches FD forces and full (3, 3) triclinic virial.
    fb = HarmonicCVBiasPotential(cv, center=2.7, spring_constant=30.0, flat_bottom_radius=0.2)
    e_fb, f_fb, w_fb = fb.energy_forces_virial(pos_mx, cell=cell)

    def ref_fb_energy(p: np.ndarray, cmat: np.ndarray | None = cell_mat) -> float:
        b1 = _minimum_image_fp64(p[1] - p[0], cmat)
        b2 = _minimum_image_fp64(p[2] - p[1], cmat)
        b3 = _minimum_image_fp64(p[3] - p[2], cmat)
        n1 = np.cross(b1, b2)
        n2 = np.cross(b2, b3)
        b2_hat = b2 / np.linalg.norm(b2)
        theta = float(np.arctan2(np.dot(np.cross(n1, n2), b2_hat), np.dot(n1, n2)))
        delta = float(wrap_periodic_angle(theta - 2.7))
        excess = max(0.0, abs(delta) - 0.2)
        return float(0.5 * 30.0 * excess * excess)

    assert float(e_fb) == pytest.approx(ref_fb_energy(positions), abs=1e-4)
    np.testing.assert_allclose(np.asarray(f_fb), _fd_forces(ref_fb_energy, positions), atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(w_fb),
        _fd_virial_fp64(ref_fb_energy, positions, cell_mat),
        atol=1e-3,
    )

    # analytic_virial_tensor returns zero for intramolecular and non-zero for intermolecular.
    ortho_cell = Cell.cubic(12.0)
    dist_bias = HarmonicCVBiasPotential(DistanceCV([(0, 1)]), center=1.0, spring_constant=20.0)
    v_intra = dist_bias.analytic_virial_tensor(
        pos_mx, cell=ortho_cell, molecule_ids=[0, 0, 0, 0]
    )
    v_inter = dist_bias.analytic_virial_tensor(
        pos_mx, cell=ortho_cell, molecule_ids=[0, 1, 1, 1]
    )
    np.testing.assert_allclose(np.asarray(v_intra), 0.0, atol=1e-6)
    assert np.linalg.norm(np.asarray(v_inter)) > 1.0


def test_steered_com_relative_reference_validation_forces_and_momentum():
    masses = np.array([12.0, 1.0, 16.0, 14.0, 12.0, 1.0], dtype=np.float64)
    bias = SteeredCOMBiasPotential(
        ligand_indices=[3, 4, 5],
        reference_indices=[0, 1, 2],
        direction=[2.0, 1.0, -1.0],
        target=1.2,
        k=35.0,
        masses=masses,
    )
    assert bias.uses_neighbor_list is False
    assert bias._neighbor_tile_diagnostic_policy == "ignore"
    assert bias.supports_compile is True

    # Validation checks on invalid inputs.
    for bad_kwargs in (
        {"ligand_indices": [0, 1], "reference_indices": []},
        {"ligand_indices": [0, 1], "reference_indices": [1, 2]},
        {"ligand_indices": [0, 1], "reference_indices": [2, 2]},
        {"ligand_indices": [0, 1], "reference_indices": [True, 2]},
        {"ligand_indices": [0, 1], "reference_indices": [-1, 2]},
        {"ligand_indices": [0, 1], "reference_indices": [2, 3], "masses": [1.0, 1.0, 0.0, 1.0]},
        {"ligand_indices": [0, 1], "reference_indices": [2, 3], "k": -1.0},
        {"ligand_indices": [0, 1], "reference_indices": [2, 3], "k": True},
        {"ligand_indices": [0, 1], "reference_indices": [2, 3], "target": np.nan},
        {"ligand_indices": [0, 1], "reference_indices": [2, 3], "direction": [0.0, 0.0, 0.0]},
    ):
        params = {
            "ligand_indices": [0, 1],
            "direction": [1.0, 0.0, 0.0],
            "target": 1.0,
            "k": 10.0,
            "masses": masses,
        }
        params.update(bad_kwargs)
        with pytest.raises(ValueError):
            SteeredCOMBiasPotential(**params)

    # Periodic boundary straddling for BOTH ligand and reference groups.
    for cell_mat in (None, np.diag([12.0, 12.0, 12.0]), _triclinic_cell_matrix()):
        cell = None if cell_mat is None else Cell(cell_mat)
        positions = np.array(
            [
                [0.2, 2.0, 2.0],
                [-0.4, 2.5, 2.1],
                [0.5, 1.6, 2.4],
                [3.0, 0.1, 3.2],
                [3.5, -0.5, 3.0],
                [2.7, 0.4, 3.7],
            ],
            dtype=np.float64,
        )
        if cell_mat is not None:
            frac = positions @ np.linalg.inv(cell_mat)
            positions = (frac - np.floor(frac)) @ cell_mat

        u_hat = np.array([2.0, 1.0, -1.0], dtype=np.float64)
        u_hat /= np.linalg.norm(u_hat)

        def ref_steered_energy(
            p: np.ndarray,
            cmat: np.ndarray | None = cell_mat,
            axis: np.ndarray = u_hat,
        ) -> float:
            com_ref = _group_com_fp64(p, [0, 1, 2], masses, cmat)
            com_lig = _group_com_fp64(p, [3, 4, 5], masses, cmat)
            delta = _minimum_image_fp64(com_lig - com_ref, cmat)
            proj = float(np.dot(delta, axis))
            return float(0.5 * 35.0 * (proj - 1.2) ** 2)

        pos_mx = mx.array(positions.astype(np.float32))
        e, f = bias.energy_forces(pos_mx, cell=cell)
        f_np = np.asarray(f, dtype=np.float64)
        assert float(e) == pytest.approx(ref_steered_energy(positions), abs=1e-4)
        np.testing.assert_allclose(f_np, _fd_forces(ref_steered_energy, positions), atol=1e-4)
        # Strict momentum conservation: net force across ligand + reference == 0.
        np.testing.assert_allclose(np.sum(f_np, axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(
            np.sum(f_np[[3, 4, 5]], axis=0),
            -np.sum(f_np[[0, 1, 2]], axis=0),
            atol=1e-5,
        )

    # End-to-end simulate_steered_nvt with reference_indices conserves total COM momentum.
    init_pos = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    init_vel = np.zeros_like(init_pos)
    m4 = np.array([12.0, 12.0, 6.0, 6.0], dtype=np.float32)

    class _ZeroForce:
        name = "zero"

        def energy_forces(self, pos, cell=None, pairs=None):
            del cell, pairs
            return mx.sum(pos[:, 0] * 0.0), mx.zeros_like(pos)

    out = simulate_steered_nvt(
        init_pos,
        init_vel,
        masses=m4,
        ligand_indices=[2, 3],
        reference_indices=[0, 1],
        direction=[1.0, 0.0, 0.0],
        target_start=3.0,
        target_velocity=2.0,
        k=40.0,
        force_terms=[_ZeroForce()],
        config=SimulationConfig(dt=0.001, steps=20, sample_interval=5, diagnostic_interval=5),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=11),
    )
    cv_series = np.asarray(out.sampled_cv, dtype=np.float64)
    assert cv_series[-1] > cv_series[0]
    total_momentum = np.sum(
        np.asarray(out.final_state.velocities, dtype=np.float64) * m4[:, None],
        axis=0,
    )
    np.testing.assert_allclose(total_momentum, 0.0, atol=1e-5)


def test_prepared_force_pipeline_retains_structured_owned_interaction32():
    # Build a small 27-molecule explicit-water PME box and combine with 1D biases.
    cell = Cell.cubic(12.0)
    rng = np.random.default_rng(7)
    coords = []
    charges = []
    sigma = []
    epsilon = []
    masses = []
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                ox = 1.5 + 3.8 * ix + 0.1 * rng.normal()
                oy = 1.5 + 3.8 * iy + 0.1 * rng.normal()
                oz = 1.5 + 3.8 * iz + 0.1 * rng.normal()
                coords.extend(
                    [
                        [ox, oy, oz],
                        [ox + 0.957, oy, oz],
                        [ox - 0.24, oy + 0.927, oz],
                    ]
                )
                charges.extend([-0.834, 0.417, 0.417])
                sigma.extend([3.15, 0.4, 0.4])
                epsilon.extend([0.636, 0.0, 0.0])
                masses.extend([15.9994, 1.008, 1.008])

    positions = mx.array(np.asarray(coords, dtype=np.float32))
    nb_term = NonbondedPotential(
        sigma=sigma,
        epsilon=epsilon,
        charges=charges,
        cutoff=4.5,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=4.5),
    ).bind_pme_plan(cell)
    manager = NeighborListManager(cell, cutoff=4.5, skin=0.6, backend="mlx_cell_tiles")
    nlist = manager.update(positions)
    structured = nlist.force_candidates(prefer_tiles=True)
    assert isinstance(structured, NeighborTiles)

    com_bias = HarmonicCVBiasPotential(
        COMDistanceCV([0, 1, 2], [3, 4, 5], masses),
        center=3.8,
        spring_constant=15.0,
    )
    steer_bias = SteeredCOMBiasPotential(
        ligand_indices=[3, 4, 5],
        reference_indices=[0, 1, 2],
        direction=[1.0, 0.0, 0.0],
        target=3.8,
        k=15.0,
        masses=masses,
    )

    class _OpaqueTerm:
        def energy_forces(self, pos, cell=None, pairs=None):
            del cell, pairs
            return mx.sum(pos[:, 0] * 0.0), mx.zeros_like(pos)

    assert getattr(nb_term, "_neighbor_tile_diagnostic_policy", None) == "consume"

    # Spy on NonbondedPotential._prepare_tile_force_binding to observe the first
    # pair_interactions argument passed by _PreparedForcePipeline.bind:
    # None proves structured_owned == True, while a pair array proves structured_owned == False.
    orig_prepare_tile = nb_term._prepare_tile_force_binding
    observed_pairs_arg: list[object] = []

    def spy_prepare_tile(cell_arg, pair_arg, tiles_arg):
        observed_pairs_arg.append(pair_arg)
        return orig_prepare_tile(cell_arg, pair_arg, tiles_arg)

    object.__setattr__(nb_term, "_prepare_tile_force_binding", spy_prepare_tile)

    # Control: an opaque term without tile policy breaks structured_owned immediately.
    observed_pairs_arg.clear()
    control_bound = _PreparedForcePipeline.prepare((nb_term, _OpaqueTerm()), cell=cell).bind(nlist)
    assert control_bound.interactions is not None
    assert observed_pairs_arg[0] is not None

    # Both HarmonicCVBiasPotential and SteeredCOMBiasPotential preserve structured_owned == True
    # and keep split-force evaluation active with explicit-water PME.
    for bias in (com_bias, steer_bias):
        observed_pairs_arg.clear()
        pipeline = _PreparedForcePipeline.prepare((nb_term, bias), cell=cell)
        bound = pipeline.bind(nlist)
        assert observed_pairs_arg[0] is None
        assert bound.has_split_forces is True
        total_forces = bound.forces(positions)
        indep_forces, dep_forces = bound.split_forces(positions)
        mx.eval(total_forces, indep_forces, dep_forces)
        assert np.all(np.isfinite(np.asarray(total_forces)))
        np.testing.assert_allclose(
            np.asarray(indep_forces + dep_forces),
            np.asarray(total_forces),
            rtol=1e-5,
            atol=1e-4,
        )

    # Also verify the exact mlx_interaction32 (_DeviceFusedHalfSchedule32) ownership branch.
    class _StubSchedule(_DeviceFusedHalfSchedule32):
        def __init__(self) -> None:
            object.__setattr__(self, "generation", None)

    class _StubInteraction32List:
        def __init__(self, schedule: _StubSchedule) -> None:
            self._schedule = schedule
            self.diagnostic_accessed = False

        def force_candidates(self, *, prefer_tiles: bool = True):
            return self._schedule if prefer_tiles else None

        @property
        def diagnostic_pairs(self):
            self.diagnostic_accessed = True
            return mx.zeros((0, 2), dtype=mx.int32)

    class _RecordingPME:
        _neighbor_tile_diagnostic_policy = "consume"

        def __init__(self) -> None:
            self.received_schedule = None

        def _prepare_interaction32_force_binding(self, _cell, pair_interactions, schedule):
            assert pair_interactions is None
            self.received_schedule = schedule
            return ("interaction32_binding", schedule)

    stub_schedule = _StubSchedule()
    for bias in (com_bias, steer_bias):
        stub_nlist = _StubInteraction32List(stub_schedule)
        rec = _RecordingPME()
        bound_i32 = _PreparedForcePipeline.prepare((rec, bias), cell=cell).bind(stub_nlist)
        assert bound_i32.interactions is None
        assert not stub_nlist.diagnostic_accessed
        assert rec.received_schedule is stub_schedule

    # Control on mlx_interaction32: opaque term breaks structured_owned and reads diagnostic_pairs.
    stub_ctrl = _StubInteraction32List(stub_schedule)
    rec_ctrl = _RecordingPME()
    bound_ctrl = _PreparedForcePipeline.prepare((rec_ctrl, _OpaqueTerm()), cell=cell).bind(
        stub_ctrl
    )
    assert stub_ctrl.diagnostic_accessed
    assert bound_ctrl.interactions is not None
    assert rec_ctrl.received_schedule is None


def test_run_umbrella_window_with_1d_harmonic_cv_bias():
    positions = mx.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.1, 0.0], [4.5, -0.1, 0.2]],
        dtype=mx.float32,
    )
    velocities = mx.zeros_like(positions)
    masses = mx.array([12.0, 14.0, 16.0, 12.0], dtype=mx.float32)
    bonds = HarmonicBondPotential([[0, 1], [1, 2], [2, 3]], k=400.0, length=1.5)
    config = SimulationConfig(
        dt=0.001,
        steps=10,
        sample_interval=2,
        diagnostic_interval=5,
        compile_force_evaluator=True,
        kinetic_energy_scale=DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        force_to_acceleration_scale=1.0 / DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    for cv, center in (
        (DistanceCV([(0, 3)]), 4.4),
        (DistanceCombinationCV([(0, 1), (2, 3)], [1.0, -1.0]), 0.0),
        (COMDistanceCV([0, 1], [2, 3], np.asarray(masses)), 3.0),
    ):
        restraint = HarmonicCVBiasPotential(
            cv,
            center=center,
            spring_constant=20.0,
            flat_bottom_radius=0.05,
        )
        out = run_umbrella_window(
            positions,
            velocities,
            base_force_terms=(bonds,),
            restraint=restraint,
            masses=masses,
            config=config,
            thermostat=LangevinThermostat(temperature=300.0, friction=1.0, seed=5),
        )
        assert out.cv_trajectory.shape == (6, 1)
        assert out.bias_energy.shape == (6,)
        assert np.all(np.isfinite(out.cv_trajectory))
        assert np.all(np.isfinite(out.bias_energy))
        np.testing.assert_allclose(
            out.bias_energy,
            restraint.bias_energy_from_cv(out.cv_trajectory),
            atol=1e-12,
        )

    with pytest.raises(TypeError):
        run_umbrella_window(
            positions,
            velocities,
            base_force_terms=(bonds,),
            restraint=bonds,
            masses=masses,
            config=config,
        )


def test_1d_asymmetric_double_well_umbrella_pmf_matches_exact_quadrature():
    kbt = 2.494339
    x_grid = np.linspace(-2.2, 2.2, 8000)
    u0_grid = kbt * (3.0 * (x_grid**2 - 1.0) ** 2 + 0.6 * x_grid)

    centers = np.linspace(-1.6, 1.6, 11)
    k_bias = 12.0 * kbt
    cv_dummy = DistanceCV([(0, 1)])
    restraints = [
        HarmonicCVBiasPotential(cv_dummy, center=float(c), spring_constant=k_bias)
        for c in centers
    ]

    n_per = 4000
    n_k = np.full(len(centers), n_per, dtype=np.int64)
    samples = []
    for r_bias in restraints:
        u_tot = (u0_grid + r_bias.bias_energy_from_cv(x_grid)) / kbt
        p = np.exp(-u_tot - logsumexp(-u_tot))
        cdf = np.cumsum(p)
        quantiles = (np.arange(n_per) + 0.5) / n_per
        idx = np.clip(np.searchsorted(cdf, quantiles), 0, x_grid.size - 1)
        samples.append(x_grid[idx])
    all_x = np.concatenate(samples)

    u_kn = evaluate_umbrella_bias_matrix(all_x, restraints, kbt)
    mbar = solve_mbar(u_kn, n_k, tol=1e-13)
    assert mbar.converged

    pmf = pmf_1d_from_mbar(
        all_x,
        mbar,
        u_kn,
        n_k,
        bins=44,
        range_bounds=(-1.5, 1.5),
        periodic=False,
        kbt=kbt,
    )
    assert isinstance(pmf, PMF1DResult)
    assert pmf.edges.shape == (45,)
    assert pmf.centers.shape == (44,)
    assert pmf.free_energy[pmf.ref_bin] == 0.0
    assert pmf.uncertainty[pmf.ref_bin] == 0.0
    assert pmf.window_histograms is not None
    assert pmf.window_histograms.shape == (11, 44)
    assert pmf.free_energy_covariance is not None
    assert pmf.free_energy_covariance.shape == (44, 44)

    # Read-only array guarantee.
    for arr in (
        pmf.edges,
        pmf.centers,
        pmf.free_energy,
        pmf.uncertainty,
        pmf.counts,
        pmf.neff,
        pmf.window_histograms,
        pmf.free_energy_covariance,
    ):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 0

    # Exact bin-averaged quadrature PMF.
    exact_pmf = np.full(44, np.nan, dtype=np.float64)
    for b_idx in range(44):
        lo, hi = pmf.edges[b_idx], pmf.edges[b_idx + 1]
        in_bin = (x_grid >= lo) & (x_grid < hi)
        exact_pmf[b_idx] = -kbt * float(logsumexp(-u0_grid[in_bin] / kbt))
    exact_pmf -= exact_pmf[pmf.ref_bin]

    occ = pmf.counts >= 20
    assert np.all(occ)
    max_err_kbt = float(np.max(np.abs(pmf.free_energy[occ] - exact_pmf[occ])) / kbt)
    assert max_err_kbt <= 0.05

    # (N, 1) input produces identical PMF.
    pmf_col = pmf_1d_from_mbar(
        all_x[:, None],
        mbar,
        u_kn,
        n_k,
        bins=44,
        range_bounds=(-1.5, 1.5),
        periodic=False,
        kbt=kbt,
    )
    np.testing.assert_allclose(pmf_col.free_energy, pmf.free_energy, atol=1e-14, equal_nan=True)
    np.testing.assert_allclose(pmf_col.uncertainty, pmf.uncertainty, atol=1e-14, equal_nan=True)


def test_pmf_1d_woodbury_matches_dense_pinv_and_explicit_periodicity():
    rng = np.random.default_rng(101)
    n_k = np.array([40, 45, 50], dtype=np.int64)
    centers = np.array([-1.5, 0.0, 1.5])
    xs = np.concatenate(
        [rng.normal(c, 0.9, size=int(n)) for c, n in zip(centers, n_k, strict=True)]
    )
    u_kn = 0.5 * 1.5 * (xs[None, :] - centers[:, None]) ** 2
    mbar = solve_mbar(u_kn, n_k, tol=1e-13)
    pmf = pmf_1d_from_mbar(
        xs,
        mbar,
        u_kn,
        n_k,
        bins=6,
        range_bounds=(-3.0, 3.0),
        periodic=False,
        kbt=2.0,
    )

    _, w_s = _weights_from_free_energies(mbar.free_energies, u_kn, n_k)
    a_dense = np.eye(xs.size) - w_s @ np.diag(n_k.astype(np.float64)) @ w_s.T
    a_pinv = np.linalg.pinv(a_dense, rcond=1e-12)
    b_idx = np.floor((xs - (-3.0)) / 1.0).astype(int)
    b_idx = np.where((xs >= -3.0) & (xs <= 3.0), np.minimum(b_idx, 5), -1)
    w_ref = np.where(b_idx == pmf.ref_bin, np.exp(mbar.log_weights), 0.0)
    w_ref /= w_ref.sum()
    assert pmf.free_energy_covariance is not None
    cov = pmf.free_energy_covariance
    diffs: dict[int, np.ndarray] = {}
    for m in range(6):
        if pmf.counts[m] == 0:
            assert np.isnan(pmf.free_energy[m])
            assert np.isnan(pmf.uncertainty[m])
            assert np.all(np.isnan(cov[m, :]))
            assert np.all(np.isnan(cov[:, m]))
            continue
        w_m = np.where(b_idx == m, np.exp(mbar.log_weights), 0.0)
        w_m /= w_m.sum()
        diff = w_m - w_ref
        diffs[m] = diff
        expected_se = 2.0 * np.sqrt(max(float(diff @ a_pinv @ diff), 0.0))
        assert pmf.uncertainty[m] == pytest.approx(expected_se, abs=1e-11)
        assert cov[m, m] == pytest.approx(pmf.uncertainty[m] ** 2, abs=1e-13)
        if m == pmf.ref_bin:
            assert cov[pmf.ref_bin, m] == 0.0
    for m1, d1 in diffs.items():
        for m2, d2 in diffs.items():
            expected_cov = 4.0 * float(d1 @ a_pinv @ d2)
            assert cov[m1, m2] == pytest.approx(expected_cov, abs=1e-11)
            if m1 == pmf.ref_bin or m2 == pmf.ref_bin:
                assert cov[m1, m2] == 0.0

    # Explicit periodic=False on a 2*pi-wide range does NOT wrap out-of-range samples.
    out_of_range_xs = np.concatenate([xs, np.array([10.0])])
    u_ext = np.hstack([u_kn, u_kn[:, -1:]])
    n_ext = np.array([40, 45, 51], dtype=np.int64)
    mbar_ext = solve_mbar(u_ext, n_ext, tol=1e-13)
    pmf_nonper = pmf_1d_from_mbar(
        out_of_range_xs,
        mbar_ext,
        u_ext,
        n_ext,
        bins=8,
        range_bounds=(-np.pi, np.pi),
        periodic=False,
        kbt=1.0,
    )
    pmf_per = pmf_1d_from_mbar(
        out_of_range_xs,
        mbar_ext,
        u_ext,
        n_ext,
        bins=8,
        range_bounds=(-np.pi, np.pi),
        periodic=True,
        kbt=1.0,
    )
    assert int(np.sum(pmf_nonper.counts)) < out_of_range_xs.size
    assert int(np.sum(pmf_per.counts)) == out_of_range_xs.size

    # Validation error checks for pmf_1d_from_mbar.
    with pytest.raises(TypeError):
        pmf_1d_from_mbar(xs, "not_mbar", u_kn, n_k, range_bounds=(-3.0, 3.0), kbt=1.0)
    for bad_kwargs in (
        {"bins": 0},
        {"bins": True},
        {"range_bounds": (3.0, -3.0)},
        {"range_bounds": (0.0, np.inf)},
        {"periodic": 1},
        {"kbt": 0.0},
        {"kbt": True},
        {"statistical_inefficiencies": 0.5},
        {"statistical_inefficiencies": True},
    ):
        kw = {"bins": 6, "range_bounds": (-3.0, 3.0), "periodic": False, "kbt": 1.0}
        kw.update(bad_kwargs)
        with pytest.raises(ValueError):
            pmf_1d_from_mbar(xs, mbar, u_kn, n_k, **kw)
    with pytest.raises(ValueError):
        pmf_1d_from_mbar(
            np.column_stack([xs, xs]),
            mbar,
            u_kn,
            n_k,
            range_bounds=(-3.0, 3.0),
            kbt=1.0,
        )


def test_statistical_inefficiency_and_gk_scaled_solve_mbar_calibration():
    rng = np.random.default_rng(2026)

    # Validation errors on statistical_inefficiency.
    for bad in ([], np.zeros((3, 2)), [True, False, True, False], [1.0, np.nan], [1.0, np.inf]):
        with pytest.raises(ValueError):
            statistical_inefficiency(bad)

    assert statistical_inefficiency(np.array([1.0, 2.0, 3.0])) == 1.0
    assert statistical_inefficiency(np.full(50, 3.14)) == 1.0
    white = rng.normal(size=5000)
    assert 1.0 <= statistical_inefficiency(white) < 1.35

    # AR(1) exact theoretical g = (1 + phi) / (1 - phi).
    phi = 0.7
    expected_g = (1.0 + phi) / (1.0 - phi)
    n_ar = 12000
    ar = np.empty(n_ar, dtype=np.float64)
    eps = rng.normal(scale=np.sqrt(1.0 - phi * phi), size=n_ar)
    ar[0] = rng.normal()
    for t in range(1, n_ar):
        ar[t] = phi * ar[t - 1] + eps[t]
    g_est = statistical_inefficiency(ar)
    assert g_est == pytest.approx(expected_g, rel=0.25)

    # Exact variance scaling properties of solve_mbar(..., statistical_inefficiencies=...).
    centers = np.array([-1.0, 0.0, 1.0])
    ks = np.array([2.0, 2.0, 2.0])
    n_k = np.array([120, 120, 120], dtype=np.int64)
    xs = np.concatenate(
        [
            rng.normal(loc=c, scale=1.0 / np.sqrt(k), size=int(n))
            for c, k, n in zip(centers, ks, n_k, strict=True)
        ]
    )
    u_kn = 0.5 * ks[:, None] * (xs[None, :] - centers[:, None]) ** 2
    res_none = solve_mbar(u_kn, n_k)
    res_one = solve_mbar(u_kn, n_k, statistical_inefficiencies=1.0)
    res_ones = solve_mbar(u_kn, n_k, statistical_inefficiencies=np.ones(3))
    res_four = solve_mbar(u_kn, n_k, statistical_inefficiencies=4.0)
    res_het = solve_mbar(u_kn, n_k, statistical_inefficiencies=np.array([1.0, 4.0, 9.0]))

    np.testing.assert_allclose(res_one.covariance, res_none.covariance, atol=1e-13)
    np.testing.assert_allclose(res_ones.covariance, res_none.covariance, atol=1e-13)
    np.testing.assert_allclose(res_four.covariance, 4.0 * res_none.covariance, atol=1e-13)
    np.testing.assert_allclose(res_het.covariance, res_het.covariance.T, atol=1e-13)
    assert np.all(np.linalg.eigvalsh(res_het.covariance) >= -1e-14)
    assert np.all(np.diag(res_het.covariance)[1:] > np.diag(res_none.covariance)[1:])
    assert np.all(np.diag(res_het.covariance)[1:] < 9.0 * np.diag(res_none.covariance)[1:])

    for bad_g in (0.5, True, np.nan, np.inf, [1.0, 2.0], [1.0, True, 2.0]):
        with pytest.raises(ValueError):
            solve_mbar(u_kn, n_k, statistical_inefficiencies=bad_g)

    # Monte Carlo 95% CI coverage on heterogeneous correlated AR(1) windows.
    phis = (0.0, 0.55, 0.78)
    n_k_mc = np.array([300, 300, 300], dtype=np.int64)
    n_rep = 180
    covered_naive = np.zeros((n_rep, 2), dtype=bool)
    covered_gk = np.zeros((n_rep, 2), dtype=bool)

    for rep in range(n_rep):
        win_samples = []
        g_vals = np.empty(3, dtype=np.float64)
        for idx, (c, k, ph, n_win) in enumerate(zip(centers, ks, phis, n_k_mc, strict=True)):
            std = 1.0 / np.sqrt(k)
            series = np.empty(int(n_win), dtype=np.float64)
            series[0] = rng.normal(scale=std)
            innov = rng.normal(scale=std * np.sqrt(1.0 - ph * ph), size=int(n_win))
            for t in range(1, int(n_win)):
                series[t] = ph * series[t - 1] + innov[t]
            series += c
            win_samples.append(series)
            g_vals[idx] = statistical_inefficiency(series)
        xs_rep = np.concatenate(win_samples)
        u_rep = 0.5 * ks[:, None] * (xs_rep[None, :] - centers[:, None]) ** 2
        m_naive = solve_mbar(u_rep, n_k_mc)
        m_gk = solve_mbar(u_rep, n_k_mc, statistical_inefficiencies=g_vals)
        se_naive = np.sqrt(np.diag(m_naive.covariance)[1:])
        se_gk = np.sqrt(np.diag(m_gk.covariance)[1:])
        covered_naive[rep] = np.abs(m_naive.free_energies[1:]) <= 1.96 * se_naive
        covered_gk[rep] = np.abs(m_gk.free_energies[1:]) <= 1.96 * se_gk

    cov_naive = np.mean(covered_naive, axis=0)
    cov_gk = np.mean(covered_gk, axis=0)
    assert cov_naive[1] < 0.85
    assert np.all((cov_gk >= 0.88) & (cov_gk <= 0.99))


def test_binding_free_energy_from_1d_pmf_radial_and_cylindrical_exact():
    kbt = 2.494339
    v0 = 1660.539067
    k_trap = 15.0
    depth = 25.0

    # 3D isotropic harmonic spherical trap: U(r) = 0.5*k*r^2 - D inside [0, 5], U(r) = 0 in [6, 10].
    edges = np.linspace(0.0, 10.0, 201, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    u_r = np.where(centers < 5.0, 0.5 * k_trap * centers**2 - depth, 0.0)
    # Raw 1D radial histogram PMF F(r) = U(r) - 2*kBT*ln(r) + const.
    f_r = u_r - 2.0 * kbt * np.log(centers)
    ref_bin = int(np.argmin(f_r))
    f_r = f_r - f_r[ref_bin]
    unc = np.full_like(f_r, 0.08)
    unc[ref_bin] = 0.0

    pmf_rad = PMF1DResult(
        edges=edges,
        centers=centers,
        free_energy=f_r,
        uncertainty=unc,
        counts=np.full(200, 100, dtype=np.int64),
        neff=np.full(200, 50.0, dtype=np.float64),
        ref_bin=ref_bin,
        kbt=kbt,
    )
    dg_rad, se_rad = binding_free_energy_from_1d_pmf(
        pmf_rad,
        bound_range=(0.0, 5.0),
        unbound_range=(6.0, 10.0),
        geometry="radial",
        standard_volume_angstrom3=v0,
    )
    k_exact_rad = np.exp(depth / kbt) * (2.0 * np.pi * kbt / k_trap) ** 1.5
    dg_exact_rad = -kbt * np.log(k_exact_rad / v0)
    assert dg_rad == pytest.approx(dg_exact_rad, abs=1e-5)
    assert se_rad > 0.0

    # Verify delta-method SE against exact FD derivative wrt bin free energies.
    eps = 1e-6
    var_fd = 0.0
    for m in range(centers.size):
        if unc[m] == 0.0:
            continue
        f_plus = f_r.copy()
        f_minus = f_r.copy()
        f_plus[m] += eps
        f_minus[m] -= eps
        dg_p, _ = binding_free_energy_from_1d_pmf(
            PMF1DResult(
                edges=edges,
                centers=centers,
                free_energy=f_plus,
                uncertainty=unc,
                counts=pmf_rad.counts,
                neff=pmf_rad.neff,
                ref_bin=ref_bin,
                kbt=kbt,
            ),
            bound_range=(0.0, 5.0),
            unbound_range=(6.0, 10.0),
            geometry="radial",
            standard_volume_angstrom3=v0,
        )
        dg_m, _ = binding_free_energy_from_1d_pmf(
            PMF1DResult(
                edges=edges,
                centers=centers,
                free_energy=f_minus,
                uncertainty=unc,
                counts=pmf_rad.counts,
                neff=pmf_rad.neff,
                ref_bin=ref_bin,
                kbt=kbt,
            ),
            bound_range=(0.0, 5.0),
            unbound_range=(6.0, 10.0),
            geometry="radial",
            standard_volume_angstrom3=v0,
        )
        deriv = (dg_p - dg_m) / (2.0 * eps)
        var_fd += (deriv * unc[m]) ** 2
    assert se_rad == pytest.approx(np.sqrt(var_fd), abs=1e-9)

    # Zero-depth radial trap where global ref_bin falls inside unbound_range.
    u_zero = np.where(centers < 5.0, 0.5 * k_trap * centers**2, 0.0)
    f_zero = u_zero - 2.0 * kbt * np.log(centers)
    ref_zero = int(np.argmin(f_zero))
    assert centers[ref_zero] > 6.0
    f_zero -= f_zero[ref_zero]
    unc_zero = np.full_like(f_zero, 0.05)
    unc_zero[ref_zero] = 0.0
    pmf_zero = PMF1DResult(
        edges=edges,
        centers=centers,
        free_energy=f_zero,
        uncertainty=unc_zero,
        counts=pmf_rad.counts,
        neff=pmf_rad.neff,
        ref_bin=ref_zero,
        kbt=kbt,
    )
    dg_z, se_z = binding_free_energy_from_1d_pmf(
        pmf_zero,
        bound_range=(0.0, 5.0),
        unbound_range=(6.0, 10.0),
        geometry="radial",
        standard_volume_angstrom3=v0,
    )
    dg_exact_z = -kbt * np.log(((2.0 * np.pi * kbt / k_trap) ** 1.5) / v0)
    assert dg_z == pytest.approx(dg_exact_z, abs=1e-5)
    assert np.isfinite(se_z) and se_z > 0.0

    # Cylindrical geometry exact analytic recovery.
    area = 12.5
    u_cyl = np.where(centers < 5.0, 0.5 * k_trap * (centers - 2.5) ** 2 - depth, 0.0)
    ref_cyl = int(np.argmin(u_cyl))
    f_cyl = u_cyl - u_cyl[ref_cyl]
    pmf_cyl = PMF1DResult(
        edges=edges,
        centers=centers,
        free_energy=f_cyl,
        uncertainty=np.zeros_like(f_cyl),
        counts=pmf_rad.counts,
        neff=pmf_rad.neff,
        ref_bin=ref_cyl,
        kbt=kbt,
    )
    dg_cyl, se_cyl = binding_free_energy_from_1d_pmf(
        pmf_cyl,
        bound_range=(0.0, 5.0),
        unbound_range=(6.0, 10.0),
        geometry="cylindrical",
        cylinder_area_angstrom2=area,
        standard_volume_angstrom3=v0,
    )
    k_exact_cyl = area * np.exp(depth / kbt) * np.sqrt(2.0 * np.pi * kbt / k_trap)
    dg_exact_cyl = -kbt * np.log(k_exact_cyl / v0)
    assert dg_cyl == pytest.approx(dg_exact_cyl, abs=1e-5)
    assert se_cyl == 0.0

    # Validation checks for binding_free_energy_from_1d_pmf.
    with pytest.raises(TypeError):
        binding_free_energy_from_1d_pmf(
            "not_pmf", bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
        )
    with pytest.raises(ValueError):
        binding_free_energy_from_1d_pmf(
            pmf_rad, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0), geometry="spherical"
        )
    with pytest.raises(ValueError):
        binding_free_energy_from_1d_pmf(
            pmf_rad,
            bound_range=(0.0, 5.0),
            unbound_range=(6.0, 10.0),
            geometry="radial",
            cylinder_area_angstrom2=10.0,
        )
    with pytest.raises(ValueError):
        binding_free_energy_from_1d_pmf(
            pmf_cyl,
            bound_range=(0.0, 5.0),
            unbound_range=(6.0, 10.0),
            geometry="cylindrical",
        )
    with pytest.raises(ValueError):
        binding_free_energy_from_1d_pmf(
            pmf_rad, bound_range=(11.0, 12.0), unbound_range=(6.0, 10.0)
        )
    with pytest.raises(ValueError):
        binding_free_energy_from_1d_pmf(
            pmf_rad, bound_range=(0.0, 5.0), unbound_range=(11.0, 12.0)
        )
    neg_edges = np.linspace(-2.0, 8.0, 21)
    neg_pmf = PMF1DResult(
        edges=neg_edges,
        centers=0.5 * (neg_edges[:-1] + neg_edges[1:]),
        free_energy=np.zeros(20),
        uncertainty=np.zeros(20),
        counts=np.ones(20, dtype=np.int64),
        neff=np.ones(20),
        ref_bin=0,
        kbt=kbt,
    )
    with pytest.raises(ValueError):
        binding_free_energy_from_1d_pmf(
            neg_pmf, bound_range=(-1.5, 2.0), unbound_range=(5.0, 7.5), geometry="radial"
        )


@pytest.mark.reference
@pytest.mark.parametrize("flat_bottom_radius", [0.0, 0.25, 1.5])
@pytest.mark.parametrize("use_pbc", [False, True])
def test_distance_harmonic_and_flat_bottom_match_openmm_custom_bond_force(
    flat_bottom_radius, use_pbc
):
    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    box_ang = 15.0
    cell = Cell.cubic(box_ang) if use_pbc else None
    positions = np.array(
        [
            [0.5, 1.0, 1.2],
            [14.1, 2.1, 1.8] if use_pbc else [2.6, 2.1, 1.8],
            [4.0, 3.2, 2.5],
        ],
        dtype=np.float64,
    )
    center_ang = 1.4
    k_kj_ang2 = 42.0
    cv = DistanceCV([(0, 1), (1, 2)])
    bias = HarmonicCVBiasPotential(
        cv,
        center=[center_ang, 2.2],
        spring_constant=[k_kj_ang2, 25.0],
        flat_bottom_radius=flat_bottom_radius,
    )

    system = mm.System()
    for _ in range(3):
        system.addParticle(12.0)
    if use_pbc:
        box_nm = box_ang / 10.0
        system.setDefaultPeriodicBoxVectors(
            mm.Vec3(box_nm, 0.0, 0.0),
            mm.Vec3(0.0, box_nm, 0.0),
            mm.Vec3(0.0, 0.0, box_nm),
        )
    expr = (
        "0.5*k*(r - c)^2"
        if flat_bottom_radius == 0.0
        else "0.5*k*max(0, abs(r - c) - r0)^2"
    )
    force = mm.CustomBondForce(expr)
    force.addPerBondParameter("k")
    force.addPerBondParameter("c")
    if flat_bottom_radius > 0.0:
        force.addPerBondParameter("r0")
        force.addBond(0, 1, [k_kj_ang2 * 100.0, center_ang / 10.0, flat_bottom_radius / 10.0])
        force.addBond(1, 2, [25.0 * 100.0, 2.2 / 10.0, flat_bottom_radius / 10.0])
    else:
        force.addBond(0, 1, [k_kj_ang2 * 100.0, center_ang / 10.0])
        force.addBond(1, 2, [25.0 * 100.0, 2.2 / 10.0])
    force.setUsesPeriodicBoundaryConditions(use_pbc)
    system.addForce(force)

    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(positions * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True)
    e_omm = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_omm = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.angstrom)

    e_mlx, f_mlx = bias.energy_forces(mx.array(positions.astype(np.float32)), cell=cell)
    assert float(e_mlx) == pytest.approx(e_omm, abs=1e-4)
    np.testing.assert_allclose(np.asarray(f_mlx), f_omm, atol=1e-3)


@pytest.mark.reference
@pytest.mark.parametrize("flat_bottom_radius", [0.0, 0.3])
@pytest.mark.parametrize("use_pbc", [False, True])
def test_com_distance_and_steered_relative_match_openmm_custom_centroid_bond_force(
    flat_bottom_radius, use_pbc
):
    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    box_ang = 18.0
    cell = Cell.cubic(box_ang) if use_pbc else None
    masses = np.array([12.0, 1.0, 16.0, 14.0, 12.0, 1.0], dtype=np.float64)
    # Keep each group intact inside the box while group separation crosses PBC when use_pbc=True.
    positions = np.array(
        [
            [1.0, 2.0, 2.0],
            [1.8, 2.4, 2.2],
            [0.6, 1.5, 2.5],
            [16.2 if use_pbc else 4.2, 3.1, 3.4],
            [16.8 if use_pbc else 4.8, 2.6, 3.1],
            [15.9 if use_pbc else 3.9, 3.5, 3.9],
        ],
        dtype=np.float64,
    )
    group_a = [0, 1, 2]
    group_b = [3, 4, 5]
    center_ang = 2.8
    k_kj_ang2 = 30.0

    cv = COMDistanceCV(group_a, group_b, masses)
    bias = HarmonicCVBiasPotential(
        cv,
        center=center_ang,
        spring_constant=k_kj_ang2,
        flat_bottom_radius=flat_bottom_radius,
    )

    system = mm.System()
    for mass in masses:
        system.addParticle(float(mass))
    if use_pbc:
        box_nm = box_ang / 10.0
        system.setDefaultPeriodicBoxVectors(
            mm.Vec3(box_nm, 0.0, 0.0),
            mm.Vec3(0.0, box_nm, 0.0),
            mm.Vec3(0.0, 0.0, box_nm),
        )
    expr = (
        "0.5*k*(distance(g1, g2) - c)^2"
        if flat_bottom_radius == 0.0
        else "0.5*k*max(0, abs(distance(g1, g2) - c) - r0)^2"
    )
    force = mm.CustomCentroidBondForce(2, expr)
    force.addPerBondParameter("k")
    force.addPerBondParameter("c")
    g1 = force.addGroup(group_a)
    g2 = force.addGroup(group_b)
    if flat_bottom_radius > 0.0:
        force.addPerBondParameter("r0")
        force.addBond([g1, g2], [k_kj_ang2 * 100.0, center_ang / 10.0, flat_bottom_radius / 10.0])
    else:
        force.addBond([g1, g2], [k_kj_ang2 * 100.0, center_ang / 10.0])
    force.setUsesPeriodicBoundaryConditions(use_pbc)
    system.addForce(force)

    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001),
        mm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(positions * unit.angstrom)
    state = context.getState(getEnergy=True, getForces=True)
    e_omm = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_omm = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.angstrom)

    e_mlx, f_mlx = bias.energy_forces(mx.array(positions.astype(np.float32)), cell=cell)
    assert float(e_mlx) == pytest.approx(e_omm, abs=1e-4)
    np.testing.assert_allclose(np.asarray(f_mlx), f_omm, atol=1e-3)

    # SteeredCOMBiasPotential with reference_indices parity (non-periodic Cartesian projection).
    if not use_pbc and flat_bottom_radius == 0.0:
        direction = np.array([1.0, -0.5, 0.8], dtype=np.float64)
        u_hat = direction / np.linalg.norm(direction)
        target_ang = 1.7
        steer = SteeredCOMBiasPotential(
            ligand_indices=group_b,
            reference_indices=group_a,
            direction=direction,
            target=target_ang,
            k=k_kj_ang2,
            masses=masses,
        )
        sys_s = mm.System()
        for mass in masses:
            sys_s.addParticle(float(mass))
        expr_s = "0.5*k*((x2 - x1)*ux + (y2 - y1)*uy + (z2 - z1)*uz - target)^2"
        force_s = mm.CustomCentroidBondForce(2, expr_s)
        for pname in ("k", "ux", "uy", "uz", "target"):
            force_s.addPerBondParameter(pname)
        sg1 = force_s.addGroup(group_a)
        sg2 = force_s.addGroup(group_b)
        force_s.addBond(
            [sg1, sg2],
            [
                k_kj_ang2 * 100.0,
                float(u_hat[0]),
                float(u_hat[1]),
                float(u_hat[2]),
                target_ang / 10.0,
            ],
        )
        force_s.setUsesPeriodicBoundaryConditions(False)
        sys_s.addForce(force_s)

        ctx_s = mm.Context(
            sys_s,
            mm.VerletIntegrator(0.001),
            mm.Platform.getPlatformByName("Reference"),
        )
        ctx_s.setPositions(positions * unit.angstrom)
        st_s = ctx_s.getState(getEnergy=True, getForces=True)
        es_omm = st_s.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        fs_omm = st_s.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.angstrom
        )

        es_mlx, fs_mlx = steer.energy_forces(mx.array(positions.astype(np.float32)))
        assert float(es_mlx) == pytest.approx(es_omm, abs=1e-4)
        np.testing.assert_allclose(np.asarray(fs_mlx), fs_omm, atol=1e-3)


def _sample_radial_umbrella_dataset(
    rng: np.random.Generator,
    *,
    depth: float,
    kbt: float,
    centers: np.ndarray,
    k_bias: float,
    n_per: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_grid = np.linspace(1e-4, 11.0, 12000)
    u_true = -depth * np.exp(-0.5 * (r_grid / 1.6) ** 2)
    samples = []
    for center in centers:
        u_eff = (u_true + 0.5 * k_bias * (r_grid - center) ** 2) / kbt - 2.0 * np.log(r_grid)
        log_p = -u_eff - logsumexp(-u_eff)
        cdf = np.cumsum(np.exp(log_p))
        u_rand = rng.uniform(size=n_per)
        idx = np.clip(np.searchsorted(cdf, u_rand), 0, r_grid.size - 1)
        samples.append(r_grid[idx])
    all_r = np.concatenate(samples)
    u_kn = 0.5 * k_bias * (all_r[None, :] - centers[:, None]) ** 2 / kbt
    n_k = np.full(centers.size, n_per, dtype=np.int64)
    return all_r, u_kn, n_k


def test_pmf_1d_covariance_and_binding_free_energy_correlated_se_invariance():
    rng = np.random.default_rng(2027)
    kbt = 2.494339
    v0 = 1660.539067
    centers = np.linspace(0.6, 9.4, 10)
    k_bias = 7.0 * kbt
    g_het = np.linspace(1.0, 6.0, centers.size)

    all_r, u_kn, n_k = _sample_radial_umbrella_dataset(
        rng,
        depth=8.0,
        kbt=kbt,
        centers=centers,
        k_bias=k_bias,
        n_per=350,
    )
    mbar = solve_mbar(u_kn, n_k, tol=1e-13)
    assert mbar.converged

    mask_b = (all_r >= 0.0) & (all_r <= 5.0)
    mask_u = (all_r >= 6.0) & (all_r <= 10.0)
    df_basin, se_basin_iid = basin_free_energy_difference(
        mbar,
        u_kn,
        n_k,
        mask_a=mask_u,
        mask_b=mask_b,
        kbt=kbt,
    )
    _, se_basin_gk = basin_free_energy_difference(
        mbar,
        u_kn,
        n_k,
        mask_a=mask_u,
        mask_b=mask_b,
        kbt=kbt,
        statistical_inefficiencies=g_het,
    )
    v_unbound_exact = (4.0 / 3.0) * np.pi * (10.0**3 - 6.0**3)
    dg_basin = df_basin - kbt * np.log(v_unbound_exact / v0)

    # Bin-refinement invariance (bins=40 vs bins=160) and exact parity with basin SE.
    pmf_40 = pmf_1d_from_mbar(
        all_r, mbar, u_kn, n_k, bins=40, range_bounds=(0.0, 10.0), kbt=kbt
    )
    pmf_160 = pmf_1d_from_mbar(
        all_r, mbar, u_kn, n_k, bins=160, range_bounds=(0.0, 10.0), kbt=kbt
    )
    assert pmf_40.free_energy_covariance is not None
    assert pmf_160.free_energy_covariance is not None

    dg_40, se_40 = binding_free_energy_from_1d_pmf(
        pmf_40,
        bound_range=(0.0, 5.0),
        unbound_range=(6.0, 10.0),
        geometry="radial",
        standard_volume_angstrom3=v0,
    )
    dg_160, se_160 = binding_free_energy_from_1d_pmf(
        pmf_160,
        bound_range=(0.0, 5.0),
        unbound_range=(6.0, 10.0),
        geometry="radial",
        standard_volume_angstrom3=v0,
    )
    assert dg_40 == pytest.approx(dg_basin, abs=1e-12)
    assert dg_160 == pytest.approx(dg_basin, abs=1e-12)
    assert se_40 == pytest.approx(se_basin_iid, abs=1e-12)
    assert se_160 == pytest.approx(se_basin_iid, abs=1e-12)

    # Diagonal-only fallback shrinks substantially on bin refinement and underestimates SE.
    pmf_40_diag = PMF1DResult(
        edges=pmf_40.edges,
        centers=pmf_40.centers,
        free_energy=pmf_40.free_energy,
        uncertainty=pmf_40.uncertainty,
        counts=pmf_40.counts,
        neff=pmf_40.neff,
        ref_bin=pmf_40.ref_bin,
        kbt=pmf_40.kbt,
    )
    pmf_160_diag = PMF1DResult(
        edges=pmf_160.edges,
        centers=pmf_160.centers,
        free_energy=pmf_160.free_energy,
        uncertainty=pmf_160.uncertainty,
        counts=pmf_160.counts,
        neff=pmf_160.neff,
        ref_bin=pmf_160.ref_bin,
        kbt=pmf_160.kbt,
    )
    _, se_40_diag = binding_free_energy_from_1d_pmf(
        pmf_40_diag, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
    )
    _, se_160_diag = binding_free_energy_from_1d_pmf(
        pmf_160_diag, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
    )
    assert se_160_diag < 0.75 * se_40_diag
    assert se_160_diag < 0.5 * se_160

    # Explicit covariance override reproduces the full correlated SE from a diag-only PMF.
    dg_ovr, se_ovr = binding_free_energy_from_1d_pmf(
        pmf_40_diag,
        bound_range=(0.0, 5.0),
        unbound_range=(6.0, 10.0),
        covariance=pmf_40.free_energy_covariance,
    )
    assert dg_ovr == pytest.approx(dg_40, abs=1e-13)
    assert se_ovr == pytest.approx(se_40, abs=1e-13)

    # Heterogeneous g_k preserves PSD, Loewner bounds, bin-refinement invariance, and basin parity.
    pmf_40_gk = pmf_1d_from_mbar(
        all_r,
        mbar,
        u_kn,
        n_k,
        bins=40,
        range_bounds=(0.0, 10.0),
        kbt=kbt,
        statistical_inefficiencies=g_het,
    )
    pmf_160_gk = pmf_1d_from_mbar(
        all_r,
        mbar,
        u_kn,
        n_k,
        bins=160,
        range_bounds=(0.0, 10.0),
        kbt=kbt,
        statistical_inefficiencies=g_het,
    )
    assert pmf_40_gk.free_energy_covariance is not None
    occ_40 = np.flatnonzero(pmf_40_gk.counts > 0)
    c0_occ = pmf_40.free_energy_covariance[np.ix_(occ_40, occ_40)]
    cgk_occ = pmf_40_gk.free_energy_covariance[np.ix_(occ_40, occ_40)]
    np.testing.assert_allclose(cgk_occ, cgk_occ.T, atol=1e-13)
    np.testing.assert_allclose(
        np.diag(cgk_occ), pmf_40_gk.uncertainty[occ_40] ** 2, atol=1e-13
    )
    assert np.all(np.linalg.eigvalsh(cgk_occ) >= -1e-13)
    assert np.all(np.linalg.eigvalsh(cgk_occ - float(np.min(g_het)) * c0_occ) >= -1e-12)
    assert np.all(np.linalg.eigvalsh(float(np.max(g_het)) * c0_occ - cgk_occ) >= -1e-12)

    _, se_40_gk = binding_free_energy_from_1d_pmf(
        pmf_40_gk, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
    )
    _, se_160_gk = binding_free_energy_from_1d_pmf(
        pmf_160_gk, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
    )
    assert se_40_gk == pytest.approx(se_basin_gk, rel=0.02)
    assert se_160_gk == pytest.approx(se_basin_gk, rel=0.02)
    assert se_160_gk == pytest.approx(se_40_gk, rel=0.01)

    # Exact gauge invariance when ref_bin lies inside unbound_range (both i.i.d. and g_k).
    unbound_ref = int(np.flatnonzero((pmf_40.centers >= 7.0) & (pmf_40.counts > 0))[0])
    assert unbound_ref != pmf_40.ref_bin
    for pmf_src, dg_ref_val, se_ref_val in (
        (pmf_40, dg_40, se_40),
        (pmf_40_gk, dg_40, se_40_gk),
    ):
        assert pmf_src.free_energy_covariance is not None
        n_b = pmf_src.centers.size
        occ = np.flatnonzero(pmf_src.counts > 0)
        j_mat = np.eye(occ.size, dtype=np.float64)
        new_ref_pos = int(np.searchsorted(occ, unbound_ref))
        j_mat[:, new_ref_pos] -= 1.0
        cov_occ_old = pmf_src.free_energy_covariance[np.ix_(occ, occ)]
        cov_occ_new = j_mat @ cov_occ_old @ j_mat.T
        cov_occ_new = 0.5 * (cov_occ_new + cov_occ_new.T)
        cov_occ_new[new_ref_pos, :] = 0.0
        cov_occ_new[:, new_ref_pos] = 0.0
        cov_shifted = np.full((n_b, n_b), np.nan, dtype=np.float64)
        cov_shifted[np.ix_(occ, occ)] = cov_occ_new
        fe_shifted = pmf_src.free_energy.copy()
        fe_shifted[occ] -= fe_shifted[unbound_ref]
        unc_shifted = np.full(n_b, np.nan, dtype=np.float64)
        unc_shifted[occ] = np.sqrt(np.maximum(np.diag(cov_occ_new), 0.0))
        unc_shifted[unbound_ref] = 0.0
        pmf_rebased = PMF1DResult(
            edges=pmf_src.edges,
            centers=pmf_src.centers,
            free_energy=fe_shifted,
            uncertainty=unc_shifted,
            counts=pmf_src.counts,
            neff=pmf_src.neff,
            ref_bin=unbound_ref,
            kbt=kbt,
            free_energy_covariance=cov_shifted,
        )
        dg_reb, se_reb = binding_free_energy_from_1d_pmf(
            pmf_rebased, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
        )
        assert dg_reb == pytest.approx(dg_ref_val, abs=1e-12)
        assert se_reb == pytest.approx(se_ref_val, abs=1e-12)

    # Shallow well where ref_bin naturally lands inside unbound_range in pmf_1d_from_mbar.
    shallow_r, shallow_u, shallow_n = _sample_radial_umbrella_dataset(
        rng,
        depth=1.0,
        kbt=kbt,
        centers=centers,
        k_bias=k_bias,
        n_per=250,
    )
    mbar_sh = solve_mbar(shallow_u, shallow_n, tol=1e-13)
    pmf_sh = pmf_1d_from_mbar(
        shallow_r, mbar_sh, shallow_u, shallow_n, bins=40, range_bounds=(0.0, 10.0), kbt=kbt
    )
    assert 6.0 <= pmf_sh.centers[pmf_sh.ref_bin] <= 10.0
    _, se_sh = binding_free_energy_from_1d_pmf(
        pmf_sh, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
    )
    _, se_sh_basin = basin_free_energy_difference(
        mbar_sh,
        shallow_u,
        shallow_n,
        mask_a=(shallow_r >= 6.0) & (shallow_r <= 10.0),
        mask_b=(shallow_r >= 0.0) & (shallow_r <= 5.0),
        kbt=kbt,
    )
    assert se_sh == pytest.approx(se_sh_basin, abs=1e-12)

    # Monte Carlo empirical SD calibration: correlated SE matches empirical SD across repeats.
    mc_dgs = []
    mc_ses = []
    mc_diag_ses = []
    mc_centers = np.linspace(0.8, 9.2, 8)
    for _ in range(90):
        r_mc, u_mc, n_mc = _sample_radial_umbrella_dataset(
            rng,
            depth=6.0,
            kbt=kbt,
            centers=mc_centers,
            k_bias=5.0 * kbt,
            n_per=180,
        )
        m_mc = solve_mbar(u_mc, n_mc, tol=1e-12)
        p_mc = pmf_1d_from_mbar(
            r_mc, m_mc, u_mc, n_mc, bins=80, range_bounds=(0.0, 10.0), kbt=kbt
        )
        dg_mc, se_mc = binding_free_energy_from_1d_pmf(
            p_mc, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
        )
        p_mc_diag = PMF1DResult(
            edges=p_mc.edges,
            centers=p_mc.centers,
            free_energy=p_mc.free_energy,
            uncertainty=p_mc.uncertainty,
            counts=p_mc.counts,
            neff=p_mc.neff,
            ref_bin=p_mc.ref_bin,
            kbt=kbt,
        )
        _, se_mc_diag = binding_free_energy_from_1d_pmf(
            p_mc_diag, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
        )
        mc_dgs.append(dg_mc)
        mc_ses.append(se_mc)
        mc_diag_ses.append(se_mc_diag)
    emp_sd = float(np.std(mc_dgs, ddof=1))
    mean_se = float(np.mean(mc_ses))
    mean_diag_se = float(np.mean(mc_diag_ses))
    assert 0.80 <= mean_se / emp_sd <= 1.25
    assert mean_diag_se / emp_sd < 0.55

    # Exact spherical shell integration on coarse bins recovers 3D histogram binding free energy.
    coarse_edges = np.linspace(0.0, 10.0, 21, dtype=np.float64)
    coarse_centers = 0.5 * (coarse_edges[:-1] + coarse_edges[1:])
    k_trap = 15.0
    depth_trap = 25.0
    p_exact = np.array(
        [
            quad(
                lambda r: (
                    4.0
                    * np.pi
                    * r**2
                    * np.exp(-(0.5 * k_trap * r**2 - depth_trap if r < 5.0 else 0.0) / kbt)
                ),
                coarse_edges[idx],
                coarse_edges[idx + 1],
            )[0]
            for idx in range(20)
        ],
        dtype=np.float64,
    )
    f_exact = -kbt * np.log(p_exact)
    ref_c = int(np.argmin(f_exact))
    f_exact -= f_exact[ref_c]
    pmf_coarse = PMF1DResult(
        edges=coarse_edges,
        centers=coarse_centers,
        free_energy=f_exact,
        uncertainty=np.zeros(20, dtype=np.float64),
        counts=np.ones(20, dtype=np.int64),
        neff=np.ones(20, dtype=np.float64),
        ref_bin=ref_c,
        kbt=kbt,
    )
    dg_coarse, _ = binding_free_energy_from_1d_pmf(
        pmf_coarse,
        bound_range=(0.0, 5.0),
        unbound_range=(6.0, 10.0),
        geometry="radial",
        standard_volume_angstrom3=v0,
    )
    k_exact_trap = np.exp(depth_trap / kbt) * (2.0 * np.pi * kbt / k_trap) ** 1.5
    dg_exact_trap = -kbt * np.log(k_exact_trap / v0)
    assert dg_coarse == pytest.approx(dg_exact_trap, abs=1e-12)

    # Validation checks: overlapping ranges, shared bin, mismatched centers, bad covariance.
    for b_rng, u_rng in (
        ((0.0, 6.0), (5.0, 10.0)),
        ((5.0, 10.0), (0.0, 6.0)),
        ((1.0, 9.0), (3.0, 7.0)),
    ):
        with pytest.raises(ValueError, match="overlap"):
            binding_free_energy_from_1d_pmf(pmf_40, bound_range=b_rng, unbound_range=u_rng)

    # Touching ranges may cut one bin. Each takes its own side of it.
    odd_edges = np.linspace(0.0, 10.0, 20, dtype=np.float64)
    odd_centers = 0.5 * (odd_edges[:-1] + odd_edges[1:])
    assert np.any(np.isclose(odd_centers, 5.0))
    pmf_odd = PMF1DResult(
        edges=odd_edges,
        centers=odd_centers,
        free_energy=np.zeros(19),
        uncertainty=np.zeros(19),
        counts=np.ones(19, dtype=np.int64),
        neff=np.ones(19),
        ref_bin=0,
        kbt=kbt,
    )
    dg_odd, _ = binding_free_energy_from_1d_pmf(
        pmf_odd, bound_range=(0.0, 5.0), unbound_range=(5.0, 10.0)
    )
    weights = np.diff(odd_edges) / np.diff(odd_edges**3)
    inside = float(np.sum(weights * np.diff(np.minimum(odd_edges, 5.0) ** 3)))
    outside = float(np.sum(weights * np.diff(np.maximum(odd_edges, 5.0) ** 3)))
    k_odd = inside / outside * 4.0 * np.pi / 3.0 * (10.0**3 - 5.0**3)
    assert dg_odd == pytest.approx(-kbt * np.log(k_odd / 1660.539067), abs=1e-12)

    # Mismatched pmf.centers is rejected.
    pmf_bad_centers = PMF1DResult(
        edges=coarse_edges,
        centers=coarse_centers + 0.05,
        free_energy=f_exact,
        uncertainty=np.zeros(20),
        counts=np.ones(20, dtype=np.int64),
        neff=np.ones(20),
        ref_bin=ref_c,
        kbt=kbt,
    )
    with pytest.raises(ValueError, match="midpoints"):
        binding_free_energy_from_1d_pmf(
            pmf_bad_centers, bound_range=(0.0, 5.0), unbound_range=(6.0, 10.0)
        )

    # Negative lower edge with positive bin center is rejected in radial geometry.
    neg_lo_edges = np.array([-0.2, 0.8, 5.0, 10.0], dtype=np.float64)
    pmf_neg_lo = PMF1DResult(
        edges=neg_lo_edges,
        centers=0.5 * (neg_lo_edges[:-1] + neg_lo_edges[1:]),
        free_energy=np.zeros(3),
        uncertainty=np.zeros(3),
        counts=np.ones(3, dtype=np.int64),
        neff=np.ones(3),
        ref_bin=0,
        kbt=kbt,
    )
    with pytest.raises(ValueError, match="non-negative bin edges"):
        binding_free_energy_from_1d_pmf(
            pmf_neg_lo, bound_range=(0.0, 4.0), unbound_range=(5.0, 10.0), geometry="radial"
        )

    # Invalid covariance arguments are rejected.
    n40 = pmf_40.centers.size
    asym_cov = np.eye(n40)
    asym_cov[1, 2] = 0.5
    neg_diag_cov = np.eye(n40)
    neg_diag_cov[1, 1] = -0.1
    indef_cov = np.eye(n40)
    indef_cov[0:20, 0:20] = -10.0
    np.fill_diagonal(indef_cov, 0.0)
    nan_cov = np.eye(n40)
    nan_cov[1, 1] = np.nan
    for bad_cov in (
        np.eye(n40 - 1),
        asym_cov,
        neg_diag_cov,
        indef_cov,
        nan_cov,
        np.ones((n40, n40), dtype=bool),
    ):
        with pytest.raises(ValueError):
            binding_free_energy_from_1d_pmf(
                pmf_40_diag,
                bound_range=(0.0, 5.0),
                unbound_range=(6.0, 10.0),
                covariance=bad_cov,
            )


def _profile(edges, free_energy, *, kbt=2.5, uncertainty=None, covariance=None) -> PMF1DResult:
    edges = np.asarray(edges, dtype=np.float64)
    size = edges.size - 1
    return PMF1DResult(
        edges=edges,
        centers=0.5 * (edges[:-1] + edges[1:]),
        free_energy=free_energy,
        uncertainty=np.full(size, 0.1) if uncertainty is None else uncertainty,
        counts=np.ones(size, dtype=np.int64),
        neff=np.ones(size),
        ref_bin=0,
        kbt=kbt,
        free_energy_covariance=covariance,
    )


@pytest.mark.parametrize("geometry", ["radial", "cylindrical"])
def test_a_cutoff_inside_a_bin_changes_an_ideal_bulk_smoothly(geometry):
    # Two free windows see a uniform density. The answer is the volume of the bound range.
    kbt = 2.5
    radial = geometry == "radial"
    per_bin = np.array([1, 7, 19, 37, 61, 91]) if radial else np.full(6, 36)
    samples = np.tile(np.repeat(np.arange(6) + 0.5, per_bin), 2)
    n_k = np.array([216, 216])
    u_kn = np.zeros((2, 432))
    mbar = solve_mbar(u_kn, n_k)
    pmf = pmf_1d_from_mbar(samples, mbar, u_kn, n_k, bins=6, range_bounds=(0.0, 6.0), kbt=kbt)
    options = {} if radial else {"cylinder_area_angstrom2": 16.0}
    for cutoff in (1.0, 1.49, 1.5, 1.51, 2.0, 3.3):
        found, error = binding_free_energy_from_1d_pmf(
            pmf, bound_range=(0.0, cutoff), unbound_range=(3.8, 5.9), geometry=geometry, **options
        )
        volume = 4.0 * np.pi / 3.0 * cutoff**3 if radial else 16.0 * cutoff
        assert found == pytest.approx(-kbt * np.log(volume / 1660.539067), abs=1e-12)
        assert error > 0.0


@pytest.mark.parametrize("geometry", ["radial", "cylindrical"])
def test_cut_bins_equal_a_split_profile_and_carry_one_correlated_error(geometry):
    kbt = 2.5
    radial = geometry == "radial"
    options = {"geometry": geometry} | ({} if radial else {"cylinder_area_angstrom2": 9.0})
    edges = np.array([0.2, 0.5, 1.4, 2.0, 3.1, 4.5, 5.0])
    free_energy = np.array([1.3, -2.0, 0.4, 3.1, 1.7, -0.6])
    # Both ranges cut the bin from 2.0 to 3.1, and each cuts one more.
    ranges = {"bound_range": (0.7, 2.3), "unbound_range": (2.6, 4.8)}

    # Splitting the bins at the range ends gives a profile with aligned, whole bins.
    fine = np.union1d(edges, [0.7, 2.3, 2.6, 4.8])
    parent = np.searchsorted(edges, fine[:-1], side="right") - 1
    split = free_energy[parent].copy()
    if radial:
        jacobian = np.log(np.diff(edges**3) / np.diff(edges))
        split += kbt * (jacobian[parent] - np.log(np.diff(fine**3) / np.diff(fine)))
    coarse = _profile(edges, free_energy)
    found, error = binding_free_energy_from_1d_pmf(coarse, **ranges, **options)
    whole, _ = binding_free_energy_from_1d_pmf(_profile(fine, split), **ranges, **options)
    assert found == pytest.approx(whole, abs=1e-12)

    def shifted(index: int, step: float) -> float:
        moved = free_energy.copy()
        moved[index] += step
        return binding_free_energy_from_1d_pmf(_profile(edges, moved), **ranges, **options)[0]

    slope = np.array([(shifted(i, 1e-5) - shifted(i, -1e-5)) / 2e-5 for i in range(6)])
    # Bin 0 is outside, and a common shift of the profile changes nothing.
    assert slope[0] == 0.0 and abs(np.sum(slope)) < 1e-9
    assert error == pytest.approx(0.1 * np.linalg.norm(slope), abs=1e-9)
    root = np.random.default_rng(5).normal(size=(6, 6))
    covariance = root @ root.T
    expected = np.sqrt(slope @ covariance @ slope)
    for given in (covariance, covariance.tolist()):
        _, correlated = binding_free_energy_from_1d_pmf(
            coarse, **ranges, **options, covariance=given
        )
        assert correlated == pytest.approx(expected, abs=1e-8)


def test_binding_ranges_stay_on_the_profile_and_skip_empty_bins():
    edges = [0.0, 1.0, 2.0, 3.0, 4.0]
    flat = _profile(edges, np.zeros(4))
    for ranges, name in (
        ({"bound_range": (-0.1, 1.0), "unbound_range": (2.0, 4.0)}, "bound_range"),
        ({"bound_range": (0.0, 1.0), "unbound_range": (2.0, 4.1)}, "unbound_range"),
    ):
        with pytest.raises(ValueError, match=f"^{name} .* exceeds the PMF edges"):
            binding_free_energy_from_1d_pmf(flat, **ranges)

    # An empty bin below zero does not make a negative radius valid.
    signed = _profile([-1.0, 0.0, 1.0, 2.0, 3.0], [np.nan, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-negative bin edges and ranges"):
        binding_free_energy_from_1d_pmf(
            signed, bound_range=(-0.5, 1.0), unbound_range=(2.0, 3.0)
        )
    ranges = {"bound_range": (0.0, 1.0), "unbound_range": (2.0, 3.0)}
    assert np.isfinite(binding_free_energy_from_1d_pmf(signed, **ranges)).all()

    # The volume of an empty bin leaves the bulk average, also when a range cuts it.
    gap = _profile(edges, [0.0, 0.0, np.nan, 0.0])
    area = {"geometry": "cylindrical", "cylinder_area_angstrom2": 1.0}
    bound = {"bound_range": (0.0, 1.0)}
    found = binding_free_energy_from_1d_pmf(gap, **bound, unbound_range=(2.5, 4.0), **area)
    assert found == binding_free_energy_from_1d_pmf(gap, **bound, unbound_range=(3.0, 4.0), **area)
    with pytest.raises(ValueError, match="unbound_range contains no finite PMF bins"):
        binding_free_energy_from_1d_pmf(gap, **bound, unbound_range=(2.2, 2.9), **area)


def test_binding_reads_only_the_selected_covariance_within_one_request(monkeypatch):
    size = 300
    edges = np.linspace(0.0, 30.0, size + 1)
    few = {"bound_range": (1.0, 1.95), "unbound_range": (28.05, 29.0)}
    most = {"bound_range": (0.05, 15.0), "unbound_range": (15.0, 29.95)}
    diagonal = np.diag(np.full(size, 0.01))
    requests: list[int] = []

    def record(*, additional_bytes: int) -> None:
        requests.append(additional_bytes)

    monkeypatch.setattr(_admission, "admit", record)
    profile = _profile(edges, np.zeros(size))
    for ranges, covariance in (
        (few, None),
        (few, diagonal),
        (few, diagonal.astype(np.float32)),
        (most, diagonal),
        (most, diagonal.astype(np.float32)),
        (few, diagonal.tolist()),
        (most, diagonal.tolist()),
    ):
        requests.clear()
        expected = binding_free_energy_from_1d_pmf(profile, **ranges)
        tracemalloc.start()
        try:
            found = binding_free_energy_from_1d_pmf(profile, **ranges, covariance=covariance)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert found == pytest.approx(expected, rel=1e-6)
        assert len(requests) == 2 and peak <= requests[1]
        if ranges is few:
            assert requests[1] < diagonal.nbytes

    # The request also covers the checks of the whole profile, and nothing precedes it.
    long = _profile(np.linspace(0.0, 30.0, 2001), np.zeros(2000))
    thin = {"bound_range": (0.0, 0.01), "unbound_range": (29.99, 30.0)}
    dense = {"bound_range": (0.0, 15.0), "unbound_range": (15.0, 30.0)}
    for ranges in (thin, dense):
        for refused in (False, True):
            before: list[int] = []

            def measure(*, additional_bytes: int, before=before, refused=refused) -> None:
                before.extend((tracemalloc.get_traced_memory()[1], additional_bytes))
                if refused:
                    raise MemoryError("no room")

            monkeypatch.setattr(_admission, "admit", measure)
            tracemalloc.start()
            try:
                if refused:
                    with pytest.raises(MemoryError, match="no room"):
                        binding_free_energy_from_1d_pmf(long, **ranges)
                else:
                    binding_free_energy_from_1d_pmf(long, **ranges)
                    assert tracemalloc.get_traced_memory()[1] <= before[1]
            finally:
                tracemalloc.stop()
            assert len(before) == 2 and before[0] < 8 * 2000  # Less than one array.
    monkeypatch.setattr(_admission, "admit", record)
    # Edges in a wrong order count no more bins than there are, and are then refused.
    for edges in ([3.0, 2.0, 1.0, 0.0], [0.0, np.nan, 2.0, 3.0]):
        requests.clear()
        with pytest.raises(ValueError, match="pmf.edges must be"):
            binding_free_energy_from_1d_pmf(
                _profile(edges, np.zeros(3)), bound_range=(0.0, 1.0), unbound_range=(2.0, 3.0)
            )
        assert len(requests) == 1 and requests[0] < 2**17

    class Rows(list):
        def __getitem__(self, index):
            if index >= 6:
                pytest.fail("read the covariance row of a bin outside both ranges")
            return super().__getitem__(index)

    small = _profile(np.arange(9.0), np.zeros(8))
    ranges = {"bound_range": (0.5, 2.5), "unbound_range": (3.5, 5.5)}
    binding_free_energy_from_1d_pmf(small, **ranges, covariance=Rows(np.eye(8).tolist()))
    for wrong in (np.eye(7), np.eye(8)[:, :7], np.eye(7).tolist(), np.eye(8)[:, :7].tolist(), 1.0):
        with pytest.raises(ValueError, match="covariance must have shape"):
            binding_free_energy_from_1d_pmf(small, **ranges, covariance=wrong)

    def refuse(*, additional_bytes: int) -> None:
        raise MemoryError("no room")

    class Untouched(list):
        def __getitem__(self, index):
            pytest.fail("read the covariance after a refusal")

    monkeypatch.setattr(_admission, "admit", refuse)
    with pytest.raises(MemoryError, match="no room"):
        binding_free_energy_from_1d_pmf(small, **ranges, covariance=Untouched(np.eye(8).tolist()))


def _fd_unwrapped_molecular_virial_fp64(
    energy_fn,
    positions: np.ndarray,
    cell_matrix: np.ndarray,
    molecule_ids: np.ndarray,
    *,
    eps: float = 1e-5,
) -> np.ndarray:
    """Central FD virial under PBC-unwrapped rigid-molecule geometric-center strain."""

    # Unwrap each molecule relative to its first atom so internal vectors stay intact.
    unwrapped = positions.copy()
    centers = np.zeros_like(positions)
    for mol_id in np.unique(molecule_ids).tolist():
        idx = np.flatnonzero(molecule_ids == mol_id)
        anchor = positions[idx[0]]
        rel = _minimum_image_fp64(positions[idx] - anchor[None, :], cell_matrix)
        mol_unwrapped = anchor[None, :] + rel
        unwrapped[idx] = mol_unwrapped
        centers[idx] = np.mean(mol_unwrapped, axis=0, keepdims=True)
    internal = unwrapped - centers

    virial = np.zeros((3, 3), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for a in range(3):
        for b in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[a, b] = eps
            pos_p = centers @ (eye + delta) + internal
            pos_m = centers @ (eye - delta) + internal
            cell_p = cell_matrix @ (eye + delta)
            cell_m = cell_matrix @ (eye - delta)
            virial[a, b] = -(energy_fn(pos_p, cell_p) - energy_fn(pos_m, cell_m)) / (2.0 * eps)
    return virial


def test_harmonic_cv_bias_pbc_unwrapped_molecular_virial():
    # Molecule 0 has atoms [0, 1, 2, 6] (atom 6 is a spectator) straddling x=0/L.
    # Molecule 1 has atoms [3, 4, 5] straddling y=0/L.
    unwrapped = np.array(
        [
            [0.2, 2.0, 2.0],
            [-0.5, 2.4, 2.2],
            [0.6, 1.5, 2.5],
            [3.2, 0.1, 3.4],
            [3.8, -0.6, 3.1],
            [2.9, 0.5, 3.9],
            [-0.3, 1.7, 1.6],
        ],
        dtype=np.float64,
    )
    masses = np.array([12.0, 1.0, 16.0, 14.0, 12.0, 1.0, 12.0], dtype=np.float64)
    mol_ids_inter = np.array([0, 0, 0, 1, 1, 1, 0], dtype=np.int32)
    mol_ids_intra = np.zeros(7, dtype=np.int32)

    ortho_mat = np.diag([12.0, 12.0, 12.0])
    tric_mat = _triclinic_cell_matrix()

    for cell_kind, cell_mat in (("ortho", ortho_mat), ("triclinic", tric_mat)):
        cell = Cell(cell_mat)
        inv = np.linalg.inv(cell_mat)
        frac = unwrapped @ inv
        wrapped = (frac - np.floor(frac)) @ cell_mat
        interior = unwrapped + np.array([4.0, 4.0, 4.0])
        pos_w = mx.array(wrapped.astype(np.float32))
        pos_int = mx.array(interior.astype(np.float32))

        cases = (
            ("dist_intra", DistanceCV([(0, 1)]), 1.5),
            ("dist_inter", DistanceCV([(0, 3)]), 2.5),
            ("dist_mixed", DistanceCV([(0, 1), (1, 3)]), [1.5, 2.5]),
            ("comb_inter", DistanceCombinationCV([(0, 1), (1, 3)], [1.0, -1.0]), 0.5),
            ("com_inter", COMDistanceCV([0, 1, 2], [3, 4, 5], masses), 2.5),
            ("dihedral_inter", DihedralCV([0, 1, 3, 4]), 0.5),
        )
        for label, cv, center in cases:
            bias = HarmonicCVBiasPotential(cv, center=center, spring_constant=25.0)

            # Purely intramolecular restraint on a boundary-straddling molecule is exact zero.
            v_intra = bias.analytic_virial_tensor(
                pos_w,
                cell=cell,
                masses=mx.array(masses.astype(np.float32)),
                molecule_ids=mol_ids_intra,
            )
            np.testing.assert_array_equal(
                np.asarray(v_intra), np.zeros((3, 3), dtype=np.float32)
            )

            # Intermolecular (and mixed) molecular virial matches unwrapped rigid-molecule FD.
            v_inter = np.asarray(
                bias.analytic_virial_tensor(
                    pos_w,
                    cell=cell,
                    masses=mx.array(masses.astype(np.float32)),
                    molecule_ids=mol_ids_inter,
                ),
                dtype=np.float64,
            )
            if label == "dist_intra":
                np.testing.assert_array_equal(v_inter, np.zeros((3, 3), dtype=np.float64))
                continue

            def _energy_fp64(p: np.ndarray, cmat: np.ndarray, term=bias) -> float:
                c = Cell(cmat)
                if isinstance(term.cv, DistanceCV):
                    pairs = np.asarray(term.cv.pairs, dtype=np.int64)
                    total = 0.0
                    for idx_p, (i, j) in enumerate(pairs.tolist()):
                        dr = _minimum_image_fp64(p[j] - p[i], cmat)
                        d = np.sqrt(np.dot(dr, dr) + 1e-24)
                        total += 0.5 * term._spring_constant_np[idx_p] * (
                            d - term._center_np[idx_p]
                        ) ** 2
                    return float(total)
                if isinstance(term.cv, DistanceCombinationCV):
                    pairs = np.asarray(term.cv.pairs, dtype=np.int64)
                    wts = np.asarray(term.cv.weights, dtype=np.float64)
                    q = 0.0
                    for idx_p, (i, j) in enumerate(pairs.tolist()):
                        dr = _minimum_image_fp64(p[j] - p[i], cmat)
                        q += wts[idx_p] * np.sqrt(np.dot(dr, dr) + 1e-24)
                    return float(0.5 * term._spring_constant_np[0] * (q - term._center_np[0]) ** 2)
                if isinstance(term.cv, COMDistanceCV):
                    com_a = _group_com_fp64(p, [0, 1, 2], masses, cmat)
                    com_b = _group_com_fp64(p, [3, 4, 5], masses, cmat)
                    dr = _minimum_image_fp64(com_b - com_a, cmat)
                    d = np.sqrt(np.dot(dr, dr) + 1e-24)
                    return float(0.5 * term._spring_constant_np[0] * (d - term._center_np[0]) ** 2)
                if isinstance(term.cv, DihedralCV):
                    q = np.asarray(term.cv.atoms, dtype=np.int64)[0]
                    b1 = _minimum_image_fp64(p[q[1]] - p[q[0]], cmat)
                    b2 = _minimum_image_fp64(p[q[2]] - p[q[1]], cmat)
                    b3 = _minimum_image_fp64(p[q[3]] - p[q[2]], cmat)
                    n1 = np.cross(b1, b2)
                    n2 = np.cross(b2, b3)
                    b2_hat = b2 / np.linalg.norm(b2)
                    theta = float(np.arctan2(np.dot(np.cross(n1, n2), b2_hat), np.dot(n1, n2)))
                    delta = float(wrap_periodic_angle(theta - term._center_np[0]))
                    return float(0.5 * term._spring_constant_np[0] * delta * delta)
                return float(term.potential_energy(mx.array(p.astype(np.float32)), cell=c))

            fd_mol = _fd_unwrapped_molecular_virial_fp64(
                _energy_fp64, wrapped, cell_mat, mol_ids_inter
            )
            expected = np.diag(np.diag(fd_mol)) if cell_kind == "ortho" else fd_mol
            np.testing.assert_allclose(v_inter, expected, atol=2e-3, rtol=1e-4)

            if cell_kind == "ortho":
                oracle_int = np.asarray(
                    diagonal_strain_virial(
                        pos_int,
                        cell,
                        bias.potential_energy,
                        masses=mx.array(masses.astype(np.float32)),
                        molecule_ids=mol_ids_inter,
                    ),
                    dtype=np.float64,
                )
                np.testing.assert_allclose(v_inter, oracle_int, atol=1e-3, rtol=1e-4)
                assert np.sign(v_inter[0, 0]) == np.sign(oracle_int[0, 0])

    # Validation checks on analytic_virial_tensor.
    bias_val = HarmonicCVBiasPotential(DistanceCV([(0, 3)]), center=2.5, spring_constant=20.0)
    cell_o = Cell.cubic(12.0)
    with pytest.raises(ValueError, match="shape"):
        bias_val.analytic_virial_tensor(mx.zeros((7, 2), dtype=mx.float32), cell=cell_o)
    with pytest.raises(ValueError, match="requested"):
        bias_val.analytic_virial_tensor(mx.zeros((3, 3), dtype=mx.float32), cell=cell_o)
    with pytest.raises(ValueError, match="masses"):
        bias_val.analytic_virial_tensor(
            mx.zeros((7, 3), dtype=mx.float32),
            cell=cell_o,
            masses=mx.ones((5,), dtype=mx.float32),
        )


def test_steered_com_positions_validation_and_negative_masses():
    # Reject negative mass on an unselected atom, while allowing zero mass on an unselected atom.
    with pytest.raises(ValueError, match="non-negative"):
        SteeredCOMBiasPotential(
            ligand_indices=[0, 1],
            direction=[1.0, 0.0, 0.0],
            target=1.0,
            k=10.0,
            masses=[12.0, 12.0, -1.0],
        )
    bias_vs = SteeredCOMBiasPotential(
        ligand_indices=[0, 1],
        reference_indices=[3, 4],
        direction=[1.0, 0.0, 0.0],
        target=1.0,
        k=10.0,
        masses=[12.0, 12.0, 0.0, 14.0, 16.0],
    )
    bias_replaced = replace(bias_vs, target=2.5)
    for term in (bias_vs, bias_replaced):
        for bad_pos in (
            mx.zeros((5,), dtype=mx.float32),
            mx.zeros((5, 2), dtype=mx.float32),
            mx.zeros((4, 3), dtype=mx.float32),
        ):
            with pytest.raises(ValueError):
                term.collective_variable(bad_pos)
            with pytest.raises(ValueError):
                term.potential_energy(bad_pos)
            with pytest.raises(ValueError):
                term.energy_forces(bad_pos)


def test_mbar_helpers_extreme_scale_ips_and_out_of_range_binning():
    rng = np.random.default_rng(77)
    n_ar = 2000
    phi = 0.65
    ar = np.empty(n_ar, dtype=np.float64)
    ar[0] = rng.normal()
    innov = rng.normal(scale=np.sqrt(1.0 - phi * phi), size=n_ar)
    for t in range(1, n_ar):
        ar[t] = phi * ar[t - 1] + innov[t]

    g_base = statistical_inefficiency(ar)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        g_huge = statistical_inefficiency(ar * 1e160)
        g_tiny = statistical_inefficiency(ar * 1e-160)
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warns
    assert g_huge == pytest.approx(g_base, abs=1e-12)
    assert g_tiny == pytest.approx(g_base, abs=1e-12)

    # Non-periodic binning ignores extreme out-of-range values without float-to-int64 overflow.
    n_k = np.array([40, 40], dtype=np.int64)
    xs = np.concatenate([rng.normal(-0.5, 0.6, size=40), rng.normal(0.5, 0.6, size=40)])
    xs[0] = 1e30
    xs[-1] = -1e30
    u_kn = np.vstack(
        [
            0.5 * (np.clip(xs, -5.0, 5.0) + 0.5) ** 2,
            0.5 * (np.clip(xs, -5.0, 5.0) - 0.5) ** 2,
        ]
    )
    mbar = solve_mbar(u_kn, n_k, tol=1e-12)
    with warnings.catch_warnings(record=True) as caught_bin:
        warnings.simplefilter("always")
        pmf = pmf_1d_from_mbar(
            xs,
            mbar,
            u_kn,
            n_k,
            bins=10,
            range_bounds=(-3.0, 3.0),
            periodic=False,
            kbt=1.0,
        )
    bin_warns = [w for w in caught_bin if issubclass(w.category, RuntimeWarning)]
    assert not bin_warns
    assert int(np.sum(pmf.counts)) <= xs.size - 2
