"""Tests for general triclinic PME, perpendicular-height gates, and 3x3 virials."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest
from scipy.special import erfc

from mlx_atomistic.artifacts import MLXCompatibilityError, _validate_electrostatics_arrays
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
from mlx_atomistic.md import (
    SimulationConfig,
    _auto_bind_pme_force_terms,
    _validate_dynamic_cell_cutoffs,
    analytic_configurational_virial_tensor,
    simulate_nve,
)
from mlx_atomistic.neighbors import NeighborListManager, build_neighbor_list
from mlx_atomistic.pme import (
    PMEConfig,
    PMEExecutionPlan,
    PMEPlanMismatchError,
    pme_coulomb_direct_space_energy_forces,
    pme_coulomb_energy_forces,
    pme_coulomb_energy_forces_virial,
    pme_coulomb_reciprocal_space_energy_forces,
    pme_direct_space_policy_report,
    pme_readiness_report,
)
from mlx_atomistic.topology import Topology
from mlx_atomistic.units import COULOMB_CONSTANT_KJ_MOL_ANGSTROM
from tests.helpers.metal import metal_device


def _skewed_cell_matrix() -> np.ndarray:
    return np.array(
        [
            [13.5, 0.0, 0.0],
            [2.4, 12.2, 0.0],
            [1.3, -1.9, 11.8],
        ],
        dtype=np.float64,
    )


def _truncated_octahedron_matrix(L: float = 14.0) -> np.ndarray:
    return np.array(
        [
            [L, 0.0, 0.0],
            [L / 3.0, 2.0 * math.sqrt(2.0) / 3.0 * L, 0.0],
            [-L / 3.0, math.sqrt(2.0) / 3.0 * L, math.sqrt(6.0) / 3.0 * L],
        ],
        dtype=np.float64,
    )


def _rhombic_dodecahedron_matrix(L: float = 14.0) -> np.ndarray:
    return np.array(
        [
            [L, 0.0, 0.0],
            [0.0, L, 0.0],
            [0.5 * L, 0.5 * L, math.sqrt(2.0) / 2.0 * L],
        ],
        dtype=np.float64,
    )


def _exact_triclinic_ewald_fp64(
    positions: np.ndarray,
    charges: np.ndarray,
    cell_matrix: np.ndarray,
    *,
    alpha: float,
    real_cutoff: float,
    k_max: int = 8,
    coulomb_constant: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Independent FP64 reference triclinic Ewald sum for energy and forces."""

    pos = np.asarray(positions, dtype=np.float64)
    q = np.asarray(charges, dtype=np.float64)
    H = np.asarray(cell_matrix, dtype=np.float64)
    inv_H = np.linalg.inv(H)
    volume = float(np.linalg.det(H))
    heights = 1.0 / np.linalg.norm(inv_H, axis=0)
    n_atoms = pos.shape[0]
    frac = pos @ inv_H
    wrapped = (frac - np.floor(frac)) @ H

    # Real-space sum
    e_real = 0.0
    f_real = np.zeros_like(pos)
    cutoff2 = real_cutoff * real_cutoff
    two_alpha_over_sqrt_pi = 2.0 * alpha / math.sqrt(math.pi)
    ranges = [
        range(
            -int(math.ceil(real_cutoff / float(h))) - 1,
            int(math.ceil(real_cutoff / float(h))) + 2,
        )
        for h in heights
    ]
    qij = q[:, None] * q[None, :]
    idx = np.arange(n_atoms)
    for nx in ranges[0]:
        for ny in ranges[1]:
            for nz in ranges[2]:
                shift = np.array([nx, ny, nz], dtype=np.float64) @ H
                disp = wrapped[:, None, :] - wrapped[None, :, :] + shift
                r2 = np.sum(disp * disp, axis=-1)
                mask = (r2 > 0.0) & (r2 < cutoff2)
                if nx == 0 and ny == 0 and nz == 0:
                    mask = mask & (idx[:, None] != idx[None, :])
                if not np.any(mask):
                    continue
                safe_r2 = np.where(mask, r2, 1.0)
                dist = np.sqrt(safe_r2)
                erfc_val = erfc(alpha * dist)
                e_real += 0.5 * float(
                    np.sum(np.where(mask, coulomb_constant * qij * erfc_val / dist, 0.0))
                )
                scalar = np.where(
                    mask,
                    coulomb_constant
                    * qij
                    * (
                        erfc_val / (safe_r2 * dist)
                        + two_alpha_over_sqrt_pi * np.exp(-(alpha * alpha) * safe_r2) / safe_r2
                    ),
                    0.0,
                )
                f_real += np.sum(scalar[:, :, None] * disp, axis=1)

    # Reciprocal-space sum over integer lattice vectors m in [-k_max, k_max]^3 \ {0}
    m_grid = np.arange(-k_max, k_max + 1, dtype=np.float64)
    mx_g, my_g, mz_g = np.meshgrid(m_grid, m_grid, m_grid, indexing="ij")
    m_vecs = np.stack([mx_g.ravel(), my_g.ravel(), mz_g.ravel()], axis=-1)
    m_vecs = m_vecs[np.any(m_vecs != 0.0, axis=1)]
    k_vecs = 2.0 * math.pi * (m_vecs @ inv_H.T)
    k2 = np.sum(k_vecs * k_vecs, axis=1)
    coeff = (
        coulomb_constant
        * (2.0 * math.pi / volume)
        * np.exp(-k2 / (4.0 * alpha * alpha))
        / k2
    )
    phase = wrapped @ k_vecs.T
    cos_p = np.cos(phase)
    sin_p = np.sin(phase)
    re_s = q @ cos_p
    im_s = q @ sin_p
    e_rec = float(np.sum(coeff * (re_s * re_s + im_s * im_s)))
    # F_i = -dE_rec/dr_i = 2 * q_i * sum_k coeff(k) * k * (sin(k.r_i) Re(S) - cos(k.r_i) Im(S))
    pref = 2.0 * coeff
    force_weight = sin_p * (pref * re_s)[None, :] - cos_p * (pref * im_s)[None, :]
    f_rec = q[:, None] * (force_weight @ k_vecs)

    e_self = -coulomb_constant * alpha / math.sqrt(math.pi) * float(np.sum(q * q))
    q_net = float(np.sum(q))
    e_bg = -coulomb_constant * math.pi / (2.0 * volume * alpha * alpha) * q_net * q_net
    return e_real + e_rec + e_self + e_bg, f_real + f_rec


@pytest.mark.parametrize(
    ("cell_name", "cell_matrix"),
    [
        ("skewed", _skewed_cell_matrix()),
        ("truncated_octahedron", _truncated_octahedron_matrix(14.0)),
        ("rhombic_dodecahedron", _rhombic_dodecahedron_matrix(14.0)),
    ],
)
@pytest.mark.parametrize("charged", [False, True])
def test_triclinic_pme_matches_exact_triclinic_ewald(
    cell_name: str,
    cell_matrix: np.ndarray,
    charged: bool,
):
    """Verify general triclinic PME matches exact Ewald on skewed and Wigner-Seitz cells."""

    del cell_name
    rng = np.random.default_rng(19)
    frac = rng.uniform(0.05, 0.95, size=(8, 3))
    pos = frac @ cell_matrix
    charges = (
        np.array([0.8, -0.5, 0.4, -0.7, 0.3, -0.3, 0.6, -0.2], dtype=np.float64)
        if charged
        else np.array([0.8, -0.5, 0.4, -0.7, 0.3, -0.3, 0.6, -0.6], dtype=np.float64)
    )
    alpha = 0.40
    cutoff = 4.5
    ewald_e, ewald_f = _exact_triclinic_ewald_fp64(
        pos,
        charges,
        cell_matrix,
        alpha=alpha,
        real_cutoff=cutoff,
        k_max=9,
    )

    cell = Cell.triclinic(cell_matrix.astype(np.float32))
    config = PMEConfig(
        mesh_shape=(32, 32, 32),
        alpha=alpha,
        real_cutoff=cutoff,
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma" if charged else "reject_non_neutral",
    )
    plan = PMEExecutionPlan(cell, config=config)
    pme_e, pme_f, components = pme_coulomb_energy_forces(
        mx.array(pos.astype(np.float32)),
        mx.array(charges.astype(np.float32)),
        cell,
        config=config,
        plan=plan,
    )
    dir_e, dir_f = pme_coulomb_direct_space_energy_forces(
        mx.array(pos.astype(np.float32)),
        mx.array(charges.astype(np.float32)),
        cell,
        config=config,
        plan=plan,
    )
    rec_e, rec_f = pme_coulomb_reciprocal_space_energy_forces(
        mx.array(pos.astype(np.float32)),
        mx.array(charges.astype(np.float32)),
        cell,
        config=config,
        plan=plan,
    )
    mx.eval(pme_e, pme_f, dir_e, dir_f, rec_e, rec_f)

    assert plan.reuse_count == 3
    np.testing.assert_allclose(float(np.asarray(pme_e)), ewald_e, rtol=1e-5, atol=2e-5)
    np.testing.assert_allclose(np.asarray(pme_f, dtype=np.float64), ewald_f, rtol=1e-4, atol=2e-5)
    np.testing.assert_allclose(
        float(np.asarray(dir_e + rec_e)),
        float(np.asarray(pme_e)),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(dir_f + rec_f),
        np.asarray(pme_f),
        atol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(pme_f).sum(axis=0), np.zeros(3), atol=1e-5)
    assert components["diagnostics"].volume == pytest.approx(
        float(np.linalg.det(cell_matrix)),
        rel=1e-5,
    )


def test_perpendicular_height_minimum_image_gate_rejects_naive_edge_length_cutoff():
    """Cutoff must satisfy r_cut < 0.5 * min(h_a, h_b, h_c), not naive min(|a|, |b|, |c|)."""

    # Edge lengths are all 12.0 A, but the 41.8 deg tilt reduces perpendicular height to 8.0 A.
    # Naive 0.5 * min(|a|,|b|,|c|) = 6.0 A, whereas exact 0.5 * min(h) = 4.0 A.
    sin_theta = 8.0 / 12.0
    cos_theta = math.sqrt(1.0 - sin_theta * sin_theta)
    skewed_matrix = np.array(
        [
            [12.0, 0.0, 0.0],
            [12.0 * cos_theta, 12.0 * sin_theta, 0.0],
            [0.0, 0.0, 12.0],
        ],
        dtype=np.float64,
    )
    cell = Cell.triclinic(skewed_matrix.astype(np.float32))
    heights = np.asarray(cell.perpendicular_heights, dtype=np.float64)
    np.testing.assert_allclose(
        np.asarray(cell.lengths, dtype=np.float64),
        [12.0, 12.0, 12.0],
        rtol=1e-5,
    )
    np.testing.assert_allclose(heights, [8.0, 8.0, 12.0], rtol=1e-5)

    invalid_cfg = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=5.0)
    valid_cfg = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=3.5)

    bad_policy = pme_direct_space_policy_report(cell, config=invalid_cfg)
    good_policy = pme_direct_space_policy_report(cell, config=valid_cfg)
    assert bad_policy["minimum_image_safe"] is False
    assert good_policy["minimum_image_safe"] is True

    bad_readiness = pme_readiness_report(
        atom_count=4,
        charges=np.zeros((4,), dtype=np.float32),
        cell_lengths=np.asarray(cell.lengths, dtype=np.float32),
        cell_matrix=skewed_matrix.astype(np.float32),
        config=invalid_cfg,
        nonbonded_cutoff=5.0,
        exclusion_count=0,
        one_four_count=0,
        explicit_exception_count=0,
    )
    good_readiness = pme_readiness_report(
        atom_count=4,
        charges=np.zeros((4,), dtype=np.float32),
        cell_lengths=np.asarray(cell.lengths, dtype=np.float32),
        cell_matrix=skewed_matrix.astype(np.float32),
        config=valid_cfg,
        nonbonded_cutoff=3.5,
        exclusion_count=0,
        one_four_count=0,
        explicit_exception_count=0,
    )
    assert bad_readiness["status"] == "blocked"
    assert bad_readiness["checks"]["minimum_image_cutoff"] is False
    assert good_readiness["status"] == "ready"
    assert good_readiness["checks"]["minimum_image_cutoff"] is True

    # Artifact validation lifts the orthorhombic-only gate for PME while keeping
    # ewald_reference orthorhombic-only.
    base_meta = {"compatibility_report": {"electrostatics": "pme"}}
    base_arrays = {
        "cell_matrix": skewed_matrix.astype(np.float32),
        "charges": np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float32),
        "pme_mesh_shape": np.array([16, 16, 16], dtype=np.int32),
        "pme_alpha": np.array([0.35], dtype=np.float32),
        "pme_assignment_order": np.array([4], dtype=np.int32),
        "pme_charge_tolerance": np.array([1.0e-5], dtype=np.float32),
        "pme_deconvolve_assignment": np.array([True], dtype=bool),
    }
    _validate_electrostatics_arrays(
        base_meta,
        {**base_arrays, "pme_real_cutoff": np.array([3.5], dtype=np.float32)},
    )
    with pytest.raises(MLXCompatibilityError, match="orthorhombic"):
        _validate_electrostatics_arrays(
            {"compatibility_report": {"electrostatics": "ewald_reference"}},
            base_arrays,
        )

    # Dynamic-cell cutoff guard in md.py enforces exact perpendicular height.
    nb_invalid = NonbondedPotential(
        sigma=[1.0] * 4,
        epsilon=[0.1] * 4,
        charges=[0.5, -0.5, 0.5, -0.5],
        cutoff=5.0,
        electrostatics="pme",
        pme_config=invalid_cfg,
    )
    with pytest.raises(ValueError, match="perpendicular cell height"):
        _validate_dynamic_cell_cutoffs((nb_invalid,), cell, neighbor_manager=None)


def test_triclinic_pme_plan_mismatch_and_runtime_auto_binding():
    """Verify PMEExecutionPlan fingerprints triclinic matrices and MD auto-binds them."""

    H1 = _skewed_cell_matrix()
    H2 = H1.copy()
    H2[1, 0] += 0.5
    cell1 = Cell.triclinic(H1.astype(np.float32))
    cell2 = Cell.triclinic(H2.astype(np.float32))
    cfg = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=4.5, assignment_order=4)
    plan1 = PMEExecutionPlan(cell1, config=cfg)

    with pytest.raises(PMEPlanMismatchError) as exc:
        plan1.validate(cell2, config=cfg)
    assert "cell_matrix" in exc.value.mismatches

    nb = NonbondedPotential(
        sigma=[1.0] * 4,
        epsilon=[0.1] * 4,
        charges=[0.5, -0.5, 0.5, -0.5],
        cutoff=4.5,
        electrostatics="pme",
        pme_config=cfg,
    )
    bound = _auto_bind_pme_force_terms((nb,), cell1)
    assert bound[0].pme_plan is not None
    assert bound[0].pme_plan.fingerprint == plan1.fingerprint

    rebound = _auto_bind_pme_force_terms(bound, cell2)
    assert rebound[0].pme_plan is not None
    assert rebound[0].pme_plan.fingerprint != plan1.fingerprint

    # Triclinic NVE integration auto-binds PME plan and runs cleanly with periodic_cell_list.
    pos = np.array(
        [[1.0, 1.0, 1.0], [3.5, 1.2, 1.1], [2.0, 4.0, 5.0], [6.5, 5.5, 6.2]],
        dtype=np.float32,
    )
    vel = np.zeros_like(pos)
    mgr = NeighborListManager(cell1, cutoff=4.5, skin=0.5, backend="periodic_cell_list")
    res = simulate_nve(
        pos,
        vel,
        cell=cell1,
        force_terms=(nb,),
        neighbor_manager=mgr,
        config=SimulationConfig(
            dt=0.001,
            steps=2,
            sample_interval=1,
            pressure_diagnostics=True,
            pressure_virial_mode="analytic",
        ),
    )
    assert np.all(np.isfinite(np.asarray(res.virial_tensor)))
    assert np.all(np.isfinite(np.asarray(res.pressure_tensor)))
    # Verify non-zero off-diagonal virial components are preserved.
    w0 = np.asarray(res.virial_tensor[0], dtype=np.float64)
    assert np.max(np.abs(w0 - np.diag(np.diag(w0)))) > 1e-4


@pytest.mark.parametrize(
    ("cell_name", "cell_matrix"),
    [
        ("skewed", _skewed_cell_matrix()),
        ("truncated_octahedron", _truncated_octahedron_matrix(14.0)),
        ("rhombic_dodecahedron", _rhombic_dodecahedron_matrix(14.0)),
    ],
)
@pytest.mark.parametrize("charged", [False, True])
def test_full_3x3_analytic_pme_virial_matches_central_fd_fp64_and_fp32(
    cell_name: str,
    cell_matrix: np.ndarray,
    charged: bool,
):
    """Verify all 6 unique 3x3 virial components against central FD in FP64 (<= 1e-6) and FP32."""

    del cell_name
    rng = np.random.default_rng(31)
    frac = rng.uniform(0.08, 0.92, size=(10, 3))
    pos = frac @ cell_matrix
    charges = (
        np.array([0.8, -0.5, 0.4, -0.7, 0.3, -0.3, 0.6, -0.6, 0.2, 0.4], dtype=np.float64)
        if charged
        else np.array([0.8, -0.5, 0.4, -0.7, 0.3, -0.3, 0.6, -0.6, 0.2, -0.2], dtype=np.float64)
    )
    cfg = PMEConfig(
        mesh_shape=(16, 16, 16),
        alpha=0.35,
        real_cutoff=4.6,
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma" if charged else "reject_non_neutral",
    )

    e64, f64, w64, comps64 = pme_coulomb_energy_forces_virial(
        pos,
        charges,
        cell_matrix,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        config=cfg,
        precision="float64",
    )

    eps = 1.0e-6
    fd_w = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[a, b] = eps
            e_plus, _, _, _ = pme_coulomb_energy_forces_virial(
                pos @ (np.eye(3) + delta),
                charges,
                cell_matrix @ (np.eye(3) + delta),
                coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
                config=cfg,
                precision="float64",
            )
            e_minus, _, _, _ = pme_coulomb_energy_forces_virial(
                pos @ (np.eye(3) - delta),
                charges,
                cell_matrix @ (np.eye(3) - delta),
                coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
                config=cfg,
                precision="float64",
            )
            fd_w[a, b] = -(e_plus - e_minus) / (2.0 * eps)

    # Verify exact symmetry and all 6 unique components (xx, yy, zz, xy, xz, yz) to <= 1e-6.
    np.testing.assert_allclose(w64, w64.T, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(w64, fd_w, rtol=1e-6, atol=1e-6)
    if charged:
        assert abs(float(comps64["coulomb_background"])) > 1.0
        np.testing.assert_allclose(
            np.asarray(comps64["virial_background"]),
            float(comps64["coulomb_background"]) * np.eye(3),
            atol=1e-12,
        )
    offdiag_max = float(np.max(np.abs(w64 - np.diag(np.diag(w64)))))
    assert offdiag_max > 1.0

    # Tight FP32 MLX parity against FP64.
    cell_f32 = Cell.triclinic(cell_matrix.astype(np.float32))
    e32, f32, w32, _ = pme_coulomb_energy_forces_virial(
        mx.array(pos.astype(np.float32)),
        mx.array(charges.astype(np.float32)),
        cell_f32,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        config=cfg,
        precision="float32",
    )
    mx.eval(e32, f32, w32)
    np.testing.assert_allclose(float(np.asarray(e32)), e64, rtol=2e-5, atol=1e-3)
    np.testing.assert_allclose(np.asarray(f32, dtype=np.float64), f64, rtol=2e-5, atol=1e-3)
    np.testing.assert_allclose(np.asarray(w32, dtype=np.float64), w64, rtol=2e-5, atol=1e-3)


@pytest.mark.parametrize("use_molecules", [False, True])
def test_nonbonded_full_3x3_triclinic_virial_with_exclusions_exceptions_lrc_and_plasma(
    use_molecules: bool,
):
    """Verify full NonbondedPotential 3x3 virial (LJ + PME + exclusions + 1-4 + LRC + plasma)."""

    H = _skewed_cell_matrix()
    cell = Cell.triclinic(H.astype(np.float32))
    # Two 4-atom molecules inside the skewed box with exclusions, 1-4s, and explicit exceptions.
    pos_np = np.array(
        [
            [2.0, 2.0, 2.0],
            [3.1, 2.2, 2.1],
            [4.0, 3.1, 2.4],
            [4.9, 3.4, 3.3],
            [8.2, 7.1, 6.4],
            [9.3, 7.4, 6.7],
            [10.1, 8.3, 7.2],
            [11.0, 8.6, 8.0],
        ],
        dtype=np.float32,
    )
    positions = mx.array(pos_np, dtype=mx.float32)
    charges = np.array([0.4, -0.3, 0.25, -0.15, -0.35, 0.45, -0.2, 0.3], dtype=np.float32)
    sigma = np.array([3.2, 2.9, 3.1, 2.8, 3.0, 3.3, 2.9, 3.1], dtype=np.float32)
    epsilon = np.array([0.4, 0.3, 0.35, 0.25, 0.45, 0.35, 0.3, 0.28], dtype=np.float32)
    topology = Topology.from_sequences(
        n_atoms=8,
        bonds=[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)],
        exclusions=[(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (4, 5), (5, 6), (6, 7), (4, 6), (5, 7)],
        one_four_pairs=[(0, 3), (4, 7)],
    )
    pme_cfg = PMEConfig(
        mesh_shape=(16, 16, 16),
        alpha=0.35,
        real_cutoff=4.8,
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma",
    )
    nb = NonbondedPotential(
        sigma=sigma,
        epsilon=epsilon,
        charges=charges,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=4.8,
        lj_shift=True,
        lj_one_four_scale=0.5,
        coulomb_one_four_scale=0.8333,
        exception_pairs=[(0, 4)],
        exception_charge_products=[0.05],
        exception_sigma=[3.0],
        exception_epsilon=[0.2],
        electrostatics="pme",
        pme_config=pme_cfg,
        topology=topology,
        use_dispersion_correction=True,
    ).bind_pme_plan(cell)
    bond = HarmonicBondPotential(
        [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)],
        k=200.0,
        length=1.2,
    )
    molecule_ids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32) if use_molecules else None
    masses = mx.ones((8,), dtype=mx.float32)

    pairs = build_neighbor_list(
        positions,
        cell,
        cutoff=4.8,
        skin=0.5,
        backend="periodic_cell_list",
    ).pairs
    e_efv, f_efv, w_efv = nb.energy_forces_virial(
        positions,
        cell,
        pairs,
        masses=masses,
        molecule_ids=molecule_ids,
    )
    w_combined = analytic_configurational_virial_tensor(
        positions,
        f_efv,
        (bond, nb),
        cell=cell,
        pairs=pairs,
        masses=masses,
        molecule_ids=molecule_ids,
    )
    mx.eval(e_efv, f_efv, w_efv, w_combined)

    # Central FD of homogeneous (or rigid-molecular) strain H -> H (I + eps).
    eps = 2.0e-3
    fd_w = np.zeros((3, 3), dtype=np.float64)
    if use_molecules:
        mol_centers = np.zeros((2, 3), dtype=np.float64)
        mol_centers[0] = pos_np[:4].astype(np.float64).mean(axis=0)
        mol_centers[1] = pos_np[4:].astype(np.float64).mean(axis=0)
        centers_by_atom = mol_centers[molecule_ids]
    for a in range(3):
        for b in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[a, b] = eps
            energies = []
            for sign in (1.0, -1.0):
                H_s = H @ (np.eye(3) + sign * delta)
                cell_s = Cell.triclinic(H_s.astype(np.float32))
                if use_molecules:
                    pos_s = pos_np.astype(np.float64) + sign * (centers_by_atom @ delta)
                else:
                    pos_s = pos_np.astype(np.float64) @ (np.eye(3) + sign * delta)
                pos_s_mx = mx.array(pos_s.astype(np.float32))
                e_nb, _ = nb.bind_pme_plan(cell_s).energy_forces(pos_s_mx, cell_s, pairs)
                e_bd, _ = bond.energy_forces(pos_s_mx, cell_s)
                energies.append(float(np.asarray(e_nb + e_bd)))
            fd_w[a, b] = -(energies[0] - energies[1]) / (2.0 * eps)

    w_comb_np = np.asarray(w_combined, dtype=np.float64)
    np.testing.assert_allclose(w_comb_np, fd_w, rtol=5e-3, atol=5e-2)
    if not use_molecules:
        w_efv_np = np.asarray(w_efv, dtype=np.float64)
        np.testing.assert_allclose(w_efv_np, w_efv_np.T, rtol=0.0, atol=1e-4)
        assert float(np.max(np.abs(w_efv_np - np.diag(np.diag(w_efv_np))))) > 0.5


@pytest.mark.gpu
def test_triclinic_pme_and_3x3_virial_metal_matches_cpu(monkeypatch):
    """Verify triclinic PME energy, forces, and 3x3 virial on Metal match CPU."""

    H = _truncated_octahedron_matrix(14.0)
    rng = np.random.default_rng(41)
    pos_np = (rng.uniform(0.08, 0.92, size=(12, 3)) @ H).astype(np.float32)
    q_np = np.array(
        [0.7, -0.4, 0.3, -0.6, 0.5, -0.5, 0.2, -0.2, 0.4, -0.4, 0.6, -0.3],
        dtype=np.float32,
    )
    cfg = PMEConfig(
        mesh_shape=(16, 16, 16),
        alpha=0.35,
        real_cutoff=4.5,
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma",
    )

    cell_cpu = Cell.triclinic(H.astype(np.float32))
    e_cpu, f_cpu, w_cpu, _ = pme_coulomb_energy_forces_virial(
        mx.array(pos_np),
        mx.array(q_np),
        cell_cpu,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        config=cfg,
    )
    mx.eval(e_cpu, f_cpu, w_cpu)
    e_cpu_val = float(np.asarray(e_cpu))
    f_cpu_np = np.asarray(f_cpu, dtype=np.float64)
    w_cpu_np = np.asarray(w_cpu, dtype=np.float64)

    with metal_device(monkeypatch):
        cell_gpu = Cell.triclinic(H.astype(np.float32))
        e_gpu, f_gpu, w_gpu, _ = pme_coulomb_energy_forces_virial(
            mx.array(pos_np),
            mx.array(q_np),
            cell_gpu,
            coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            config=cfg,
        )
        mx.eval(e_gpu, f_gpu, w_gpu)
        e_gpu_val = float(np.asarray(e_gpu))
        f_gpu_np = np.asarray(f_gpu, dtype=np.float64)
        w_gpu_np = np.asarray(w_gpu, dtype=np.float64)

    np.testing.assert_allclose(e_gpu_val, e_cpu_val, rtol=1e-5, atol=5e-4)
    np.testing.assert_allclose(f_gpu_np, f_cpu_np, rtol=1e-4, atol=5e-4)
    np.testing.assert_allclose(w_gpu_np, w_cpu_np, rtol=1e-4, atol=5e-4)


def test_rfftn_reciprocal_virial_matches_fftn_on_even_nyquist_planes():
    """Verify rfftn Nyquist conjugate averaging matches full fftn on off-diagonals."""

    from mlx_atomistic.pme import (
        _reciprocal_virial_tensor_from_rho_hat_mx,
        assign_charges_bspline,
    )

    rng = np.random.default_rng(123)
    pos = mx.array(rng.uniform(0.0, 10.0, size=(12, 3)).astype(np.float32))
    q_np = rng.normal(size=12)
    q_np -= q_np.mean()
    charges = mx.array(q_np.astype(np.float32))
    cell = Cell.orthorhombic([10.0, 11.0, 12.0])

    for mesh in [(8, 8, 8), (8, 7, 8), (6, 8, 10)]:
        cfg = PMEConfig(mesh_shape=mesh, alpha=0.8, real_cutoff=4.0, assignment_order=5)
        plan = PMEExecutionPlan.build(cell, config=cfg, coulomb_constant=1.0)
        grid = assign_charges_bspline(pos, charges, cell, mesh, assignment_order=5)
        w_full = np.asarray(
            _reciprocal_virial_tensor_from_rho_hat_mx(
                mx.fft.fftn(grid),
                influence=plan.influence,
                wavevectors=plan.wavevectors,
                alpha=cfg.alpha,
                mesh_shape=mesh,
            ),
            dtype=np.float64,
        )
        w_rfft = np.asarray(
            _reciprocal_virial_tensor_from_rho_hat_mx(
                mx.fft.rfftn(grid),
                influence=plan.influence,
                wavevectors=plan.wavevectors,
                alpha=cfg.alpha,
                mesh_shape=mesh,
            ),
            dtype=np.float64,
        )
        np.testing.assert_allclose(w_rfft, w_full, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(w_rfft, w_rfft.T, rtol=0.0, atol=1e-6)


def test_pme_coulomb_strain_energy_full_strain_virial_orthorhombic_off_diagonals():
    """Verify full_strain_virial on orthorhombic pme_coulomb_strain_energy keeps shear terms."""

    from mlx_atomistic.nonbonded import full_strain_virial
    from mlx_atomistic.pme import pme_coulomb_strain_energy

    rng = np.random.default_rng(77)
    pos = mx.array(rng.uniform(0.5, 9.5, size=(10, 3)).astype(np.float32))
    q_np = rng.normal(size=10)
    q_np -= q_np.mean()
    charges = mx.array(q_np.astype(np.float32))
    cell = Cell.orthorhombic([10.0, 10.0, 10.0])
    cfg = PMEConfig(mesh_shape=(8, 8, 8), alpha=0.5, real_cutoff=4.0, assignment_order=4)

    pairs = build_neighbor_list(
        pos,
        cell,
        cutoff=4.0,
        skin=0.5,
        backend="mlx_dense_pairs",
    ).pairs
    _, _, w_closed, _ = pme_coulomb_energy_forces_virial(
        pos,
        charges,
        cell,
        coulomb_constant=1.0,
        config=cfg,
        direct_space_pairs=pairs,
    )
    w_strain = full_strain_virial(
        pos,
        cell,
        lambda strained_pos, strained_cell: pme_coulomb_strain_energy(
            strained_pos,
            charges,
            strained_cell,
            coulomb_constant=1.0,
            config=cfg,
            direct_space_pairs=pairs,
        ),
        masses=None,
        molecule_ids=None,
    )
    w_closed_np = np.asarray(w_closed, dtype=np.float64)
    w_strain_np = np.asarray(w_strain, dtype=np.float64)
    np.testing.assert_allclose(w_strain_np, w_strain_np.T, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(w_strain_np, w_closed_np, rtol=2e-5, atol=2e-5)


def test_pme_energy_forces_virial_plan_reuse_count_increments_once():
    """Verify reusing a PMEExecutionPlan increments reuse_count once per evaluation."""

    cell = Cell.triclinic(_skewed_cell_matrix().astype(np.float32))
    cfg = PMEConfig(mesh_shape=(12, 12, 12), alpha=0.35, real_cutoff=4.5, assignment_order=4)
    plan = PMEExecutionPlan.build(cell, config=cfg, coulomb_constant=1.0)
    pos = mx.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=mx.float32)
    charges = mx.array([0.5, -0.5], dtype=mx.float32)

    assert plan.reuse_count == 0
    pme_coulomb_energy_forces_virial(pos, charges, cell, config=cfg, plan=plan)
    assert plan.reuse_count == 1
    pme_coulomb_energy_forces_virial(pos, charges, cell, config=cfg, plan=plan)
    assert plan.reuse_count == 2


def test_triclinic_force_binding_declines_orthorhombic_metal_sparse_path():
    """Verify triclinic PME cells decline the orthorhombic-only Metal force binding."""

    # Right-handed rotated triclinic box with zero diagonal entry in row 0.
    H_rot = np.array(
        [
            [0.0, 12.0, 0.0],
            [-12.0, 2.0, 0.0],
            [0.0, 0.0, 12.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(H_rot)
    cfg = PMEConfig(mesh_shape=(12, 12, 12), alpha=0.35, real_cutoff=4.5, assignment_order=4)
    topology = Topology.from_sequences(n_atoms=4, bonds=[(0, 1)], exclusions=[(0, 1)])
    nb = NonbondedPotential(
        sigma=[3.0] * 4,
        epsilon=[0.2] * 4,
        charges=[0.5, -0.5, 0.5, -0.5],
        cutoff=4.5,
        electrostatics="pme",
        pme_config=cfg,
        topology=topology,
    ).bind_pme_plan(cell)
    pairs = mx.array([[0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=mx.int32)
    assert nb._prepare_force_binding(cell, pairs) is NotImplemented


@pytest.mark.gpu
def test_triclinic_pme_nve_with_exclusions_metal_matches_cpu(monkeypatch):
    """Verify triclinic PME NVE with exclusions, 1-4s, and exceptions on Metal matches CPU."""

    H_rot = np.array(
        [
            [0.0, 12.0, 0.0],
            [-12.0, 2.5, 0.0],
            [0.5, 0.0, 12.0],
        ],
        dtype=np.float32,
    )
    pos_np = np.array(
        [
            [2.0, 2.0, 2.0],
            [3.1, 2.2, 2.1],
            [4.0, 3.1, 2.4],
            [4.9, 3.4, 3.3],
            [-5.2, 6.1, 6.4],
            [-4.1, 6.4, 6.7],
        ],
        dtype=np.float32,
    )
    vel_np = np.array(
        [
            [0.1, -0.05, 0.02],
            [-0.1, 0.05, -0.02],
            [0.03, 0.04, -0.01],
            [-0.03, -0.04, 0.01],
            [0.02, -0.02, 0.03],
            [-0.02, 0.02, -0.03],
        ],
        dtype=np.float32,
    )
    topology = Topology.from_sequences(
        n_atoms=6,
        bonds=[(0, 1), (1, 2), (2, 3), (4, 5)],
        exclusions=[(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (4, 5)],
        one_four_pairs=[(0, 3)],
    )
    cfg = PMEConfig(
        mesh_shape=(16, 16, 16),
        alpha=0.35,
        real_cutoff=4.5,
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma",
    )

    def _run_once():
        cell = Cell.triclinic(H_rot)
        nb = NonbondedPotential(
            sigma=[3.0, 2.9, 3.1, 2.8, 3.0, 3.2],
            epsilon=[0.3, 0.25, 0.35, 0.2, 0.3, 0.28],
            charges=[0.4, -0.3, 0.25, -0.15, -0.35, 0.35],
            coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            cutoff=4.5,
            lj_shift=True,
            lj_one_four_scale=0.5,
            coulomb_one_four_scale=0.8333,
            exception_pairs=[(0, 4)],
            exception_charge_products=[0.04],
            exception_sigma=[3.0],
            exception_epsilon=[0.18],
            electrostatics="pme",
            pme_config=cfg,
            topology=topology,
            use_dispersion_correction=True,
        ).bind_pme_plan(cell)
        mgr = NeighborListManager(cell, cutoff=4.5, skin=0.5, backend="periodic_cell_list")
        res = simulate_nve(
            pos_np,
            vel_np,
            cell=cell,
            force_terms=(nb,),
            neighbor_manager=mgr,
            config=SimulationConfig(
                dt=0.001,
                steps=3,
                sample_interval=1,
                diagnostic_interval=1,
                pressure_diagnostics=True,
                pressure_virial_mode="analytic",
            ),
        )
        return (
            np.asarray(res.final_state.positions, dtype=np.float64),
            np.asarray(res.final_state.forces, dtype=np.float64),
            np.asarray(res.virial_tensor, dtype=np.float64),
        )

    cpu_pos, cpu_forces, cpu_virial = _run_once()
    with metal_device(monkeypatch):
        gpu_pos, gpu_forces, gpu_virial = _run_once()

    assert np.all(np.isfinite(gpu_pos))
    assert np.all(np.isfinite(gpu_forces))
    assert np.all(np.isfinite(gpu_virial))
    np.testing.assert_allclose(gpu_pos, cpu_pos, rtol=1e-5, atol=5e-5)
    np.testing.assert_allclose(gpu_forces, cpu_forces, rtol=2e-4, atol=1e-3)
    np.testing.assert_allclose(gpu_virial, cpu_virial, rtol=2e-4, atol=2e-3)


@pytest.mark.gpu
def test_orthorhombic_order5_pme_full_3x3_virial_diagnostics_metal_matches_cpu(monkeypatch):
    """Verify Metal fused orthorhombic order-5 PME 3x3 virial matches CPU on all 9 entries."""

    pos_np = np.array(
        [
            [1.2, 2.1, 1.8],
            [2.3, 2.4, 2.0],
            [3.1, 3.2, 2.6],
            [4.0, 3.6, 3.4],
            [6.4, 5.2, 4.7],
            [7.5, 5.6, 5.1],
            [8.2, 6.4, 5.9],
            [9.1, 6.8, 6.7],
        ],
        dtype=np.float32,
    )
    vel_np = np.zeros_like(pos_np)
    molecule_ids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    topology = Topology.from_sequences(
        n_atoms=8,
        bonds=[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)],
        exclusions=[(0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (4, 5), (5, 6), (6, 7), (4, 6), (5, 7)],
        one_four_pairs=[(0, 3), (4, 7)],
    )
    cfg = PMEConfig(
        mesh_shape=(16, 16, 16),
        alpha=0.38,
        real_cutoff=4.5,
        assignment_order=5,
        background_policy="uniform_neutralizing_plasma",
    )

    def _build_term(cell: Cell) -> NonbondedPotential:
        return NonbondedPotential(
            sigma=[3.1, 2.9, 3.0, 2.8, 3.2, 3.0, 2.9, 3.1],
            epsilon=[0.35, 0.3, 0.32, 0.25, 0.4, 0.35, 0.3, 0.28],
            charges=[0.4, -0.3, 0.25, -0.15, -0.35, 0.45, -0.2, 0.3],
            coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            cutoff=4.5,
            lj_shift=False,
            lj_one_four_scale=0.5,
            coulomb_one_four_scale=0.8333,
            exception_pairs=[(0, 4)],
            exception_charge_products=[0.05],
            exception_sigma=[3.0],
            exception_epsilon=[0.2],
            electrostatics="pme",
            pme_config=cfg,
            topology=topology,
            use_dispersion_correction=True,
        ).bind_pme_plan(cell)

    def _run_once():
        cell = Cell.orthorhombic([11.0, 11.5, 12.0])
        nb = _build_term(cell)
        mgr = NeighborListManager(cell, cutoff=4.5, skin=0.4, backend="mlx_cell_pairs")
        res = simulate_nve(
            pos_np,
            vel_np,
            cell=cell,
            force_terms=(nb,),
            neighbor_manager=mgr,
            config=SimulationConfig(
                dt=0.001,
                steps=2,
                sample_interval=1,
                diagnostic_interval=1,
                pressure_diagnostics=True,
                pressure_virial_mode="analytic",
            ),
        )
        pairs = build_neighbor_list(
            mx.array(pos_np),
            cell,
            cutoff=4.5,
            skin=0.4,
            backend="mlx_cell_pairs",
        ).interactions
        mol_fused = nb._runtime_energy_forces_with_components_virial(
            mx.array(pos_np),
            cell,
            pairs,
            masses=mx.ones((8,), dtype=mx.float32),
            molecule_ids=molecule_ids,
        )
        if mol_fused is NotImplemented:
            mol_virial = nb.analytic_virial_tensor(
                mx.array(pos_np),
                cell=cell,
                pairs=pairs,
                masses=mx.ones((8,), dtype=mx.float32),
                molecule_ids=molecule_ids,
            )
            used_fused = False
        else:
            mol_virial = mol_fused[3]
            used_fused = True
        return (
            np.asarray(res.virial_tensor, dtype=np.float64),
            np.asarray(res.pressure_tensor, dtype=np.float64),
            np.asarray(mol_virial, dtype=np.float64),
            used_fused,
        )

    cpu_virial, cpu_pressure, cpu_mol_virial, cpu_used_fused = _run_once()
    with metal_device(monkeypatch):
        gpu_virial, gpu_pressure, gpu_mol_virial, gpu_used_fused = _run_once()

    assert not cpu_used_fused
    assert gpu_used_fused
    # Verify non-trivial off-diagonals exist and Metal matches CPU across all 9 components.
    offdiag = cpu_virial[0] - np.diag(np.diag(cpu_virial[0]))
    assert float(np.max(np.abs(offdiag))) > 1.0
    np.testing.assert_allclose(gpu_virial, cpu_virial, rtol=1e-3, atol=5e-2)
    np.testing.assert_allclose(gpu_pressure, cpu_pressure, rtol=1e-3, atol=5e-4)
    mol_offdiag = cpu_mol_virial - np.diag(np.diag(cpu_mol_virial))
    assert float(np.max(np.abs(mol_offdiag))) > 1.0
    np.testing.assert_allclose(gpu_mol_virial, cpu_mol_virial, rtol=1e-3, atol=5e-2)
