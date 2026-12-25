"""Unit tests for periodic 3D Ewald electrostatics and compensated QM/MM embedding."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import select_embedding_shell
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.periodic_embedding import (
    build_periodic_compensated_embedding,
    compute_periodic_ewald_potential,
)
from mlx_atomistic.qc.rhf import RHFConfig, run_ri_rhf

_NACL_MADELUNG_EXACT: float = 1.7475645946331822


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


def _dipolar_water_ion_box() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a neutral periodic 24 Bohr cubic box of dipolar waters and Na+/Cl- ions.

    Returns ``(cell_bohr, coords_bohr, charges, group_ids)`` with a clean cavity
    around the origin for the QM water solute and strong long-range dipolar plus
    ionic fields outside the near-field cutoff.
    """

    box_l = 24.0
    cell = np.diag([box_l, box_l, box_l]).astype(np.float64)
    coords: list[np.ndarray] = []
    charges: list[float] = []
    groups: list[int] = []
    gid = 0

    oh_len = 1.81
    half_angle = math.radians(52.26)
    h1_local = np.array([oh_len * math.sin(half_angle), oh_len * math.cos(half_angle), 0.0])
    h2_local = np.array([-oh_len * math.sin(half_angle), oh_len * math.cos(half_angle), 0.0])

    # Place 26 water molecules on a 3x3x3 grid skipping the origin (QM cavity).
    grid_vals = (-8.0, 0.0, 8.0)
    for ix, gx in enumerate(grid_vals):
        for iy, gy in enumerate(grid_vals):
            for iz, gz in enumerate(grid_vals):
                if ix == 1 and iy == 1 and iz == 1:
                    continue
                center = np.array([gx, gy, gz], dtype=np.float64)
                # Slightly tilt each dipole along +z so the lattice has net polarity.
                tilt = 0.25 * (ix - iy)
                c_t, s_t = math.cos(tilt), math.sin(tilt)
                rot = np.array([[c_t, 0.0, s_t], [0.0, 1.0, 0.0], [-s_t, 0.0, c_t]])
                # Rotate water dipole toward +z.
                swap = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
                r_mat = rot @ swap
                o_pos = center
                h1_pos = center + r_mat @ h1_local
                h2_pos = center + r_mat @ h2_local
                coords.extend([o_pos, h1_pos, h2_pos])
                charges.extend([-0.834, 0.417, 0.417])
                groups.extend([gid, gid, gid])
                gid += 1

    # Add an explicit Na+/Cl- counterion pair outside the near-field shell (r ~ 11.5 Bohr).
    coords.append(np.array([10.5, 4.5, 3.0], dtype=np.float64))
    charges.append(1.0)
    groups.append(gid)
    gid += 1

    coords.append(np.array([-10.5, -4.5, -3.0], dtype=np.float64))
    charges.append(-1.0)
    groups.append(gid)

    return (
        cell,
        np.asarray(coords, dtype=np.float64),
        np.asarray(charges, dtype=np.float64),
        np.asarray(groups, dtype=np.int64),
    )


@pytest.mark.parametrize("net_charge_shift", [0.0, 0.35])
@pytest.mark.parametrize(
    "cell",
    [
        np.diag([20.0, 22.0, 24.0]),
        np.array([[18.0, 0.0, 0.0], [4.5, 17.5, 0.0], [3.0, -2.5, 19.0]]),
    ],
    ids=["orthorhombic", "triclinic"],
)
def test_ewald_alpha_invariance_and_field_matches_negative_grad_phi(
    cell: np.ndarray,
    net_charge_shift: float,
) -> None:
    rng = np.random.default_rng(17)
    frac_mm = rng.uniform(0.05, 0.95, size=(14, 3))
    mm_pos = frac_mm @ cell
    mm_q = rng.uniform(-0.8, 0.8, size=14)
    mm_q = mm_q - np.mean(mm_q) + net_charge_shift / 14.0

    probes = np.array(
        [
            [2.1, 3.4, 1.8],
            [7.5, 6.2, 8.9],
            [11.3, 9.1, 5.4],
        ],
        dtype=np.float64,
    )

    res_a = compute_periodic_ewald_potential(
        cell, mm_pos, mm_q, probes, alpha=0.22, ewald_tol=1e-13, backend="cpu"
    )
    res_b = compute_periodic_ewald_potential(
        cell, mm_pos, mm_q, probes, alpha=0.38, ewald_tol=1e-13, backend="cpu"
    )

    assert float(np.max(np.abs(res_a.potential_ha_per_e - res_b.potential_ha_per_e))) < 1e-10
    assert (
        float(
            np.max(
                np.abs(res_a.electric_field_ha_per_e_bohr - res_b.electric_field_ha_per_e_bohr)
            )
        )
        < 1e-10
    )

    # Check periodic translation invariance of probes and MM charges under tinfoil BC.
    shift_vec = np.array([2.0, -1.0, 1.0]) @ cell
    res_shifted = compute_periodic_ewald_potential(
        cell,
        mm_pos + shift_vec[None, :],
        mm_q,
        probes - shift_vec[None, :],
        alpha=0.30,
        ewald_tol=1e-13,
        backend="cpu",
    )
    np.testing.assert_allclose(
        res_shifted.potential_ha_per_e, res_a.potential_ha_per_e, atol=1e-10, rtol=0.0
    )
    np.testing.assert_allclose(
        res_shifted.electric_field_ha_per_e_bohr,
        res_a.electric_field_ha_per_e_bohr,
        atol=1e-10,
        rtol=0.0,
    )

    # Central FD verification of E_field == -grad phi for both tinfoil and vacuum boundaries.
    step = 1e-5
    for boundary in ("tinfoil", "vacuum"):
        res_ref = compute_periodic_ewald_potential(
            cell,
            mm_pos,
            mm_q,
            probes,
            alpha=0.30,
            ewald_tol=1e-13,
            surface_boundary=boundary,
            backend="cpu",
        )
        e_fd = np.zeros_like(probes)
        for axis in range(3):
            p_plus = probes.copy()
            p_minus = probes.copy()
            p_plus[:, axis] += step
            p_minus[:, axis] -= step
            phi_p = compute_periodic_ewald_potential(
                cell,
                mm_pos,
                mm_q,
                p_plus,
                alpha=0.30,
                ewald_tol=1e-13,
                surface_boundary=boundary,
                backend="cpu",
            ).potential_ha_per_e
            phi_m = compute_periodic_ewald_potential(
                cell,
                mm_pos,
                mm_q,
                p_minus,
                alpha=0.30,
                ewald_tol=1e-13,
                surface_boundary=boundary,
                backend="cpu",
            ).potential_ha_per_e
            e_fd[:, axis] = -(phi_p - phi_m) / (2.0 * step)
        assert float(np.max(np.abs(res_ref.electric_field_ha_per_e_bohr - e_fd))) < 1e-9


def test_ewald_nacl_rocksalt_madelung_constant() -> None:
    a = 5.3  # nearest-neighbor Na-Cl spacing in Bohr
    cell = np.diag([2.0 * a, 2.0 * a, 2.0 * a]).astype(np.float64)
    na_coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [a, a, 0.0],
            [a, 0.0, a],
            [0.0, a, a],
        ],
        dtype=np.float64,
    )
    cl_coords = np.array(
        [
            [a, 0.0, 0.0],
            [0.0, a, 0.0],
            [0.0, 0.0, a],
            [a, a, a],
        ],
        dtype=np.float64,
    )
    ion_coords = np.vstack((na_coords, cl_coords))
    ion_charges = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float64)
    probes = np.array([[0.0, 0.0, 0.0], [a, 0.0, 0.0]], dtype=np.float64)

    for alpha in (0.30, 0.50):
        res = compute_periodic_ewald_potential(
            cell,
            ion_coords,
            ion_charges,
            probes,
            alpha=alpha,
            ewald_tol=1e-13,
            backend="cpu",
        )
        madelung_na = -a * float(res.potential_ha_per_e[0])
        madelung_cl = a * float(res.potential_ha_per_e[1])
        assert abs(madelung_na - _NACL_MADELUNG_EXACT) < 1e-8
        assert abs(madelung_cl - _NACL_MADELUNG_EXACT) < 1e-8
        assert float(np.max(np.abs(res.electric_field_ha_per_e_bohr))) < 1e-12


def test_ewald_vacuum_surface_dipole_boundary_consistency() -> None:
    cell = np.diag([16.0, 16.0, 16.0]).astype(np.float64)
    volume = float(np.linalg.det(cell))
    mm_pos = np.array([[0.0, 0.0, 1.2], [0.0, 0.0, -1.2]], dtype=np.float64)
    mm_q = np.array([0.85, -0.85], dtype=np.float64)
    probes = np.array([[3.5, -1.2, 2.7], [-2.1, 4.0, -1.5]], dtype=np.float64)

    res_tin = compute_periodic_ewald_potential(
        cell, mm_pos, mm_q, probes, surface_boundary="tinfoil", backend="cpu"
    )
    res_vac = compute_periodic_ewald_potential(
        cell, mm_pos, mm_q, probes, surface_boundary="vacuum", backend="cpu"
    )
    m_cell = mm_q @ mm_pos
    expected_dphi = (4.0 * math.pi / (3.0 * volume)) * (probes @ m_cell)
    expected_de = np.broadcast_to(
        -(4.0 * math.pi / (3.0 * volume)) * m_cell[None, :],
        probes.shape,
    )
    np.testing.assert_allclose(
        res_vac.potential_ha_per_e - res_tin.potential_ha_per_e,
        expected_dphi,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        res_vac.electric_field_ha_per_e_bohr - res_tin.electric_field_ha_per_e_bohr,
        expected_de,
        atol=1e-14,
    )


def test_periodic_compensated_embedding_accuracy_conservation_and_ri_rhf() -> None:
    h2o = _water_system()
    cell, box_pos, box_q, group_ids = _dipolar_water_ion_box()

    # Select whole near-field water groups within 9.0 Bohr of the QM water.
    full_field = PointChargeField(box_pos, box_q, include_nuc_mm=True)
    near_shell = select_embedding_shell(full_field, h2o.positions_bohr, group_ids, cutoff_bohr=9.0)
    assert 0 < near_shell.field.n_charges < full_field.n_charges

    res = build_periodic_compensated_embedding(
        h2o.positions_bohr,
        near_shell,
        cell,
        box_pos,
        box_q,
        n_surface_charges=64,
        preserve_shell_net_charge=True,
        backend="cpu",
    )

    # Exact zero-sum surface charges and net-charge conservation.
    assert abs(math.fsum(res.surface_charges.tolist())) < 1e-14
    total_q = math.fsum(res.compensated_field.charges.tolist())
    assert abs(total_q - near_shell.net_charge) < 1e-14
    assert res.n_near_charges == near_shell.field.n_charges
    assert res.n_surface_charges == 64
    assert res.compensated_field.n_charges == near_shell.field.n_charges + 64
    np.testing.assert_array_equal(
        res.compensated_field.coords_bohr[: res.n_near_charges],
        near_shell.field.coords_bohr,
    )
    np.testing.assert_array_equal(
        res.compensated_field.charges[: res.n_near_charges],
        near_shell.field.charges,
    )

    # Held-out QM-volume potential reproduction: < 1e-6 Ha/e RMS and > 100x reduction.
    assert res.uncompensated_rms_error_ha_per_e > 1e-4
    assert res.rms_potential_error_ha_per_e < 1e-6
    assert res.uncompensated_rms_error_ha_per_e / res.rms_potential_error_ha_per_e > 100.0
    assert res.energy_offset_ha(0) == 0.0
    assert res.energy_offset_ha(1) == pytest.approx(res.potential_offset_ha_per_e, abs=1e-15)

    # Unconstrained mode absorbs constant offset too (potential_offset_ha_per_e == 0).
    res_uncon = build_periodic_compensated_embedding(
        h2o.positions_bohr,
        near_shell,
        cell,
        box_pos,
        box_q,
        n_surface_charges=64,
        preserve_shell_net_charge=False,
        backend="cpu",
    )
    assert res_uncon.potential_offset_ha_per_e == 0.0
    assert res_uncon.rms_potential_error_ha_per_e < 1e-6

    # End-to-end RI-RHF calculation consuming compensated_field directly.
    basis = load_basis(h2o, "sto-3g")
    cfg = RHFConfig(backend="cpu", energy_tol=1e-11, density_tol=1e-9, grad_tol=1e-9)
    rhf_gas = run_ri_rhf(h2o, basis, config=cfg)
    rhf_near = run_ri_rhf(h2o, basis, config=cfg, point_charges=near_shell.field)
    rhf_comp = run_ri_rhf(h2o, basis, config=cfg, point_charges=res.compensated_field)

    assert rhf_comp.converged
    assert math.isfinite(rhf_comp.total_energy)
    # Periodic outer-sphere reaction field shifts the embedded electronic energy distinctly.
    assert abs(rhf_comp.total_energy - rhf_gas.total_energy) > 1e-4
    assert abs(rhf_comp.total_energy - rhf_near.total_energy) > 1e-5


def test_periodic_embedding_edge_cases_and_validation_guards() -> None:
    cell = np.diag([20.0, 20.0, 20.0]).astype(np.float64)
    empty_probes = compute_periodic_ewald_potential(
        cell, [[1.0, 2.0, 3.0]], [1.0], np.empty((0, 3), dtype=np.float64)
    )
    assert empty_probes.potential_ha_per_e.shape == (0,)
    assert empty_probes.electric_field_ha_per_e_bohr.shape == (0, 3)

    empty_mm = compute_periodic_ewald_potential(
        cell, np.empty((0, 3), dtype=np.float64), [], [[1.0, 2.0, 3.0]]
    )
    np.testing.assert_array_equal(empty_mm.potential_ha_per_e, np.array([0.0]))
    np.testing.assert_array_equal(empty_mm.electric_field_ha_per_e_bohr, np.zeros((1, 3)))

    with pytest.raises(FrozenInstanceError):
        empty_mm.alpha_bohr_inv = 0.5  # type: ignore[misc]
    with pytest.raises(ValueError, match="read-only"):
        empty_mm.potential_ha_per_e[0] = 1.0

    with pytest.raises(ValueError, match="non-singular"):
        compute_periodic_ewald_potential(
            np.zeros((3, 3)),
            [[1.0, 0.0, 0.0]],
            [1.0],
            [[0.0, 0.0, 0.0]],
        )
    with pytest.raises(ValueError, match="backend"):
        compute_periodic_ewald_potential(
            cell, [[1.0, 0.0, 0.0]], [1.0], [[0.0, 0.0, 0.0]], backend="invalid"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="surface_boundary"):
        compute_periodic_ewald_potential(
            cell, [[1.0, 0.0, 0.0]], [1.0], [[0.0, 0.0, 0.0]], surface_boundary="dipole"  # type: ignore[arg-type]
        )

    h2o = _water_system()
    cell_b, box_pos, box_q, group_ids = _dipolar_water_ion_box()
    near_shell = select_embedding_shell(
        PointChargeField(box_pos, box_q), h2o.positions_bohr, group_ids, cutoff_bohr=9.0
    )
    with pytest.raises(ValueError, match="at least 32"):
        build_periodic_compensated_embedding(
            h2o.positions_bohr, near_shell, cell_b, box_pos, box_q, n_surface_charges=16
        )
    with pytest.raises(ValueError, match="exceed"):
        build_periodic_compensated_embedding(
            h2o.positions_bohr,
            near_shell,
            cell_b,
            box_pos,
            box_q,
            surface_radius_bohr=5.0,
            r_probe_max_bohr=2.0,
        )


@pytest.mark.gpu
def test_periodic_ewald_mlx_fp32_parity_and_cache_limit_restoration() -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    rng = np.random.default_rng(2026)
    cell = np.array(
        [
            [22.0, 0.0, 0.0],
            [3.5, 21.0, 0.0],
            [2.0, -3.0, 23.0],
        ],
        dtype=np.float64,
    )
    n_mm = 96
    mm_pos = rng.uniform(0.05, 0.95, size=(n_mm, 3)) @ cell
    mm_q = rng.uniform(-0.8, 0.8, size=n_mm)
    mm_q = mm_q - np.mean(mm_q)

    # Keep probes well separated from MM charges for clean FP32 parity.
    probes = np.array(
        [
            [0.1, 0.1, 0.1],
            [0.4, 0.6, 0.3],
            [0.7, 0.2, 0.8],
            [0.9, 0.8, 0.5],
        ],
        dtype=np.float64,
    ) @ cell
    # Push any probe slightly away if it happens to sit near an MM atom.
    for idx in range(probes.shape[0]):
        while float(np.min(np.linalg.norm(mm_pos - probes[idx], axis=1))) < 1.5:
            probes[idx] += np.array([0.5, 0.3, 0.2])

    res_cpu = compute_periodic_ewald_potential(
        cell, mm_pos, mm_q, probes, alpha=0.28, ewald_tol=1e-10, backend="cpu"
    )

    sentinel_limit = 128 << 20
    orig_limit = mx.set_cache_limit(sentinel_limit)
    try:
        res_gpu = compute_periodic_ewald_potential(
            cell, mm_pos, mm_q, probes, alpha=0.28, ewald_tol=1e-10, backend="mlx_fp32"
        )
        after_limit = mx.set_cache_limit(sentinel_limit)
        assert after_limit == sentinel_limit
    finally:
        mx.set_cache_limit(orig_limit)

    assert res_gpu.backend == "mlx_fp32"
    np.testing.assert_allclose(
        res_gpu.potential_ha_per_e, res_cpu.potential_ha_per_e, atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(
        res_gpu.electric_field_ha_per_e_bohr,
        res_cpu.electric_field_ha_per_e_bohr,
        atol=1e-4,
        rtol=1e-4,
    )
