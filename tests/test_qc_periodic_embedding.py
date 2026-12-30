"""Unit tests for periodic 3D Ewald electrostatics and compensated QM/MM embedding."""

from __future__ import annotations

import math
import tracemalloc
import warnings
from collections.abc import Sequence
from dataclasses import FrozenInstanceError

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic._nearest_image import prepare_cell
from mlx_atomistic.qc import periodic_embedding as module
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import EmbeddingShell, select_embedding_shell
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.periodic_embedding import (
    EwaldPotentialResult,
    PeriodicEmbeddingResult,
    _ewald_real_cpu,
    _fibonacci_sphere_unit_vectors,
    _finite_coulomb_potential,
    _min_distance_to_mm,
    _validate_cell_bohr,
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


_NO_SHELL = EmbeddingShell(PointChargeField.from_positions([], []), (), 0.0)
_PAIR = np.array([[1.5, -3.0, 0.0], [-1.5, 3.0, 0.0]])


def _embed_origin(
    cell: np.ndarray, *, positions: np.ndarray = _PAIR, preserve: bool = True
) -> tuple[PeriodicEmbeddingResult, np.ndarray, np.ndarray]:
    """Fit the field of a neutral pair around the origin, and evaluate it and the direct sum."""

    ewald = {"alpha": 0.65, "r_cut": 8.0, "g_cut": 6.0}
    result = build_periodic_compensated_embedding(
        [[0.0, 0.0, 0.0]],
        _NO_SHELL,
        cell,
        positions,
        [1.0, -1.0],
        n_surface_charges=32,
        n_probe_points=48,
        preserve_shell_net_charge=preserve,
        **ewald,
    )
    probes = np.array([[0.0, 0.25, 0.0], [0.5, -0.8, 0.2]])
    direct = compute_periodic_ewald_potential(cell, positions, [1.0, -1.0], probes, **ewald)
    fitted = _finite_coulomb_potential(probes, result.surface_coords_bohr, result.surface_charges)
    return (
        result,
        fitted + result.potential_offset_ha_per_e,
        direct.potential_ha_per_e,
    )


@pytest.mark.parametrize("preserve", [True, False], ids=["keep-charge", "free-charge"])
def test_fitted_field_does_not_depend_on_the_cell_vectors(preserve: bool) -> None:
    cube = np.diag([8.0, 8.0, 8.0])
    expected, field, direct = _embed_origin(cube, preserve=preserve)
    # The nearest atom sets the radius of the probes and with it that of the surface.
    distance = math.sqrt(11.25)
    assert expected.probe_radius_bohr == pytest.approx(0.5 * distance, rel=1e-14)
    assert expected.surface_radius_bohr == pytest.approx(0.5 * distance + 2.0, rel=1e-14)
    np.testing.assert_allclose(direct, [-0.02458591, 0.12641870], atol=1e-8)
    assert expected.rms_potential_error_ha_per_e < 0.0062

    cases = [
        (np.array([[8.0, 0.0, 0.0], [8.0 * k, 8.0, 0.0], [0.0, 0.0, 8.0]]), _PAIR)
        for k in (1, -1, 4, -4)
    ]
    # The atoms may also be given in other periodic copies.
    cases.append((cube, _PAIR + [[8.0, -16.0, 0.0], [-24.0, 0.0, 8.0]]))
    for cell, positions in cases:
        result, moved_field, moved_direct = _embed_origin(
            cell, positions=positions, preserve=preserve
        )
        np.testing.assert_allclose(moved_direct, direct, atol=1e-13)
        assert result.probe_radius_bohr == pytest.approx(expected.probe_radius_bohr, rel=1e-13)
        assert result.surface_radius_bohr == pytest.approx(expected.surface_radius_bohr, rel=1e-13)
        # Rounding of the geometry is about 1e-15 and grows with the norm of the charges.
        np.testing.assert_allclose(moved_field, field, atol=1e-12)
        assert result.rms_potential_error_ha_per_e == pytest.approx(
            expected.rms_potential_error_ha_per_e, abs=1e-12
        )


def test_distances_equal_a_search_of_all_images(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(12)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    # A flat oblique cell, where many points have no atom within half the smallest height.
    vectors = np.array([[9.0, 0.0, 0.0], [3.0, 8.0, 0.0], [1.0, -1.5, 4.0]]) @ turn
    sheared = np.array([[1.0, 0.0, 0.0], [5.0, 1.0, 0.0], [-3.0, 4.0, 1.0]]) @ vectors
    points = rng.uniform(-10.0, 10.0, (30, 3))
    atoms = rng.uniform(-10.0, 10.0, (3, 3))
    steps = np.arange(-7, 8)
    images = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1).reshape(-1, 3)
    copies = (atoms[:, None] + images @ vectors).reshape(-1, 3)
    expected = np.min(np.linalg.norm(points[:, None] - copies, axis=2), axis=1)

    searched = []
    original = module.shortest_images

    def record(displacements: np.ndarray, *cell: np.ndarray) -> np.ndarray:
        searched.append(displacements.shape[:2])
        return original(displacements, *cell)

    monkeypatch.setattr(module, "shortest_images", record)
    monkeypatch.setattr(module, "_DISTANCE_POINTS_PER_BLOCK", 7)
    # At most seven points and fourteen pairs in one block.
    monkeypatch.setattr(module, "_EWALD_SCRATCH_CAP_BYTES", 14 * 128)
    none = np.empty((0, 3))
    basis, inverse = prepare_cell(sheared)
    found = _min_distance_to_mm(points, none, atoms, basis, inverse)
    np.testing.assert_allclose(found, expected, rtol=1e-12)
    # Rounding alone settles the points with an atom within half the smallest height.
    half_height = 0.5 * np.min(1.0 / np.linalg.norm(np.linalg.inv(basis), axis=0))
    n_far = int(np.sum(expected > half_height))
    assert 0 < n_far < 30
    assert sum(n_points * n_atoms for n_points, n_atoms in searched) == n_far * 3
    assert all(n_points <= 7 and n_points * n_atoms <= 14 for n_points, n_atoms in searched)

    # Atoms of the explicit shell count only where they are.
    shell = points[:1] + vectors[0] + [0.0, 0.3, 0.0]
    alone = _min_distance_to_mm(points[:1], shell, none, basis, inverse)
    np.testing.assert_allclose(alone, np.linalg.norm(shell - points[0]), rtol=1e-14)
    assert alone[0] > 5.0
    np.testing.assert_allclose(
        _min_distance_to_mm(points[:1], none, shell, basis, inverse), 0.3, rtol=1e-12
    )


class _Unread:
    """A small input with a shape that fails when its values are read."""

    def __init__(self, *shape: int) -> None:
        self.shape = shape

    def __array__(self, *args: object, **kwargs: object) -> np.ndarray:
        raise AssertionError("values were read before the memory request")


class _UnreadRows(Sequence):
    """The same for a sequence, which has only a length."""

    def __init__(self, length: int) -> None:
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: object) -> object:
        raise AssertionError("values were read before the memory request")


def _record_requests(monkeypatch: pytest.MonkeyPatch, *, refuse: bool = False) -> list[int]:
    requests: list[int] = []

    def admit(*, additional_bytes: int) -> None:
        requests.append(additional_bytes)
        if refuse:
            raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", admit)
    return requests


_CUTS = {"alpha": 0.65, "r_cut": 8.0, "g_cut": 6.0}


def _solve_unread(**changes: float) -> None:
    compute_periodic_ewald_potential(
        np.diag([8.0, 8.0, 8.0]), _Unread(2, 3), _Unread(2), _UnreadRows(3), **{**_CUTS, **changes}
    )


def _embed_unread(**changes: object) -> None:
    build_periodic_compensated_embedding(
        _Unread(1, 3),
        _NO_SHELL,
        np.diag([8.0, 8.0, 8.0]),
        _UnreadRows(2),
        _Unread(2),
        **{**_CUTS, "n_surface_charges": 32, **changes},
    )


@pytest.mark.parametrize("call", [_solve_unread, _embed_unread], ids=["ewald", "embedding"])
def test_refused_memory_comes_before_inputs_grids_and_fit(monkeypatch, call) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("allocated before the memory request")

    monkeypatch.setattr(np, "meshgrid", fail)
    monkeypatch.setattr(module.scipy.linalg, "svd", fail)
    monkeypatch.setattr(module, "_zero_sum_orthonormal_basis", fail)
    requests = _record_requests(monkeypatch, refuse=True)
    sizes = {}
    for changes in ({}, {"g_cut": 12.0}, {"r_cut": 40.0}):
        with pytest.raises(MemoryError, match="refused"):
            call(**changes)
        sizes[next(iter(changes), "base")] = requests[-1]
    assert len(requests) == 3
    # Three index arrays in 8 bytes hold every candidate before the cutoff removes any. The
    # cube has edge 8, so the indices reach 7 or 15 for waves and 6 for images within 40 bohr.
    assert sizes["base"] > 24 * 15**3
    assert sizes["g_cut"] - sizes["base"] > 24 * (31**3 - 15**3)
    assert sizes["r_cut"] > 24 * 13**3
    # The request and the grid use the same limits.
    assert math.prod(2 * n + 1 for n in module._recip_index_limits(np.diag([8.0] * 3), 6.0)) == 3375
    assert module._real_index_limits(np.diag([0.125] * 3), 40.0) == [6, 6, 6]
    with pytest.raises(ValueError, match="r_cut is too large"):
        module._real_index_limits(np.diag([1e10] * 3), 1e300)


def test_wrong_shapes_are_refused_before_a_copy_or_a_request(monkeypatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("copied an input of the wrong shape")

    monkeypatch.setattr(module, "_as_real_f64_copy", fail)
    requests = _record_requests(monkeypatch)
    wide = np.zeros((1, 16), dtype=np.float32)
    cube = np.diag([8.0, 8.0, 8.0])
    points = np.zeros((2, 3))
    with pytest.raises(ValueError, match=r"\(3, 3\) matrix, got shape \(2, 16\)"):
        _validate_cell_bohr(np.zeros((2, 16), dtype=np.float32))
    with pytest.raises(ValueError, match=r"\(3, 3\) matrix"):
        _validate_cell_bohr([np.zeros(16), np.zeros(3), np.zeros(3)])
    # The cell is copied before the request. Its nine numbers do not matter here.
    monkeypatch.setattr(module, "_validate_cell_bohr", lambda cell: (cell, cube / 64.0, 512.0))
    charges = np.zeros(2)
    for mm, q, probes, name in (
        (wide, charges, points, "mm_positions_bohr"),
        (points, np.zeros(16), points, "mm_charges"),
        (points, np.zeros((2, 16)), points, "mm_charges"),
        (points, [0.0] * 16, points, "mm_charges"),
        (points, charges, wide, "probe_positions_bohr"),
        (points, charges, np.zeros(3), "probe_positions_bohr"),
    ):
        with pytest.raises(ValueError, match=f"{name} must have shape"):
            compute_periodic_ewald_potential(cube, mm, q, probes, **_CUTS)
    for qm, mm, q, name in (
        (wide, points, charges, "qm_positions_bohr"),
        (points, wide, charges, "box_mm_positions_bohr"),
        (points, points, np.zeros(16), "box_mm_charges"),
    ):
        with pytest.raises(ValueError, match=f"{name} must have shape"):
            build_periodic_compensated_embedding(qm, _NO_SHELL, cube, mm, q, **_CUTS)
    assert not requests
    # A sequence shows only its length, so its rows are checked after the request.
    with pytest.raises(ValueError, match="must have shape"):
        module._validate_coords_2d([[0.0] * 3, np.zeros(16)], "mm_positions_bohr")
    with pytest.raises(ValueError, match="must have shape"):
        module._validate_charges_1d([0.0, np.zeros(16)], 2, "mm_charges")


def test_every_accepted_form_of_the_inputs_gives_the_same_field() -> None:
    cube = np.diag([8.0, 8.0, 8.0])
    probes = np.array([[0.5, -0.8, 0.2]])
    expected = compute_periodic_ewald_potential(cube, _PAIR, np.array([1.0, -1.0]), probes, **_CUTS)
    for convert in (np.ndarray.tolist, list, tuple, mx.array):
        result = compute_periodic_ewald_potential(
            convert(cube), convert(_PAIR), convert(np.array([1.0, -1.0])), convert(probes), **_CUTS
        )
        # Arrays of MLX hold these positions and charges exactly, and the probe in float32.
        np.testing.assert_allclose(
            result.potential_ha_per_e, expected.potential_ha_per_e, atol=1e-7
        )
    for empty in ([], (), np.empty(0), np.empty((0, 3))):
        assert compute_periodic_ewald_potential(cube, empty, [], probes).n_real_shifts == 0
        assert compute_periodic_ewald_potential(cube, _PAIR, [1, -1], empty).n_real_shifts == 0


@pytest.mark.parametrize("preserve", [True, False], ids=["keep-charge", "free-charge"])
def test_embedding_request_grows_with_the_surface(monkeypatch, preserve: bool) -> None:
    requests = _record_requests(monkeypatch, refuse=True)
    monkeypatch.setattr(module, "_EWALD_SCRATCH_CAP_BYTES", 1 << 18)
    for n_surface in (64, 256):
        with pytest.raises(MemoryError, match="refused"):
            _embed_unread(
                n_surface_charges=n_surface, preserve_shell_net_charge=preserve, g_cut=0.5
            )
    # Distances, their inverse, the copy and the left vectors of the decomposition have one row
    # for each of the 3 * n_surface probes.
    assert requests[1] - requests[0] > 4 * 8 * 3 * (256**2 - 64**2)


@pytest.mark.parametrize("preserve", [True, False], ids=["keep-charge", "free-charge"])
def test_one_request_covers_the_measured_peak(monkeypatch, preserve: bool) -> None:
    requests = _record_requests(monkeypatch)
    # Small blocks let the grids and the fit dominate in small examples.
    monkeypatch.setattr(module, "_EWALD_SCRATCH_CAP_BYTES", 1 << 18)
    cell = np.diag([8.0, 8.0, 8.0])
    none = np.empty((0, 3))

    def embed(n_surface: int, positions: np.ndarray = _PAIR, **changes: float) -> object:
        return build_periodic_compensated_embedding(
            [[0.0, 0.0, 0.0]],
            _NO_SHELL,
            cell,
            positions,
            np.array([1.0, -1.0])[: len(positions)],
            n_surface_charges=n_surface,
            preserve_shell_net_charge=preserve,
            **{**_CUTS, **changes},
        )

    cases = [
        lambda: embed(128),
        lambda: embed(32, g_cut=12.0),
        lambda: embed(32, none),
        lambda: compute_periodic_ewald_potential(cell, _PAIR, [1.0, -1.0], [[0.0] * 3], **_CUTS),
        lambda: compute_periodic_ewald_potential(cell, none, [], [[0.0] * 3], **_CUTS),
    ]
    for run in cases:
        run()
        requests.clear()
        tracemalloc.start()
        run()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        # The lattice sums inside a fit belong to the request of the fit.
        assert len(requests) == 1
        assert peak < requests[0]
    # Without atoms there are no grids.
    assert requests[0] < 24 * 15**3
    empty = embed(32, none)
    np.testing.assert_allclose(empty.surface_charges, 0.0, atol=1e-15)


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

    # Enforce surface_radius_bohr > r_qm even when near_shell is empty and r_probe_max_bohr < r_qm.
    empty_shell = EmbeddingShell(PointChargeField.from_positions([], []), (), 0.0)
    wide_qm = np.array([[-2.5, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="r_qm"):
        build_periodic_compensated_embedding(
            wide_qm,
            empty_shell,
            cell_b,
            box_pos,
            box_q,
            r_probe_max_bohr=1.0,
            surface_radius_bohr=2.0,
        )

    # Vertex coincidence guard: QM atom aligned to Fibonacci vertex 0 within < 1e-12 Bohr.
    v0 = _fibonacci_sphere_unit_vectors(64, phase_offset=0.0)[0]
    coinc_qm = np.vstack((2.0 * v0, -2.0 * v0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="coincides"):
            build_periodic_compensated_embedding(
                coinc_qm,
                empty_shell,
                cell_b,
                box_pos,
                box_q,
                n_surface_charges=64,
                r_probe_max_bohr=1.0,
                surface_radius_bohr=2.0 + 5e-13,
            )

    # regularization=0.0 with rank-deficient inputs must not emit 0/0 RuntimeWarning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_zero_reg = build_periodic_compensated_embedding(
            h2o.positions_bohr,
            near_shell,
            cell_b,
            box_pos,
            box_q,
            n_surface_charges=64,
            regularization=0.0,
        )
    assert np.all(np.isfinite(res_zero_reg.surface_charges))


def test_periodic_result_equality_and_scalar_validation() -> None:
    h2o = _water_system()
    cell_b, box_pos, box_q, group_ids = _dipolar_water_ion_box()
    near_shell = select_embedding_shell(
        PointChargeField(box_pos, box_q), h2o.positions_bohr, group_ids, cutoff_bohr=9.0
    )

    res1 = build_periodic_compensated_embedding(
        h2o.positions_bohr, near_shell, cell_b, box_pos, box_q, n_surface_charges=64
    )
    res2 = build_periodic_compensated_embedding(
        h2o.positions_bohr, near_shell, cell_b, box_pos, box_q, n_surface_charges=64
    )
    assert res1 == res2

    # Validate rejection of invalid scalar types and length mismatches in PeriodicEmbeddingResult.
    base_kwargs = {
        "compensated_field": res1.compensated_field,
        "near_field": res1.near_field,
        "surface_coords_bohr": res1.surface_coords_bohr,
        "surface_charges": res1.surface_charges,
        "potential_offset_ha_per_e": res1.potential_offset_ha_per_e,
        "rms_potential_error_ha_per_e": res1.rms_potential_error_ha_per_e,
        "max_abs_potential_error_ha_per_e": res1.max_abs_potential_error_ha_per_e,
        "uncompensated_rms_error_ha_per_e": res1.uncompensated_rms_error_ha_per_e,
        "qm_center_bohr": res1.qm_center_bohr,
        "surface_radius_bohr": res1.surface_radius_bohr,
        "probe_radius_bohr": res1.probe_radius_bohr,
        "preserve_shell_net_charge": res1.preserve_shell_net_charge,
        "n_near_charges": res1.n_near_charges,
        "n_surface_charges": res1.n_surface_charges,
        "ewald_alpha_bohr_inv": res1.ewald_alpha_bohr_inv,
        "surface_boundary": res1.surface_boundary,
        "backend": res1.backend,
    }
    with pytest.raises(ValueError, match="finite real number"):
        PeriodicEmbeddingResult(**{**base_kwargs, "potential_offset_ha_per_e": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="real-valued"):
        PeriodicEmbeddingResult(**{**base_kwargs, "rms_potential_error_ha_per_e": 1.0 + 0.0j})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nonnegative"):
        PeriodicEmbeddingResult(**{**base_kwargs, "max_abs_potential_error_ha_per_e": -1e-6})
    with pytest.raises(ValueError, match="positive"):
        PeriodicEmbeddingResult(**{**base_kwargs, "surface_radius_bohr": 0.0})
    with pytest.raises(ValueError, match="integer"):
        PeriodicEmbeddingResult(**{**base_kwargs, "n_surface_charges": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must match"):
        PeriodicEmbeddingResult(**{**base_kwargs, "n_near_charges": res1.n_near_charges + 1})

    # EwaldPotentialResult rejects bool and complex background potentials.
    with pytest.raises(ValueError, match="finite real number"):
        EwaldPotentialResult(
            potential_ha_per_e=np.zeros((1,), dtype=np.float64),
            electric_field_ha_per_e_bohr=np.zeros((1, 3), dtype=np.float64),
            alpha_bohr_inv=0.3,
            r_cut_bohr=10.0,
            g_cut_bohr_inv=2.0,
            surface_boundary="tinfoil",
            backend="cpu",
            n_real_shifts=1,
            n_recip_vectors=1,
            background_potential_ha_per_e=True,  # type: ignore[arg-type]
        )


def test_real_space_ewald_cpu_scratch_stays_within_64_mib() -> None:
    rng = np.random.default_rng(7)
    cell, inv_cell, _ = _validate_cell_bohr(np.diag([40.0, 40.0, 40.0]))
    mm_pos = rng.uniform(0.0, 40.0, size=(2048, 3))
    mm_q = rng.uniform(-0.5, 0.5, size=(2048,))
    probes = rng.uniform(0.0, 40.0, size=(256, 3))
    shifts = np.zeros((1, 3), dtype=np.float64)

    tracemalloc.start()
    try:
        phi, e_field = _ewald_real_cpu(
            cell, inv_cell, mm_pos, mm_q, probes, shifts, alpha=0.1, r_cut=60.0
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert phi.shape == (256,)
    assert e_field.shape == (256, 3)
    assert peak_bytes <= 64 << 20


def test_charged_qm_ion_energy_offset_parity_with_ri_rhf() -> None:
    # Hydronium cation (H3O+, charge=+1) in a periodic water/ion box.
    # Comparing constrained (zero-sum surface charges + Q_qm * potential_offset_ha_per_e)
    # against unconstrained (surface charges absorbing the constant gauge offset)
    # verifies both the sign and magnitude of energy_offset_ha end-to-end in RI-RHF.
    h3o_plus = MolecularSystem.from_positions(
        ["O", "H", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.97, 0.0, 0.28],
            [-0.485, 0.84, 0.28],
            [-0.485, -0.84, 0.28],
        ],
        charge=1,
        spin=0,
        unit="angstrom",
    )
    cell_b, box_pos, box_q, group_ids = _dipolar_water_ion_box()
    near_shell = select_embedding_shell(
        PointChargeField(box_pos, box_q), h3o_plus.positions_bohr, group_ids, cutoff_bohr=9.0
    )

    res_con = build_periodic_compensated_embedding(
        h3o_plus.positions_bohr,
        near_shell,
        cell_b,
        box_pos,
        box_q,
        n_surface_charges=64,
        preserve_shell_net_charge=True,
        backend="cpu",
    )
    res_uncon = build_periodic_compensated_embedding(
        h3o_plus.positions_bohr,
        near_shell,
        cell_b,
        box_pos,
        box_q,
        n_surface_charges=64,
        preserve_shell_net_charge=False,
        backend="cpu",
    )

    assert abs(res_con.potential_offset_ha_per_e) > 1e-4
    basis = load_basis(h3o_plus, "sto-3g")
    cfg = RHFConfig(backend="cpu", energy_tol=1e-11, density_tol=1e-9, grad_tol=1e-9)
    rhf_con = run_ri_rhf(h3o_plus, basis, config=cfg, point_charges=res_con.compensated_field)
    rhf_uncon = run_ri_rhf(h3o_plus, basis, config=cfg, point_charges=res_uncon.compensated_field)

    assert rhf_con.converged and rhf_uncon.converged
    e_with_offset = rhf_con.total_energy + res_con.energy_offset_ha(h3o_plus.charge)
    assert abs(e_with_offset - rhf_uncon.total_energy) < 1e-5
    # Verify the offset actually corrected a genuine gauge shift (not a no-op).
    assert abs(rhf_con.total_energy - rhf_uncon.total_energy) > 1e-4


def test_metal_ewald_image_bounds_use_rounded_cartesian_displacements() -> None:
    rng = np.random.default_rng(741)
    cell = np.array([[6.0, 0.0, 0.0], [4.1, 5.2, 0.0], [1.0, -3.1, 4.8]])
    inv = np.linalg.inv(cell)
    shifts = module._enumerate_real_shifts(cell, inv, 4.0).astype(np.float32)
    base = module._minimum_image_base_disp(
        rng.normal(size=(7, 3)) @ cell, rng.normal(size=(11, 3)) @ cell, cell, inv
    )
    bounds = module._metal_image_distance_bounds(np.abs(shifts).max(axis=1), base)
    actual = shifts[:, None, None, :] + base.astype(np.float32)
    assert np.all(bounds <= np.sum(actual * actual, axis=-1).min(axis=(1, 2)))
    assert np.any(bounds > 4.0**2)
    # A separation above the host fallback threshold rounds to zero on the device.
    edge = np.array([[[500.0 - 1e-5, 0.0, 0.0]]])
    near = np.array([500.0 + 1e-5, 505.0, 510.0], dtype=np.float32)
    np.testing.assert_array_equal(module._metal_image_distance_bounds(near, edge), [0, 25, 100])


@pytest.mark.gpu
def test_metal_ewald_skips_empty_images_and_preserves_cutoff_and_self(monkeypatch) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    # The short axis has two images on the cutoff. Shifts along the longer
    # axes are strictly outside the bounding cube of the displacement tile.
    cell = np.diag([10.0, 20.0, 20.0])
    inv = np.linalg.inv(cell)
    shifts = module._enumerate_real_shifts(cell, inv, 5.0)
    args = (cell, inv, np.zeros((1, 3)), np.ones(1), np.array([[5.0, 0.0, 0.0]]), shifts)
    counts = {"close": 0, "product": 0, "fallback": 0}

    def count(f, key):
        def wrapped(*a, **kw):
            counts[key] += 1
            return f(*a, **kw)

        return wrapped

    monkeypatch.setattr(mx, "any", count(mx.any, "close"))
    monkeypatch.setattr(module, "_gpu_gemm_fp32_nn", count(module._gpu_gemm_fp32_nn, "product"))
    monkeypatch.setattr(
        module, "_ewald_real_tile_cpu", count(module._ewald_real_tile_cpu, "fallback")
    )
    with mx.stream(mx.gpu), module.bounded_qc_cache(64 << 20):
        phi, field = module._ewald_real_mlx_fp32(*args, alpha=0.2, r_cut=5.0)
        # Only the zero shift needs a close-pair readback. Both images exactly
        # at the cutoff must contribute, and their electric fields cancel.
        assert counts["close"] == 1 and counts["fallback"] == 0
        assert counts["product"] == 3 < len(shifts)
        np.testing.assert_allclose(phi, [2 * math.erfc(1.0) / 5], atol=1e-7, rtol=0)
        np.testing.assert_allclose(field, 0.0, atol=1e-7, rtol=0)
        # The second shift lies outside the cutoff but inside the self tolerance.
        # Pruning by the real cutoff alone would drop its FP64 correction.
        for index, offset in enumerate((0.0, 5e-13), start=1):
            phi, field = module._ewald_real_mlx_fp32(
                *args[:4],
                np.zeros((1, 3)),
                np.array([[offset, 0.0, 0.0]]),
                alpha=0.2,
                r_cut=1e-14,
            )
            assert counts["fallback"] == index
            np.testing.assert_allclose(phi, [-0.4 / math.sqrt(math.pi)], atol=1e-14, rtol=0)
            np.testing.assert_array_equal(field, np.zeros((1, 3)))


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

    # Keep probes well separated from all periodic images of MM charges for FP32 parity.
    inv_cell = np.linalg.inv(cell)
    probes = np.array(
        [
            [0.1, 0.1, 0.1],
            [0.4, 0.6, 0.3],
            [0.7, 0.2, 0.8],
            [0.9, 0.8, 0.5],
        ],
        dtype=np.float64,
    ) @ cell
    for idx in range(probes.shape[0]):
        while True:
            raw = mm_pos - probes[idx][None, :]
            wrapped = raw - np.round(raw @ inv_cell) @ cell
            if float(np.min(np.linalg.norm(wrapped, axis=1))) >= 1.5:
                break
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
