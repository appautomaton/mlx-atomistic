"""Tests for single-frame group contacts and streamed radial distributions."""

from __future__ import annotations

import weakref
from math import pi

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.coordination import (
    GroupContacts,
    RadialDistribution,
    nearest_group_contacts,
    radial_distribution_function,
)
from mlx_atomistic.core import Cell


def _oracle_group_contacts(
    positions: np.ndarray,
    centers: list[int],
    partners: list[int],
    group_ids: list[object],
    cutoff: float,
    cell_matrix: np.ndarray | None = None,
) -> list[tuple[int, list[tuple[object, float, int, int]]]]:
    """Small direct geometric oracle searching {-2..2}^3 lattice shifts when periodic."""
    shifts = (
        np.array(
            [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)],
            dtype=np.float64,
        )
        @ cell_matrix
        if cell_matrix is not None
        else None
    )
    out: list[tuple[int, list[tuple[object, float, int, int]]]] = []
    for c_atom in centers:
        c_pos = positions[c_atom]
        hits: dict[object, list[object]] = {}
        raw_atoms = 0
        for p_atom, gid in zip(partners, group_ids, strict=True):
            if p_atom == c_atom:
                continue
            delta = positions[p_atom] - c_pos
            if shifts is None:
                dist = float(np.linalg.norm(delta))
            else:
                dist = float(np.min(np.linalg.norm(delta[None, :] + shifts, axis=-1)))
            if dist <= cutoff:
                raw_atoms += 1
                prev = hits.get(gid)
                if prev is None:
                    hits[gid] = [dist, p_atom, 1]
                else:
                    prev[2] = int(prev[2]) + 1
                    if dist < float(prev[0]) or (dist == float(prev[0]) and p_atom < int(prev[1])):
                        prev[0] = dist
                        prev[1] = p_atom
        ordered = sorted(
            ((gid, float(v[0]), int(v[1]), int(v[2])) for gid, v in hits.items()),
            key=lambda item: (item[1], item[2]),
        )
        out.append((raw_atoms, ordered))
    return out


def test_nearest_group_contacts_unique_groups_ties_copies_empty_and_reordering():
    # Center 0 at origin, center 1 far away (empty shell).
    # Group 602 (nonconsecutive, 601 missing): two qualifying atoms (2 at d=1.5, 3 at d=2.0)
    #   and one outside cutoff (4 at d=5.0).
    # Group (1, 143) vs Group (3, 143): identical residue number 143 on two assembly copies,
    #   with (1, 143) having two tied atoms (5 and 6) both at exact distance 2.0 (tie -> atom 5).
    # Atom 7 is an unrelated NaN spectator never selected.
    positions = np.array(
        [
            [0.0, 0.0, 0.0],  # 0: center 0
            [50.0, 50.0, 50.0],  # 1: center 1 (empty shell)
            [1.5, 0.0, 0.0],  # 2: group 602, d=1.5
            [0.0, 2.0, 0.0],  # 3: group 602, d=2.0 (inclusive boundary!)
            [5.0, 0.0, 0.0],  # 4: group 602, outside cutoff
            [0.0, 0.0, 2.0],  # 5: group (1, 143), d=2.0
            [0.0, 0.0, -2.0],  # 6: group (1, 143), d=2.0 (tie with 5 -> 5 wins)
            [np.nan, np.nan, np.nan],  # 7: unselected NaN spectator
            [-1.8, 0.0, 0.0],  # 8: group (3, 143), d=1.8
        ],
        dtype=np.float64,
    )
    partners = [2, 3, 4, 5, 6, 8]
    gids = [602, 602, 602, (1, 143), (1, 143), (3, 143)]

    res = nearest_group_contacts(
        positions,
        centers=[0, 1],
        partners=partners,
        partner_group_ids=gids,
        cutoff=2.0,
        cell=None,
    )
    assert isinstance(res, GroupContacts)
    np.testing.assert_array_equal(res.center_indices, [0, 1])
    np.testing.assert_array_equal(res.offsets, [0, 3, 3])
    np.testing.assert_array_equal(res.center_group_counts, [3, 0])
    np.testing.assert_array_equal(res.center_atom_counts, [5, 0])
    assert res.group_ids == (602, (3, 143), (1, 143))
    np.testing.assert_allclose(res.nearest_distances, [1.5, 1.8, 2.0], atol=1e-15)
    np.testing.assert_array_equal(res.nearest_partner_indices, [2, 8, 5])
    np.testing.assert_array_equal(res.group_atom_counts, [2, 1, 2])
    for arr in (
        res.center_indices,
        res.offsets,
        res.nearest_distances,
        res.nearest_partner_indices,
        res.group_atom_counts,
        res.center_group_counts,
        res.center_atom_counts,
    ):
        assert not arr.flags.writeable

    # Reordering partners and group IDs gives identical output, including tie winner atom 5.
    perm = [4, 2, 5, 1, 3, 0]
    res_perm = nearest_group_contacts(
        positions,
        centers=[0, 1],
        partners=[partners[i] for i in perm],
        partner_group_ids=[gids[i] for i in perm],
        cutoff=2.0,
        cell=None,
    )
    assert res_perm.group_ids == res.group_ids
    np.testing.assert_array_equal(res_perm.offsets, res.offsets)
    np.testing.assert_allclose(res_perm.nearest_distances, res.nearest_distances, atol=0.0)
    np.testing.assert_array_equal(res_perm.nearest_partner_indices, res.nearest_partner_indices)
    np.testing.assert_array_equal(res_perm.group_atom_counts, res.group_atom_counts)
    np.testing.assert_array_equal(res_perm.center_atom_counts, res.center_atom_counts)

    # Overlapping centers and partners exclude self-contacts cleanly.
    res_overlap = nearest_group_contacts(
        positions,
        centers=[0, 1],
        partners=[0, 1, *partners],
        partner_group_ids=["self0", "self1", *gids],
        cutoff=2.0,
        cell=None,
    )
    assert res_overlap.group_ids == res.group_ids
    np.testing.assert_array_equal(res_overlap.center_atom_counts, res.center_atom_counts)

    # Independent oracle check.
    oracle = _oracle_group_contacts(positions, [0, 1], partners, gids, cutoff=2.0)
    assert oracle[0][0] == int(res.center_atom_counts[0])
    assert [row[0] for row in oracle[0][1]] == list(res.group_ids)
    assert oracle[1] == (0, [])


def test_nearest_group_contacts_periodic_translation_and_skew_cell():
    # Cubic box with translated periodic copies vs sheared equivalent basis.
    cubic = np.diag([8.0, 8.0, 8.0])
    sheared = np.array([[8.0, 0.0, 0.0], [32.0, 8.0, 0.0], [0.0, 0.0, 8.0]])
    triclinic = np.array([[9.0, 0.0, 0.0], [3.5, 8.0, 0.0], [-1.5, 2.5, 7.5]])

    base = np.array(
        [
            [0.2, 0.3, 0.4],  # 0: center
            [7.7, 0.3, 0.4],  # 1: wraps to (-0.3, 0, 0) -> d=0.5 in cubic
            [0.2, 7.3, 0.4],  # 2: wraps to (0, -0.7, 0) -> d=1.0 in cubic
            [0.45, 3.55, 0.4],  # 3: (0.25, 3.25, 0) -> d=3.2596 in cubic/sheared
            [4.2, 4.3, 4.4],  # 4: far away
        ],
        dtype=np.float64,
    )
    # Translate partners by integer lattice vectors so raw Euclidean distances are huge.
    images = np.array([[0, 0, 0], [2, -1, 1], [-1, 3, -2], [1, -2, 1], [0, 1, -1]])
    translated_cubic = base + images @ cubic
    translated_sheared = base + images @ sheared

    res_cubic = nearest_group_contacts(
        translated_cubic,
        centers=[0],
        partners=[1, 2, 3, 4],
        partner_group_ids=[10, 10, 20, 30],
        cutoff=3.5,
        cell=Cell(cubic),
    )
    res_sheared = nearest_group_contacts(
        translated_sheared,
        centers=[0],
        partners=[1, 2, 3, 4],
        partner_group_ids=[10, 10, 20, 30],
        cutoff=3.5,
        cell=Cell.triclinic(sheared),
    )
    assert res_cubic.group_ids == (10, 20)
    assert res_sheared.group_ids == res_cubic.group_ids
    np.testing.assert_allclose(res_cubic.nearest_distances, [0.5, np.hypot(0.25, 3.25)], atol=1e-12)
    np.testing.assert_allclose(
        res_sheared.nearest_distances, res_cubic.nearest_distances, atol=1e-12
    )
    np.testing.assert_array_equal(res_cubic.group_atom_counts, [2, 1])
    np.testing.assert_array_equal(res_sheared.group_atom_counts, [2, 1])

    # General triclinic cell matches independent multi-image oracle.
    rng = np.random.default_rng(19)
    frac = rng.uniform(0.0, 1.0, size=(12, 3))
    pos_tri = frac @ triclinic + rng.integers(-1, 2, size=(12, 3)) @ triclinic
    gids_tri = [100, 100, 200, 200, 200, 300, 400, 400, 500]
    res_tri = nearest_group_contacts(
        pos_tri,
        centers=[0, 1, 2],
        partners=list(range(3, 12)),
        partner_group_ids=gids_tri,
        cutoff=4.2,
        cell=Cell.triclinic(triclinic),
    )
    oracle = _oracle_group_contacts(
        pos_tri, [0, 1, 2], list(range(3, 12)), gids_tri, cutoff=4.2, cell_matrix=triclinic
    )
    for c_i, (raw_count, rows) in enumerate(oracle):
        assert int(res_tri.center_atom_counts[c_i]) == raw_count
        sl = slice(int(res_tri.offsets[c_i]), int(res_tri.offsets[c_i + 1]))
        assert list(res_tri.group_ids[sl]) == [r[0] for r in rows]
        np.testing.assert_allclose(res_tri.nearest_distances[sl], [r[1] for r in rows], atol=1e-12)
        np.testing.assert_array_equal(res_tri.nearest_partner_indices[sl], [r[2] for r in rows])
        np.testing.assert_array_equal(res_tri.group_atom_counts[sl], [r[3] for r in rows])


def test_radial_distribution_crystal_variable_bins_wrap_stream_and_integral():
    # Toy rock-salt (NaCl) cubic lattice of side L = 8.0 with a = 4.0:
    # 4 centers (species A) and 4 partners (species B) per 2x2x2 conventional cell?
    # Use a 2x2x2 supercell of simple cubic spacing d0 = 2.0 (L = 8.0):
    # Each species sits on one sublattice of a 2x2x2 NaCl cell (32 A + 32 B = 64 atoms):
    # Every A has exact 6 B neighbors at d = 2.0 and exact 8 B neighbors at d = 2*sqrt(3) = 3.4641.
    d0 = 2.0
    box = 8.0
    cell_cubic = Cell(np.diag([box, box, box]))
    cell_sheared = Cell.triclinic(
        np.array([[box, 0.0, 0.0], [3.0 * box, box, 0.0], [0.0, 0.0, box]])
    )
    a_coords = []
    b_coords = []
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                pt = np.array([ix * d0, iy * d0, iz * d0], dtype=np.float64)
                if (ix + iy + iz) % 2 == 0:
                    a_coords.append(pt)
                else:
                    b_coords.append(pt)
    base = np.vstack([a_coords, b_coords])
    n_a = len(a_coords)
    n_b = len(b_coords)
    assert n_a == 32 and n_b == 32

    # Variable-width bins testing exact [lo, hi) shell boundaries with exact dyadic shifts:
    # d = 2.0 lands in [2.0, 3.0), NOT [0.0, 2.0). d = 2*sqrt(3) ~ 3.4641 lands in [3.4, 4.0).
    edges = np.array([0.0, 2.0, 3.0, 3.4, 4.0], dtype=np.float64)
    rng = np.random.default_rng(5)
    n_frames = 3
    reads = 0
    alive: list[weakref.ref] = []
    most_alive = 0

    def frame_stream():
        nonlocal reads, most_alive
        for _ in range(n_frames):
            most_alive = max(most_alive, sum(ref() is not None for ref in alive))
            shift = rng.integers(-16, 17, size=(1, 3)) * 0.5
            img = rng.integers(-2, 3, size=(n_a + n_b, 3)) * box
            frame = base + shift + img
            alive.append(weakref.ref(frame))
            reads += 1
            yield frame

    rdf = radial_distribution_function(
        frame_stream(),
        cell=cell_cubic,
        centers=range(n_a),
        partners=range(n_a, n_a + n_b),
        bin_edges=edges,
    )
    assert isinstance(rdf, RadialDistribution)
    assert reads == n_frames
    assert most_alive <= 2
    assert rdf.n_frames == n_frames
    assert rdf.n_centers == n_a and rdf.n_partners == n_b
    assert rdf.cell_volume == pytest.approx(box**3, rel=1e-14)
    assert rdf.max_valid_radius == pytest.approx(4.0, rel=1e-14)

    # Exact raw pair counts across 3 frames: 0 in [0, 2.0), 6*32*3 = 576 in [2.0, 3.0),
    # 0 in [3.0, 3.4), and 8*32*3 = 768 in [3.4, 4.0).
    np.testing.assert_array_equal(rdf.counts, [0, 576, 0, 768])
    np.testing.assert_allclose(rdf.coordination_number, [0.0, 6.0, 6.0, 14.0], atol=1e-14)

    # Direct integral of 4*pi*r^2*rho_B*g(r) using exact shell volumes recovers coordination_number.
    shell_vol = (4.0 * pi / 3.0) * (edges[1:] ** 3 - edges[:-1] ** 3)
    rho_b = n_b / (box**3)
    direct_integral = np.cumsum(rho_b * shell_vol * rdf.g_r)
    np.testing.assert_allclose(direct_integral, rdf.coordination_number, rtol=1e-14, atol=1e-14)
    expected_g1 = 576.0 / (n_frames * n_a * n_b * shell_vol[1] / (box**3))
    assert rdf.g_r[1] == pytest.approx(expected_g1, rel=1e-14)

    # Reused mutable buffer and MLX array input + sheared equivalent cell match identically.
    buf = np.empty_like(base)

    def reused_stream():
        for k in range(n_frames):
            buf[:] = base + k * 0.5
            yield buf

    rdf_reused = radial_distribution_function(
        reused_stream(),
        cell=cell_sheared,
        centers=list(range(n_a)),
        partners=list(range(n_a, n_a + n_b)),
        bin_edges=edges,
    )
    np.testing.assert_array_equal(rdf_reused.counts, rdf.counts)
    np.testing.assert_allclose(rdf_reused.g_r, rdf.g_r, rtol=1e-13)

    rdf_mlx = radial_distribution_function(
        [mx.array(base, dtype=mx.float32)],
        cell=cell_cubic,
        centers=list(range(n_a)),
        partners=list(range(n_a, n_a + n_b)),
        bin_edges=edges,
    )
    np.testing.assert_allclose(rdf_mlx.coordination_number, [0.0, 6.0, 6.0, 14.0], atol=1e-12)

    # Distinct count units: one 6-atom molecule within 2.8 A -> atom coord = 6, molecule count = 1.
    mol_pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.0, 0.0],
            [-2.1, 0.0, 0.0],
            [0.0, 2.1, 0.0],
            [0.0, -2.1, 0.0],
            [0.0, 0.0, 2.1],
            [0.0, 0.0, -2.1],
        ],
        dtype=np.float64,
    )
    mol_contacts = nearest_group_contacts(
        mol_pos,
        centers=[0],
        partners=[1, 2, 3, 4, 5, 6],
        partner_group_ids=[77] * 6,
        cutoff=2.8,
        cell=cell_cubic,
    )
    mol_rdf = radial_distribution_function(
        [mol_pos],
        cell=cell_cubic,
        centers=[0],
        partners=[1, 2, 3, 4, 5, 6],
        bin_edges=[0.0, 2.8],
    )
    assert int(mol_contacts.center_group_counts[0]) == 1
    assert int(mol_contacts.center_atom_counts[0]) == 6
    assert mol_rdf.coordination_number[0] == pytest.approx(6.0, abs=1e-15)


def test_coordination_validation_radius_bounds_and_pre_allocation_refusal(monkeypatch):
    pos = np.zeros((4, 3), dtype=np.float64)
    cell = Cell(np.diag([10.0, 10.0, 10.0]))

    # Radius bound refusal (> 5.0 for cubic L=10) and malformed bin_edges / selections.
    with pytest.raises(ValueError, match="spherical normalization bound"):
        radial_distribution_function(
            [pos], cell=cell, centers=[0], partners=[1, 2], bin_edges=[0.0, 5.1]
        )
    with pytest.raises(ValueError, match="start at 0.0"):
        radial_distribution_function(
            [pos], cell=cell, centers=[0], partners=[1], bin_edges=[0.5, 4.0]
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        radial_distribution_function(
            [pos], cell=cell, centers=[0], partners=[1], bin_edges=[0.0, 2.0, 2.0]
        )
    with pytest.raises(ValueError, match="disjoint"):
        radial_distribution_function(
            [pos], cell=cell, centers=[0, 1], partners=[1, 2], bin_edges=[0.0, 4.0]
        )
    with pytest.raises(ValueError, match="distinct"):
        nearest_group_contacts(pos, centers=[0, 0], partners=[1], partner_group_ids=[1], cutoff=2.0)
    with pytest.raises(ValueError, match="cutoff"):
        nearest_group_contacts(pos, centers=[0], partners=[1], partner_group_ids=[1], cutoff=-0.1)
    with pytest.raises(ValueError, match="partner_group_ids has length"):
        nearest_group_contacts(pos, centers=[0], partners=[1, 2], partner_group_ids=[1], cutoff=2.0)
    with pytest.raises(TypeError, match="hashable"):
        nearest_group_contacts(pos, centers=[0], partners=[1], partner_group_ids=[[1]], cutoff=2.0)  # type: ignore[list-item]
    with pytest.raises(TypeError, match="booleans"):
        nearest_group_contacts(pos, centers=[0], partners=[1], partner_group_ids=[True], cutoff=2.0)
    with pytest.raises(ValueError, match="at least one frame"):
        radial_distribution_function([], cell=cell, centers=[0], partners=[1], bin_edges=[0.0, 4.0])
    with pytest.raises(ValueError, match="different shape"):
        radial_distribution_function(
            [pos, np.zeros((5, 3))], cell=cell, centers=[0], partners=[1], bin_edges=[0.0, 4.0]
        )

    # Pre-allocation admission refusal fires BEFORE copying coordinates, converting Python
    # coordinate lists, or encoding group IDs.
    refused: list[int] = []

    def deny(*, additional_bytes: int) -> int:
        refused.append(int(additional_bytes))
        raise MemoryError("budget exhausted")

    monkeypatch.setattr(_admission, "admit", deny)
    bad_nan_list = [[float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    with pytest.raises(MemoryError, match="budget exhausted"):
        nearest_group_contacts(
            bad_nan_list,
            centers=[0, 1],
            partners=[2, 3],
            partner_group_ids=[10, 20],
            cutoff=2.0,
        )
    assert len(refused) == 1 and refused[0] > 0

    refused.clear()
    with pytest.raises(MemoryError, match="budget exhausted"):
        radial_distribution_function(
            [bad_nan_list],
            cell=cell,
            centers=[0, 1],
            partners=[2, 3],
            bin_edges=[0.0, 4.0],
        )
    assert len(refused) == 1 and refused[0] > 0

    # Output growth triggers a second admission check BEFORE unbounded accumulation.
    growth_calls: list[int] = []

    def deny_second(*, additional_bytes: int) -> int:
        growth_calls.append(int(additional_bytes))
        if len(growth_calls) >= 2:
            raise MemoryError("growth budget exhausted")
        return int(additional_bytes)

    monkeypatch.setattr(_admission, "admit", deny_second)
    small_dense = np.zeros((160, 3), dtype=np.float64)
    with pytest.raises(MemoryError, match="growth budget exhausted"):
        nearest_group_contacts(
            small_dense,
            centers=range(32),
            partners=range(32, 160),
            partner_group_ids=range(128),
            cutoff=1.0,
        )
    assert len(growth_calls) == 2 and growth_calls[1] > 0
