"""Deterministic CPU tests for molecular grid screening and vectorized Becke weights."""

from __future__ import annotations

import dataclasses
import math
import tracemalloc

import numpy as np
import pytest

from mlx_atomistic.qc import mol_grids
from mlx_atomistic.qc._gto_kernels import compute_overlap_matrix
from mlx_atomistic.qc.basis import BasisSet, BasisShell, load_basis
from mlx_atomistic.qc.mol_grids import (
    _GRID_SCRATCH_CAP_BYTES,
    GridAOCache,
    _basis_shell_cutoffs_sq,
    _becke_chunk_plan,
    _becke_heteroatom_matrix,
    _becke_partition_weights_chunked,
    _chunk_size_for_ao,
    _shell_cutoff_radius,
    _shell_cutoff_radius_cached,
    bragg_slater_radius_bohr,
    build_molecular_grid,
    eval_ao_on_grid,
    prepare_grid_ao_cache,
)
from mlx_atomistic.qc.mol_xc import build_vxc_matrix
from mlx_atomistic.qc.molecule import MolecularSystem


def _eval_ao_unscreened(
    basis: BasisSet,
    coords_bohr: np.ndarray,
    *,
    deriv: int = 1,
) -> np.ndarray:
    """Evaluate AOs without spatial screening by patching shell cutoffs to +inf."""

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            mol_grids,
            "_basis_shell_cutoffs_sq",
            lambda b, deriv=1: (math.inf,) * len(b.shells),
        )
        return eval_ao_on_grid(basis, coords_bohr, deriv=deriv)


def _screening_skip_counts(
    basis: BasisSet,
    coords_bohr: np.ndarray,
    chunk_size: int,
) -> tuple[float, float, int, int]:
    """Compute chunk-level and point-shell skip fractions from shell cutoffs."""

    cutoffs_sq = _basis_shell_cutoffs_sq(basis, deriv=1)
    n_grid = int(coords_bohr.shape[0])
    total_shell_chunks = 0
    skipped_aabb_chunks = 0
    skipped_empty_chunks = 0
    subset_chunks = 0
    total_point_shells = 0
    evaluated_point_shells = 0

    for g0 in range(0, n_grid, chunk_size):
        blk = coords_bohr[g0 : min(n_grid, g0 + chunk_size)]
        n_pts = int(blk.shape[0])
        box_min = np.min(blk, axis=0)
        box_max = np.max(blk, axis=0)
        subset_cap = (3 * n_pts) // 4
        for sh_idx, sh in enumerate(basis.shells):
            total_shell_chunks += 1
            total_point_shells += n_pts
            center = sh.center_bohr
            gap = np.maximum(0.0, np.maximum(box_min - center, center - box_max))
            if float(gap @ gap) > cutoffs_sq[sh_idx]:
                skipped_aabb_chunks += 1
                continue
            disp = blk - center[None, :]
            r2 = np.sum(disp * disp, axis=1)
            n_act = int(np.count_nonzero(r2 <= cutoffs_sq[sh_idx]))
            if n_act == 0:
                skipped_empty_chunks += 1
                continue
            if n_pts >= 64 and n_act < subset_cap:
                subset_chunks += 1
                evaluated_point_shells += n_act
            else:
                evaluated_point_shells += n_pts

    skipped_pt_frac = (total_point_shells - evaluated_point_shells) / float(total_point_shells)
    skipped_chunk_frac = (skipped_aabb_chunks + skipped_empty_chunks) / float(total_shell_chunks)
    return skipped_pt_frac, skipped_chunk_frac, skipped_aabb_chunks, subset_chunks


def _linear_alkane(n_carbons: int) -> MolecularSystem:
    """Build an all-trans zig-zag linear alkane C_n H_{2n+2} in Bohr."""

    symbols: list[str] = []
    positions: list[list[float]] = []
    for i in range(n_carbons):
        x = i * 2.38
        y = 0.85 if (i % 2 == 0) else -0.85
        symbols.append("C")
        positions.append([x, y, 0.0])
        hy = y + (1.45 if (i % 2 == 0) else -1.45)
        symbols.extend(["H", "H"])
        positions.append([x, hy, 1.45])
        positions.append([x, hy, -1.45])
        if i == 0:
            symbols.append("H")
            positions.append([x - 1.65, y - 1.20, 0.0])
        if i == n_carbons - 1:
            symbols.append("H")
            positions.append([x + 1.65, y + (1.20 if (i % 2 == 1) else -1.20), 0.0])
    return MolecularSystem.from_positions(symbols, positions, unit="bohr")


def _separated_waters(n_waters: int, spacing_bohr: float = 22.0) -> MolecularSystem:
    """Build well-separated water monomers along the x axis in Bohr."""

    symbols: list[str] = []
    positions: list[list[float]] = []
    for i in range(n_waters):
        x0 = i * spacing_bohr
        symbols.extend(["O", "H", "H"])
        positions.extend(
            [
                [x0, 0.0, 0.0],
                [x0, 1.430428, 1.107157],
                [x0, -1.430428, 1.107157],
            ]
        )
    return MolecularSystem.from_positions(symbols, positions, unit="bohr")


def _reference_becke_weights(
    coords: np.ndarray,
    parent_atom: int,
    atom_positions: np.ndarray,
    pair_distances: np.ndarray,
    a_ij: np.ndarray,
) -> np.ndarray:
    """Direct scalar all-pair reference implementation of Becke 1988 (k = 3) weights."""

    n_pts = int(coords.shape[0])
    n_atoms = int(atom_positions.shape[0])
    if n_pts == 0:
        return np.empty(0, dtype=np.float64)
    if n_atoms == 1:
        return np.ones(n_pts, dtype=np.float64)

    dists = np.linalg.norm(coords[:, None, :] - atom_positions[None, :, :], axis=2)
    cell_p = np.ones((n_pts, n_atoms), dtype=np.float64)
    for i in range(n_atoms):
        di = dists[:, i]
        for j in range(i + 1, n_atoms):
            mu = np.clip((di - dists[:, j]) / pair_distances[i, j], -1.0, 1.0)
            nu = mu + a_ij[i, j] * (1.0 - mu * mu)
            for _ in range(3):
                nu = 1.5 * nu - 0.5 * nu * nu * nu
            s_ij = 0.5 * (1.0 - nu)
            cell_p[:, i] *= s_ij
            cell_p[:, j] *= 1.0 - s_ij
    denom = np.sum(cell_p, axis=1)
    return np.where(denom > 0.0, cell_p[:, parent_atom] / denom, 0.0)


def _synthetic_spd_density(basis: BasisSet, n_electrons: int, seed: int) -> np.ndarray:
    """Construct a valid closed-shell idempotent-like AO density matrix without SCF."""

    s_mat = compute_overlap_matrix(basis)
    eigvals, eigvecs = np.linalg.eigh(s_mat)
    s_inv_sqrt = (eigvecs / np.sqrt(np.maximum(eigvals, 1e-12))[None, :]) @ eigvecs.T
    rng = np.random.default_rng(seed)
    n_occ = n_electrons // 2
    q_mat, _ = np.linalg.qr(rng.standard_normal((basis.n_ao, n_occ)))
    c_occ = s_inv_sqrt @ q_mat
    return np.ascontiguousarray(2.0 * (c_occ @ c_occ.T), dtype=np.float64)


def test_shell_cutoff_radius_rigor_and_edge_cases() -> None:
    """Verify conservative shell cutoffs bound values and gradients <= 1e-15 across l = 0..4."""

    mol = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.43, 1.11], [0.0, -1.43, 1.11]],
        unit="bohr",
    )
    rng = np.random.default_rng(7)
    rand_dirs = rng.standard_normal((24, 3))
    rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)
    axes_dirs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    axes_dirs /= np.linalg.norm(axes_dirs, axis=1, keepdims=True)
    unit_dirs = np.vstack((axes_dirs, rand_dirs))

    for spherical in (True, False):
        tzvp = load_basis(mol, "def2-tzvp", spherical=spherical)
        # Include synthetic g-shell (l = 4) and very diffuse multi-contraction shell.
        g_shell = BasisShell.from_raw(
            atom_index=0,
            center_bohr=np.array([0.0, 0.0, 0.0]),
            angular_momentum=4,
            exponents=np.array([1.2, 0.35], dtype=np.float64),
            raw_coefficients=np.array([[0.6], [0.5]], dtype=np.float64),
            spherical=spherical,
        )
        diffuse_shell = BasisShell.from_raw(
            atom_index=0,
            center_bohr=np.array([0.0, 0.0, 0.0]),
            angular_momentum=2,
            exponents=np.array([0.5, 0.08, 0.015], dtype=np.float64),
            raw_coefficients=np.array([[0.4, 0.1], [0.5, -0.4], [0.3, 0.8]], dtype=np.float64),
            spherical=spherical,
        )
        all_shells = (*tzvp.shells, g_shell, diffuse_shell)
        for sh in all_shells:
            r_peak = math.sqrt((sh.angular_momentum + 2.0) / (2.0 * float(np.min(sh.exponents))))
            r0 = _shell_cutoff_radius(sh, deriv=0)
            r1 = _shell_cutoff_radius(sh, deriv=1)
            assert r0 >= r_peak
            assert r1 >= r0

            single_basis = BasisSet(
                name="single-shell",
                role="orbital",
                spherical=spherical,
                shells=(sh,),
                n_ao=sh.n_functions,
                max_l=sh.angular_momentum,
            )
            pts_r0 = sh.center_bohr[None, :] + r0 * unit_dirs
            pts_r1 = sh.center_bohr[None, :] + r1 * unit_dirs
            ao0 = _eval_ao_unscreened(single_basis, pts_r0, deriv=0)
            ao1 = _eval_ao_unscreened(single_basis, pts_r1, deriv=1)
            assert float(np.max(np.abs(ao0))) <= 1e-15
            assert float(np.max(np.abs(ao1))) <= 1e-15

    # Zero-coefficient shell returns 0.0 and tiny-coefficient shell never drops below r_peak.
    zero_exps = np.array([1.0, 0.25], dtype=np.float64)
    zero_coeffs = np.zeros((2, 1), dtype=np.float64)
    assert (
        _shell_cutoff_radius_cached(
            2,
            True,
            zero_exps.tobytes(),
            zero_coeffs.tobytes(),
            1,
            1,
            1e-15,
        )
        == 0.0
    )
    tiny_coeffs = np.array([[1e-20], [1e-20]], dtype=np.float64)
    expected_r_peak = math.sqrt((2 + 2.0) / (2.0 * 0.25))
    tiny_rcut = _shell_cutoff_radius_cached(
        2,
        True,
        zero_exps.tobytes(),
        tiny_coeffs.tobytes(),
        1,
        1,
        1e-15,
    )
    assert tiny_rcut == expected_r_peak


def test_screened_eval_ao_parity_spherical_cartesian_and_edge_cases() -> None:
    """Verify screened vs unscreened eval_ao_on_grid parity (<= 1e-14) across geometries."""

    alkane = _linear_alkane(6)
    alkane_grid = build_molecular_grid(alkane, level="coarse", n_radial=12, angular_degree=7)
    waters = _separated_waters(3, spacing_bohr=24.0)
    waters_grid = build_molecular_grid(waters, level="coarse", n_radial=12, angular_degree=7)

    cases = (
        ("alkane-svp", alkane, "def2-svp", alkane_grid.coords_bohr),
        ("alkane-tzvp", _linear_alkane(3), "def2-tzvp", None),
        ("waters-tzvp", waters, "def2-tzvp", waters_grid.coords_bohr),
    )

    rng = np.random.default_rng(2026)
    for label, mol, basis_name, grid_coords in cases:
        coords = (
            grid_coords
            if grid_coords is not None
            else build_molecular_grid(
                mol, level="coarse", n_radial=10, angular_degree=5
            ).coords_bohr
        )
        for spherical in (True, False):
            basis = load_basis(mol, basis_name, spherical=spherical)
            for deriv in (0, 1):
                chunk = min(512, max(64, coords.shape[0] // 4))
                max_diff = 0.0
                for g0 in range(0, coords.shape[0], chunk):
                    g1 = min(coords.shape[0], g0 + chunk)
                    blk = coords[g0:g1]
                    ao_s = eval_ao_on_grid(basis, blk, deriv=deriv)
                    ao_u = _eval_ao_unscreened(basis, blk, deriv=deriv)
                    max_diff = max(max_diff, float(np.max(np.abs(ao_s - ao_u))))
                assert max_diff <= 1e-14, (
                    f"{label} sph={spherical} deriv={deriv}: max_diff={max_diff:.3e}"
                )

            # Verify exact bitwise equality between deriv=1[0] and deriv=0 on mixed distances.
            probe = coords[: min(300, coords.shape[0])]
            ao1 = eval_ao_on_grid(basis, probe, deriv=1)
            ao0 = eval_ao_on_grid(basis, probe, deriv=0)
            assert np.array_equal(ao1[0], ao0)

    # Diffuse exponents plus s, p, d, f shells in spherical and Cartesian representations.
    for spherical in (True, False):
        shells = tuple(
            BasisShell.from_raw(
                atom_index=idx,
                center_bohr=np.array([idx * 18.0, 0.0, 0.0], dtype=np.float64),
                angular_momentum=ang,
                exponents=np.array([12.0, 0.8, 0.02], dtype=np.float64),
                raw_coefficients=np.array([[0.3], [0.5], [0.4]], dtype=np.float64),
                spherical=spherical,
            )
            for idx, ang in enumerate((0, 1, 2, 3))
        )
        diffuse_basis = BasisSet(
            name="diffuse-spdf",
            role="orbital",
            spherical=spherical,
            shells=shells,
            n_ao=sum(sh.n_functions for sh in shells),
            max_l=3,
        )
        pts = rng.uniform(-10.0, 70.0, size=(256, 3))
        for deriv in (0, 1):
            ao_s = eval_ao_on_grid(diffuse_basis, pts, deriv=deriv)
            ao_u = _eval_ao_unscreened(diffuse_basis, pts, deriv=deriv)
            assert float(np.max(np.abs(ao_s - ao_u))) <= 1e-14

    # Edge cases: n_pts = 0, n_pts = 1 (near and far), n_pts = 63, and n_pts = 64.
    edge_basis = load_basis(waters, "def2-svp", spherical=True)
    assert eval_ao_on_grid(edge_basis, np.empty((0, 3)), deriv=0).shape == (0, edge_basis.n_ao)
    assert eval_ao_on_grid(edge_basis, np.empty((0, 3)), deriv=1).shape == (4, 0, edge_basis.n_ao)

    for single_pt in (
        np.array([[0.25, -0.4, 0.6]], dtype=np.float64),
        np.array([[200.0, -150.0, 180.0]], dtype=np.float64),
    ):
        for deriv in (0, 1):
            ao_s = eval_ao_on_grid(edge_basis, single_pt, deriv=deriv)
            ao_u = _eval_ao_unscreened(edge_basis, single_pt, deriv=deriv)
            assert float(np.max(np.abs(ao_s - ao_u))) <= 1e-15

    for n_pts in (63, 64):
        pts_edge = np.zeros((n_pts, 3), dtype=np.float64)
        pts_edge[:10] = rng.uniform(-1.5, 1.5, size=(10, 3))
        pts_edge[10:] = rng.uniform(42.0, 52.0, size=(n_pts - 10, 3))
        for deriv in (0, 1):
            ao_s = eval_ao_on_grid(edge_basis, pts_edge, deriv=deriv)
            ao_u = _eval_ao_unscreened(edge_basis, pts_edge, deriv=deriv)
            assert float(np.max(np.abs(ao_s - ao_u))) <= 1e-14


def test_spatial_screening_skip_ratio_and_vxc_parity() -> None:
    """Assert >= 40% screening skips and <= 1e-13 build_vxc_matrix parity."""

    alkane = _linear_alkane(10)
    alkane_basis = load_basis(alkane, "def2-svp", spherical=True)
    alkane_grid = build_molecular_grid(alkane, level="coarse")
    alkane_chunk = _chunk_size_for_ao(alkane_basis.n_ao, deriv=1)
    skip_pt_frac, _, aabb_skips, subset_hits = _screening_skip_counts(
        alkane_basis, alkane_grid.coords_bohr, alkane_chunk
    )
    assert skip_pt_frac >= 0.40
    assert aabb_skips > 0
    assert subset_hits > 0

    # Separated fragments exercise both high AABB skip fraction and full build_vxc_matrix parity.
    waters = _separated_waters(4, spacing_bohr=22.0)
    basis = load_basis(waters, "def2-svp", spherical=True)
    grid = build_molecular_grid(waters, level="coarse", n_radial=20, angular_degree=11)
    chunk_size = _chunk_size_for_ao(basis.n_ao, deriv=1)
    w_skip_pt, w_skip_chunk, _, _ = _screening_skip_counts(basis, grid.coords_bohr, chunk_size)
    assert w_skip_pt >= 0.60
    assert w_skip_chunk >= 0.40

    unscreened_chunks_d0: list[tuple[np.ndarray, np.ndarray]] = []
    unscreened_chunks_d1: list[tuple[np.ndarray, np.ndarray]] = []
    for g0 in range(0, grid.n_grid, chunk_size):
        g1 = min(grid.n_grid, g0 + chunk_size)
        blk = grid.coords_bohr[g0:g1]
        w_blk = grid.weights[g0:g1]
        ao_u1 = _eval_ao_unscreened(basis, blk, deriv=1)
        ao_u0 = ao_u1[0].copy()
        ao_u1.setflags(write=False)
        ao_u0.setflags(write=False)
        unscreened_chunks_d1.append((w_blk, ao_u1))
        unscreened_chunks_d0.append((w_blk, ao_u0))

    density = _synthetic_spd_density(basis, waters.n_electrons, seed=99)

    for functional, deriv, ref_chunks in (
        ("lda", 0, unscreened_chunks_d0),
        ("pbe", 1, unscreened_chunks_d1),
        ("b3lyp", 1, unscreened_chunks_d1),
    ):
        ref_cache = GridAOCache(
            basis=basis,
            grid=grid,
            deriv=deriv,
            chunk_size=chunk_size,
            cached_chunks=tuple(ref_chunks),
        )
        screened_cached = prepare_grid_ao_cache(
            basis, grid, deriv=deriv, chunk_size=chunk_size, cache_budget_bytes=64 << 20
        )
        screened_streamed = prepare_grid_ao_cache(
            basis, grid, deriv=deriv, chunk_size=chunk_size, cache_budget_bytes=0
        )
        assert screened_cached.is_cached is True
        assert screened_streamed.is_cached is False

        e_ref, v_ref, ne_ref = build_vxc_matrix(
            basis, grid, density, functional, ao_cache=ref_cache
        )
        e_cat, v_cat, ne_cat = build_vxc_matrix(
            basis, grid, density, functional, ao_cache=screened_cached
        )
        e_str, v_str, ne_str = build_vxc_matrix(
            basis, grid, density, functional, ao_cache=screened_streamed
        )

        assert abs(e_cat - e_ref) <= 1e-13
        assert abs(ne_cat - ne_ref) <= 1e-13
        assert float(np.max(np.abs(v_cat - v_ref))) <= 1e-13

        assert abs(e_str - e_cat) <= 1e-14
        assert abs(ne_str - ne_cat) <= 1e-14
        assert float(np.max(np.abs(v_str - v_cat))) <= 1e-14


def test_grid_ao_cache_streaming_replace_basis_recomputes_cutoffs() -> None:
    """Verify dataclasses.replace on a streaming cache uses cutoffs from the new basis."""

    co2 = MolecularSystem.from_positions(
        ["C", "O", "O"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 2.2], [0.0, 0.0, -2.2]],
        unit="bohr",
    )
    basis = load_basis(co2, "def2-svp")
    grid = build_molecular_grid(co2, level="coarse")

    for deriv in (0, 1):
        stream_cache = prepare_grid_ao_cache(basis, grid, deriv=deriv, cache_budget_bytes=0)
        assert stream_cache.is_cached is False
        concat_axis = 0 if deriv == 0 else 1

        for scale in (0.5, 0.2):
            scaled_shells = tuple(
                BasisShell.from_raw(
                    atom_index=sh.atom_index,
                    center_bohr=sh.center_bohr,
                    angular_momentum=sh.angular_momentum,
                    exponents=sh.exponents * scale,
                    raw_coefficients=sh.coefficients,
                    spherical=sh.spherical,
                )
                for sh in basis.shells
            )
            scaled_basis = BasisSet(
                name=f"co2-def2-svp-scale-{scale}",
                role=basis.role,
                spherical=basis.spherical,
                shells=scaled_shells,
                n_ao=basis.n_ao,
                max_l=basis.max_l,
            )
            replaced = dataclasses.replace(stream_cache, basis=scaled_basis)
            got = np.concatenate([ao for _, ao in replaced.iter_batches()], axis=concat_axis)

            # Exact bitwise match against chunk-matched evaluation on the replaced basis.
            ref_chunks = [
                eval_ao_on_grid(
                    scaled_basis,
                    grid.coords_bohr[g0 : min(grid.n_grid, g0 + stream_cache.chunk_size)],
                    deriv=deriv,
                )
                for g0 in range(0, grid.n_grid, stream_cache.chunk_size)
            ]
            ref_chunked = np.concatenate(ref_chunks, axis=concat_axis)
            assert float(np.max(np.abs(got - ref_chunked))) == 0.0

            # Also matches a single full-grid evaluation within the 1e-15 screening bound.
            ref_full = eval_ao_on_grid(scaled_basis, grid.coords_bohr, deriv=deriv)
            assert float(np.max(np.abs(got - ref_full))) <= 1e-15


def test_becke_vectorized_parity_and_scratch_bounds() -> None:
    """Verify exact <= 1e-15 parity of vectorized Becke weights and bounded scratch sizing."""

    # Edge cases: empty points and single atom.
    pos1 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    pd1 = np.zeros((1, 1), dtype=np.float64)
    a1 = np.zeros((1, 1), dtype=np.float64)
    assert _becke_partition_weights_chunked(np.empty((0, 3)), 0, pos1, pd1, a1).shape == (0,)
    assert np.array_equal(
        _becke_partition_weights_chunked(np.zeros((5, 3)), 0, pos1, pd1, a1),
        np.ones(5, dtype=np.float64),
    )

    rng = np.random.default_rng(31415)
    geometries = (
        (
            "LiH",
            [3, 1],
            np.array([[0.0, 0.0, 0.0], [0.21, -0.13, 3.02]], dtype=np.float64),
        ),
        (
            "CH3OH",
            [6, 8, 1, 1, 1, 1],
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [2.68, 0.0, 0.0],
                    [-0.72, 1.93, 0.0],
                    [-0.72, -0.96, 1.67],
                    [-0.72, -0.96, -1.67],
                    [3.25, 1.72, 0.0],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "NaCl-H2O",
            [11, 17, 8, 1, 1],
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [4.46, 0.15, -0.20],
                    [2.10, 3.80, 0.45],
                    [2.85, 5.10, 0.90],
                    [0.95, 4.45, -0.55],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "hetero-25",
            [int(z) for z in rng.integers(1, 37, size=25)],
            rng.uniform(-9.0, 9.0, size=(25, 3)),
        ),
    )

    for label, zs, positions in geometries:
        n_atoms = len(zs)
        radii = np.array([bragg_slater_radius_bohr(z) for z in zs], dtype=np.float64)
        pair_dist = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
        a_ij = _becke_heteroatom_matrix(radii)

        # Include points near nuclei, midpoints, and far tails.
        pts = np.vstack(
            (
                positions + rng.normal(scale=0.35, size=(n_atoms, 3)),
                rng.uniform(-12.0, 12.0, size=(320, 3)),
            )
        )
        weight_sum = np.zeros(pts.shape[0], dtype=np.float64)
        for atom_idx in range(n_atoms):
            w_vec = _becke_partition_weights_chunked(pts, atom_idx, positions, pair_dist, a_ij)
            w_ref = _reference_becke_weights(pts, atom_idx, positions, pair_dist, a_ij)
            diff = float(np.max(np.abs(w_vec - w_ref)))
            assert diff <= 1e-15, f"{label} atom={atom_idx}: max_diff={diff:.3e}"
            assert bool(np.all(w_vec >= 0.0)) and bool(np.all(w_vec <= 1.0))
            weight_sum += w_vec
        assert float(np.max(np.abs(weight_sum - 1.0))) <= 1e-14

    # Exercise multi-slice j_chunk < n_atoms - 1 explicitly with a tight scratch cap.
    zs_25 = geometries[-1][1]
    pos_25 = geometries[-1][2]
    radii_25 = np.array([bragg_slater_radius_bohr(z) for z in zs_25], dtype=np.float64)
    pd_25 = np.linalg.norm(pos_25[:, None, :] - pos_25[None, :, :], axis=2)
    a_25 = _becke_heteroatom_matrix(radii_25)
    pts_25 = rng.uniform(-10.0, 10.0, size=(180, 3))
    c_tight, j_tight = _becke_chunk_plan(25, scratch_cap_bytes=8192)
    assert c_tight >= 1
    assert j_tight < 24
    w_sliced = _becke_partition_weights_chunked(
        pts_25, 3, pos_25, pd_25, a_25, _scratch_cap_bytes=8192
    )
    w_ref_25 = _reference_becke_weights(pts_25, 3, pos_25, pd_25, a_25)
    assert float(np.max(np.abs(w_sliced - w_ref_25))) <= 1e-15

    # Verify chunk plan respects _GRID_SCRATCH_CAP_BYTES even for very large n_atoms.
    for n_atoms in (10, 50, 200, 600, 2000, 10000):
        c_size, j_size = _becke_chunk_plan(n_atoms)
        assert c_size >= 1
        assert 1 <= j_size <= n_atoms - 1
        planned_bytes = 8 * c_size * (2 * n_atoms + 2 * j_size + 1)
        assert planned_bytes <= _GRID_SCRATCH_CAP_BYTES

    # Verify tracemalloc peak stays within _GRID_SCRATCH_CAP_BYTES on multi-chunk 120-atom run.
    n_large = 120
    pos_large = rng.uniform(-20.0, 20.0, size=(n_large, 3))
    radii_large = np.array(
        [bragg_slater_radius_bohr(int(z)) for z in rng.integers(1, 18, size=n_large)],
        dtype=np.float64,
    )
    pd_large = np.linalg.norm(pos_large[:, None, :] - pos_large[None, :, :], axis=2)
    a_large = _becke_heteroatom_matrix(radii_large)
    c_large, _ = _becke_chunk_plan(n_large)
    n_pts_large = 2 * c_large + 137
    pts_large = rng.uniform(-22.0, 22.0, size=(n_pts_large, 3))

    tracemalloc.start()
    try:
        w_large = _becke_partition_weights_chunked(pts_large, 0, pos_large, pd_large, a_large)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert w_large.shape == (n_pts_large,)
    assert peak <= _GRID_SCRATCH_CAP_BYTES

    # Verify tight multi-chunk scratch cap (200 atoms, 80 points, 256 KiB cap across >= 2 chunks).
    n_cap_atoms = 200
    n_cap_pts = 80
    tight_cap = 256 * 1024
    c_cap, j_cap = _becke_chunk_plan(n_cap_atoms, scratch_cap_bytes=tight_cap)
    assert math.ceil(n_cap_pts / c_cap) >= 2
    assert j_cap < n_cap_atoms - 1
    pos_cap = rng.uniform(-20.0, 20.0, size=(n_cap_atoms, 3))
    radii_cap = np.array(
        [bragg_slater_radius_bohr(int(z)) for z in rng.integers(1, 18, size=n_cap_atoms)],
        dtype=np.float64,
    )
    pd_cap = np.linalg.norm(pos_cap[:, None, :] - pos_cap[None, :, :], axis=2)
    a_cap = _becke_heteroatom_matrix(radii_cap)
    pts_cap = rng.uniform(-22.0, 22.0, size=(n_cap_pts, 3))

    tracemalloc.start()
    try:
        w_cap = _becke_partition_weights_chunked(
            pts_cap, 0, pos_cap, pd_cap, a_cap, _scratch_cap_bytes=tight_cap
        )
        peak_tight = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak_tight <= tight_cap
    w_cap_ref = _reference_becke_weights(pts_cap, 0, pos_cap, pd_cap, a_cap)
    assert float(np.max(np.abs(w_cap - w_cap_ref))) <= 1e-15


def test_all_bundled_bases_cutoff_strict_bound_and_extreme_shell_guards() -> None:
    """Verify strict <= 1e-15 cutoffs across all 8 bundled bases and fail-safe extreme guards."""

    mol = MolecularSystem.from_positions(
        ["C", "O", "H", "H"],
        [[0.0, 0.0, 0.0], [2.3, 0.0, 0.0], [-1.0, 1.8, 0.0], [-1.0, -1.8, 0.0]],
        unit="bohr",
    )
    rng = np.random.default_rng(19)
    dirs = rng.standard_normal((16, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = np.vstack((np.eye(3, dtype=np.float64), dirs))

    bundled = (
        "sto-3g",
        "6-31g*",
        "def2-svp",
        "def2-svp-jkfit",
        "def2-svp-ri",
        "def2-tzvp",
        "def2-tzvp-jkfit",
        "def2-tzvp-ri",
    )
    for basis_name in bundled:
        for spherical in (True, False):
            basis = load_basis(mol, basis_name, spherical=spherical)
            for sh in basis.shells:
                r0 = _shell_cutoff_radius(sh, deriv=0)
                r1 = _shell_cutoff_radius(sh, deriv=1)
                single = BasisSet(
                    name="single",
                    role="orbital",
                    spherical=spherical,
                    shells=(sh,),
                    n_ao=sh.n_functions,
                    max_l=sh.angular_momentum,
                )
                ao0 = _eval_ao_unscreened(single, sh.center_bohr[None, :] + r0 * dirs, deriv=0)
                ao1 = _eval_ao_unscreened(single, sh.center_bohr[None, :] + r1 * dirs, deriv=1)
                assert float(np.max(np.abs(ao0))) <= 1e-15, f"{basis_name} sph={spherical} d0"
                assert float(np.max(np.abs(ao1))) <= 1e-15, f"{basis_name} sph={spherical} d1"

    # Direct extreme BasisShell inputs must fail safe to +inf and never be screened out.
    extreme_cases = (
        ("huge-alpha", 0, True, [1e308], [[1.0]]),
        ("tiny-alpha", 1, True, [1e-308], [[1.0]]),
        ("overflow-cp", 2, True, [1.0], [[1.5e308]]),
        ("mixed-overflow", 1, False, [1e308, 0.1], [[1.0], [1.0]]),
        ("r-hi-sq-overflow", 2, True, [1e-306], [[1.0]]),
    )
    far_pt = np.array([[100.0, 0.0, 0.0]], dtype=np.float64)
    for label, ang, spherical, exps, coeffs in extreme_cases:
        sh = BasisShell(
            atom_index=0,
            center_bohr=np.zeros(3, dtype=np.float64),
            angular_momentum=ang,
            exponents=np.array(exps, dtype=np.float64),
            coefficients=np.array(coeffs, dtype=np.float64),
            spherical=spherical,
        )
        assert _shell_cutoff_radius(sh, deriv=0) == math.inf, f"{label} deriv=0"
        assert _shell_cutoff_radius(sh, deriv=1) == math.inf, f"{label} deriv=1"
        single = BasisSet(
            name=label,
            role="orbital",
            spherical=spherical,
            shells=(sh,),
            n_ao=sh.n_functions,
            max_l=ang,
        )
        assert _basis_shell_cutoffs_sq(single, deriv=1) == (math.inf,)
        ao_s = eval_ao_on_grid(single, far_pt, deriv=0)
        ao_u = _eval_ao_unscreened(single, far_pt, deriv=0)
        assert np.array_equal(ao_s, ao_u)

    # Raw NaN inputs and non-positive tolerance also fail safe to +inf rather than 0.0.
    nan_arr = np.array([math.nan], dtype=np.float64)
    one_arr = np.array([1.0], dtype=np.float64)
    assert (
        _shell_cutoff_radius_cached(0, True, one_arr.tobytes(), nan_arr.tobytes(), 1, 1, 1e-15)
        == math.inf
    )
    assert (
        _shell_cutoff_radius_cached(0, True, nan_arr.tobytes(), one_arr.tobytes(), 1, 1, 1e-15)
        == math.inf
    )
    assert (
        _shell_cutoff_radius_cached(0, True, one_arr.tobytes(), one_arr.tobytes(), 1, 1, 0.0)
        == math.inf
    )
