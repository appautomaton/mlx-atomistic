"""Analytical RI-RKS and RI-UKS nuclear gradients, Becke weight derivatives, and KSForceTerm."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.qc._eri_metal import apply_eri_3c_schwarz_mask
from mlx_atomistic.qc._grad_metal import (
    GradBackend,
    compute_eri_3c_for_grad,
    resolve_grad_backend,
    validate_grad_backend,
)
from mlx_atomistic.qc._gto_grad_kernels import (
    _ERI2C_GRAD_SCRATCH_CAP_BYTES,
    _ERI3C_GRAD_SCRATCH_CAP_BYTES,
    _aux_grad_screening_log_scale,
    _build_pair_e3d_and_grad_small,
    _collect_ao_pair_batch_grad,
    _contract_1e_gradients,
    _expand_basis_grad,
    _group_aux_by_l_grad,
    _group_shell_pairs_by_l_grad,
    _resolve_n_atoms,
    _tuv_add_table_shifted,
    contract_1e_gradients,
    contract_eri_2c_gradient,
    nuclear_repulsion_gradient,
)
from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _TWO_PI_5_2,
    _ao_indices_for_shell_chunk,
    _check_finite_array,
    _coulomb_r_tensor,
    _shell_slice_chunks,
    _tuv_add_table,
    _tuv_count,
    compute_eri_2c_matrix,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
)
from mlx_atomistic.qc._ks_identity import KSModel, recorded_ks_model, require_scf_model
from mlx_atomistic.qc._spherical import cart_exponents, cart_to_sph_matrix, common_fac_sp, n_cart
from mlx_atomistic.qc._supplied_results import validate_supplied_occupied_orbitals
from mlx_atomistic.qc._validation import (
    _SCFConvergenceError,
    compute_geometry_fingerprint,
    validate_integrals_identity,
    validate_scf_identity,
)
from mlx_atomistic.qc.basis import BasisSet, load_basis
from mlx_atomistic.qc.embedding import (
    PointChargeField,
    compute_point_charge_attraction,
    contract_point_charge_gradients,
    nuclear_mm_repulsion_gradients,
)
from mlx_atomistic.qc.grad import (
    _GRAD_HOST_BUFFER_CAP_BYTES,
    _HARTREE_TO_EV,
    _HARTREE_TO_KJ_PER_MOL,
    EriBackend,
    EriPrecision,
    _build_b_from_factor,
    _build_dropped_ao_subspace,
    _contract_eri_3c_gradient_with_schwarz,
    _core_hamiltonian,
    _DroppedAOSubspace,
    _expected_nuclear_repulsion,
    _factorize_metric_2c,
    _freeze_grad_array,
    _freeze_mm_grad_pair,
    _make_local_ri_integrals,
    _merge_eri_backend_request,
    _merge_eri_precision_request,
    _merge_grad_backend_request,
    _merge_schwarz_tol,
    _merge_schwarz_tol_with_explicit,
    _MetricFactor,
    _optional_arrays_equal,
    _refuse_guess_with_result,
    _require_finite_real_scalar,
    _resolve_bases_for_gradient,
    _resolve_grad_eri_options,
    _resolve_scf_schwarz_state,
    _scf_density_bytes,
    _validate_optional_eri_backend,
    _validate_optional_eri_precision,
    _validate_optional_nonneg_real,
    _validate_point_charges_for_integrals,
    _validate_reuse_previous_scf,
    _verify_or_align_b_gauge,
)
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_array,
    _as_real_f64_contiguous,
    _check_matrix_finite_and_symmetric,
    _contiguous_ri_factor,
    _symmetrize_matrix,
    _validate_basis_matches_system,
    _validate_nonneg_real,
)
from mlx_atomistic.qc.mol_grids import (
    _DEFAULT_GRID_CHUNK_SIZE,
    _GRID_SCRATCH_CAP_BYTES,
    GridAOCache,
    GridLevel,
    MolecularGrid,
    _becke_heteroatom_matrix,
    _validate_grid_geometry,
    bragg_slater_radius_bohr,
    build_molecular_grid,
    eval_ao_on_grid,
)
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    RKSResult,
    UKSConfig,
    UKSResult,
    _attenuated_rho_and_scale,
    _drop_rebuildable_grid,
    build_lr_exchange_matrix,
    compute_eri_2c_lr,
    compute_eri_3c_lr,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_xc import (
    _DEFAULT_DENSITY_FLOOR,
    FunctionalSpec,
    build_vxc_matrix,
    build_vxc_matrix_uks,
    eval_xc_rks,
    eval_xc_uks,
    resolve_functional,
)
from mlx_atomistic.qc.molecule import (
    BOHR_TO_ANGSTROM,
    MolecularSystem,
    _validate_real_numeric_positions,
)
from mlx_atomistic.qc.rhf import _require_nonneg_int
from mlx_atomistic.qc.scf_guess import SCFGuess, _PreviousSCF, _run_from_previous

__all__ = [
    "KSForceTerm",
    "RKSGradientConfig",
    "RKSGradientResult",
    "UKSGradientConfig",
    "UKSGradientResult",
    "contract_becke_weight_gradient",
    "contract_eri_2c_lr_gradient",
    "contract_eri_3c_lr_gradient",
    "contract_xc_gradient_rks",
    "contract_xc_gradient_uks",
    "eval_ao_on_grid_deriv2",
    "ri_rks_gradient",
    "ri_uks_gradient",
    "run_rks_gradient",
    "run_uks_gradient",
]

_KCAL_TO_KJ_PER_MOL = 4.184
_HARTREE_TO_KCAL_PER_MOL = _HARTREE_TO_KJ_PER_MOL / _KCAL_TO_KJ_PER_MOL

# Symmetric Hessian index lookup into [val, x, y, z, xx, xy, xz, yy, yz, zz].
_HESS_IDX: tuple[tuple[int, int, int], ...] = (
    (4, 5, 6),
    (5, 7, 8),
    (6, 8, 9),
)
_BECKE_BOUNDARY_EPS = 1e-14
_BECKE_WEIGHT_VALUE_FLOOR = 1e-28


def _ks_energy_scale_from_hartree(energy_unit: str) -> tuple[str, float]:
    """Normalize an energy unit string and return ``(canonical_name, scale)``."""

    if not isinstance(energy_unit, str):
        msg = (
            "energy_unit must be 'kJ/mol', 'kcal/mol', 'hartree', or 'eV', "
            f"got {energy_unit!r}"
        )
        raise ValueError(msg)
    key = energy_unit.strip().lower().replace(" ", "")
    if key in ("kj/mol", "kj_mol", "kilojoule_per_mole", "kilojoules_per_mole"):
        return "kJ/mol", _HARTREE_TO_KJ_PER_MOL
    if key in ("kcal/mol", "kcal_mol", "kilocalorie_per_mole", "kilocalories_per_mole"):
        return "kcal/mol", _HARTREE_TO_KCAL_PER_MOL
    if key in ("hartree", "ha", "eh"):
        return "hartree", 1.0
    if key == "ev":
        return "eV", _HARTREE_TO_EV
    msg = (
        f"unsupported energy_unit {energy_unit!r}, expected "
        "'kJ/mol', 'kcal/mol', 'hartree', or 'eV'"
    )
    raise ValueError(msg)


def _ao_atom_indices(basis: BasisSet) -> np.ndarray:
    """Return the parent atom index for every AO column in ``basis``."""

    idx = np.empty(basis.n_ao, dtype=np.intp)
    col0 = 0
    for sh in basis.shells:
        n_func = sh.n_functions
        idx[col0 : col0 + n_func] = sh.atom_index
        col0 += n_func
    return idx


def _chunk_size_for_ao_deriv2(n_ao: int, *, is_gga: bool) -> int:
    """Return a grid batch size keeping AO derivative scratch within 32 MiB."""

    n_comp = 10 if is_gga else 4
    bytes_per_pt = max(1, 8 * (n_comp + 6) * max(1, n_ao) + 128)
    return max(1, min(_DEFAULT_GRID_CHUNK_SIZE, _GRID_SCRATCH_CAP_BYTES // bytes_per_pt))


def _iter_atom_grid_chunks(
    grid: MolecularGrid,
    atom_idx: int,
    chunk_size: int,
    *,
    sorted_atoms: bool,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Yield ``(coords_blk, weights_blk, indices_or_none)`` chunks for one parent atom."""

    if sorted_atoms:
        i0 = int(np.searchsorted(grid.atom_indices, atom_idx, side="left"))
        i1 = int(np.searchsorted(grid.atom_indices, atom_idx, side="right"))
        for g0 in range(i0, i1, chunk_size):
            g1 = min(i1, g0 + chunk_size)
            yield grid.coords_bohr[g0:g1], grid.weights[g0:g1], None
        return

    idx = np.flatnonzero(grid.atom_indices == atom_idx)
    n_idx = int(idx.shape[0])
    for g0 in range(0, n_idx, chunk_size):
        g1 = min(n_idx, g0 + chunk_size)
        sub = idx[g0:g1]
        yield grid.coords_bohr[sub], grid.weights[sub], sub


def eval_ao_on_grid_deriv2(
    basis: BasisSet,
    coords_bohr: np.ndarray,
) -> np.ndarray:
    """Evaluate contracted GTO values, first derivatives, and second derivatives on a grid.

    Matches the exact AO ordering, radial normalization, ``common_fac_sp``
    angular prefactors, and real solid harmonic transforms
    (``cart_to_sph_matrix``) used by `eval_ao_on_grid` and `_gto_kernels`.

    Args:
        basis: Validated orbital `BasisSet` instance.
        coords_bohr: Real finite grid coordinates of shape ``(n_pts, 3)`` in
            Bohr.

    Returns:
        Contiguous float64 array of shape ``(10, n_pts, n_ao)`` ordered as
        ``[val, x, y, z, xx, xy, xz, yy, yz, zz]``.

    Raises:
        ValueError: If ``basis`` is not a `BasisSet` or ``coords_bohr`` has
            invalid shape, dtype, or non-finite values.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if np.iscomplexobj(coords_bohr):
        msg = "coords_bohr must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(coords_bohr)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"coords_bohr must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    coords = np.ascontiguousarray(raw, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        msg = f"coords_bohr must have shape (n_pts, 3), got {coords.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(coords)):
        msg = "coords_bohr must contain only finite values"
        raise ValueError(msg)

    n_pts = int(coords.shape[0])
    n_ao = basis.n_ao
    if n_pts == 0:
        return np.empty((10, 0, n_ao), dtype=np.float64)

    out = np.empty((10, n_pts, n_ao), dtype=np.float64)

    col0 = 0
    for sh in basis.shells:
        ang = sh.angular_momentum
        n_contr = sh.n_contractions
        sp_fac = common_fac_sp(ang)
        exps = sh.exponents
        eff_c = sh.coefficients * sp_fac

        disp = coords - sh.center_bohr[None, :]
        dx = disp[:, 0]
        dy = disp[:, 1]
        dz = disp[:, 2]
        dx2 = dx * dx
        dy2 = dy * dy
        dz2 = dz * dz
        dxdy = dx * dy
        dxdz = dx * dz
        dydz = dy * dz
        r2 = dx2 + dy2 + dz2

        with np.errstate(under="ignore", over="ignore"):
            exp_mat = np.exp(-r2[:, None] * exps[None, :])
            rad = exp_mat @ eff_c
            rad_g = exp_mat @ ((-2.0 * exps)[:, None] * eff_c)
            rad_h = exp_mat @ ((4.0 * exps * exps)[:, None] * eff_c)

        if ang == 0:
            for k in range(n_contr):
                rk = rad[:, k]
                gk = rad_g[:, k]
                hk = rad_h[:, k]
                out[0, :, col0] = rk
                out[1, :, col0] = gk * dx
                out[2, :, col0] = gk * dy
                out[3, :, col0] = gk * dz
                out[4, :, col0] = gk + hk * dx2
                out[5, :, col0] = hk * dxdy
                out[6, :, col0] = hk * dxdz
                out[7, :, col0] = gk + hk * dy2
                out[8, :, col0] = hk * dydz
                out[9, :, col0] = gk + hk * dz2
                col0 += 1
            continue

        px = np.ones((ang + 1, n_pts), dtype=np.float64)
        py = np.ones((ang + 1, n_pts), dtype=np.float64)
        pz = np.ones((ang + 1, n_pts), dtype=np.float64)
        for p_idx in range(1, ang + 1):
            px[p_idx] = px[p_idx - 1] * dx
            py[p_idx] = py[p_idx - 1] * dy
            pz[p_idx] = pz[p_idx - 1] * dz

        cart_exps = cart_exponents(ang)
        n_c = len(cart_exps)
        use_sph = sh.spherical and ang >= 2
        c2s_t = cart_to_sph_matrix(ang).T if use_sph else None
        n_func = sh.n_functions_per_contraction

        ang_cart = np.empty((n_pts, n_c), dtype=np.float64)
        dpx_c = np.zeros((n_pts, n_c), dtype=np.float64)
        dpy_c = np.zeros((n_pts, n_c), dtype=np.float64)
        dpz_c = np.zeros((n_pts, n_c), dtype=np.float64)
        d2xx_c = np.zeros((n_pts, n_c), dtype=np.float64)
        d2xy_c = np.zeros((n_pts, n_c), dtype=np.float64)
        d2xz_c = np.zeros((n_pts, n_c), dtype=np.float64)
        d2yy_c = np.zeros((n_pts, n_c), dtype=np.float64)
        d2yz_c = np.zeros((n_pts, n_c), dtype=np.float64)
        d2zz_c = np.zeros((n_pts, n_c), dtype=np.float64)

        for ic, (lx, ly, lz) in enumerate(cart_exps):
            ang_cart[:, ic] = px[lx] * py[ly] * pz[lz]
            if lx >= 1:
                dpx_c[:, ic] = float(lx) * px[lx - 1] * py[ly] * pz[lz]
                if lx >= 2:
                    d2xx_c[:, ic] = float(lx * (lx - 1)) * px[lx - 2] * py[ly] * pz[lz]
                if ly >= 1:
                    d2xy_c[:, ic] = float(lx * ly) * px[lx - 1] * py[ly - 1] * pz[lz]
                if lz >= 1:
                    d2xz_c[:, ic] = float(lx * lz) * px[lx - 1] * py[ly] * pz[lz - 1]
            if ly >= 1:
                dpy_c[:, ic] = float(ly) * px[lx] * py[ly - 1] * pz[lz]
                if ly >= 2:
                    d2yy_c[:, ic] = float(ly * (ly - 1)) * px[lx] * py[ly - 2] * pz[lz]
                if lz >= 1:
                    d2yz_c[:, ic] = float(ly * lz) * px[lx] * py[ly - 1] * pz[lz - 1]
            if lz >= 1:
                dpz_c[:, ic] = float(lz) * px[lx] * py[ly] * pz[lz - 1]
                if lz >= 2:
                    d2zz_c[:, ic] = float(lz * (lz - 1)) * px[lx] * py[ly] * pz[lz - 2]

        if c2s_t is not None:
            ang_eff = ang_cart @ c2s_t
            dpx = dpx_c @ c2s_t
            dpy = dpy_c @ c2s_t
            dpz = dpz_c @ c2s_t
            d2xx = d2xx_c @ c2s_t
            d2xy = d2xy_c @ c2s_t
            d2xz = d2xz_c @ c2s_t
            d2yy = d2yy_c @ c2s_t
            d2yz = d2yz_c @ c2s_t
            d2zz = d2zz_c @ c2s_t
        else:
            ang_eff = ang_cart
            dpx = dpx_c
            dpy = dpy_c
            dpz = dpz_c
            d2xx = d2xx_c
            d2xy = d2xy_c
            d2xz = d2xz_c
            d2yy = d2yy_c
            d2yz = d2yz_c
            d2zz = d2zz_c

        dx_c = dx[:, None]
        dy_c = dy[:, None]
        dz_c = dz[:, None]
        dx2_c = dx2[:, None]
        dy2_c = dy2[:, None]
        dz2_c = dz2[:, None]
        dxdy_c = dxdy[:, None]
        dxdz_c = dxdz[:, None]
        dydz_c = dydz[:, None]

        for k in range(n_contr):
            rk = rad[:, k : k + 1]
            gk = rad_g[:, k : k + 1]
            hk = rad_h[:, k : k + 1]
            gdx = gk * dx_c
            gdy = gk * dy_c
            gdz = gk * dz_c
            c1 = col0 + n_func
            out[0, :, col0:c1] = rk * ang_eff
            out[1, :, col0:c1] = rk * dpx + gdx * ang_eff
            out[2, :, col0:c1] = rk * dpy + gdy * ang_eff
            out[3, :, col0:c1] = rk * dpz + gdz * ang_eff
            out[4, :, col0:c1] = rk * d2xx + (gk + hk * dx2_c) * ang_eff + 2.0 * gdx * dpx
            out[5, :, col0:c1] = rk * d2xy + (hk * dxdy_c) * ang_eff + gdx * dpy + gdy * dpx
            out[6, :, col0:c1] = rk * d2xz + (hk * dxdz_c) * ang_eff + gdx * dpz + gdz * dpx
            out[7, :, col0:c1] = rk * d2yy + (gk + hk * dy2_c) * ang_eff + 2.0 * gdy * dpy
            out[8, :, col0:c1] = rk * d2yz + (hk * dydz_c) * ang_eff + gdy * dpz + gdz * dpy
            out[9, :, col0:c1] = rk * d2zz + (gk + hk * dz2_c) * ang_eff + 2.0 * gdz * dpz
            col0 = c1

    return np.ascontiguousarray(out, dtype=np.float64)


def _becke_geometry_tables(
    system: MolecularSystem,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute positions, pair distances, pair unit vectors, and Becke shifts."""

    positions = system.positions_bohr
    radii_bs = np.array(
        [bragg_slater_radius_bohr(z) for z in system.atomic_numbers],
        dtype=np.float64,
    )
    diffs = positions[:, None, :] - positions[None, :, :]
    pair_dist = np.linalg.norm(diffs, axis=2)
    safe_dist = np.where(pair_dist > 0.0, pair_dist, 1.0)
    pair_unit = np.where(pair_dist[:, :, None] > 0.0, diffs / safe_dist[:, :, None], 0.0)
    a_ij = _becke_heteroatom_matrix(radii_bs)
    return positions, pair_dist, pair_unit, a_ij


def _accumulate_becke_weight_gradient_chunk(
    coords: np.ndarray,
    we_blk: np.ndarray,
    parent_atom: int,
    atom_positions: np.ndarray,
    pair_distances: np.ndarray,
    pair_unit_vecs: np.ndarray,
    a_ij: np.ndarray,
    grad_out: np.ndarray,
) -> None:
    """Accumulate ``sum_g (dw_g / dR_B) * v_g`` for one parent-atom grid chunk.

    Uses the cancellation-free factored representation of the three-iteration
    Becke 1988 polynomial so both cell weights ``s_ij`` and logarithmic
    derivatives ``s'_ij / s_ij`` retain full float64 precision near cell
    boundaries ``mu_ij -> +-1``. Sets the parent-atom derivative from exact
    translational invariance ``dw_g / dR_A = -sum_{B != A} dw_g / dR_B``.
    """

    n_atoms = int(atom_positions.shape[0])
    if n_atoms < 2:
        return
    mask = np.abs(we_blk) > _BECKE_WEIGHT_VALUE_FLOOR
    if not np.any(mask):
        return

    blk = coords[mask]
    we = we_blk[mask]
    n_pts = int(blk.shape[0])
    bytes_per_pt = max(1, 64 * n_atoms + 128)
    sub_chunk = max(1, min(_DEFAULT_GRID_CHUNK_SIZE, _GRID_SCRATCH_CAP_BYTES // bytes_per_pt))

    for s0 in range(0, n_pts, sub_chunk):
        s1 = min(n_pts, s0 + sub_chunk)
        pts = blk[s0:s1]
        we_s = we[s0:s1]
        m = s1 - s0

        diff = pts[:, None, :] - atom_positions[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        safe_d = np.where(dists > _BECKE_BOUNDARY_EPS, dists, 1.0)
        inv_d = np.where(dists > _BECKE_BOUNDARY_EPS, 1.0 / safe_d, 0.0)
        unit_v = diff * inv_d[:, :, None]

        cell_p = np.ones((m, n_atoms), dtype=np.float64)
        for i in range(n_atoms):
            di = dists[:, i]
            for j in range(i + 1, n_atoms):
                mu = np.clip((di - dists[:, j]) / pair_distances[i, j], -1.0, 1.0)
                aij = a_ij[i, j]
                d0_m = (1.0 - mu) * (1.0 - aij * (1.0 + mu))
                d0_p = (1.0 + mu) * (1.0 + aij * (1.0 - mu))
                d1_m = 0.5 * d0_m * d0_m * (3.0 - d0_m)
                d1_p = 0.5 * d0_p * d0_p * (3.0 - d0_p)
                d2_m = 0.5 * d1_m * d1_m * (3.0 - d1_m)
                d2_p = 0.5 * d1_p * d1_p * (3.0 - d1_p)
                s_ij = 0.25 * d2_m * d2_m * (3.0 - d2_m)
                s_ji = 0.25 * d2_p * d2_p * (3.0 - d2_p)
                cell_p[:, i] *= s_ij
                cell_p[:, j] *= s_ji

        denom = np.sum(cell_p, axis=1)
        valid = denom > 0.0
        safe_denom = np.where(valid, denom, 1.0)
        q = np.where(valid[:, None], cell_p / safe_denom[:, None], 0.0)
        we_valid = np.where(valid, we_s, 0.0)

        g_local = np.zeros((n_atoms, 3), dtype=np.float64)
        for i in range(n_atoms):
            di = dists[:, i]
            ui = unit_v[:, i, :]
            delta_i_a = 1.0 if i == parent_atom else 0.0
            qi = q[:, i]
            for j in range(i + 1, n_atoms):
                rij = pair_distances[i, j]
                inv_rij = 1.0 / rij
                mu = np.clip((di - dists[:, j]) / rij, -1.0, 1.0)
                aij = a_ij[i, j]
                d0_m = (1.0 - mu) * (1.0 - aij * (1.0 + mu))
                d0_p = (1.0 + mu) * (1.0 + aij * (1.0 - mu))
                d1_m = 0.5 * d0_m * d0_m * (3.0 - d0_m)
                d1_p = 0.5 * d0_p * d0_p * (3.0 - d0_p)
                d2_m = 0.5 * d1_m * d1_m * (3.0 - d1_m)
                d2_p = 0.5 * d1_p * d1_p * (3.0 - d1_p)

                dnu_dmu = 1.0 - 2.0 * aij * mu
                m_ok = d0_m > _BECKE_BOUNDARY_EPS
                p_ok = d0_p > _BECKE_BOUNDARY_EPS
                denom_m = np.where(m_ok, d0_m * (3.0 - d0_m) * (3.0 - d1_m) * (3.0 - d2_m), 1.0)
                denom_p = np.where(p_ok, d0_p * (3.0 - d0_p) * (3.0 - d1_p) * (3.0 - d2_p), 1.0)
                t_ij = np.where(m_ok, -27.0 * (d2_p * d1_p * d0_p / denom_m) * dnu_dmu, 0.0)
                t_ji = np.where(p_ok, -27.0 * (d2_m * d1_m * d0_m / denom_p) * dnu_dmu, 0.0)

                delta_j_a = 1.0 if j == parent_atom else 0.0
                gamma = (delta_i_a - qi) * t_ij - (delta_j_a - q[:, j]) * t_ji
                fac = (we_valid * gamma) * inv_rij
                rhat = pair_unit_vecs[i, j]
                mu_dot = float(np.dot(fac, mu))

                if i != parent_atom:
                    g_local[i] -= fac @ ui + mu_dot * rhat
                if j != parent_atom:
                    g_local[j] += fac @ unit_v[:, j, :] + mu_dot * rhat

        g_local[parent_atom] = -np.sum(g_local, axis=0)
        grad_out += g_local


def contract_becke_weight_gradient(
    system: MolecularSystem,
    grid: MolecularGrid,
    values: np.ndarray,
) -> np.ndarray:
    """Contract analytical Becke 1988 quadrature weight derivatives with grid values.

    Computes ``grad[B, k] = sum_g (dw_g / dR_{B, k}) * values[g]`` for an
    atom-centered `MolecularGrid` whose grid points move rigidly with their
    parent nuclei ``r_g(R) = R_{A(g)} + u_g``.

    Args:
        system: Target `MolecularSystem` in Bohr.
        grid: Validated `MolecularGrid` built for ``system``.
        values: Real finite 1D array of shape ``(grid.n_grid,)`` giving the
            integrand value at each quadrature point.

    Returns:
        Contiguous float64 gradient array of shape ``(n_atoms, 3)`` with exact
        zero sum across atoms.

    Raises:
        ValueError: If inputs have invalid types, mismatched shapes, out-of-range
            parent atom indices, or non-finite values.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    val_arr = _as_real_f64_contiguous(values, "values")
    if val_arr.ndim != 1 or val_arr.shape[0] != grid.n_grid:
        msg = f"values must have shape ({grid.n_grid},), got {val_arr.shape}"
        raise ValueError(msg)
    _check_finite_array(val_arr, "values")

    n_atoms = system.n_atoms
    grad = np.zeros((n_atoms, 3), dtype=np.float64)
    if grid.n_grid == 0 or n_atoms < 2:
        return grad
    _validate_grid_geometry(grid, system, require_atom_positions=True)

    positions, pair_dist, pair_unit, a_ij = _becke_geometry_tables(system)
    sorted_atoms = bool(np.all(grid.atom_indices[:-1] <= grid.atom_indices[1:]))
    for atom_idx in range(n_atoms):
        if sorted_atoms:
            i0 = int(np.searchsorted(grid.atom_indices, atom_idx, side="left"))
            i1 = int(np.searchsorted(grid.atom_indices, atom_idx, side="right"))
            for g0 in range(i0, i1, _DEFAULT_GRID_CHUNK_SIZE):
                g1 = min(i1, g0 + _DEFAULT_GRID_CHUNK_SIZE)
                _accumulate_becke_weight_gradient_chunk(
                    grid.coords_bohr[g0:g1],
                    grid.weights[g0:g1] * val_arr[g0:g1],
                    atom_idx,
                    positions,
                    pair_dist,
                    pair_unit,
                    a_ij,
                    grad,
                )
        else:
            idx = np.flatnonzero(grid.atom_indices == atom_idx)
            for g0 in range(0, idx.shape[0], _DEFAULT_GRID_CHUNK_SIZE):
                sub = idx[g0 : min(idx.shape[0], g0 + _DEFAULT_GRID_CHUNK_SIZE)]
                _accumulate_becke_weight_gradient_chunk(
                    grid.coords_bohr[sub],
                    grid.weights[sub] * val_arr[sub],
                    atom_idx,
                    positions,
                    pair_dist,
                    pair_unit,
                    a_ij,
                    grad,
                )

    _check_finite_array(grad, "becke_weight_gradient")
    return grad


def _accumulate_spin_ao_xc_grad_chunk(
    ao_blk: np.ndarray,
    d_sym: np.ndarray,
    f_mat: np.ndarray,
    a_w: np.ndarray,
    b_w: np.ndarray | None,
    ao_atom_idx: np.ndarray,
    g_ao_atom: np.ndarray,
    *,
    is_gga: bool,
) -> None:
    """Accumulate fixed-grid AO Pulay XC gradient for one spin density channel."""

    chi = ao_blk[0]
    dchi = ao_blk[1:4]
    n_ao = d_sym.shape[0]
    ao_grad = np.empty((n_ao, 3), dtype=np.float64)

    if not is_gga:
        af_mat = a_w[:, None] * f_mat
        for axis in range(3):
            ao_grad[:, axis] = -2.0 * np.einsum("gi,gi->i", dchi[axis], af_mat)
        np.add.at(g_ao_atom, ao_atom_idx, ao_grad)
        return

    assert b_w is not None
    m_grid = (
        a_w[:, None] * chi
        + b_w[:, 0:1] * dchi[0]
        + b_w[:, 1:2] * dchi[1]
        + b_w[:, 2:3] * dchi[2]
    )
    md_mat = m_grid @ d_sym
    for axis in range(3):
        i0, i1, i2 = _HESS_IDX[axis]
        b_hess = (
            b_w[:, 0:1] * ao_blk[i0]
            + b_w[:, 1:2] * ao_blk[i1]
            + b_w[:, 2:3] * ao_blk[i2]
        )
        ao_grad[:, axis] = -2.0 * (
            np.einsum("gi,gi->i", dchi[axis], md_mat)
            + np.einsum("gi,gi->i", b_hess, f_mat)
        )
    np.add.at(g_ao_atom, ao_atom_idx, ao_grad)


def contract_xc_gradient_rks(
    system: MolecularSystem,
    basis: BasisSet,
    grid: MolecularGrid,
    density: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
    include_grid_translation: bool = True,
    include_weight_gradient: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the analytical closed-shell XC nuclear gradient in CPU float64.

    Evaluates ``(grad_xc_ao, grad_xc_weight)`` across bounded 32 MiB grid
    chunks. ``grad_xc_ao`` combines the basis-center AO Pulay derivative (with
    exact ``deriv=2`` AO Hessians for GGA functionals) and the moving-grid
    parent-atom translation term when ``include_grid_translation`` is ``True``.
    ``grad_xc_weight`` evaluates the analytical Becke 1988 fuzzy-Voronoi
    quadrature weight nuclear derivative when ``include_weight_gradient`` is
    ``True``.

    Args:
        system: Target `MolecularSystem` in Bohr.
        basis: Validated orbital `BasisSet` matching ``system``.
        grid: Validated `MolecularGrid` built for ``system``.
        density: Symmetric closed-shell AO density matrix ``(n_ao, n_ao)``.
        functional: Canonical functional name or `FunctionalSpec`.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.
        include_grid_translation: Whether to include the moving-grid parent-atom
            translation term ``dr_g / dR_A = I_3``. Defaults to ``True``.
        include_weight_gradient: Whether to compute the analytical Becke
            quadrature weight derivative term. Defaults to ``True``.

    Returns:
        Tuple ``(grad_xc_ao, grad_xc_weight)`` of contiguous float64 arrays
        with shape ``(n_atoms, 3)`` in Hartree/bohr.

    Raises:
        ValueError: If any argument has invalid type, shape, or non-finite
            entries.
    """

    _validate_basis_matches_system(system, basis, "basis")
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    if not isinstance(include_grid_translation, bool):
        msg = (
            "include_grid_translation must be a bool, "
            f"got {include_grid_translation!r}"
        )
        raise ValueError(msg)
    if not isinstance(include_weight_gradient, bool):
        msg = (
            "include_weight_gradient must be a bool, "
            f"got {include_weight_gradient!r}"
        )
        raise ValueError(msg)
    spec = resolve_functional(functional)
    floor = _require_finite_real_scalar(density_floor, "density_floor")
    if floor <= 0.0:
        msg = f"density_floor must be strictly positive, got {density_floor!r}"
        raise ValueError(msg)

    n_atoms = system.n_atoms
    n_ao = basis.n_ao
    d_raw = _as_real_f64_contiguous(density, "density")
    if d_raw.shape != (n_ao, n_ao):
        msg = f"density must have shape {(n_ao, n_ao)}, got {d_raw.shape}"
        raise ValueError(msg)
    _check_finite_array(d_raw, "density")
    d_sym = np.ascontiguousarray(0.5 * d_raw + 0.5 * d_raw.T, dtype=np.float64)

    grad_ao = np.zeros((n_atoms, 3), dtype=np.float64)
    grad_wt = np.zeros((n_atoms, 3), dtype=np.float64)
    if not spec.has_dft_xc or grid.n_grid == 0:
        return grad_ao, grad_wt
    _validate_grid_geometry(
        grid,
        system,
        require_atom_positions=include_grid_translation or include_weight_gradient,
    )

    ao_atom_idx = _ao_atom_indices(basis)
    chunk_size = _chunk_size_for_ao_deriv2(n_ao, is_gga=spec.is_gga)
    sorted_atoms = bool(np.all(grid.atom_indices[:-1] <= grid.atom_indices[1:]))
    positions, pair_dist, pair_unit, a_ij = _becke_geometry_tables(system)

    for atom_idx in range(n_atoms):
        g_ao_atom = np.zeros((n_atoms, 3), dtype=np.float64)
        for coords_blk, w_blk, _ in _iter_atom_grid_chunks(
            grid, atom_idx, chunk_size, sorted_atoms=sorted_atoms
        ):
            ao_blk = (
                eval_ao_on_grid_deriv2(basis, coords_blk)
                if spec.is_gga
                else eval_ao_on_grid(basis, coords_blk, deriv=1)
            )
            chi = ao_blk[0]
            f_mat = chi @ d_sym
            rho = np.einsum("gi,gi->g", f_mat, chi)
            if spec.is_gga:
                gx = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[1])
                gy = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[2])
                gz = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[3])
                grad_rho = np.column_stack((gx, gy, gz))
                sigma: np.ndarray | None = gx * gx + gy * gy + gz * gz
            else:
                grad_rho = None
                sigma = None

            xc = eval_xc_rks(spec, rho, sigma=sigma, density_floor=floor)
            a_w = w_blk * xc.v_rho
            b_w = (
                (2.0 * w_blk * xc.v_sigma)[:, None] * grad_rho
                if (spec.is_gga and grad_rho is not None)
                else None
            )
            _accumulate_spin_ao_xc_grad_chunk(
                ao_blk,
                d_sym,
                f_mat,
                a_w,
                b_w,
                ao_atom_idx,
                g_ao_atom,
                is_gga=spec.is_gga,
            )
            if include_weight_gradient and n_atoms >= 2:
                _accumulate_becke_weight_gradient_chunk(
                    coords_blk,
                    w_blk * xc.exc,
                    atom_idx,
                    positions,
                    pair_dist,
                    pair_unit,
                    a_ij,
                    grad_wt,
                )

        if include_grid_translation:
            g_ao_atom[atom_idx] = 0.0
            g_ao_atom[atom_idx] = -np.sum(g_ao_atom, axis=0)
        grad_ao += g_ao_atom

    _check_finite_array(grad_ao, "xc_ao_gradient")
    _check_finite_array(grad_wt, "xc_weight_gradient")
    return grad_ao, grad_wt


def contract_xc_gradient_uks(
    system: MolecularSystem,
    basis: BasisSet,
    grid: MolecularGrid,
    density_alpha: np.ndarray,
    density_beta: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
    include_grid_translation: bool = True,
    include_weight_gradient: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the analytical spin-polarized UKS XC nuclear gradient in CPU float64.

    Evaluates ``(grad_xc_ao, grad_xc_weight)`` across bounded 32 MiB grid
    chunks with exact spin-resolved ``(v_rho_a, v_rho_b, v_sigma_aa,
    v_sigma_ab, v_sigma_bb)`` contractions, moving-grid parent-atom translation,
    and analytical Becke 1988 fuzzy-Voronoi quadrature weight derivatives.

    Args:
        system: Target `MolecularSystem` in Bohr.
        basis: Validated orbital `BasisSet` matching ``system``.
        grid: Validated `MolecularGrid` built for ``system``.
        density_alpha: Symmetric alpha AO density matrix ``(n_ao, n_ao)``.
        density_beta: Symmetric beta AO density matrix ``(n_ao, n_ao)``.
        functional: Canonical functional name or `FunctionalSpec`.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.
        include_grid_translation: Whether to include the moving-grid parent-atom
            translation term ``dr_g / dR_A = I_3``. Defaults to ``True``.
        include_weight_gradient: Whether to compute the analytical Becke
            quadrature weight derivative term. Defaults to ``True``.

    Returns:
        Tuple ``(grad_xc_ao, grad_xc_weight)`` of contiguous float64 arrays
        with shape ``(n_atoms, 3)`` in Hartree/bohr.

    Raises:
        ValueError: If any argument has invalid type, shape, or non-finite
            entries.
    """

    _validate_basis_matches_system(system, basis, "basis")
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    if not isinstance(include_grid_translation, bool):
        msg = (
            "include_grid_translation must be a bool, "
            f"got {include_grid_translation!r}"
        )
        raise ValueError(msg)
    if not isinstance(include_weight_gradient, bool):
        msg = (
            "include_weight_gradient must be a bool, "
            f"got {include_weight_gradient!r}"
        )
        raise ValueError(msg)
    spec = resolve_functional(functional)
    floor = _require_finite_real_scalar(density_floor, "density_floor")
    if floor <= 0.0:
        msg = f"density_floor must be strictly positive, got {density_floor!r}"
        raise ValueError(msg)

    n_atoms = system.n_atoms
    n_ao = basis.n_ao
    pa_raw = _as_real_f64_contiguous(density_alpha, "density_alpha")
    pb_raw = _as_real_f64_contiguous(density_beta, "density_beta")
    if pa_raw.shape != (n_ao, n_ao) or pb_raw.shape != (n_ao, n_ao):
        msg = f"density_alpha and density_beta must have shape {(n_ao, n_ao)}"
        raise ValueError(msg)
    _check_finite_array(pa_raw, "density_alpha")
    _check_finite_array(pb_raw, "density_beta")
    pa_sym = np.ascontiguousarray(0.5 * pa_raw + 0.5 * pa_raw.T, dtype=np.float64)
    pb_sym = np.ascontiguousarray(0.5 * pb_raw + 0.5 * pb_raw.T, dtype=np.float64)
    has_beta = bool(np.any(pb_sym))

    grad_ao = np.zeros((n_atoms, 3), dtype=np.float64)
    grad_wt = np.zeros((n_atoms, 3), dtype=np.float64)
    if not spec.has_dft_xc or grid.n_grid == 0:
        return grad_ao, grad_wt
    _validate_grid_geometry(
        grid,
        system,
        require_atom_positions=include_grid_translation or include_weight_gradient,
    )

    ao_atom_idx = _ao_atom_indices(basis)
    chunk_size = _chunk_size_for_ao_deriv2(n_ao, is_gga=spec.is_gga)
    sorted_atoms = bool(np.all(grid.atom_indices[:-1] <= grid.atom_indices[1:]))
    positions, pair_dist, pair_unit, a_ij = _becke_geometry_tables(system)

    for atom_idx in range(n_atoms):
        g_ao_atom = np.zeros((n_atoms, 3), dtype=np.float64)
        for coords_blk, w_blk, _ in _iter_atom_grid_chunks(
            grid, atom_idx, chunk_size, sorted_atoms=sorted_atoms
        ):
            ao_blk = (
                eval_ao_on_grid_deriv2(basis, coords_blk)
                if spec.is_gga
                else eval_ao_on_grid(basis, coords_blk, deriv=1)
            )
            chi = ao_blk[0]
            fa_mat = chi @ pa_sym
            rho_a = np.einsum("gi,gi->g", fa_mat, chi)
            if has_beta:
                fb_mat = chi @ pb_sym
                rho_b = np.einsum("gi,gi->g", fb_mat, chi)
            else:
                fb_mat = None
                rho_b = np.zeros_like(rho_a)

            if spec.is_gga:
                gax = 2.0 * np.einsum("gi,gi->g", fa_mat, ao_blk[1])
                gay = 2.0 * np.einsum("gi,gi->g", fa_mat, ao_blk[2])
                gaz = 2.0 * np.einsum("gi,gi->g", fa_mat, ao_blk[3])
                grad_a = np.column_stack((gax, gay, gaz))
                if has_beta:
                    assert fb_mat is not None
                    gbx = 2.0 * np.einsum("gi,gi->g", fb_mat, ao_blk[1])
                    gby = 2.0 * np.einsum("gi,gi->g", fb_mat, ao_blk[2])
                    gbz = 2.0 * np.einsum("gi,gi->g", fb_mat, ao_blk[3])
                    grad_b = np.column_stack((gbx, gby, gbz))
                else:
                    grad_b = np.zeros_like(grad_a)
                s_aa: np.ndarray | None = np.sum(grad_a * grad_a, axis=1)
                s_ab: np.ndarray | None = np.sum(grad_a * grad_b, axis=1)
                s_bb: np.ndarray | None = np.sum(grad_b * grad_b, axis=1)
            else:
                grad_a = None
                grad_b = None
                s_aa = None
                s_ab = None
                s_bb = None

            xc = eval_xc_uks(
                spec,
                rho_a,
                rho_b,
                sigma_aa=s_aa,
                sigma_ab=s_ab,
                sigma_bb=s_bb,
                density_floor=floor,
            )
            if spec.is_gga:
                assert grad_a is not None and grad_b is not None
                b_wa: np.ndarray | None = w_blk[:, None] * (
                    (2.0 * xc.v_sigma_aa)[:, None] * grad_a
                    + xc.v_sigma_ab[:, None] * grad_b
                )
                b_wb: np.ndarray | None = (
                    w_blk[:, None]
                    * (
                        (2.0 * xc.v_sigma_bb)[:, None] * grad_b
                        + xc.v_sigma_ab[:, None] * grad_a
                    )
                    if has_beta
                    else None
                )
            else:
                b_wa = None
                b_wb = None

            _accumulate_spin_ao_xc_grad_chunk(
                ao_blk,
                pa_sym,
                fa_mat,
                w_blk * xc.v_rho_a,
                b_wa,
                ao_atom_idx,
                g_ao_atom,
                is_gga=spec.is_gga,
            )
            if has_beta:
                assert fb_mat is not None
                _accumulate_spin_ao_xc_grad_chunk(
                    ao_blk,
                    pb_sym,
                    fb_mat,
                    w_blk * xc.v_rho_b,
                    b_wb,
                    ao_atom_idx,
                    g_ao_atom,
                    is_gga=spec.is_gga,
                )
            if include_weight_gradient and n_atoms >= 2:
                _accumulate_becke_weight_gradient_chunk(
                    coords_blk,
                    w_blk * xc.exc,
                    atom_idx,
                    positions,
                    pair_dist,
                    pair_unit,
                    a_ij,
                    grad_wt,
                )

        if include_grid_translation:
            g_ao_atom[atom_idx] = 0.0
            g_ao_atom[atom_idx] = -np.sum(g_ao_atom, axis=0)
        grad_ao += g_ao_atom

    _check_finite_array(grad_ao, "xc_ao_gradient")
    _check_finite_array(grad_wt, "xc_weight_gradient")
    return grad_ao, grad_wt


def contract_eri_2c_lr_gradient(
    aux_basis: BasisSet,
    gamma_2c: np.ndarray,
    omega: float,
    *,
    n_atoms: int | None = None,
) -> np.ndarray:
    """Contract range-separated two-center Coulomb metric derivatives in CPU float64.

    Evaluates ``sum_{P,Q} gamma_2c[P, Q] d(P | erf(omega * r12)/r12 | Q) / dR``
    using the exact attenuated McMurchie-Davidson kernel with
    ``rho_eff = rho * omega^2 / (rho + omega^2)`` and scalar prefactor
    ``omega / sqrt(rho + omega^2)``.

    Args:
        aux_basis: Auxiliary `BasisSet` instance.
        gamma_2c: Symmetric float64 matrix of shape ``(n_aux, n_aux)``.
        omega: Nonnegative range-separation parameter in inverse Bohr. Returns
            zeros when ``omega == 0.0``.
        n_atoms: Optional atom count. Inferred from ``aux_basis`` when omitted.

    Returns:
        Contiguous float64 gradient array of shape ``(n_atoms, 3)`` in
        Hartree/bohr with exact zero sum across atoms.

    Raises:
        ValueError: If inputs are invalid, ``omega`` is negative or non-finite,
            or intermediate values overflow.
    """

    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    w_val = _validate_nonneg_real(omega, "omega")
    n_aux = aux_basis.n_ao
    g2_raw = _as_real_f64_contiguous(gamma_2c, "gamma_2c")
    if g2_raw.shape != (n_aux, n_aux):
        msg = f"gamma_2c must have shape {(n_aux, n_aux)}, got {g2_raw.shape}"
        raise ValueError(msg)
    _check_finite_array(g2_raw, "gamma_2c")
    g2 = np.ascontiguousarray(0.5 * g2_raw + 0.5 * g2_raw.T, dtype=np.float64)

    n_at = _resolve_n_atoms((aux_basis,), n_atoms)
    grad = np.zeros((n_at, 3), dtype=np.float64)
    if w_val == 0.0 or not np.any(g2):
        return grad

    subs = _expand_basis_grad(aux_basis)
    groups = _group_aux_by_l_grad(subs, spherical=aux_basis.spherical)

    for gi_idx, gp in enumerate(groups):
        lp = gp.ang
        n_fp = gp.n_func
        for gj_idx in range(gi_idx, len(groups)):
            gq = groups[gj_idx]
            lq = gq.ang
            n_fq = gq.n_func
            l_tot = lp + lq + 1
            n_tuv_tot = _tuv_count(l_tot)

            if aux_basis.spherical:
                r_g_elems = n_cart(lp) * n_cart(lq)
            else:
                r_g_elems = _tuv_count(lp) * _tuv_count(lq) + n_fp * _tuv_count(lq)
            bytes_per_pair = max(1, 24 * n_tuv_tot + 16 * r_g_elems)
            max_pairs = max(1, _ERI2C_GRAD_SCRATCH_CAP_BYTES // bytes_per_pair)
            side = max(1, int(math.sqrt(max_pairs)))
            p_chunks = _shell_slice_chunks(gp.prim_starts, gp.exponents.size, side)
            q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, side)

            add_idx_axes = [
                _tuv_add_table_shifted(
                    lp,
                    lq,
                    axis,
                    bra_exact_deg=aux_basis.spherical,
                    ket_exact_deg=aux_basis.spherical,
                )
                for axis in range(3)
            ]
            if aux_basis.spherical:
                c_p = cart_to_sph_matrix(lp)
                c_q = cart_to_sph_matrix(lq)

            for p_sh0, p_sh1, pp0, pp1 in p_chunks:
                n_pp = pp1 - pp0
                n_psh = p_sh1 - p_sh0
                p_rel_starts = gp.prim_starts[p_sh0:p_sh1] - pp0
                p_ao_idx = _ao_indices_for_shell_chunk(gp.ao_starts[p_sh0:p_sh1], n_fp)
                p_atoms = gp.atom_indices[p_sh0:p_sh1]
                exp_p = gp.exponents[pp0:pp1]
                cen_p = gp.centers[pp0:pp1]

                for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                    if gi_idx == gj_idx and q_sh1 <= p_sh0:
                        continue
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    q_atoms = gq.atom_indices[q_sh0:q_sh1]
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    weight = 1.0 if (gi_idx == gj_idx and p_sh0 == q_sh0) else 2.0
                    g_sub = weight * g2[np.ix_(p_ao_idx, q_ao_idx)].reshape(
                        n_psh, n_fp, n_qsh, n_fq
                    )

                    alpha = exp_p[:, None]
                    beta = exp_q[None, :]
                    with np.errstate(**_IGNORE_FP):
                        p_sum = alpha + beta
                        rho = (alpha / p_sum) * beta
                        rho_eff, theta = _attenuated_rho_and_scale(rho, w_val)
                        pref = (_TWO_PI_5_2 * theta) / (alpha * beta * np.sqrt(p_sum))
                    if (
                        not np.all(np.isfinite(p_sum))
                        or not np.all(np.isfinite(rho_eff))
                        or not np.all(np.isfinite(pref))
                    ):
                        msg = "range-separated 2c ERI gradient prefactor overflowed"
                        raise ValueError(msg)

                    disp = (cen_p[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho_eff.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )

                    with np.errstate(**_IGNORE_FP):
                        if aux_basis.spherical:
                            assert gp.sph_scale_bra is not None and gq.sph_scale_ket is not None
                            scale = (
                                pref
                                * gp.sph_scale_bra[pp0:pp1, None]
                                * gq.sph_scale_ket[None, qp0:qp1]
                            )
                            r_scaled = r_tot * scale[None, :, :]
                        else:
                            assert gp.cart_h_bra is not None and gq.cart_h_ket is not None
                            r_scaled = r_tot * pref[None, :, :]
                            hp = gp.cart_h_bra[pp0:pp1]
                            hq = gq.cart_h_ket[qp0:qp1]

                        for axis in range(3):
                            r_g = r_scaled[add_idx_axes[axis]]
                            if aux_basis.spherical:
                                if lp >= 2:
                                    r_g = np.tensordot(c_p, r_g, axes=([1], [0]))
                                if lq >= 2:
                                    r_g = np.tensordot(c_q, r_g, axes=([1], [1])).transpose(
                                        1, 0, 2, 3
                                    )
                                dj_blk = np.add.reduceat(r_g, p_rel_starts, axis=2)
                                dj_blk = np.add.reduceat(dj_blk, q_rel_starts, axis=3)
                            else:
                                tmp = np.einsum("pmk,klpq->mlpq", hp, r_g)
                                dj_prim = np.einsum("qnl,mlpq->mnpq", hq, tmp)
                                dj_blk = np.add.reduceat(dj_prim, p_rel_starts, axis=2)
                                dj_blk = np.add.reduceat(dj_blk, q_rel_starts, axis=3)

                            pair_c = np.einsum("pmqn,mnpq->pq", g_sub, dj_blk)
                            np.add.at(grad[:, axis], p_atoms, np.sum(pair_c, axis=1))
                            np.add.at(grad[:, axis], q_atoms, -np.sum(pair_c, axis=0))

    _check_finite_array(grad, "eri_2c_lr_gradient")
    return grad


def contract_eri_3c_lr_gradient(
    basis: BasisSet,
    aux_basis: BasisSet,
    gamma_3c: np.ndarray,
    omega: float,
    *,
    pair_screen_tol: float = 1e-15,
    n_atoms: int | None = None,
) -> np.ndarray:
    """Contract range-separated three-center ERI derivatives in CPU float64.

    Evaluates ``sum_{P,mu,nu} gamma_3c[P, mu, nu] d(P | erf(omega * r12)/r12 |
    mu nu) / dR`` on the fly in bounded 64 MiB chunks with exact translational
    invariance across atoms.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        gamma_3c: Float64 tensor of shape ``(n_aux, n_ao, n_ao)`` symmetric in
            the last two axes.
        omega: Nonnegative range-separation parameter in inverse Bohr. Returns
            zeros when ``omega == 0.0``.
        pair_screen_tol: Conservative primitive-pair screening threshold.
            Defaults to ``1e-15``. Set to ``0.0`` to disable screening.
        n_atoms: Optional atom count. Inferred from ``basis`` and ``aux_basis``
            when omitted.

    Returns:
        Contiguous float64 gradient array of shape ``(n_atoms, 3)`` in
        Hartree/bohr with exact zero sum across atoms.

    Raises:
        ValueError: If any argument is invalid or intermediate values overflow.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    w_val = _validate_nonneg_real(omega, "omega")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")

    n_ao = basis.n_ao
    n_aux = aux_basis.n_ao
    g3 = _as_real_f64_contiguous(gamma_3c, "gamma_3c")
    if g3.shape != (n_aux, n_ao, n_ao):
        msg = f"gamma_3c must have shape {(n_aux, n_ao, n_ao)}, got {g3.shape}"
        raise ValueError(msg)
    _check_finite_array(g3, "gamma_3c")

    n_at = _resolve_n_atoms((basis, aux_basis), n_atoms)
    grad = np.zeros((n_at, 3), dtype=np.float64)
    if w_val == 0.0 or not np.any(g3):
        return grad

    ao_subs = _expand_basis_grad(basis)
    aux_subs = _expand_basis_grad(aux_basis)
    ao_buckets = _group_shell_pairs_by_l_grad(ao_subs)
    aux_groups = _group_aux_by_l_grad(aux_subs, spherical=aux_basis.spherical)

    max_g3 = 0.0
    if screen_tol > 0.0:
        for p0 in range(0, n_aux, 64):
            blk_max = float(np.max(np.abs(g3[p0 : p0 + 64])))
            if blk_max > max_g3:
                max_g3 = blk_max
    log_aux_scale = (
        _aux_grad_screening_log_scale(aux_subs, max_g3) if screen_tol > 0.0 else 0.0
    )

    for (l_a, l_b), pairs in ao_buckets.items():
        l_ab = l_a + l_b
        n_tuv_ab = _tuv_count(l_ab)
        n_tuv_ab1 = _tuv_count(l_ab + 1)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        n_ab = n_fa * n_fb

        (
            kept_all,
            starts_all,
            alpha_all,
            beta_all,
            p_all,
            p_pos_all,
            pa_all,
            pb_all,
            k_all,
            c_all,
        ) = _collect_ao_pair_batch_grad(
            ao_subs,
            pairs,
            l_a,
            l_b,
            screen_tol=screen_tol,
            log_aux_scale=log_aux_scale,
        )
        if not kept_all:
            continue

        n_pp_total = p_all.shape[0]
        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        max_pp_e = max(
            1,
            _ERI3C_GRAD_SCRATCH_CAP_BYTES // max(1, 48 * (n_ca * n_cb + n_ab) * n_tuv_ab1),
        )
        ao_chunks = _shell_slice_chunks(starts_all, n_pp_total, min(max_pp_e, 256))

        for sp0, sp1, pp0, pp1 in ao_chunks:
            n_pp = pp1 - pp0
            n_sp = sp1 - sp0
            sp_starts = starts_all[sp0:sp1] - pp0
            chunk_kept = kept_all[sp0:sp1]
            alpha_c = alpha_all[pp0:pp1]
            beta_c = beta_all[pp0:pp1]
            p_c = p_all[pp0:pp1]
            p_pos_c = p_pos_all[pp0:pp1]
            pa_c = pa_all[pp0:pp1]
            pb_c = pb_all[pp0:pp1]
            with np.errstate(**_IGNORE_FP):
                kc_ab = k_all[pp0:pp1] * c_all[pp0:pp1]

            e_3d, e_3d_ds, mask_bra = _build_pair_e3d_and_grad_small(
                l_a,
                l_b,
                alpha_c,
                beta_c,
                p_c,
                pa_c,
                pb_c,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )
            atoms_a = np.array([ao_subs[ia].atom_index for ia, _ in chunk_kept], dtype=np.intp)
            atoms_b = np.array([ao_subs[ib].atom_index for _, ib in chunk_kept], dtype=np.intp)

            for gq in aux_groups:
                lq = gq.ang
                n_fq = gq.n_func
                l_tot = l_ab + lq + 1
                n_tuv_tot = _tuv_count(l_tot)

                r_g_per_q = (
                    16 * n_tuv_ab1 * n_cart(lq)
                    if aux_basis.spherical
                    else 8 * n_tuv_ab1 * _tuv_count(lq)
                )
                bytes_per_q = max(
                    1,
                    (24 * n_tuv_tot + r_g_per_q + 8 * (n_tuv_ab1 + n_ab) * n_fq) * n_pp,
                )
                max_q = max(1, _ERI3C_GRAD_SCRATCH_CAP_BYTES // bytes_per_q)
                q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, max_q)

                add_idx_bra = _tuv_add_table(l_ab + 1, lq, ket_exact_deg=aux_basis.spherical)
                add_idx_aux = [
                    _tuv_add_table_shifted(
                        l_ab,
                        lq,
                        axis,
                        bra_exact_deg=False,
                        ket_exact_deg=aux_basis.spherical,
                    )
                    for axis in range(3)
                ]
                if aux_basis.spherical:
                    c_q = cart_to_sph_matrix(lq)
                    n_cq = c_q.shape[1]
                    assert gq.sph_scale_ket is not None
                else:
                    assert gq.cart_h_ket is not None

                for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    q_atoms = gq.atom_indices[q_sh0:q_sh1]
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    g_chunk = np.empty((n_sp, n_ab, n_fq, n_qsh), dtype=np.float64)
                    for s_i, (ia_sh, ib_sh) in enumerate(chunk_kept):
                        sa = ao_subs[ia_sh]
                        sb = ao_subs[ib_sh]
                        blk_g = g3[q_ao_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop]
                        blk_g_sym = 0.5 * (
                            blk_g
                            + g3[
                                q_ao_idx, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop
                            ].transpose(0, 2, 1)
                        )
                        weight = 1.0 if ia_sh == ib_sh else 2.0
                        g_chunk[s_i] = (
                            weight
                            * blk_g_sym.reshape(n_qsh, n_fq, n_ab).transpose(2, 1, 0)
                        )

                    with np.errstate(**_IGNORE_FP):
                        pq_sum = p_c[:, None] + exp_q[None, :]
                        rho = (p_c[:, None] / pq_sum) * exp_q[None, :]
                        rho_eff, theta = _attenuated_rho_and_scale(rho, w_val)
                        pref = (
                            (_TWO_PI_5_2 * kc_ab[:, None] * theta)
                            / (p_c[:, None] * exp_q[None, :] * np.sqrt(pq_sum))
                        )
                    if (
                        not np.all(np.isfinite(pq_sum))
                        or not np.all(np.isfinite(rho_eff))
                        or not np.all(np.isfinite(pref))
                    ):
                        msg = "range-separated 3c ERI gradient prefactor overflowed"
                        raise ValueError(msg)

                    disp = (p_pos_c[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho_eff.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )

                    with np.errstate(**_IGNORE_FP):
                        if aux_basis.spherical:
                            assert gq.sph_scale_ket is not None
                            r_tot *= (pref * gq.sph_scale_ket[None, qp0:qp1])[None, :, :]
                        else:
                            assert gq.cart_h_ket is not None
                            r_tot *= pref[None, :, :]
                            hq = gq.cart_h_ket[qp0:qp1]

                        if aux_basis.spherical:
                            r_g_bra = r_tot[add_idx_bra]
                            if lq >= 2:
                                r_g_2d = np.ascontiguousarray(
                                    r_g_bra.transpose(1, 0, 2, 3)
                                ).reshape(n_cq, n_tuv_ab1 * n_pp * n_qp)
                                r_sph = (c_q @ r_g_2d).reshape(n_fq, n_tuv_ab1, n_pp, n_qp)
                                r_for_bra = np.ascontiguousarray(
                                    r_sph.transpose(2, 1, 0, 3)
                                ).reshape(n_pp, n_tuv_ab1, n_fq * n_qp)
                            else:
                                r_for_bra = np.ascontiguousarray(
                                    r_g_bra.transpose(2, 0, 1, 3)
                                ).reshape(n_pp, n_tuv_ab1, n_fq * n_qp)
                        else:
                            r_g_bra = r_tot[add_idx_bra]
                            r_sph = np.einsum("qmk,tkpq->ptmq", hq, r_g_bra)
                            r_for_bra = np.ascontiguousarray(r_sph).reshape(
                                n_pp, n_tuv_ab1, n_fq * n_qp
                            )

                        for axis in range(3):
                            deri_small_pp = np.matmul(e_3d_ds[axis], r_for_bra).reshape(
                                n_pp, n_ab, n_fq, n_qp
                            )

                            if aux_basis.spherical:
                                r_g_aux = -r_tot[add_idx_aux[axis]]
                                if lq >= 2:
                                    r_g_2d = np.ascontiguousarray(
                                        r_g_aux.transpose(1, 0, 2, 3)
                                    ).reshape(n_cq, n_tuv_ab * n_pp * n_qp)
                                    r_sph = (c_q @ r_g_2d).reshape(n_fq, n_tuv_ab, n_pp, n_qp)
                                    r_for_aux = np.ascontiguousarray(
                                        r_sph.transpose(2, 1, 0, 3)
                                    ).reshape(n_pp, n_tuv_ab, n_fq * n_qp)
                                else:
                                    r_for_aux = np.ascontiguousarray(
                                        r_g_aux.transpose(2, 0, 1, 3)
                                    ).reshape(n_pp, n_tuv_ab, n_fq * n_qp)
                            else:
                                r_g_aux = -r_tot[add_idx_aux[axis]]
                                r_sph = np.einsum("qmk,tkpq->ptmq", hq, r_g_aux)
                                r_for_aux = np.ascontiguousarray(r_sph).reshape(
                                    n_pp, n_tuv_ab, n_fq * n_qp
                                )

                            deri_aux_pp = np.matmul(e_3d, r_for_aux).reshape(
                                n_pp, n_ab, n_fq, n_qp
                            )
                            deri_bra_pp = np.where(
                                mask_bra[:, None, None, None],
                                deri_small_pp,
                                -(deri_small_pp + deri_aux_pp),
                            )

                            deri_bra_sp = np.add.reduceat(deri_bra_pp, sp_starts, axis=0)
                            deri_aux_sp = np.add.reduceat(deri_aux_pp, sp_starts, axis=0)
                            if n_qsh < n_qp:
                                deri_bra_sp = np.add.reduceat(deri_bra_sp, q_rel_starts, axis=3)
                                deri_aux_sp = np.add.reduceat(deri_aux_sp, q_rel_starts, axis=3)
                            d_bra = np.einsum("smfq,smfq->sq", g_chunk, deri_bra_sp)
                            d_aux = np.einsum("smfq,smfq->sq", g_chunk, deri_aux_sp)
                            d_ket = -(d_bra + d_aux)
                            np.add.at(grad[:, axis], atoms_a, np.sum(d_bra, axis=1))
                            np.add.at(grad[:, axis], q_atoms, np.sum(d_aux, axis=0))
                            np.add.at(grad[:, axis], atoms_b, np.sum(d_ket, axis=1))

    _check_finite_array(grad, "eri_3c_lr_gradient")
    return grad


@dataclass(frozen=True)
class RKSGradientConfig:
    """Configuration for closed-shell RI-RKS analytical nuclear gradients.

    Attributes:
        backend: Execution backend selector for full-range 3c ERI and QM/MM
            point-charge gradients, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, follows the resolved
            gradient backend.
    """

    backend: GradBackend = "auto"
    schwarz_tol: float | None = None
    eri_precision: EriPrecision | None = None
    eri_backend: EriBackend | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", validate_grad_backend(self.backend))
        object.__setattr__(
            self,
            "schwarz_tol",
            _validate_optional_nonneg_real(self.schwarz_tol, "schwarz_tol"),
        )
        object.__setattr__(
            self,
            "eri_precision",
            _validate_optional_eri_precision(self.eri_precision, "eri_precision"),
        )
        object.__setattr__(
            self,
            "eri_backend",
            _validate_optional_eri_backend(self.eri_backend, "eri_backend"),
        )


@dataclass(frozen=True)
class UKSGradientConfig:
    """Configuration for open-shell RI-UKS analytical nuclear gradients.

    Attributes:
        backend: Execution backend selector for full-range 3c ERI and QM/MM
            point-charge gradients, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, follows the resolved
            gradient backend.
    """

    backend: GradBackend = "auto"
    schwarz_tol: float | None = None
    eri_precision: EriPrecision | None = None
    eri_backend: EriBackend | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", validate_grad_backend(self.backend))
        object.__setattr__(
            self,
            "schwarz_tol",
            _validate_optional_nonneg_real(self.schwarz_tol, "schwarz_tol"),
        )
        object.__setattr__(
            self,
            "eri_precision",
            _validate_optional_eri_precision(self.eri_precision, "eri_precision"),
        )
        object.__setattr__(
            self,
            "eri_backend",
            _validate_optional_eri_backend(self.eri_backend, "eri_backend"),
        )


@dataclass(frozen=True)
class RKSGradientResult:
    """Analytical nuclear gradient result for closed-shell RI-RKS.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total analytical nuclear gradient ``dE/dR`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Analytical nuclear forces ``-dE/dR`` of shape ``(n_atoms, 3)``
            in Hartree/bohr.
        nuclear_gradient: Nuclear-nuclear (and optional nuclear-MM) repulsion
            gradient ``(n_atoms, 3)``.
        one_electron_gradient: Combined core-Hamiltonian (including optional
            point-charge embedding) and Pulay overlap gradient ``(n_atoms, 3)``.
        two_electron_gradient: Resolution-of-the-identity Coulomb, full-range
            exchange, and range-separated exchange gradient ``(n_atoms, 3)``.
        xc_gradient: Total semilocal XC grid gradient ``xc_ao_gradient +
            xc_weight_gradient`` of shape ``(n_atoms, 3)``.
        xc_ao_gradient: XC basis-center AO Pulay plus moving-grid translation
            gradient ``(n_atoms, 3)``.
        xc_weight_gradient: Analytical Becke 1988 quadrature weight nuclear
            gradient ``(n_atoms, 3)``.
        total_energy: Total RI-RKS energy in Hartree.
        functional: Canonical lowercase functional name.
        grid_level: Quadrature grid quality preset used.
        mm_gradient: Optional analytical gradient on MM point charges of shape
            ``(n_mm, 3)`` in Hartree/bohr when ``point_charges`` is provided,
            otherwise ``None``.
        mm_forces: Optional analytical forces ``-mm_gradient`` on MM point
            charges of shape ``(n_mm, 3)`` in Hartree/bohr when
            ``point_charges`` is provided, otherwise ``None``.
        scf_result: SCF state of this gradient if ``keep_scf_result=True``,
            otherwise ``None``. A grid that the driver built is left out. Not
            compared.
    """

    gradient: np.ndarray
    forces: np.ndarray
    nuclear_gradient: np.ndarray
    one_electron_gradient: np.ndarray
    two_electron_gradient: np.ndarray
    xc_gradient: np.ndarray
    xc_ao_gradient: np.ndarray
    xc_weight_gradient: np.ndarray
    total_energy: float
    functional: str
    grid_level: GridLevel
    mm_gradient: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    scf_result: RKSResult | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        if not isinstance(self.functional, str) or not self.functional.strip():
            msg = f"functional must be a nonempty string, got {self.functional!r}"
            raise ValueError(msg)
        if not isinstance(self.grid_level, str) or self.grid_level not in (
            "coarse",
            "medium",
            "fine",
        ):
            msg = f"grid_level must be 'coarse', 'medium', or 'fine', got {self.grid_level!r}"
            raise ValueError(msg)

        gradient = _freeze_grad_array(grad_raw, n_atoms, "gradient")
        forces = _freeze_grad_array(self.forces, n_atoms, "forces")
        nuc_grad = _freeze_grad_array(self.nuclear_gradient, n_atoms, "nuclear_gradient")
        one_grad = _freeze_grad_array(
            self.one_electron_gradient, n_atoms, "one_electron_gradient"
        )
        two_grad = _freeze_grad_array(
            self.two_electron_gradient, n_atoms, "two_electron_gradient"
        )
        xc_grad = _freeze_grad_array(self.xc_gradient, n_atoms, "xc_gradient")
        xc_ao_grad = _freeze_grad_array(self.xc_ao_gradient, n_atoms, "xc_ao_gradient")
        xc_wt_grad = _freeze_grad_array(self.xc_weight_gradient, n_atoms, "xc_weight_gradient")
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")
        g_mm, f_mm = _freeze_mm_grad_pair(self.mm_gradient, self.mm_forces)

        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "nuclear_gradient", nuc_grad)
        object.__setattr__(self, "one_electron_gradient", one_grad)
        object.__setattr__(self, "two_electron_gradient", two_grad)
        object.__setattr__(self, "xc_gradient", xc_grad)
        object.__setattr__(self, "xc_ao_gradient", xc_ao_grad)
        object.__setattr__(self, "xc_weight_gradient", xc_wt_grad)
        object.__setattr__(self, "total_energy", e_tot)
        object.__setattr__(self, "functional", self.functional.strip().lower())
        object.__setattr__(self, "mm_gradient", g_mm)
        object.__setattr__(self, "mm_forces", f_mm)

    def __eq__(self, other: object) -> bool:
        """Compare two `RKSGradientResult` instances by exact value equality."""

        if not isinstance(other, RKSGradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.functional == other.functional
            and self.grid_level == other.grid_level
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.nuclear_gradient, other.nuclear_gradient)
            and np.array_equal(self.one_electron_gradient, other.one_electron_gradient)
            and np.array_equal(self.two_electron_gradient, other.two_electron_gradient)
            and np.array_equal(self.xc_gradient, other.xc_gradient)
            and np.array_equal(self.xc_ao_gradient, other.xc_ao_gradient)
            and np.array_equal(self.xc_weight_gradient, other.xc_weight_gradient)
            and _optional_arrays_equal(self.mm_gradient, other.mm_gradient)
            and _optional_arrays_equal(self.mm_forces, other.mm_forces)
        )


@dataclass(frozen=True)
class UKSGradientResult:
    """Analytical nuclear gradient result for open-shell RI-UKS.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total analytical nuclear gradient ``dE/dR`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Analytical nuclear forces ``-dE/dR`` of shape ``(n_atoms, 3)``
            in Hartree/bohr.
        nuclear_gradient: Nuclear-nuclear (and optional nuclear-MM) repulsion
            gradient ``(n_atoms, 3)``.
        one_electron_gradient: Combined core-Hamiltonian (including optional
            point-charge embedding) and Pulay overlap gradient ``(n_atoms, 3)``.
        two_electron_gradient: Resolution-of-the-identity Coulomb, full-range
            exchange, and range-separated exchange gradient ``(n_atoms, 3)``.
        xc_gradient: Total semilocal XC grid gradient ``xc_ao_gradient +
            xc_weight_gradient`` of shape ``(n_atoms, 3)``.
        xc_ao_gradient: XC basis-center AO Pulay plus moving-grid translation
            gradient ``(n_atoms, 3)``.
        xc_weight_gradient: Analytical Becke 1988 quadrature weight nuclear
            gradient ``(n_atoms, 3)``.
        total_energy: Total RI-UKS energy in Hartree.
        s_squared: Expectation value ``<S^2>`` of the Kohn-Sham determinant.
        functional: Canonical lowercase functional name.
        grid_level: Quadrature grid quality preset used.
        mm_gradient: Optional analytical gradient on MM point charges of shape
            ``(n_mm, 3)`` in Hartree/bohr when ``point_charges`` is provided,
            otherwise ``None``.
        mm_forces: Optional analytical forces ``-mm_gradient`` on MM point
            charges of shape ``(n_mm, 3)`` in Hartree/bohr when
            ``point_charges`` is provided, otherwise ``None``.
        scf_result: SCF state of this gradient if ``keep_scf_result=True``,
            otherwise ``None``. A grid that the driver built is left out. Not
            compared.
    """

    gradient: np.ndarray
    forces: np.ndarray
    nuclear_gradient: np.ndarray
    one_electron_gradient: np.ndarray
    two_electron_gradient: np.ndarray
    xc_gradient: np.ndarray
    xc_ao_gradient: np.ndarray
    xc_weight_gradient: np.ndarray
    total_energy: float
    s_squared: float
    functional: str
    grid_level: GridLevel
    mm_gradient: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    scf_result: UKSResult | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        if not isinstance(self.functional, str) or not self.functional.strip():
            msg = f"functional must be a nonempty string, got {self.functional!r}"
            raise ValueError(msg)
        if not isinstance(self.grid_level, str) or self.grid_level not in (
            "coarse",
            "medium",
            "fine",
        ):
            msg = f"grid_level must be 'coarse', 'medium', or 'fine', got {self.grid_level!r}"
            raise ValueError(msg)

        gradient = _freeze_grad_array(grad_raw, n_atoms, "gradient")
        forces = _freeze_grad_array(self.forces, n_atoms, "forces")
        nuc_grad = _freeze_grad_array(self.nuclear_gradient, n_atoms, "nuclear_gradient")
        one_grad = _freeze_grad_array(
            self.one_electron_gradient, n_atoms, "one_electron_gradient"
        )
        two_grad = _freeze_grad_array(
            self.two_electron_gradient, n_atoms, "two_electron_gradient"
        )
        xc_grad = _freeze_grad_array(self.xc_gradient, n_atoms, "xc_gradient")
        xc_ao_grad = _freeze_grad_array(self.xc_ao_gradient, n_atoms, "xc_ao_gradient")
        xc_wt_grad = _freeze_grad_array(self.xc_weight_gradient, n_atoms, "xc_weight_gradient")
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")
        s2 = _require_finite_real_scalar(self.s_squared, "s_squared")
        if s2 < 0.0:
            msg = f"s_squared must be nonnegative, got {s2!r}"
            raise ValueError(msg)
        g_mm, f_mm = _freeze_mm_grad_pair(self.mm_gradient, self.mm_forces)

        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "nuclear_gradient", nuc_grad)
        object.__setattr__(self, "one_electron_gradient", one_grad)
        object.__setattr__(self, "two_electron_gradient", two_grad)
        object.__setattr__(self, "xc_gradient", xc_grad)
        object.__setattr__(self, "xc_ao_gradient", xc_ao_grad)
        object.__setattr__(self, "xc_weight_gradient", xc_wt_grad)
        object.__setattr__(self, "total_energy", e_tot)
        object.__setattr__(self, "s_squared", s2)
        object.__setattr__(self, "functional", self.functional.strip().lower())
        object.__setattr__(self, "mm_gradient", g_mm)
        object.__setattr__(self, "mm_forces", f_mm)

    def __eq__(self, other: object) -> bool:
        """Compare two `UKSGradientResult` instances by exact value equality."""

        if not isinstance(other, UKSGradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.s_squared == other.s_squared
            and self.functional == other.functional
            and self.grid_level == other.grid_level
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.nuclear_gradient, other.nuclear_gradient)
            and np.array_equal(self.one_electron_gradient, other.one_electron_gradient)
            and np.array_equal(self.two_electron_gradient, other.two_electron_gradient)
            and np.array_equal(self.xc_gradient, other.xc_gradient)
            and np.array_equal(self.xc_ao_gradient, other.xc_ao_gradient)
            and np.array_equal(self.xc_weight_gradient, other.xc_weight_gradient)
            and _optional_arrays_equal(self.mm_gradient, other.mm_gradient)
            and _optional_arrays_equal(self.mm_forces, other.mm_forces)
        )


def _factorize_metric_2c_lr(
    j2c_lr_sym: np.ndarray,
    *,
    lindep: float,
) -> _MetricFactor | None:
    """Factorize ``J_2c_lr`` via symmetric eigh matching `build_ri_b_lr_tensor`."""

    n_aux = j2c_lr_sym.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        evals, evecs = scipy.linalg.eigh(j2c_lr_sym, check_finite=False)
    if not np.all(np.isfinite(evals)):
        msg = "J_2c_lr eigendecomposition produced non-finite eigenvalues"
        raise ValueError(msg)
    if float(evals[0]) < -1e-8:
        msg = f"J_2c_lr is not positive semidefinite, min eigenvalue = {float(evals[0]):.3e}"
        raise ValueError(msg)
    keep = evals > lindep
    if not np.any(keep):
        return None
    return _MetricFactor(
        mode="eigh",
        n_aux=n_aux,
        n_eff=int(np.sum(keep)),
        chol=None,
        evals_keep=evals[keep],
        evecs_keep=evecs[:, keep],
        evals_drop=evals[~keep],
        evecs_drop=evecs[:, ~keep],
    )


@_admission.workspace_scope()
def _prepare_lr_factor_and_b(
    orb_basis: BasisSet,
    scf_aux: BasisSet,
    omega: float,
    *,
    lindep: float,
    screen_tol: float,
    b_tensor_lr: np.ndarray | None,
) -> tuple[_MetricFactor | None, np.ndarray, np.ndarray | None]:
    """Build or validate ``(factor_lr, b_lr, eri_3c_lr_raw)`` for range-separated exchange."""

    n_ao = orb_basis.n_ao
    n_aux = scf_aux.n_ao
    if omega == 0.0:
        empty = np.zeros((0, n_ao, n_ao), dtype=np.float64)
        empty.setflags(write=False)
        return None, empty, None

    j2c_lr = compute_eri_2c_lr(scf_aux, omega)
    j2c_lr_sym = _symmetrize_matrix(j2c_lr)
    factor_lr = _factorize_metric_2c_lr(j2c_lr_sym, lindep=lindep)
    if factor_lr is None:
        empty = np.zeros((0, n_ao, n_ao), dtype=np.float64)
        empty.setflags(write=False)
        if b_tensor_lr is not None:
            b_arr = _as_real_array(b_tensor_lr, "b_tensor_lr")
            if b_arr.shape != (0, n_ao, n_ao):
                msg = (
                    f"b_tensor_lr shape {b_arr.shape} does not match empty "
                    f"range-separated metric (0, {n_ao}, {n_ao})"
                )
                raise ValueError(msg)
        return None, empty, None

    raw_bytes = 8 * n_aux * n_ao**2
    if b_tensor_lr is None:
        # The projected factor joins the raw integrals. Symmetrizing it streams 64 rows.
        blocks = 2 * min(n_aux, 64) * n_ao**2
        _admission.admit(additional_bytes=int(2 * raw_bytes + 8 * (blocks + n_aux**2)))
        _admission.cover_workspace(raw_bytes)
        eri_3c_lr_raw = compute_eri_3c_lr(
            orb_basis,
            scf_aux,
            omega,
            pair_screen_tol=screen_tol,
        )
        eri_2d = eri_3c_lr_raw.reshape(n_aux, n_ao * n_ao)
        b_2d = factor_lr.apply_inv_sqrt(eri_2d)
        b_lr = np.ascontiguousarray(b_2d.reshape(factor_lr.n_eff, n_ao, n_ao), dtype=np.float64)
        for p0 in range(0, factor_lr.n_eff, 64):
            blk = b_lr[p0 : p0 + 64]
            b_lr[p0 : p0 + 64] = 0.5 * blk + 0.5 * blk.transpose(0, 2, 1)
        _check_finite_array(b_lr, "b_tensor_lr")
        b_lr.setflags(write=False)
        return factor_lr, b_lr, eri_3c_lr_raw

    b_arr = _as_real_array(b_tensor_lr, "b_tensor_lr")
    if b_arr.shape != (factor_lr.n_eff, n_ao, n_ao):
        msg = (
            f"b_tensor_lr shape {b_arr.shape} does not match expected "
            f"({factor_lr.n_eff}, {n_ao}, {n_ao})"
        )
        raise ValueError(msg)
    b_arr = _contiguous_ri_factor(b_arr)
    _check_finite_array(b_arr, "b_tensor_lr")

    # Verify supplied b_tensor_lr matches the expected (basis, aux_basis, omega) gauge.
    sh0 = orb_basis.shells[0]
    probe_shells = [sh0]
    idx_list = list(range(sh0.n_functions))
    if len(orb_basis.shells) > 1:
        sh_last = orb_basis.shells[-1]
        probe_shells.append(sh_last)
        idx_list.extend(range(n_ao - sh_last.n_functions, n_ao))
    probe_orb = BasisSet(
        name="lr-gauge-probe",
        role="orbital",
        spherical=orb_basis.spherical,
        shells=tuple(probe_shells),
        n_ao=len(idx_list),
        max_l=max(sh.angular_momentum for sh in probe_shells),
    )
    e3_probe = compute_eri_3c_lr(probe_orb, scf_aux, omega, pair_screen_tol=screen_tol)
    b_exp = factor_lr.apply_inv_sqrt(e3_probe.reshape(n_aux, -1))
    idx_arr = np.asarray(idx_list, dtype=np.intp)
    b_in_probe = b_arr[:, idx_arr][:, :, idx_arr].reshape(factor_lr.n_eff, -1)
    scale = max(1.0, float(np.max(np.abs(b_in_probe))))
    diff = float(np.max(np.abs(b_exp - b_in_probe)))
    if not np.isfinite(diff) or diff > 1e-7 * scale:
        msg = (
            "b_tensor_lr does not match the orbital basis, auxiliary basis, geometry, "
            "omega, or lindep expected by the analytical gradient solver"
        )
        raise ValueError(msg)

    eri_3c_lr_raw = None
    if factor_lr.has_dropped:
        _admission.admit(additional_bytes=int(raw_bytes))
        _admission.cover_workspace(raw_bytes)
        eri_3c_lr_raw = compute_eri_3c_lr(orb_basis, scf_aux, omega, pair_screen_tol=screen_tol)
    return factor_lr, b_arr, eri_3c_lr_raw


@dataclass(frozen=True)
class _RIGradientModel:
    """Basis, overlap, RI factors and screening that all states of one RI model share.

    ``eri_3c_raw`` is used only if the metric dropped modes.
    """

    orb_basis: BasisSet
    aux_basis: BasisSet
    overlap: np.ndarray
    b_tensor: np.ndarray
    metric: _MetricFactor
    eri_3c_raw: np.ndarray | None = None
    pair_screen_tol: float = 1e-15
    schwarz_tol: float = 0.0
    backend: GradBackend = "cpu"


@dataclass(frozen=True)
class _ClosedShellDensity:
    """Occupied orbitals of a closed-shell state with its two AO density matrices."""

    c_occ: np.ndarray
    density: np.ndarray
    energy_weighted_density: np.ndarray


def _closed_shell_density(
    c_mo: np.ndarray,
    eps_mo: np.ndarray,
    n_occ: int,
    fock_ao: np.ndarray,
    dropped_ao: _DroppedAOSubspace | None,
) -> _ClosedShellDensity:
    """Return the densities, including the response of a dropped part of the AO space."""

    c_occ = np.ascontiguousarray(c_mo[:, :n_occ], dtype=np.float64)
    eps_occ = eps_mo[:n_occ]
    d_mat = 2.0 * (c_occ @ c_occ.T)
    d_mat = 0.5 * d_mat + 0.5 * d_mat.T
    w_mat = 2.0 * ((c_occ * eps_occ[None, :]) @ c_occ.T)
    w_mat = 0.5 * w_mat + 0.5 * w_mat.T
    if dropped_ao is not None:
        w_mat = w_mat + dropped_ao.rhf_delta_w(fock_ao, d_mat)
        w_mat = 0.5 * w_mat + 0.5 * w_mat.T
    return _ClosedShellDensity(c_occ, d_mat, w_mat)


def _contract_closed_shell_gradient(
    sites: MolecularSystem,
    nuclear_charges: np.ndarray,
    ri: _RIGradientModel,
    grid: MolecularGrid,
    spec: FunctionalSpec,
    state: _ClosedShellDensity,
    *,
    density_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the one-electron, full-range RI, XC orbital and XC weight gradients of a state.

    ``sites`` gives the centers of the basis functions and of the grid, with the elements
    that set the Becke radii. Only ``nuclear_charges``, one for each site, attract
    electrons. The caller adds nuclear repulsion and has requested the memory for
    ``gamma_3c``, which is gone on return.
    """

    gamma_3c, gamma_2c = _build_rks_2e_densities(
        ri.b_tensor,
        ri.metric,
        state.c_occ,
        state.density,
        hf_exchange_alpha=spec.hf_exchange_alpha,
        eri_3c_scf_raw=ri.eri_3c_raw,
    )
    g_1e = _contract_1e_gradients(
        sites.positions_bohr,
        nuclear_charges,
        ri.orb_basis,
        state.density,
        state.energy_weighted_density,
    )
    g_2e = _contract_eri_3c_gradient_with_schwarz(
        ri.orb_basis,
        ri.aux_basis,
        gamma_3c,
        pair_screen_tol=ri.pair_screen_tol,
        schwarz_tol=ri.schwarz_tol,
        apply_schwarz=ri.schwarz_tol > 0.0,
        n_atoms=sites.n_atoms,
        backend=ri.backend,
        in_place=True,
    ) - contract_eri_2c_gradient(ri.aux_basis, gamma_2c, n_atoms=sites.n_atoms)
    del gamma_3c, gamma_2c
    g_xc_ao, g_xc_wt = contract_xc_gradient_rks(
        sites, ri.orb_basis, grid, state.density, spec, density_floor=density_floor
    )
    return g_1e, g_2e, g_xc_ao, g_xc_wt


def _build_rks_2e_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_occ: np.ndarray,
    d_mat: np.ndarray,
    *,
    hf_exchange_alpha: float,
    eri_3c_scf_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build full-range RI Coulomb plus scaled exact-exchange densities for RKS."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux
    n_occ = c_occ.shape[1]

    b_d = b_scf.reshape(n_eff, n_ao * n_ao) @ d_mat.ravel()
    c_tot = factor_scf.apply_inv_sqrt_t(b_d[:, None]).ravel()

    gamma_3c = c_tot[:, None, None] * d_mat[None, :, :]
    gamma_2c = 0.5 * np.outer(c_tot, c_tot)

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        e_d_raw = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao) @ d_mat.ravel()
        gamma_2c += factor_scf.dropped_2c_correction(e_d_raw, e_d_raw, coeff=0.5)

    if hf_exchange_alpha != 0.0 and n_occ > 0:
        p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ)))
        b_pij = np.empty((n_eff, n_occ, n_occ), dtype=np.float64)
        for p0 in range(0, n_eff, p_blk):
            p1 = min(n_eff, p0 + p_blk)
            bp = p1 - p0
            tmp = (b_scf[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
            b_pij[p0:p1] = np.einsum("ui,puj->pij", c_occ, tmp)
        tilde_c_2d = factor_scf.apply_inv_sqrt_t(b_pij.reshape(n_eff, n_occ * n_occ))
        tilde_c = tilde_c_2d.reshape(n_aux, n_occ, n_occ)

        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            tc_c = (tilde_c[p0:p1].reshape(bp * n_occ, n_occ) @ c_occ.T).reshape(bp, n_occ, n_ao)
            exch_blk = np.einsum("ui,piv->puv", c_occ, tc_c)
            gamma_3c[p0:p1] -= hf_exchange_alpha * (exch_blk + exch_blk.transpose(0, 2, 1))

        gamma_2c -= hf_exchange_alpha * (tilde_c_2d @ tilde_c_2d.T)

        if factor_scf.has_dropped:
            assert eri_3c_scf_raw is not None
            e_ij_raw = np.empty((n_aux, n_occ, n_occ), dtype=np.float64)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                tmp = (eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(
                    bp, n_ao, n_occ
                )
                e_ij_raw[p0:p1] = np.einsum("ui,puj->pij", c_occ, tmp)
            gamma_2c += factor_scf.dropped_2c_correction(
                e_ij_raw, e_ij_raw, coeff=-hf_exchange_alpha
            )

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_rks_lr_exchange_densities(
    b_lr: np.ndarray,
    factor_lr: _MetricFactor,
    c_occ: np.ndarray,
    *,
    lr_exchange_beta: float,
    eri_3c_lr_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build range-separated RI exchange densities ``(gamma_3c_lr, gamma_2c_lr)`` for RKS."""

    n_eff, n_ao, _ = b_lr.shape
    n_aux = factor_lr.n_aux
    n_occ = c_occ.shape[1]
    gamma_3c = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    gamma_2c = np.zeros((n_aux, n_aux), dtype=np.float64)
    if lr_exchange_beta == 0.0 or n_eff == 0 or n_occ == 0:
        return gamma_3c, gamma_2c

    p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ)))
    b_pij = np.empty((n_eff, n_occ, n_occ), dtype=np.float64)
    for p0 in range(0, n_eff, p_blk):
        p1 = min(n_eff, p0 + p_blk)
        bp = p1 - p0
        tmp = (b_lr[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
        b_pij[p0:p1] = np.einsum("ui,puj->pij", c_occ, tmp)
    tilde_c_2d = factor_lr.apply_inv_sqrt_t(b_pij.reshape(n_eff, n_occ * n_occ))
    tilde_c = tilde_c_2d.reshape(n_aux, n_occ, n_occ)

    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        tc_c = (tilde_c[p0:p1].reshape(bp * n_occ, n_occ) @ c_occ.T).reshape(bp, n_occ, n_ao)
        exch_blk = np.einsum("ui,piv->puv", c_occ, tc_c)
        gamma_3c[p0:p1] = -lr_exchange_beta * (exch_blk + exch_blk.transpose(0, 2, 1))

    gamma_2c = -lr_exchange_beta * (tilde_c_2d @ tilde_c_2d.T)

    if factor_lr.has_dropped:
        assert eri_3c_lr_raw is not None
        e_ij_raw = np.empty((n_aux, n_occ, n_occ), dtype=np.float64)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            tmp = (eri_3c_lr_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(
                bp, n_ao, n_occ
            )
            e_ij_raw[p0:p1] = np.einsum("ui,puj->pij", c_occ, tmp)
        gamma_2c += factor_lr.dropped_2c_correction(e_ij_raw, e_ij_raw, coeff=-lr_exchange_beta)

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_uks_2e_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_occ_a: np.ndarray,
    c_occ_b: np.ndarray,
    d_tot: np.ndarray,
    *,
    hf_exchange_alpha: float,
    eri_3c_scf_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build full-range RI Coulomb plus scaled spin-separated exchange densities for UKS."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux

    b_d = b_scf.reshape(n_eff, n_ao * n_ao) @ d_tot.ravel()
    c_tot = factor_scf.apply_inv_sqrt_t(b_d[:, None]).ravel()

    gamma_3c = c_tot[:, None, None] * d_tot[None, :, :]
    gamma_2c = 0.5 * np.outer(c_tot, c_tot)

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        e_d_raw = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao) @ d_tot.ravel()
        gamma_2c += factor_scf.dropped_2c_correction(e_d_raw, e_d_raw, coeff=0.5)

    if hf_exchange_alpha != 0.0:
        for c_occ_s in (c_occ_a, c_occ_b):
            n_occ_s = c_occ_s.shape[1]
            if n_occ_s == 0:
                continue
            p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ_s)))
            b_pij = np.empty((n_eff, n_occ_s, n_occ_s), dtype=np.float64)
            for p0 in range(0, n_eff, p_blk):
                p1 = min(n_eff, p0 + p_blk)
                bp = p1 - p0
                tmp = (b_scf[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ_s).reshape(
                    bp, n_ao, n_occ_s
                )
                b_pij[p0:p1] = np.einsum("ui,puj->pij", c_occ_s, tmp)
            tilde_c_2d = factor_scf.apply_inv_sqrt_t(b_pij.reshape(n_eff, n_occ_s * n_occ_s))
            tilde_c = tilde_c_2d.reshape(n_aux, n_occ_s, n_occ_s)

            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                tc_c = (tilde_c[p0:p1].reshape(bp * n_occ_s, n_occ_s) @ c_occ_s.T).reshape(
                    bp, n_occ_s, n_ao
                )
                exch_blk = np.einsum("ui,piv->puv", c_occ_s, tc_c)
                gamma_3c[p0:p1] -= (0.5 * hf_exchange_alpha) * (
                    exch_blk + exch_blk.transpose(0, 2, 1)
                )

            gamma_2c -= (0.5 * hf_exchange_alpha) * (tilde_c_2d @ tilde_c_2d.T)

            if factor_scf.has_dropped:
                assert eri_3c_scf_raw is not None
                e_ij_raw = np.empty((n_aux, n_occ_s, n_occ_s), dtype=np.float64)
                for p0 in range(0, n_aux, p_blk):
                    p1 = min(n_aux, p0 + p_blk)
                    bp = p1 - p0
                    tmp = (eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ_s).reshape(
                        bp, n_ao, n_occ_s
                    )
                    e_ij_raw[p0:p1] = np.einsum("ui,puj->pij", c_occ_s, tmp)
                gamma_2c += factor_scf.dropped_2c_correction(
                    e_ij_raw, e_ij_raw, coeff=-0.5 * hf_exchange_alpha
                )

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_uks_lr_exchange_densities(
    b_lr: np.ndarray,
    factor_lr: _MetricFactor,
    c_occ_a: np.ndarray,
    c_occ_b: np.ndarray,
    *,
    lr_exchange_beta: float,
    eri_3c_lr_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build range-separated RI exchange densities ``(gamma_3c_lr, gamma_2c_lr)`` for UKS."""

    n_eff, n_ao, _ = b_lr.shape
    n_aux = factor_lr.n_aux
    gamma_3c = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    gamma_2c = np.zeros((n_aux, n_aux), dtype=np.float64)
    if lr_exchange_beta == 0.0 or n_eff == 0:
        return gamma_3c, gamma_2c

    for c_occ_s in (c_occ_a, c_occ_b):
        n_occ_s = c_occ_s.shape[1]
        if n_occ_s == 0:
            continue
        p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ_s)))
        b_pij = np.empty((n_eff, n_occ_s, n_occ_s), dtype=np.float64)
        for p0 in range(0, n_eff, p_blk):
            p1 = min(n_eff, p0 + p_blk)
            bp = p1 - p0
            tmp = (b_lr[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ_s).reshape(bp, n_ao, n_occ_s)
            b_pij[p0:p1] = np.einsum("ui,puj->pij", c_occ_s, tmp)
        tilde_c_2d = factor_lr.apply_inv_sqrt_t(b_pij.reshape(n_eff, n_occ_s * n_occ_s))
        tilde_c = tilde_c_2d.reshape(n_aux, n_occ_s, n_occ_s)

        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            tc_c = (tilde_c[p0:p1].reshape(bp * n_occ_s, n_occ_s) @ c_occ_s.T).reshape(
                bp, n_occ_s, n_ao
            )
            exch_blk = np.einsum("ui,piv->puv", c_occ_s, tc_c)
            gamma_3c[p0:p1] -= (0.5 * lr_exchange_beta) * (
                exch_blk + exch_blk.transpose(0, 2, 1)
            )

        gamma_2c -= (0.5 * lr_exchange_beta) * (tilde_c_2d @ tilde_c_2d.T)

        if factor_lr.has_dropped:
            assert eri_3c_lr_raw is not None
            e_ij_raw = np.empty((n_aux, n_occ_s, n_occ_s), dtype=np.float64)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                tmp = (eri_3c_lr_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ_s).reshape(
                    bp, n_ao, n_occ_s
                )
                e_ij_raw[p0:p1] = np.einsum("ui,puj->pij", c_occ_s, tmp)
            gamma_2c += factor_lr.dropped_2c_correction(
                e_ij_raw, e_ij_raw, coeff=-0.5 * lr_exchange_beta
            )

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_uks_focks(
    c_occ: tuple[np.ndarray, np.ndarray],
    h_core: np.ndarray,
    basis: BasisSet,
    grid: MolecularGrid,
    spec: FunctionalSpec,
    b_scf: np.ndarray,
    b_lr: np.ndarray | None,
    *,
    ao_cache: GridAOCache | None = None,
    density_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the float64 alpha and beta KS Fock matrices for occupied orbitals on CPU."""

    densities = [_symmetrize_matrix(c @ c.T) for c in c_occ]
    b_flat = b_scf.reshape(b_scf.shape[0], -1)
    total = densities[0] + densities[1]
    h_coulomb = h_core + ((b_flat @ total.ravel()) @ b_flat).reshape(total.shape)
    focks = [h_coulomb.copy(), h_coulomb.copy()]
    for fock, density in zip(focks, densities, strict=True):
        if spec.hf_exchange_alpha != 0.0:
            fock -= spec.hf_exchange_alpha * build_lr_exchange_matrix(b_scf, density)
        if spec.lr_exchange_beta != 0.0 and b_lr is not None:
            fock -= spec.lr_exchange_beta * build_lr_exchange_matrix(b_lr, density)
    if spec.has_dft_xc:
        _, v_xc_a, v_xc_b, _ = build_vxc_matrix_uks(
            basis,
            grid,
            densities[0],
            densities[1],
            spec,
            ao_cache=ao_cache,
            density_floor=density_floor,
        )
        focks[0] += v_xc_a
        focks[1] += v_xc_b
    return _symmetrize_matrix(focks[0]), _symmetrize_matrix(focks[1])


def _build_rks_fock(
    density: np.ndarray,
    h_core: np.ndarray,
    basis: BasisSet,
    grid: MolecularGrid,
    spec: FunctionalSpec,
    b_scf: np.ndarray,
    b_lr: np.ndarray | None,
    *,
    ao_cache: GridAOCache | None = None,
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> np.ndarray:
    """Build the float64 closed-shell KS Fock matrix for ``density`` on CPU."""

    b_flat = b_scf.reshape(b_scf.shape[0], -1)
    fock = h_core + ((b_flat @ density.ravel()) @ b_flat).reshape(density.shape)
    if spec.hf_exchange_alpha != 0.0:
        fock -= 0.5 * spec.hf_exchange_alpha * build_lr_exchange_matrix(b_scf, density)
    if spec.lr_exchange_beta != 0.0 and b_lr is not None:
        fock -= 0.5 * spec.lr_exchange_beta * build_lr_exchange_matrix(b_lr, density)
    if spec.has_dft_xc:
        _, v_xc, _ = build_vxc_matrix(
            basis,
            grid,
            density,
            spec,
            ao_cache=ao_cache,
            density_floor=density_floor,
        )
        fock += v_xc
    return _symmetrize_matrix(fock)


def _validate_result_grid_labels(
    ks_result: RKSResult | UKSResult,
    spec: FunctionalSpec,
    mol_grid: MolecularGrid,
    name: str,
) -> None:
    """Require the grid level and size of ``ks_result`` unless its model makes them irrelevant.

    Labels that differ are accepted only if the recorded functional is the requested one and
    either uses no grid or used exactly the points, weights and owners of ``mol_grid``.
    """

    if ks_result.grid_level == mol_grid.level and ks_result.grid_points == mol_grid.n_grid:
        return
    model = ks_result.ks_model
    if model is not None:
        used = KSModel.from_inputs(spec, model.density_floor, mol_grid)
        if not used.differences_from(model):
            return
    msg = (
        f"{name} grid ({ks_result.grid_level!r}, {ks_result.grid_points} pts) "
        f"does not match grid ({mol_grid.level!r}, {mol_grid.n_grid} pts)"
    )
    raise ValueError(msg)


def _validate_rks_result_for_gradient(
    rks_result: RKSResult,
    system: MolecularSystem,
    orb_basis: BasisSet,
    overlap_ref: np.ndarray,
    spec: FunctionalSpec,
    mol_grid: MolecularGrid,
    *,
    expected_e_nuc: float,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    integrals: RIIntegrals | None = None,
    expected_schwarz_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate a precomputed `RKSResult` for analytical gradient evaluation."""

    if not isinstance(rks_result, RKSResult):
        msg = f"rks_result must be an RKSResult, got {type(rks_result).__name__}"
        raise ValueError(msg)
    if not isinstance(rks_result.converged, bool) or not rks_result.converged:
        msg = "analytical gradient requires a converged RKSResult"
        raise ValueError(msg)
    if rks_result.functional != spec.name:
        msg = (
            f"rks_result.functional ({rks_result.functional!r}) does not match "
            f"requested functional ({spec.name!r})"
        )
        raise ValueError(msg)
    _validate_result_grid_labels(rks_result, spec, mol_grid, "rks_result")
    orbitals = _validate_rks_orbitals(
        rks_result, system.n_electrons, expected_e_nuc, overlap_ref
    )
    validate_scf_identity(
        rks_result,  # type: ignore[arg-type]
        system=system,
        basis=orb_basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        check_embedding=True,
        integrals=integrals,
        check_aux_basis=aux_basis is not None,
        expected_schwarz_tol=expected_schwarz_tol,
        context="rks_result",
    )
    return orbitals


def _validate_rks_orbitals(
    rks_result: RKSResult,
    n_electrons: int,
    expected_e_nuc: float,
    overlap_ref: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check orbital counts, nuclear repulsion, shapes and S-orthonormality.

    Returns the coefficients, orbital energies and symmetric Fock matrix. It does not
    bind the result to a molecule or a basis.
    """

    n_ao = int(overlap_ref.shape[0])
    n_occ = _require_nonneg_int(rks_result.n_occ, "rks_result.n_occ")
    n_mo = _require_nonneg_int(rks_result.n_mo, "rks_result.n_mo")
    if n_occ < 1 or n_occ > n_mo or n_mo > n_ao:
        msg = f"invalid orbital counts in rks_result: n_occ={n_occ}, n_mo={n_mo}, n_ao={n_ao}"
        raise ValueError(msg)
    if 2 * n_occ != n_electrons:
        msg = (
            f"2 * rks_result.n_occ ({2 * n_occ}) does not match "
            f"system.n_electrons ({n_electrons})"
        )
        raise ValueError(msg)

    _require_finite_real_scalar(rks_result.total_energy, "rks_result.total_energy")
    e_nuc_rks = _require_finite_real_scalar(
        rks_result.nuclear_repulsion_energy,
        "rks_result.nuclear_repulsion_energy",
    )
    if abs(e_nuc_rks - expected_e_nuc) > 1e-10:
        msg = (
            f"rks_result.nuclear_repulsion_energy ({e_nuc_rks:.12f}) does not match "
            f"expected nuclear repulsion energy ({expected_e_nuc:.12f})"
        )
        raise ValueError(msg)

    mo_coeff = _as_real_f64_contiguous(rks_result.mo_coefficients, "rks_result.mo_coefficients")
    eps_mo = _as_real_f64_contiguous(rks_result.orbital_energies, "rks_result.orbital_energies")
    ovlp_rks = _as_real_f64_contiguous(rks_result.overlap_matrix, "rks_result.overlap_matrix")
    fock_rks = _as_real_f64_contiguous(rks_result.fock_matrix, "rks_result.fock_matrix")

    if mo_coeff.shape != (n_ao, n_mo) or eps_mo.shape != (n_mo,):
        msg = f"rks_result MO shapes do not match (n_ao={n_ao}, n_mo={n_mo})"
        raise ValueError(msg)
    if ovlp_rks.shape != (n_ao, n_ao) or fock_rks.shape != (n_ao, n_ao):
        msg = f"rks_result overlap_matrix and fock_matrix must have shape {(n_ao, n_ao)}"
        raise ValueError(msg)
    if not (np.all(np.isfinite(mo_coeff)) and np.all(np.isfinite(eps_mo))):
        msg = "rks_result contains non-finite orbital values"
        raise ValueError(msg)
    _check_matrix_finite_and_symmetric(ovlp_rks, "rks_result.overlap_matrix")
    _check_matrix_finite_and_symmetric(fock_rks, "rks_result.fock_matrix")

    s_diff = float(np.max(np.abs(ovlp_rks - overlap_ref)))
    if not np.isfinite(s_diff) or s_diff > 1e-10:
        msg = f"rks_result.overlap_matrix disagrees with system/basis overlap by {s_diff:.3e}"
        raise ValueError(msg)
    ortho_err = float(np.max(np.abs(mo_coeff.T @ overlap_ref @ mo_coeff - np.eye(n_mo))))
    if not np.isfinite(ortho_err) or ortho_err > 1e-6:
        msg = f"rks_result.mo_coefficients are not S-orthonormal (max error {ortho_err:.3e})"
        raise ValueError(msg)
    return mo_coeff, eps_mo, _symmetrize_matrix(fock_rks)


def _uks_failure_message(uks: UKSResult) -> str:
    """Return why a UKS result is not converged."""

    if uks.charge_transfer_suspected:
        return (
            "RI-UKS reached a state that fails the charge-transfer test of run_uks, and repeating "
            "the SCF did not resolve it. To use a chosen state, pass its densities to run_uks as "
            "initial_density, and pass that result as uks_result"
        )
    return (
        f"RI-UKS failed to converge in {uks.iterations} iterations "
        f"(max_diis_error={uks.max_diis_error:.3e})"
    )


def _validate_uks_result_for_gradient(
    uks_result: UKSResult,
    system: MolecularSystem,
    orb_basis: BasisSet,
    overlap_ref: np.ndarray,
    spec: FunctionalSpec,
    mol_grid: MolecularGrid,
    *,
    expected_e_nuc: float,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    integrals: RIIntegrals | None = None,
    expected_schwarz_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate a precomputed `UKSResult` for analytical gradient evaluation."""

    if not isinstance(uks_result, UKSResult):
        msg = f"uks_result must be a UKSResult, got {type(uks_result).__name__}"
        raise ValueError(msg)
    if not isinstance(uks_result.converged, bool) or not uks_result.converged:
        msg = "analytical gradient requires a converged UKSResult"
        if uks_result.charge_transfer_suspected:
            msg += f". {_uks_failure_message(uks_result)}"
        raise ValueError(msg)
    if uks_result.functional != spec.name:
        msg = (
            f"uks_result.functional ({uks_result.functional!r}) does not match "
            f"requested functional ({spec.name!r})"
        )
        raise ValueError(msg)
    _validate_result_grid_labels(uks_result, spec, mol_grid, "uks_result")

    n_ao = orb_basis.n_ao
    n_alpha = _require_nonneg_int(uks_result.n_alpha, "uks_result.n_alpha")
    n_beta = _require_nonneg_int(uks_result.n_beta, "uks_result.n_beta")
    n_mo = _require_nonneg_int(uks_result.n_mo, "uks_result.n_mo")
    if n_alpha < 1 or n_alpha > n_mo or n_beta > n_alpha or n_mo > n_ao:
        msg = (
            f"invalid orbital counts in uks_result: n_alpha={n_alpha}, "
            f"n_beta={n_beta}, n_mo={n_mo}, n_ao={n_ao}"
        )
        raise ValueError(msg)
    if n_alpha + n_beta != system.n_electrons:
        msg = (
            f"uks_result electron count ({n_alpha + n_beta}) does not match "
            f"system.n_electrons ({system.n_electrons})"
        )
        raise ValueError(msg)
    if uks_result.spin != system.spin or n_alpha - n_beta != system.spin:
        msg = f"uks_result.spin ({uks_result.spin}) does not match system.spin ({system.spin})"
        raise ValueError(msg)

    _require_finite_real_scalar(uks_result.total_energy, "uks_result.total_energy")
    e_nuc_uks = _require_finite_real_scalar(
        uks_result.nuclear_repulsion_energy,
        "uks_result.nuclear_repulsion_energy",
    )
    if abs(e_nuc_uks - expected_e_nuc) > 1e-10:
        msg = (
            f"uks_result.nuclear_repulsion_energy ({e_nuc_uks:.12f}) does not match "
            f"expected nuclear repulsion energy ({expected_e_nuc:.12f})"
        )
        raise ValueError(msg)

    c_a = _as_real_f64_contiguous(uks_result.mo_coefficients_alpha, "mo_coefficients_alpha")
    c_b = _as_real_f64_contiguous(uks_result.mo_coefficients_beta, "mo_coefficients_beta")
    eps_a = _as_real_f64_contiguous(uks_result.mo_energies_alpha, "mo_energies_alpha")
    eps_b = _as_real_f64_contiguous(uks_result.mo_energies_beta, "mo_energies_beta")
    ovlp_uks = _as_real_f64_contiguous(uks_result.overlap_matrix, "uks_result.overlap_matrix")
    fock_a = _as_real_f64_contiguous(uks_result.fock_matrix_alpha, "uks_result.fock_matrix_alpha")
    fock_b = _as_real_f64_contiguous(uks_result.fock_matrix_beta, "uks_result.fock_matrix_beta")

    if c_a.shape != (n_ao, n_mo) or c_b.shape != (n_ao, n_mo):
        msg = f"uks_result MO coefficient matrices must have shape {(n_ao, n_mo)}"
        raise ValueError(msg)
    if eps_a.shape != (n_mo,) or eps_b.shape != (n_mo,):
        msg = f"uks_result MO energy arrays must have shape {(n_mo,)}"
        raise ValueError(msg)
    if (
        ovlp_uks.shape != (n_ao, n_ao)
        or fock_a.shape != (n_ao, n_ao)
        or fock_b.shape != (n_ao, n_ao)
    ):
        msg = f"uks_result overlap and Fock matrices must have shape {(n_ao, n_ao)}"
        raise ValueError(msg)
    if not (
        np.all(np.isfinite(c_a))
        and np.all(np.isfinite(c_b))
        and np.all(np.isfinite(eps_a))
        and np.all(np.isfinite(eps_b))
    ):
        msg = "uks_result contains non-finite orbital values"
        raise ValueError(msg)
    _check_matrix_finite_and_symmetric(ovlp_uks, "uks_result.overlap_matrix")
    _check_matrix_finite_and_symmetric(fock_a, "uks_result.fock_matrix_alpha")
    _check_matrix_finite_and_symmetric(fock_b, "uks_result.fock_matrix_beta")

    s_diff = float(np.max(np.abs(ovlp_uks - overlap_ref)))
    if not np.isfinite(s_diff) or s_diff > 1e-10:
        msg = f"uks_result.overlap_matrix disagrees with system/basis overlap by {s_diff:.3e}"
        raise ValueError(msg)
    eye_mo = np.eye(n_mo, dtype=np.float64)
    for c_mat, label in ((c_a, "mo_coefficients_alpha"), (c_b, "mo_coefficients_beta")):
        ortho_err = float(np.max(np.abs(c_mat.T @ overlap_ref @ c_mat - eye_mo)))
        if not np.isfinite(ortho_err) or ortho_err > 1e-6:
            msg = f"uks_result.{label} are not S-orthonormal (max error {ortho_err:.3e})"
            raise ValueError(msg)

    validate_scf_identity(
        uks_result,  # type: ignore[arg-type]
        system=system,
        basis=orb_basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        check_embedding=True,
        integrals=integrals,
        check_aux_basis=aux_basis is not None,
        expected_schwarz_tol=expected_schwarz_tol,
        context="uks_result",
    )
    return c_a, c_b, eps_a, eps_b, _symmetrize_matrix(fock_a), _symmetrize_matrix(fock_b)


def _other_grid_message(name: str) -> str:
    """Describe a grid that differs from the one of the SCF but passed the residual check."""

    return (
        f"grid does not have the points and weights that {name} was solved on. The Fock matrix "
        "agrees within the limit for supplied results, but the gradient is not exactly the "
        "derivative of the SCF energy. Omit grid and grid_level to use the SCF grid"
    )


def _resolve_ks_options(
    system: MolecularSystem,
    *,
    functional: str | FunctionalSpec | None,
    grid: MolecularGrid | None,
    grid_level: GridLevel | None,
    ks_result: RKSResult | UKSResult | None,
    ks_config: RKSConfig | UKSConfig | None,
    name: str,
) -> tuple[FunctionalSpec, MolecularGrid, float, bool]:
    """Resolve the functional, grid and density floor consistently across inputs.

    Omitted options come from the model that ``ks_result`` records, and options that
    contradict it are rejected. The last value is ``False`` if the caller passed a grid
    other than the one of ``ks_result``, which the residual check then has to judge.
    """

    if grid is not None and grid_level is not None:
        msg = "pass either grid or grid_level, not both"
        raise ValueError(msg)
    if grid is not None and not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid or None, got {type(grid).__name__}"
        raise ValueError(msg)
    if grid_level is not None and (
        not isinstance(grid_level, str) or grid_level not in ("coarse", "medium", "fine")
    ):
        msg = f"grid_level must be 'coarse', 'medium', or 'fine', got {grid_level!r}"
        raise ValueError(msg)

    scf_model = None if ks_result is None else recorded_ks_model(ks_result, name)
    if functional is not None:
        spec = resolve_functional(functional)
        if scf_model is not None and KSModel(spec).has_functional_of(scf_model):
            spec = scf_model.functional
    elif scf_model is not None:
        spec = scf_model.functional
    elif ks_result is not None:
        spec = resolve_functional(ks_result.functional)
    elif ks_config is not None:
        spec = resolve_functional(ks_config.functional)
    else:
        spec = resolve_functional("pbe")

    is_grid_omitted = grid is None and grid_level is None
    if is_grid_omitted and scf_model is not None:
        grid = scf_model.grid
    if grid is not None:
        if spec.has_dft_xc:
            _validate_grid_geometry(grid, system, require_atom_positions=True)
        mol_grid = grid
    else:
        if grid_level is not None:
            eff_level: GridLevel = grid_level
        elif ks_result is not None:
            eff_level = ks_result.grid_level
        elif ks_config is not None:
            eff_level = ks_config.grid_level
        else:
            eff_level = "medium"
        mol_grid = build_molecular_grid(system, level=eff_level)

    if ks_config is not None:
        density_floor = ks_config.density_floor
    elif scf_model is not None and scf_model.density_floor is not None:
        density_floor = scf_model.density_floor
    else:
        density_floor = _DEFAULT_DENSITY_FLOOR
    is_scf_grid = True
    # For a result of another geometry, the later check of the geometry gives the better error.
    if ks_result is not None and ks_result.geometry_fingerprint in (
        None,
        compute_geometry_fingerprint(system),
    ):
        is_scf_grid = require_scf_model(
            KSModel.from_inputs(spec, density_floor, mol_grid),
            ks_result,
            name,
            is_grid_omitted=is_grid_omitted,
        )
    return spec, mol_grid, density_floor, is_scf_grid


def run_rks_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    rks_result: RKSResult | None = None,
    integrals: RIIntegrals | None = None,
    b_tensor_lr: np.ndarray | None = None,
    rks_config: RKSConfig | None = None,
    initial_guess: SCFGuess | None = None,
    keep_scf_result: bool = False,
    grad_config: RKSGradientConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
) -> RKSGradientResult:
    """Compute the analytical nuclear gradient for closed-shell RI-RKS.

    Supports semilocal (``LDA``, ``PBE``, ``BLYP``), global hybrid (``PBE0``,
    ``B3LYP``), and range-separated hybrid (``CAM-B3LYP``) functionals with
    exact ``deriv=2`` AO Pulay derivatives, moving-grid parent-atom
    translation, analytical Becke 1988 fuzzy-Voronoi weight derivatives,
    range-separated 2c/3c RI derivatives, and optional QM/MM electrostatic
    point-charge embedding.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        functional: Optional functional name or `FunctionalSpec`. When omitted, uses
            the one of ``rks_result`` with all its parameters, then the one of
            ``rks_config``, then ``"pbe"``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis.name, role="jkfit")`` when omitted.
        grid: Optional pre-built `MolecularGrid` built for ``system``. When ``grid`` and
            ``grid_level`` are omitted, uses the grid of ``rks_result``. Another grid
            raises a `RuntimeWarning` if ``rks_result`` still fits, or an error.
        grid_level: Optional quadrature grid level (``"coarse"``, ``"medium"``,
            or ``"fine"``). Cannot be passed together with ``grid``.
        rks_result: Optional converged `RKSResult` computed with the matching
            basis, auxiliary basis, functional, grid, and density floor. Options
            that are omitted here are taken from it. Its occupied orbitals and
            their energies must fit the Fock matrix of these inputs. This
            costs one extra Fock build, and a core Hamiltonian build when
            ``integrals`` is omitted. Virtual orbitals are not checked, so an
            accepted result is not certified for excited-state methods. The
            total energy is copied without a check. Runs tight RI-RKS when
            omitted.
        integrals: Optional `RIIntegrals` matching ``system``, ``basis``, and
            ``aux_basis``. Built automatically when omitted.
        b_tensor_lr: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` for range-separated hybrids. Built automatically
            when omitted.
        rks_config: Optional `RKSConfig` used when ``rks_result`` is omitted. With a
            result only ``density_floor`` is used, and it must be the one of the SCF.
            Defaults to tight convergence (``energy_tol=1e-12``,
            ``density_tol=1e-10``, ``grad_tol=1e-10``).
        initial_guess: Optional start for the SCF from `project_scf_guess` or
            `minao_scf_guess`. Cannot be combined with ``rks_result``.
        keep_scf_result: Whether ``scf_result`` of the returned gradient holds the
            SCF state. It is off by default, because the state holds several AO
            matrices. Defaults to ``False``.
        grad_config: Optional `RKSGradientConfig` selecting the execution
            backend and three-center ERI options.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``.
        backend: Execution backend selector for full-range 3c and point-charge
            gradients, one of ``"auto"``, ``"cpu"``, or ``"metal"``. Defaults
            to ``"auto"``.

    Returns:
        Frozen `RKSGradientResult` containing total gradient, forces, energy,
        nuclear/1e/2e/XC decomposition, and optional MM gradients in atomic
        units (Hartree/bohr).

    Raises:
        ValueError: If inputs are invalid, ``system`` is open-shell,
            ``rks_result`` is unconverged, mismatched, or inconsistent with
            these inputs, or SCF fails to converge.
        RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
            requested without an available Apple Silicon Metal GPU.
    """

    _refuse_guess_with_result(initial_guess, rks_result, "rks_result")
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    if rks_config is not None and not isinstance(rks_config, RKSConfig):
        msg = f"rks_config must be an RKSConfig or None, got {type(rks_config).__name__}"
        raise ValueError(msg)
    if grad_config is not None and not isinstance(grad_config, RKSGradientConfig):
        msg = f"grad_config must be an RKSGradientConfig or None, got {type(grad_config).__name__}"
        raise ValueError(msg)
    if integrals is not None and not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
        raise ValueError(msg)
    if rks_result is not None and not isinstance(rks_result, RKSResult):
        msg = f"rks_result must be an RKSResult or None, got {type(rks_result).__name__}"
        raise ValueError(msg)

    backend_req = _merge_grad_backend_request(
        backend,
        None if grad_config is None else grad_config.backend,
    )
    schwarz_val, schwarz_explicit = _merge_schwarz_tol_with_explicit(
        schwarz_tol,
        None if grad_config is None else grad_config.schwarz_tol,
    )
    eri_precision_req = _merge_eri_precision_request(
        eri_precision,
        None if grad_config is None else grad_config.eri_precision,
    )
    eri_backend_req = _merge_eri_backend_request(
        eri_backend,
        None if grad_config is None else grad_config.eri_backend,
    )
    pc_field = _validate_point_charges_for_integrals(point_charges, integrals)

    orb_basis, scf_aux, _ = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=None,
        spherical=spherical,
    )
    spec, mol_grid, density_floor, is_scf_grid = _resolve_ks_options(
        system,
        functional=functional,
        grid=grid,
        grid_level=grid_level,
        ks_result=rks_result,
        ks_config=rks_config,
        name="rks_result",
    )
    resolved_backend = resolve_grad_backend(
        backend_req,
        n_ao=orb_basis.n_ao,
        n_aux=scf_aux.n_ao,
    )
    eri_backend_eff, eri_precision_eff = _resolve_grad_eri_options(
        resolved_backend,
        eri_backend=eri_backend_req,
        eri_precision=eri_precision_req,
        integrals_eri_precision=None if integrals is None else integrals.eri_precision,
    )
    actual_eri_precision: EriPrecision = (
        "fp32" if (eri_backend_eff == "metal" and eri_precision_eff == "fp32") else "fp64"
    )
    scf_schwarz_tol, exp_int_schwarz_tol, exp_scf_schwarz_tol = _resolve_scf_schwarz_state(
        orb_basis,
        scf_aux,
        schwarz_val=schwarz_val,
        schwarz_explicit=schwarz_explicit,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_result=rks_result,  # type: ignore[arg-type]
    )
    scf_schwarz_active = scf_schwarz_tol > 0.0
    expected_e_nuc = _expected_nuclear_repulsion(system, pc_field)
    overlap_exact = compute_overlap_matrix(orb_basis)
    if integrals is not None:
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - expected_e_nuc) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)

    j2c_scf = compute_eri_2c_matrix(scf_aux)
    j2c_scf_sym = _symmetrize_matrix(j2c_scf)
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    need_lr = spec.lr_exchange_beta != 0.0 and spec.range_sep_omega_bohr_inv > 0.0
    factor_lr: _MetricFactor | None = None
    b_lr: np.ndarray | None = None
    eri_3c_lr_raw: np.ndarray | None = None
    if need_lr:
        factor_lr, b_lr, eri_3c_lr_raw = _prepare_lr_factor_and_b(
            orb_basis,
            scf_aux,
            spec.range_sep_omega_bohr_inv,
            lindep=lindep_val,
            screen_tol=screen_tol,
            b_tensor_lr=b_tensor_lr,
        )

    if rks_config is None:
        eff_rks_cfg = RKSConfig(
            functional=spec,
            grid_level=mol_grid.level,
            max_iterations=150,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
            density_floor=density_floor,
        )
    else:
        eff_rks_cfg = replace(rks_config, functional=spec, grid_level=mol_grid.level)

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_for_grad(
            orb_basis,
            scf_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val if rks_result is None else scf_schwarz_tol,
            precision=eri_precision_eff,
            backend=eri_backend_eff,
        )
        if scf_schwarz_active:
            apply_eri_3c_schwarz_mask(
                eri_3c_scf_raw,
                orb_basis,
                scf_aux,
                schwarz_tol=scf_schwarz_tol,
                in_place=True,
            )
        factor_scf, b_scf = _build_b_from_factor(
            j2c_scf_sym,
            factor_scf,
            eri_3c_scf_raw,
            lindep=lindep_val,
        )
        if rks_result is None:
            kinetic = compute_kinetic_matrix(orb_basis)
            nuclear = compute_nuclear_matrix(
                system.atomic_numbers, system.positions_bohr, orb_basis
            )
            if pc_field is not None and pc_field.n_charges > 0:
                nuclear = nuclear + compute_point_charge_attraction(
                    pc_field,
                    orb_basis,
                    backend=backend_req,
                )
            ints_local = _make_local_ri_integrals(
                system,
                orb_basis,
                scf_aux,
                overlap=overlap_exact,
                kinetic=kinetic,
                nuclear=nuclear,
                b_scf=b_scf,
                nuclear_repulsion_energy=expected_e_nuc,
                point_charges=pc_field,
                eri_precision=actual_eri_precision,
                eri_schwarz_tol=scf_schwarz_tol,
            )
            rks = run_rks(
                ints_local,
                orb_basis,
                mol_grid,
                functional=spec,
                b_tensor_lr=b_lr,
                config=eff_rks_cfg,
                initial_guess=initial_guess,
            )
            if not rks.converged:
                msg = (
                    f"RI-RKS failed to converge in {rks.iterations} iterations "
                    f"(max_diis_error={rks.max_diis_error:.3e})"
                )
                raise _SCFConvergenceError(msg)
        else:
            rks = rks_result
    else:
        factor_scf = _verify_or_align_b_gauge(
            integrals.b_tensor,
            orb_basis,
            scf_aux,
            j2c_scf_sym,
            factor_scf,
            lindep=lindep_val,
            screen_tol=screen_tol,
            name="b_tensor",
            eri_precision=integrals.eri_precision,
            schwarz_tol=scf_schwarz_tol,
        )
        validate_integrals_identity(
            integrals,
            system=system,
            basis=orb_basis,
            aux_basis=scf_aux,
            point_charges=pc_field,
            expected_schwarz_tol=exp_int_schwarz_tol,
        )
        b_scf = integrals.b_tensor
        if factor_scf.has_dropped:
            eri_3c_scf_raw = compute_eri_3c_for_grad(
                orb_basis,
                scf_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                precision=eri_precision_eff,
                backend=eri_backend_eff,
            )
            if scf_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c_scf_raw,
                    orb_basis,
                    scf_aux,
                    schwarz_tol=scf_schwarz_tol,
                    in_place=True,
                )
        if rks_result is None:
            rks = run_rks(
                integrals,
                orb_basis,
                mol_grid,
                functional=spec,
                b_tensor_lr=b_lr,
                config=eff_rks_cfg,
                initial_guess=initial_guess,
            )
            if not rks.converged:
                msg = (
                    f"RI-RKS failed to converge in {rks.iterations} iterations "
                    f"(max_diis_error={rks.max_diis_error:.3e})"
                )
                raise _SCFConvergenceError(msg)
        else:
            rks = rks_result

    c_mo, eps_mo, fock_ao = _validate_rks_result_for_gradient(
        rks,
        system,
        orb_basis,
        overlap_exact,
        spec,
        mol_grid,
        expected_e_nuc=expected_e_nuc,
        aux_basis=scf_aux,
        point_charges=pc_field,
        integrals=integrals,
        expected_schwarz_tol=exp_scf_schwarz_tol,
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_mo)

    n_occ = rks.n_occ
    state = _closed_shell_density(c_mo, eps_mo, n_occ, fock_ao, dropped_ao)
    c_occ, d_mat = state.c_occ, state.density
    if rks_result is not None:
        fock_rebuilt = _build_rks_fock(
            d_mat,
            _core_hamiltonian(system, orb_basis, integrals, pc_field, backend_req),
            orb_basis,
            mol_grid,
            spec,
            b_scf,
            b_lr,
            density_floor=eff_rks_cfg.density_floor,
        )
        validate_supplied_occupied_orbitals(
            (c_mo,),
            (eps_mo,),
            (n_occ,),
            (fock_rebuilt,),
            None if dropped_ao is None else (fock_ao,),
            "rks_result",
            is_fp32="mlx_fp32" in (rks.backend_used, rks.grid_backend_used)
            or actual_eri_precision == "fp32",
        )
        if not is_scf_grid:
            warnings.warn(_other_grid_message("rks_result"), RuntimeWarning, stacklevel=2)

    n_ao = orb_basis.n_ao
    occupied = (n_occ,)
    density_bytes = _scf_density_bytes(
        n_ao, factor_scf, *(occupied if spec.hf_exchange_alpha != 0.0 else ())
    )
    has_lr_density = need_lr and factor_lr is not None and b_lr is not None and b_lr.shape[0] > 0
    if has_lr_density:
        # The full-range gamma_3c is gone before the long-range densities are built.
        density_bytes = max(density_bytes, _scf_density_bytes(n_ao, factor_lr, *occupied))
    _admission.admit(additional_bytes=density_bytes)

    g_nuc = nuclear_repulsion_gradient(system)
    g_1e, g_2e, g_xc_ao, g_xc_wt = _contract_closed_shell_gradient(
        system,
        np.asarray(system.atomic_numbers, dtype=np.float64),
        _RIGradientModel(
            orb_basis,
            scf_aux,
            overlap_exact,
            b_scf,
            factor_scf,
            eri_3c_raw=eri_3c_scf_raw,
            pair_screen_tol=screen_tol,
            schwarz_tol=scf_schwarz_tol,
            backend=resolved_backend,
        ),
        mol_grid,
        spec,
        state,
        density_floor=eff_rks_cfg.density_floor,
    )
    mm_grad: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    if pc_field is not None:
        g_nuc_mm_qm, g_nuc_mm_mm = nuclear_mm_repulsion_gradients(system, pc_field)
        g_el_mm_qm, g_el_mm_mm = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            d_mat,
            backend=backend_req,
        )
        g_nuc = g_nuc + g_nuc_mm_qm
        g_1e = g_1e + g_el_mm_qm
        mm_grad = g_nuc_mm_mm + g_el_mm_mm
        mm_forces = -mm_grad

    if has_lr_density:
        gamma_3c_lr, gamma_2c_lr = _build_rks_lr_exchange_densities(
            b_lr,
            factor_lr,
            c_occ,
            lr_exchange_beta=spec.lr_exchange_beta,
            eri_3c_lr_raw=eri_3c_lr_raw,
        )
        g_2e_lr = contract_eri_3c_lr_gradient(
            orb_basis,
            scf_aux,
            gamma_3c_lr,
            spec.range_sep_omega_bohr_inv,
            pair_screen_tol=screen_tol,
            n_atoms=system.n_atoms,
        ) - contract_eri_2c_lr_gradient(
            scf_aux,
            gamma_2c_lr,
            spec.range_sep_omega_bohr_inv,
            n_atoms=system.n_atoms,
        )
        g_2e = g_2e + g_2e_lr

    g_xc = g_xc_ao + g_xc_wt
    total_grad = g_nuc + g_1e + g_2e + g_xc

    scf_result: RKSResult | None = None
    if keep_scf_result:
        is_own_grid = grid is None and rks_result is None
        scf_result = _drop_rebuildable_grid(rks) if is_own_grid else rks
    return RKSGradientResult(
        gradient=total_grad,
        forces=-total_grad,
        nuclear_gradient=g_nuc,
        one_electron_gradient=g_1e,
        two_electron_gradient=g_2e,
        xc_gradient=g_xc,
        xc_ao_gradient=g_xc_ao,
        xc_weight_gradient=g_xc_wt,
        total_energy=float(rks.total_energy),
        functional=spec.name,
        grid_level=mol_grid.level,
        mm_gradient=mm_grad,
        mm_forces=mm_forces,
        scf_result=scf_result,
    )


def run_uks_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    uks_result: UKSResult | None = None,
    integrals: RIIntegrals | None = None,
    b_tensor_lr: np.ndarray | None = None,
    uks_config: UKSConfig | None = None,
    initial_guess: SCFGuess | None = None,
    keep_scf_result: bool = False,
    grad_config: UKSGradientConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
) -> UKSGradientResult:
    """Compute the analytical nuclear gradient for open-shell RI-UKS.

    Supports any valid closed-shell or open-shell `MolecularSystem` with
    ``spin >= 0`` (including doublet radicals, triplet states, and fully
    polarized ``n_beta == 0`` systems) across semilocal, global hybrid, and
    range-separated hybrid functionals with optional QM/MM electrostatic
    embedding.

    Args:
        system: Target `MolecularSystem` in Bohr with ``spin >= 0``.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        functional: Optional functional name or `FunctionalSpec`. When omitted, uses
            the one of ``uks_result`` with all its parameters, then the one of
            ``uks_config``, then ``"pbe"``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis.name, role="jkfit")`` when omitted.
        grid: Optional pre-built `MolecularGrid` built for ``system``. When ``grid`` and
            ``grid_level`` are omitted, uses the grid of ``uks_result``. Another grid
            raises a `RuntimeWarning` if ``uks_result`` still fits, or an error.
        grid_level: Optional quadrature grid level (``"coarse"``, ``"medium"``,
            or ``"fine"``). Cannot be passed together with ``grid``.
        uks_result: Optional converged `UKSResult` computed with the matching
            basis, auxiliary basis, functional, grid, and density floor. Options
            that are omitted here are taken from it. Its occupied orbitals and
            their energies must fit the Fock matrices of these inputs. This
            costs one extra Fock build, and a core Hamiltonian build when
            ``integrals`` is omitted. Virtual orbitals are not checked, so an
            accepted result is not certified for excited-state methods such as
            `run_ri_utda` and `run_ri_sftda`. The total energy and spin
            expectation value are copied without a check. Runs tight RI-UKS
            when omitted.
        integrals: Optional `RIIntegrals` matching ``system``, ``basis``, and
            ``aux_basis``. Built automatically when omitted.
        b_tensor_lr: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` for range-separated hybrids. Built automatically
            when omitted.
        uks_config: Optional `UKSConfig` used when ``uks_result`` is omitted. With a
            result only ``density_floor`` is used, and it must be the one of the SCF.
            Defaults to tight convergence (``energy_tol=1e-12``,
            ``density_tol=1e-10``, ``grad_tol=1e-10``).
        initial_guess: Optional start for the SCF from `project_scf_guess` or
            `minao_scf_guess`. Cannot be combined with ``uks_result``.
        keep_scf_result: Whether ``scf_result`` of the returned gradient holds the
            SCF state. It is off by default, because the state holds several AO
            matrices. Defaults to ``False``.
        grad_config: Optional `UKSGradientConfig` selecting the execution
            backend and three-center ERI options.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``.
        backend: Execution backend selector for full-range 3c and point-charge
            gradients, one of ``"auto"``, ``"cpu"``, or ``"metal"``. Defaults
            to ``"auto"``.

    Returns:
        Frozen `UKSGradientResult` containing total gradient, forces, energy,
        ``<S^2>``, nuclear/1e/2e/XC decomposition, and optional MM gradients in
        atomic units (Hartree/bohr).

    Raises:
        ValueError: If inputs are invalid, ``uks_result`` is unconverged,
            mismatched, or inconsistent with these inputs, or SCF fails to
            converge.
        RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
            requested without an available Apple Silicon Metal GPU.
    """

    _refuse_guess_with_result(initial_guess, uks_result, "uks_result")
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    if uks_config is not None and not isinstance(uks_config, UKSConfig):
        msg = f"uks_config must be a UKSConfig or None, got {type(uks_config).__name__}"
        raise ValueError(msg)
    if grad_config is not None and not isinstance(grad_config, UKSGradientConfig):
        msg = f"grad_config must be a UKSGradientConfig or None, got {type(grad_config).__name__}"
        raise ValueError(msg)
    if integrals is not None and not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
        raise ValueError(msg)
    if uks_result is not None and not isinstance(uks_result, UKSResult):
        msg = f"uks_result must be a UKSResult or None, got {type(uks_result).__name__}"
        raise ValueError(msg)

    backend_req = _merge_grad_backend_request(
        backend,
        None if grad_config is None else grad_config.backend,
    )
    schwarz_val, schwarz_explicit = _merge_schwarz_tol_with_explicit(
        schwarz_tol,
        None if grad_config is None else grad_config.schwarz_tol,
    )
    eri_precision_req = _merge_eri_precision_request(
        eri_precision,
        None if grad_config is None else grad_config.eri_precision,
    )
    eri_backend_req = _merge_eri_backend_request(
        eri_backend,
        None if grad_config is None else grad_config.eri_backend,
    )
    pc_field = _validate_point_charges_for_integrals(point_charges, integrals)

    orb_basis, scf_aux, _ = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=None,
        spherical=spherical,
        allow_open_shell=True,
    )
    spec, mol_grid, density_floor, is_scf_grid = _resolve_ks_options(
        system,
        functional=functional,
        grid=grid,
        grid_level=grid_level,
        ks_result=uks_result,
        ks_config=uks_config,
        name="uks_result",
    )
    resolved_backend = resolve_grad_backend(
        backend_req,
        n_ao=orb_basis.n_ao,
        n_aux=scf_aux.n_ao,
    )
    eri_backend_eff, eri_precision_eff = _resolve_grad_eri_options(
        resolved_backend,
        eri_backend=eri_backend_req,
        eri_precision=eri_precision_req,
        integrals_eri_precision=None if integrals is None else integrals.eri_precision,
    )
    actual_eri_precision: EriPrecision = (
        "fp32" if (eri_backend_eff == "metal" and eri_precision_eff == "fp32") else "fp64"
    )
    scf_schwarz_tol, exp_int_schwarz_tol, exp_scf_schwarz_tol = _resolve_scf_schwarz_state(
        orb_basis,
        scf_aux,
        schwarz_val=schwarz_val,
        schwarz_explicit=schwarz_explicit,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_result=uks_result,  # type: ignore[arg-type]
    )
    scf_schwarz_active = scf_schwarz_tol > 0.0
    expected_e_nuc = _expected_nuclear_repulsion(system, pc_field)
    overlap_exact = compute_overlap_matrix(orb_basis)
    if integrals is not None:
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - expected_e_nuc) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)

    j2c_scf = compute_eri_2c_matrix(scf_aux)
    j2c_scf_sym = _symmetrize_matrix(j2c_scf)
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    need_lr = spec.lr_exchange_beta != 0.0 and spec.range_sep_omega_bohr_inv > 0.0
    factor_lr: _MetricFactor | None = None
    b_lr: np.ndarray | None = None
    eri_3c_lr_raw: np.ndarray | None = None
    if need_lr:
        factor_lr, b_lr, eri_3c_lr_raw = _prepare_lr_factor_and_b(
            orb_basis,
            scf_aux,
            spec.range_sep_omega_bohr_inv,
            lindep=lindep_val,
            screen_tol=screen_tol,
            b_tensor_lr=b_tensor_lr,
        )

    if uks_config is None:
        eff_uks_cfg = UKSConfig(
            functional=spec,
            grid_level=mol_grid.level,
            max_iterations=200,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
            density_floor=density_floor,
        )
    else:
        eff_uks_cfg = replace(uks_config, functional=spec, grid_level=mol_grid.level)

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_for_grad(
            orb_basis,
            scf_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val if uks_result is None else scf_schwarz_tol,
            precision=eri_precision_eff,
            backend=eri_backend_eff,
        )
        if scf_schwarz_active:
            apply_eri_3c_schwarz_mask(
                eri_3c_scf_raw,
                orb_basis,
                scf_aux,
                schwarz_tol=scf_schwarz_tol,
                in_place=True,
            )
        factor_scf, b_scf = _build_b_from_factor(
            j2c_scf_sym,
            factor_scf,
            eri_3c_scf_raw,
            lindep=lindep_val,
        )
        if uks_result is None:
            kinetic = compute_kinetic_matrix(orb_basis)
            nuclear = compute_nuclear_matrix(
                system.atomic_numbers, system.positions_bohr, orb_basis
            )
            if pc_field is not None and pc_field.n_charges > 0:
                nuclear = nuclear + compute_point_charge_attraction(
                    pc_field,
                    orb_basis,
                    backend=backend_req,
                )
            ints_local = _make_local_ri_integrals(
                system,
                orb_basis,
                scf_aux,
                overlap=overlap_exact,
                kinetic=kinetic,
                nuclear=nuclear,
                b_scf=b_scf,
                nuclear_repulsion_energy=expected_e_nuc,
                point_charges=pc_field,
                eri_precision=actual_eri_precision,
                eri_schwarz_tol=scf_schwarz_tol,
            )
            uks = run_uks(
                ints_local,
                orb_basis,
                mol_grid,
                spin=system.spin,
                functional=spec,
                b_tensor_lr=b_lr,
                config=eff_uks_cfg,
                initial_guess=initial_guess,
            )
            if not uks.converged:
                raise _SCFConvergenceError(_uks_failure_message(uks))
        else:
            uks = uks_result
    else:
        factor_scf = _verify_or_align_b_gauge(
            integrals.b_tensor,
            orb_basis,
            scf_aux,
            j2c_scf_sym,
            factor_scf,
            lindep=lindep_val,
            screen_tol=screen_tol,
            name="b_tensor",
            eri_precision=integrals.eri_precision,
            schwarz_tol=scf_schwarz_tol,
        )
        validate_integrals_identity(
            integrals,
            system=system,
            basis=orb_basis,
            aux_basis=scf_aux,
            point_charges=pc_field,
            expected_schwarz_tol=exp_int_schwarz_tol,
        )
        b_scf = integrals.b_tensor
        if factor_scf.has_dropped:
            eri_3c_scf_raw = compute_eri_3c_for_grad(
                orb_basis,
                scf_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                precision=eri_precision_eff,
                backend=eri_backend_eff,
            )
            if scf_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c_scf_raw,
                    orb_basis,
                    scf_aux,
                    schwarz_tol=scf_schwarz_tol,
                    in_place=True,
                )
        if uks_result is None:
            uks = run_uks(
                integrals,
                orb_basis,
                mol_grid,
                spin=system.spin,
                functional=spec,
                b_tensor_lr=b_lr,
                config=eff_uks_cfg,
                initial_guess=initial_guess,
            )
            if not uks.converged:
                raise _SCFConvergenceError(_uks_failure_message(uks))
        else:
            uks = uks_result

    c_a, c_b, eps_a, eps_b, fock_a, fock_b = _validate_uks_result_for_gradient(
        uks,
        system,
        orb_basis,
        overlap_exact,
        spec,
        mol_grid,
        expected_e_nuc=expected_e_nuc,
        aux_basis=scf_aux,
        point_charges=pc_field,
        integrals=integrals,
        expected_schwarz_tol=exp_scf_schwarz_tol,
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_a, c_b)

    n_ao = orb_basis.n_ao
    n_alpha = uks.n_alpha
    n_beta = uks.n_beta
    c_occ_a = np.ascontiguousarray(c_a[:, :n_alpha], dtype=np.float64)
    c_occ_b = np.ascontiguousarray(c_b[:, :n_beta], dtype=np.float64)
    if uks_result is not None:
        validate_supplied_occupied_orbitals(
            (c_a, c_b),
            (eps_a, eps_b),
            (n_alpha, n_beta),
            _build_uks_focks(
                (c_occ_a, c_occ_b),
                _core_hamiltonian(system, orb_basis, integrals, pc_field, backend_req),
                orb_basis,
                mol_grid,
                spec,
                b_scf,
                b_lr,
                density_floor=eff_uks_cfg.density_floor,
            ),
            None if dropped_ao is None else (fock_a, fock_b),
            "uks_result",
            is_fp32="mlx_fp32" in (uks.backend_used, uks.grid_backend_used)
            or actual_eri_precision == "fp32",
        )
        if not is_scf_grid:
            warnings.warn(_other_grid_message("uks_result"), RuntimeWarning, stacklevel=2)
    eps_occ_a = eps_a[:n_alpha]
    eps_occ_b = eps_b[:n_beta]

    d_a = c_occ_a @ c_occ_a.T
    d_a = 0.5 * d_a + 0.5 * d_a.T
    w_a = (c_occ_a * eps_occ_a[None, :]) @ c_occ_a.T
    if n_beta > 0:
        d_b = c_occ_b @ c_occ_b.T
        d_b = 0.5 * d_b + 0.5 * d_b.T
        w_b = (c_occ_b * eps_occ_b[None, :]) @ c_occ_b.T
    else:
        d_b = np.zeros((n_ao, n_ao), dtype=np.float64)
        w_b = np.zeros((n_ao, n_ao), dtype=np.float64)

    d_tot = 0.5 * (d_a + d_b) + 0.5 * (d_a + d_b).T
    w_uks = w_a + w_b
    w_uks = 0.5 * w_uks + 0.5 * w_uks.T
    if dropped_ao is not None:
        w_uks = w_uks + dropped_ao.uhf_delta_w(fock_a, d_a, fock_b, d_b)
        w_uks = 0.5 * w_uks + 0.5 * w_uks.T

    n_ao = orb_basis.n_ao
    occupied = (c_occ_a.shape[1], c_occ_b.shape[1])
    density_bytes = _scf_density_bytes(
        n_ao, factor_scf, *(occupied if spec.hf_exchange_alpha != 0.0 else ())
    )
    has_lr_density = need_lr and factor_lr is not None and b_lr is not None and b_lr.shape[0] > 0
    if has_lr_density:
        # The full-range gamma_3c stays live while the long-range densities are built.
        density_bytes = max(
            density_bytes,
            8 * factor_scf.n_aux * n_ao**2 + _scf_density_bytes(n_ao, factor_lr, *occupied),
        )
    _admission.admit(additional_bytes=density_bytes)
    gamma_3c, gamma_2c = _build_uks_2e_densities(
        b_scf,
        factor_scf,
        c_occ_a,
        c_occ_b,
        d_tot,
        hf_exchange_alpha=spec.hf_exchange_alpha,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )

    g_nuc = nuclear_repulsion_gradient(system)
    g_1e = contract_1e_gradients(system, orb_basis, d_tot, w_uks)
    mm_grad: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    if pc_field is not None:
        g_nuc_mm_qm, g_nuc_mm_mm = nuclear_mm_repulsion_gradients(system, pc_field)
        g_el_mm_qm, g_el_mm_mm = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            d_tot,
            backend=backend_req,
        )
        g_nuc = g_nuc + g_nuc_mm_qm
        g_1e = g_1e + g_el_mm_qm
        mm_grad = g_nuc_mm_mm + g_el_mm_mm
        mm_forces = -mm_grad

    g_2e = _contract_eri_3c_gradient_with_schwarz(
        orb_basis,
        scf_aux,
        gamma_3c,
        pair_screen_tol=screen_tol,
        schwarz_tol=scf_schwarz_tol,
        apply_schwarz=scf_schwarz_active,
        n_atoms=system.n_atoms,
        backend=resolved_backend,
        in_place=True,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c, n_atoms=system.n_atoms)

    if has_lr_density:
        gamma_3c_lr, gamma_2c_lr = _build_uks_lr_exchange_densities(
            b_lr,
            factor_lr,
            c_occ_a,
            c_occ_b,
            lr_exchange_beta=spec.lr_exchange_beta,
            eri_3c_lr_raw=eri_3c_lr_raw,
        )
        g_2e_lr = contract_eri_3c_lr_gradient(
            orb_basis,
            scf_aux,
            gamma_3c_lr,
            spec.range_sep_omega_bohr_inv,
            pair_screen_tol=screen_tol,
            n_atoms=system.n_atoms,
        ) - contract_eri_2c_lr_gradient(
            scf_aux,
            gamma_2c_lr,
            spec.range_sep_omega_bohr_inv,
            n_atoms=system.n_atoms,
        )
        g_2e = g_2e + g_2e_lr

    g_xc_ao, g_xc_wt = contract_xc_gradient_uks(
        system,
        orb_basis,
        mol_grid,
        d_a,
        d_b,
        spec,
        density_floor=eff_uks_cfg.density_floor,
    )
    g_xc = g_xc_ao + g_xc_wt
    total_grad = g_nuc + g_1e + g_2e + g_xc

    scf_result: UKSResult | None = None
    if keep_scf_result:
        is_own_grid = grid is None and uks_result is None
        scf_result = _drop_rebuildable_grid(uks) if is_own_grid else uks
    return UKSGradientResult(
        gradient=total_grad,
        forces=-total_grad,
        nuclear_gradient=g_nuc,
        one_electron_gradient=g_1e,
        two_electron_gradient=g_2e,
        xc_gradient=g_xc,
        xc_ao_gradient=g_xc_ao,
        xc_weight_gradient=g_xc_wt,
        total_energy=float(uks.total_energy),
        s_squared=float(uks.s_squared),
        functional=spec.name,
        grid_level=mol_grid.level,
        mm_gradient=mm_grad,
        mm_forces=mm_forces,
        scf_result=scf_result,
    )


def ri_rks_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    rks_result: RKSResult | None = None,
    integrals: RIIntegrals | None = None,
    b_tensor_lr: np.ndarray | None = None,
    rks_config: RKSConfig | None = None,
    grad_config: RKSGradientConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
) -> np.ndarray:
    """Compute the analytical RI-RKS nuclear gradient array ``(n_atoms, 3)``.

    Convenience wrapper around `run_rks_gradient` returning a contiguous
    float64 array ``dE/dR`` in Hartree/bohr.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        functional: Optional functional name or `FunctionalSpec`.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`.
        grid: Optional pre-built `MolecularGrid`.
        grid_level: Optional quadrature grid level.
        rks_result: Optional converged `RKSResult`.
        integrals: Optional prebuilt `RIIntegrals`.
        b_tensor_lr: Optional precomputed range-separated RI tensor.
        rks_config: Optional `RKSConfig`.
        grad_config: Optional `RKSGradientConfig`.
        point_charges: Optional classical `PointChargeField`.
        spherical: Optional spherical/Cartesian override.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
        pair_screen_tol: Primitive-pair screening tolerance.
        schwarz_tol: Optional Cauchy-Schwarz screening threshold.
        eri_precision: Optional three-center ERI precision override.
        eri_backend: Optional three-center ERI backend override.
        backend: Execution backend selector.

    Returns:
        Contiguous float64 array of shape ``(n_atoms, 3)`` in Hartree/bohr.
    """

    res = run_rks_gradient(
        system,
        basis,
        functional=functional,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
        rks_result=rks_result,
        integrals=integrals,
        b_tensor_lr=b_tensor_lr,
        rks_config=rks_config,
        grad_config=grad_config,
        point_charges=point_charges,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        backend=backend,
    )
    return np.array(res.gradient, dtype=np.float64, copy=True, order="C")


def ri_uks_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    uks_result: UKSResult | None = None,
    integrals: RIIntegrals | None = None,
    b_tensor_lr: np.ndarray | None = None,
    uks_config: UKSConfig | None = None,
    grad_config: UKSGradientConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
) -> np.ndarray:
    """Compute the analytical RI-UKS nuclear gradient array ``(n_atoms, 3)``.

    Convenience wrapper around `run_uks_gradient` returning a contiguous
    float64 array ``dE/dR`` in Hartree/bohr.

    Args:
        system: Target `MolecularSystem` in Bohr with ``spin >= 0``.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        functional: Optional functional name or `FunctionalSpec`.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`.
        grid: Optional pre-built `MolecularGrid`.
        grid_level: Optional quadrature grid level.
        uks_result: Optional converged `UKSResult`.
        integrals: Optional prebuilt `RIIntegrals`.
        b_tensor_lr: Optional precomputed range-separated RI tensor.
        uks_config: Optional `UKSConfig`.
        grad_config: Optional `UKSGradientConfig`.
        point_charges: Optional classical `PointChargeField`.
        spherical: Optional spherical/Cartesian override.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
        pair_screen_tol: Primitive-pair screening tolerance.
        schwarz_tol: Optional Cauchy-Schwarz screening threshold.
        eri_precision: Optional three-center ERI precision override.
        eri_backend: Optional three-center ERI backend override.
        backend: Execution backend selector.

    Returns:
        Contiguous float64 array of shape ``(n_atoms, 3)`` in Hartree/bohr.
    """

    res = run_uks_gradient(
        system,
        basis,
        functional=functional,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
        uks_result=uks_result,
        integrals=integrals,
        b_tensor_lr=b_tensor_lr,
        uks_config=uks_config,
        grad_config=grad_config,
        point_charges=point_charges,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        backend=backend,
    )
    return np.array(res.gradient, dtype=np.float64, copy=True, order="C")


class KSForceTerm:
    """`ForceTerm` adapter exposing molecular RI-RKS and RI-UKS energies and forces.

    Evaluates analytical closed-shell or open-shell Kohn-Sham DFT energies and
    forces for an isolated (non-periodic) molecule with optional QM/MM
    point-charge embedding and returns MLX arrays compatible with
    `mlx_atomistic.minimize` and `mlx_atomistic.md`. Defaults to
    ``unit="angstrom"`` and ``energy_unit="kJ/mol"`` matching `QCForceTerm`.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False
    supports_compile = False

    def __init__(
        self,
        symbols_or_numbers: Sequence[str | int | np.integer],
        basis: str,
        *,
        functional: str | FunctionalSpec | None = None,
        aux_basis: str | None = None,
        grid_level: GridLevel | None = None,
        charge: int = 0,
        spin: int = 0,
        unrestricted: bool | None = None,
        spherical: bool | None = None,
        unit: Literal["angstrom", "bohr"] = "angstrom",
        energy_unit: str = "kJ/mol",
        rks_config: RKSConfig | None = None,
        uks_config: UKSConfig | None = None,
        grad_config: RKSGradientConfig | UKSGradientConfig | None = None,
        point_charges: PointChargeField | None = None,
        lindep: float = 1e-12,
        pair_screen_tol: float = 1e-15,
        schwarz_tol: float | None = None,
        eri_precision: EriPrecision | None = None,
        eri_backend: EriBackend | None = None,
        backend: GradBackend = "auto",
        reuse_previous_scf: bool = False,
        name: str = "ks",
    ) -> None:
        """Configure a molecular Kohn-Sham DFT `ForceTerm` for isolated molecules.

        Args:
            symbols_or_numbers: Sequence of element symbols or atomic numbers.
            basis: Bundled orbital basis set name (for example ``"sto-3g"`` or
                ``"def2-svp"``).
            functional: Canonical functional name (``"lda"``, ``"pbe"``,
                ``"blyp"``, ``"pbe0"``, ``"b3lyp"``, ``"cam-b3lyp"``, ``"hf"``)
                or `FunctionalSpec`. When omitted, taken from ``rks_config`` or
                ``uks_config``, or ``"pbe"`` without one. An explicit value
                overrides the config.
            aux_basis: Optional SCF auxiliary basis name. Uses the bundled
                default ``jkfit`` pairing when omitted.
            grid_level: Becke quadrature grid level (``"coarse"``,
                ``"medium"``, or ``"fine"``). When omitted, taken from
                ``rks_config`` or ``uks_config``, or ``"medium"`` without one.
                An explicit value overrides the config.
            charge: Net molecular charge. Defaults to ``0``.
            spin: Spin excess ``N_alpha - N_beta >= 0``. Defaults to ``0``.
            unrestricted: Whether to run spin-unrestricted UKS. Defaults to
                ``False`` when ``spin == 0`` and ``True`` when ``spin > 0``.
            spherical: Optional spherical/Cartesian override for the orbital
                basis.
            unit: Coordinate unit of input ``positions``, ``"angstrom"`` or
                ``"bohr"``. Defaults to ``"angstrom"``.
            energy_unit: Output energy unit, one of ``"kJ/mol"`` (or
                ``"kj_mol"``), ``"kcal/mol"`` (or ``"kcal_mol"``),
                ``"hartree"``, or ``"eV"``. Defaults to ``"kJ/mol"``.
            rks_config: Optional `RKSConfig` for closed-shell RKS runs.
            uks_config: Optional `UKSConfig` for open-shell or unrestricted UKS
                runs.
            grad_config: Optional `RKSGradientConfig` or `UKSGradientConfig`.
            point_charges: Optional default `PointChargeField` for QM/MM
                electrostatic embedding.
            lindep: Auxiliary metric eigenvalue threshold. Defaults to ``1e-12``.
            pair_screen_tol: Three-center pair screening threshold. Defaults to
                ``1e-15``.
            schwarz_tol: Optional Cauchy-Schwarz shell-triple screening
                threshold for Metal FP32 three-center ERIs.
            eri_precision: Optional three-center ERI precision override,
                ``"fp64"`` or ``"fp32"``.
            eri_backend: Optional three-center ERI backend override, ``"auto"``,
                ``"cpu"``, or ``"metal"``.
            backend: Execution backend selector, one of ``"auto"``, ``"cpu"``,
                or ``"metal"``. Defaults to ``"auto"``.
            reuse_previous_scf: Whether each SCF starts from the state of the last
                successful evaluation, projected onto the new geometry. This
                usually saves a few SCF iterations in MD, minimization and scans.
                Results then depend on the history within the SCF limits. This can
                add energy drift in NVE, and a restarted run does not repeat the
                same numbers. The calculation also follows the electronic state of
                the previous geometry, which a fresh start need not find. A state
                that cannot be used is ignored without a message. Cannot be
                combined with ``mix_homo_lumo=True``. Use one term for each image
                or replica. Defaults to ``False``.
            name: Force-term label for diagnostics. Defaults to ``"ks"``.

        Raises:
            ValueError: If any chemical, functional, basis, grid, unit,
                embedding, or solver parameter is invalid.
            RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without an available Apple Silicon Metal GPU.
        """

        if not isinstance(basis, str):
            msg = f"basis must be a bundled basis name string, got {type(basis).__name__}"
            raise ValueError(msg)
        if aux_basis is not None and not isinstance(aux_basis, str):
            msg = f"aux_basis must be a basis name string or None, got {type(aux_basis).__name__}"
            raise ValueError(msg)
        if unrestricted is not None and not isinstance(unrestricted, bool):
            msg = f"unrestricted must be a bool or None, got {unrestricted!r}"
            raise ValueError(msg)
        if spherical is not None and not isinstance(spherical, bool):
            msg = f"spherical must be a bool or None, got {spherical!r}"
            raise ValueError(msg)
        if not isinstance(unit, str) or unit.strip().lower() not in ("angstrom", "bohr"):
            msg = f"unit must be 'angstrom' or 'bohr', got {unit!r}"
            raise ValueError(msg)
        if rks_config is not None and not isinstance(rks_config, RKSConfig):
            msg = f"rks_config must be an RKSConfig or None, got {type(rks_config).__name__}"
            raise ValueError(msg)
        if uks_config is not None and not isinstance(uks_config, UKSConfig):
            msg = f"uks_config must be a UKSConfig or None, got {type(uks_config).__name__}"
            raise ValueError(msg)
        # Passing the config of the other spin treatment is rejected below.
        ks_config = rks_config if rks_config is not None else uks_config
        if functional is None:
            functional = "pbe" if ks_config is None else ks_config.functional
        if grid_level is None:
            grid_level = "medium" if ks_config is None else ks_config.grid_level
        spec = resolve_functional(functional)
        if not isinstance(grid_level, str) or grid_level not in ("coarse", "medium", "fine"):
            msg = f"grid_level must be 'coarse', 'medium', or 'fine', got {grid_level!r}"
            raise ValueError(msg)
        if grad_config is not None and not isinstance(
            grad_config, (RKSGradientConfig, UKSGradientConfig)
        ):
            msg = (
                "grad_config must be RKSGradientConfig, UKSGradientConfig, or None, "
                f"got {type(grad_config).__name__}"
            )
            raise ValueError(msg)
        if point_charges is not None and not isinstance(point_charges, PointChargeField):
            msg = (
                "point_charges must be a PointChargeField or None, "
                f"got {type(point_charges).__name__}"
            )
            raise ValueError(msg)
        if not isinstance(name, str) or not name.strip():
            msg = f"name must be a nonempty string, got {name!r}"
            raise ValueError(msg)

        lindep_val = _validate_nonneg_real(lindep, "lindep")
        screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
        energy_unit_norm, energy_scale = _ks_energy_scale_from_hartree(energy_unit)
        unit_norm = unit.strip().lower()

        if isinstance(symbols_or_numbers, (str, bytes)):
            msg = "symbols_or_numbers must be a sequence of element identifiers, not str or bytes"
            raise ValueError(msg)
        raw_items = list(symbols_or_numbers)
        if not raw_items:
            msg = "KSForceTerm requires at least one atom"
            raise ValueError(msg)
        dummy_coords = np.zeros((len(raw_items), 3), dtype=np.float64)
        dummy_coords[:, 0] = np.arange(len(raw_items), dtype=np.float64) * 2.0
        probe_sys = MolecularSystem.from_positions(
            raw_items,
            dummy_coords,
            charge=charge,
            spin=spin,
            unit="bohr",
        )

        use_uks = (probe_sys.spin > 0) if unrestricted is None else unrestricted
        if not use_uks and (probe_sys.spin != 0 or probe_sys.n_electrons % 2 != 0):
            msg = (
                "closed-shell KSForceTerm (unrestricted=False) requires spin == 0 and an "
                f"even electron count, got spin={probe_sys.spin}, "
                f"n_electrons={probe_sys.n_electrons}"
            )
            raise ValueError(msg)
        if use_uks and rks_config is not None:
            msg = "rks_config cannot be used with unrestricted KSForceTerm, pass uks_config"
            raise ValueError(msg)
        if not use_uks and uks_config is not None:
            msg = "uks_config cannot be used with closed-shell KSForceTerm, pass rks_config"
            raise ValueError(msg)
        if use_uks and grad_config is not None and not isinstance(grad_config, UKSGradientConfig):
            msg = "grad_config must be UKSGradientConfig or None for unrestricted KSForceTerm"
            raise ValueError(msg)
        if not use_uks and grad_config is not None and not isinstance(
            grad_config, RKSGradientConfig
        ):
            msg = "grad_config must be RKSGradientConfig or None for closed-shell KSForceTerm"
            raise ValueError(msg)
        _validate_reuse_previous_scf(reuse_previous_scf, uks_config)

        backend_req = _merge_grad_backend_request(
            backend,
            None if grad_config is None else grad_config.backend,
        )
        schwarz_val = _merge_schwarz_tol(
            schwarz_tol,
            None if grad_config is None else grad_config.schwarz_tol,
        )
        eri_precision_req = _merge_eri_precision_request(
            eri_precision,
            None if grad_config is None else grad_config.eri_precision,
        )
        eri_backend_req = _merge_eri_backend_request(
            eri_backend,
            None if grad_config is None else grad_config.eri_backend,
        )
        if backend_req == "metal" and not mx.metal.is_available():
            msg = "Metal GPU gradient backend requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        if eri_backend_req == "metal" and not mx.metal.is_available():
            msg = "Metal GPU three-center ERI backend requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)

        _resolve_bases_for_gradient(
            probe_sys,
            basis,
            aux_basis=aux_basis,
            aux_basis_mp2=None,
            spherical=spherical,
            allow_open_shell=use_uks,
        )

        self.name = name.strip()
        self.symbols = probe_sys.symbols
        self.atomic_numbers = probe_sys.atomic_numbers
        self.n_atoms = probe_sys.n_atoms
        self.basis = basis
        self.functional: FunctionalSpec = spec
        self.aux_basis = aux_basis
        self.grid_level: GridLevel = grid_level
        self.charge = probe_sys.charge
        self.spin = probe_sys.spin
        self.unrestricted = use_uks
        self.spherical = spherical
        self.unit: Literal["angstrom", "bohr"] = "bohr" if unit_norm == "bohr" else "angstrom"
        self.energy_unit = energy_unit_norm
        self.rks_config = rks_config
        self.uks_config = uks_config
        self.grad_config = grad_config
        self.point_charges = point_charges
        self.lindep = lindep_val
        self.pair_screen_tol = screen_tol
        self.schwarz_tol = schwarz_val
        self.eri_precision: EriPrecision | None = eri_precision_req
        self.eri_backend: EriBackend | None = eri_backend_req
        self.backend: GradBackend = backend_req
        self._energy_scale = energy_scale
        self._force_scale = energy_scale * (1.0 if unit_norm == "bohr" else 1.0 / BOHR_TO_ANGSTROM)
        # Private, so that a checkpoint without the option keeps its identity.
        self._reuse_previous_scf = reuse_previous_scf
        # Replaced as a whole after energy and forces succeeded. It is never changed in place.
        self._previous_scf: _PreviousSCF | None = None

    @property
    def reuse_previous_scf(self) -> bool:
        """Whether each SCF starts from the state of the previous geometry."""

        return self._reuse_previous_scf

    def reset_history(self) -> None:
        """Forget the previous SCF state, so that the next SCF uses the default start.

        Call it after a large change of the point charges, which alone do not drop the state.
        Without ``reuse_previous_scf=True`` there is no such state, and this does nothing.
        """

        self._previous_scf = None

    def energy_forces_with_mm(
        self,
        positions: mx.array,
        point_charges: PointChargeField | None = None,
        *,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Compute energy, QM nuclear forces, and optional MM point-charge forces.

        Args:
            positions: Nuclear coordinates of shape ``(n_atoms, 3)`` in
                ``self.unit``.
            point_charges: Optional `PointChargeField` overriding
                ``self.point_charges`` for this evaluation.
            cell: Must be ``None``. Periodic boundary conditions are not
                supported for molecular GTO Kohn-Sham DFT.

        Returns:
            Tuple ``(energy, qm_forces, mm_forces)`` in ``self.energy_unit``
            and ``self.energy_unit / self.unit``. ``mm_forces`` is ``None``
            when neither ``point_charges`` nor ``self.point_charges`` is set.

        Raises:
            ValueError: If ``cell is not None``, ``positions`` or
                ``point_charges`` are invalid, or SCF fails to converge.
            RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without an available Metal GPU.
        """

        if cell is not None:
            msg = "KSForceTerm only supports isolated non-periodic molecules (cell must be None)"
            raise ValueError(msg)
        if point_charges is not None and not isinstance(point_charges, PointChargeField):
            msg = (
                "point_charges must be a PointChargeField or None, "
                f"got {type(point_charges).__name__}"
            )
            raise ValueError(msg)
        active_pc = self.point_charges if point_charges is None else point_charges

        raw_pos = _validate_real_numeric_positions(positions, "positions")
        pos_np = np.asarray(raw_pos, dtype=np.float64)
        if pos_np.shape != (self.n_atoms, 3) or not np.all(np.isfinite(pos_np)):
            msg = f"positions must be finite with shape {(self.n_atoms, 3)}, got {pos_np.shape}"
            raise ValueError(msg)

        system = MolecularSystem.from_positions(
            self.symbols,
            pos_np,
            charge=self.charge,
            spin=self.spin,
            unit=self.unit,
        )
        result: RKSGradientResult | UKSGradientResult
        state: _PreviousSCF | None = None
        if self._reuse_previous_scf:
            result, state = self._run_from_previous_scf(system, active_pc)
        else:
            result = self._run_gradient(system, active_pc, None)
        energy_out = result.total_energy * self._energy_scale
        forces_out = result.forces * self._force_scale
        mm_forces_raw = result.mm_forces

        out_dtype = mx.float64 if mx.default_device() == mx.cpu else mx.float32
        mm_forces_mx = (
            None
            if mm_forces_raw is None
            else as_mx_array(mm_forces_raw * self._force_scale, dtype=out_dtype)
        )
        outputs = (
            as_mx_array(np.asarray(energy_out, dtype=np.float64), dtype=out_dtype),
            as_mx_array(forces_out, dtype=out_dtype),
            mm_forces_mx,
        )
        if state is not None:
            self._previous_scf = state
        return outputs

    def _run_gradient(
        self,
        system: MolecularSystem,
        point_charges: PointChargeField | None,
        initial_guess: SCFGuess | None,
    ) -> RKSGradientResult | UKSGradientResult:
        """Run the restricted or the unrestricted gradient with the options of this term."""

        if self.unrestricted:
            return run_uks_gradient(
                system,
                self.basis,
                functional=self.functional,
                aux_basis=self.aux_basis,
                grid_level=self.grid_level,
                uks_config=self.uks_config,
                grad_config=UKSGradientConfig(
                    backend=self.backend,
                    schwarz_tol=self.schwarz_tol,
                    eri_precision=self.eri_precision,
                    eri_backend=self.eri_backend,
                ),
                point_charges=point_charges,
                spherical=self.spherical,
                lindep=self.lindep,
                pair_screen_tol=self.pair_screen_tol,
                schwarz_tol=self.schwarz_tol,
                eri_precision=self.eri_precision,
                eri_backend=self.eri_backend,
                backend=self.backend,
                initial_guess=initial_guess,
                keep_scf_result=self._reuse_previous_scf,
            )
        else:
            return run_rks_gradient(
                system,
                self.basis,
                functional=self.functional,
                aux_basis=self.aux_basis,
                grid_level=self.grid_level,
                rks_config=self.rks_config,
                grad_config=RKSGradientConfig(
                    backend=self.backend,
                    schwarz_tol=self.schwarz_tol,
                    eri_precision=self.eri_precision,
                    eri_backend=self.eri_backend,
                ),
                point_charges=point_charges,
                spherical=self.spherical,
                lindep=self.lindep,
                pair_screen_tol=self.pair_screen_tol,
                schwarz_tol=self.schwarz_tol,
                eri_precision=self.eri_precision,
                eri_backend=self.eri_backend,
                backend=self.backend,
                initial_guess=initial_guess,
                keep_scf_result=self._reuse_previous_scf,
            )

    def _run_from_previous_scf(
        self, system: MolecularSystem, point_charges: PointChargeField | None
    ) -> tuple[RKSGradientResult | UKSGradientResult, _PreviousSCF]:
        """Run a gradient from the previous state and return the state to keep."""

        config = self.uks_config if self.unrestricted else self.rks_config
        default = UKSConfig() if self.unrestricted else RKSConfig()
        # Public attributes can be assigned. Elements, charge, spin and basis are checked by the
        # projection, and the other settings of the SCF here. Point charges keep the state.
        return _run_from_previous(
            self._previous_scf,
            partial(self._run_gradient, system, point_charges),
            system=system,
            basis=load_basis(system, self.basis, spherical=self.spherical),
            lindep_ao=(default if config is None else config).lindep_ao,
            settings=(
                self.unrestricted,
                config,
                self.functional,
                self.grid_level,
                self.aux_basis,
                self.lindep,
                self.pair_screen_tol,
                self.schwarz_tol,
                self.eri_precision,
                self.eri_backend,
                self.backend,
            ),
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Compute potential energy and analytical QM forces for ``positions``.

        Includes electrostatic embedding from ``self.point_charges`` when set.

        Args:
            positions: Nuclear coordinates of shape ``(n_atoms, 3)`` in
                ``self.unit``.
            cell: Must be ``None``. Periodic boundary conditions are not
                supported for molecular GTO Kohn-Sham DFT.
            pairs: Ignored (``uses_neighbor_list = False``).

        Returns:
            Tuple ``(energy, forces)`` as MLX arrays in ``self.energy_unit``
            and ``self.energy_unit / self.unit``.

        Raises:
            ValueError: If ``cell is not None``, ``positions`` shape or values
                are invalid, or SCF fails to converge.
            RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without an available Metal GPU.
        """

        _ = pairs
        energy, forces, _ = self.energy_forces_with_mm(
            positions,
            point_charges=self.point_charges,
            cell=cell,
        )
        return energy, forces
