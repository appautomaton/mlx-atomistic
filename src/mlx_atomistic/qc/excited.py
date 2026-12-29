"""Closed-shell and open-shell RI excited-state solvers and dipole integrals."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._excited_metal import (
    ClosedShellADC2MetalOps,
    ClosedShellCISMetalOperator,
    ExcitedBackend,
    OpenShellUADC2MetalOps,
    OpenShellUCISMetalOperator,
    _metal_mo_transform_workspace_bytes,
    _transform_dipole_ao_blocks,
    _transform_dipole_ao_ov,
    resolve_excited_backend,
    transform_b_mo_block_metal,
    validate_excited_backend,
)
from mlx_atomistic.qc._gto_kernels import (
    _check_finite_array,
    _collect_ao_pair_batch,
    _expand_basis,
    _group_shell_pairs_by_l,
    _hermite_e_1d,
    _transform_2d_block,
)
from mlx_atomistic.qc._reference_stability import (
    is_reference_stable,
    require_roots_above_mp2,
    require_stable_reference,
)
from mlx_atomistic.qc._spherical import cart_exponents
from mlx_atomistic.qc._supplied_results import (
    _AMPLITUDE_ORTHONORMALITY_TOL,
    _SUPPLIED_ROOT_RESIDUAL_RANGE,
)
from mlx_atomistic.qc._validation import validate_scf_integrals_pair
from mlx_atomistic.qc.basis import BasisSet, load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _check_chunked_finite_and_symmetric,
    _validate_basis_matches_system,
    _validate_nonneg_real,
    build_ri_integrals,
)
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFConfig, RHFResult, run_rhf
from mlx_atomistic.qc.uhf import UHFConfig, UHFResult, run_uhf

__all__ = [
    "ADC2Result",
    "CISDResult",
    "CISResult",
    "UADC2Result",
    "UCISResult",
    "compute_dipole_integrals",
    "davidson_eigensolver",
    "run_ri_adc2",
    "run_ri_cis",
    "run_ri_cis_d",
    "run_ri_uadc2",
    "run_ri_ucis",
]

# Exact SI 2019 / CODATA 2018 unit conversion constants.
_HARTREE_TO_EV: float = 27.211386245988
_HC_EV_NM: float = 1239.8419843320026

_HALF_TRANSFORM_CAP_BYTES = 64 << 20
_DENSE_4INDEX_CAP_BYTES = 64 << 20
_DIRECT_EIGH_MAX_DIM = 64
_POLE_SAFETY_GAP = 1e-5
_POLE_SCAN_BATCH = 1 << 16
_GAP_TOL = 1e-12
_ORTHO_TOL = 1e-7
_MATCH_TOL = 1e-10
_METAL_FP32_DAVIDSON_TOL_FLOOR = 1e-6
_METAL_FP32_ANTISYMMETRY_TOL = 1e-4


def _safe_inv_denom(denom: np.ndarray) -> np.ndarray:
    """Safely compute ``1 / denom`` where ``|denom| > _POLE_SAFETY_GAP`` without divide warnings."""

    mask = np.abs(denom) > _POLE_SAFETY_GAP
    return np.where(mask, 1.0 / np.where(mask, denom, 1.0), 0.0)


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        msg = f"{name} must be a bool, got {value!r}"
        raise ValueError(msg)
    return value


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def _require_pos_int(value: object, name: str) -> int:
    out = _require_nonneg_int(value, name)
    if out < 1:
        msg = f"{name} must be at least 1, got {out}"
        raise ValueError(msg)
    return out


def _require_finite_real_scalar(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not np.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _require_pos_float(value: object, name: str) -> float:
    out = _require_finite_real_scalar(value, name)
    if out <= 0.0:
        msg = f"{name} must be positive and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_spin_state(spin_state: object) -> Literal["singlet", "triplet"]:
    if not isinstance(spin_state, str):
        msg = f"spin_state must be 'singlet' or 'triplet', got {spin_state!r}"
        raise ValueError(msg)
    key = spin_state.strip().lower()
    if key == "singlet":
        return "singlet"
    if key == "triplet":
        return "triplet"
    msg = f"spin_state must be 'singlet' or 'triplet', got {spin_state!r}"
    raise ValueError(msg)


def _validate_optional_schwarz_tol(value: object) -> float | None:
    if value is None:
        return None
    return _validate_nonneg_real(value, "schwarz_tol")


def _validate_optional_eri_precision(value: object) -> Literal["fp64", "fp32"] | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in ("fp64", "fp32"):
        msg = f"eri_precision must be 'fp64', 'fp32', or None, got {value!r}"
        raise ValueError(msg)
    return value


def _validate_optional_eri_backend(value: object) -> Literal["auto", "cpu", "metal"] | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in ("auto", "cpu", "metal"):
        msg = f"eri_backend must be 'auto', 'cpu', 'metal', or None, got {value!r}"
        raise ValueError(msg)
    return value


def _validate_optional_resolved_backend(
    value: object, name: str = "backend_used"
) -> Literal["cpu", "metal"] | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in ("cpu", "metal"):
        msg = f"{name} must be 'cpu', 'metal', or None, got {value!r}"
        raise ValueError(msg)
    return value


def _opt_array_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is b
    return bool(np.array_equal(a, b))


def _freeze_array(arr: np.ndarray, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if not np.all(np.isfinite(out)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


def _freeze_wavelengths(arr: np.ndarray, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if np.any(np.isnan(out)) or np.any(out < 0.0):
        msg = f"{name} must contain nonnegative non-NaN values"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


def _energies_to_ev_and_nm(energies_ha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    energies_ev = energies_ha * _HARTREE_TO_EV
    with np.errstate(divide="ignore", invalid="ignore"):
        wavelengths_nm = np.where(energies_ev > 0.0, _HC_EV_NM / energies_ev, np.inf)
    return energies_ev, wavelengths_nm


def _coerce_point_charge_field(point_charges: Any | None) -> PointChargeField | None:
    """Validate and coerce an optional MM point-charge field to `PointChargeField`."""

    if point_charges is None:
        return None
    if isinstance(point_charges, PointChargeField):
        return point_charges
    if not (hasattr(point_charges, "coords_bohr") and hasattr(point_charges, "charges")):
        msg = (
            "point_charges must be a PointChargeField or expose coords_bohr and "
            f"charges attributes, got {type(point_charges).__name__}"
        )
        raise ValueError(msg)
    raw_inc = getattr(point_charges, "include_nuc_mm", True)
    return PointChargeField(
        coords_bohr=point_charges.coords_bohr,
        charges=point_charges.charges,
        include_nuc_mm=_require_bool(raw_inc, "point_charges.include_nuc_mm"),
    )


def compute_dipole_integrals(
    basis: BasisSet,
    *,
    origin_bohr: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact symmetric AO electric dipole integrals ``<mu | r - O | nu>``.

    Evaluates the three Cartesian components using the exact one-dimensional
    McMurchie-Davidson Hermite identity ``(x - O_x) = (x - P_x) + (P_x - O_x)``
    for arbitrary spherical or Cartesian Gaussian shells. Matches PySCF
    ``mol.intor("int1e_r")`` with common gauge origin ``origin_bohr``.

    Args:
        basis: Validated orbital `BasisSet` instance.
        origin_bohr: Optional three-element gauge origin in Bohr. Defaults to
            ``(0.0, 0.0, 0.0)``.

    Returns:
        Contiguous float64 array of shape ``(3, n_ao, n_ao)`` with symmetric
        ``(n_ao, n_ao)`` component matrices in atomic units (Bohr).

    Raises:
        ValueError: If ``basis`` is not a `BasisSet`, ``origin_bohr`` does not
            have shape ``(3,)`` with finite real entries, or intermediate values
            overflow.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if origin_bohr is None:
        origin = np.zeros(3, dtype=np.float64)
    else:
        origin = _as_real_f64_contiguous(origin_bohr, "origin_bohr")
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            msg = f"origin_bohr must be a finite real vector of shape (3,), got {origin.shape}"
            raise ValueError(msg)

    subs = _expand_basis(basis)
    n_ao = basis.n_ao
    out = np.zeros((3, n_ao, n_ao), dtype=np.float64)
    buckets = _group_shell_pairs_by_l(subs)

    for (l_a, l_b), pairs in buckets.items():
        kept, starts, p, p_pos, pa, pb, k_ab, c_ab = _collect_ao_pair_batch(
            subs,
            pairs,
            l_a,
            l_b,
            screen_tol=0.0,
        )
        if not kept:
            continue
        has_t1 = (l_a + l_b) >= 1
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            ex_full = _hermite_e_1d(l_a, l_b, p, pa[:, 0], pb[:, 0])
            ey_full = _hermite_e_1d(l_a, l_b, p, pa[:, 1], pb[:, 1])
            ez_full = _hermite_e_1d(l_a, l_b, p, pa[:, 2], pb[:, 2])
            ex0, ey0, ez0 = ex_full[:, :, 0, :], ey_full[:, :, 0, :], ez_full[:, :, 0, :]
            if has_t1:
                ex1, ey1, ez1 = ex_full[:, :, 1, :], ey_full[:, :, 1, :], ez_full[:, :, 1, :]
            else:
                ex1 = np.zeros_like(ex0)
                ey1 = np.zeros_like(ey0)
                ez1 = np.zeros_like(ez0)

            po = p_pos - origin[None, :]
            dx_op = po[:, 0][None, None, :] * ex0 + ex1
            dy_op = po[:, 1][None, None, :] * ey0 + ey1
            dz_op = po[:, 2][None, None, :] * ez0 + ez1
            pref = c_ab * k_ab * np.power(math.pi / p, 1.5)

            exps_a = cart_exponents(l_a)
            exps_b = cart_exponents(l_b)
            na_c, nb_c = len(exps_a), len(exps_b)
            r_prim = np.empty((p.shape[0], 3, na_c, nb_c), dtype=np.float64)
            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    sx = ex0[ax, bx]
                    sy = ey0[ay, by]
                    sz = ez0[az, bz]
                    r_prim[:, 0, ia, ib] = pref * dx_op[ax, bx] * sy * sz
                    r_prim[:, 1, ia, ib] = pref * sx * dy_op[ay, by] * sz
                    r_prim[:, 2, ia, ib] = pref * sx * sy * dz_op[az, bz]

            r_shell = np.add.reduceat(r_prim, starts, axis=0)
            r_shell = _transform_2d_block(
                r_shell,
                l_a,
                l_b,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )

        for k_sp, (ia_sh, ib_sh) in enumerate(kept):
            sa, sb = subs[ia_sh], subs[ib_sh]
            blk = r_shell[k_sp]
            out[:, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
            if ia_sh != ib_sh:
                out[:, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = blk.transpose(0, 2, 1)

    res = np.ascontiguousarray(0.5 * out + 0.5 * out.transpose(0, 2, 1), dtype=np.float64)
    _check_finite_array(res, "dipole_integrals")
    return res


def _mgs_orthonormalize_columns(
    basis: np.ndarray,
    candidates: np.ndarray,
    *,
    norm_tol: float = 1e-12,
) -> np.ndarray:
    """Orthonormalize ``candidates`` against ``basis`` and each other via two-pass MGS."""

    accepted: list[np.ndarray] = []
    n_basis = basis.shape[1]
    for col_idx in range(candidates.shape[1]):
        vec = np.array(candidates[:, col_idx], dtype=np.float64, copy=True)
        for _ in range(2):
            if n_basis > 0:
                vec -= basis @ (basis.T @ vec)
            for prev in accepted:
                vec -= float(np.dot(prev, vec)) * prev
        nrm = float(np.linalg.norm(vec))
        if np.isfinite(nrm) and nrm > norm_tol:
            accepted.append(vec / nrm)
    if not accepted:
        return np.empty((basis.shape[0], 0), dtype=np.float64)
    return np.column_stack(accepted)


def _select_initial_subspace(
    diag: np.ndarray,
    n_roots: int,
    max_subspace: int,
    initial_guess: np.ndarray | None,
    *,
    min_init_subspace: int | None = None,
) -> np.ndarray:
    n_dim = diag.shape[0]
    order = np.argsort(diag, kind="mergesort")
    if min_init_subspace is None:
        target_init = min(n_dim, max_subspace, max(n_roots + 8, 2 * n_roots + 4, 16))
        # Include diagonal ties at the boundary so degenerate pairs are not split.
        while target_init < min(n_dim, max_subspace):
            if diag[order[target_init]] - diag[order[target_init - 1]] <= 1e-4:
                target_init += 1
            else:
                break
    else:
        target_init = min(n_dim, max_subspace, max(n_roots, min_init_subspace))

    basis = np.empty((n_dim, 0), dtype=np.float64)
    if initial_guess is not None:
        g_arr = _as_real_f64_contiguous(initial_guess, "initial_guess")
        if g_arr.ndim == 1:
            g_arr = g_arr[:, None]
        if g_arr.ndim != 2 or g_arr.shape[0] != n_dim or g_arr.shape[1] < 1:
            msg = f"initial_guess must have shape ({n_dim}, k) with k >= 1, got {g_arr.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(g_arr)):
            msg = "initial_guess must contain only finite values"
            raise ValueError(msg)
        n_use = min(g_arr.shape[1], max_subspace)
        basis = _mgs_orthonormalize_columns(basis, g_arr[:, :n_use])

    if basis.shape[1] < target_init:
        needed = target_init - basis.shape[1]
        cand_cols: list[np.ndarray] = []
        for idx in order:
            unit = np.zeros(n_dim, dtype=np.float64)
            unit[int(idx)] = 1.0
            cand_cols.append(unit)
            if len(cand_cols) >= needed + basis.shape[1] + 4:
                break
        if cand_cols:
            added = _mgs_orthonormalize_columns(basis, np.column_stack(cand_cols))
            if added.shape[1] > 0:
                take = min(added.shape[1], target_init - basis.shape[1])
                basis = (
                    np.hstack([basis, added[:, :take]]) if basis.shape[1] > 0 else added[:, :take]
                )

    if basis.shape[1] < n_roots:
        for idx in order:
            if basis.shape[1] >= n_roots:
                break
            unit = np.zeros(n_dim, dtype=np.float64)
            unit[int(idx)] = 1.0
            added = _mgs_orthonormalize_columns(basis, unit[:, None])
            if added.shape[1] > 0:
                basis = np.hstack([basis, added]) if basis.shape[1] > 0 else added

    return basis


def _apply_matvec(
    matvec: Callable[[np.ndarray], np.ndarray],
    vec: np.ndarray,
    n_dim: int,
) -> np.ndarray:
    """Evaluate ``matvec(vec)`` and validate 1D float64 shape and finiteness."""

    out = _as_real_f64_contiguous(matvec(vec), "matvec(v)")
    if out.shape != (n_dim,) or not np.all(np.isfinite(out)):
        msg = f"matvec returned invalid shape {out.shape} or non-finite values"
        raise ValueError(msg)
    return out


def _orth_single_against(
    v_sub: np.ndarray,
    u_buf: np.ndarray,
    k_u: int,
    vec: np.ndarray,
    *,
    norm_tol: float = 1e-12,
) -> np.ndarray | None:
    """Two-pass MGS orthonormalization of ``vec`` against ``v_sub`` and ``u_buf[:, :k_u]``."""

    out = np.array(vec, dtype=np.float64, copy=True)
    for _ in range(2):
        if v_sub.shape[1] > 0:
            out -= v_sub @ (v_sub.T @ out)
        if k_u > 0:
            u_cur = u_buf[:, :k_u]
            out -= u_cur @ (u_cur.T @ out)
    nrm = float(np.linalg.norm(out))
    if np.isfinite(nrm) and nrm > norm_tol:
        return out / nrm
    return None


# Plain Krylov vectors that the missed-root check needs before it may certify.
_ROOT_CHECK_KRYLOV_VECTORS = 20


def _certify_orthogonal_complement(
    matvec: Callable[[np.ndarray], np.ndarray],
    diag: np.ndarray,
    u_conv: np.ndarray,
    au_conv: np.ndarray,
    best_evals: np.ndarray,
    order: np.ndarray,
    *,
    tol_val: float,
    anti_tol_val: float | None,
    max_add: int,
    max_steps: int,
    probe_round: int,
) -> tuple[Literal["found", "certified", "unresolved"], np.ndarray, np.ndarray, int]:
    """Certify the orthogonal complement of converged Ritz vectors ``u_conv``.

    Searches ``P_{U_conv^perp} A P_{U_conv^perp}`` from a dense Gaussian vector.
    Preconditioned residuals and plain Krylov vectors expand the subspace in
    turn. The first kind converges quickly. The second kind also reaches roots
    that live on high diagonals, which the preconditioner suppresses, so
    ``_ROOT_CHECK_KRYLOV_VECTORS`` of them are required.

    The search ends with one of three outcomes: ``"found"`` (a lower Ritz root or
    improved combined Ritz value is discovered), ``"certified"`` (the
    complement lowest eigenpair converges above ``theta_cut`` or the complement
    space is exhausted with verified symmetry), or ``"unresolved"`` (the step
    budget is exhausted or symmetry fails, requiring the caller to fail closed).
    """

    n_dim = diag.shape[0]
    n_req = best_evals.shape[0]
    rem_dim = n_dim - n_req
    empty = np.empty((n_dim, 0), dtype=np.float64)
    if rem_dim <= 0:
        return "certified", empty, empty, 0
    if max_add <= 0 or max_steps <= 0:
        return "unresolved", empty, empty, 0

    h_conv_raw = u_conv.T @ au_conv
    theta_cut = float(best_evals[n_req - 1])
    probe_tol = max(tol_val, 1e-11 * max(1.0, abs(theta_cut)))
    if anti_tol_val is not None:
        probe_tol = max(probe_tol, anti_tol_val)

    def _projected_symmetry_ok(
        u_cur: np.ndarray,
        au_cur: np.ndarray,
        h_uu_cur: np.ndarray,
    ) -> bool:
        h_cu = u_conv.T @ au_cur
        h_uc = u_cur.T @ au_conv
        h_all_raw = np.block([[h_conv_raw, h_cu], [h_uc, h_uu_cur]])
        h_all_sym = 0.5 * h_all_raw + 0.5 * h_all_raw.T
        skew_all = 0.5 * (h_all_raw - h_all_raw.T)
        mat_scale = float(np.max(np.linalg.norm(h_all_sym, axis=0))) if h_all_sym.size else 0.0
        if anti_tol_val is None:
            sym_tol = max(tol_val, 1e-12 * mat_scale)
            return float(np.max(np.linalg.norm(skew_all, axis=0))) <= sym_tol
        skew_floor = max(anti_tol_val, 1e-5 * mat_scale)
        return float(np.max(np.abs(skew_all))) <= skew_floor

    def _check_combined(
        u_cur: np.ndarray,
        au_cur: np.ndarray,
        h_uu_cur: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        h_cu = u_conv.T @ au_cur
        h_uc = u_cur.T @ au_conv
        h_comb_raw = np.block([[h_conv_raw, h_cu], [h_uc, h_uu_cur]])
        h_comb = 0.5 * h_comb_raw + 0.5 * h_comb_raw.T
        ev_c, rv_c = scipy.linalg.eigh(h_comb, check_finite=False)
        improved = np.flatnonzero(ev_c[:n_req] < best_evals - probe_tol)
        if improved.size == 0:
            return None
        u_coords = rv_c[n_req:, improved]
        q_coeff, r_coeff = np.linalg.qr(u_coords, mode="reduced")
        keep = np.abs(np.diag(r_coeff)) > 1e-12
        if not np.any(keep):
            return None
        q_use = q_coeff[:, keep][:, :max_add]
        return (
            np.ascontiguousarray(u_cur @ q_use, dtype=np.float64),
            np.ascontiguousarray(au_cur @ q_use, dtype=np.float64),
        )

    steps = 0
    u_row_n2 = np.sum(u_conv * u_conv, axis=1)
    uncov_mask = (1.0 - u_row_n2) > 1e-12

    # First check up to 2 uncovered coordinates whose diagonal already sits below
    # theta_cut so warm starts pinned to a higher invariant subspace recover fast.
    n_low_checked = 0
    for idx in order:
        if n_low_checked >= 2 or steps >= max_steps:
            break
        idx_i = int(idx)
        if diag[idx_i] >= theta_cut - probe_tol:
            break
        if not uncov_mask[idx_i]:
            continue
        unit = np.zeros(n_dim, dtype=np.float64)
        unit[idx_i] = 1.0
        u_low = _orth_single_against(u_conv, empty, 0, unit)
        if u_low is None:
            continue
        au_low = _apply_matvec(matvec, u_low, n_dim)
        steps += 1
        n_low_checked += 1
        rq_low = float(np.dot(u_low, au_low))
        if rq_low < theta_cut - probe_tol:
            return "found", u_low[:, None], au_low[:, None], steps
        comb_low = _check_combined(
            u_low[:, None],
            au_low[:, None],
            np.array([[rq_low]], dtype=np.float64),
        )
        if comb_low is not None:
            return "found", comb_low[0], comb_low[1], steps

    if steps >= max_steps:
        return "unresolved", empty, empty, steps

    # The spectrum spans tens of Hartree because of core excitations, so a plain
    # Lanczos search needs hundreds of steps. Dividing the residual by this positive
    # diagonal reaches the lowest root in tens of steps.
    diag_shifted = diag - theta_cut
    precond = np.maximum(diag_shifted, 1e-3 * max(float(np.max(np.abs(diag_shifted))), 1e-12))

    # Preallocate complement basis buffers and incremental projection.
    max_u = min(rem_dim, max(64, min(256, max_steps + 1)))
    u_buf = np.empty((n_dim, max_u), dtype=np.float64)
    au_buf = np.empty((n_dim, max_u), dtype=np.float64)
    h_uu_raw = np.empty((max_u, max_u), dtype=np.float64)
    k_u = 0
    restarted = False
    n_krylov = 1

    def _append_basis(vec: np.ndarray, avec: np.ndarray) -> None:
        nonlocal k_u
        u_buf[:, k_u] = vec
        au_buf[:, k_u] = avec
        if k_u > 0:
            h_uu_raw[:k_u, k_u] = u_buf[:, :k_u].T @ avec
            h_uu_raw[k_u, :k_u] = vec @ au_buf[:, :k_u]
        h_uu_raw[k_u, k_u] = float(np.dot(vec, avec))
        k_u += 1

    # Seed the search with a deterministic dense Gaussian vector in U_conv^perp.
    rng = np.random.default_rng(0x5EEDDA71 + probe_round)
    u0 = _orth_single_against(u_conv, u_buf, 0, rng.standard_normal(n_dim))
    if u0 is None:
        return "certified", empty, empty, steps
    au0 = _apply_matvec(matvec, u0, n_dim)
    steps += 1
    _append_basis(u0, au0)
    krylov_next = au0

    # Exact diagonal fast path: when A agrees with diag on dense random vectors
    # in U_conv^perp and every uncovered diagonal lies above theta_cut, certify.
    diag_floor_ok = (not np.any(uncov_mask)) or (
        float(np.min(diag[uncov_mask])) >= theta_cut - probe_tol
    )
    if (
        anti_tol_val is None
        and diag_floor_ok
        and float(np.linalg.norm(au0 - diag * u0)) <= 1e-13 * max(1.0, float(np.linalg.norm(au0)))
    ):
        diag_confirmed = rem_dim == 1
        if rem_dim >= 2 and steps < max_steps:
            u1 = _orth_single_against(u_conv, u_buf, k_u, rng.standard_normal(n_dim))
            if u1 is not None:
                au1 = _apply_matvec(matvec, u1, n_dim)
                steps += 1
                _append_basis(u1, au1)
                diag_confirmed = float(np.linalg.norm(au1 - diag * u1)) <= 1e-13 * max(
                    1.0, float(np.linalg.norm(au1))
                )
        if diag_confirmed:
            u_cur = u_buf[:, :k_u]
            au_cur = au_buf[:, :k_u]
            h_cur = h_uu_raw[:k_u, :k_u]
            comb_diag = _check_combined(u_cur, au_cur, h_cur)
            if comb_diag is not None:
                return "found", comb_diag[0], comb_diag[1], steps
            if not _projected_symmetry_ok(u_cur, au_cur, h_cur):
                return "unresolved", empty, empty, steps
            return "certified", empty, empty, steps

    while True:
        u_cur = u_buf[:, :k_u]
        au_cur = au_buf[:, :k_u]
        h_cur = h_uu_raw[:k_u, :k_u]
        h_sym = 0.5 * h_cur + 0.5 * h_cur.T
        ev_u, rv_u = scipy.linalg.eigh(h_sym, check_finite=False)
        mu0 = float(ev_u[0])

        if mu0 < theta_cut - probe_tol:
            take = min(max_add, k_u)
            return (
                "found",
                np.ascontiguousarray(u_cur @ rv_u[:, :take], dtype=np.float64),
                np.ascontiguousarray(au_cur @ rv_u[:, :take], dtype=np.float64),
                steps,
            )

        y0 = rv_u[:, 0]
        r0_full = (au_cur @ y0) - mu0 * (u_cur @ y0)
        r0_perp = r0_full - u_conv @ (u_conv.T @ r0_full)
        gap = max(0.0, mu0 - theta_cut)
        cert_tol = max(tol_val, min(1e-6 * max(1.0, abs(mu0)), 1e-3 * gap))

        res0_anti = 0.0
        if anti_tol_val is None:
            res0 = float(np.linalg.norm(r0_perp))
            search_conv = res0 <= cert_tol and (mu0 - res0) >= theta_cut - probe_tol
        else:
            r0_orth = r0_perp - u_cur @ (u_cur.T @ r0_perp)
            res0_orth = float(np.linalg.norm(r0_orth))
            res0_anti = float(np.linalg.norm((h_cur - h_sym) @ y0))
            search_conv = (
                res0_orth <= cert_tol
                and res0_anti <= anti_tol_val
                and (mu0 - (res0_orth + res0_anti)) >= theta_cut - probe_tol
            )

        exhausted_space = (not restarted) and (k_u >= rem_dim)
        if k_u <= 4 or (k_u % 8 == 0) or search_conv or exhausted_space:
            comb_hit = _check_combined(u_cur, au_cur, h_cur)
            if comb_hit is not None:
                return "found", comb_hit[0], comb_hit[1], steps

        if exhausted_space or (search_conv and n_krylov >= _ROOT_CHECK_KRYLOV_VECTORS):
            if not _projected_symmetry_ok(u_cur, au_cur, h_cur):
                return "unresolved", empty, empty, steps
            return "certified", empty, empty, steps

        if steps >= max_steps:
            return "unresolved", empty, empty, steps

        new_u = None
        is_krylov = False
        if n_krylov < _ROOT_CHECK_KRYLOV_VECTORS and k_u % 2 == 0:
            new_u = _orth_single_against(u_conv, u_buf, k_u, krylov_next)
            is_krylov = new_u is not None
            if not is_krylov:
                # The next Krylov vector lies in the basis, so the chain adds nothing.
                n_krylov = _ROOT_CHECK_KRYLOV_VECTORS
        if new_u is None:
            # In FP32 the in-basis part of the residual is only operator asymmetry.
            r_expand = r0_perp if anti_tol_val is None else r0_orth
            new_u = _orth_single_against(u_conv, u_buf, k_u, r_expand / precond)
        if new_u is None:
            if anti_tol_val is not None and res0_anti > anti_tol_val:
                return "unresolved", empty, empty, steps
            # Invariant subspace reached in B: probe remaining orthogonal space.
            new_u = _orth_single_against(u_conv, u_buf, k_u, rng.standard_normal(n_dim))
            if new_u is None:
                comb_end = _check_combined(u_cur, au_cur, h_cur)
                if comb_end is not None:
                    return "found", comb_end[0], comb_end[1], steps
                if not _projected_symmetry_ok(u_cur, au_cur, h_cur):
                    return "unresolved", empty, empty, steps
                return "certified", empty, empty, steps

        if k_u >= max_u:
            restarted = True
            n_keep = max(4, max_u // 2)
            u_keep = u_cur @ rv_u[:, :n_keep]
            au_keep = au_cur @ rv_u[:, :n_keep]
            gram_err = float(np.max(np.abs(u_keep.T @ u_keep - np.eye(n_keep))))
            if gram_err > 1e-11:
                u_keep, r_qr = np.linalg.qr(u_keep, mode="reduced")
                au_keep = scipy.linalg.solve_triangular(r_qr.T, au_keep.T, lower=True).T
            u_buf[:, :n_keep] = u_keep
            au_buf[:, :n_keep] = au_keep
            h_uu_raw[:n_keep, :n_keep] = u_keep.T @ au_keep
            k_u = n_keep
            new_u = _orth_single_against(u_conv, u_buf, k_u, new_u)
            if new_u is None:
                new_u = _orth_single_against(u_conv, u_buf, k_u, rng.standard_normal(n_dim))
                if new_u is None:
                    return "unresolved", empty, empty, steps

        new_au = _apply_matvec(matvec, new_u, n_dim)
        steps += 1
        _append_basis(new_u, new_au)
        if is_krylov:
            n_krylov += 1
            krylov_next = new_au


def _davidson_eigensolver_impl(
    matvec: Callable[[np.ndarray], np.ndarray],
    diag: np.ndarray,
    n_roots: int,
    *,
    tol: float = 1e-8,
    max_iter: int = 200,
    max_subspace: int | None = None,
    level_shift: float = 1e-4,
    initial_guess: np.ndarray | None = None,
    antisymmetry_tol: float | None = None,
    min_init_subspace: int | None = None,
    certify_complement: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Internal implementation of block Davidson with optional complement certification."""

    diag_arr = _as_real_f64_contiguous(diag, "diag")
    if diag_arr.ndim != 1 or diag_arr.shape[0] < 1 or not np.all(np.isfinite(diag_arr)):
        msg = f"diag must be a finite 1D float64 array with length >= 1, got shape {diag_arr.shape}"
        raise ValueError(msg)
    n_dim = int(diag_arr.shape[0])
    n_req = _require_pos_int(n_roots, "n_roots")
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) cannot exceed operator dimension ({n_dim})"
        raise ValueError(msg)
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    shift_val = _validate_nonneg_real(level_shift, "level_shift")
    shift_floor = max(shift_val, 1e-12)
    anti_tol_val = (
        _require_pos_float(antisymmetry_tol, "antisymmetry_tol")
        if antisymmetry_tol is not None
        else None
    )
    min_init_val = (
        _require_pos_int(min_init_subspace, "min_init_subspace")
        if min_init_subspace is not None
        else None
    )

    if max_subspace is None:
        max_sub = min(n_dim, max(8 * n_req, n_req + 32, 48))
    else:
        max_sub = _require_pos_int(max_subspace, "max_subspace")
        if max_sub < n_req:
            msg = f"max_subspace ({max_sub}) must be at least n_roots ({n_req})"
            raise ValueError(msg)
        max_sub = min(n_dim, max_sub)

    if n_dim <= _DIRECT_EIGH_MAX_DIM or (n_dim <= 256 and n_req * 2 >= n_dim):
        mat_raw = np.empty((n_dim, n_dim), dtype=np.float64)
        eye_vec = np.zeros(n_dim, dtype=np.float64)
        for j in range(n_dim):
            eye_vec[j] = 1.0
            mat_raw[:, j] = _apply_matvec(matvec, eye_vec, n_dim)
            eye_vec[j] = 0.0
        mat_sym = 0.5 * mat_raw + 0.5 * mat_raw.T
        skew = 0.5 * (mat_raw - mat_raw.T)
        evals, evecs = scipy.linalg.eigh(mat_sym, check_finite=False)
        evals_req = np.ascontiguousarray(evals[:n_req], dtype=np.float64)
        evecs_req = np.ascontiguousarray(evecs[:, :n_req], dtype=np.float64)

        av_req = np.empty((n_dim, n_req), dtype=np.float64)
        for k in range(n_req):
            av_req[:, k] = _apply_matvec(matvec, evecs_req[:, k], n_dim)

        true_res = av_req - evecs_req * evals_req[None, :]
        true_res_norms = np.linalg.norm(true_res, axis=0)
        mat_scale = float(np.max(np.linalg.norm(mat_sym, axis=0)))
        if anti_tol_val is None:
            mat_res = (mat_raw @ evecs_req) - evecs_req * evals_req[None, :]
            mat_res_norms = np.linalg.norm(mat_res, axis=0)
            max_col_skew = float(np.max(np.linalg.norm(skew, axis=0)))
            sym_tol = max(tol_val, 1e-12 * mat_scale)
            direct_conv = (
                float(np.max(true_res_norms)) <= tol_val
                and float(np.max(mat_res_norms)) <= tol_val
                and max_col_skew <= sym_tol
            )
        else:
            anti_norms = np.linalg.norm(skew @ evecs_req, axis=0)
            action_diff = np.linalg.norm(av_req - (mat_raw @ evecs_req), axis=0)
            max_abs_skew = float(np.max(np.abs(skew)))
            skew_floor = max(anti_tol_val, 1e-5 * mat_scale)
            direct_conv = (
                float(np.max(anti_norms)) <= anti_tol_val
                and float(np.max(true_res_norms)) <= tol_val + anti_tol_val
                and float(np.max(action_diff)) <= max(tol_val, anti_tol_val)
                and max_abs_skew <= skew_floor
            )
        return evals_req, evecs_req, direct_conv, 1

    v_sub = _select_initial_subspace(
        diag_arr,
        n_req,
        max_sub,
        initial_guess,
        min_init_subspace=min_init_val,
    )
    av_sub = np.column_stack(
        [_apply_matvec(matvec, v_sub[:, col_idx], n_dim) for col_idx in range(v_sub.shape[1])]
    )

    order = np.argsort(diag_arr, kind="mergesort")
    fallback_cursor = 0
    probe_round = 0
    probe_steps_used = 0
    best_evals = np.empty(n_req, dtype=np.float64)
    best_evecs = np.empty((n_dim, n_req), dtype=np.float64)
    converged = False
    iters = 0

    for it in range(1, max_it + 1):
        iters = it
        h_raw = v_sub.T @ av_sub
        h_proj = 0.5 * h_raw + 0.5 * h_raw.T
        evals, ritz = scipy.linalg.eigh(h_proj, check_finite=False)
        best_evals = evals[:n_req]
        ritz_req = ritz[:, :n_req]
        best_evecs = v_sub @ ritz_req
        if anti_tol_val is None:
            residuals = (av_sub @ ritz_req) - best_evecs * best_evals[None, :]
            res_norms = np.linalg.norm(residuals, axis=0)
            sub_converged = float(np.max(res_norms)) <= tol_val
        else:
            # Project out bounded in-subspace antisymmetry from FP32 matvecs
            # while still failing closed if operator asymmetry exceeds ceiling.
            residuals = (av_sub @ ritz_req) - v_sub @ (h_raw @ ritz_req)
            res_norms = np.linalg.norm(residuals, axis=0)
            anti_norms = np.linalg.norm((h_raw - h_proj) @ ritz_req, axis=0)
            sub_converged = (
                float(np.max(res_norms)) <= tol_val
                and float(np.max(anti_norms)) <= anti_tol_val
            )

        if sub_converged:
            if not certify_complement:
                converged = True
                break
            # Check all directions already sampled, including trial vectors
            # outside the requested Ritz space. Their skew can be invisible
            # to the residuals of the requested roots.
            skew = h_raw - h_proj
            mat_scale = float(np.max(np.linalg.norm(h_proj, axis=0)))
            if anti_tol_val is None:
                sym_ok = float(np.max(np.linalg.norm(skew, axis=0))) <= max(
                    tol_val, 1e-12 * mat_scale
                )
            else:
                sym_ok = float(np.max(np.abs(skew))) <= max(anti_tol_val, 1e-5 * mat_scale)
            if not sym_ok or v_sub.shape[1] >= n_dim:
                converged = sym_ok
                break
            rem_probe_budget = max_it - probe_steps_used
            if rem_probe_budget <= 0:
                break
            probe_round += 1
            au_conv = np.ascontiguousarray(av_sub @ ritz_req, dtype=np.float64)
            probe_status, probe_vecs, probe_avs, probe_used = _certify_orthogonal_complement(
                matvec,
                diag_arr,
                best_evecs,
                au_conv,
                best_evals,
                order,
                tol_val=tol_val,
                anti_tol_val=anti_tol_val,
                max_add=min(4, max_sub),
                max_steps=rem_probe_budget,
                probe_round=probe_round,
            )
            probe_steps_used += probe_used
            if probe_status == "certified":
                converged = True
                break
            if probe_status != "found":
                break
            if it == max_it:
                # Keep the better trial space even when another iteration is
                # unavailable. The probe supplied orthogonal columns and their
                # images, so this costs no new operator applications. The
                # expanded space has not been certified and remains unconverged.
                reduced = np.block([
                    [best_evecs.T @ au_conv, best_evecs.T @ probe_avs],
                    [probe_vecs.T @ au_conv, probe_vecs.T @ probe_avs],
                ])
                values, rotation = scipy.linalg.eigh(
                    0.5 * (reduced + reduced.T), check_finite=False
                )
                best_evals = values[:n_req]
                best_evecs = (
                    best_evecs @ rotation[:n_req, :n_req] + probe_vecs @ rotation[n_req:, :n_req]
                )
                break
            # Probe vectors lie in U_conv^perp and may overlap unrequested columns
            # of v_sub, so project against v_sub (or their operator images) first.
            new_probe = _mgs_orthonormalize_columns(v_sub, probe_vecs)
            if new_probe.shape[1] == 0:
                new_probe = _mgs_orthonormalize_columns(v_sub, probe_avs)
            if new_probe.shape[1] == 0:
                break
            new_probe_avs = np.column_stack(
                [
                    _apply_matvec(matvec, new_probe[:, col_idx], n_dim)
                    for col_idx in range(new_probe.shape[1])
                ]
            )
            if v_sub.shape[1] + new_probe.shape[1] <= max_sub:
                v_sub = np.hstack([v_sub, new_probe])
                av_sub = np.hstack([av_sub, new_probe_avs])
            else:
                v_comb = np.hstack([v_sub, new_probe])
                av_comb = np.hstack([av_sub, new_probe_avs])
                h_c_raw = v_comb.T @ av_comb
                h_c = 0.5 * h_c_raw + 0.5 * h_c_raw.T
                _, ritz_c = scipy.linalg.eigh(h_c, check_finite=False)
                n_keep = min(
                    v_comb.shape[1],
                    max(
                        n_req,
                        min(max_sub, max(2 * n_req, n_req + 6, max_sub // 2)),
                    ),
                )
                v_keep = v_comb @ ritz_c[:, :n_keep]
                av_keep = av_comb @ ritz_c[:, :n_keep]
                gram_err = float(np.max(np.abs(v_keep.T @ v_keep - np.eye(n_keep))))
                if gram_err > 1e-11:
                    v_keep, r_qr = np.linalg.qr(v_keep, mode="reduced")
                    av_keep = scipy.linalg.solve_triangular(r_qr.T, av_keep.T, lower=True).T
                v_sub = v_keep
                av_sub = av_keep
            continue

        if it == max_it:
            break

        corr_list: list[np.ndarray] = []
        for k in np.argsort(-res_norms, kind="mergesort"):
            if res_norms[k] <= tol_val:
                continue
            diff = diag_arr - best_evals[k]
            safe_denom = np.where(
                np.abs(diff) >= shift_floor,
                diff,
                np.where(diff >= 0.0, shift_floor, -shift_floor),
            )
            corr = residuals[:, k] / safe_denom
            corr_list.append(corr)

        if not corr_list:
            break

        new_vecs = _mgs_orthonormalize_columns(v_sub, np.column_stack(corr_list))
        if new_vecs.shape[1] == 0:
            # Break symmetry lock by injecting the next orthogonal canonical unit vector.
            while fallback_cursor < n_dim and new_vecs.shape[1] == 0:
                unit = np.zeros(n_dim, dtype=np.float64)
                unit[int(order[fallback_cursor])] = 1.0
                fallback_cursor += 1
                new_vecs = _mgs_orthonormalize_columns(v_sub, unit[:, None])
            if new_vecs.shape[1] == 0:
                break

        # Apply thick restart if adding new_vecs would exceed max_sub.
        if v_sub.shape[1] + new_vecs.shape[1] > max_sub:
            n_keep = min(
                v_sub.shape[1],
                max(
                    n_req,
                    min(
                        max_sub - new_vecs.shape[1],
                        max_sub // 2,
                        max(2 * n_req, n_req + 6),
                    ),
                ),
            )
            ritz_keep = ritz[:, :n_keep]
            v_keep = v_sub @ ritz_keep
            av_keep = av_sub @ ritz_keep
            # Re-orthonormalize v_keep if floating-point drift occurred.
            gram_err = float(np.max(np.abs(v_keep.T @ v_keep - np.eye(n_keep))))
            if gram_err > 1e-11:
                v_keep, r_qr = np.linalg.qr(v_keep, mode="reduced")
                av_keep = scipy.linalg.solve_triangular(r_qr.T, av_keep.T, lower=True).T
            v_sub = v_keep
            av_sub = av_keep
            new_vecs = _mgs_orthonormalize_columns(v_sub, new_vecs)
            avail = max_sub - v_sub.shape[1]
            if avail <= 0:
                break
            if new_vecs.shape[1] > avail:
                new_vecs = new_vecs[:, :avail]
            if new_vecs.shape[1] == 0:
                continue

        new_av_cols = [
            _apply_matvec(matvec, new_vecs[:, col_idx], n_dim)
            for col_idx in range(new_vecs.shape[1])
        ]
        v_sub = np.hstack([v_sub, new_vecs])
        av_sub = np.hstack([av_sub, np.column_stack(new_av_cols)])

    return (
        np.ascontiguousarray(best_evals, dtype=np.float64),
        np.ascontiguousarray(best_evecs, dtype=np.float64),
        converged,
        iters,
    )


def davidson_eigensolver(
    matvec: Callable[[np.ndarray], np.ndarray],
    diag: np.ndarray,
    n_roots: int,
    *,
    tol: float = 1e-8,
    max_iter: int = 200,
    max_subspace: int | None = None,
    level_shift: float = 1e-4,
    initial_guess: np.ndarray | None = None,
    antisymmetry_tol: float | None = None,
    min_init_subspace: int | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Compute the lowest eigenpairs of a symmetric operator via block Davidson.

    Uses thick-restart block-preconditioned Davidson with two-pass Modified
    Gram-Schmidt re-orthogonalization. Falls back to direct ``scipy.linalg.eigh``
    when the operator dimension is at most 64, or when the operator dimension
    is at most 256 and ``n_roots`` is at least half the operator dimension.

    Args:
        matvec: Linear operator callable mapping a 1D float64 vector of length
            ``n_dim`` to a 1D float64 vector of length ``n_dim``.
        diag: Diagonal preconditioner vector of shape ``(n_dim,)``.
        n_roots: Number of lowest eigenpairs to compute.
        tol: Convergence threshold on the maximum Euclidean residual norm across
            all requested roots. Defaults to ``1e-8``.
        max_iter: Maximum number of Davidson iterations. Defaults to ``200``.
        max_subspace: Maximum Krylov subspace dimension before thick restart.
            Chosen automatically when ``None``.
        level_shift: Floor on ``|diag - theta|`` in the diagonal preconditioner
            to avoid division near zero. Defaults to ``1e-4``.
        initial_guess: Optional 2D array of shape ``(n_dim, k)`` supplying warm
            start trial vectors.
        antisymmetry_tol: Optional upper bound on in-subspace operator
            antisymmetry ``||(H_raw - H_sym) y_k||_2`` for reduced-precision
            (FP32) matvecs. When ``None`` (default), checks the exact full
            Euclidean eigenpair residual ``||A x_k - theta_k x_k||_2 <= tol``.
        min_init_subspace: Optional minimum initial Krylov subspace size used
            when warm-starting from high-quality ``initial_guess`` vectors.
            Uses the default padded size when ``None``.

    Returns:
        Tuple ``(eigenvalues, eigenvectors, converged, iterations)`` where
        ``eigenvalues`` has shape ``(n_roots,)`` in ascending order and
        ``eigenvectors`` has shape ``(n_dim, n_roots)`` with orthonormal columns.

    Raises:
        ValueError: If ``diag``, ``n_roots``, ``tol``, ``max_iter``,
            ``max_subspace``, ``level_shift``, ``initial_guess``,
            ``antisymmetry_tol``, ``min_init_subspace``, or ``matvec`` outputs
            are invalid.
    """

    return _davidson_eigensolver_impl(
        matvec,
        diag,
        n_roots,
        tol=tol,
        max_iter=max_iter,
        max_subspace=max_subspace,
        level_shift=level_shift,
        initial_guess=initial_guess,
        antisymmetry_tol=antisymmetry_tol,
        min_init_subspace=min_init_subspace,
        certify_complement=True,
    )


@dataclass(frozen=True)
class CISResult:
    """Result container for closed-shell RI-CIS excited states.

    Attributes:
        excitation_energies: Vertical excitation energies in Hartree of shape
            ``(n_roots,)``.
        excitation_energies_ev: Vertical excitation energies in eV of shape
            ``(n_roots,)``.
        wavelengths_nm: Transition wavelengths in nanometers of shape
            ``(n_roots,)``.
        amplitudes: Spin-adapted CIS singles amplitudes of shape
            ``(n_roots, n_occ_active, n_virt)`` normalized so each root has
            Frobenius norm 1.
        transition_dipoles: Electric transition dipole vectors of shape
            ``(n_roots, 3)`` in atomic units, or ``None`` when neither
            ``basis`` nor ``dipole_ao`` was supplied.
        oscillator_strengths: Length-gauge oscillator strengths of shape
            ``(n_roots,)``, or ``None`` when ``transition_dipoles`` is ``None``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
        converged: Whether the Davidson eigensolver converged for all roots.
        iterations: Number of Davidson iterations performed.
        ground_energy: Ground-state RI-RHF total energy in Hartree.
        excited_total_energies: Excited-state total energies
            ``ground_energy + excitation_energies`` in Hartree.
        n_frozen: Number of frozen occupied spatial orbitals.
        n_occ_active: Number of active occupied spatial orbitals.
        n_virt: Number of virtual spatial orbitals.
        backend_used: Execution backend used by the CIS solver, ``"cpu"``,
            ``"metal"``, or ``None`` when omitted on manually constructed
            instances.
        eri_precision: Three-center ERI precision of the `RIIntegrals` used by
            the CIS solver, ``"fp64"``, ``"fp32"``, or ``None`` when omitted on
            manually constructed instances.
    """

    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    wavelengths_nm: np.ndarray
    amplitudes: np.ndarray
    transition_dipoles: np.ndarray | None
    oscillator_strengths: np.ndarray | None
    spin_state: Literal["singlet", "triplet"]
    converged: bool
    iterations: int
    ground_energy: float
    excited_total_energies: np.ndarray
    n_frozen: int
    n_occ_active: int
    n_virt: int
    backend_used: Literal["cpu", "metal"] | None = None
    eri_precision: Literal["fp64", "fp32"] | None = None

    def __post_init__(self) -> None:
        e_ha = _freeze_array(self.excitation_energies, "excitation_energies")
        e_ev = _freeze_array(self.excitation_energies_ev, "excitation_energies_ev")
        wl = _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        amps = _freeze_array(self.amplitudes, "amplitudes")
        e_tot = _freeze_array(self.excited_total_energies, "excited_total_energies")
        tdip = (
            None
            if self.transition_dipoles is None
            else _freeze_array(self.transition_dipoles, "transition_dipoles")
        )
        osc = (
            None
            if self.oscillator_strengths is None
            else _freeze_array(self.oscillator_strengths, "oscillator_strengths")
        )
        spin = _require_spin_state(self.spin_state)
        conv = _require_bool(self.converged, "converged")
        iters = _require_nonneg_int(self.iterations, "iterations")
        e0 = _require_finite_real_scalar(self.ground_energy, "ground_energy")
        n_frz = _require_nonneg_int(self.n_frozen, "n_frozen")
        n_oa = _require_pos_int(self.n_occ_active, "n_occ_active")
        n_v = _require_pos_int(self.n_virt, "n_virt")
        backend_used = _validate_optional_resolved_backend(self.backend_used, "backend_used")
        eri_precision = _validate_optional_eri_precision(self.eri_precision)

        object.__setattr__(self, "excitation_energies", e_ha)
        object.__setattr__(self, "excitation_energies_ev", e_ev)
        object.__setattr__(self, "wavelengths_nm", wl)
        object.__setattr__(self, "amplitudes", amps)
        object.__setattr__(self, "transition_dipoles", tdip)
        object.__setattr__(self, "oscillator_strengths", osc)
        object.__setattr__(self, "spin_state", spin)
        object.__setattr__(self, "converged", conv)
        object.__setattr__(self, "iterations", iters)
        object.__setattr__(self, "ground_energy", e0)
        object.__setattr__(self, "excited_total_energies", e_tot)
        object.__setattr__(self, "n_frozen", n_frz)
        object.__setattr__(self, "n_occ_active", n_oa)
        object.__setattr__(self, "n_virt", n_v)
        object.__setattr__(self, "backend_used", backend_used)
        object.__setattr__(self, "eri_precision", eri_precision)

    @property
    def reference_stable_in_subspace(self) -> bool:
        """Return whether every solved root lies above the RHF reference.

        ``False`` means that a state of single excitations lies at or below the
        reference, within ``1e-6`` Hartree. ``True`` covers only the solved roots
        of ``spin_state``. Use `analyze_rhf_stability` for a full test.
        """

        return is_reference_stable(self.excitation_energies)

    def __eq__(self, other: object) -> bool:
        """Compare two `CISResult` instances by exact value equality."""

        if not isinstance(other, CISResult):
            return NotImplemented
        return (
            self.spin_state == other.spin_state
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.ground_energy == other.ground_energy
            and self.n_frozen == other.n_frozen
            and self.n_occ_active == other.n_occ_active
            and self.n_virt == other.n_virt
            and self.backend_used == other.backend_used
            and self.eri_precision == other.eri_precision
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.amplitudes, other.amplitudes)
            and np.array_equal(self.excited_total_energies, other.excited_total_energies)
            and _opt_array_equal(self.transition_dipoles, other.transition_dipoles)
            and _opt_array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


@dataclass(frozen=True)
class CISDResult:
    """Result container for closed-shell perturbative RI-CIS(D) excited states.

    Attributes:
        excitation_energies: Perturbatively corrected CIS(D) excitation energies
            in Hartree of shape ``(n_roots,)``.
        excitation_energies_ev: CIS(D) excitation energies in eV.
        wavelengths_nm: Transition wavelengths in nanometers.
        cis_excitation_energies: Underlying CIS excitation energies in Hartree.
        doubles_direct_corrections: Direct doubles energy corrections
            ``E_D_direct`` in Hartree.
        doubles_indirect_corrections: Indirect MP2-coupled corrections
            ``E_D_indirect`` in Hartree.
        amplitudes: Underlying CIS amplitudes of shape
            ``(n_roots, n_occ_active, n_virt)`` normalized to Frobenius norm 1.
        transition_dipoles: Electric transition dipole vectors of shape
            ``(n_roots, 3)`` in atomic units, or ``None``.
        oscillator_strengths: Oscillator strengths evaluated with CIS(D)
            excitation energies and CIS transition dipoles, or ``None``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
        converged: Whether the underlying CIS solver converged. It does not judge
            the size of the doubles correction.
        iterations: Number of Davidson iterations used by CIS.
        rhf_energy: Ground-state RI-RHF energy in Hartree.
        mp2_correlation_energy: Ground-state RI-MP2 correlation energy in
            Hartree.
        ground_energy: Ground-state RI-MP2 total energy
            ``rhf_energy + mp2_correlation_energy`` in Hartree.
        excited_total_energies: Excited-state total energies
            ``ground_energy + excitation_energies`` in Hartree.
        n_frozen: Number of frozen occupied spatial orbitals.
        n_occ_active: Number of active occupied spatial orbitals.
        n_virt: Number of virtual spatial orbitals.
    """

    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    wavelengths_nm: np.ndarray
    cis_excitation_energies: np.ndarray
    doubles_direct_corrections: np.ndarray
    doubles_indirect_corrections: np.ndarray
    amplitudes: np.ndarray
    transition_dipoles: np.ndarray | None
    oscillator_strengths: np.ndarray | None
    spin_state: Literal["singlet", "triplet"]
    converged: bool
    iterations: int
    rhf_energy: float
    mp2_correlation_energy: float
    ground_energy: float
    excited_total_energies: np.ndarray
    n_frozen: int
    n_occ_active: int
    n_virt: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "excitation_energies",
            _freeze_array(self.excitation_energies, "excitation_energies"),
        )
        object.__setattr__(
            self,
            "excitation_energies_ev",
            _freeze_array(self.excitation_energies_ev, "excitation_energies_ev"),
        )
        object.__setattr__(
            self, "wavelengths_nm", _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        )
        object.__setattr__(
            self,
            "cis_excitation_energies",
            _freeze_array(self.cis_excitation_energies, "cis_excitation_energies"),
        )
        object.__setattr__(
            self,
            "doubles_direct_corrections",
            _freeze_array(self.doubles_direct_corrections, "doubles_direct_corrections"),
        )
        object.__setattr__(
            self,
            "doubles_indirect_corrections",
            _freeze_array(self.doubles_indirect_corrections, "doubles_indirect_corrections"),
        )
        object.__setattr__(self, "amplitudes", _freeze_array(self.amplitudes, "amplitudes"))
        object.__setattr__(
            self,
            "transition_dipoles",
            None
            if self.transition_dipoles is None
            else _freeze_array(self.transition_dipoles, "transition_dipoles"),
        )
        object.__setattr__(
            self,
            "oscillator_strengths",
            None
            if self.oscillator_strengths is None
            else _freeze_array(self.oscillator_strengths, "oscillator_strengths"),
        )
        object.__setattr__(self, "spin_state", _require_spin_state(self.spin_state))
        object.__setattr__(self, "converged", _require_bool(self.converged, "converged"))
        object.__setattr__(self, "iterations", _require_nonneg_int(self.iterations, "iterations"))
        object.__setattr__(
            self, "rhf_energy", _require_finite_real_scalar(self.rhf_energy, "rhf_energy")
        )
        object.__setattr__(
            self,
            "mp2_correlation_energy",
            _require_finite_real_scalar(self.mp2_correlation_energy, "mp2_correlation_energy"),
        )
        object.__setattr__(
            self, "ground_energy", _require_finite_real_scalar(self.ground_energy, "ground_energy")
        )
        object.__setattr__(
            self,
            "excited_total_energies",
            _freeze_array(self.excited_total_energies, "excited_total_energies"),
        )
        object.__setattr__(self, "n_frozen", _require_nonneg_int(self.n_frozen, "n_frozen"))
        object.__setattr__(
            self, "n_occ_active", _require_pos_int(self.n_occ_active, "n_occ_active")
        )
        object.__setattr__(self, "n_virt", _require_pos_int(self.n_virt, "n_virt"))

    def __eq__(self, other: object) -> bool:
        """Compare two `CISDResult` instances by exact value equality."""

        if not isinstance(other, CISDResult):
            return NotImplemented
        return (
            self.spin_state == other.spin_state
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.rhf_energy == other.rhf_energy
            and self.mp2_correlation_energy == other.mp2_correlation_energy
            and self.ground_energy == other.ground_energy
            and self.n_frozen == other.n_frozen
            and self.n_occ_active == other.n_occ_active
            and self.n_virt == other.n_virt
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.cis_excitation_energies, other.cis_excitation_energies)
            and np.array_equal(self.doubles_direct_corrections, other.doubles_direct_corrections)
            and np.array_equal(
                self.doubles_indirect_corrections, other.doubles_indirect_corrections
            )
            and np.array_equal(self.amplitudes, other.amplitudes)
            and np.array_equal(self.excited_total_energies, other.excited_total_energies)
            and _opt_array_equal(self.transition_dipoles, other.transition_dipoles)
            and _opt_array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


@dataclass(frozen=True)
class ADC2Result:
    """Result container for strict second-order closed-shell RI-ADC(2) states.

    Attributes:
        excitation_energies: Strict ADC(2) vertical excitation energies in
            Hartree of shape ``(n_roots,)``.
        excitation_energies_ev: Vertical excitation energies in eV.
        wavelengths_nm: Transition wavelengths in nanometers.
        amplitudes: Singles component ``X_1`` of the full normalized ADC(2)
            eigenvector (satisfying ``||X_1||^2 + ||X_2||^2 == 1``) of shape
            ``(n_roots, n_occ_active, n_virt)``.
        singles_norm_sq: Squared singles norm ``||X_1||^2`` per root of shape
            ``(n_roots,)``, measuring single-excitation character.
        transition_dipoles: First-order ISR electric transition dipole vectors
            of shape ``(n_roots, 3)`` in atomic units, or ``None``.
        oscillator_strengths: Length-gauge oscillator strengths of shape
            ``(n_roots,)``, or ``None``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
        converged: Whether all roots passed the backend's secular and
            Davidson checks. Inspect ``folded_residual_norms`` separately
            for an absolute residual requirement.
        iterations: Total number of nonlinear Newton-Davidson macro-iterations.
        rhf_energy: Ground-state RI-RHF energy in Hartree.
        mp2_correlation_energy: Ground-state RI-MP2 correlation energy in
            Hartree.
        ground_energy: Ground-state RI-MP2 total energy
            ``rhf_energy + mp2_correlation_energy`` in Hartree.
        excited_total_energies: Excited-state total energies
            ``ground_energy + excitation_energies`` in Hartree.
        n_frozen: Number of frozen occupied spatial orbitals.
        n_occ_active: Number of active occupied spatial orbitals.
        n_virt: Number of virtual spatial orbitals.
        backend_used: Backend of the folded operator, ``"cpu"`` or ``"metal"``.
        eri_precision: Precision of the three-center integrals. This is
            ``"fp32"`` if any SCF or MP2 block used FP32 and ``"fp64"`` otherwise.
        folded_residual_norms: Read-only array of shape ``(n_roots,)`` in Hartree.
            Each entry is ``||M_eff(omega) X_1 - omega X_1||_2 / ||X_1||_2``
            at the returned energy, including for unconverged roots. It uses
            the solver's operator and precision. Manually constructed results
            may omit these three diagnostics.
    """

    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    wavelengths_nm: np.ndarray
    amplitudes: np.ndarray
    singles_norm_sq: np.ndarray
    transition_dipoles: np.ndarray | None
    oscillator_strengths: np.ndarray | None
    spin_state: Literal["singlet", "triplet"]
    converged: bool
    iterations: int
    rhf_energy: float
    mp2_correlation_energy: float
    ground_energy: float
    excited_total_energies: np.ndarray
    n_frozen: int
    n_occ_active: int
    n_virt: int
    backend_used: Literal["cpu", "metal"] | None = None
    eri_precision: Literal["fp64", "fp32"] | None = None
    folded_residual_norms: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "excitation_energies",
            _freeze_array(self.excitation_energies, "excitation_energies"),
        )
        object.__setattr__(
            self,
            "excitation_energies_ev",
            _freeze_array(self.excitation_energies_ev, "excitation_energies_ev"),
        )
        object.__setattr__(
            self, "wavelengths_nm", _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        )
        object.__setattr__(self, "amplitudes", _freeze_array(self.amplitudes, "amplitudes"))
        object.__setattr__(
            self, "singles_norm_sq", _freeze_array(self.singles_norm_sq, "singles_norm_sq")
        )
        object.__setattr__(
            self,
            "transition_dipoles",
            None
            if self.transition_dipoles is None
            else _freeze_array(self.transition_dipoles, "transition_dipoles"),
        )
        object.__setattr__(
            self,
            "oscillator_strengths",
            None
            if self.oscillator_strengths is None
            else _freeze_array(self.oscillator_strengths, "oscillator_strengths"),
        )
        object.__setattr__(self, "spin_state", _require_spin_state(self.spin_state))
        object.__setattr__(self, "converged", _require_bool(self.converged, "converged"))
        object.__setattr__(self, "iterations", _require_nonneg_int(self.iterations, "iterations"))
        object.__setattr__(
            self, "rhf_energy", _require_finite_real_scalar(self.rhf_energy, "rhf_energy")
        )
        object.__setattr__(
            self,
            "mp2_correlation_energy",
            _require_finite_real_scalar(self.mp2_correlation_energy, "mp2_correlation_energy"),
        )
        object.__setattr__(
            self, "ground_energy", _require_finite_real_scalar(self.ground_energy, "ground_energy")
        )
        object.__setattr__(
            self,
            "excited_total_energies",
            _freeze_array(self.excited_total_energies, "excited_total_energies"),
        )
        object.__setattr__(self, "n_frozen", _require_nonneg_int(self.n_frozen, "n_frozen"))
        object.__setattr__(
            self, "n_occ_active", _require_pos_int(self.n_occ_active, "n_occ_active")
        )
        object.__setattr__(self, "n_virt", _require_pos_int(self.n_virt, "n_virt"))
        object.__setattr__(
            self, "backend_used", _validate_optional_resolved_backend(self.backend_used)
        )
        object.__setattr__(
            self, "eri_precision", _validate_optional_eri_precision(self.eri_precision)
        )
        if self.folded_residual_norms is not None:
            residuals = _freeze_array(self.folded_residual_norms, "folded_residual_norms")
            if residuals.ndim != 1 or residuals.shape != self.excitation_energies.shape:
                raise ValueError("folded_residual_norms must have one entry per root")
            if np.any(residuals < 0):
                raise ValueError("folded_residual_norms must be nonnegative")
            object.__setattr__(self, "folded_residual_norms", residuals)

    def __eq__(self, other: object) -> bool:
        """Compare two `ADC2Result` instances by exact value equality."""

        if not isinstance(other, ADC2Result):
            return NotImplemented
        return (
            self.backend_used == other.backend_used
            and self.eri_precision == other.eri_precision
            and _opt_array_equal(self.folded_residual_norms, other.folded_residual_norms)
            and self.spin_state == other.spin_state
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.rhf_energy == other.rhf_energy
            and self.mp2_correlation_energy == other.mp2_correlation_energy
            and self.ground_energy == other.ground_energy
            and self.n_frozen == other.n_frozen
            and self.n_occ_active == other.n_occ_active
            and self.n_virt == other.n_virt
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.amplitudes, other.amplitudes)
            and np.array_equal(self.singles_norm_sq, other.singles_norm_sq)
            and np.array_equal(self.excited_total_energies, other.excited_total_energies)
            and _opt_array_equal(self.transition_dipoles, other.transition_dipoles)
            and _opt_array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


@dataclass(frozen=True)
class UCISResult:
    """Result container for open-shell spin-unrestricted RI-UCIS excited states.

    Attributes:
        excitation_energies: Vertical excitation energies in Hartree of shape
            ``(n_roots,)``. A negative value means that the state lies below the UHF
            reference.
        excitation_energies_ev: Vertical excitation energies in eV.
        wavelengths_nm: Transition wavelengths in nanometers.
        amplitudes_alpha: Alpha-spin singles amplitudes of shape
            ``(n_roots, n_alpha_active, n_virt_alpha)``.
        amplitudes_beta: Beta-spin singles amplitudes of shape
            ``(n_roots, n_beta_active, n_virt_beta)``. Together with
            ``amplitudes_alpha``, each root satisfies
            ``||X_alpha||_F^2 + ||X_beta||_F^2 == 1``.
        transition_dipoles: Electric transition dipole vectors of shape
            ``(n_roots, 3)`` in atomic units, or ``None``.
        oscillator_strengths: Length-gauge oscillator strengths of shape
            ``(n_roots,)``, or ``None``.
        delta_s_squared: Exact Maurice-Head-Gordon ``<S^2>_excited - <S^2>_UHF``
            spin-squared shifts of shape ``(n_roots,)``.
        excited_s_squared: Excited-state ``<S^2>`` expectation values of shape
            ``(n_roots,)``.
        reference_s_squared: Reference UHF ``<S^2>`` expectation value.
        converged: Whether the Davidson eigensolver converged for all roots.
        iterations: Number of Davidson iterations performed.
        ground_energy: Ground-state RI-UHF total energy in Hartree.
        excited_total_energies: Excited-state total energies in Hartree.
        n_frozen: Number of frozen core orbitals per spin channel.
        n_alpha_active: Number of active occupied alpha orbitals.
        n_beta_active: Number of active occupied beta orbitals.
        n_virt_alpha: Number of virtual alpha orbitals.
        n_virt_beta: Number of virtual beta orbitals.
    """

    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    wavelengths_nm: np.ndarray
    amplitudes_alpha: np.ndarray
    amplitudes_beta: np.ndarray
    transition_dipoles: np.ndarray | None
    oscillator_strengths: np.ndarray | None
    delta_s_squared: np.ndarray
    excited_s_squared: np.ndarray
    reference_s_squared: float
    converged: bool
    iterations: int
    ground_energy: float
    excited_total_energies: np.ndarray
    n_frozen: int
    n_alpha_active: int
    n_beta_active: int
    n_virt_alpha: int
    n_virt_beta: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "excitation_energies",
            _freeze_array(self.excitation_energies, "excitation_energies"),
        )
        object.__setattr__(
            self,
            "excitation_energies_ev",
            _freeze_array(self.excitation_energies_ev, "excitation_energies_ev"),
        )
        object.__setattr__(
            self, "wavelengths_nm", _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        )
        object.__setattr__(
            self, "amplitudes_alpha", _freeze_array(self.amplitudes_alpha, "amplitudes_alpha")
        )
        object.__setattr__(
            self, "amplitudes_beta", _freeze_array(self.amplitudes_beta, "amplitudes_beta")
        )
        object.__setattr__(
            self,
            "transition_dipoles",
            None
            if self.transition_dipoles is None
            else _freeze_array(self.transition_dipoles, "transition_dipoles"),
        )
        object.__setattr__(
            self,
            "oscillator_strengths",
            None
            if self.oscillator_strengths is None
            else _freeze_array(self.oscillator_strengths, "oscillator_strengths"),
        )
        object.__setattr__(
            self, "delta_s_squared", _freeze_array(self.delta_s_squared, "delta_s_squared")
        )
        object.__setattr__(
            self, "excited_s_squared", _freeze_array(self.excited_s_squared, "excited_s_squared")
        )
        object.__setattr__(
            self,
            "reference_s_squared",
            _require_finite_real_scalar(self.reference_s_squared, "reference_s_squared"),
        )
        object.__setattr__(self, "converged", _require_bool(self.converged, "converged"))
        object.__setattr__(self, "iterations", _require_nonneg_int(self.iterations, "iterations"))
        object.__setattr__(
            self, "ground_energy", _require_finite_real_scalar(self.ground_energy, "ground_energy")
        )
        object.__setattr__(
            self,
            "excited_total_energies",
            _freeze_array(self.excited_total_energies, "excited_total_energies"),
        )
        object.__setattr__(self, "n_frozen", _require_nonneg_int(self.n_frozen, "n_frozen"))
        object.__setattr__(
            self, "n_alpha_active", _require_nonneg_int(self.n_alpha_active, "n_alpha_active")
        )
        object.__setattr__(
            self, "n_beta_active", _require_nonneg_int(self.n_beta_active, "n_beta_active")
        )
        object.__setattr__(
            self, "n_virt_alpha", _require_nonneg_int(self.n_virt_alpha, "n_virt_alpha")
        )
        object.__setattr__(
            self, "n_virt_beta", _require_nonneg_int(self.n_virt_beta, "n_virt_beta")
        )

    @property
    def reference_stable_in_subspace(self) -> bool:
        """Return whether every solved root lies above the UHF reference.

        ``False`` means that a state of single excitations lies at or below the
        reference, within ``1e-6`` Hartree. ``True`` covers only the solved roots
        that conserve spin. Use `analyze_uhf_stability` for a full test.
        """

        return is_reference_stable(self.excitation_energies)

    def __eq__(self, other: object) -> bool:
        """Compare two `UCISResult` instances by exact value equality."""

        if not isinstance(other, UCISResult):
            return NotImplemented
        return (
            self.reference_s_squared == other.reference_s_squared
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.ground_energy == other.ground_energy
            and self.n_frozen == other.n_frozen
            and self.n_alpha_active == other.n_alpha_active
            and self.n_beta_active == other.n_beta_active
            and self.n_virt_alpha == other.n_virt_alpha
            and self.n_virt_beta == other.n_virt_beta
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.amplitudes_alpha, other.amplitudes_alpha)
            and np.array_equal(self.amplitudes_beta, other.amplitudes_beta)
            and np.array_equal(self.delta_s_squared, other.delta_s_squared)
            and np.array_equal(self.excited_s_squared, other.excited_s_squared)
            and np.array_equal(self.excited_total_energies, other.excited_total_energies)
            and _opt_array_equal(self.transition_dipoles, other.transition_dipoles)
            and _opt_array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


@dataclass(frozen=True)
class UADC2Result:
    """Result container for strict second-order open-shell RI-UADC(2) states.

    Attributes:
        excitation_energies: Strict UADC(2) vertical excitation energies in
            Hartree of shape ``(n_roots,)``.
        excitation_energies_ev: Vertical excitation energies in eV.
        wavelengths_nm: Transition wavelengths in nanometers.
        amplitudes_alpha: Alpha singles component of the full normalized UADC(2)
            eigenvector of shape ``(n_roots, n_alpha_active, n_virt_alpha)``.
        amplitudes_beta: Beta singles component of the full normalized UADC(2)
            eigenvector of shape ``(n_roots, n_beta_active, n_virt_beta)``.
        singles_norm_sq: Squared singles norm
            ``||X_alpha||_F^2 + ||X_beta||_F^2`` per root (with
            ``singles_norm_sq + ||X_2||^2 == 1``).
        transition_dipoles: First-order ISR electric transition dipole vectors
            of shape ``(n_roots, 3)`` in atomic units, or ``None``.
        oscillator_strengths: Length-gauge oscillator strengths of shape
            ``(n_roots,)``, or ``None``.
        delta_s_squared: Maurice-Head-Gordon ``<S^2>`` shift evaluated on the
            renormalized singles amplitudes of shape ``(n_roots,)``.
        excited_s_squared: Singles-projected excited-state ``<S^2>`` values of
            shape ``(n_roots,)``.
        reference_s_squared: Reference UHF ``<S^2>`` expectation value.
        converged: Whether all roots converged within tolerance.
        iterations: Total number of nonlinear Newton-Davidson macro-iterations.
        uhf_energy: Ground-state RI-UHF total energy in Hartree.
        ump2_correlation_energy: Ground-state RI-UMP2 correlation energy in
            Hartree.
        ground_energy: Ground-state RI-UMP2 total energy
            ``uhf_energy + ump2_correlation_energy`` in Hartree.
        excited_total_energies: Excited-state total energies
            ``ground_energy + excitation_energies`` in Hartree.
        n_frozen: Number of frozen core orbitals per spin channel.
        n_alpha_active: Number of active occupied alpha orbitals.
        n_beta_active: Number of active occupied beta orbitals.
        n_virt_alpha: Number of virtual alpha orbitals.
        n_virt_beta: Number of virtual beta orbitals.
    """

    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    wavelengths_nm: np.ndarray
    amplitudes_alpha: np.ndarray
    amplitudes_beta: np.ndarray
    singles_norm_sq: np.ndarray
    transition_dipoles: np.ndarray | None
    oscillator_strengths: np.ndarray | None
    delta_s_squared: np.ndarray
    excited_s_squared: np.ndarray
    reference_s_squared: float
    converged: bool
    iterations: int
    uhf_energy: float
    ump2_correlation_energy: float
    ground_energy: float
    excited_total_energies: np.ndarray
    n_frozen: int
    n_alpha_active: int
    n_beta_active: int
    n_virt_alpha: int
    n_virt_beta: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "excitation_energies",
            _freeze_array(self.excitation_energies, "excitation_energies"),
        )
        object.__setattr__(
            self,
            "excitation_energies_ev",
            _freeze_array(self.excitation_energies_ev, "excitation_energies_ev"),
        )
        object.__setattr__(
            self, "wavelengths_nm", _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        )
        object.__setattr__(
            self, "amplitudes_alpha", _freeze_array(self.amplitudes_alpha, "amplitudes_alpha")
        )
        object.__setattr__(
            self, "amplitudes_beta", _freeze_array(self.amplitudes_beta, "amplitudes_beta")
        )
        object.__setattr__(
            self, "singles_norm_sq", _freeze_array(self.singles_norm_sq, "singles_norm_sq")
        )
        object.__setattr__(
            self,
            "transition_dipoles",
            None
            if self.transition_dipoles is None
            else _freeze_array(self.transition_dipoles, "transition_dipoles"),
        )
        object.__setattr__(
            self,
            "oscillator_strengths",
            None
            if self.oscillator_strengths is None
            else _freeze_array(self.oscillator_strengths, "oscillator_strengths"),
        )
        object.__setattr__(
            self, "delta_s_squared", _freeze_array(self.delta_s_squared, "delta_s_squared")
        )
        object.__setattr__(
            self, "excited_s_squared", _freeze_array(self.excited_s_squared, "excited_s_squared")
        )
        object.__setattr__(
            self,
            "reference_s_squared",
            _require_finite_real_scalar(self.reference_s_squared, "reference_s_squared"),
        )
        object.__setattr__(self, "converged", _require_bool(self.converged, "converged"))
        object.__setattr__(self, "iterations", _require_nonneg_int(self.iterations, "iterations"))
        object.__setattr__(
            self, "uhf_energy", _require_finite_real_scalar(self.uhf_energy, "uhf_energy")
        )
        object.__setattr__(
            self,
            "ump2_correlation_energy",
            _require_finite_real_scalar(self.ump2_correlation_energy, "ump2_correlation_energy"),
        )
        object.__setattr__(
            self, "ground_energy", _require_finite_real_scalar(self.ground_energy, "ground_energy")
        )
        object.__setattr__(
            self,
            "excited_total_energies",
            _freeze_array(self.excited_total_energies, "excited_total_energies"),
        )
        object.__setattr__(self, "n_frozen", _require_nonneg_int(self.n_frozen, "n_frozen"))
        object.__setattr__(
            self, "n_alpha_active", _require_nonneg_int(self.n_alpha_active, "n_alpha_active")
        )
        object.__setattr__(
            self, "n_beta_active", _require_nonneg_int(self.n_beta_active, "n_beta_active")
        )
        object.__setattr__(
            self, "n_virt_alpha", _require_nonneg_int(self.n_virt_alpha, "n_virt_alpha")
        )
        object.__setattr__(
            self, "n_virt_beta", _require_nonneg_int(self.n_virt_beta, "n_virt_beta")
        )

    def __eq__(self, other: object) -> bool:
        """Compare two `UADC2Result` instances by exact value equality."""

        if not isinstance(other, UADC2Result):
            return NotImplemented
        return (
            self.reference_s_squared == other.reference_s_squared
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.uhf_energy == other.uhf_energy
            and self.ump2_correlation_energy == other.ump2_correlation_energy
            and self.ground_energy == other.ground_energy
            and self.n_frozen == other.n_frozen
            and self.n_alpha_active == other.n_alpha_active
            and self.n_beta_active == other.n_beta_active
            and self.n_virt_alpha == other.n_virt_alpha
            and self.n_virt_beta == other.n_virt_beta
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.amplitudes_alpha, other.amplitudes_alpha)
            and np.array_equal(self.amplitudes_beta, other.amplitudes_beta)
            and np.array_equal(self.singles_norm_sq, other.singles_norm_sq)
            and np.array_equal(self.delta_s_squared, other.delta_s_squared)
            and np.array_equal(self.excited_s_squared, other.excited_s_squared)
            and np.array_equal(self.excited_total_energies, other.excited_total_energies)
            and _opt_array_equal(self.transition_dipoles, other.transition_dipoles)
            and _opt_array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


def _transform_b_mo_block(
    b_tensor: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
    *,
    backend: Literal["cpu", "metal"] = "cpu",
) -> np.ndarray:
    """Transform AO RI factor ``(n_aux, n_ao, n_ao)`` to ``(n_aux, n_l, n_r)`` in chunks."""

    if backend == "metal":
        return transform_b_mo_block_metal(b_tensor, c_left, c_right)

    n_aux, n_ao, _ = b_tensor.shape
    n_l = c_left.shape[1]
    n_r = c_right.shape[1]
    out = np.empty((n_aux, n_l, n_r), dtype=np.float64)
    if n_l == 0 or n_r == 0:
        return out
    bytes_per_p = max(1, 8 * n_ao * max(n_l, n_r))
    p_blk = max(1, min(n_aux, _HALF_TRANSFORM_CAP_BYTES // bytes_per_p))
    c_left_t = np.ascontiguousarray(c_left.T, dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_blk = b_tensor[p0:p1]
        tmp = (b_blk.reshape(bp * n_ao, n_ao) @ c_right).reshape(bp, n_ao, n_r)
        # One DGEMM for each auxiliary row. An einsum here would run a scalar loop.
        np.matmul(c_left_t, tmp, out=out[p0:p1])
    return out


def _admit_excited_mo_blocks(
    b_tensor: np.ndarray,
    channels: tuple[tuple[int, int], ...],
    backend: Literal["cpu", "metal"],
) -> None:
    active = tuple((occ, virt) for occ, virt in channels if occ and virt)
    n_aux, n_ao, _ = b_tensor.shape
    width = max(max(channel) for channel in active)
    if backend == "metal":
        scratch = _metal_mo_transform_workspace_bytes(n_aux, n_ao, width)
    else:
        half_row_bytes = 8 * n_ao * width
        scratch = 2 * min(n_aux * half_row_bytes, max(half_row_bytes, _HALF_TRANSFORM_CAP_BYTES))
    _memory.admit_mo_blocks(
        active,
        exchange_aux=n_aux,
        transition_aux=n_aux,
        itemsize=4 if backend == "metal" else 8,
        extra_bytes=scratch,
    )


def _open_shell_spin_blocks(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    c_virt: np.ndarray,
    backend: Literal["cpu", "metal"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_occ, n_virt = c_occ.shape[1], c_virt.shape[1]
    if n_occ and n_virt:
        return (
            _transform_b_mo_block(b_tensor, c_occ, c_occ, backend=backend),
            _transform_b_mo_block(b_tensor, c_occ, c_virt, backend=backend),
            _transform_b_mo_block(b_tensor, c_virt, c_virt, backend=backend),
        )
    # Consumers skip exchange for a spin with no singles. The ov shape still
    # supplies the shared auxiliary dimension even when alpha is inactive.
    n_aux = b_tensor.shape[0]
    scalar = np.zeros((), dtype=np.float32 if backend == "metal" else np.float64)
    return (
        np.broadcast_to(scalar, (n_aux, n_occ, n_occ)),
        np.broadcast_to(scalar, (n_aux, n_occ, n_virt)),
        np.broadcast_to(scalar, (n_aux, n_virt, n_virt)),
    )


def _resolve_dipole_ao(
    n_ao: int,
    orb_basis: BasisSet | None,
    dipole_ao: np.ndarray | None,
) -> np.ndarray | None:
    if dipole_ao is not None:
        arr = _as_real_f64_contiguous(dipole_ao, "dipole_ao")
        if arr.shape != (3, n_ao, n_ao):
            msg = f"dipole_ao must have shape (3, {n_ao}, {n_ao}), got {arr.shape}"
            raise ValueError(msg)
        _check_chunked_finite_and_symmetric(arr, "dipole_ao")
        return np.ascontiguousarray(0.5 * arr + 0.5 * arr.transpose(0, 2, 1), dtype=np.float64)
    if orb_basis is not None:
        if orb_basis.n_ao != n_ao:
            msg = f"basis.n_ao ({orb_basis.n_ao}) does not match orbital count ({n_ao})"
            raise ValueError(msg)
        return compute_dipole_integrals(orb_basis)
    return None


def _resolve_closed_shell_inputs(
    rhf: RHFResult | MolecularSystem | None,
    integrals: RIIntegrals | str | BasisSet | None,
    *,
    system: MolecularSystem | None,
    basis: str | BasisSet | None,
    aux_basis: str | BasisSet | None,
    point_charges: Any | None,
    rhf_config: RHFConfig | None,
    spherical: bool | None,
    lindep: float,
    pair_screen_tol: float,
    schwarz_tol: float | None = None,
    eri_precision: Literal["fp64", "fp32"] | None = None,
    eri_backend: Literal["auto", "cpu", "metal"] | None = None,
) -> tuple[RHFResult, RIIntegrals, BasisSet | None]:
    if isinstance(rhf, MolecularSystem):
        if system is not None:
            msg = "pass MolecularSystem either positionally or via system=, not both"
            raise ValueError(msg)
        system = rhf
        rhf = None
        if integrals is not None:
            if basis is not None:
                msg = "pass orbital basis either positionally or via basis=, not both"
                raise ValueError(msg)
            if not isinstance(integrals, (str, BasisSet)):
                msg = (
                    "second argument must be a basis name or BasisSet when first "
                    f"argument is MolecularSystem, got {type(integrals).__name__}"
                )
                raise ValueError(msg)
            basis = integrals
            integrals = None

    if system is not None:
        if not isinstance(system, MolecularSystem):
            msg = f"system must be a MolecularSystem, got {type(system).__name__}"
            raise ValueError(msg)
        if rhf is not None or integrals is not None:
            msg = "system cannot be combined with precomputed rhf or integrals"
            raise ValueError(msg)
        if system.spin != 0 or system.n_electrons % 2 != 0:
            msg = (
                "closed-shell excited-state solvers require spin == 0 and an even "
                f"electron count, got spin={system.spin}, n_electrons={system.n_electrons}"
            )
            raise ValueError(msg)
        if basis is None:
            msg = "basis must be provided when calling excited-state solver with system"
            raise ValueError(msg)
        orb_basis = (
            load_basis(system, basis, spherical=spherical) if isinstance(basis, str) else basis
        )
        if isinstance(basis, BasisSet):
            if spherical is not None and basis.spherical != spherical:
                msg = f"spherical={spherical} conflicts with basis.spherical={basis.spherical}"
                raise ValueError(msg)
            _validate_basis_matches_system(system, basis, "basis")
        pc_field = _coerce_point_charge_field(point_charges)
        ints_emb = build_ri_integrals(
            system,
            orb_basis,
            aux_basis=aux_basis,
            point_charges=pc_field,
            lindep=lindep,
            pair_screen_tol=pair_screen_tol,
            schwarz_tol=1e-12 if schwarz_tol is None else schwarz_tol,
            eri_precision="fp64" if eri_precision is None else eri_precision,
            eri_backend="auto" if eri_backend is None else eri_backend,
        )
        cfg = (
            RHFConfig(max_iterations=150, energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
            if rhf_config is None
            else rhf_config
        )
        rhf_res = run_rhf(ints_emb, config=cfg)
        if not rhf_res.converged:
            msg = (
                f"RI-RHF failed to converge in {rhf_res.iterations} iterations "
                f"(max_diis_error={rhf_res.max_diis_error:.3e})"
            )
            raise ValueError(msg)
        return rhf_res, ints_emb, orb_basis

    if not isinstance(rhf, RHFResult):
        msg = f"rhf must be an RHFResult or MolecularSystem, got {type(rhf).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals, got {type(integrals).__name__}"
        raise ValueError(msg)
    if schwarz_tol is not None or eri_precision is not None or eri_backend is not None:
        msg = (
            "schwarz_tol, eri_precision, and eri_backend cannot be passed with "
            "prebuilt RIIntegrals, call with (system, basis) instead"
        )
        raise ValueError(msg)
    if point_charges is not None:
        msg = (
            "point_charges requires calling with (system, basis) so SCF includes the "
            "embedding potential consistently"
        )
        raise ValueError(msg)
    if basis is not None and not isinstance(basis, BasisSet):
        msg = (
            "basis must be a BasisSet when rhf and integrals are supplied, "
            f"got {type(basis).__name__}"
        )
        raise ValueError(msg)
    if not rhf.converged:
        msg = "closed-shell excited-state solver requires a converged RHFResult"
        raise ValueError(msg)
    if integrals.n_ao != rhf.mo_coefficients.shape[0]:
        msg = (
            f"integrals.n_ao ({integrals.n_ao}) does not match rhf AO count "
            f"({rhf.mo_coefficients.shape[0]})"
        )
        raise ValueError(msg)
    if integrals.n_electrons != 2 * rhf.n_occ:
        msg = (
            f"integrals.n_electrons ({integrals.n_electrons}) does not match "
            f"2 * rhf.n_occ ({2 * rhf.n_occ})"
        )
        raise ValueError(msg)
    validate_scf_integrals_pair(
        rhf,
        integrals,
        basis=basis,
        aux_basis=aux_basis if isinstance(aux_basis, BasisSet) else None,
        check_aux_basis=True,
        context="rhf",
    )
    return rhf, integrals, basis


def _resolve_open_shell_inputs(
    uhf: UHFResult | MolecularSystem | None,
    integrals: RIIntegrals | str | BasisSet | None,
    *,
    system: MolecularSystem | None,
    basis: str | BasisSet | None,
    aux_basis: str | BasisSet | None,
    point_charges: Any | None,
    uhf_config: UHFConfig | None,
    spherical: bool | None,
    lindep: float,
    pair_screen_tol: float,
    schwarz_tol: float | None = None,
    eri_precision: Literal["fp64", "fp32"] | None = None,
    eri_backend: Literal["auto", "cpu", "metal"] | None = None,
) -> tuple[UHFResult, RIIntegrals, BasisSet | None]:
    if isinstance(uhf, MolecularSystem):
        if system is not None:
            msg = "pass MolecularSystem either positionally or via system=, not both"
            raise ValueError(msg)
        system = uhf
        uhf = None
        if integrals is not None:
            if basis is not None:
                msg = "pass orbital basis either positionally or via basis=, not both"
                raise ValueError(msg)
            if not isinstance(integrals, (str, BasisSet)):
                msg = (
                    "second argument must be a basis name or BasisSet when first "
                    f"argument is MolecularSystem, got {type(integrals).__name__}"
                )
                raise ValueError(msg)
            basis = integrals
            integrals = None

    if system is not None:
        if not isinstance(system, MolecularSystem):
            msg = f"system must be a MolecularSystem, got {type(system).__name__}"
            raise ValueError(msg)
        if uhf is not None or integrals is not None:
            msg = "system cannot be combined with precomputed uhf or integrals"
            raise ValueError(msg)
        if basis is None:
            msg = "basis must be provided when calling open-shell excited-state solver with system"
            raise ValueError(msg)
        orb_basis = (
            load_basis(system, basis, spherical=spherical) if isinstance(basis, str) else basis
        )
        if isinstance(basis, BasisSet):
            if spherical is not None and basis.spherical != spherical:
                msg = f"spherical={spherical} conflicts with basis.spherical={basis.spherical}"
                raise ValueError(msg)
            _validate_basis_matches_system(system, basis, "basis")
        pc_field = _coerce_point_charge_field(point_charges)
        ints_emb = build_ri_integrals(
            system,
            orb_basis,
            aux_basis=aux_basis,
            point_charges=pc_field,
            lindep=lindep,
            pair_screen_tol=pair_screen_tol,
            schwarz_tol=1e-12 if schwarz_tol is None else schwarz_tol,
            eri_precision="fp64" if eri_precision is None else eri_precision,
            eri_backend="auto" if eri_backend is None else eri_backend,
        )
        cfg = (
            UHFConfig(max_iterations=150, energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
            if uhf_config is None
            else uhf_config
        )
        uhf_res = run_uhf(ints_emb, spin=system.spin, config=cfg)
        if not uhf_res.converged:
            msg = (
                f"RI-UHF failed to converge in {uhf_res.iterations} iterations "
                f"(max_diis_error={uhf_res.max_diis_error:.3e})"
            )
            raise ValueError(msg)
        return uhf_res, ints_emb, orb_basis

    if not isinstance(uhf, UHFResult):
        msg = f"uhf must be a UHFResult or MolecularSystem, got {type(uhf).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals, got {type(integrals).__name__}"
        raise ValueError(msg)
    if schwarz_tol is not None or eri_precision is not None or eri_backend is not None:
        msg = (
            "schwarz_tol, eri_precision, and eri_backend cannot be passed with "
            "prebuilt RIIntegrals, call with (system, basis) instead"
        )
        raise ValueError(msg)
    if point_charges is not None:
        msg = (
            "point_charges requires calling with (system, basis) so SCF includes the "
            "embedding potential consistently"
        )
        raise ValueError(msg)
    if basis is not None and not isinstance(basis, BasisSet):
        msg = (
            "basis must be a BasisSet when uhf and integrals are supplied, "
            f"got {type(basis).__name__}"
        )
        raise ValueError(msg)
    if not uhf.converged:
        msg = "open-shell excited-state solver requires a converged UHFResult"
        raise ValueError(msg)
    if integrals.n_ao != uhf.mo_coefficients_alpha.shape[0]:
        msg = (
            f"integrals.n_ao ({integrals.n_ao}) does not match uhf AO count "
            f"({uhf.mo_coefficients_alpha.shape[0]})"
        )
        raise ValueError(msg)
    if integrals.n_electrons != uhf.n_alpha + uhf.n_beta:
        msg = (
            f"integrals.n_electrons ({integrals.n_electrons}) does not match "
            f"uhf.n_alpha + uhf.n_beta ({uhf.n_alpha + uhf.n_beta})"
        )
        raise ValueError(msg)
    validate_scf_integrals_pair(
        uhf,
        integrals,
        basis=basis,
        aux_basis=aux_basis if isinstance(aux_basis, BasisSet) else None,
        check_aux_basis=True,
        context="uhf",
    )
    return uhf, integrals, basis


def _validate_closed_shell_active_space(
    rhf: RHFResult,
    n_frozen: int,
    *,
    require_positive_gap: bool = False,
) -> tuple[int, int]:
    n_occ = rhf.n_occ
    n_mo = rhf.n_mo
    if n_frozen < 0 or n_frozen >= n_occ:
        msg = f"n_frozen ({n_frozen}) must lie in [0, rhf.n_occ - 1 ({n_occ - 1})]"
        raise ValueError(msg)
    n_occ_act = n_occ - n_frozen
    n_virt = n_mo - n_occ
    if n_occ_act < 1 or n_virt < 1:
        msg = (
            f"closed-shell excited states require at least one active occupied and one "
            f"virtual orbital, got n_occ_active={n_occ_act}, n_virt={n_virt}"
        )
        raise ValueError(msg)
    if require_positive_gap:
        eps_act = rhf.orbital_energies[n_frozen:n_occ]
        eps_vir = rhf.orbital_energies[n_occ:n_mo]
        if float(np.min(eps_vir)) - float(np.max(eps_act)) <= _GAP_TOL:
            msg = "RI-CIS(D) and RI-ADC(2) require strictly positive virtual-occupied energy gaps"
            raise ValueError(msg)
    return n_occ_act, n_virt


def _closed_shell_cis_blocks(
    rhf: RHFResult,
    b_tensor: np.ndarray,
    n_frozen: int,
    *,
    backend: Literal["cpu", "metal"] = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_occ = rhf.n_occ
    n_mo = rhf.n_mo
    occ, virt = _validate_closed_shell_active_space(rhf, n_frozen)
    _admit_excited_mo_blocks(b_tensor, ((occ, virt),), backend)

    c_act = np.ascontiguousarray(rhf.mo_coefficients[:, n_frozen:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(rhf.mo_coefficients[:, n_occ:n_mo], dtype=np.float64)
    eps_act = np.ascontiguousarray(rhf.orbital_energies[n_frozen:n_occ], dtype=np.float64)
    eps_vir = np.ascontiguousarray(rhf.orbital_energies[n_occ:n_mo], dtype=np.float64)
    b_oo = _transform_b_mo_block(b_tensor, c_act, c_act, backend=backend)
    b_ov = _transform_b_mo_block(b_tensor, c_act, c_vir, backend=backend)
    b_vv = _transform_b_mo_block(b_tensor, c_vir, c_vir, backend=backend)
    return c_act, c_vir, eps_act, eps_vir, b_oo, b_ov, b_vv


def _cis_diag_closed_shell(
    eps_act: np.ndarray,
    eps_vir: np.ndarray,
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    *,
    is_singlet: bool,
) -> np.ndarray:
    diag = (eps_vir[None, :] - eps_act[:, None]).copy()
    if is_singlet:
        diag += 2.0 * np.einsum("pia,pia->ia", b_ov, b_ov)
    b_oo_d = np.diagonal(b_oo, axis1=1, axis2=2)  # (n_aux, n_occ_act)
    b_vv_d = np.diagonal(b_vv, axis1=1, axis2=2)  # (n_aux, n_virt)
    diag -= b_oo_d.T @ b_vv_d
    return np.ascontiguousarray(diag.ravel(), dtype=np.float64)


def _cis_matvec_closed_shell(
    vec: np.ndarray,
    eps_diff: np.ndarray,
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    *,
    is_singlet: bool,
) -> np.ndarray:
    n_occ_act, n_virt = eps_diff.shape
    x_mat = vec.reshape(n_occ_act, n_virt)
    sigma = eps_diff * x_mat
    if is_singlet:
        v_q = np.einsum("pia,ia->p", b_ov, x_mat)
        sigma += 2.0 * np.einsum("p,pia->ia", v_q, b_ov)
    # Exchange: -sum_Q B_oo[Q] @ X @ B_vv[Q]
    t_pib = np.matmul(b_oo, x_mat)  # (n_aux, n_occ_act, n_virt)
    sigma -= np.sum(np.matmul(t_pib, b_vv), axis=0)
    return np.ascontiguousarray(sigma.ravel(), dtype=np.float64)


def _cis_transition_dipoles_closed_shell(
    amplitudes: np.ndarray,
    energies_ha: np.ndarray,
    c_act: np.ndarray,
    c_vir: np.ndarray,
    dipole_ao: np.ndarray | None,
    *,
    is_singlet: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if dipole_ao is None:
        return None, None
    n_roots = amplitudes.shape[0]
    if not is_singlet:
        return np.zeros((n_roots, 3), dtype=np.float64), np.zeros((n_roots,), dtype=np.float64)
    r_ov = _transform_dipole_ao_ov(dipole_ao, c_act, c_vir)
    tdips = math.sqrt(2.0) * np.einsum("nia,xia->nx", amplitudes, r_ov)
    osc = (2.0 / 3.0) * energies_ha * np.sum(tdips * tdips, axis=1)
    return tdips, osc


def _solve_closed_shell_cis_from_blocks(
    eps_act: np.ndarray,
    eps_vir: np.ndarray,
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    *,
    n_roots: int,
    is_singlet: bool,
    tol: float,
    max_iter: int,
    backend: Literal["cpu", "metal"],
    cis_metal_op: ClosedShellCISMetalOperator | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    n_occ_act = int(eps_act.shape[0])
    n_virt = int(eps_vir.shape[0])
    if backend == "metal":
        metal_tol = max(tol, _METAL_FP32_DAVIDSON_TOL_FLOOR)
        if cis_metal_op is not None:
            diag = cis_metal_op.diag()
            evals, evecs, converged, iters = davidson_eigensolver(
                cis_metal_op.matvec,
                diag,
                n_roots,
                tol=metal_tol,
                max_iter=max_iter,
                antisymmetry_tol=_METAL_FP32_ANTISYMMETRY_TOL,
            )
        else:
            with ClosedShellCISMetalOperator(
                eps_act,
                eps_vir,
                b_oo,
                b_ov,
                b_vv,
                is_singlet=is_singlet,
            ) as cis_op:
                diag = cis_op.diag()
                evals, evecs, converged, iters = davidson_eigensolver(
                    cis_op.matvec,
                    diag,
                    n_roots,
                    tol=metal_tol,
                    max_iter=max_iter,
                    antisymmetry_tol=_METAL_FP32_ANTISYMMETRY_TOL,
                )
    else:
        eps_diff = eps_vir[None, :] - eps_act[:, None]
        diag = _cis_diag_closed_shell(eps_act, eps_vir, b_oo, b_ov, b_vv, is_singlet=is_singlet)

        def matvec(vec: np.ndarray) -> np.ndarray:
            return _cis_matvec_closed_shell(vec, eps_diff, b_oo, b_ov, b_vv, is_singlet=is_singlet)

        evals, evecs, converged, iters = davidson_eigensolver(
            matvec,
            diag,
            n_roots,
            tol=tol,
            max_iter=max_iter,
        )
    amplitudes = np.ascontiguousarray(
        evecs.T.reshape(n_roots, n_occ_act, n_virt), dtype=np.float64
    )
    return evals, amplitudes, converged, iters


def _require_supplied_cis_roots(
    amplitudes: np.ndarray,
    energies: np.ndarray,
    scf_blocks: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ],
    *,
    is_singlet: bool,
    is_fp32: bool,
) -> None:
    """Require supplied CIS roots to be eigenpairs for the current orbitals and integrals.

    Amplitudes refer to the signs and the order of the orbitals they were solved with. Another
    SCF run can return the same energy with other orbital signs, so the ground energy, the
    shapes and the orthonormality do not show the mismatch. The residual does.

    Every root is checked on its own. Degenerate roots are valid, and a rotation among them
    leaves their residuals unchanged.
    """

    _, _, eps_act, eps_vir, b_oo, b_ov, b_vv = scf_blocks
    n_roots = int(energies.shape[0])
    vecs = amplitudes.reshape(n_roots, -1)
    ortho_err = float(np.max(np.abs(vecs @ vecs.T - np.eye(n_roots))))
    if not ortho_err <= _AMPLITUDE_ORTHONORMALITY_TOL:
        msg = (
            f"cis_result.amplitudes must be orthonormal (max error {ortho_err:.3e}). Pass the "
            "result as returned by run_ri_cis, or omit cis_result"
        )
        raise ValueError(msg)

    # One exchange intermediate and its product with the virtual block.
    _admission.admit(additional_bytes=2 * b_ov.nbytes)
    eps_diff = eps_vir[None, :] - eps_act[:, None]
    tol = _SUPPLIED_ROOT_RESIDUAL_RANGE[is_fp32][0]
    for root, omega in enumerate(energies):
        # Metal returns FP32 blocks. A float64 vector would copy all of them to float64.
        sigma = _cis_matvec_closed_shell(
            vecs[root].astype(b_vv.dtype, copy=False),
            eps_diff,
            b_oo,
            b_ov,
            b_vv,
            is_singlet=is_singlet,
        )
        residual = float(np.linalg.norm(sigma - float(omega) * vecs[root]))
        if not residual <= tol:
            msg = (
                f"cis_result root {root + 1} is not an eigenpair for the supplied RHF orbitals "
                f"and integrals (residual {residual:.3e} Ha > {tol:.1e} Ha). Its orbitals can "
                "have other signs or another order. Omit cis_result, or solve run_ri_cis again "
                "with this RHF result, these integrals and a tight tol"
            )
            raise ValueError(msg)


def run_ri_cis(
    rhf: RHFResult | MolecularSystem | None = None,
    integrals: RIIntegrals | str | BasisSet | None = None,
    *,
    system: MolecularSystem | None = None,
    n_roots: int = 5,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_frozen: int = 0,
    basis: str | BasisSet | None = None,
    dipole_ao: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    point_charges: Any | None = None,
    rhf_config: RHFConfig | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: Literal["fp64", "fp32"] | None = None,
    eri_backend: Literal["auto", "cpu", "metal"] | None = None,
    tol: float = 1e-8,
    max_iter: int = 200,
    backend: ExcitedBackend = "auto",
    allow_unstable_reference: bool = False,
) -> CISResult:
    """Compute closed-shell RI-CIS singlet or triplet excited states.

    Supports both low-level ``run_ri_cis(rhf, integrals, ...)`` calls and
    high-level ``run_ri_cis(system, basis, point_charges=...)`` calls. Uses a
    matrix-free RI block-preconditioned Davidson solver on ``B_oo``, ``B_ov``,
    and ``B_vv``.

    Args:
        rhf: Converged `RHFResult`, or a `MolecularSystem` for autonomous builds.
        integrals: Matching `RIIntegrals`, or orbital basis name / `BasisSet`
            when ``rhf`` is a `MolecularSystem`.
        system: Optional `MolecularSystem` keyword alternative for autonomous
            builds.
        n_roots: Number of lowest excited states to compute. Defaults to ``5``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        n_frozen: Number of lowest occupied orbitals to freeze. Defaults to ``0``.
        basis: Optional orbital `BasisSet` (or basis name with ``system``) used
            to evaluate exact electric dipole integrals and oscillator strengths.
        dipole_ao: Optional precomputed AO electric dipole tensor of shape
            ``(3, n_ao, n_ao)`` overriding ``basis``.
        aux_basis: Optional SCF auxiliary basis for autonomous builds.
        point_charges: Optional duck-typed MM point-charge field (with
            ``.coords_bohr``, ``.charges``, and optional ``.include_nuc_mm``) for
            autonomous QM/MM builds.
        rhf_config: Optional `RHFConfig` for autonomous builds.
        spherical: Optional spherical/Cartesian override for autonomous builds.
        lindep: Auxiliary metric cutoff for autonomous builds.
        pair_screen_tol: Three-center pair screening tolerance for autonomous
            builds.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            forwarded to `build_ri_integrals` for autonomous builds (defaults
            to ``1e-12`` and is forbidden with prebuilt `RIIntegrals`).
        eri_precision: Optional three-center ERI evaluation precision for
            autonomous builds, ``"fp64"`` or ``"fp32"`` (defaults to ``"fp64"``
            and is forbidden with prebuilt `RIIntegrals`).
        eri_backend: Optional execution backend for three-center ERIs and
            point-charge embedding integrals during autonomous builds,
            ``"auto"``, ``"cpu"``, or ``"metal"`` (defaults to ``"auto"`` and
            is forbidden with prebuilt `RIIntegrals`). When
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.
        tol: Davidson Euclidean residual tolerance. Defaults to ``1e-8``. On the
            Metal FP32 path, effective Davidson tolerance is floored at ``1e-6``.
        max_iter: Maximum Davidson iterations. Defaults to ``200``.
        backend: Execution backend for RI contractions, one of ``"auto"``,
            ``"cpu"``, or ``"metal"``. Defaults to ``"auto"``, which stays on
            float64 CPU when ``tol < 1e-8`` or problem size is small.
        allow_unstable_reference: Whether to return roots that lie at or below the
            RHF reference instead of raising. The result then reports
            ``reference_stable_in_subspace=False``. Defaults to ``False``.

    Returns:
        Frozen `CISResult` containing excitation energies, wavelengths,
        normalized amplitudes, and optional transition dipoles and oscillator
        strengths.

    Raises:
        ValueError: If inputs, orbital counts, ``spin_state``, ``n_roots``,
            ``n_frozen``, ``schwarz_tol``, ``eri_precision``, ``eri_backend``,
            or ``backend`` are invalid.
            A lowest root at or below ``1e-6`` Hartree also raises unless
            ``allow_unstable_reference`` is ``True``.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    spin_norm = _require_spin_state(spin_state)
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    n_req = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    allow_unstable = _require_bool(allow_unstable_reference, "allow_unstable_reference")
    backend_req = validate_excited_backend(backend)
    schwarz_val = _validate_optional_schwarz_tol(schwarz_tol)
    eri_prec = _validate_optional_eri_precision(eri_precision)
    eri_bknd = _validate_optional_eri_backend(eri_backend)

    rhf_res, ri_ints, orb_basis = _resolve_closed_shell_inputs(
        rhf,
        integrals,
        system=system,
        basis=basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        rhf_config=rhf_config,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_val,
        eri_precision=eri_prec,
        eri_backend=eri_bknd,
    )
    n_occ_act, n_virt = _validate_closed_shell_active_space(rhf_res, n_frz)
    n_dim = n_occ_act * n_virt
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds CIS dimension n_occ_active * n_virt ({n_dim})"
        raise ValueError(msg)

    resolved_backend = resolve_excited_backend(
        backend_req,
        n_dim=n_dim,
        n_aux=int(ri_ints.b_tensor.shape[0]),
        tol=tol_val,
    )
    c_act, c_vir, eps_act, eps_vir, b_oo, b_ov, b_vv = _closed_shell_cis_blocks(
        rhf_res,
        ri_ints.b_tensor,
        n_frz,
        backend=resolved_backend,
    )

    is_singlet = spin_norm == "singlet"
    evals, amplitudes, converged, iters = _solve_closed_shell_cis_from_blocks(
        eps_act,
        eps_vir,
        b_oo,
        b_ov,
        b_vv,
        n_roots=n_req,
        is_singlet=is_singlet,
        tol=tol_val,
        max_iter=max_it,
        backend=resolved_backend,
    )
    if not allow_unstable:
        require_stable_reference(evals, "RI-CIS", "RHF")
    e_ev, wl_nm = _energies_to_ev_and_nm(evals)
    dip_ao = _resolve_dipole_ao(rhf_res.mo_coefficients.shape[0], orb_basis, dipole_ao)
    tdips, osc = _cis_transition_dipoles_closed_shell(
        amplitudes, evals, c_act, c_vir, dip_ao, is_singlet=is_singlet
    )
    e0 = float(rhf_res.total_energy)

    return CISResult(
        excitation_energies=evals,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes=amplitudes,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        spin_state=spin_norm,
        converged=converged,
        iterations=iters,
        ground_energy=e0,
        excited_total_energies=e0 + evals,
        n_frozen=n_frz,
        n_occ_active=n_occ_act,
        n_virt=n_virt,
        backend_used=resolved_backend,
        eri_precision=ri_ints.eri_precision,
    )


def _adc2_cpu_workspace_bytes(
    occ: int, virt: int, aux: int, *, scf_aux: int, dense: bool, singlet: bool
) -> int:
    """Peak FP64 storage after the MO factors have been built."""
    ov = occ * virt
    factor = aux * ov
    # Keep one reordered B throughout. Small matrices include self-energies,
    # energy sums, singles and the three Cartesian dipole components.
    retained = factor + 5 * (occ**2 + virt**2) + 8 * ov
    if dense:
        # Keep g and t2, plus their spin-adapted forms for a singlet. The
        # folded action needs two couplings, an inverse and three products.
        retained += (4 if singlet else 2) * ov**2
        scratch = factor + 6 * ov**2
    else:
        # ISR transition moments use a dressed factor and occupied slices.
        # Pair folding holds two factors and only virtual-by-virtual tiles.
        scratch = max(factor + 8 * occ * virt**2, 2 * factor + 10 * virt**2)
    # The final projection holds the dressed response, both matrix
    # products and their difference, after the doubles scratch is released.
    # The CIS exchange action needs two (SCF aux, occ, virt) matrices.
    # The SCF fit can be larger than the separate correlation fit.
    return 8 * (retained + max(scratch, 4 * factor, 2 * scf_aux * ov))


class _ClosedShellADC2Context:
    """Reusable RI intermediates for closed-shell CIS(D) and strict RI-ADC(2)."""

    def __init__(
        self,
        rhf: RHFResult,
        integrals: RIIntegrals,
        *,
        n_frozen: int,
        spin_state: Literal["singlet", "triplet"],
        backend: Literal["cpu", "metal"] = "cpu",
        need_cis_op: bool = True,
        precomputed_scf_blocks: tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ]
        | None = None,
    ) -> None:
        self.spin_state = spin_state
        self.is_singlet = spin_state == "singlet"
        self.spin_sign = 1.0 if self.is_singlet else -1.0
        self.n_frozen = n_frozen
        self.backend = backend

        _validate_closed_shell_active_space(rhf, n_frozen, require_positive_gap=True)
        if precomputed_scf_blocks is None:
            c_act, c_vir, eps_act, eps_vir, b_oo_scf, b_ov_scf, b_vv_scf = _closed_shell_cis_blocks(
                rhf,
                integrals.b_tensor,
                n_frozen,
                backend=backend,
            )
        else:
            c_act, c_vir, eps_act, eps_vir, b_oo_scf, b_ov_scf, b_vv_scf = precomputed_scf_blocks

        self.c_act = c_act
        self.c_vir = c_vir
        self.eps_act = eps_act
        self.eps_vir = eps_vir
        self.n_occ_act = c_act.shape[1]
        self.n_virt = c_vir.shape[1]
        self.n_dim = self.n_occ_act * self.n_virt
        self.eps_diff = eps_vir[None, :] - eps_act[:, None]
        self.b_oo_scf = b_oo_scf
        self.b_ov_scf = b_ov_scf
        self.b_vv_scf = b_vv_scf

        if integrals.b_tensor_mp2 is not None:
            _admit_excited_mo_blocks(
                integrals.b_tensor_mp2, ((self.n_occ_act, self.n_virt),), backend
            )
            self.b_oo = _transform_b_mo_block(
                integrals.b_tensor_mp2, c_act, c_act, backend=backend
            )
            self.b_ov = _transform_b_mo_block(
                integrals.b_tensor_mp2, c_act, c_vir, backend=backend
            )
            self.b_vv = _transform_b_mo_block(
                integrals.b_tensor_mp2, c_vir, c_vir, backend=backend
            )
        else:
            self.b_oo = b_oo_scf
            self.b_ov = b_ov_scf
            self.b_vv = b_vv_scf

        self.n_aux = self.b_ov.shape[0]

        # Minimum doubles pole energy D2_min. For closed-shell triplets, the
        # diagonal (i == j and a == b) doubles coupling u_ab vanishes
        # identically, so the lowest active pole requires i != j or a != b.
        eo_s = np.sort(eps_act)
        ev_s = np.sort(eps_vir)
        if self.is_singlet:
            self.d2_min = 2.0 * (float(ev_s[0]) - float(eo_s[-1]))
        else:
            d2_candidates: list[float] = []
            if self.n_occ_act >= 2:
                d2_candidates.append(float(2.0 * ev_s[0] - eo_s[-1] - eo_s[-2]))
            if self.n_virt >= 2:
                d2_candidates.append(float(ev_s[0] + ev_s[1] - 2.0 * eo_s[-1]))
            self.d2_min = min(d2_candidates) if d2_candidates else 1e6

        self.sigma_oo = np.zeros((self.n_occ_act, self.n_occ_act), dtype=np.float64)
        self.sigma_vv = np.zeros((self.n_virt, self.n_virt), dtype=np.float64)
        self.e_mp2_corr = 0.0
        self.g_4d: np.ndarray | None = None
        self.t2_4d: np.ndarray | None = None
        self.g_tilde_4d: np.ndarray | None = None
        self.t2_tilde_4d: np.ndarray | None = None
        self._cis_metal: ClosedShellCISMetalOperator | None = None
        self._adc2_metal: ClosedShellADC2MetalOps | None = None

        if backend == "metal":
            self._dense_4index = False
            self.b_ov_2d = np.empty((0, 0), dtype=np.float64)
            self.b_ov_iap = np.empty((0, 0, 0), dtype=np.float64)
            if need_cis_op:
                self._cis_metal = ClosedShellCISMetalOperator(
                    eps_act,
                    eps_vir,
                    b_oo_scf,
                    b_ov_scf,
                    b_vv_scf,
                    is_singlet=self.is_singlet,
                )
            share_oovv = self._cis_metal is not None and integrals.b_tensor_mp2 is None
            self._adc2_metal = ClosedShellADC2MetalOps(
                c_act,
                c_vir,
                eps_act,
                eps_vir,
                self.b_oo,
                self.b_ov,
                self.b_vv,
                is_singlet=self.is_singlet,
                b_oo_gpu=self._cis_metal._b_oo_gpu if share_oovv and self._cis_metal else None,
                b_vv_gpu=self._cis_metal._b_vv_gpu if share_oovv and self._cis_metal else None,
                cis_workspace_bytes=self._cis_metal._workspace_bytes if self._cis_metal else 0,
            )
            (
                self.e_mp2_corr,
                self.sigma_oo,
                self.sigma_vv,
            ) = self._adc2_metal.precompute_mp2_and_self_energies()
            return

        # Stream by occupied index above the existing four-index cache cap.
        n4_bytes = 8 * self.n_dim**2
        self._dense_4index = n4_bytes <= _DENSE_4INDEX_CAP_BYTES
        _admission.admit(
            additional_bytes=_adc2_cpu_workspace_bytes(
                self.n_occ_act, self.n_virt, self.n_aux,
                scf_aux=self.b_ov_scf.shape[0] if need_cis_op else 0,
                dense=self._dense_4index, singlet=self.is_singlet,
            )
        )
        self.b_ov_2d = np.ascontiguousarray(
            self.b_ov.transpose(1, 2, 0).reshape(self.n_dim, self.n_aux),
            dtype=np.float64,
        )
        self.b_ov_iap = self.b_ov_2d.reshape(self.n_occ_act, self.n_virt, self.n_aux)

        self._precompute_mp2_and_self_energies()

    def close(self) -> None:
        if self._adc2_metal is not None:
            self._adc2_metal.close()
        if self._cis_metal is not None:
            self._cis_metal.close()

    def __enter__(self) -> _ClosedShellADC2Context:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _precompute_mp2_and_self_energies(self) -> None:
        no = self.n_occ_act
        nv = self.n_virt
        eo = self.eps_act
        ev = self.eps_vir
        eps_vv = ev[:, None] + ev[None, :]

        if self._dense_4index:
            g_flat = self.b_ov_2d @ self.b_ov_2d.T
            g_4d = np.ascontiguousarray(
                g_flat.reshape(no, nv, no, nv).transpose(0, 2, 1, 3),
                dtype=np.float64,
            )
            del g_flat
            d_mp2 = eo[:, None, None, None] + eo[None, :, None, None] - eps_vv[None, None, :, :]
            t2_4d = g_4d / d_mp2
            del d_mp2
            t2_tilde = 2.0 * t2_4d - t2_4d.transpose(0, 1, 3, 2)
            self.e_mp2_corr = float(np.sum(g_4d * t2_tilde))
            s_oo = -0.5 * np.einsum("ikcd,jkcd->ij", t2_tilde, g_4d)
            self.sigma_oo = s_oo + s_oo.T
            s_vv = -0.5 * np.einsum("klac,klbc->ab", t2_tilde, g_4d)
            self.sigma_vv = s_vv + s_vv.T
            self.g_4d = g_4d
            self.t2_4d = t2_4d
            if self.is_singlet:
                self.g_tilde_4d = 2.0 * g_4d - g_4d.transpose(0, 1, 3, 2)
                self.t2_tilde_4d = t2_tilde
            return

        # Streaming O(no * nv^2) memory path for larger orbital spaces.
        s_oo = np.zeros((no, no), dtype=np.float64)
        s_vv = np.zeros((nv, nv), dtype=np.float64)
        e_mp2 = 0.0
        for i in range(no):
            g_i = (self.b_ov_iap[i] @ self.b_ov_2d.T).reshape(nv, no, nv).transpose(1, 0, 2)
            d_i = eo[i] + eo[:, None, None] - eps_vv[None, :, :]
            t_i = g_i / d_i
            tt_i = 2.0 * t_i - t_i.transpose(0, 2, 1)
            e_mp2 += float(np.sum(g_i * tt_i))
            # s_oo[j, k] -= 0.5 * sum_{c,d} tt[j, i, c, d] * g[k, i, c, d]
            tt_2d = tt_i.reshape(no, nv * nv)
            g_2d = g_i.reshape(no, nv * nv)
            s_oo -= 0.5 * (tt_2d @ g_2d.T)
            # s_vv[a, b] -= 0.5 * sum_{j, c} tt[i, j, a, c] * g[i, j, b, c]
            tt_v = tt_i.transpose(1, 0, 2).reshape(nv, no * nv)
            g_v = g_i.transpose(1, 0, 2).reshape(nv, no * nv)
            s_vv -= 0.5 * (tt_v @ g_v.T)
            del g_i, d_i, t_i, tt_i, tt_2d, g_2d, tt_v, g_v
        self.e_mp2_corr = e_mp2
        self.sigma_oo = s_oo + s_oo.T
        self.sigma_vv = s_vv + s_vv.T

    def apply_m11_2(self, x_mat: np.ndarray) -> np.ndarray:
        """Apply the second-order ADC(2) singles block ``M_11^{(2)}`` to ``x_mat``."""

        if self._adc2_metal is not None:
            return self._adc2_metal.apply_m11_2(x_mat)

        no = self.n_occ_act
        nv = self.n_virt
        sig = self.sigma_oo @ x_mat + x_mat @ self.sigma_vv

        if self._dense_4index:
            assert self.g_4d is not None and self.t2_4d is not None
            if self.is_singlet:
                assert self.g_tilde_4d is not None and self.t2_tilde_4d is not None
                y1 = np.einsum("jkbc,jb->kc", self.g_tilde_4d, x_mat)
                y2 = np.einsum("jkbc,jb->kc", self.t2_tilde_4d, x_mat)
                sig += 0.5 * (
                    np.einsum("ikac,kc->ia", self.t2_tilde_4d, y1)
                    + np.einsum("ikac,kc->ia", self.g_tilde_4d, y2)
                )
            else:
                y1 = np.einsum("jkcb,jb->kc", self.g_4d, x_mat)
                y2 = np.einsum("jkcb,jb->kc", self.t2_4d, x_mat)
                sig += 0.5 * (
                    np.einsum("ikca,kc->ia", self.t2_4d, y1)
                    + np.einsum("ikca,kc->ia", self.g_4d, y2)
                )
            return sig

        eo = self.eps_act
        ev = self.eps_vir
        eps_vv = ev[:, None] + ev[None, :]
        y1 = np.zeros((no, nv), dtype=np.float64)
        y2 = np.zeros((no, nv), dtype=np.float64)
        for k in range(no):
            # g_k[j, b, c] = (j b | k c)
            g_k = (self.b_ov_2d @ self.b_ov_iap[k].T).reshape(no, nv, nv)
            d_k = eo[:, None, None] + eo[k] - eps_vv[None, :, :]
            t_k = g_k / d_k
            if self.is_singlet:
                g_tk = 2.0 * g_k - g_k.transpose(0, 2, 1)
                t_tk = 2.0 * t_k - t_k.transpose(0, 2, 1)
                y1[k] = np.einsum("jbc,jb->c", g_tk, x_mat)
                y2[k] = np.einsum("jbc,jb->c", t_tk, x_mat)
                del g_tk, t_tk
            else:
                y1[k] = np.einsum("jcb,jb->c", g_k, x_mat)
                y2[k] = np.einsum("jcb,jb->c", t_k, x_mat)
            del g_k, d_k, t_k
        for i in range(no):
            # g_i[k, a, c] = (i a | k c)
            g_i = (self.b_ov_iap[i] @ self.b_ov_2d.T).reshape(nv, no, nv).transpose(1, 0, 2)
            d_i = eo[i] + eo[:, None, None] - eps_vv[None, :, :]
            t_i = g_i / d_i
            if self.is_singlet:
                g_ti = 2.0 * g_i - g_i.transpose(0, 2, 1)
                t_ti = 2.0 * t_i - t_i.transpose(0, 2, 1)
                sig[i] += 0.5 * (
                    np.einsum("kac,kc->a", t_ti, y1) + np.einsum("kac,kc->a", g_ti, y2)
                )
                del g_ti, t_ti
            else:
                sig[i] += 0.5 * (np.einsum("kca,kc->a", t_i, y1) + np.einsum("kca,kc->a", g_i, y2))
            del g_i, d_i, t_i
        return sig

    def apply_folded_doubles(
        self,
        x_mat: np.ndarray,
        omega: float,
        *,
        return_sigma: bool = True,
    ) -> tuple[np.ndarray | None, float, float]:
        """Compute folded doubles action, energy contribution, and ``||X_2||^2``."""

        if self._adc2_metal is not None:
            return self._adc2_metal.apply_folded_doubles(
                x_mat,
                omega,
                return_sigma=return_sigma,
            )

        no = self.n_occ_act
        nv = self.n_virt
        n_aux = self.n_aux
        eo = self.eps_act
        ev = self.eps_vir
        eps_vv = ev[:, None] + ev[None, :]
        s_sign = self.spin_sign

        # Dressed RI factor: B_tilde[Q, i, a] = (X @ B_vv[Q] - B_oo[Q] @ X)[i, a]
        b_tilde = np.matmul(x_mat, self.b_vv) - np.matmul(self.b_oo, x_mat)  # (n_aux, no, nv)
        bt_iap = np.ascontiguousarray(b_tilde.transpose(1, 2, 0), dtype=np.float64)
        del b_tilde

        if self._dense_4index:
            bt_2d = bt_iap.reshape(self.n_dim, n_aux)
            w = (bt_2d @ self.b_ov_2d.T).reshape(no, nv, no, nv).transpose(0, 2, 1, 3)
            del bt_2d, bt_iap
            u_aa = w - w.transpose(0, 1, 3, 2) - w.transpose(1, 0, 2, 3) + w.transpose(1, 0, 3, 2)
            u_ab = w + s_sign * w.transpose(1, 0, 3, 2)
            del w
            denom = (
                eps_vv[None, None, :, :] - eo[:, None, None, None] - eo[None, :, None, None] - omega
            )
            inv_d = _safe_inv_denom(denom)
            del denom
            e_fold = -float(np.sum((0.25 * (u_aa * u_aa) + 0.5 * (u_ab * u_ab)) * inv_d))
            x2_n2 = float(np.sum((0.25 * (u_aa * u_aa) + 0.5 * (u_ab * u_ab)) * (inv_d * inv_d)))
            if not return_sigma:
                return None, e_fold, x2_n2
            z_4d = -(u_aa + u_ab) * inv_d
            del u_aa, u_ab, inv_d
            v_iap = z_4d.transpose(0, 2, 1, 3).reshape(self.n_dim, self.n_dim) @ self.b_ov_2d
            del z_4d
            v_qia = v_iap.reshape(no, nv, n_aux).transpose(2, 0, 1)
            sig = np.sum(np.matmul(v_qia, self.b_vv) - np.matmul(self.b_oo, v_qia), axis=0)
            return sig, e_fold, x2_n2

        # Pair-tiled streaming path (no 4D allocation).
        e_fold = 0.0
        x2_n2 = 0.0
        v_iap = np.zeros((no, nv, n_aux), dtype=np.float64) if return_sigma else None
        for i in range(no):
            bt_i = bt_iap[i]
            bo_i = self.b_ov_iap[i]
            for j in range(i, no):
                w_ij = bt_i @ self.b_ov_iap[j].T  # (nv, nv)
                w_ji = w_ij if i == j else (bt_iap[j] @ bo_i.T)
                u_aa_ij = w_ij - w_ij.T - w_ji + w_ji.T
                u_ab_ij = w_ij + s_sign * w_ji.T
                del w_ij, w_ji
                d_ij = eps_vv - (eo[i] + eo[j] + omega)
                inv_d = _safe_inv_denom(d_ij)
                weight = 1.0 if i == j else 2.0
                e_fold -= weight * float(
                    np.sum((0.25 * (u_aa_ij * u_aa_ij) + 0.5 * (u_ab_ij * u_ab_ij)) * inv_d)
                )
                x2_n2 += weight * float(
                    np.sum(
                        (0.25 * (u_aa_ij * u_aa_ij) + 0.5 * (u_ab_ij * u_ab_ij)) * (inv_d * inv_d)
                    )
                )
                if v_iap is not None:
                    z_ij = -(u_aa_ij + u_ab_ij) * inv_d
                    v_iap[i] += z_ij @ self.b_ov_iap[j]
                    if i != j:
                        u_aa_ji = -u_aa_ij
                        u_ab_ji = s_sign * u_ab_ij.T
                        z_ji = -(u_aa_ji + u_ab_ji) * inv_d
                        v_iap[j] += z_ji @ bo_i
                        del u_aa_ji, u_ab_ji, z_ji
                    del z_ij
                del u_aa_ij, u_ab_ij, d_ij, inv_d

        if v_iap is None:
            return None, e_fold, x2_n2
        del bt_iap, bt_i
        v_qia = v_iap.transpose(2, 0, 1)
        sig = np.sum(np.matmul(v_qia, self.b_vv) - np.matmul(self.b_oo, v_qia), axis=0)
        return sig, e_fold, x2_n2

    def _singles_sigma(self, vec: np.ndarray) -> np.ndarray:
        """Apply the CIS and second-order singles blocks in the same spin space."""
        x_mat = vec.reshape(self.n_occ_act, self.n_virt)
        if self._adc2_metal is not None:
            if self._cis_metal is None:
                self._cis_metal = ClosedShellCISMetalOperator(
                    self.eps_act,
                    self.eps_vir,
                    self.b_oo_scf,
                    self.b_ov_scf,
                    self.b_vv_scf,
                    is_singlet=self.is_singlet,
                )
            sig_cis = self._cis_metal.matvec(vec).reshape(self.n_occ_act, self.n_virt)
        else:
            sig_cis = _cis_matvec_closed_shell(
                vec,
                self.eps_diff,
                self.b_oo_scf,
                self.b_ov_scf,
                self.b_vv_scf,
                is_singlet=self.is_singlet,
            ).reshape(self.n_occ_act, self.n_virt)
        return sig_cis + self.apply_m11_2(x_mat)

    def _metal_davidson_sigma(self, vec: np.ndarray, omega: float) -> np.ndarray:
        """Apply the Metal operator without the unused energy and doubles norm."""
        assert self._adc2_metal is not None
        sigma = self._singles_sigma(vec)
        sig_fold, _, _ = self._adc2_metal._folded_action(
            vec.reshape(self.n_occ_act, self.n_virt), omega, return_sigma=True, reduce_scalars=False
        )
        assert sig_fold is not None
        return np.ascontiguousarray((sigma + sig_fold).ravel(), dtype=np.float64)

    def m_eff_matvec(self, vec: np.ndarray, omega: float) -> tuple[np.ndarray, float]:
        """Apply ``M_eff(omega)`` to ``vec`` and return ``(sigma, ||X_2||^2)``."""
        sigma = self._singles_sigma(vec)
        sig_fold, _, x2_n2 = self.apply_folded_doubles(
            vec.reshape(self.n_occ_act, self.n_virt), omega, return_sigma=True
        )
        assert sig_fold is not None
        return np.ascontiguousarray((sigma + sig_fold).ravel(), dtype=np.float64), x2_n2

    def diag_estimate(self) -> np.ndarray:
        diag = _cis_diag_closed_shell(
            self.eps_act,
            self.eps_vir,
            self.b_oo_scf,
            self.b_ov_scf,
            self.b_vv_scf,
            is_singlet=self.is_singlet,
        ).reshape(self.n_occ_act, self.n_virt)
        diag = diag + np.diag(self.sigma_oo)[:, None] + np.diag(self.sigma_vv)[None, :]
        return np.ascontiguousarray(diag.ravel(), dtype=np.float64)

    def isr1_transition_dipole(
        self,
        x1_norm: np.ndarray,
        omega: float,
        dipole_ao: np.ndarray,
        *,
        dipole_mo: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute first-order ISR transition dipole for a normalized ADC(2) singlet root."""

        if self._adc2_metal is not None:
            return self._adc2_metal.isr1_transition_dipole(
                x1_norm, omega, dipole_ao, dipole_mo=dipole_mo
            )

        if not self.is_singlet:
            return np.zeros(3, dtype=np.float64)
        no = self.n_occ_act
        nv = self.n_virt
        n_aux = self.n_aux
        eo = self.eps_act
        ev = self.eps_vir
        eps_vv = ev[:, None] + ev[None, :]
        c_act, c_vir = self.c_act, self.c_vir

        if dipole_mo is None:
            r_oo, r_ov, r_vv = _transform_dipole_ao_blocks(dipole_ao, c_act, c_vir)
        else:
            r_oo, r_ov, r_vv = dipole_mo

        # 0th-order singles term.
        tdip = math.sqrt(2.0) * np.einsum("ia,xia->x", x1_norm, r_ov)

        # 1st-order ground-state t2 de-excitation and excited-state doubles terms.
        b_tilde = np.matmul(x1_norm, self.b_vv) - np.matmul(self.b_oo, x1_norm)
        bt_iap = np.ascontiguousarray(b_tilde.transpose(1, 2, 0), dtype=np.float64)
        del b_tilde
        if self._dense_4index:
            assert self.t2_tilde_4d is not None
            tdip += math.sqrt(2.0) * np.einsum("ia,ijab,xjb->x", x1_norm, self.t2_tilde_4d, r_ov)
            w = (
                (bt_iap.reshape(self.n_dim, n_aux) @ self.b_ov_2d.T)
                .reshape(no, nv, no, nv)
                .transpose(0, 2, 1, 3)
            )
            u_ab = w + w.transpose(1, 0, 3, 2)
            del w
            denom = (
                eps_vv[None, None, :, :] - eo[:, None, None, None] - eo[None, :, None, None] - omega
            )
            inv_d = _safe_inv_denom(denom)
            y_ab = -u_ab * inv_d
            d_oo = -math.sqrt(2.0) * np.einsum("ikab,jkab->ij", y_ab, self.t2_tilde_4d)
            d_vv = math.sqrt(2.0) * np.einsum("ijac,ijbc->ab", y_ab, self.t2_tilde_4d)
            tdip += np.einsum("ij,xij->x", d_oo, r_oo) + np.einsum("ab,xab->x", d_vv, r_vv)
            return tdip

        d_oo = np.zeros((no, no), dtype=np.float64)
        d_vv = np.zeros((nv, nv), dtype=np.float64)
        vo_eff = np.zeros((no, nv), dtype=np.float64)
        for i in range(no):
            g_i = (self.b_ov_iap[i] @ self.b_ov_2d.T).reshape(nv, no, nv).transpose(1, 0, 2)
            d_mp2_i = eo[i] + eo[:, None, None] - eps_vv[None, :, :]
            t_i = g_i / d_mp2_i
            tt_i = 2.0 * t_i - t_i.transpose(0, 2, 1)
            vo_eff += np.einsum("a,jab->jb", x1_norm[i], tt_i)
            del g_i, d_mp2_i, t_i
            w_i = (bt_iap[i] @ self.b_ov_2d.T).reshape(nv, no, nv).transpose(1, 0, 2)
            w_ji = (bt_iap.reshape(self.n_dim, n_aux) @ self.b_ov_iap[i].T).reshape(no, nv, nv)
            u_ab_i = w_i + w_ji.transpose(0, 2, 1)
            del w_i, w_ji
            d_ex_i = eps_vv[None, :, :] - (eo[i] + eo[:, None, None] + omega)
            inv_d = _safe_inv_denom(d_ex_i)
            y_ab_i = -u_ab_i * inv_d
            del u_ab_i, d_ex_i, inv_d
            # d_oo[k, j] -= sqrt(2) * sum_{a,b} y_ab[k, i, a, b] * tt[j, i, a, b]
            y_2d = y_ab_i.reshape(no, nv * nv)
            tt_2d = tt_i.reshape(no, nv * nv)
            d_oo -= math.sqrt(2.0) * (y_2d @ tt_2d.T)
            y_v = y_ab_i.transpose(1, 0, 2).reshape(nv, no * nv)
            tt_v = tt_i.transpose(1, 0, 2).reshape(nv, no * nv)
            d_vv += math.sqrt(2.0) * (y_v @ tt_v.T)
            del y_2d, tt_2d, y_v, tt_v, tt_i, y_ab_i
        tdip += math.sqrt(2.0) * np.einsum("jb,xjb->x", vo_eff, r_ov)
        tdip += np.einsum("ij,xij->x", d_oo, r_oo) + np.einsum("ab,xab->x", d_vv, r_vv)
        return tdip


def _pole_scan_plan(
    ctx: _ClosedShellADC2Context, n_occ: int, n_vir: int
) -> tuple[int, int, int]:
    """Return doubles per batch, auxiliary rows per block and the peak scratch bytes.

    The estimate covers the search over one occupied row, the indices and sums of one batch
    and four auxiliary blocks. It does not depend on how many doubles share the pole.
    """

    batch = min(_POLE_SCAN_BATCH, (n_occ * n_vir) ** 2)
    width = max(ctx.n_occ_act, ctx.n_virt)
    per_aux = 8 * max(width * max(n_occ, n_vir), 4 * batch)
    rows = min(ctx.n_aux, max(1, _HALF_TRANSFORM_CAP_BYTES // per_aux))
    return batch, rows, 80 * n_occ * n_vir + 256 * batch + 4 * rows * per_aux


def _doubles_near(
    ctx: _ClosedShellADC2Context,
    omega: float,
    reach: float,
    occ: np.ndarray,
    vir: np.ndarray,
    batch: int,
) -> Iterator[np.ndarray]:
    """Yield doubles within ``reach`` of ``omega``, at most ``batch`` columns ``(i, j, a, b)``.

    Each pair of occupied and each pair of virtual orbitals appears once. For one occupied
    pair and one virtual orbital, the partners that fit are a range of the sorted energies.
    """

    vir = vir[np.argsort(ctx.eps_vir[vir], kind="stable")]
    ev = ctx.eps_vir[vir]
    place = np.arange(vir.size)
    for n, i in enumerate(occ.tolist()):
        partners = occ[n:]
        needed = omega + ctx.eps_act[i] + ctx.eps_act[partners, None] - ev
        first = np.maximum(np.searchsorted(ev, needed - reach, side="left"), place)
        count = np.searchsorted(ev, needed + reach, side="right") - first
        first, count = first.ravel(), np.maximum(count, 0).ravel()
        ends = np.cumsum(count)
        for begin in range(0, int(ends[-1]), batch):
            hit = np.arange(begin, min(begin + batch, int(ends[-1])))
            cell = np.searchsorted(ends, hit, side="right")
            j, a = np.divmod(cell, vir.size)
            b = first[cell] + hit - ends[cell] + count[cell]
            yield np.array([np.full(hit.size, i), partners[j], vir[a], vir[b]])


def _doubles_coupling_sq(
    ctx: _ClosedShellADC2Context, x_mat: np.ndarray, channels: np.ndarray, rows: int
) -> np.ndarray:
    """Return squared couplings of a CIS state to doubles ``(i, j, a, b)`` in float64.

    Each unordered pair of occupied and of virtual orbitals stands for all its orders. Only
    the orbitals in use leave the RI factors, for ``rows`` auxiliary functions at a time.
    """

    i, j, a, b = channels
    occ, occ_at = np.unique(np.concatenate((i, j)), return_inverse=True)
    vir, vir_at = np.unique(np.concatenate((a, b)), return_inverse=True)
    (i_at, j_at), (a_at, b_at) = np.split(occ_at, 2), np.split(vir_at, 2)
    w = np.zeros((4, i.size), dtype=np.float64)
    for q in range(0, ctx.n_aux, rows):
        block = slice(q, q + rows)
        bare = ctx.b_ov[block][:, occ][:, :, vir].astype(np.float64)
        dressed = x_mat[occ] @ ctx.b_vv[block][:, :, vir].astype(np.float64)
        dressed -= ctx.b_oo[block][:, occ].astype(np.float64) @ x_mat[:, vir]
        for n, (left, c, right, d) in enumerate(
            (
                (i_at, a_at, j_at, b_at),
                (i_at, b_at, j_at, a_at),
                (j_at, a_at, i_at, b_at),
                (j_at, b_at, i_at, a_at),
            )
        ):
            w[n] += np.einsum("qn,qn->n", dressed[:, left, c], bare[:, right, d])
    same = w[0] - w[1] - w[2] + w[3]
    direct = w[0] + ctx.spin_sign * w[3]
    exchanged = w[1] + ctx.spin_sign * w[2]
    orders = (1 + (i != j)) * (1 + (a != b))
    return 0.25 * orders * (same**2 + direct**2 + exchanged**2)


def _require_unmasked_doubles(
    ctx: _ClosedShellADC2Context, amplitudes: np.ndarray, energies: np.ndarray
) -> None:
    """Refuse CIS(D) roots whose correction would leave out doubles they couple to.

    The direct correction skips each double within ``_POLE_SAFETY_GAP`` of the root instead of
    dividing by a denominator near zero. The policy here is to return a root only if the
    skipped doubles hardly couple to it. The limit on their combined coupling is the same
    ``_POLE_SAFETY_GAP`` in Hartree. That is a chosen tolerance and not an error bound. It
    lets zeros by spin or symmetry and their rounding noise pass.

    The check runs in float64 for every backend and only for roots that reach the lowest
    coupled pole. The Metal mask uses float32 denominators, so the window also covers their
    rounding and all backends make the same decision. Doubles are read in batches, because
    degenerate orbitals can put very many of them on one pole.
    """

    eo, ev = ctx.eps_act, ctx.eps_vir

    def window(omega: float, occ: np.ndarray, vir: np.ndarray) -> float:
        # Five float32 conversions and four sums, each rounding at most these magnitudes.
        size = omega + 2.0 * float(np.max(np.abs(occ))) + 2.0 * float(np.max(np.abs(vir)))
        return _POLE_SAFETY_GAP + 3.0 * float(np.finfo(np.float32).eps) * size

    for root, omega in enumerate(energies.tolist()):
        reach = window(omega, eo, ev)
        if omega + reach < ctx.d2_min:
            continue
        # Only orbitals that can take part in a double this low.
        occ = np.flatnonzero(eo >= 2.0 * ev.min() - eo.max() - omega - reach)
        vir = np.flatnonzero(ev <= omega + 2.0 * eo.max() - ev.min() + reach)
        if occ.size == 0 or vir.size == 0:
            continue
        reach = window(omega, eo[occ], ev[vir])
        batch, rows, scratch = _pole_scan_plan(ctx, occ.size, vir.size)
        _admission.ensure_workspace(scratch)
        total, strongest, top = 0.0, 0.0, None
        for channels in _doubles_near(ctx, omega, reach, occ, vir, batch):
            weights = _doubles_coupling_sq(ctx, amplitudes[root], channels, rows)
            total += float(np.sum(weights))
            if not math.isfinite(total):
                raise ValueError(
                    f"RI-CIS(D) {ctx.spin_state} root {root + 1} has nonfinite doubles coupling"
                )
            peak = int(np.argmax(weights))
            if weights[peak] > strongest:
                strongest, top = float(weights[peak]), channels[:, peak].tolist()
        coupling = math.sqrt(total)
        if top is None or coupling <= _POLE_SAFETY_GAP:
            continue
        i, j, a, b = top
        denom = float(ev[a] + ev[b] - eo[i] - eo[j] - omega)
        i1, j1 = sorted((i + ctx.n_frozen + 1, j + ctx.n_frozen + 1))
        a1, b1 = sorted(v + ctx.n_frozen + ctx.n_occ_act + 1 for v in (a, b))
        msg = (
            f"RI-CIS(D) {ctx.spin_state} root {root + 1} at {omega:.6f} Ha is near a doubles "
            f"pole. Channels within {reach:.2e} Ha may be masked, and this root couples to "
            f"them by {coupling:.2e} Ha, above the limit of {_POLE_SAFETY_GAP:.0e} Ha. The "
            f"strongest one excites orbitals ({i1}, {j1}) to ({a1}, {b1}), counted from one, "
            f"with denominator {denom:.2e} Ha. The CIS root itself stays valid."
        )
        if root:
            msg += f" Use n_roots={root} for the roots below it."
        raise ValueError(msg)


def run_ri_cis_d(
    rhf: RHFResult | MolecularSystem | None = None,
    integrals: RIIntegrals | str | BasisSet | None = None,
    *,
    system: MolecularSystem | None = None,
    n_roots: int = 5,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_frozen: int = 0,
    cis_result: CISResult | None = None,
    basis: str | BasisSet | None = None,
    dipole_ao: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    point_charges: Any | None = None,
    rhf_config: RHFConfig | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: Literal["fp64", "fp32"] | None = None,
    eri_backend: Literal["auto", "cpu", "metal"] | None = None,
    tol: float = 1e-8,
    max_iter: int = 200,
    backend: ExcitedBackend = "auto",
) -> CISDResult:
    """Compute closed-shell RI-CIS(D) perturbative doubles excitation energies.

    Implements Head-Gordon et al. (1994) CIS(D) for both singlet and triplet
    excitations using resolution-of-the-identity three-center factors:
    ``E_CIS(D) = E_CIS + E_D_direct + E_D_indirect``.

    Args:
        rhf: Converged `RHFResult`, or `MolecularSystem` for autonomous builds.
        integrals: Matching `RIIntegrals`, or orbital basis when ``rhf`` is a
            `MolecularSystem`.
        system: Optional `MolecularSystem` keyword alternative.
        n_roots: Number of excited states to correct. Defaults to ``5``.
        spin_state: Spin channel, ``"singlet"`` or ``"triplet"``. Defaults to
            ``"singlet"``.
        n_frozen: Number of frozen occupied spatial orbitals. Defaults to ``0``.
        cis_result: Optional precomputed `CISResult` matching ``spin_state`` and
            ``n_frozen``. It must come from the same RHF result and integrals. The
            requested roots are refused if they are not eigenpairs for these, for
            example after another SCF run with other orbital signs. Computed
            automatically when omitted.
        basis: Optional orbital `BasisSet` (or basis name with ``system``) for
            electric dipole moments and oscillator strengths.
        dipole_ao: Optional AO electric dipole tensor ``(3, n_ao, n_ao)``.
        aux_basis: Optional SCF auxiliary basis for autonomous builds.
        point_charges: Optional duck-typed MM point-charge field for autonomous
            builds.
        rhf_config: Optional `RHFConfig` for autonomous builds.
        spherical: Optional spherical/Cartesian override for autonomous builds.
        lindep: Auxiliary metric cutoff for autonomous builds.
        pair_screen_tol: Pair screening tolerance for autonomous builds.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            forwarded to `build_ri_integrals` for autonomous builds (defaults
            to ``1e-12`` and is forbidden with prebuilt `RIIntegrals`).
        eri_precision: Optional three-center ERI evaluation precision for
            autonomous builds, ``"fp64"`` or ``"fp32"`` (defaults to ``"fp64"``
            and is forbidden with prebuilt `RIIntegrals`).
        eri_backend: Optional execution backend for three-center ERIs and
            point-charge embedding integrals during autonomous builds,
            ``"auto"``, ``"cpu"``, or ``"metal"`` (defaults to ``"auto"`` and
            is forbidden with prebuilt `RIIntegrals`). When
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.
        tol: Davidson convergence tolerance when computing CIS roots. Defaults
            to ``1e-8``. On the Metal FP32 path, effective Davidson tolerance
            is floored at ``1e-6``.
        max_iter: Maximum Davidson iterations when computing CIS roots.
        backend: Execution backend for RI contractions, one of ``"auto"``,
            ``"cpu"``, or ``"metal"``. Defaults to ``"auto"``, which stays on
            float64 CPU when ``tol < 1e-8`` or problem size is small.

    Returns:
        Frozen `CISDResult` with CIS(D) excitation energies, direct and indirect
        doubles corrections, MP2 ground-state energy, and optional transition
        properties.

    Raises:
        ValueError: If inputs, ``schwarz_tol``, ``eri_precision``,
            ``eri_backend``, ``backend``, or precomputed ``cis_result`` are
            invalid or inconsistent, or if a CIS root is not above the RHF
            reference by more than ``1e-6`` Hartree. Also if a root couples by more
            than ``1e-5`` Hartree to doubles within about ``1e-5`` Hartree of it,
            because the correction skips those doubles. The message names the root,
            the strongest double, its denominator and the coupling. Roots farther
            from a pole are returned. A very large direct correction there is a
            sign that the perturbative result is unreliable.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    spin_norm = _require_spin_state(spin_state)
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    n_req = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    backend_req = validate_excited_backend(backend)
    schwarz_val = _validate_optional_schwarz_tol(schwarz_tol)
    eri_prec = _validate_optional_eri_precision(eri_precision)
    eri_bknd = _validate_optional_eri_backend(eri_backend)

    rhf_res, ri_ints, orb_basis = _resolve_closed_shell_inputs(
        rhf,
        integrals,
        system=system,
        basis=basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        rhf_config=rhf_config,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_val,
        eri_precision=eri_prec,
        eri_backend=eri_bknd,
    )
    n_occ_act, n_virt = _validate_closed_shell_active_space(
        rhf_res, n_frz, require_positive_gap=True
    )
    n_dim = n_occ_act * n_virt
    n_aux = int(
        max(ri_ints.b_tensor.shape[0], ri_ints.b_tensor_mp2.shape[0])
        if ri_ints.b_tensor_mp2 is not None
        else ri_ints.b_tensor.shape[0]
    )
    resolved_backend = resolve_excited_backend(
        backend_req,
        n_dim=n_dim,
        n_aux=n_aux,
        tol=tol_val,
    )

    precomputed_scf_blocks = None
    cis_tdips: np.ndarray | None = None
    if cis_result is None:
        max_it = _require_pos_int(max_iter, "max_iter")
        precomputed_scf_blocks = _closed_shell_cis_blocks(
            rhf_res,
            ri_ints.b_tensor,
            n_frz,
            backend=resolved_backend,
        )
        _, _, eps_act_c, eps_vir_c, b_oo_c, b_ov_c, b_vv_c = precomputed_scf_blocks
        e_cis, amps, cis_converged, cis_iters = _solve_closed_shell_cis_from_blocks(
            eps_act_c,
            eps_vir_c,
            b_oo_c,
            b_ov_c,
            b_vv_c,
            n_roots=n_req,
            is_singlet=spin_norm == "singlet",
            tol=tol_val,
            max_iter=max_it,
            backend=resolved_backend,
        )
    else:
        if not isinstance(cis_result, CISResult):
            msg = f"cis_result must be a CISResult or None, got {type(cis_result).__name__}"
            raise ValueError(msg)
        if not cis_result.converged:
            msg = "RI-CIS(D) requires a converged CISResult"
            raise ValueError(msg)
        if abs(float(cis_result.ground_energy) - float(rhf_res.total_energy)) > _MATCH_TOL:
            msg = (
                "cis_result.ground_energy does not match rhf.total_energy "
                f"({cis_result.ground_energy:.12f} vs {rhf_res.total_energy:.12f})"
            )
            raise ValueError(msg)
        if cis_result.spin_state != spin_norm:
            msg = f"cis_result.spin_state ({cis_result.spin_state!r}) != {spin_norm!r}"
            raise ValueError(msg)
        if cis_result.n_frozen != n_frz:
            msg = f"cis_result.n_frozen ({cis_result.n_frozen}) != n_frozen ({n_frz})"
            raise ValueError(msg)
        if cis_result.n_occ_active != n_occ_act or cis_result.n_virt != n_virt:
            msg = "cis_result orbital dimensions do not match rhf"
            raise ValueError(msg)
        if cis_result.excitation_energies.shape[0] < n_req:
            msg = (
                f"cis_result has only {cis_result.excitation_energies.shape[0]} roots, "
                f"need at least n_roots={n_req}"
            )
            raise ValueError(msg)
        e_cis = np.ascontiguousarray(cis_result.excitation_energies[:n_req], dtype=np.float64)
        amps = np.ascontiguousarray(cis_result.amplitudes[:n_req], dtype=np.float64)
        # The doubles context below uses the same blocks, so this adds no transformation.
        precomputed_scf_blocks = _closed_shell_cis_blocks(
            rhf_res,
            ri_ints.b_tensor,
            n_frz,
            backend=resolved_backend,
        )
        _require_supplied_cis_roots(
            amps,
            e_cis,
            precomputed_scf_blocks,
            is_singlet=spin_norm == "singlet",
            is_fp32=(
                cis_result.backend_used != "cpu"
                or cis_result.eri_precision == "fp32"
                or resolved_backend == "metal"
            ),
        )
        cis_converged = cis_result.converged
        cis_iters = cis_result.iterations
        cis_tdips = cis_result.transition_dipoles
    # The doubles corrections and the MP2 ground state both expand around the reference.
    require_stable_reference(
        e_cis if cis_result is None else cis_result.excitation_energies,
        "RI-CIS(D)",
        "RHF",
        can_allow=False,
    )

    e_direct = np.empty(n_req, dtype=np.float64)
    e_indirect = np.empty(n_req, dtype=np.float64)

    with _ClosedShellADC2Context(
        rhf_res,
        ri_ints,
        n_frozen=n_frz,
        spin_state=spin_norm,
        backend=resolved_backend,
        need_cis_op=False,
        precomputed_scf_blocks=precomputed_scf_blocks,
    ) as ctx:
        _require_unmasked_doubles(ctx, amps, e_cis)
        for k in range(n_req):
            xk = amps[k]
            omega_k = float(e_cis[k])
            sig_2 = ctx.apply_m11_2(xk)
            e_indirect[k] = float(np.sum(xk * sig_2))
            _, e_dir_k, _ = ctx.apply_folded_doubles(xk, omega_k, return_sigma=False)
            e_direct[k] = e_dir_k
        e_mp2_corr = ctx.e_mp2_corr
        c_act = ctx.c_act
        c_vir = ctx.c_vir
        is_singlet = ctx.is_singlet

    e_cisd = e_cis + e_direct + e_indirect
    e_ev, wl_nm = _energies_to_ev_and_nm(e_cisd)

    dip_ao = _resolve_dipole_ao(rhf_res.mo_coefficients.shape[0], orb_basis, dipole_ao)
    if dip_ao is not None:
        tdips, osc = _cis_transition_dipoles_closed_shell(
            amps, e_cisd, c_act, c_vir, dip_ao, is_singlet=is_singlet
        )
    elif cis_tdips is not None:
        tdips = np.ascontiguousarray(cis_tdips[:n_req], dtype=np.float64)
        osc = (2.0 / 3.0) * e_cisd * np.sum(tdips * tdips, axis=1)
    else:
        tdips = None
        osc = None

    e_rhf = float(rhf_res.total_energy)
    e_mp2_tot = e_rhf + e_mp2_corr
    return CISDResult(
        excitation_energies=e_cisd,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        cis_excitation_energies=e_cis,
        doubles_direct_corrections=e_direct,
        doubles_indirect_corrections=e_indirect,
        amplitudes=amps,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        spin_state=spin_norm,
        converged=cis_converged,
        iterations=cis_iters,
        rhf_energy=e_rhf,
        mp2_correlation_energy=e_mp2_corr,
        ground_energy=e_mp2_tot,
        excited_total_energies=e_mp2_tot + e_cisd,
        n_frozen=n_frz,
        n_occ_active=n_occ_act,
        n_virt=n_virt,
    )


def _adc2_iteration_bytes(dim: int, n_roots: int) -> int:
    """Allow for simultaneous FP64 Newton, Davidson and complement buffers."""
    roots = min(dim, n_roots + 1)
    sub = min(dim, max(8 * roots, roots + 32, 48))
    probe = min(dim, 256)
    # Trial vectors, images and restart copies, complement basis and images,
    # root guesses, accepted states, residuals and projected eigensystems.
    columns = 12 * sub + 4 * probe + 16 * roots + 32
    return 8 * (dim * columns + 16 * (sub + probe)**2)


def _solve_folded_adc2_roots(
    m_eff_matvec: Callable[[np.ndarray, float], tuple[np.ndarray, float]],
    diag: np.ndarray,
    n_roots: int,
    omega_guesses: np.ndarray,
    vec_guesses: np.ndarray,
    d2_min: float,
    *,
    tol: float,
    max_iter: int,
    fp32_operator: bool = False,
    residuals_out: np.ndarray | None = None,
    sigma_only: Callable[[np.ndarray, float], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """Solve folded ADC(2) roots and optionally fill residuals in returned root order."""

    n_dim = diag.shape[0]
    roots = np.empty(n_roots, dtype=np.float64)
    x1_vecs = np.empty((n_dim, n_roots), dtype=np.float64)
    singles_n2 = np.empty(n_roots, dtype=np.float64)
    all_conv = True
    total_iters = 0

    eff_tol = max(tol, _METAL_FP32_DAVIDSON_TOL_FLOOR) if fp32_operator else tol
    dav_tol = (
        max(min(eff_tol * 0.1, 1e-8), _METAL_FP32_DAVIDSON_TOL_FLOOR)
        if fp32_operator
        else min(tol * 0.1, 1e-8)
    )
    anti_tol = _METAL_FP32_ANTISYMMETRY_TOL if fp32_operator else None
    safe_upper = d2_min - 1e-4
    warm_vecs = vec_guesses.copy()

    has_adc2_warm = False
    last_full_omega: float | None = None
    k = 0
    while k < n_roots:
        omega = float(omega_guesses[k])
        probed_upper = False
        if omega >= safe_upper:
            omega = safe_upper
            probed_upper = True
        n_eval = min(n_dim, max(k + 2, n_roots))
        use_direct_eigh = n_dim <= _DIRECT_EIGH_MAX_DIM or (n_dim <= 256 and n_eval * 2 >= n_dim)
        lo_bound: float | None = None
        hi_bound: float | None = None
        root_conv = False
        cur_evals = np.empty(n_eval, dtype=np.float64)
        cur_evecs = np.empty((n_dim, n_eval), dtype=np.float64)
        cur_x2_n2 = 0.0
        eval_omega = omega
        prev_g_abs = math.inf
        fp_res_tol = eff_tol + (anti_tol or 0.0)

        for macro_step in range(max_iter):
            total_iters += 1
            omega_cur = omega
            eval_omega = omega_cur

            def mv(vec: np.ndarray, om: float = omega_cur) -> np.ndarray:
                # Newton updates and certified roots below still need the full action.
                if sigma_only is not None:
                    return sigma_only(vec, om)
                return m_eff_matvec(vec, om)[0]

            # Use inexact Newton tolerances only on iterative Davidson steps while
            # omega is still moving, then tighten to full dav_tol before certifying.
            if (
                use_direct_eigh
                or macro_step == max_iter - 1
                or omega_cur >= safe_upper
            ):
                inner_tol = dav_tol
            elif macro_step > 0:
                inner_tol = max(dav_tol, min(1e-3, 0.1 * prev_g_abs))
            else:
                inner_tol = max(dav_tol, 1e-3)

            # Reuse a tight warm-start subspace only on inexact local Newton
            # steps close to the last full-subspace probe so certification
            # always checks the full subspace for orthogonal-irrep crossings.
            local_refine = (
                has_adc2_warm
                and macro_step > 0
                and inner_tol > dav_tol
                and last_full_omega is not None
                and abs(omega_cur - last_full_omega) <= 1e-2
            )
            init_sub = n_eval if local_refine else None
            guess_cols = (
                warm_vecs
                if (local_refine or not has_adc2_warm)
                else np.hstack([warm_vecs, vec_guesses])
            )
            cur_evals, cur_evecs, dav_conv, _ = _davidson_eigensolver_impl(
                mv,
                diag,
                n_eval,
                tol=inner_tol,
                max_iter=max(200, max_iter),
                initial_guess=guess_cols,
                antisymmetry_tol=anti_tol,
                min_init_subspace=init_sub,
                certify_complement=inner_tol <= dav_tol,
            )
            warm_vecs = cur_evecs
            has_adc2_warm = True
            if not local_refine:
                last_full_omega = omega_cur
            lam = float(cur_evals[k])
            xk = cur_evecs[:, k]
            sig_k, cur_x2_n2 = m_eff_matvec(xk, omega_cur)
            sig_k_arr = _as_real_f64_contiguous(sig_k, "m_eff_matvec(v, omega)[0]")
            fp_res = float(np.linalg.norm(sig_k_arr - omega_cur * xk))
            g_val = lam - omega_cur

            bound_margin = 2.0 * inner_tol + (anti_tol or 0.0)
            if dav_conv and (inner_tol <= dav_tol or abs(g_val) > bound_margin):
                if g_val > 0.0:
                    lo_bound = omega_cur if lo_bound is None else max(lo_bound, omega_cur)
                    if hi_bound is not None and lo_bound >= hi_bound:
                        hi_bound = None
                else:
                    hi_bound = omega_cur if hi_bound is None else min(hi_bound, omega_cur)
                    if lo_bound is not None and lo_bound >= hi_bound:
                        lo_bound = None

            # Because g(omega) = lambda_k(omega) - omega is strictly decreasing
            # on (-inf, d2_min), g(safe_upper) > 0 certifies that no root exists
            # strictly below safe_upper. Tighten to dav_tol before stopping.
            if omega_cur >= safe_upper and g_val > 0.0:
                if inner_tol <= dav_tol:
                    break
                prev_g_abs = 0.0
                continue

            if (
                abs(g_val) <= eff_tol
                and dav_conv
                and omega_cur <= safe_upper
                and omega_cur < d2_min
                and lam <= safe_upper
                and lam < d2_min
            ):
                if inner_tol <= dav_tol and np.isfinite(fp_res) and fp_res <= fp_res_tol:
                    root_conv = True
                    break
                if inner_tol > dav_tol:
                    # Re-solve once at full dav_tol without crossing safe_upper.
                    prev_g_abs = 0.0
                    omega = min(omega_cur + g_val / (1.0 + cur_x2_n2), safe_upper)
                    continue

            prev_g_abs = abs(g_val)
            step = g_val / (1.0 + cur_x2_n2)
            omega_next = omega_cur + step
            if omega_next >= safe_upper:
                if hi_bound is None and not probed_upper:
                    omega_next = safe_upper
                    probed_upper = True
                else:
                    omega_next = 0.5 * (omega_cur + safe_upper)
            if (
                lo_bound is not None
                and hi_bound is not None
                and lo_bound < hi_bound
                and not (lo_bound < omega_next < hi_bound)
            ):
                omega_next = 0.5 * (lo_bound + hi_bound)
            if macro_step < max_iter - 1:
                omega = omega_next

        all_conv = all_conv and root_conv
        s2 = 1.0 / (1.0 + cur_x2_n2)
        roots[k] = eval_omega
        singles_n2[k] = s2
        x1_vecs[:, k] = cur_evecs[:, k] * math.sqrt(s2)
        if residuals_out is not None:
            # Use the final operator action before scaling to the full ADC(2) norm.
            residuals_out[k] = fp_res / np.linalg.norm(xk)

        # Accept exact-degenerate partner roots at the same omega directly only
        # when strictly below the doubles pole and certified at eval_omega.
        k_next = k + 1
        while k_next < n_roots and root_conv:
            lam_p = float(cur_evals[k_next])
            if (
                lam_p > safe_upper
                or lam_p >= d2_min
                or abs(lam_p - eval_omega) > eff_tol
            ):
                break
            xp = cur_evecs[:, k_next]
            sig_p, x2_partner = m_eff_matvec(xp, eval_omega)
            sig_p_arr = _as_real_f64_contiguous(sig_p, "m_eff_matvec(v, omega)[0]")
            fp_res_p = float(np.linalg.norm(sig_p_arr - eval_omega * xp))
            if not np.isfinite(fp_res_p) or fp_res_p > fp_res_tol:
                break
            s2_p = 1.0 / (1.0 + x2_partner)
            roots[k_next] = eval_omega
            singles_n2[k_next] = s2_p
            x1_vecs[:, k_next] = xp * math.sqrt(s2_p)
            if residuals_out is not None:
                residuals_out[k_next] = fp_res_p / np.linalg.norm(xp)
            k_next += 1
        k = k_next

    order = np.argsort(roots, kind="mergesort")
    if residuals_out is not None:
        residuals_out[:] = residuals_out[order]
    return roots[order], x1_vecs[:, order], singles_n2[order], all_conv, total_iters


def run_ri_adc2(
    rhf: RHFResult | MolecularSystem | None = None,
    integrals: RIIntegrals | str | BasisSet | None = None,
    *,
    system: MolecularSystem | None = None,
    n_roots: int = 5,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_frozen: int = 0,
    basis: str | BasisSet | None = None,
    dipole_ao: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    point_charges: Any | None = None,
    rhf_config: RHFConfig | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: Literal["fp64", "fp32"] | None = None,
    eri_backend: Literal["auto", "cpu", "metal"] | None = None,
    tol: float = 1e-6,
    max_iter: int = 100,
    backend: ExcitedBackend = "auto",
) -> ADC2Result:
    """Compute strict second-order closed-shell RI-ADC(2) excited states.

    Solves the folded energy-dependent secular equation
    ``(M_11 + M_12 (omega - D_2)^{-1} M_21) X_1 = omega X_1`` using exact RI
    three-center contractions matching PySCF DF-``ADC(2)`` for both singlet and
    triplet states. The folded secular solver targets roots strictly below the
    lowest active doubles pole ``D2_min`` and marks roots above ``D2_min`` with
    ``converged=False``.

    Args:
        rhf: Converged `RHFResult`, or `MolecularSystem` for autonomous builds.
        integrals: Matching `RIIntegrals`, or orbital basis when ``rhf`` is a
            `MolecularSystem`.
        system: Optional `MolecularSystem` keyword alternative.
        n_roots: Number of lowest excited states to compute. Defaults to ``5``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        n_frozen: Number of frozen occupied spatial orbitals. Defaults to ``0``.
        basis: Optional orbital `BasisSet` (or basis name with ``system``) for
            first-order ISR electric transition dipoles and oscillator
            strengths.
        dipole_ao: Optional AO electric dipole tensor ``(3, n_ao, n_ao)``.
        aux_basis: Optional SCF auxiliary basis for autonomous builds.
        point_charges: Optional duck-typed MM point-charge field for autonomous
            builds.
        rhf_config: Optional `RHFConfig` for autonomous builds.
        spherical: Optional spherical/Cartesian override for autonomous builds.
        lindep: Auxiliary metric cutoff for autonomous builds.
        pair_screen_tol: Pair screening tolerance for autonomous builds.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            forwarded to `build_ri_integrals` for autonomous builds (defaults
            to ``1e-12`` and is forbidden with prebuilt `RIIntegrals`).
        eri_precision: Optional three-center ERI evaluation precision for
            autonomous builds, ``"fp64"`` or ``"fp32"`` (defaults to ``"fp64"``
            and is forbidden with prebuilt `RIIntegrals`).
        eri_backend: Optional execution backend for three-center ERIs and
            point-charge embedding integrals during autonomous builds,
            ``"auto"``, ``"cpu"``, or ``"metal"`` (defaults to ``"auto"`` and
            is forbidden with prebuilt `RIIntegrals`). When
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.
        tol: Convergence tolerance on ``|lambda(omega) - omega|`` in Hartree.
            Defaults to ``1e-6``. On the Metal FP32 path, effective Davidson
            and secular tolerances are floored at ``1e-6``.
        max_iter: Maximum Newton-Davidson macro-iterations per root. Defaults to
            ``100``.
        backend: Execution backend for RI contractions, one of ``"auto"``,
            ``"cpu"``, or ``"metal"``. Defaults to ``"auto"``, which stays on
            float64 CPU when ``tol < 1e-8`` or problem size is small.

    Returns:
        Frozen `ADC2Result` with energies, singles amplitudes and weights,
        optional ISR(1) transition properties, the resolved backend, integral
        precision and folded residual norms per unit singles norm in Hartree.
        For a CPU float64 check on the same factors use
        ``evaluate_adc2_residuals`` with the original RHF result.

    Raises:
        ValueError: If inputs, orbital gaps, ``spin_state``, ``n_roots``,
            ``schwarz_tol``, ``eri_precision``, ``eri_backend``, or ``backend``
            are invalid.
        UnstableReferenceError: If a CIS root is not above the RHF reference, or
            a second-order root is not above the MP2 ground state, within ``1e-6``
            Hartree. This check cannot be turned off.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    spin_norm = _require_spin_state(spin_state)
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    n_req = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    backend_req = validate_excited_backend(backend)
    schwarz_val = _validate_optional_schwarz_tol(schwarz_tol)
    eri_prec = _validate_optional_eri_precision(eri_precision)
    eri_bknd = _validate_optional_eri_backend(eri_backend)

    rhf_res, ri_ints, orb_basis = _resolve_closed_shell_inputs(
        rhf,
        integrals,
        system=system,
        basis=basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        rhf_config=rhf_config,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_val,
        eri_precision=eri_prec,
        eri_backend=eri_bknd,
    )
    n_occ_act, n_virt = _validate_closed_shell_active_space(
        rhf_res, n_frz, require_positive_gap=True
    )
    n_dim = n_occ_act * n_virt
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds ADC(2) singles dimension ({n_dim})"
        raise ValueError(msg)

    n_aux = int(
        max(ri_ints.b_tensor.shape[0], ri_ints.b_tensor_mp2.shape[0])
        if ri_ints.b_tensor_mp2 is not None
        else ri_ints.b_tensor.shape[0]
    )
    resolved_backend = resolve_excited_backend(
        backend_req,
        n_dim=n_dim,
        n_aux=n_aux,
        tol=tol_val,
    )

    # Warm-start from CIS eigenvectors and CIS(D) energies reusing B blocks.
    n_guess = min(n_dim, max(n_req + 2, n_req))
    dip_ao = _resolve_dipole_ao(rhf_res.mo_coefficients.shape[0], orb_basis, dipole_ao)
    with _ClosedShellADC2Context(
        rhf_res,
        ri_ints,
        n_frozen=n_frz,
        spin_state=spin_norm,
        backend=resolved_backend,
        need_cis_op=True,
    ) as ctx:
        cis_evals, cis_amps, _, _ = _solve_closed_shell_cis_from_blocks(
            ctx.eps_act,
            ctx.eps_vir,
            ctx.b_oo_scf,
            ctx.b_ov_scf,
            ctx.b_vv_scf,
            n_roots=n_guess,
            is_singlet=ctx.is_singlet,
            tol=min(tol_val, 1e-8),
            max_iter=200,
            backend=resolved_backend,
            cis_metal_op=ctx._cis_metal,
        )
        require_stable_reference(cis_evals, "RI-ADC(2)", "RHF", can_allow=False)
        if ctx._adc2_metal is not None and ctx.n_dim > 256:
            ctx._adc2_metal._prepare_m11(solver_bytes=_adc2_iteration_bytes(ctx.n_dim, n_req))
        vec_guesses = cis_amps.reshape(n_guess, ctx.n_dim).T
        omega_guesses = np.empty(n_req, dtype=np.float64)
        for k in range(n_req):
            xk = cis_amps[k]
            ok = float(cis_evals[k])
            e_ind = float(np.sum(xk * ctx.apply_m11_2(xk)))
            _, e_dir, _ = ctx.apply_folded_doubles(xk, ok, return_sigma=False)
            omega_guesses[k] = ok + e_ind + e_dir

        omega_guesses = np.sort(omega_guesses)
        residuals = np.empty(n_req, dtype=np.float64)
        roots, x1_vecs, s2_norms, converged, iters = _solve_folded_adc2_roots(
            ctx.m_eff_matvec,
            ctx.diag_estimate(),
            n_req,
            omega_guesses,
            vec_guesses,
            ctx.d2_min,
            tol=tol_val,
            max_iter=max_it,
            fp32_operator=resolved_backend == "metal",
            residuals_out=residuals,
            sigma_only=ctx._metal_davidson_sigma if ctx._adc2_metal is not None else None,
        )
        if ctx._adc2_metal is not None:
            # Dipole evaluation can use the entire slab workspace again.
            ctx._adc2_metal._release_m11()
        require_roots_above_mp2(roots, "RI-ADC(2)", "MP2")
        amplitudes = np.ascontiguousarray(
            x1_vecs.T.reshape(n_req, ctx.n_occ_act, ctx.n_virt),
            dtype=np.float64,
        )
        if dip_ao is not None:
            dipole_mo = (
                _transform_dipole_ao_blocks(dip_ao, ctx.c_act, ctx.c_vir)
                if ctx.is_singlet
                else None
            )
            tdips = np.empty((n_req, 3), dtype=np.float64)
            for k in range(n_req):
                tdips[k] = ctx.isr1_transition_dipole(
                    amplitudes[k], float(roots[k]), dip_ao, dipole_mo=dipole_mo
                )
            osc = (2.0 / 3.0) * roots * np.sum(tdips * tdips, axis=1)
        else:
            tdips = None
            osc = None
        e_mp2_corr = ctx.e_mp2_corr

    e_ev, wl_nm = _energies_to_ev_and_nm(roots)
    e_rhf = float(rhf_res.total_energy)
    e_mp2_tot = e_rhf + e_mp2_corr
    return ADC2Result(
        excitation_energies=roots,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes=amplitudes,
        singles_norm_sq=s2_norms,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        spin_state=spin_norm,
        converged=converged,
        iterations=iters,
        rhf_energy=e_rhf,
        mp2_correlation_energy=e_mp2_corr,
        ground_energy=e_mp2_tot,
        excited_total_energies=e_mp2_tot + roots,
        n_frozen=n_frz,
        n_occ_active=n_occ_act,
        n_virt=n_virt,
        backend_used=resolved_backend,
        eri_precision=ri_ints.eri_precision,
        folded_residual_norms=residuals,
    )


def _compute_ucis_spin_squared(
    uhf: UHFResult,
    amps_a: np.ndarray,
    amps_b: np.ndarray,
    *,
    n_frozen: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Maurice-Head-Gordon ``(delta_s2, excited_s2)`` for UCIS roots."""

    n_roots = amps_a.shape[0]
    n_oa = uhf.n_alpha
    n_ob = uhf.n_beta
    n_va = uhf.n_mo - n_oa
    n_vb = uhf.n_mo - n_ob

    s_ab = uhf.mo_coefficients_alpha.T @ uhf.overlap_matrix @ uhf.mo_coefficients_beta
    s_oo = s_ab[:n_oa, :n_ob]
    s_vo = s_ab[n_oa:, :n_ob]
    s_vv = s_ab[n_oa:, n_ob:]

    delta_s2 = np.empty(n_roots, dtype=np.float64)
    for k in range(n_roots):
        xa_act = amps_a[k]
        xb_act = amps_b[k]
        nrm = math.sqrt(float(np.sum(xa_act * xa_act) + np.sum(xb_act * xb_act)))
        if nrm <= 0.0:
            delta_s2[k] = 0.0
            continue
        xa = np.zeros((n_oa, n_va), dtype=np.float64)
        xb = np.zeros((n_ob, n_vb), dtype=np.float64)
        if xa_act.size > 0:
            xa[n_frozen:, :] = xa_act / nrm
        if xb_act.size > 0:
            xb[n_frozen:, :] = xb_act / nrm
        m_ak = (s_vv @ xb.T) - (xa.T @ s_oo)
        term1 = float(np.sum(m_ak * m_ak))
        term2 = float(np.sum((xa @ s_vo) ** 2))
        term3 = float(np.sum((s_vo @ xb) ** 2))
        delta_s2[k] = term1 - term2 - term3

    s2_exc = float(uhf.s_squared) + delta_s2
    s2_exc = np.where((s2_exc < 0.0) & (s2_exc > -1e-11), 0.0, s2_exc)
    return delta_s2, s2_exc


def _validate_open_shell_active_space(
    uhf: UHFResult,
    n_frozen: int,
    *,
    require_positive_gap: bool = False,
) -> tuple[int, int, int, int]:
    if n_frozen < 0 or n_frozen > uhf.n_beta:
        msg = f"n_frozen ({n_frozen}) must lie in [0, uhf.n_beta ({uhf.n_beta})]"
        raise ValueError(msg)
    n_mo = uhf.n_mo
    noa = uhf.n_alpha - n_frozen
    nva = n_mo - uhf.n_alpha
    nob = uhf.n_beta - n_frozen
    nvb = n_mo - uhf.n_beta
    n_dim = noa * nva + nob * nvb
    if n_dim < 1:
        msg = "open-shell excited states require at least one active occupied-virtual transition"
        raise ValueError(msg)
    if require_positive_gap:
        e_oa = uhf.mo_energies_alpha[n_frozen : uhf.n_alpha]
        e_va = uhf.mo_energies_alpha[uhf.n_alpha : n_mo]
        e_ob = uhf.mo_energies_beta[n_frozen : uhf.n_beta]
        e_vb = uhf.mo_energies_beta[uhf.n_beta : n_mo]
        if (
            e_oa.size > 0
            and e_va.size > 0
            and float(np.min(e_va)) - float(np.max(e_oa)) <= _GAP_TOL
        ):
            msg = "RI-UADC(2) requires strictly positive alpha virtual-occupied energy gaps"
            raise ValueError(msg)
        if (
            e_ob.size > 0
            and e_vb.size > 0
            and float(np.min(e_vb)) - float(np.max(e_ob)) <= _GAP_TOL
        ):
            msg = "RI-UADC(2) requires strictly positive beta virtual-occupied energy gaps"
            raise ValueError(msg)
    return noa, nva, nob, nvb


def _open_shell_cis_blocks(
    uhf: UHFResult,
    b_tensor: np.ndarray,
    n_frozen: int,
    *,
    backend: Literal["cpu", "metal"] = "cpu",
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    noa, nva, nob, nvb = _validate_open_shell_active_space(uhf, n_frozen)
    _admit_excited_mo_blocks(b_tensor, ((noa, nva), (nob, nvb)), backend)
    n_mo = uhf.n_mo
    c_oa = np.ascontiguousarray(
        uhf.mo_coefficients_alpha[:, n_frozen : uhf.n_alpha], dtype=np.float64
    )
    c_va = np.ascontiguousarray(uhf.mo_coefficients_alpha[:, uhf.n_alpha : n_mo], dtype=np.float64)
    c_ob = np.ascontiguousarray(
        uhf.mo_coefficients_beta[:, n_frozen : uhf.n_beta], dtype=np.float64
    )
    c_vb = np.ascontiguousarray(uhf.mo_coefficients_beta[:, uhf.n_beta : n_mo], dtype=np.float64)
    e_oa = np.ascontiguousarray(uhf.mo_energies_alpha[n_frozen : uhf.n_alpha], dtype=np.float64)
    e_va = np.ascontiguousarray(uhf.mo_energies_alpha[uhf.n_alpha : n_mo], dtype=np.float64)
    e_ob = np.ascontiguousarray(uhf.mo_energies_beta[n_frozen : uhf.n_beta], dtype=np.float64)
    e_vb = np.ascontiguousarray(uhf.mo_energies_beta[uhf.n_beta : n_mo], dtype=np.float64)

    boo_a, bov_a, bvv_a = _open_shell_spin_blocks(b_tensor, c_oa, c_va, backend)
    boo_b, bov_b, bvv_b = _open_shell_spin_blocks(b_tensor, c_ob, c_vb, backend)
    return (
        c_oa,
        c_va,
        c_ob,
        c_vb,
        e_oa,
        e_va,
        e_ob,
        e_vb,
        boo_a,
        bov_a,
        bvv_a,
        boo_b,
        bov_b,
        bvv_b,
    )


def _solve_open_shell_ucis_from_blocks(
    e_oa: np.ndarray,
    e_va: np.ndarray,
    e_ob: np.ndarray,
    e_vb: np.ndarray,
    boo_a: np.ndarray,
    bov_a: np.ndarray,
    bvv_a: np.ndarray,
    boo_b: np.ndarray,
    bov_b: np.ndarray,
    bvv_b: np.ndarray,
    *,
    n_roots: int,
    tol: float,
    max_iter: int,
    backend: Literal["cpu", "metal"],
    ucis_metal_op: OpenShellUCISMetalOperator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    noa, nva = int(e_oa.shape[0]), int(e_va.shape[0])
    nob, nvb = int(e_ob.shape[0]), int(e_vb.shape[0])
    na1 = noa * nva
    if backend == "metal":
        metal_tol = max(tol, _METAL_FP32_DAVIDSON_TOL_FLOOR)
        if ucis_metal_op is not None:
            diag = ucis_metal_op.diag()
            evals, evecs, converged, iters = davidson_eigensolver(
                ucis_metal_op.matvec,
                diag,
                n_roots,
                tol=metal_tol,
                max_iter=max_iter,
                antisymmetry_tol=_METAL_FP32_ANTISYMMETRY_TOL,
            )
        else:
            with OpenShellUCISMetalOperator(
                e_oa,
                e_va,
                e_ob,
                e_vb,
                boo_a,
                bov_a,
                bvv_a,
                boo_b,
                bov_b,
                bvv_b,
            ) as ucis_op:
                diag = ucis_op.diag()
                evals, evecs, converged, iters = davidson_eigensolver(
                    ucis_op.matvec,
                    diag,
                    n_roots,
                    tol=metal_tol,
                    max_iter=max_iter,
                    antisymmetry_tol=_METAL_FP32_ANTISYMMETRY_TOL,
                )
    else:
        eps_diff_a = e_va[None, :] - e_oa[:, None]
        eps_diff_b = e_vb[None, :] - e_ob[:, None]
        diag = _ucis_diag(e_oa, e_va, e_ob, e_vb, boo_a, bov_a, bvv_a, boo_b, bov_b, bvv_b)

        def matvec(vec: np.ndarray) -> np.ndarray:
            return _ucis_matvec(
                vec,
                eps_diff_a,
                eps_diff_b,
                boo_a,
                bov_a,
                bvv_a,
                boo_b,
                bov_b,
                bvv_b,
            )

        evals, evecs, converged, iters = davidson_eigensolver(
            matvec,
            diag,
            n_roots,
            tol=tol,
            max_iter=max_iter,
        )
    amps_a = np.ascontiguousarray(evecs[:na1, :].T.reshape(n_roots, noa, nva), dtype=np.float64)
    amps_b = np.ascontiguousarray(evecs[na1:, :].T.reshape(n_roots, nob, nvb), dtype=np.float64)
    return evals, amps_a, amps_b, converged, iters


def _ucis_diag(
    e_oa: np.ndarray,
    e_va: np.ndarray,
    e_ob: np.ndarray,
    e_vb: np.ndarray,
    boo_a: np.ndarray,
    bov_a: np.ndarray,
    bvv_a: np.ndarray,
    boo_b: np.ndarray,
    bov_b: np.ndarray,
    bvv_b: np.ndarray,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    for eo, ev, boo, bov, bvv in (
        (e_oa, e_va, boo_a, bov_a, bvv_a),
        (e_ob, e_vb, boo_b, bov_b, bvv_b),
    ):
        if eo.size == 0 or ev.size == 0:
            continue
        d = (ev[None, :] - eo[:, None]).copy()
        d += np.einsum("pia,pia->ia", bov, bov)
        d -= np.diagonal(boo, axis1=1, axis2=2).T @ np.diagonal(bvv, axis1=1, axis2=2)
        parts.append(d.ravel())
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)


def _ucis_matvec(
    vec: np.ndarray,
    eps_diff_a: np.ndarray,
    eps_diff_b: np.ndarray,
    boo_a: np.ndarray,
    bov_a: np.ndarray,
    bvv_a: np.ndarray,
    boo_b: np.ndarray,
    bov_b: np.ndarray,
    bvv_b: np.ndarray,
) -> np.ndarray:
    noa, nva = eps_diff_a.shape
    nob, nvb = eps_diff_b.shape
    na1 = noa * nva
    nb1 = nob * nvb
    xa = vec[:na1].reshape(noa, nva)
    xb = vec[na1:].reshape(nob, nvb)

    v_q = np.zeros(bov_a.shape[0], dtype=np.float64)
    if na1 > 0:
        v_q += np.einsum("pia,ia->p", bov_a, xa)
    if nb1 > 0:
        v_q += np.einsum("pjb,jb->p", bov_b, xb)

    if na1 > 0:
        sa = eps_diff_a * xa + np.einsum("p,pia->ia", v_q, bov_a)
        sa -= np.sum(np.matmul(np.matmul(boo_a, xa), bvv_a), axis=0)
    else:
        sa = np.empty((noa, nva), dtype=np.float64)

    if nb1 > 0:
        sb = eps_diff_b * xb + np.einsum("p,pjb->jb", v_q, bov_b)
        sb -= np.sum(np.matmul(np.matmul(boo_b, xb), bvv_b), axis=0)
    else:
        sb = np.empty((nob, nvb), dtype=np.float64)

    return np.ascontiguousarray(np.concatenate([sa.ravel(), sb.ravel()]), dtype=np.float64)


def run_ri_ucis(
    uhf: UHFResult | MolecularSystem | None = None,
    integrals: RIIntegrals | str | BasisSet | None = None,
    *,
    system: MolecularSystem | None = None,
    n_roots: int = 5,
    n_frozen: int = 0,
    basis: str | BasisSet | None = None,
    dipole_ao: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    point_charges: Any | None = None,
    uhf_config: UHFConfig | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: Literal["fp64", "fp32"] | None = None,
    eri_backend: Literal["auto", "cpu", "metal"] | None = None,
    tol: float = 1e-8,
    max_iter: int = 200,
    backend: ExcitedBackend = "auto",
    allow_unstable_reference: bool = False,
) -> UCISResult:
    """Compute spin-unrestricted open-shell RI-UCIS excited states.

    Supports both low-level ``run_ri_ucis(uhf, integrals, ...)`` calls and
    high-level ``run_ri_ucis(system, basis, point_charges=...)`` calls. Computes
    exact Maurice-Head-Gordon ``<S^2>`` diagnostics and optional length-gauge
    transition dipoles and oscillator strengths.

    Args:
        uhf: Converged `UHFResult`, or `MolecularSystem` for autonomous builds.
        integrals: Matching `RIIntegrals`, or orbital basis when ``uhf`` is a
            `MolecularSystem`.
        system: Optional `MolecularSystem` keyword alternative.
        n_roots: Number of lowest excited states to compute. Defaults to ``5``.
        n_frozen: Number of frozen core orbitals per spin channel. Defaults to
            ``0``.
        basis: Optional orbital `BasisSet` (or basis name with ``system``) for
            electric dipole integrals and oscillator strengths.
        dipole_ao: Optional AO electric dipole tensor ``(3, n_ao, n_ao)``.
        aux_basis: Optional SCF auxiliary basis for autonomous builds.
        point_charges: Optional duck-typed MM point-charge field for autonomous
            builds.
        uhf_config: Optional `UHFConfig` for autonomous builds.
        spherical: Optional spherical/Cartesian override for autonomous builds.
        lindep: Auxiliary metric cutoff for autonomous builds.
        pair_screen_tol: Pair screening tolerance for autonomous builds.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            forwarded to `build_ri_integrals` for autonomous builds (defaults
            to ``1e-12`` and is forbidden with prebuilt `RIIntegrals`).
        eri_precision: Optional three-center ERI evaluation precision for
            autonomous builds, ``"fp64"`` or ``"fp32"`` (defaults to ``"fp64"``
            and is forbidden with prebuilt `RIIntegrals`).
        eri_backend: Optional execution backend for three-center ERIs and
            point-charge embedding integrals during autonomous builds,
            ``"auto"``, ``"cpu"``, or ``"metal"`` (defaults to ``"auto"`` and
            is forbidden with prebuilt `RIIntegrals`). When
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.
        tol: Davidson Euclidean residual tolerance. Defaults to ``1e-8``. On the
            Metal FP32 path, effective Davidson tolerance is floored at ``1e-6``.
        max_iter: Maximum Davidson iterations. Defaults to ``200``.
        backend: Execution backend for RI contractions, one of ``"auto"``,
            ``"cpu"``, or ``"metal"``. Defaults to ``"auto"``, which stays on
            float64 CPU when ``tol < 1e-8`` or problem size is small.
        allow_unstable_reference: Whether to return roots that lie at or below the
            UHF reference instead of raising. The result then reports
            ``reference_stable_in_subspace=False``. Defaults to ``False``.

    Returns:
        Frozen `UCISResult` with excitation energies, spin-resolved amplitudes,
        ``<S^2>`` diagnostics, and optional transition dipoles and oscillator
        strengths.

    Raises:
        ValueError: If inputs, orbital counts, ``n_roots``, ``n_frozen``,
            ``schwarz_tol``, ``eri_precision``, ``eri_backend``, or ``backend``
            are invalid.
            A lowest root at or below ``1e-6`` Hartree also raises unless
            ``allow_unstable_reference`` is ``True``.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    n_req = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    allow_unstable = _require_bool(allow_unstable_reference, "allow_unstable_reference")
    backend_req = validate_excited_backend(backend)
    schwarz_val = _validate_optional_schwarz_tol(schwarz_tol)
    eri_prec = _validate_optional_eri_precision(eri_precision)
    eri_bknd = _validate_optional_eri_backend(eri_backend)

    uhf_res, ri_ints, orb_basis = _resolve_open_shell_inputs(
        uhf,
        integrals,
        system=system,
        basis=basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        uhf_config=uhf_config,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_val,
        eri_precision=eri_prec,
        eri_backend=eri_bknd,
    )
    noa, nva, nob, nvb = _validate_open_shell_active_space(uhf_res, n_frz)
    na1, nb1 = noa * nva, nob * nvb
    n_dim = na1 + nb1
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds UCIS dimension ({n_dim})"
        raise ValueError(msg)

    resolved_backend = resolve_excited_backend(
        backend_req,
        n_dim=n_dim,
        n_aux=int(ri_ints.b_tensor.shape[0]),
        tol=tol_val,
    )
    (
        c_oa,
        c_va,
        c_ob,
        c_vb,
        e_oa,
        e_va,
        e_ob,
        e_vb,
        boo_a,
        bov_a,
        bvv_a,
        boo_b,
        bov_b,
        bvv_b,
    ) = _open_shell_cis_blocks(
        uhf_res,
        ri_ints.b_tensor,
        n_frz,
        backend=resolved_backend,
    )

    evals, amps_a, amps_b, converged, iters = _solve_open_shell_ucis_from_blocks(
        e_oa,
        e_va,
        e_ob,
        e_vb,
        boo_a,
        bov_a,
        bvv_a,
        boo_b,
        bov_b,
        bvv_b,
        n_roots=n_req,
        tol=tol_val,
        max_iter=max_it,
        backend=resolved_backend,
    )
    if not allow_unstable:
        require_stable_reference(evals, "RI-UCIS", "UHF")
    e_ev, wl_nm = _energies_to_ev_and_nm(evals)
    delta_s2, exc_s2 = _compute_ucis_spin_squared(uhf_res, amps_a, amps_b, n_frozen=n_frz)

    dip_ao = _resolve_dipole_ao(uhf_res.mo_coefficients_alpha.shape[0], orb_basis, dipole_ao)
    if dip_ao is not None:
        tdips = np.zeros((n_req, 3), dtype=np.float64)
        if na1 > 0:
            r_ov_a = _transform_dipole_ao_ov(dip_ao, c_oa, c_va)
            tdips += np.einsum("nia,xia->nx", amps_a, r_ov_a)
        if nb1 > 0:
            r_ov_b = _transform_dipole_ao_ov(dip_ao, c_ob, c_vb)
            tdips += np.einsum("njb,xjb->nx", amps_b, r_ov_b)
        osc = (2.0 / 3.0) * evals * np.sum(tdips * tdips, axis=1)
    else:
        tdips = None
        osc = None

    e0 = float(uhf_res.total_energy)
    return UCISResult(
        excitation_energies=evals,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes_alpha=amps_a,
        amplitudes_beta=amps_b,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        delta_s_squared=delta_s2,
        excited_s_squared=exc_s2,
        reference_s_squared=float(uhf_res.s_squared),
        converged=converged,
        iterations=iters,
        ground_energy=e0,
        excited_total_energies=e0 + evals,
        n_frozen=n_frz,
        n_alpha_active=noa,
        n_beta_active=nob,
        n_virt_alpha=nva,
        n_virt_beta=nvb,
    )


class _OpenShellUADC2Context:
    """Reusable RI intermediates for spin-unrestricted strict RI-UADC(2)."""

    def __init__(
        self,
        uhf: UHFResult,
        integrals: RIIntegrals,
        *,
        n_frozen: int,
        backend: Literal["cpu", "metal"] = "cpu",
    ) -> None:
        self.n_frozen = n_frozen
        self.backend = backend
        _validate_open_shell_active_space(uhf, n_frozen, require_positive_gap=True)
        (
            c_oa,
            c_va,
            c_ob,
            c_vb,
            e_oa,
            e_va,
            e_ob,
            e_vb,
            boo_a_scf,
            bov_a_scf,
            bvv_a_scf,
            boo_b_scf,
            bov_b_scf,
            bvv_b_scf,
        ) = _open_shell_cis_blocks(uhf, integrals.b_tensor, n_frozen, backend=backend)

        self.c_oa, self.c_va = c_oa, c_va
        self.c_ob, self.c_vb = c_ob, c_vb
        self.e_oa, self.e_va = e_oa, e_va
        self.e_ob, self.e_vb = e_ob, e_vb
        self.noa, self.nva = c_oa.shape[1], c_va.shape[1]
        self.nob, self.nvb = c_ob.shape[1], c_vb.shape[1]
        self.na1 = self.noa * self.nva
        self.nb1 = self.nob * self.nvb
        self.n_dim = self.na1 + self.nb1
        self.eps_diff_a = e_va[None, :] - e_oa[:, None]
        self.eps_diff_b = e_vb[None, :] - e_ob[:, None]

        self.boo_a_scf, self.bov_a_scf, self.bvv_a_scf = boo_a_scf, bov_a_scf, bvv_a_scf
        self.boo_b_scf, self.bov_b_scf, self.bvv_b_scf = boo_b_scf, bov_b_scf, bvv_b_scf

        if integrals.b_tensor_mp2 is not None:
            b_corr = integrals.b_tensor_mp2
            _admit_excited_mo_blocks(b_corr, ((self.noa, self.nva), (self.nob, self.nvb)), backend)
            self.boo_a, self.bov_a, self.bvv_a = _open_shell_spin_blocks(
                b_corr, c_oa, c_va, backend
            )
            self.boo_b, self.bov_b, self.bvv_b = _open_shell_spin_blocks(
                b_corr, c_ob, c_vb, backend
            )
        else:
            self.boo_a, self.bov_a, self.bvv_a = boo_a_scf, bov_a_scf, bvv_a_scf
            self.boo_b, self.bov_b, self.bvv_b = boo_b_scf, bov_b_scf, bvv_b_scf

        self.n_aux = self.bov_a.shape[0]

        # Compute exact minimum doubles pole energy.
        d2_candidates: list[float] = []
        if self.na1 > 0 and self.nb1 > 0:
            d2_candidates.append(
                (float(np.min(e_va)) - float(np.max(e_oa)))
                + (float(np.min(e_vb)) - float(np.max(e_ob)))
            )
        if self.noa >= 2 and self.nva >= 2:
            eo_s = np.sort(e_oa)
            ev_s = np.sort(e_va)
            d2_candidates.append(float(ev_s[0] + ev_s[1] - eo_s[-1] - eo_s[-2]))
        if self.nob >= 2 and self.nvb >= 2:
            eo_s = np.sort(e_ob)
            ev_s = np.sort(e_vb)
            d2_candidates.append(float(ev_s[0] + ev_s[1] - eo_s[-1] - eo_s[-2]))
        self.d2_min = min(d2_candidates) if d2_candidates else 1e6

        self._ucis_metal: OpenShellUCISMetalOperator | None = None
        self._uadc2_metal: OpenShellUADC2MetalOps | None = None

        if backend == "metal":
            self.bov_a_2d = np.empty((0, 0), dtype=np.float64)
            self.bov_b_2d = np.empty((0, 0), dtype=np.float64)
            self._ucis_metal = OpenShellUCISMetalOperator(
                e_oa,
                e_va,
                e_ob,
                e_vb,
                boo_a_scf,
                bov_a_scf,
                bvv_a_scf,
                boo_b_scf,
                bov_b_scf,
                bvv_b_scf,
            )
            share_oovv = integrals.b_tensor_mp2 is None
            self._uadc2_metal = OpenShellUADC2MetalOps(
                c_oa,
                c_va,
                c_ob,
                c_vb,
                e_oa,
                e_va,
                e_ob,
                e_vb,
                self.boo_a,
                self.bov_a,
                self.bvv_a,
                self.boo_b,
                self.bov_b,
                self.bvv_b,
                boo_a_gpu=self._ucis_metal._boo_a_gpu if share_oovv else None,
                bvv_a_gpu=self._ucis_metal._bvv_a_gpu if share_oovv else None,
                boo_b_gpu=self._ucis_metal._boo_b_gpu if share_oovv else None,
                bvv_b_gpu=self._ucis_metal._bvv_b_gpu if share_oovv else None,
                cis_workspace_bytes=self._ucis_metal._workspace_bytes,
            )
            (
                self.e_ump2_corr,
                self.soo_a,
                self.svv_a,
                self.soo_b,
                self.svv_b,
            ) = self._uadc2_metal.precompute_ump2_and_self_energies()
            return

        aa, bb, ab = self.na1**2, self.nb1**2, self.na1 * self.nb1
        # Denominators, integrals and amplitudes persist for all three sectors.
        # The folded action retains same-spin intermediates while building the
        # mixed sector, plus temporary products and safe-denominator work.
        doubles = 3 * (aa + bb + ab) + 5 * (aa + bb) + 6 * ab + 2 * max(aa, bb, ab)
        # Reordered ov factors and dressed/folded factors share the same layout.
        ov_work = self.n_aux * (3 * self.n_dim + max(self.na1, self.nb1))
        self_energies = 3 * (self.noa**2 + self.nva**2 + self.nob**2 + self.nvb**2)
        _admission.admit(additional_bytes=8 * (doubles + ov_work + self_energies))
        self.bov_a_2d = np.ascontiguousarray(
            self.bov_a.transpose(1, 2, 0).reshape(self.na1, self.n_aux), dtype=np.float64
        )
        self.bov_b_2d = np.ascontiguousarray(
            self.bov_b.transpose(1, 2, 0).reshape(self.nb1, self.n_aux), dtype=np.float64
        )

        # Build MP2 tensors and 2nd-order self-energies.
        self.d_aa = (
            e_va[None, None, :, None]
            + e_va[None, None, None, :]
            - e_oa[:, None, None, None]
            - e_oa[None, :, None, None]
        )
        self.d_bb = (
            e_vb[None, None, :, None]
            + e_vb[None, None, None, :]
            - e_ob[:, None, None, None]
            - e_ob[None, :, None, None]
        )
        self.d_ab = (
            e_va[None, None, :, None]
            + e_vb[None, None, None, :]
            - e_oa[:, None, None, None]
            - e_ob[None, :, None, None]
        )

        if self.na1 > 0:
            g_aa = (
                (self.bov_a_2d @ self.bov_a_2d.T)
                .reshape(self.noa, self.nva, self.noa, self.nva)
                .transpose(0, 2, 1, 3)
            )
            self.ga_as = g_aa - g_aa.transpose(0, 1, 3, 2)
            self.t2_aa = -self.ga_as / self.d_aa
        else:
            self.ga_as = np.empty((self.noa, self.noa, self.nva, self.nva), dtype=np.float64)
            self.t2_aa = np.empty_like(self.ga_as)

        if self.nb1 > 0:
            g_bb = (
                (self.bov_b_2d @ self.bov_b_2d.T)
                .reshape(self.nob, self.nvb, self.nob, self.nvb)
                .transpose(0, 2, 1, 3)
            )
            self.gb_as = g_bb - g_bb.transpose(0, 1, 3, 2)
            self.t2_bb = -self.gb_as / self.d_bb
        else:
            self.gb_as = np.empty((self.nob, self.nob, self.nvb, self.nvb), dtype=np.float64)
            self.t2_bb = np.empty_like(self.gb_as)

        if self.na1 > 0 and self.nb1 > 0:
            self.g_ab = (
                (self.bov_a_2d @ self.bov_b_2d.T)
                .reshape(self.noa, self.nva, self.nob, self.nvb)
                .transpose(0, 2, 1, 3)
            )
            self.t2_ab = -self.g_ab / self.d_ab
        else:
            self.g_ab = np.empty((self.noa, self.nob, self.nva, self.nvb), dtype=np.float64)
            self.t2_ab = np.empty_like(self.g_ab)

        self.e_ump2_corr = (
            0.25 * float(np.sum(self.ga_as * self.t2_aa))
            + 0.25 * float(np.sum(self.gb_as * self.t2_bb))
            + float(np.sum(self.g_ab * self.t2_ab))
        )

        soo_a = np.zeros((self.noa, self.noa), dtype=np.float64)
        svv_a = np.zeros((self.nva, self.nva), dtype=np.float64)
        if self.na1 > 0:
            soo_a -= 0.25 * np.einsum("ikcd,jkcd->ij", self.t2_aa, self.ga_as)
            svv_a -= 0.25 * np.einsum("klac,klbc->ab", self.t2_aa, self.ga_as)
        if self.na1 > 0 and self.nb1 > 0:
            soo_a -= 0.5 * np.einsum("ikcd,jkcd->ij", self.t2_ab, self.g_ab)
            svv_a -= 0.5 * np.einsum("klac,klbc->ab", self.t2_ab, self.g_ab)
        self.soo_a = soo_a + soo_a.T
        self.svv_a = svv_a + svv_a.T

        soo_b = np.zeros((self.nob, self.nob), dtype=np.float64)
        svv_b = np.zeros((self.nvb, self.nvb), dtype=np.float64)
        if self.nb1 > 0:
            soo_b -= 0.25 * np.einsum("ikcd,jkcd->ij", self.t2_bb, self.gb_as)
            svv_b -= 0.25 * np.einsum("klac,klbc->ab", self.t2_bb, self.gb_as)
        if self.na1 > 0 and self.nb1 > 0:
            soo_b -= 0.5 * np.einsum("kicd,kjcd->ij", self.t2_ab, self.g_ab)
            svv_b -= 0.5 * np.einsum("klca,klcb->ab", self.t2_ab, self.g_ab)
        self.soo_b = soo_b + soo_b.T
        self.svv_b = svv_b + svv_b.T

    def close(self) -> None:
        if self._uadc2_metal is not None:
            self._uadc2_metal.close()
        if self._ucis_metal is not None:
            self._ucis_metal.close()

    def __enter__(self) -> _OpenShellUADC2Context:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def apply_m11_2(self, xa: np.ndarray, xb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._uadc2_metal is not None:
            return self._uadc2_metal.apply_m11_2(xa, xb)
        sa = (self.soo_a @ xa + xa @ self.svv_a) if self.na1 > 0 else np.empty_like(xa)
        sb = (self.soo_b @ xb + xb @ self.svv_b) if self.nb1 > 0 else np.empty_like(xb)

        yga = np.zeros((self.noa, self.nva), dtype=np.float64)
        ygb = np.zeros((self.nob, self.nvb), dtype=np.float64)
        yta = np.zeros((self.noa, self.nva), dtype=np.float64)
        ytb = np.zeros((self.nob, self.nvb), dtype=np.float64)
        if self.na1 > 0:
            yga += np.einsum("jkbc,jb->kc", self.ga_as, xa)
            yta += np.einsum("jkbc,jb->kc", self.t2_aa, xa)
        if self.nb1 > 0:
            ygb += np.einsum("jkbc,jb->kc", self.gb_as, xb)
            ytb += np.einsum("jkbc,jb->kc", self.t2_bb, xb)
        if self.na1 > 0 and self.nb1 > 0:
            yga += np.einsum("kjcb,jb->kc", self.g_ab, xb)
            ygb += np.einsum("jkbc,jb->kc", self.g_ab, xa)
            yta += np.einsum("kjcb,jb->kc", self.t2_ab, xb)
            ytb += np.einsum("jkbc,jb->kc", self.t2_ab, xa)

        if self.na1 > 0:
            sa += 0.5 * (
                np.einsum("ikac,kc->ia", self.t2_aa, yga)
                + np.einsum("ikac,kc->ia", self.ga_as, yta)
            )
            if self.nb1 > 0:
                sa += 0.5 * (
                    np.einsum("ikac,kc->ia", self.t2_ab, ygb)
                    + np.einsum("ikac,kc->ia", self.g_ab, ytb)
                )
        if self.nb1 > 0:
            sb += 0.5 * (
                np.einsum("ikac,kc->ia", self.t2_bb, ygb)
                + np.einsum("ikac,kc->ia", self.gb_as, ytb)
            )
            if self.na1 > 0:
                sb += 0.5 * (
                    np.einsum("kica,kc->ia", self.t2_ab, yga)
                    + np.einsum("kica,kc->ia", self.g_ab, yta)
                )
        return sa, sb

    def _compute_doubles(
        self,
        xa: np.ndarray,
        xb: np.ndarray,
        omega: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if self.na1 > 0:
            bta = np.matmul(xa, self.bvv_a) - np.matmul(self.boo_a, xa)
            bta_2d = np.ascontiguousarray(bta.transpose(1, 2, 0).reshape(self.na1, self.n_aux))
            w_aa = (
                (bta_2d @ self.bov_a_2d.T)
                .reshape(self.noa, self.nva, self.noa, self.nva)
                .transpose(0, 2, 1, 3)
            )
            u_aa = (
                w_aa
                - w_aa.transpose(0, 1, 3, 2)
                - w_aa.transpose(1, 0, 2, 3)
                + w_aa.transpose(1, 0, 3, 2)
            )
            d_aa = self.d_aa - omega
            inv_aa = _safe_inv_denom(d_aa)
            y_aa = -u_aa * inv_aa
        else:
            bta_2d = np.empty((0, self.n_aux), dtype=np.float64)
            y_aa = np.empty((self.noa, self.noa, self.nva, self.nva), dtype=np.float64)

        if self.nb1 > 0:
            btb = np.matmul(xb, self.bvv_b) - np.matmul(self.boo_b, xb)
            btb_2d = np.ascontiguousarray(btb.transpose(1, 2, 0).reshape(self.nb1, self.n_aux))
            w_bb = (
                (btb_2d @ self.bov_b_2d.T)
                .reshape(self.nob, self.nvb, self.nob, self.nvb)
                .transpose(0, 2, 1, 3)
            )
            u_bb = (
                w_bb
                - w_bb.transpose(0, 1, 3, 2)
                - w_bb.transpose(1, 0, 2, 3)
                + w_bb.transpose(1, 0, 3, 2)
            )
            d_bb = self.d_bb - omega
            inv_bb = _safe_inv_denom(d_bb)
            y_bb = -u_bb * inv_bb
        else:
            btb_2d = np.empty((0, self.n_aux), dtype=np.float64)
            y_bb = np.empty((self.nob, self.nob, self.nvb, self.nvb), dtype=np.float64)

        if self.na1 > 0 and self.nb1 > 0:
            w_ab1 = (
                (bta_2d @ self.bov_b_2d.T)
                .reshape(self.noa, self.nva, self.nob, self.nvb)
                .transpose(0, 2, 1, 3)
            )
            w_ab2 = (
                (self.bov_a_2d @ btb_2d.T)
                .reshape(self.noa, self.nva, self.nob, self.nvb)
                .transpose(0, 2, 1, 3)
            )
            u_ab = w_ab1 + w_ab2
            d_ab = self.d_ab - omega
            inv_ab = _safe_inv_denom(d_ab)
            y_ab = -u_ab * inv_ab
        else:
            y_ab = np.empty((self.noa, self.nob, self.nva, self.nvb), dtype=np.float64)

        x2_n2 = (
            0.25 * float(np.sum(y_aa * y_aa))
            + 0.25 * float(np.sum(y_bb * y_bb))
            + float(np.sum(y_ab * y_ab))
        )
        return y_aa, y_bb, y_ab, x2_n2

    def m_eff_matvec(self, vec: np.ndarray, omega: float) -> tuple[np.ndarray, float]:
        xa = vec[: self.na1].reshape(self.noa, self.nva)
        xb = vec[self.na1 :].reshape(self.nob, self.nvb)
        if self._uadc2_metal is not None:
            assert self._ucis_metal is not None
            sig_cis = self._ucis_metal.matvec(vec)
            sa = sig_cis[: self.na1].reshape(self.noa, self.nva).copy()
            sb = sig_cis[self.na1 :].reshape(self.nob, self.nvb).copy()
            sa2, sb2 = self._uadc2_metal.apply_m11_2(xa, xb)
            sa_fold, sb_fold, x2_n2 = self._uadc2_metal.apply_folded_doubles(xa, xb, omega)
            sa += sa2 + sa_fold
            sb += sb2 + sb_fold
            return np.ascontiguousarray(
                np.concatenate([sa.ravel(), sb.ravel()]), dtype=np.float64
            ), x2_n2

        sig_cis = _ucis_matvec(
            vec,
            self.eps_diff_a,
            self.eps_diff_b,
            self.boo_a_scf,
            self.bov_a_scf,
            self.bvv_a_scf,
            self.boo_b_scf,
            self.bov_b_scf,
            self.bvv_b_scf,
        )
        sa = sig_cis[: self.na1].reshape(self.noa, self.nva).copy()
        sb = sig_cis[self.na1 :].reshape(self.nob, self.nvb).copy()

        sa2, sb2 = self.apply_m11_2(xa, xb)
        sa += sa2
        sb += sb2

        y_aa, y_bb, y_ab, x2_n2 = self._compute_doubles(xa, xb, omega)
        if self.na1 > 0:
            va_2d = y_aa.transpose(0, 2, 1, 3).reshape(self.na1, self.na1) @ self.bov_a_2d
            if self.nb1 > 0:
                va_2d += y_ab.transpose(0, 2, 1, 3).reshape(self.na1, self.nb1) @ self.bov_b_2d
            va = va_2d.reshape(self.noa, self.nva, self.n_aux).transpose(2, 0, 1)
            sa += np.sum(np.matmul(va, self.bvv_a) - np.matmul(self.boo_a, va), axis=0)
        if self.nb1 > 0:
            vb_2d = y_bb.transpose(0, 2, 1, 3).reshape(self.nb1, self.nb1) @ self.bov_b_2d
            if self.na1 > 0:
                vb_2d += y_ab.transpose(1, 3, 0, 2).reshape(self.nb1, self.na1) @ self.bov_a_2d
            vb = vb_2d.reshape(self.nob, self.nvb, self.n_aux).transpose(2, 0, 1)
            sb += np.sum(np.matmul(vb, self.bvv_b) - np.matmul(self.boo_b, vb), axis=0)

        return np.ascontiguousarray(
            np.concatenate([sa.ravel(), sb.ravel()]), dtype=np.float64
        ), x2_n2

    def diag_estimate(self) -> np.ndarray:
        diag = _ucis_diag(
            self.e_oa,
            self.e_va,
            self.e_ob,
            self.e_vb,
            self.boo_a_scf,
            self.bov_a_scf,
            self.bvv_a_scf,
            self.boo_b_scf,
            self.bov_b_scf,
            self.bvv_b_scf,
        )
        if self.na1 > 0:
            da = diag[: self.na1].reshape(self.noa, self.nva)
            da += np.diag(self.soo_a)[:, None] + np.diag(self.svv_a)[None, :]
        if self.nb1 > 0:
            db = diag[self.na1 :].reshape(self.nob, self.nvb)
            db += np.diag(self.soo_b)[:, None] + np.diag(self.svv_b)[None, :]
        return diag

    def isr1_transition_dipole(
        self,
        xa_norm: np.ndarray,
        xb_norm: np.ndarray,
        omega: float,
        dipole_ao: np.ndarray,
        *,
        dipole_mo_alpha: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        dipole_mo_beta: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        if self._uadc2_metal is not None:
            return self._uadc2_metal.isr1_transition_dipole(
                xa_norm,
                xb_norm,
                omega,
                dipole_ao,
                dipole_mo_alpha=dipole_mo_alpha,
                dipole_mo_beta=dipole_mo_beta,
            )

        tdip = np.zeros(3, dtype=np.float64)
        y_aa, y_bb, y_ab, _ = self._compute_doubles(xa_norm, xb_norm, omega)

        if self.na1 > 0:
            if dipole_mo_alpha is None:
                r_oo_a, r_ov_a, r_vv_a = _transform_dipole_ao_blocks(
                    dipole_ao, self.c_oa, self.c_va
                )
            else:
                r_oo_a, r_ov_a, r_vv_a = dipole_mo_alpha
            tdip += np.einsum("ia,xia->x", xa_norm, r_ov_a)

            ty_vo_a = np.einsum("ijab,jb->ai", self.t2_aa, xa_norm)
            d_oo_a = -0.5 * np.einsum("ikab,jkab->ij", y_aa, self.t2_aa)
            d_vv_a = 0.5 * np.einsum("ijac,ijbc->ab", y_aa, self.t2_aa)
            if self.nb1 > 0:
                ty_vo_a += np.einsum("ijab,jb->ai", self.t2_ab, xb_norm)
                d_oo_a -= np.einsum("ikab,jkab->ij", y_ab, self.t2_ab)
                d_vv_a += np.einsum("ijac,ijbc->ab", y_ab, self.t2_ab)
            tdip += np.einsum("ai,xia->x", ty_vo_a, r_ov_a)
            tdip += np.einsum("ij,xij->x", d_oo_a, r_oo_a) + np.einsum("ab,xab->x", d_vv_a, r_vv_a)

        if self.nb1 > 0:
            if dipole_mo_beta is None:
                r_oo_b, r_ov_b, r_vv_b = _transform_dipole_ao_blocks(
                    dipole_ao, self.c_ob, self.c_vb
                )
            else:
                r_oo_b, r_ov_b, r_vv_b = dipole_mo_beta
            tdip += np.einsum("ia,xia->x", xb_norm, r_ov_b)

            ty_vo_b = np.einsum("ijab,jb->ai", self.t2_bb, xb_norm)
            d_oo_b = -0.5 * np.einsum("ikab,jkab->ij", y_bb, self.t2_bb)
            d_vv_b = 0.5 * np.einsum("ijac,ijbc->ab", y_bb, self.t2_bb)
            if self.na1 > 0:
                ty_vo_b += np.einsum("jiba,jb->ai", self.t2_ab, xa_norm)
                d_oo_b -= np.einsum("kiab,kjab->ij", y_ab, self.t2_ab)
                d_vv_b += np.einsum("ijca,ijcb->ab", y_ab, self.t2_ab)
            tdip += np.einsum("ai,xia->x", ty_vo_b, r_ov_b)
            tdip += np.einsum("ij,xij->x", d_oo_b, r_oo_b) + np.einsum("ab,xab->x", d_vv_b, r_vv_b)

        return tdip


def run_ri_uadc2(
    uhf: UHFResult | MolecularSystem | None = None,
    integrals: RIIntegrals | str | BasisSet | None = None,
    *,
    system: MolecularSystem | None = None,
    n_roots: int = 5,
    n_frozen: int = 0,
    basis: str | BasisSet | None = None,
    dipole_ao: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    point_charges: Any | None = None,
    uhf_config: UHFConfig | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: Literal["fp64", "fp32"] | None = None,
    eri_backend: Literal["auto", "cpu", "metal"] | None = None,
    tol: float = 1e-6,
    max_iter: int = 100,
    backend: ExcitedBackend = "auto",
) -> UADC2Result:
    """Compute strict second-order open-shell spin-unrestricted RI-UADC(2) states.

    Solves the folded energy-dependent UADC(2) secular equation via monotone
    Newton-Davidson iteration using RI three-center contractions matching PySCF
    DF-``UADC(2)``. The folded secular solver targets roots strictly below the
    lowest active doubles pole ``D2_min`` and marks roots above ``D2_min`` with
    ``converged=False``.

    Args:
        uhf: Converged `UHFResult`, or `MolecularSystem` for autonomous builds.
        integrals: Matching `RIIntegrals`, or orbital basis when ``uhf`` is a
            `MolecularSystem`.
        system: Optional `MolecularSystem` keyword alternative.
        n_roots: Number of lowest excited states to compute. Defaults to ``5``.
        n_frozen: Number of frozen core orbitals per spin channel. Defaults to
            ``0``.
        basis: Optional orbital `BasisSet` (or basis name with ``system``) for
            first-order ISR electric transition dipoles and oscillator
            strengths.
        dipole_ao: Optional AO electric dipole tensor ``(3, n_ao, n_ao)``.
        aux_basis: Optional SCF auxiliary basis for autonomous builds.
        point_charges: Optional duck-typed MM point-charge field for autonomous
            builds.
        uhf_config: Optional `UHFConfig` for autonomous builds.
        spherical: Optional spherical/Cartesian override for autonomous builds.
        lindep: Auxiliary metric cutoff for autonomous builds.
        pair_screen_tol: Pair screening tolerance for autonomous builds.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            forwarded to `build_ri_integrals` for autonomous builds (defaults
            to ``1e-12`` and is forbidden with prebuilt `RIIntegrals`).
        eri_precision: Optional three-center ERI evaluation precision for
            autonomous builds, ``"fp64"`` or ``"fp32"`` (defaults to ``"fp64"``
            and is forbidden with prebuilt `RIIntegrals`).
        eri_backend: Optional execution backend for three-center ERIs and
            point-charge embedding integrals during autonomous builds,
            ``"auto"``, ``"cpu"``, or ``"metal"`` (defaults to ``"auto"`` and
            is forbidden with prebuilt `RIIntegrals`). When
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.
        tol: Convergence tolerance on ``|lambda(omega) - omega|`` in Hartree.
            Defaults to ``1e-6``. On the Metal FP32 path, effective Davidson
            and secular tolerances are floored at ``1e-6``.
        max_iter: Maximum Newton-Davidson macro-iterations per root. Defaults to
            ``100``.
        backend: Execution backend for RI contractions, one of ``"auto"``,
            ``"cpu"``, or ``"metal"``. Defaults to ``"auto"``, which stays on
            float64 CPU when ``tol < 1e-8`` or problem size is small.

    Returns:
        Frozen `UADC2Result` with excitation energies, spin-resolved normalized
        singles amplitudes, ``singles_norm_sq``, ``<S^2>`` diagnostics, UMP2
        ground-state energy, and optional ISR(1) transition dipoles and
        oscillator strengths.

    Raises:
        ValueError: If inputs, orbital gaps, ``n_roots``, ``n_frozen``,
            ``schwarz_tol``, ``eri_precision``, ``eri_backend``, or ``backend``
            are invalid.
        UnstableReferenceError: If a UCIS root is not above the UHF reference, or
            a second-order root is not above the UMP2 ground state, within ``1e-6``
            Hartree. This check cannot be turned off.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    n_req = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    backend_req = validate_excited_backend(backend)
    schwarz_val = _validate_optional_schwarz_tol(schwarz_tol)
    eri_prec = _validate_optional_eri_precision(eri_precision)
    eri_bknd = _validate_optional_eri_backend(eri_backend)

    uhf_res, ri_ints, orb_basis = _resolve_open_shell_inputs(
        uhf,
        integrals,
        system=system,
        basis=basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        uhf_config=uhf_config,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_val,
        eri_precision=eri_prec,
        eri_backend=eri_bknd,
    )
    noa, nva, nob, nvb = _validate_open_shell_active_space(
        uhf_res, n_frz, require_positive_gap=True
    )
    na1, nb1 = noa * nva, nob * nvb
    n_dim = na1 + nb1
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds UADC(2) singles dimension ({n_dim})"
        raise ValueError(msg)

    n_aux = int(
        max(ri_ints.b_tensor.shape[0], ri_ints.b_tensor_mp2.shape[0])
        if ri_ints.b_tensor_mp2 is not None
        else ri_ints.b_tensor.shape[0]
    )
    resolved_backend = resolve_excited_backend(
        backend_req,
        n_dim=n_dim,
        n_aux=n_aux,
        tol=tol_val,
    )

    # Warm-start from UCIS eigenvectors reusing already-transformed B blocks.
    n_guess = min(n_dim, max(n_req + 2, n_req))
    dip_ao = _resolve_dipole_ao(uhf_res.mo_coefficients_alpha.shape[0], orb_basis, dipole_ao)
    with _OpenShellUADC2Context(
        uhf_res,
        ri_ints,
        n_frozen=n_frz,
        backend=resolved_backend,
    ) as ctx:
        ucis_evals, ucis_amps_a, ucis_amps_b, _, _ = _solve_open_shell_ucis_from_blocks(
            ctx.e_oa,
            ctx.e_va,
            ctx.e_ob,
            ctx.e_vb,
            ctx.boo_a_scf,
            ctx.bov_a_scf,
            ctx.bvv_a_scf,
            ctx.boo_b_scf,
            ctx.bov_b_scf,
            ctx.bvv_b_scf,
            n_roots=n_guess,
            tol=min(tol_val, 1e-8),
            max_iter=200,
            backend=resolved_backend,
            ucis_metal_op=ctx._ucis_metal,
        )
        require_stable_reference(ucis_evals, "RI-UADC(2)", "UHF", can_allow=False)
        vec_guesses = np.vstack(
            [
                ucis_amps_a.reshape(n_guess, ctx.na1).T,
                ucis_amps_b.reshape(n_guess, ctx.nb1).T,
            ]
        )
        omega_guesses = np.empty(n_req, dtype=np.float64)
        for k in range(n_req):
            vk = vec_guesses[:, k]
            ok = float(ucis_evals[k])
            sig_k, _ = ctx.m_eff_matvec(vk, ok)
            omega_guesses[k] = float(np.dot(vk, sig_k))

        omega_guesses = np.sort(omega_guesses)
        roots, x1_vecs, s2_norms, converged, iters = _solve_folded_adc2_roots(
            ctx.m_eff_matvec,
            ctx.diag_estimate(),
            n_req,
            omega_guesses,
            vec_guesses,
            ctx.d2_min,
            tol=tol_val,
            max_iter=max_it,
            fp32_operator=resolved_backend == "metal",
        )
        require_roots_above_mp2(roots, "RI-UADC(2)", "UMP2")
        amps_a = np.ascontiguousarray(
            x1_vecs[: ctx.na1, :].T.reshape(n_req, ctx.noa, ctx.nva), dtype=np.float64
        )
        amps_b = np.ascontiguousarray(
            x1_vecs[ctx.na1 :, :].T.reshape(n_req, ctx.nob, ctx.nvb), dtype=np.float64
        )
        if dip_ao is not None:
            dipole_mo_a = (
                _transform_dipole_ao_blocks(dip_ao, ctx.c_oa, ctx.c_va) if ctx.na1 > 0 else None
            )
            dipole_mo_b = (
                _transform_dipole_ao_blocks(dip_ao, ctx.c_ob, ctx.c_vb) if ctx.nb1 > 0 else None
            )
            tdips = np.empty((n_req, 3), dtype=np.float64)
            for k in range(n_req):
                tdips[k] = ctx.isr1_transition_dipole(
                    amps_a[k],
                    amps_b[k],
                    float(roots[k]),
                    dip_ao,
                    dipole_mo_alpha=dipole_mo_a,
                    dipole_mo_beta=dipole_mo_b,
                )
            osc = (2.0 / 3.0) * roots * np.sum(tdips * tdips, axis=1)
        else:
            tdips = None
            osc = None
        e_ump2_corr = ctx.e_ump2_corr

    e_ev, wl_nm = _energies_to_ev_and_nm(roots)
    delta_s2, exc_s2 = _compute_ucis_spin_squared(uhf_res, amps_a, amps_b, n_frozen=n_frz)
    e_uhf = float(uhf_res.total_energy)
    e_ump2_tot = e_uhf + e_ump2_corr
    return UADC2Result(
        excitation_energies=roots,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes_alpha=amps_a,
        amplitudes_beta=amps_b,
        singles_norm_sq=s2_norms,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        delta_s_squared=delta_s2,
        excited_s_squared=exc_s2,
        reference_s_squared=float(uhf_res.s_squared),
        converged=converged,
        iterations=iters,
        uhf_energy=e_uhf,
        ump2_correlation_energy=e_ump2_corr,
        ground_energy=e_ump2_tot,
        excited_total_energies=e_ump2_tot + roots,
        n_frozen=n_frz,
        n_alpha_active=noa,
        n_beta_active=nob,
        n_virt_alpha=nva,
        n_virt_beta=nvb,
    )
