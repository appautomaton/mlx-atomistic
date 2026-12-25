"""One-to-one excited-state tracking, phase alignment, and geometry projection."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from mlx_atomistic.qc._gto_kernels import (
    _check_finite_array,
    _expand_basis,
    _gaussian_pair_decay,
    _hermite_e_1d,
    _transform_2d_block,
)
from mlx_atomistic.qc._spherical import cart_exponents, cart_to_sph_matrix
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.excited import (
    ADC2Result,
    CISDResult,
    CISResult,
    UADC2Result,
    UCISResult,
)

__all__ = [
    "StateTrackingError",
    "StateTrackingResult",
    "compute_cross_ao_overlap",
    "match_excited_states",
    "project_cis_amplitudes_across_geometries",
    "resolve_tracked_root",
]

_DEGENERATE_WEIGHT_THRESHOLD: float = 0.2
_TIEBREAK_EPS: float = 1e-12
_CROSS_AO_OVERLAP_SCREEN_TOL: float = 1e-16


class StateTrackingError(ValueError):
    """Raised when excited-state matching fails overlap, ambiguity, or reference checks."""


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


def _require_real_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    out = float(value)
    if not np.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _require_nonneg_float(value: object, name: str) -> float:
    out = _require_real_float(value, name)
    if out < 0.0:
        msg = f"{name} must be nonnegative, got {out!r}"
        raise ValueError(msg)
    return out


def _require_unit_interval_float(value: object, name: str) -> float:
    out = _require_real_float(value, name)
    if out < 0.0 or out > 1.0:
        msg = f"{name} must lie in [0.0, 1.0], got {out!r}"
        raise ValueError(msg)
    return out


def _as_real_f64_array(value: object, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        msg = f"{name} must be a numeric array, not str or bytes"
        raise ValueError(msg)
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


@dataclass(frozen=True)
class StateTrackingResult:
    """Result of one-to-one excited-state matching between reference and target states.

    Attributes:
        reference_to_target: Read-only int64 array of shape ``(n_ref,)`` giving
            the matched zero-based target index for each reference state, or
            ``-1`` when a reference state is unmatched.
        target_to_reference: Read-only int64 array of shape ``(n_target,)``
            giving the matched zero-based reference index for each target
            state, or ``-1`` when a target state is unmatched.
        overlap_matrix: Read-only float64 array of shape ``(n_ref, n_target)``
            containing absolute overlaps ``|<ref_i | target_j>|``.
        signed_overlap_matrix: Read-only float64 array of shape
            ``(n_ref, n_target)`` containing signed overlaps
            ``<ref_i | target_j>``.
        assigned_overlaps: Read-only float64 array of shape ``(n_ref,)``
            containing ``|<ref_i | target_{match(i)}>|`` for matched reference
            states and ``0.0`` for unmatched reference states.
        phase_signs: Read-only float64 array of shape ``(n_target,)`` with
            ``+1.0`` or ``-1.0`` aligning each assigned target vector to its
            matched reference vector, and ``+1.0`` for unmatched target states.
        subspace_singular_values: Read-only float64 array of singular values of
            ``signed_overlap_matrix`` in descending order.
        ambiguous_reference_states: Sorted tuple of zero-based reference state
            indices flagged as ambiguous due to competing overlaps, near-tied
            swaps, or near-degenerate subspace mixing.
        near_degenerate_clusters: Tuple of sorted target-index tuples whose
            excitation energies lie within ``degeneracy_tol_ev``.
        is_ambiguous: ``True`` if ``ambiguous_reference_states`` is nonempty.
        min_assigned_overlap: Minimum absolute overlap across all matched
            reference-target pairs.
    """

    reference_to_target: np.ndarray
    target_to_reference: np.ndarray
    overlap_matrix: np.ndarray
    signed_overlap_matrix: np.ndarray
    assigned_overlaps: np.ndarray
    phase_signs: np.ndarray
    subspace_singular_values: np.ndarray
    ambiguous_reference_states: tuple[int, ...]
    near_degenerate_clusters: tuple[tuple[int, ...], ...]
    is_ambiguous: bool
    min_assigned_overlap: float

    def __eq__(self, other: object) -> bool:
        """Compare two `StateTrackingResult` instances by exact value equality."""

        if not isinstance(other, StateTrackingResult):
            return NotImplemented
        return (
            self.ambiguous_reference_states == other.ambiguous_reference_states
            and self.near_degenerate_clusters == other.near_degenerate_clusters
            and self.is_ambiguous == other.is_ambiguous
            and self.min_assigned_overlap == other.min_assigned_overlap
            and np.array_equal(self.reference_to_target, other.reference_to_target)
            and np.array_equal(self.target_to_reference, other.target_to_reference)
            and np.array_equal(self.overlap_matrix, other.overlap_matrix)
            and np.array_equal(self.signed_overlap_matrix, other.signed_overlap_matrix)
            and np.array_equal(self.assigned_overlaps, other.assigned_overlaps)
            and np.array_equal(self.phase_signs, other.phase_signs)
            and np.array_equal(self.subspace_singular_values, other.subspace_singular_values)
        )


@lru_cache(maxsize=32)
def _spherical_row_l1_norm(ang: int, spherical: bool) -> float:
    """Return the maximum row L1 norm of the Cartesian-to-spherical transform."""

    if not spherical or ang < 2:
        return 1.0
    return float(np.max(np.sum(np.abs(cart_to_sph_matrix(ang)), axis=1)))


def _subshell_pair_overlap_upper_bound(
    l_a: int,
    l_b: int,
    p: np.ndarray,
    mu_r2: np.ndarray,
    eff_coeffs_a: np.ndarray,
    eff_coeffs_b: np.ndarray,
    r_norm: float,
    *,
    gamma_ab: float,
) -> float:
    """Return a rigorous upper bound on ``max |S_shell|`` for one subshell pair.

    Applies 1D Cauchy-Schwarz around the Gaussian product center ``P``:
    ``int |u + PA|^a |u + PB|^b exp(-p u^2) du <= sqrt(pi / p) *
    (2 * R_AB^2 + (2 * a + 1) / p)^(a / 2) * (2 * R_AB^2 + (2 * b + 1) / p)^(b / 2)``
    with exact factor ``1`` when ``a == 0`` or ``b == 0``. Multiplying across
    the three Cartesian axes and by the spherical transform row L1 norms yields
    a strict upper bound on every element of the contracted subshell block.
    Evaluated in log space using ``log(|c_a|) + log(|c_b|)`` so neither
    ``c_a * c_b`` underflow nor ``exp(-mu * R_AB^2)`` underflow can hide large
    primitive contributions. Returns ``math.inf`` if any input is non-finite so
    overflow paths are never screened out.
    """

    if (
        not np.all(np.isfinite(eff_coeffs_a))
        or not np.all(np.isfinite(eff_coeffs_b))
        or not np.all(np.isfinite(p))
        or not math.isfinite(r_norm)
        or not math.isfinite(gamma_ab)
    ):
        return math.inf

    abs_ca = np.abs(eff_coeffs_a)
    abs_cb = np.abs(eff_coeffs_b)
    nz_a = abs_ca > 0.0
    nz_b = abs_cb > 0.0
    nz = (nz_a[:, None] & nz_b[None, :]).ravel()
    if not np.any(nz):
        return 0.0

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        log_abs_ca = np.full(abs_ca.shape, -math.inf, dtype=np.float64)
        log_abs_ca[nz_a] = np.log(abs_ca[nz_a])
        log_abs_cb = np.full(abs_cb.shape, -math.inf, dtype=np.float64)
        log_abs_cb[nz_b] = np.log(abs_cb[nz_b])
        log_abs_c = (log_abs_ca[:, None] + log_abs_cb[None, :]).ravel()[nz]

        p_nz = p[nz]
        mu_r2_nz = mu_r2[nz]
        log_p = np.log(p_nz)
        log_prim = (
            math.log(gamma_ab)
            + log_abs_c
            - mu_r2_nz
            + 1.5 * (math.log(math.pi) - log_p)
        )
        if r_norm > 0.0:
            log_2r2 = math.log(2.0) + 2.0 * math.log(r_norm)
            if l_a > 0:
                log_prim = log_prim + (0.5 * l_a) * np.logaddexp(
                    log_2r2, math.log(2 * l_a + 1) - log_p
                )
            if l_b > 0:
                log_prim = log_prim + (0.5 * l_b) * np.logaddexp(
                    log_2r2, math.log(2 * l_b + 1) - log_p
                )
        else:
            if l_a > 0:
                log_prim = log_prim + (0.5 * l_a) * (math.log(2 * l_a + 1) - log_p)
            if l_b > 0:
                log_prim = log_prim + (0.5 * l_b) * (math.log(2 * l_b + 1) - log_p)

        max_log = float(np.max(log_prim))
        if max_log == -math.inf:
            return 0.0
        if not math.isfinite(max_log):
            return math.inf
        log_total = max_log + math.log(float(np.sum(np.exp(log_prim - max_log))))
        if log_total > 709.0:
            return math.inf
        return math.exp(log_total)


def _compute_cross_ao_overlap_with_stats(
    basis_ref: BasisSet,
    basis_target: BasisSet,
    *,
    screen_tol: float = _CROSS_AO_OVERLAP_SCREEN_TOL,
) -> tuple[np.ndarray, int, int]:
    """Compute cross-geometry AO overlap along with evaluated and skipped pair counts."""

    if not isinstance(basis_ref, BasisSet):
        msg = f"basis_ref must be a BasisSet, got {type(basis_ref).__name__}"
        raise ValueError(msg)
    if not isinstance(basis_target, BasisSet):
        msg = f"basis_target must be a BasisSet, got {type(basis_target).__name__}"
        raise ValueError(msg)
    if basis_ref.spherical != basis_target.spherical:
        msg = (
            "basis_ref and basis_target must use the same spherical convention, "
            f"got {basis_ref.spherical} vs {basis_target.spherical}"
        )
        raise ValueError(msg)
    tol = _require_nonneg_float(screen_tol, "screen_tol")

    subs_ref = _expand_basis(basis_ref)
    subs_tgt = _expand_basis(basis_target)
    out = np.zeros((basis_ref.n_ao, basis_target.n_ao), dtype=np.float64)

    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i_ref, sa in enumerate(subs_ref):
        for j_tgt, sb in enumerate(subs_tgt):
            buckets.setdefault((sa.ang, sb.ang), []).append((i_ref, j_tgt))

    evaluated_pairs = 0
    skipped_pairs = 0
    spherical = basis_ref.spherical

    for (l_a, l_b), pairs in buckets.items():
        gamma_ab = _spherical_row_l1_norm(l_a, spherical) * _spherical_row_l1_norm(
            l_b, spherical
        )
        kept: list[tuple[int, int]] = []
        starts: list[int] = []
        p_chunks: list[np.ndarray] = []
        pa_chunks: list[np.ndarray] = []
        pb_chunks: list[np.ndarray] = []
        k_chunks: list[np.ndarray] = []
        c_chunks: list[np.ndarray] = []
        cursor = 0

        for idx_a, idx_b in pairs:
            sa = subs_ref[idx_a]
            sb = subs_tgt[idx_b]
            alpha = sa.exponents[:, None]
            beta = sb.exponents[None, :]
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                p = (alpha + beta).ravel()
            if not np.all(np.isfinite(p)) or bool(np.any(p <= 0.0)):
                msg = "combined primitive exponents overflowed to non-finite values"
                raise ValueError(msg)
            alpha_f = np.broadcast_to(alpha, (sa.exponents.size, sb.exponents.size)).ravel()
            beta_f = np.broadcast_to(beta, (sa.exponents.size, sb.exponents.size)).ravel()
            ab = sa.center - sb.center
            r_norm = math.hypot(float(ab[0]), float(ab[1]), float(ab[2]))
            mu_r2, k_ab = _gaussian_pair_decay(alpha_f, beta_f, p, r_norm)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                c_ab = (sa.eff_coeffs[:, None] * sb.eff_coeffs[None, :]).ravel()

            if tol > 0.0 and np.all(np.isfinite(c_ab)):
                upper_bound = _subshell_pair_overlap_upper_bound(
                    l_a,
                    l_b,
                    p,
                    mu_r2,
                    sa.eff_coeffs,
                    sb.eff_coeffs,
                    r_norm,
                    gamma_ab=gamma_ab,
                )
                if upper_bound <= tol:
                    skipped_pairs += 1
                    continue

            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                p_pos = (
                    (alpha_f / p)[:, None] * sa.center[None, :]
                    + (beta_f / p)[:, None] * sb.center[None, :]
                )
            pa = p_pos - sa.center[None, :]
            pb = p_pos - sb.center[None, :]

            evaluated_pairs += 1
            kept.append((idx_a, idx_b))
            starts.append(cursor)
            cursor += p.shape[0]
            p_chunks.append(p)
            pa_chunks.append(pa)
            pb_chunks.append(pb)
            k_chunks.append(k_ab)
            c_chunks.append(c_ab)

        if not kept:
            continue

        p_all = np.concatenate(p_chunks)
        pa_all = np.concatenate(pa_chunks, axis=0)
        pb_all = np.concatenate(pb_chunks, axis=0)
        k_all = np.concatenate(k_chunks)
        c_all = np.concatenate(c_chunks)
        starts_arr = np.asarray(starts, dtype=np.intp)

        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            ex = _hermite_e_1d(l_a, l_b, p_all, pa_all[:, 0], pb_all[:, 0])[:, :, 0, :]
            ey = _hermite_e_1d(l_a, l_b, p_all, pa_all[:, 1], pb_all[:, 1])[:, :, 0, :]
            ez = _hermite_e_1d(l_a, l_b, p_all, pa_all[:, 2], pb_all[:, 2])[:, :, 0, :]
            pref = c_all * k_all * np.power(math.pi / p_all, 1.5)

            exps_a = cart_exponents(l_a)
            exps_b = cart_exponents(l_b)
            na_c, nb_c = len(exps_a), len(exps_b)
            s_prim = np.empty((p_all.shape[0], na_c, nb_c), dtype=np.float64)
            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    s_prim[:, ia, ib] = pref * ex[ax, bx] * ey[ay, by] * ez[az, bz]

            s_shell = np.add.reduceat(s_prim, starts_arr, axis=0)
            s_shell = _transform_2d_block(
                s_shell,
                l_a,
                l_b,
                spherical_a=basis_ref.spherical,
                spherical_b=basis_target.spherical,
            )

        for k_sp, (ia_sh, ib_sh) in enumerate(kept):
            sa = subs_ref[ia_sh]
            sb = subs_tgt[ib_sh]
            out[sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = s_shell[k_sp]

    res = np.ascontiguousarray(out, dtype=np.float64)
    _check_finite_array(res, "cross_ao_overlap")
    return res, evaluated_pairs, skipped_pairs


def compute_cross_ao_overlap(
    basis_ref: BasisSet,
    basis_target: BasisSet,
) -> np.ndarray:
    """Compute the cross-geometry AO overlap matrix ``<chi_{mu, ref} | chi_{nu, target}>``.

    Evaluates exact float64 McMurchie-Davidson overlap integrals between two
    Gaussian orbital `BasisSet` instances (for example, the same molecule at
    two displaced nuclear geometries) with matching Cartesian or spherical
    angular conventions. Subshell pairs whose rigorous Cauchy-Schwarz overlap
    upper bound is at most ``1e-16`` are skipped prior to Hermite evaluation.
    When ``basis_ref`` and ``basis_target`` share the same centers and shells,
    matches `compute_overlap` to machine precision.

    Args:
        basis_ref: Reference orbital `BasisSet` defining the row AO functions.
        basis_target: Target orbital `BasisSet` defining the column AO
            functions. Must have the same ``spherical`` flag as ``basis_ref``.

    Returns:
        Contiguous float64 array of shape ``(basis_ref.n_ao, basis_target.n_ao)``
        holding ``<chi_{mu, ref} | chi_{nu, target}>``.

    Raises:
        ValueError: If either argument is not a `BasisSet`, if their
            ``spherical`` conventions differ, or if intermediate exponents or
            integrals overflow to non-finite values.
    """

    overlap, _, _ = _compute_cross_ao_overlap_with_stats(basis_ref, basis_target)
    return overlap


def project_cis_amplitudes_across_geometries(
    ref_amplitudes: np.ndarray,
    *,
    c_occ_ref: np.ndarray,
    c_vir_ref: np.ndarray,
    c_occ_target: np.ndarray,
    c_vir_target: np.ndarray,
    ao_overlap_ref_target: np.ndarray,
) -> np.ndarray:
    """Project singles excitation amplitudes from a reference MO basis to a target MO basis.

    Computes the occupied and virtual MO overlap blocks
    ``S_oo = c_occ_target.T @ ao_overlap_ref_target.T @ c_occ_ref`` and
    ``S_vv = c_vir_target.T @ ao_overlap_ref_target.T @ c_vir_ref``, then
    projects each root amplitude via ``T_proj[r] = S_oo @ T_ref[r] @ S_vv.T``.
    Supports both 3D batched arrays ``(n_roots, n_occ_ref, n_vir_ref)`` and 2D
    single-state arrays ``(n_occ_ref, n_vir_ref)``.

    Args:
        ref_amplitudes: Reference excitation amplitude array of shape
            ``(n_roots, n_occ_ref, n_vir_ref)`` or ``(n_occ_ref, n_vir_ref)``.
        c_occ_ref: Reference active occupied MO coefficients of shape
            ``(n_ao_ref, n_occ_ref)``.
        c_vir_ref: Reference virtual MO coefficients of shape
            ``(n_ao_ref, n_vir_ref)``.
        c_occ_target: Target active occupied MO coefficients of shape
            ``(n_ao_target, n_occ_target)``.
        c_vir_target: Target virtual MO coefficients of shape
            ``(n_ao_target, n_vir_target)``.
        ao_overlap_ref_target: Cross-geometry AO overlap matrix of shape
            ``(n_ao_ref, n_ao_target)`` with entries
            ``<chi_{mu, ref} | chi_{nu, target}>``.

    Returns:
        Contiguous float64 projected amplitude array of shape
        ``(n_roots, n_occ_target, n_vir_target)`` for 3D input or
        ``(n_occ_target, n_vir_target)`` for 2D input.

    Raises:
        ValueError: If any input array is non-finite, has an invalid rank, or
            has incompatible AO or MO dimensions.
    """

    amps = _as_real_f64_array(ref_amplitudes, "ref_amplitudes")
    if amps.ndim not in (2, 3):
        msg = f"ref_amplitudes must be 2D or 3D, got shape {amps.shape}"
        raise ValueError(msg)

    c_or = _as_real_f64_array(c_occ_ref, "c_occ_ref")
    c_vr = _as_real_f64_array(c_vir_ref, "c_vir_ref")
    c_ot = _as_real_f64_array(c_occ_target, "c_occ_target")
    c_vt = _as_real_f64_array(c_vir_target, "c_vir_target")
    s_ao = _as_real_f64_array(ao_overlap_ref_target, "ao_overlap_ref_target")

    for arr, label in (
        (c_or, "c_occ_ref"),
        (c_vr, "c_vir_ref"),
        (c_ot, "c_occ_target"),
        (c_vt, "c_vir_target"),
        (s_ao, "ao_overlap_ref_target"),
    ):
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            msg = f"{label} must be a nonempty 2D array, got shape {arr.shape}"
            raise ValueError(msg)

    n_ao_ref, n_occ_ref = c_or.shape
    n_ao_tgt, n_occ_tgt = c_ot.shape
    if c_vr.shape[0] != n_ao_ref:
        msg = f"c_vir_ref AO dimension ({c_vr.shape[0]}) != c_occ_ref ({n_ao_ref})"
        raise ValueError(msg)
    if c_vt.shape[0] != n_ao_tgt:
        msg = f"c_vir_target AO dimension ({c_vt.shape[0]}) != c_occ_target ({n_ao_tgt})"
        raise ValueError(msg)
    if s_ao.shape != (n_ao_ref, n_ao_tgt):
        msg = (
            f"ao_overlap_ref_target must have shape {(n_ao_ref, n_ao_tgt)}, "
            f"got {s_ao.shape}"
        )
        raise ValueError(msg)

    n_vir_ref = c_vr.shape[1]
    if amps.ndim == 2:
        if amps.shape != (n_occ_ref, n_vir_ref):
            msg = (
                f"2D ref_amplitudes must have shape {(n_occ_ref, n_vir_ref)}, "
                f"got {amps.shape}"
            )
            raise ValueError(msg)
    else:
        if amps.shape[0] < 1 or amps.shape[1:] != (n_occ_ref, n_vir_ref):
            msg = (
                "3D ref_amplitudes must have shape (n_roots, "
                f"{n_occ_ref}, {n_vir_ref}) with n_roots >= 1, got {amps.shape}"
            )
            raise ValueError(msg)

    s_oo = c_ot.T @ s_ao.T @ c_or
    s_vv = c_vt.T @ s_ao.T @ c_vr

    proj = np.matmul(np.matmul(s_oo, amps), s_vv.T)

    if not np.all(np.isfinite(proj)):
        msg = "projected CIS amplitudes contain non-finite values"
        raise ValueError(msg)
    return np.ascontiguousarray(proj, dtype=np.float64)


def _extract_state_vectors(
    states: CISResult | ADC2Result | CISDResult | UCISResult | UADC2Result | np.ndarray,
    name: str,
) -> tuple[np.ndarray, tuple[object, ...], np.ndarray | None]:
    """Extract normalized 2D state vectors, shape tag, and optional energies in eV."""

    energies_ev: np.ndarray | None = None
    if isinstance(states, (CISResult, ADC2Result, CISDResult)):
        amps = _as_real_f64_array(states.amplitudes, f"{name}.amplitudes")
        if amps.ndim != 3 or amps.shape[0] < 1 or amps.shape[1] < 1 or amps.shape[2] < 1:
            msg = f"{name}.amplitudes must have nonempty 3D shape, got {amps.shape}"
            raise ValueError(msg)
        if not isinstance(states.spin_state, str):
            msg = f"{name}.spin_state must be 'singlet' or 'triplet', got {states.spin_state!r}"
            raise ValueError(msg)
        spin_norm = states.spin_state.strip().lower()
        if spin_norm not in ("singlet", "triplet"):
            msg = f"{name}.spin_state must be 'singlet' or 'triplet', got {states.spin_state!r}"
            raise ValueError(msg)
        vecs = np.ascontiguousarray(amps.reshape(amps.shape[0], -1), dtype=np.float64)
        tag: tuple[object, ...] = ("closed", int(amps.shape[1]), int(amps.shape[2]), spin_norm)
        energies_ev = _as_real_f64_array(
            states.excitation_energies_ev, f"{name}.excitation_energies_ev"
        )
    elif isinstance(states, (UCISResult, UADC2Result)):
        amps_a = _as_real_f64_array(states.amplitudes_alpha, f"{name}.amplitudes_alpha")
        amps_b = _as_real_f64_array(states.amplitudes_beta, f"{name}.amplitudes_beta")
        if amps_a.ndim != 3 or amps_b.ndim != 3 or amps_a.shape[0] != amps_b.shape[0]:
            msg = (
                f"{name} open-shell amplitudes must be 3D with matching root counts, "
                f"got {amps_a.shape} and {amps_b.shape}"
            )
            raise ValueError(msg)
        n_roots = amps_a.shape[0]
        if n_roots < 1:
            msg = f"{name} must contain at least one root"
            raise ValueError(msg)
        flat_a = amps_a.reshape(n_roots, -1)
        flat_b = amps_b.reshape(n_roots, -1)
        if flat_a.shape[1] + flat_b.shape[1] < 1:
            msg = f"{name} open-shell amplitudes have zero total dimension"
            raise ValueError(msg)
        vecs = np.ascontiguousarray(np.concatenate((flat_a, flat_b), axis=1), dtype=np.float64)
        tag = ("open", amps_a.shape[1:], amps_b.shape[1:])
        energies_ev = _as_real_f64_array(
            states.excitation_energies_ev, f"{name}.excitation_energies_ev"
        )
    else:
        arr = _as_real_f64_array(states, name)
        if arr.ndim == 2:
            if arr.shape[0] < 1 or arr.shape[1] < 1:
                msg = f"{name} 2D array must be nonempty, got shape {arr.shape}"
                raise ValueError(msg)
            vecs = arr
            tag = ("flat", int(arr.shape[1]))
        elif arr.ndim == 3:
            if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 1:
                msg = f"{name} 3D array must be nonempty, got shape {arr.shape}"
                raise ValueError(msg)
            vecs = np.ascontiguousarray(arr.reshape(arr.shape[0], -1), dtype=np.float64)
            tag = ("closed", int(arr.shape[1]), int(arr.shape[2]), None)
        else:
            msg = (
                f"{name} must be a supported excited-state result or 2D/3D array, "
                f"got ndim={arr.ndim}"
            )
            raise ValueError(msg)

    norms = np.linalg.norm(vecs, axis=1)
    if not np.all(np.isfinite(norms)) or bool(np.any(norms <= 0.0)):
        msg = f"{name} contains a zero-norm or non-finite state vector"
        raise ValueError(msg)
    unit_vecs = np.ascontiguousarray(vecs / norms[:, None], dtype=np.float64)
    if not np.all(np.isfinite(unit_vecs)):
        msg = f"{name} normalization produced non-finite values"
        raise ValueError(msg)
    return unit_vecs, tag, energies_ev


def _validate_compatible_state_tags(
    ref_tag: tuple[object, ...],
    tgt_tag: tuple[object, ...],
    ref_dim: int,
    tgt_dim: int,
) -> None:
    if ref_tag[0] == "open" and tgt_tag[0] == "closed":
        msg = "cannot match open-shell reference states against closed-shell target states"
        raise ValueError(msg)
    if ref_tag[0] == "closed" and tgt_tag[0] == "open":
        msg = "cannot match closed-shell reference states against open-shell target states"
        raise ValueError(msg)
    if ref_tag[0] == "closed" and tgt_tag[0] == "closed":
        if ref_tag[1:3] != tgt_tag[1:3]:
            msg = (
                f"closed-shell amplitude shape mismatch: reference {ref_tag[1:3]} "
                f"vs target {tgt_tag[1:3]}"
            )
            raise ValueError(msg)
        ref_spin = ref_tag[3]
        tgt_spin = tgt_tag[3]
        if ref_spin is not None and tgt_spin is not None and ref_spin != tgt_spin:
            msg = (
                f"closed-shell spin_state mismatch: reference ({ref_spin!r}) "
                f"vs target ({tgt_spin!r})"
            )
            raise ValueError(msg)
    if ref_tag[0] == "open" and tgt_tag[0] == "open" and ref_tag != tgt_tag:
        msg = (
            f"open-shell amplitude shape mismatch: reference {ref_tag[1:]} "
            f"vs target {tgt_tag[1:]}"
        )
        raise ValueError(msg)
    if ref_dim != tgt_dim:
        msg = f"state vector dimension mismatch: reference ({ref_dim}) vs target ({tgt_dim})"
        raise ValueError(msg)


def _find_near_degenerate_clusters(
    energies_ev: np.ndarray,
    degeneracy_tol_ev: float,
) -> tuple[tuple[int, ...], ...]:
    n = energies_ev.shape[0]
    visited = [False] * n
    clusters: list[tuple[int, ...]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = []
        queue = deque([start])
        visited[start] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in range(n):
                if not visited[v] and abs(float(energies_ev[u]) - float(energies_ev[v])) <= (
                    degeneracy_tol_ev
                ):
                    visited[v] = True
                    queue.append(v)
        if len(comp) >= 2:
            comp.sort()
            clusters.append(tuple(comp))
    clusters.sort()
    return tuple(clusters)


def match_excited_states(
    reference: CISResult | ADC2Result | CISDResult | UCISResult | UADC2Result | np.ndarray,
    target: CISResult | ADC2Result | CISDResult | UCISResult | UADC2Result | np.ndarray,
    *,
    target_energies_ev: Sequence[float] | np.ndarray | None = None,
    min_overlap: float = 0.5,
    ambiguity_margin: float = 0.05,
    degeneracy_tol_ev: float = 1e-3,
    fail_on_ambiguous: bool = False,
    fail_on_low_overlap: bool = False,
) -> StateTrackingResult:
    """Match reference and target excited states via global one-to-one assignment.

    Normalizes every reference and target state vector to unit L2 norm, builds
    the overlap matrix ``W[i, j] = |<ref_i | target_j>|``, and solves the
    global one-to-one maximum-weight assignment maximizing ``sum W[i, j]^2``
    with deterministic tie-breaking by ``W[i, j]``. Flags ambiguous reference
    matches whenever a competing target or reference lies within
    ``ambiguity_margin``, a 2-cycle swap changes the squared-overlap sum by at
    most ``ambiguity_margin``, or a reference state splits nontrivial weight
    (``>= 0.2``) across multiple states in a near-degenerate target cluster.

    Args:
        reference: Reference excited-state result (`CISResult`, `ADC2Result`,
            `CISDResult`, `UCISResult`, `UADC2Result`) or 2D/3D NumPy array of
            state amplitudes.
        target: Target excited-state result or 2D/3D NumPy array of state
            amplitudes with dimensions compatible with ``reference``.
        target_energies_ev: Optional 1D sequence of target excitation energies
            in eV used to identify near-degenerate clusters. When ``None``,
            automatically extracted from ``target`` if it is a result object.
        min_overlap: Minimum acceptable overlap threshold in ``[0.0, 1.0]``
            used when ``fail_on_low_overlap`` is ``True``. Defaults to ``0.5``.
        ambiguity_margin: Nonnegative overlap margin for detecting competing
            assignments or near-tied 2-cycle swaps. Defaults to ``0.05``.
        degeneracy_tol_ev: Nonnegative energy window in eV defining
            near-degenerate target state clusters. Defaults to ``1e-3``.
        fail_on_ambiguous: If ``True``, raise `StateTrackingError` whenever any
            matched reference state is flagged as ambiguous. Defaults to
            ``False``.
        fail_on_low_overlap: If ``True``, raise `StateTrackingError` whenever
            ``min_assigned_overlap < min_overlap``. Defaults to ``False``.

    Returns:
        Frozen `StateTrackingResult` holding one-to-one index maps, signed and
        unsigned overlaps, phase alignment signs, subspace singular values, and
        ambiguity diagnostics.

    Raises:
        ValueError: If inputs have invalid shapes, incompatible dimensions,
            zero-norm state vectors, or out-of-range thresholds.
        StateTrackingError: If ``fail_on_low_overlap`` or
            ``fail_on_ambiguous`` is enabled and the corresponding check fails.
    """

    min_ovlp = _require_unit_interval_float(min_overlap, "min_overlap")
    margin = _require_nonneg_float(ambiguity_margin, "ambiguity_margin")
    deg_tol = _require_nonneg_float(degeneracy_tol_ev, "degeneracy_tol_ev")
    fail_ambig = _require_bool(fail_on_ambiguous, "fail_on_ambiguous")
    fail_low = _require_bool(fail_on_low_overlap, "fail_on_low_overlap")

    ref_unit, ref_tag, _ = _extract_state_vectors(reference, "reference")
    tgt_unit, tgt_tag, auto_tgt_energies = _extract_state_vectors(target, "target")
    _validate_compatible_state_tags(ref_tag, tgt_tag, ref_unit.shape[1], tgt_unit.shape[1])

    n_ref = ref_unit.shape[0]
    n_tgt = tgt_unit.shape[0]

    if target_energies_ev is not None:
        e_tgt = _as_real_f64_array(target_energies_ev, "target_energies_ev")
        if e_tgt.ndim != 1 or e_tgt.shape[0] != n_tgt:
            msg = f"target_energies_ev must have shape ({n_tgt},), got {e_tgt.shape}"
            raise ValueError(msg)
    else:
        e_tgt = auto_tgt_energies

    signed_ovlp = np.clip(ref_unit @ tgt_unit.T, -1.0, 1.0)
    signed_ovlp = np.ascontiguousarray(signed_ovlp, dtype=np.float64)
    ovlp = np.ascontiguousarray(np.abs(signed_ovlp), dtype=np.float64)
    w_sq = ovlp * ovlp

    cost = -(w_sq + _TIEBREAK_EPS * ovlp)
    row_ind, col_ind = linear_sum_assignment(cost)

    ref_to_tgt = np.full(n_ref, -1, dtype=np.int64)
    tgt_to_ref = np.full(n_tgt, -1, dtype=np.int64)
    assigned_ovlp = np.zeros(n_ref, dtype=np.float64)
    phase_signs = np.ones(n_tgt, dtype=np.float64)

    matched_pairs: list[tuple[int, int]] = []
    for r_raw, c_raw in zip(row_ind, col_ind, strict=True):
        r_idx = int(r_raw)
        c_idx = int(c_raw)
        ref_to_tgt[r_idx] = c_idx
        tgt_to_ref[c_idx] = r_idx
        assigned_ovlp[r_idx] = float(ovlp[r_idx, c_idx])
        phase_signs[c_idx] = -1.0 if float(signed_ovlp[r_idx, c_idx]) < 0.0 else 1.0
        matched_pairs.append((r_idx, c_idx))

    min_assigned = min(float(ovlp[r_idx, c_idx]) for r_idx, c_idx in matched_pairs)
    svals = np.ascontiguousarray(np.linalg.svd(signed_ovlp, compute_uv=False), dtype=np.float64)

    clusters = (
        _find_near_degenerate_clusters(e_tgt, deg_tol) if e_tgt is not None else ()
    )

    ambig_set: set[int] = set()
    for r_idx, c_idx in matched_pairs:
        w_ij = float(ovlp[r_idx, c_idx])
        # Competing target state for this reference state.
        for c2 in range(n_tgt):
            if c2 != c_idx and (w_ij - float(ovlp[r_idx, c2])) <= margin:
                ambig_set.add(r_idx)
                break
        # Competing reference state for this assigned target state.
        for r2 in range(n_ref):
            if r2 != r_idx and (w_ij - float(ovlp[r2, c_idx])) <= margin:
                ambig_set.add(r_idx)
                break
        # Near-degenerate subspace mixing across multiple degenerate target partners.
        for cluster in clusters:
            n_strong = sum(
                1 for b in cluster if float(ovlp[r_idx, b]) >= _DEGENERATE_WEIGHT_THRESHOLD
            )
            if n_strong >= 2:
                ambig_set.add(r_idx)
                break

    # Near-tied 2-cycle swaps between any two matched pairs.
    n_matched = len(matched_pairs)
    for m1 in range(n_matched):
        r1, c1 = matched_pairs[m1]
        for m2 in range(m1 + 1, n_matched):
            r2, c2 = matched_pairs[m2]
            cur_score = float(w_sq[r1, c1] + w_sq[r2, c2])
            swap_score = float(w_sq[r1, c2] + w_sq[r2, c1])
            if (cur_score - swap_score) <= margin:
                ambig_set.add(r1)
                ambig_set.add(r2)

    ambiguous_refs = tuple(sorted(ambig_set))
    is_ambiguous = len(ambiguous_refs) > 0

    for arr in (ref_to_tgt, tgt_to_ref, ovlp, signed_ovlp, assigned_ovlp, phase_signs, svals):
        arr.setflags(write=False)

    result = StateTrackingResult(
        reference_to_target=ref_to_tgt,
        target_to_reference=tgt_to_ref,
        overlap_matrix=ovlp,
        signed_overlap_matrix=signed_ovlp,
        assigned_overlaps=assigned_ovlp,
        phase_signs=phase_signs,
        subspace_singular_values=svals,
        ambiguous_reference_states=ambiguous_refs,
        near_degenerate_clusters=clusters,
        is_ambiguous=is_ambiguous,
        min_assigned_overlap=min_assigned,
    )

    if fail_low and min_assigned < min_ovlp:
        msg = (
            f"excited-state tracking minimum assigned overlap ({min_assigned:.6f}) "
            f"is below min_overlap ({min_ovlp:.6f})"
        )
        raise StateTrackingError(msg)
    if fail_ambig and is_ambiguous:
        msg = (
            "excited-state tracking detected ambiguous assignment for reference "
            f"state(s) {ambiguous_refs}"
        )
        raise StateTrackingError(msg)
    return result


def resolve_tracked_root(
    reference_index: int,
    tracking: StateTrackingResult,
    *,
    min_overlap: float = 0.5,
    allow_ambiguous: bool = False,
) -> tuple[int, float]:
    """Resolve the matched target root index and phase sign for a reference state.

    Args:
        reference_index: Zero-based reference state index to look up.
        tracking: `StateTrackingResult` produced by `match_excited_states`.
        min_overlap: Minimum acceptable absolute overlap in ``[0.0, 1.0]`` for
            ``reference_index``. Defaults to ``0.5``.
        allow_ambiguous: If ``False``, raise `StateTrackingError` when
            ``reference_index`` appears in
            ``tracking.ambiguous_reference_states``. Defaults to ``False``.

    Returns:
        Tuple ``(matched_target_index, phase_sign)`` where
        ``matched_target_index`` is zero-based and ``phase_sign`` is ``+1.0``
        or ``-1.0``.

    Raises:
        ValueError: If ``tracking`` is not a `StateTrackingResult`,
            ``reference_index`` is out of range, or thresholds are invalid.
        StateTrackingError: If ``reference_index`` is unmatched, its overlap is
            below ``min_overlap``, or it is flagged ambiguous with
            ``allow_ambiguous=False``.
    """

    if not isinstance(tracking, StateTrackingResult):
        msg = f"tracking must be a StateTrackingResult, got {type(tracking).__name__}"
        raise ValueError(msg)
    ref_idx = _require_nonneg_int(reference_index, "reference_index")
    n_ref = int(tracking.reference_to_target.shape[0])
    if ref_idx >= n_ref:
        msg = f"reference_index ({ref_idx}) out of range for {n_ref} reference state(s)"
        raise ValueError(msg)
    min_ovlp = _require_unit_interval_float(min_overlap, "min_overlap")
    allow_ambig = _require_bool(allow_ambiguous, "allow_ambiguous")

    target_idx = int(tracking.reference_to_target[ref_idx])
    if target_idx < 0:
        msg = f"reference state {ref_idx} has no matched target state"
        raise StateTrackingError(msg)

    ovlp = float(tracking.assigned_overlaps[ref_idx])
    if ovlp < min_ovlp:
        msg = (
            f"reference state {ref_idx} matched target state {target_idx} with "
            f"overlap {ovlp:.6f} below min_overlap {min_ovlp:.6f}"
        )
        raise StateTrackingError(msg)

    if not allow_ambig and ref_idx in tracking.ambiguous_reference_states:
        msg = (
            f"reference state {ref_idx} has an ambiguous match to target state "
            f"{target_idx}"
        )
        raise StateTrackingError(msg)

    return target_idx, float(tracking.phase_signs[target_idx])
