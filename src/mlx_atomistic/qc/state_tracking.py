"""One-to-one excited-state tracking, phase alignment, and geometry projection."""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from mlx_atomistic import _admission
from mlx_atomistic.qc._gto_kernels import (
    _check_finite_array,
    _ContractedSubShell,
    _expand_basis,
    _gaussian_pair_decay,
    _hermite_e_1d,
    _transform_2d_block,
)
from mlx_atomistic.qc._spherical import cart_exponents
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


def _cross_overlap_bytes(basis_ref: BasisSet, basis_target: BasisSet) -> int:
    """Forecast the result and its largest angular bucket from shell counts alone."""

    sides: list[dict[int, tuple[int, int]]] = [{}, {}]
    for counts, basis in zip(sides, (basis_ref, basis_target), strict=True):
        for sh in basis.shells:
            shells, prims = counts.get(sh.angular_momentum, (0, 0))
            shells += sh.n_contractions
            prims += sh.n_contractions * sh.exponents.size
            counts[sh.angular_momentum] = (shells, prims)

    largest = 0
    for (l_a, (shells_a, prims_a)), (l_b, (shells_b, prims_b)) in itertools.product(
        sides[0].items(), sides[1].items()
    ):
        shells, prims = shells_a * shells_b, prims_a * prims_b
        powers = (l_a + 1) * (l_b + 1)
        cart = powers * (l_a + 2) * (l_b + 2) // 4
        # Each primitive pair keeps 8 values and three t = 0 slices. The last full
        # Hermite table is gone before the products and contracted blocks exist.
        # Flattening one shell pair takes up to 7 values per primitive pair, but it
        # ends before the slices and tables, which need at least 9.
        tables = prims * (powers * (l_a + l_b + 1) + 5)
        blocks = 1 + basis_ref.spherical * (l_a >= 2) + basis_target.spherical * (l_b >= 2)
        products = prims * (cart + 4) + shells * cart * blocks
        largest = max(largest, shells + prims * (8 + 3 * powers) + max(tables, products))
    return 8 * (basis_ref.n_ao * basis_target.n_ao + largest)


def _cross_primitive_pairs(
    subs_a: list[_ContractedSubShell], subs_b: list[_ContractedSubShell]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten one angular bucket. The scratch of a shell pair ends with this call."""

    n_prim = sum(sa.exponents.size for sa in subs_a) * sum(sb.exponents.size for sb in subs_b)
    starts = np.empty(len(subs_a) * len(subs_b), dtype=np.intp)
    p_all, ck_all = np.empty(n_prim), np.empty(n_prim)
    pa_all, pb_all = np.empty((n_prim, 3)), np.empty((n_prim, 3))
    cursor = 0

    for k_sp, (sa, sb) in enumerate(itertools.product(subs_a, subs_b)):
        alpha = sa.exponents[:, None]
        beta = sb.exponents[None, :]
        starts[k_sp] = cursor
        block = slice(cursor, cursor + sa.exponents.size * sb.exponents.size)
        cursor = block.stop
        p, pa, pb = p_all[block], pa_all[block], pb_all[block]
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            p[:] = (alpha + beta).ravel()
        if not np.all(np.isfinite(p)) or bool(np.any(p <= 0.0)):
            msg = "combined primitive exponents overflowed to non-finite values"
            raise ValueError(msg)
        alpha_f = np.broadcast_to(alpha, (sa.exponents.size, sb.exponents.size)).ravel()
        beta_f = np.broadcast_to(beta, (sa.exponents.size, sb.exponents.size)).ravel()
        ab = sa.center - sb.center
        r_norm = math.hypot(float(ab[0]), float(ab[1]), float(ab[2]))
        k_ab = _gaussian_pair_decay(alpha_f, beta_f, p, r_norm)[1]
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            ck_all[block] = (sa.eff_coeffs[:, None] * sb.eff_coeffs[None, :]).ravel() * k_ab
            # Build the product center P in place, then store P - A and P - B.
            np.multiply((alpha_f / p)[:, None], sa.center, out=pa)
            np.multiply((beta_f / p)[:, None], sb.center, out=pb)
            pa += pb
        np.subtract(pa, sb.center, out=pb)
        pa -= sa.center
    return starts, p_all, ck_all, pa_all, pb_all


def _fill_cross_overlap_bucket(
    out: np.ndarray,
    subs_a: list[_ContractedSubShell],
    subs_b: list[_ContractedSubShell],
) -> None:
    """Fill the blocks of one angular pair. All primitive arrays end with this call."""

    l_a, l_b = subs_a[0].ang, subs_b[0].ang
    starts, p_all, ck_all, pa_all, pb_all = _cross_primitive_pairs(subs_a, subs_b)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        # Copy the t = 0 slice so that each full Hermite table is released at once.
        ex, ey, ez = (
            _hermite_e_1d(l_a, l_b, p_all, pa_all[:, axis], pb_all[:, axis])[:, :, 0].copy()
            for axis in range(3)
        )
        pref = ck_all * np.power(math.pi / p_all, 1.5)

        exps_a = cart_exponents(l_a)
        exps_b = cart_exponents(l_b)
        s_prim = np.empty((p_all.size, len(exps_a), len(exps_b)), dtype=np.float64)
        for ia, (ax, ay, az) in enumerate(exps_a):
            for ib, (bx, by, bz) in enumerate(exps_b):
                s_prim[:, ia, ib] = pref * ex[ax, bx] * ey[ay, by] * ez[az, bz]

        s_shell = np.add.reduceat(s_prim, starts, axis=0)
        s_shell = _transform_2d_block(
            s_shell,
            l_a,
            l_b,
            spherical_a=subs_a[0].spherical,
            spherical_b=subs_b[0].spherical,
        )

    for k_sp, (sa, sb) in enumerate(itertools.product(subs_a, subs_b)):
        out[sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = s_shell[k_sp]


def compute_cross_ao_overlap(
    basis_ref: BasisSet,
    basis_target: BasisSet,
) -> np.ndarray:
    """Compute the cross-geometry AO overlap matrix ``<chi_{mu, ref} | chi_{nu, target}>``.

    Evaluates exact float64 McMurchie-Davidson overlap integrals between two
    Gaussian orbital `BasisSet` instances (for example, the same molecule at
    two displaced nuclear geometries) with matching Cartesian or spherical
    angular conventions. When ``basis_ref`` and ``basis_target`` share the same
    centers and shells, matches `compute_overlap` to machine precision.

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
        MemoryError: If the shared compute budget refuses the forecast arrays.
    """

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
    return _cross_ao_overlap(basis_ref, basis_target)


def _cross_ao_overlap(basis_ref: BasisSet, basis_target: BasisSet) -> np.ndarray:
    """Compute the overlap of any two basis sets, each in its own angular convention."""

    _admission.admit(additional_bytes=_cross_overlap_bytes(basis_ref, basis_target))
    sides: list[dict[int, list[_ContractedSubShell]]] = [{}, {}]
    for groups, basis in zip(sides, (basis_ref, basis_target), strict=True):
        for sub in _expand_basis(basis):
            groups.setdefault(sub.ang, []).append(sub)
    out = np.zeros((basis_ref.n_ao, basis_target.n_ao), dtype=np.float64)
    for subs_a, subs_b in itertools.product(sides[0].values(), sides[1].values()):
        _fill_cross_overlap_bucket(out, subs_a, subs_b)

    res = np.ascontiguousarray(out, dtype=np.float64)
    _check_finite_array(res, "cross_ao_overlap")
    return res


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
