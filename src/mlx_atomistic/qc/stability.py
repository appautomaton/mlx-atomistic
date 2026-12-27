"""Matrix-free RI orbital stability analysis, orbital rotation, and spin-purity gating."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._rohf_newton import (
    _HOST_BUFFER_CAP_BYTES,
    build_rohf_hessian_product,
    orbital_energy_differences,
    rotation_matrix,
    rotation_pairs,
)
from mlx_atomistic.qc._validation import validate_scf_integrals_pair
from mlx_atomistic.qc.excited import davidson_eigensolver
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _scf_eri_precision,
)
from mlx_atomistic.qc.rhf import RHFResult
from mlx_atomistic.qc.rohf import ROHFResult
from mlx_atomistic.qc.uhf import UHFResult

if TYPE_CHECKING:
    # Optional at run time. Only the coupled branches below load it.
    from mlx_atomistic.qc.polarizable_embedding import PolarizableRHFResult

StabilityReferenceKind = Literal["rhf", "rohf", "uhf", "rks", "uks"]
StabilityChannel = Literal[
    "rhf_internal_singlet",
    "rhf_to_uhf_triplet",
    "rohf_internal",
    "uhf_internal",
    "rks_internal_singlet",
    "rks_to_uks_triplet",
    "uks_internal",
]
RHFStabilityChannel = Literal["rhf_internal_singlet", "rhf_to_uhf_triplet"]

__all__ = [
    "OrbitalStabilityResult",
    "RHFStabilityChannel",
    "SpinPurityGateResult",
    "StabilityChannel",
    "StabilityReferenceKind",
    "analyze_rhf_stability",
    "analyze_rohf_stability",
    "analyze_uhf_stability",
    "build_rhf_stability_hvp",
    "build_uhf_stability_hvp",
    "evaluate_spin_contamination_gate",
    "rotate_rohf_orbitals",
    "rotate_uhf_orbitals",
]

_STABILITY_CHUNK_BYTES = 64 << 20
_S2_PHYSICAL_FLOOR_TOL = 1e-8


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
    if not math.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _require_pos_float(value: object, name: str) -> float:
    out = _require_finite_real_scalar(value, name)
    if out <= 0.0:
        msg = f"{name} must be positive and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_nonneg_float(value: object, name: str) -> float:
    out = _require_finite_real_scalar(value, name)
    if out < 0.0:
        msg = f"{name} must be finite and nonnegative, got {out!r}"
        raise ValueError(msg)
    return out


def _freeze_1d_array(arr: np.ndarray, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if out.ndim != 1 or not np.all(np.isfinite(out)):
        msg = f"{name} must be a finite 1D float64 array, got shape {out.shape}"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


def _opt_array_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is b
    return bool(np.array_equal(a, b))


def _canonicalize_unit_vector(vec: np.ndarray) -> np.ndarray:
    out = np.array(vec, dtype=np.float64, copy=True, order="C").ravel()
    norm = float(np.linalg.norm(out))
    if norm > 0.0:
        out /= norm
    if out.size > 0:
        idx = int(np.argmax(np.abs(out)))
        if out[idx] < 0.0:
            out = -out
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class OrbitalStabilityResult:
    """Result container for real orbital stability analysis of a molecular SCF state.

    The verdict only applies to the specified real orbital rotations. A
    converged search without negative curvature does not establish a global
    ground state. All array fields are defensively copied, C-contiguous,
    and read-only float64 arrays.

    Attributes:
        reference_kind: Electronic reference type, ``"rhf"``, ``"rohf"``,
            ``"uhf"``, ``"rks"`` or ``"uks"``.
        stability_channel: Hessian channel evaluated, one of
            ``"rhf_internal_singlet"``, ``"rhf_to_uhf_triplet"``,
            ``"rohf_internal"``, ``"uhf_internal"``,
            ``"rks_internal_singlet"``, ``"rks_to_uks_triplet"``, or
            ``"uks_internal"``.
        lowest_eigenvalues: Read-only 1D float64 array of stability Hessian
            Ritz estimates in Hartree, sorted ascending. Empty when the
            occupied-virtual rotation space has zero dimension.
        min_eigenvalue: Lowest returned Ritz estimate in Hartree, or
            ``math.inf`` when the rotation space is empty.
        is_stable: ``True`` if the channel search converged without finding
            instability, ``False`` for a demonstrated negative direction and
            ``None`` when inconclusive. Use ``is False`` to test for instability.
        unstable_rotation_vector: Read-only unit vector with negative curvature
            when ``is_stable`` is ``False``, otherwise ``None``. The vector need
            not be an eigenvector when the search did not converge.
        converged: Whether the eigensolver converged for all requested roots.
        iterations: Number of eigensolver iterations performed.
        max_residual: Maximum Euclidean eigenpair residual norm across all
            returned roots.
    """

    reference_kind: StabilityReferenceKind
    stability_channel: StabilityChannel
    lowest_eigenvalues: np.ndarray
    min_eigenvalue: float
    is_stable: bool | None
    unstable_rotation_vector: np.ndarray | None
    converged: bool
    iterations: int
    max_residual: float

    @property
    def status(self) -> Literal["stable", "unstable", "inconclusive"]:
        """Return the verdict for this channel alone."""
        if self.is_stable is None:
            return "inconclusive"
        return "stable" if self.is_stable else "unstable"

    def __post_init__(self) -> None:
        for name, allowed in (
            ("reference_kind", get_args(StabilityReferenceKind)),
            ("stability_channel", get_args(StabilityChannel)),
        ):
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}, got {value!r}")
        if not self.stability_channel.startswith(self.reference_kind + "_"):
            raise ValueError("stability_channel does not match reference_kind")
        evals = _freeze_1d_array(self.lowest_eigenvalues, "lowest_eigenvalues")
        is_stable = None if self.is_stable is None else _require_bool(self.is_stable, "is_stable")
        converged = _require_bool(self.converged, "converged")
        if is_stable is True and not converged:
            raise ValueError("a stable result requires a converged channel search")
        if is_stable is None and converged:
            raise ValueError("a converged channel search cannot be inconclusive")
        iterations = _require_nonneg_int(self.iterations, "iterations")
        max_residual = _require_nonneg_float(self.max_residual, "max_residual")

        if evals.size == 0:
            if is_stable is not True:
                raise ValueError("an empty rotation space has no unstable direction")
            if isinstance(self.min_eigenvalue, bool) or not isinstance(
                self.min_eigenvalue, (int, float, np.number)
            ):
                msg = (
                    "min_eigenvalue must be math.inf for empty spectrum, "
                    f"got {self.min_eigenvalue!r}"
                )
                raise ValueError(msg)
            min_eval = float(self.min_eigenvalue)
            if not math.isinf(min_eval) or min_eval <= 0.0:
                msg = f"min_eigenvalue must be +inf for empty spectrum, got {min_eval!r}"
                raise ValueError(msg)
        else:
            min_eval = _require_finite_real_scalar(self.min_eigenvalue, "min_eigenvalue")
            if min_eval != evals[0] or np.any(evals[1:] < evals[:-1]):
                raise ValueError("lowest_eigenvalues must be sorted and start at min_eigenvalue")

        if is_stable is not False:
            if self.unstable_rotation_vector is not None:
                msg = "unstable_rotation_vector requires a demonstrated instability"
                raise ValueError(msg)
            rot_vec: np.ndarray | None = None
        else:
            if self.unstable_rotation_vector is None:
                msg = "unstable_rotation_vector must be provided when is_stable is False"
                raise ValueError(msg)
            rot_vec = _freeze_1d_array(self.unstable_rotation_vector, "unstable_rotation_vector")
            if min_eval >= 0.0 or not np.isclose(np.linalg.norm(rot_vec), 1.0):
                msg = "instability requires negative curvature and a unit rotation vector"
                raise ValueError(msg)

        object.__setattr__(self, "lowest_eigenvalues", evals)
        object.__setattr__(self, "min_eigenvalue", min_eval)
        object.__setattr__(self, "is_stable", is_stable)
        object.__setattr__(self, "unstable_rotation_vector", rot_vec)
        object.__setattr__(self, "converged", converged)
        object.__setattr__(self, "iterations", iterations)
        object.__setattr__(self, "max_residual", max_residual)

    def __eq__(self, other: object) -> bool:
        """Compare two `OrbitalStabilityResult` instances by exact value equality."""

        if not isinstance(other, OrbitalStabilityResult):
            return NotImplemented
        return (
            self.reference_kind == other.reference_kind
            and self.stability_channel == other.stability_channel
            and self.min_eigenvalue == other.min_eigenvalue
            and self.is_stable == other.is_stable
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.max_residual == other.max_residual
            and np.array_equal(self.lowest_eigenvalues, other.lowest_eigenvalues)
            and _opt_array_equal(self.unstable_rotation_vector, other.unstable_rotation_vector)
        )


@dataclass(frozen=True)
class SpinPurityGateResult:
    """Result container for a spin-contamination quality gate check.

    Attributes:
        reference_kind: Electronic reference type, ``"rohf"`` or ``"uhf"``.
        n_alpha: Number of alpha electrons.
        n_beta: Number of beta electrons.
        spin: Spin excess ``n_alpha - n_beta``.
        expected_s2: Pure spin-state expectation value
            ``0.25 * spin * (spin + 2)``.
        observed_s2: Observed ``<S^2>`` expectation value from the SCF result.
        s2_deviation: Absolute deviation ``abs(observed_s2 - expected_s2)``.
        max_s2_deviation: Maximum permitted ``<S^2>`` deviation threshold.
        passed: ``True`` when ``s2_deviation <= max_s2_deviation``.
        reason: Plain-English diagnostic summary of the gate decision.
    """

    reference_kind: Literal["rohf", "uhf"]
    n_alpha: int
    n_beta: int
    spin: int
    expected_s2: float
    observed_s2: float
    s2_deviation: float
    max_s2_deviation: float
    passed: bool
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reference_kind, str) or self.reference_kind not in ("rohf", "uhf"):
            msg = f"reference_kind must be 'rohf' or 'uhf', got {self.reference_kind!r}"
            raise ValueError(msg)
        n_alpha = _require_nonneg_int(self.n_alpha, "n_alpha")
        n_beta = _require_nonneg_int(self.n_beta, "n_beta")
        spin = _require_nonneg_int(self.spin, "spin")
        if n_alpha - n_beta != spin:
            msg = f"spin ({spin}) must equal n_alpha - n_beta ({n_alpha - n_beta})"
            raise ValueError(msg)
        expected_s2 = _require_nonneg_float(self.expected_s2, "expected_s2")
        observed_s2 = _require_nonneg_float(self.observed_s2, "observed_s2")
        s2_deviation = _require_nonneg_float(self.s2_deviation, "s2_deviation")
        max_s2_deviation = _require_nonneg_float(self.max_s2_deviation, "max_s2_deviation")
        passed = _require_bool(self.passed, "passed")
        if not isinstance(self.reason, str) or not self.reason.strip():
            msg = "reason must be a nonempty string"
            raise ValueError(msg)

        object.__setattr__(self, "n_alpha", n_alpha)
        object.__setattr__(self, "n_beta", n_beta)
        object.__setattr__(self, "spin", spin)
        object.__setattr__(self, "expected_s2", expected_s2)
        object.__setattr__(self, "observed_s2", observed_s2)
        object.__setattr__(self, "s2_deviation", s2_deviation)
        object.__setattr__(self, "max_s2_deviation", max_s2_deviation)
        object.__setattr__(self, "passed", passed)


def _transform_b_mo_block_chunked(
    b_tensor: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
) -> np.ndarray:
    """Transform AO RI factor ``(n_aux, n_ao, n_ao)`` to ``(n_aux, n_l, n_r)`` in 64 MiB chunks."""

    n_aux, n_ao, _ = b_tensor.shape
    n_l = c_left.shape[1]
    n_r = c_right.shape[1]
    out = np.empty((n_aux, n_l, n_r), dtype=np.float64)
    if n_l == 0 or n_r == 0:
        return out
    bytes_per_p = max(1, 8 * n_ao * max(n_l, n_r))
    p_blk = max(1, min(n_aux, _STABILITY_CHUNK_BYTES // bytes_per_p))
    c_left_t = np.ascontiguousarray(c_left.T, dtype=np.float64)
    c_right_c = np.ascontiguousarray(c_right, dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        tmp = (b_tensor[p0:p1].reshape(bp * n_ao, n_ao) @ c_right_c).reshape(bp, n_ao, n_r)
        out[p0:p1] = np.matmul(c_left_t, tmp)
    return out


def _build_spin_mo_blocks(
    b_tensor: np.ndarray,
    mo_coeff: np.ndarray,
    n_occ: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(B_oo, B_ov, B_vv)`` MO RI blocks for one spin channel in bounded chunks."""

    c_occ = mo_coeff[:, :n_occ]
    c_virt = mo_coeff[:, n_occ:]
    b_oo = _transform_b_mo_block_chunked(b_tensor, c_occ, c_occ)
    b_ov = _transform_b_mo_block_chunked(b_tensor, c_occ, c_virt)
    b_vv = _transform_b_mo_block_chunked(b_tensor, c_virt, c_virt)
    return b_oo, b_ov, b_vv


def _admit_stability_mo_blocks(
    b_tensor: np.ndarray,
    channels: tuple[tuple[int, int], ...],
    coupled: PolarizableRHFResult | None = None,
) -> None:
    n_aux, n_ao, _ = b_tensor.shape
    active = tuple((occ, virt) for occ, virt in channels if occ and virt)
    half_row_bytes = 8 * n_ao * max(max(channel) for channel in active)
    # At most one transform chunk, including its output before the copy into
    # the persistent block. The Hessian action streams comparable RI slabs.
    scratch = 2 * min(n_aux * half_row_bytes, max(half_row_bytes, _STABILITY_CHUNK_BYTES))
    if coupled is not None:
        from mlx_atomistic.qc.polarizable_embedding import _dipole_response_bytes

        # The response factor stays. Its setup ends before the first transform chunk.
        ((occ, virt),) = active
        field = coupled.polarizable_field
        n_pol = field.n_polarizable
        setup = _dipole_response_bytes(field.n_sites, n_pol, "cpu") + 48 * virt * (n_ao + occ)
        scratch = 24 * n_pol * occ * virt + max(scratch, setup)
    _memory.admit_mo_blocks(
        active, exchange_aux=n_aux, transition_aux=n_aux, extra_bytes=scratch
    )


def _exchange_contractions_chunked(
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    x_ov: np.ndarray,
) -> np.ndarray:
    """Compute ``sum_{jb} ((ij|ab) + (ib|aj)) X[j, b]`` in bounded 64 MiB chunks."""

    n_aux, n_occ, n_virt = b_ov.shape
    out = np.zeros((n_occ, n_virt), dtype=np.float64)
    if n_occ == 0 or n_virt == 0:
        return out
    bytes_per_p = max(1, 8 * (n_occ * n_virt + n_virt * n_virt + n_occ * n_occ))
    p_blk = max(1, min(n_aux, _STABILITY_CHUNK_BYTES // bytes_per_p))
    x_c = np.ascontiguousarray(x_ov, dtype=np.float64)
    x_t = np.ascontiguousarray(x_ov.T, dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        # K1: sum_{p, j, b} B_oo[p, i, j] X[j, b] B_vv[p, a, b]
        t_pib = (b_oo[p0:p1].reshape(bp * n_occ, n_occ) @ x_c).reshape(bp, n_occ, n_virt)
        t_2d = np.ascontiguousarray(t_pib.transpose(1, 0, 2)).reshape(n_occ, bp * n_virt)
        # B_vv[p] is symmetric, so its natural layout serves as (b, a) without a copy.
        out += t_2d @ b_vv[p0:p1].reshape(bp * n_virt, n_virt)
        del t_pib, t_2d

        # K2: sum_{p, j, b} B_ov[p, i, b] X[j, b] B_ov[p, j, a]
        bov_2d = b_ov[p0:p1].reshape(bp * n_occ, n_virt)
        w_pij = (bov_2d @ x_t).reshape(bp, n_occ, n_occ)
        w_2d = np.ascontiguousarray(w_pij.transpose(1, 0, 2)).reshape(n_occ, bp * n_occ)
        out += w_2d @ bov_2d
        del w_pij, w_2d
    return out


def _channel_diagonal_components(
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact diagonal ``(ia|ia)`` and ``(ii|aa)`` arrays in bounded chunks."""

    n_aux, n_occ, n_virt = b_ov.shape
    j_diag = np.zeros((n_occ, n_virt), dtype=np.float64)
    k1_diag = np.zeros((n_occ, n_virt), dtype=np.float64)
    if n_occ == 0 or n_virt == 0:
        return j_diag, k1_diag
    bytes_per_p = max(1, 8 * (n_occ * n_virt + n_occ + n_virt))
    p_blk = max(1, min(n_aux, _STABILITY_CHUNK_BYTES // bytes_per_p))
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bov_blk = b_ov[p0:p1]
        j_diag += np.einsum("pia,pia->ia", bov_blk, bov_blk)
        oo_d = np.diagonal(b_oo[p0:p1], axis1=1, axis2=2)
        vv_d = np.diagonal(b_vv[p0:p1], axis1=1, axis2=2)
        k1_diag += oo_d.T @ vv_d
    return j_diag, k1_diag


def _make_rhf_channel_operator(
    eps_occ: np.ndarray,
    eps_virt: np.ndarray,
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    j_diag: np.ndarray,
    k1_diag: np.ndarray,
    channel: RHFStabilityChannel,
    response: np.ndarray | None = None,
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    n_aux, n_occ, n_virt = b_ov.shape
    n_dim = n_occ * n_virt
    delta_eps = eps_virt[None, :] - eps_occ[:, None]
    bov_flat = b_ov.reshape(n_aux, n_dim)

    if channel == "rhf_internal_singlet":
        # ((A + B) x)_{ia} = (eps_a - eps_i) x_{ia} + 4 (ia|jb) x_{jb}
        #                    - (ij|ab) x_{jb} - (ib|aj) x_{jb}
        diag = np.ascontiguousarray((delta_eps + 3.0 * j_diag - k1_diag).ravel(), dtype=np.float64)
        if response is not None:
            # The dipoles follow the total density and add -4 W^T W.
            diag -= 4.0 * np.einsum("ki,ki->i", response, response)

        def matvec(vec: np.ndarray) -> np.ndarray:
            x_flat = _as_real_f64_contiguous(vec, "vec")
            if x_flat.shape != (n_dim,):
                msg = f"vec must have shape ({n_dim},), got {x_flat.shape}"
                raise ValueError(msg)
            x_ov = x_flat.reshape(n_occ, n_virt)
            v_aux = bov_flat @ x_flat
            j_term = (v_aux @ bov_flat).reshape(n_occ, n_virt)
            k_sum = _exchange_contractions_chunked(b_oo, b_ov, b_vv, x_ov)
            out = delta_eps * x_ov + 4.0 * j_term - k_sum
            if response is not None:
                out -= 4.0 * ((response @ x_flat) @ response).reshape(n_occ, n_virt)
            return np.ascontiguousarray(out.ravel(), dtype=np.float64)

        return matvec, diag

    # rhf_to_uhf_triplet, where the total density has no first-order change and no response:
    # ((A - B) x)_{ia} = (eps_a - eps_i) x_{ia} - (ij|ab) x_{jb} - (ib|aj) x_{jb}
    diag = np.ascontiguousarray((delta_eps - j_diag - k1_diag).ravel(), dtype=np.float64)

    def matvec_triplet(vec: np.ndarray) -> np.ndarray:
        x_flat = _as_real_f64_contiguous(vec, "vec")
        if x_flat.shape != (n_dim,):
            msg = f"vec must have shape ({n_dim},), got {x_flat.shape}"
            raise ValueError(msg)
        x_ov = x_flat.reshape(n_occ, n_virt)
        k_sum = _exchange_contractions_chunked(b_oo, b_ov, b_vv, x_ov)
        out = delta_eps * x_ov - k_sum
        return np.ascontiguousarray(out.ravel(), dtype=np.float64)

    return matvec_triplet, diag


def _solve_stability_channel(
    matvec: Callable[[np.ndarray], np.ndarray],
    diag: np.ndarray,
    *,
    reference_kind: StabilityReferenceKind,
    stability_channel: StabilityChannel,
    n_roots: int,
    tol: float,
    stability_tol: float,
    max_iter: int,
) -> OrbitalStabilityResult:
    n_dim = int(diag.shape[0])
    if n_dim == 0:
        return OrbitalStabilityResult(
            reference_kind=reference_kind,
            stability_channel=stability_channel,
            lowest_eigenvalues=np.empty((0,), dtype=np.float64),
            min_eigenvalue=math.inf,
            is_stable=True,
            unstable_rotation_vector=None,
            converged=True,
            iterations=0,
            max_residual=0.0,
        )

    k_roots = min(n_roots, n_dim)
    evals, evecs, converged, iterations = davidson_eigensolver(
        matvec,
        diag,
        k_roots,
        tol=tol,
        max_iter=max_iter,
    )
    max_residual = 0.0
    negative_direction = None
    lowest_curvature = -stability_tol
    curvatures = np.empty(k_roots)
    symmetric = True
    orthogonal = np.allclose(evecs.T @ evecs, np.eye(k_roots), rtol=0, atol=1e-8)
    for idx in range(k_roots):
        vec_k = evecs[:, idx]
        length = float(np.linalg.norm(vec_k))
        if not np.isfinite(length) or length == 0.0:
            raise ValueError("invalid orbital stability vector")
        vec_k = vec_k / length
        action = matvec(vec_k)
        curvature = float(vec_k @ action)
        curvatures[idx] = curvature
        res_k = action - curvature * vec_k
        norm_k = float(np.linalg.norm(res_k))
        if not np.isfinite(norm_k):
            raise ValueError("non-finite orbital stability residual")
        max_residual = max(max_residual, norm_k)
        # A negative Rayleigh quotient witnesses an allowed descent direction
        # even when Davidson exhausted its budget before resolving the root.
        if symmetric and curvature < lowest_curvature:
            # A nonsymmetric action can have negative curvature even with
            # positive eigenvalues. Check reciprocity along the residual only
            # for an unresolved negative witness, off the converged path.
            if norm_k > tol:
                direction = res_k / norm_k
                reverse = float(vec_k @ matvec(direction))
                forward = float(direction @ action)
                if not math.isclose(reverse, forward, abs_tol=tol, rel_tol=1e-12):
                    symmetric = False
                    negative_direction = None
                    continue
            lowest_curvature = curvature
            negative_direction = vec_k

    converged = (
        converged and symmetric and orthogonal and max_residual <= tol
        and float(np.max(np.abs(curvatures - evals))) <= tol
    )
    curvatures.sort()
    rot_vec = None
    is_stable = True if converged else None
    if negative_direction is not None:
        is_stable = False
        rot_vec = _canonicalize_unit_vector(negative_direction)
    return OrbitalStabilityResult(
        reference_kind=reference_kind,
        stability_channel=stability_channel,
        lowest_eigenvalues=curvatures,
        min_eigenvalue=float(curvatures[0]),
        is_stable=is_stable,
        unstable_rotation_vector=rot_vec,
        converged=converged,
        iterations=iterations,
        max_residual=max_residual,
    )


def _require_rhf_reference(
    result: object, integrals: object
) -> tuple[RHFResult, PolarizableRHFResult | None]:
    """Return the converged RHF state, and the coupled result if its dipoles must follow."""

    ordinary = isinstance(result, RHFResult)
    rhf = result if ordinary else getattr(result, "rhf", None)
    if not isinstance(rhf, RHFResult):
        msg = (
            "rhf_result must be an RHFResult or a PolarizableRHFResult instance, "
            f"got {type(result).__name__}"
        )
        raise ValueError(msg)
    if ordinary and rhf.polarizable:
        raise ValueError(
            "the rhf of a polarizable result lacks the induced-dipole response. "
            "Pass the complete PolarizableRHFResult"
        )
    if ordinary and not rhf.converged:
        msg = "rhf_result must be converged before stability analysis"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    if ordinary:
        validate_scf_integrals_pair(rhf, integrals, check_aux_basis=True, context="rhf_result")
        return rhf, None
    return rhf, _require_coupled_state(result, integrals)


def _require_coupled_state(
    coupled: object, integrals: RIIntegrals
) -> PolarizableRHFResult | None:
    """Check a coupled state against the integrals. Return ``None`` without a dipole response."""

    from mlx_atomistic.qc.polarizable_embedding import (
        _DIRECT_SOLVE_MAX_SITES,
        PolarizableRHFResult,
        _require_coupled_reference,
        _solves_directly,
    )

    if not isinstance(coupled, PolarizableRHFResult):
        msg = f"rhf_result must be a PolarizableRHFResult, got {type(coupled).__name__}"
        raise ValueError(msg)
    _require_coupled_reference(coupled)
    rhf = coupled.rhf
    field = coupled.polarizable_field
    n_pol = field.n_polarizable
    if coupled.site_model_fingerprint is None:
        raise ValueError("rhf_result does not record its site model. Repeat the calculation")
    if n_pol and not _solves_directly(n_pol, coupled.dipole_backend):
        raise ValueError(
            "orbital stability with induced dipoles needs dipole_backend='cpu' and at most "
            f"{_DIRECT_SOLVE_MAX_SITES} polarizable sites. The iterative and FP32 dipole "
            f"solvers are not supported, got {coupled.dipole_backend!r} with {n_pol} sites"
        )
    precisions = (rhf.eri_precision, _scf_eri_precision(integrals))
    if rhf.backend_used == "mlx_fp32" or precisions != ("fp64", "fp64"):
        raise ValueError(
            "orbital stability with induced dipoles needs a float64 SCF and float64 integrals"
        )
    for name in (
        "geometry_fingerprint",
        "basis_fingerprint",
        "aux_basis_fingerprint",
        "electronic_embedding_fingerprint",
    ):
        if getattr(rhf, name) is None or getattr(integrals, name, None) is None:
            raise ValueError(f"rhf_result and integrals must both record {name}")
    validate_scf_integrals_pair(
        rhf,
        integrals,
        point_charges=field.to_point_charge_field(),
        check_embedding=True,
        check_aux_basis=True,
        context="rhf_result",
    )
    n_ao = integrals.n_ao
    tensor = coupled.electric_field_integrals
    shape = (field.n_sites, 3, n_ao, n_ao)
    if not isinstance(tensor, np.ndarray) or tensor.shape != shape or tensor.dtype != np.float64:
        raise ValueError("electric_field_integrals do not fit the sites and the orbital basis")
    return coupled if n_pol else None


def _orbital_response(
    coupled: PolarizableRHFResult | None, coefficients: np.ndarray, n_occ: int
) -> np.ndarray | None:
    if coupled is None:
        return None
    from mlx_atomistic.qc.polarizable_embedding import _orbital_response_factor

    return _orbital_response_factor(
        coupled.polarizable_field,
        coupled.electric_field_integrals,
        coefficients[:, :n_occ],
        coefficients[:, n_occ:],
    )


def build_rhf_stability_hvp(
    rhf_result: RHFResult | PolarizableRHFResult,
    integrals: RIIntegrals,
    *,
    channel: RHFStabilityChannel = "rhf_internal_singlet",
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    """Build a matrix-free RHF stability Hessian-vector product operator and diagonal.

    Under exponential orbital rotation ``C(t) = C @ expm(t * K)`` with
    ``K_{ia} = -K_{ai} = x_{ia}``, the energy curvature satisfies
    ``d^2 E_RHF / dt^2 = 4 * x^T M_singlet x`` for ``"rhf_internal_singlet"``
    (same alpha and beta rotation) and ``d^2 E_UHF / dt^2 = 4 * x^T M_triplet x``
    for ``"rhf_to_uhf_triplet"`` (opposite alpha and beta rotations).

    For a `PolarizableRHFResult` the energy at each rotation has its own relaxed
    dipoles. They add ``-4 G^T A^-1 G`` to ``M_singlet``. See
    `analyze_rhf_stability` for what such a result needs.

    Args:
        rhf_result: Converged closed-shell `RHFResult`, or the complete
            `PolarizableRHFResult` of a coupled calculation.
        integrals: Matching `RIIntegrals` container.
        channel: Stability channel, ``"rhf_internal_singlet"`` or
            ``"rhf_to_uhf_triplet"``. Defaults to ``"rhf_internal_singlet"``.

    Returns:
        Tuple ``(matvec, diag)`` where ``matvec`` maps a 1D float64 vector of
        length ``n_occ * n_virt`` to the matrix-free stability Hessian product
        and ``diag`` is the exact diagonal preconditioner vector.

    Raises:
        ValueError: If ``rhf_result`` is unconverged, or if ``rhf_result``,
            ``integrals``, or ``channel`` is invalid or mismatched. This
            includes integrals built with another SCF auxiliary basis, and a
            polarizable result with an unsupported dipole solver or precision.
        MemoryError: If the shared memory budget has no room for the orbital
            blocks and the dipole response. The one check precedes both.
    """

    if not isinstance(channel, str) or channel not in (
        "rhf_internal_singlet",
        "rhf_to_uhf_triplet",
    ):
        msg = (
            "channel must be 'rhf_internal_singlet' or 'rhf_to_uhf_triplet', "
            f"got {channel!r}"
        )
        raise ValueError(msg)
    rhf, coupled = _require_rhf_reference(rhf_result, integrals)
    if channel == "rhf_to_uhf_triplet":
        coupled = None  # This channel has no dipole response to prepare.

    n_occ = int(rhf.n_occ)
    n_mo = int(rhf.n_mo)
    n_virt = n_mo - n_occ
    if n_occ == 0 or n_virt == 0:
        empty = np.empty((0,), dtype=np.float64)

        def empty_matvec(vec: np.ndarray) -> np.ndarray:
            arr = _as_real_f64_contiguous(vec, "vec")
            if arr.shape != (0,):
                msg = f"vec must have shape (0,), got {arr.shape}"
                raise ValueError(msg)
            return np.empty((0,), dtype=np.float64)

        return empty_matvec, empty

    eps = np.asarray(rhf.orbital_energies, dtype=np.float64)
    coefficients = np.asarray(rhf.mo_coefficients, dtype=np.float64)
    _admit_stability_mo_blocks(integrals.b_tensor, ((n_occ, n_virt),), coupled)
    response = _orbital_response(coupled, coefficients, n_occ)
    b_oo, b_ov, b_vv = _build_spin_mo_blocks(integrals.b_tensor, coefficients, n_occ)
    j_diag, k1_diag = _channel_diagonal_components(b_oo, b_ov, b_vv)
    return _make_rhf_channel_operator(
        eps[:n_occ],
        eps[n_occ:],
        b_oo,
        b_ov,
        b_vv,
        j_diag,
        k1_diag,
        channel,
        response,
    )


def analyze_rhf_stability(
    rhf_result: RHFResult | PolarizableRHFResult,
    integrals: RIIntegrals,
    *,
    n_roots: int = 3,
    tol: float = 1e-7,
    stability_tol: float = 1e-5,
    max_iter: int = 200,
) -> dict[RHFStabilityChannel, OrbitalStabilityResult]:
    """Analyze closed-shell RHF internal singlet and RHF-to-UHF triplet stability.

    Transforms the RI ``B_oo``, ``B_ov``, and ``B_vv`` MO blocks once in
    bounded 64 MiB chunks and solves for the lowest eigenvalues of both the
    restricted real internal singlet stability Hessian and the spin-symmetry
    breaking RHF-to-UHF triplet stability Hessian via matrix-free Davidson.

    A `PolarizableRHFResult` is judged with dipoles that relax at every rotation.
    A state can then be unstable although its converged dipoles vanish and its
    Fock matrix equals that of fixed charges. The dipoles follow only the total
    density, so the triplet channel changes through the orbital energies alone.
    Such a result needs a float64 SCF, the direct dipole solver with
    ``dipole_backend="cpu"`` and at most 512 polarizable sites, and a recorded site
    model. The ``rhf`` of a coupled result alone is refused.

    Args:
        rhf_result: Converged closed-shell `RHFResult`, or the complete
            `PolarizableRHFResult` of a coupled calculation.
        integrals: Matching `RIIntegrals` container. For a polarizable result it
            includes the permanent charges, as from
            ``build_ri_integrals(..., point_charges=field.to_point_charge_field())``.
        n_roots: Maximum number of lowest eigenvalues to compute per channel.
            Clamped automatically to the rotation-space dimension. Defaults to
            ``3``.
        tol: Residual norm convergence tolerance for the Davidson eigensolver.
            Defaults to ``1e-7``.
        stability_tol: Negative curvature below ``-stability_tol`` establishes
            an instability even if the eigensolver has not converged.
            Defaults to ``1e-5``.
        max_iter: Maximum number of Davidson iterations per channel. Defaults
            to ``200``.

    Returns:
        Dictionary mapping ``"rhf_internal_singlet"`` and
        ``"rhf_to_uhf_triplet"`` to their respective `OrbitalStabilityResult`.

    Raises:
        ValueError: If ``rhf_result`` is unconverged, or if ``rhf_result``,
            ``integrals``, or solver parameters are invalid or mismatched. This
            includes integrals built with another SCF auxiliary basis, and a
            polarizable result with an unsupported dipole solver or precision.
        MemoryError: If the shared memory budget has no room for the orbital
            blocks and the dipole response. The one check precedes both.
    """

    n_roots_val = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    stab_tol_val = _require_nonneg_float(stability_tol, "stability_tol")
    max_iter_val = _require_pos_int(max_iter, "max_iter")
    rhf, coupled = _require_rhf_reference(rhf_result, integrals)

    n_occ = int(rhf.n_occ)
    n_mo = int(rhf.n_mo)
    n_virt = n_mo - n_occ
    if n_occ == 0 or n_virt == 0:
        empty = np.empty((0,), dtype=np.float64)
        return {
            "rhf_internal_singlet": OrbitalStabilityResult(
                reference_kind="rhf",
                stability_channel="rhf_internal_singlet",
                lowest_eigenvalues=empty,
                min_eigenvalue=math.inf,
                is_stable=True,
                unstable_rotation_vector=None,
                converged=True,
                iterations=0,
                max_residual=0.0,
            ),
            "rhf_to_uhf_triplet": OrbitalStabilityResult(
                reference_kind="rhf",
                stability_channel="rhf_to_uhf_triplet",
                lowest_eigenvalues=empty,
                min_eigenvalue=math.inf,
                is_stable=True,
                unstable_rotation_vector=None,
                converged=True,
                iterations=0,
                max_residual=0.0,
            ),
        }

    eps = np.asarray(rhf.orbital_energies, dtype=np.float64)
    eps_occ = eps[:n_occ]
    eps_virt = eps[n_occ:]
    coefficients = np.asarray(rhf.mo_coefficients, dtype=np.float64)
    _admit_stability_mo_blocks(integrals.b_tensor, ((n_occ, n_virt),), coupled)
    response = _orbital_response(coupled, coefficients, n_occ)
    b_oo, b_ov, b_vv = _build_spin_mo_blocks(integrals.b_tensor, coefficients, n_occ)
    j_diag, k1_diag = _channel_diagonal_components(b_oo, b_ov, b_vv)

    results: dict[RHFStabilityChannel, OrbitalStabilityResult] = {}
    channels: tuple[RHFStabilityChannel, RHFStabilityChannel] = (
        "rhf_internal_singlet",
        "rhf_to_uhf_triplet",
    )
    for chan in channels:
        matvec, diag = _make_rhf_channel_operator(
            eps_occ,
            eps_virt,
            b_oo,
            b_ov,
            b_vv,
            j_diag,
            k1_diag,
            chan,
            response,
        )
        results[chan] = _solve_stability_channel(
            matvec,
            diag,
            reference_kind="rhf",
            stability_channel=chan,
            n_roots=n_roots_val,
            tol=tol_val,
            stability_tol=stab_tol_val,
            max_iter=max_iter_val,
        )
    return results


def build_uhf_stability_hvp(
    uhf_result: UHFResult,
    integrals: RIIntegrals,
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    """Build a matrix-free real internal UHF stability Hessian-vector operator.

    Evaluates the coupled alpha/beta occupied-virtual orbital Hessian on
    concatenated rotation vectors ``[kappa_alpha.ravel(), kappa_beta.ravel()]``.
    Under ``C_s(t) = C_s @ expm(t * K_s)`` with ``(K_s)_{ia} = kappa_{s, ia}``,
    the UHF energy curvature satisfies ``d^2 E_UHF / dt^2 = 2 * kappa^T M kappa``.

    Args:
        uhf_result: Converged open-shell or broken-symmetry `UHFResult`.
        integrals: Matching `RIIntegrals` container.

    Returns:
        Tuple ``(matvec, diag)`` where ``matvec`` maps a 1D float64 vector of
        length ``n_occ_a * n_virt_a + n_occ_b * n_virt_b`` to the matrix-free
        UHF stability Hessian product and ``diag`` is the exact diagonal
        preconditioner vector.

    Raises:
        ValueError: If ``uhf_result`` is unconverged, or if ``uhf_result`` or
            ``integrals`` is invalid or mismatched. This
            includes integrals built with another SCF auxiliary basis.
    """

    if not isinstance(uhf_result, UHFResult):
        msg = f"uhf_result must be a UHFResult instance, got {type(uhf_result).__name__}"
        raise ValueError(msg)
    if not uhf_result.converged:
        msg = "uhf_result must be converged before stability analysis"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    validate_scf_integrals_pair(
        uhf_result, integrals, check_aux_basis=True, context="uhf_result"
    )

    n_mo = int(uhf_result.n_mo)
    n_occ_a = int(uhf_result.n_alpha)
    n_virt_a = n_mo - n_occ_a
    n_occ_b = int(uhf_result.n_beta)
    n_virt_b = n_mo - n_occ_b
    dim_a = n_occ_a * n_virt_a
    dim_b = n_occ_b * n_virt_b
    n_dim = dim_a + dim_b

    if n_dim == 0:
        empty = np.empty((0,), dtype=np.float64)

        def empty_matvec(vec: np.ndarray) -> np.ndarray:
            arr = _as_real_f64_contiguous(vec, "vec")
            if arr.shape != (0,):
                msg = f"vec must have shape (0,), got {arr.shape}"
                raise ValueError(msg)
            return np.empty((0,), dtype=np.float64)

        return empty_matvec, empty

    n_aux = integrals.n_aux
    b_tensor = integrals.b_tensor
    _admit_stability_mo_blocks(b_tensor, ((n_occ_a, n_virt_a), (n_occ_b, n_virt_b)))

    has_a = dim_a > 0
    has_b = dim_b > 0

    b_oo_a: np.ndarray | None = None
    b_ov_a: np.ndarray | None = None
    b_vv_a: np.ndarray | None = None
    bov_a_flat: np.ndarray | None = None
    delta_a: np.ndarray | None = None
    diag_parts: list[np.ndarray] = []

    if has_a:
        eps_a = np.asarray(uhf_result.mo_energies_alpha, dtype=np.float64)
        delta_a = eps_a[n_occ_a:][None, :] - eps_a[:n_occ_a, None]
        b_oo_a, b_ov_a, b_vv_a = _build_spin_mo_blocks(
            b_tensor,
            np.asarray(uhf_result.mo_coefficients_alpha, dtype=np.float64),
            n_occ_a,
        )
        bov_a_flat = b_ov_a.reshape(n_aux, dim_a)
        j_da, k1_da = _channel_diagonal_components(b_oo_a, b_ov_a, b_vv_a)
        diag_parts.append((delta_a + j_da - k1_da).ravel())

    b_oo_b: np.ndarray | None = None
    b_ov_b: np.ndarray | None = None
    b_vv_b: np.ndarray | None = None
    bov_b_flat: np.ndarray | None = None
    delta_b: np.ndarray | None = None

    if has_b:
        eps_b = np.asarray(uhf_result.mo_energies_beta, dtype=np.float64)
        delta_b = eps_b[n_occ_b:][None, :] - eps_b[:n_occ_b, None]
        b_oo_b, b_ov_b, b_vv_b = _build_spin_mo_blocks(
            b_tensor,
            np.asarray(uhf_result.mo_coefficients_beta, dtype=np.float64),
            n_occ_b,
        )
        bov_b_flat = b_ov_b.reshape(n_aux, dim_b)
        j_db, k1_db = _channel_diagonal_components(b_oo_b, b_ov_b, b_vv_b)
        diag_parts.append((delta_b + j_db - k1_db).ravel())

    diag = np.ascontiguousarray(np.concatenate(diag_parts), dtype=np.float64)

    def matvec(vec: np.ndarray) -> np.ndarray:
        x_flat = _as_real_f64_contiguous(vec, "vec")
        if x_flat.shape != (n_dim,):
            msg = f"vec must have shape ({n_dim},), got {x_flat.shape}"
            raise ValueError(msg)
        x_a_flat = x_flat[:dim_a]
        x_b_flat = x_flat[dim_a:]

        # Total Coulomb auxiliary vector couples alpha-alpha, beta-beta, and alpha-beta.
        v_tot = np.zeros(n_aux, dtype=np.float64)
        if has_a:
            assert bov_a_flat is not None
            v_tot += bov_a_flat @ x_a_flat
        if has_b:
            assert bov_b_flat is not None
            v_tot += bov_b_flat @ x_b_flat

        out_parts: list[np.ndarray] = []
        if has_a:
            assert (
                delta_a is not None
                and b_oo_a is not None
                and b_ov_a is not None
                and b_vv_a is not None
                and bov_a_flat is not None
            )
            x_a = x_a_flat.reshape(n_occ_a, n_virt_a)
            j_a = (v_tot @ bov_a_flat).reshape(n_occ_a, n_virt_a)
            k_a = _exchange_contractions_chunked(b_oo_a, b_ov_a, b_vv_a, x_a)
            sigma_a = delta_a * x_a + 2.0 * j_a - k_a
            out_parts.append(sigma_a.ravel())
        if has_b:
            assert (
                delta_b is not None
                and b_oo_b is not None
                and b_ov_b is not None
                and b_vv_b is not None
                and bov_b_flat is not None
            )
            x_b = x_b_flat.reshape(n_occ_b, n_virt_b)
            j_b = (v_tot @ bov_b_flat).reshape(n_occ_b, n_virt_b)
            k_b = _exchange_contractions_chunked(b_oo_b, b_ov_b, b_vv_b, x_b)
            sigma_b = delta_b * x_b + 2.0 * j_b - k_b
            out_parts.append(sigma_b.ravel())
        return np.ascontiguousarray(np.concatenate(out_parts), dtype=np.float64)

    return matvec, diag


def analyze_uhf_stability(
    uhf_result: UHFResult,
    integrals: RIIntegrals,
    *,
    n_roots: int = 3,
    tol: float = 1e-7,
    stability_tol: float = 1e-5,
    max_iter: int = 200,
) -> OrbitalStabilityResult:
    """Analyze real internal orbital stability of a UHF determinant.

    Evaluates the coupled alpha/beta occupied-virtual orbital stability Hessian
    matrix-free using bounded 64 MiB RI MO contractions and computes the lowest
    eigenvalues via block Davidson. Zero-dimension spin channels (such as
    ``n_beta == 0``) and completely filled shells (zero total rotation
    dimension) are handled cleanly.

    Args:
        uhf_result: Converged `UHFResult`.
        integrals: Matching `RIIntegrals` container.
        n_roots: Maximum number of lowest eigenvalues to compute. Clamped
            automatically to the total rotation-space dimension. Defaults to
            ``3``.
        tol: Residual norm convergence tolerance for the Davidson eigensolver.
            Defaults to ``1e-7``.
        stability_tol: Negative curvature below ``-stability_tol`` establishes
            an instability even if the eigensolver has not converged.
            Defaults to ``1e-5``.
        max_iter: Maximum number of Davidson iterations. Defaults to ``200``.

    Returns:
        Frozen `OrbitalStabilityResult` with ``reference_kind="uhf"`` and
        ``stability_channel="uhf_internal"``.

    Raises:
        ValueError: If ``uhf_result`` is unconverged, or if ``uhf_result``,
            ``integrals``, or solver parameters are invalid or mismatched. This
            includes integrals built with another SCF auxiliary basis.
    """

    n_roots_val = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    stab_tol_val = _require_nonneg_float(stability_tol, "stability_tol")
    max_iter_val = _require_pos_int(max_iter, "max_iter")

    matvec, diag = build_uhf_stability_hvp(uhf_result, integrals)
    return _solve_stability_channel(
        matvec,
        diag,
        reference_kind="uhf",
        stability_channel="uhf_internal",
        n_roots=n_roots_val,
        tol=tol_val,
        stability_tol=stab_tol_val,
        max_iter=max_iter_val,
    )


def analyze_rohf_stability(
    rohf_result: ROHFResult,
    integrals: RIIntegrals,
    *,
    n_roots: int = 3,
    tol: float = 1e-7,
    stability_tol: float = 1e-4,
    max_iter: int = 200,
) -> OrbitalStabilityResult:
    """Compute the lowest orbital Hessian eigenvalues of an ROHF state.

    `run_rohf` only searches briefly for a negative curvature. This function
    converges the lowest eigenvalues, which takes much longer. Use it to choose
    a reference state.

    The Hessian covers the closed-open, closed-virtual and open-virtual
    rotations together. For ``C(t) = C @ expm(t * K)``, the energy curvature is
    ``d^2 E / dt^2 = kappa^T H kappa``, where ``kappa`` holds the entries of
    ``K`` above the diagonal for these pairs, row by row. This is a factor of
    two larger than the convention of `build_uhf_stability_hvp`.

    Args:
        rohf_result: Converged `ROHFResult`.
        integrals: Matching `RIIntegrals` container.
        n_roots: Maximum number of lowest eigenvalues to compute. Defaults to
            ``3``.
        tol: Residual norm convergence tolerance for the Davidson eigensolver.
            Defaults to ``1e-7``.
        stability_tol: Nonnegative threshold below zero marking an eigenvalue
            unstable. Atoms and linear molecules can have zero eigenvalues, so
            it should not be zero. Defaults to ``1e-4``.
        max_iter: Maximum number of Davidson iterations. Defaults to ``200``.

    Returns:
        Frozen `OrbitalStabilityResult` with ``reference_kind="rohf"`` and
        ``stability_channel="rohf_internal"``.

    Raises:
        ValueError: If ``rohf_result`` is unconverged, or if ``rohf_result``,
            ``integrals``, or solver parameters are invalid or mismatched.
    """

    n_roots_val = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    stab_tol_val = _require_nonneg_float(stability_tol, "stability_tol")
    max_iter_val = _require_pos_int(max_iter, "max_iter")
    if not isinstance(rohf_result, ROHFResult):
        msg = f"rohf_result must be an ROHFResult instance, got {type(rohf_result).__name__}"
        raise ValueError(msg)
    if not rohf_result.converged:
        msg = "rohf_result must be converged before stability analysis"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    validate_scf_integrals_pair(
        rohf_result, integrals, check_aux_basis=True, context="rohf_result"
    )

    c_mo = rohf_result.mo_coefficients
    n_closed, n_alpha = rohf_result.n_closed, rohf_result.n_alpha
    n_ao, n_mo = c_mo.shape
    # ROHF forms Fock/rotation matrices and two half transforms per auxiliary
    # slab in the Hessian action. The AO factors are already resident.
    half_row_bytes = 16 * n_ao * n_alpha
    exchange = min(integrals.n_aux * half_row_bytes, max(half_row_bytes, _HOST_BUFFER_CAP_BYTES))
    scratch = 8 * (12 * n_mo**2 + 8 * n_ao**2 + 2 * n_ao * n_alpha)
    _admission.admit(additional_bytes=scratch + exchange)
    orbitals = np.arange(rohf_result.n_mo)
    occ = (orbitals < n_alpha).astype(np.float64) + (orbitals < n_closed)
    f_eff_mo = c_mo.T @ rohf_result.effective_fock @ c_mo
    gradient = 2.0 * f_eff_mo * (occ[None, :] - occ[:, None])
    focks = (rohf_result.fock_alpha, rohf_result.fock_beta)
    return _solve_stability_channel(
        build_rohf_hessian_product(
            c_mo, *focks, gradient, integrals.b_tensor, n_closed, n_alpha
        ),
        orbital_energy_differences(c_mo, *focks, n_closed, n_alpha),
        reference_kind="rohf",
        stability_channel="rohf_internal",
        n_roots=n_roots_val,
        tol=tol_val,
        stability_tol=stab_tol_val,
        max_iter=max_iter_val,
    )


def rotate_rohf_orbitals(
    rohf_result: ROHFResult, rotation_vector: np.ndarray, *, step_size: float = 0.25
) -> np.ndarray:
    """Rotate the orbitals of an ROHF state along a vector from `analyze_rohf_stability`.

    Pass the result to `run_rohf` as ``initial_mo_coefficients`` to look for a
    lower state. The energy can fall in one direction only, so also try the
    opposite sign of ``step_size``.

    Args:
        rohf_result: `ROHFResult` that the vector belongs to.
        rotation_vector: One real finite entry per closed-open, closed-virtual
            and open-virtual pair, in the order of `analyze_rohf_stability`.
        step_size: Finite real factor on the vector. Defaults to ``0.25``.

    Returns:
        S-orthonormal MO coefficients of shape ``(n_ao, n_mo)``.

    Raises:
        ValueError: If inputs have invalid types, shapes, or non-finite values.
    """

    if not isinstance(rohf_result, ROHFResult):
        msg = f"rohf_result must be an ROHFResult instance, got {type(rohf_result).__name__}"
        raise ValueError(msg)
    step = _require_finite_real_scalar(step_size, "step_size")
    vec = _as_real_f64_contiguous(rotation_vector, "rotation_vector")
    n_mo = rohf_result.n_mo
    pairs = rotation_pairs(n_mo, rohf_result.n_closed, rohf_result.n_alpha)
    if vec.shape != pairs[0].shape or not np.all(np.isfinite(vec)):
        msg = (
            f"rotation_vector must be a finite 1D real array of length {pairs[0].size}, "
            f"got shape {vec.shape}"
        )
        raise ValueError(msg)
    rotation = scipy.linalg.expm(rotation_matrix(step * vec, pairs, n_mo))
    return np.ascontiguousarray(rohf_result.mo_coefficients @ rotation, dtype=np.float64)


def _apply_expm_ov_rotation(
    mo_coeff: np.ndarray,
    kappa_ov: np.ndarray,
    n_occ: int,
    step_size: float,
) -> np.ndarray:
    n_mo = int(mo_coeff.shape[1])
    n_virt = n_mo - n_occ
    if n_occ == 0 or n_virt == 0 or step_size == 0.0:
        return np.array(mo_coeff, dtype=np.float64, copy=True, order="C")
    k_mat = np.zeros((n_mo, n_mo), dtype=np.float64)
    k_mat[:n_occ, n_occ:] = step_size * kappa_ov
    k_mat[n_occ:, :n_occ] = -step_size * kappa_ov.T
    u_rot = scipy.linalg.expm(k_mat)
    return np.ascontiguousarray(mo_coeff @ u_rot, dtype=np.float64)


def rotate_uhf_orbitals(
    uhf_result_or_rhf: UHFResult | RHFResult,
    rotation_vector: np.ndarray,
    *,
    step_size: float = 0.25,
    spin_opposite: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an exact unitary ``expm`` occupied-virtual MO rotation for UHF relaxation.

    Generates S-orthonormal alpha and beta MO coefficient matrices
    ``(c_alpha_new, c_beta_new)`` via ``C_s_new = C_s @ expm(step_size * K_s)``
    with skew-symmetric ``(K_s)_{ia} = -(K_s)_{ai} = kappa_{s, ia}``. For an
    `RHFResult` with a single-channel vector of length ``n_occ * n_virt``,
    ``spin_opposite=True`` rotates alpha by ``+step_size * K`` and beta by
    ``-step_size * K`` to break RHF-to-UHF triplet symmetry.

    Args:
        uhf_result_or_rhf: Converged `UHFResult` or `RHFResult`.
        rotation_vector: 1D real finite occupied-virtual rotation vector. For
            `UHFResult`, length must equal
            ``n_alpha * (n_mo - n_alpha) + n_beta * (n_mo - n_beta)``. For
            `RHFResult`, length must equal ``n_occ * n_virt`` (single channel)
            or ``2 * n_occ * n_virt`` (explicit alpha and beta blocks).
        step_size: Finite real scaling factor multiplying the skew-symmetric
            generator inside ``expm``. Defaults to ``0.25``.
        spin_opposite: When ``uhf_result_or_rhf`` is an `RHFResult` and
            ``rotation_vector`` has length ``n_occ * n_virt``, apply opposite
            rotations to alpha and beta spins when ``True`` (default) or
            identical restricted rotations when ``False``.

    Returns:
        Tuple ``(c_alpha_new, c_beta_new)`` of contiguous float64 MO
        coefficient matrices of shape ``(n_ao, n_mo)`` preserving
        S-orthonormality to machine precision.

    Raises:
        ValueError: If inputs have invalid types, shapes, or non-finite values.
    """

    step = _require_finite_real_scalar(step_size, "step_size")
    opp = _require_bool(spin_opposite, "spin_opposite")
    vec = _as_real_f64_contiguous(rotation_vector, "rotation_vector")
    if vec.ndim != 1 or not np.all(np.isfinite(vec)):
        msg = f"rotation_vector must be a finite 1D real array, got shape {vec.shape}"
        raise ValueError(msg)

    if isinstance(uhf_result_or_rhf, RHFResult):
        n_occ = int(uhf_result_or_rhf.n_occ)
        n_mo = int(uhf_result_or_rhf.n_mo)
        n_virt = n_mo - n_occ
        n_ov = n_occ * n_virt
        c_ref = np.asarray(uhf_result_or_rhf.mo_coefficients, dtype=np.float64)
        if vec.size == n_ov:
            kappa = vec.reshape(n_occ, n_virt)
            c_alpha_new = _apply_expm_ov_rotation(c_ref, kappa, n_occ, step)
            beta_step = -step if opp else step
            c_beta_new = _apply_expm_ov_rotation(c_ref, kappa, n_occ, beta_step)
            return c_alpha_new, c_beta_new
        if vec.size == 2 * n_ov:
            kappa_a = vec[:n_ov].reshape(n_occ, n_virt)
            kappa_b = vec[n_ov:].reshape(n_occ, n_virt)
            c_alpha_new = _apply_expm_ov_rotation(c_ref, kappa_a, n_occ, step)
            c_beta_new = _apply_expm_ov_rotation(c_ref, kappa_b, n_occ, step)
            return c_alpha_new, c_beta_new
        msg = (
            f"rotation_vector length ({vec.size}) for RHFResult must be "
            f"{n_ov} or {2 * n_ov}"
        )
        raise ValueError(msg)

    if isinstance(uhf_result_or_rhf, UHFResult):
        n_mo = int(uhf_result_or_rhf.n_mo)
        n_occ_a = int(uhf_result_or_rhf.n_alpha)
        n_virt_a = n_mo - n_occ_a
        n_occ_b = int(uhf_result_or_rhf.n_beta)
        n_virt_b = n_mo - n_occ_b
        dim_a = n_occ_a * n_virt_a
        dim_b = n_occ_b * n_virt_b
        expected_dim = dim_a + dim_b
        if vec.size != expected_dim:
            msg = (
                f"rotation_vector length ({vec.size}) for UHFResult must equal "
                f"{expected_dim} (alpha {dim_a} + beta {dim_b})"
            )
            raise ValueError(msg)
        kappa_a = vec[:dim_a].reshape(n_occ_a, n_virt_a)
        kappa_b = vec[dim_a:].reshape(n_occ_b, n_virt_b)
        c_alpha_new = _apply_expm_ov_rotation(
            np.asarray(uhf_result_or_rhf.mo_coefficients_alpha, dtype=np.float64),
            kappa_a,
            n_occ_a,
            step,
        )
        c_beta_new = _apply_expm_ov_rotation(
            np.asarray(uhf_result_or_rhf.mo_coefficients_beta, dtype=np.float64),
            kappa_b,
            n_occ_b,
            step,
        )
        return c_alpha_new, c_beta_new

    msg = (
        "uhf_result_or_rhf must be a UHFResult or RHFResult instance, "
        f"got {type(uhf_result_or_rhf).__name__}"
    )
    raise ValueError(msg)


def evaluate_spin_contamination_gate(
    scf_result: UHFResult | ROHFResult,
    *,
    max_s2_deviation: float = 0.05,
) -> SpinPurityGateResult:
    """Evaluate a spin-purity quality gate on an open-shell or broken-symmetry SCF result.

    Computes ``expected_s2 = 0.25 * (n_alpha - n_beta) * (n_alpha - n_beta + 2)``,
    verifies that ``observed_s2 >= expected_s2 - 1e-8``, and fails closed when
    ``abs(observed_s2 - expected_s2) > max_s2_deviation``.

    Args:
        scf_result: `UHFResult` or `ROHFResult` to inspect.
        max_s2_deviation: Nonnegative maximum allowed deviation between
            observed ``<S^2>`` and pure ``S(S + 1)``. Defaults to ``0.05``.

    Returns:
        Frozen `SpinPurityGateResult` containing expected and observed
        ``<S^2>``, absolute deviation, pass/fail status, and diagnostic reason.

    Raises:
        ValueError: If ``scf_result`` is neither `UHFResult` nor `ROHFResult`,
            ``max_s2_deviation`` is invalid, or ``observed_s2`` lies below
            ``expected_s2 - 1e-8``.
    """

    if isinstance(scf_result, ROHFResult):
        ref_kind: Literal["rohf", "uhf"] = "rohf"
    elif isinstance(scf_result, UHFResult):
        ref_kind = "uhf"
    else:
        msg = (
            "scf_result must be a UHFResult or ROHFResult instance, "
            f"got {type(scf_result).__name__}"
        )
        raise ValueError(msg)

    threshold = _require_nonneg_float(max_s2_deviation, "max_s2_deviation")
    n_alpha = _require_nonneg_int(scf_result.n_alpha, "n_alpha")
    n_beta = _require_nonneg_int(scf_result.n_beta, "n_beta")
    spin = n_alpha - n_beta
    if spin < 0:
        msg = f"n_alpha ({n_alpha}) must be at least n_beta ({n_beta})"
        raise ValueError(msg)

    expected_s2 = 0.25 * float(spin) * float(spin + 2)
    observed_s2 = _require_finite_real_scalar(scf_result.s_squared, "s_squared")
    if observed_s2 < expected_s2 - _S2_PHYSICAL_FLOOR_TOL:
        msg = (
            f"observed <S^2> ({observed_s2:.6f}) lies below physical minimum "
            f"S(S + 1) = {expected_s2:.6f} for spin = {spin}"
        )
        raise ValueError(msg)

    s2_deviation = abs(observed_s2 - expected_s2)
    passed = bool(s2_deviation <= threshold)
    s_val = 0.5 * float(spin)
    if passed:
        reason = (
            f"passed: {ref_kind.upper()} <S^2> = {observed_s2:.6f} matches pure "
            f"S = {s_val:.1f} expectation {expected_s2:.6f} with deviation "
            f"{s2_deviation:.6f} <= {threshold:.6f}"
        )
    else:
        reason = (
            f"failed: {ref_kind.upper()} <S^2> = {observed_s2:.6f} deviates from pure "
            f"S = {s_val:.1f} expectation {expected_s2:.6f} by {s2_deviation:.6f}, "
            f"exceeding threshold {threshold:.6f}"
        )

    return SpinPurityGateResult(
        reference_kind=ref_kind,
        n_alpha=n_alpha,
        n_beta=n_beta,
        spin=spin,
        expected_s2=expected_s2,
        observed_s2=observed_s2,
        s2_deviation=s2_deviation,
        max_s2_deviation=threshold,
        passed=passed,
        reason=reason,
    )
