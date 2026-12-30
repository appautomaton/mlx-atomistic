"""Periodic 3D Ewald electrostatics and compensated outer-sphere QM/MM embedding.

Bridges periodic classical MM trajectories and finite-basis molecular QM
solvers by evaluating the exact 3D periodic Ewald potential and electric field
over arbitrary orthorhombic or triclinic cells, then fitting zero-sum outer
Fibonacci-sphere reaction charges that reproduce the long-range periodic
potential inside the QM volume while preserving explicit near-field whole-group
electrostatics.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal

import mlx.core as mx
import numpy as np
import scipy.linalg
import scipy.special

from mlx_atomistic import _admission
from mlx_atomistic._nearest_image import prepare_cell, shortest_images
from mlx_atomistic.qc._backend import bounded_qc_cache
from mlx_atomistic.qc._ump2_metal import _gpu_gemm_fp32_nn, _gpu_gemm_fp32_nt
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import EmbeddingShell
from mlx_atomistic.qc.molecule import _validate_real_numeric_positions

__all__ = [
    "EwaldBackend",
    "EwaldPotentialResult",
    "PeriodicEmbeddingResult",
    "SurfaceBoundary",
    "build_periodic_compensated_embedding",
    "compute_periodic_ewald_potential",
]

EwaldBackend = Literal["cpu", "mlx_fp32"]
SurfaceBoundary = Literal["tinfoil", "vacuum"]

_EWALD_SCRATCH_CAP_BYTES: int = 64 << 20
_EWALD_METAL_CACHE_LIMIT_BYTES: int = 64 << 20
_COINCIDENT_TOL_BOHR: float = 1e-12
_COINCIDENT_TOL_SQ: float = _COINCIDENT_TOL_BOHR * _COINCIDENT_TOL_BOHR
_METAL_CLOSE_PAIR_SQ: float = 1e-10
_DISTANCE_POINTS_PER_BLOCK: int = 256
_N_HELD_OUT_PROBES: int = 72
_MIN_SURFACE_CHARGES: int = 32
_MIN_PROBE_MM_CLEARANCE_BOHR: float = 0.5
_GOLDEN_ANGLE: float = math.pi * (3.0 - math.sqrt(5.0))

# Deterministic orthogonal rotation used to keep held-out validation shells
# strictly disjoint from training Fibonacci shells.
_VAL_ROTATION: np.ndarray = np.asarray(
    (
        (0.36, -0.80, 0.48),
        (0.48, 0.60, 0.64),
        (-0.80, 0.00, 0.60),
    ),
    dtype=np.float64,
)


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        msg = f"{name} must be a bool, got {value!r}"
        raise ValueError(msg)
    return value


def _require_finite_real(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out):
        msg = f"{name} must be finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_pos_float(value: object, name: str) -> float:
    out = _require_finite_real(value, name)
    if out <= 0.0:
        msg = f"{name} must be positive and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_nonneg_float(value: object, name: str) -> float:
    out = _require_finite_real(value, name)
    if out < 0.0:
        msg = f"{name} must be nonnegative and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_int_at_least(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < minimum:
        msg = f"{name} must be at least {minimum}, got {out}"
        raise ValueError(msg)
    return out


def _as_real_f64_copy(value: object, name: str) -> np.ndarray:
    raw = _validate_real_numeric_positions(value, name)
    return np.array(raw, dtype=np.float64, copy=True, order="C")


def _validate_backend(backend: object) -> EwaldBackend:
    if not isinstance(backend, str) or backend not in ("cpu", "mlx_fp32"):
        msg = f"backend must be 'cpu' or 'mlx_fp32', got {backend!r}"
        raise ValueError(msg)
    return backend


def _validate_surface_boundary(surface_boundary: object) -> SurfaceBoundary:
    if not isinstance(surface_boundary, str) or surface_boundary not in ("tinfoil", "vacuum"):
        msg = f"surface_boundary must be 'tinfoil' or 'vacuum', got {surface_boundary!r}"
        raise ValueError(msg)
    return surface_boundary


def _declared_shape(value: object) -> tuple[int, ...]:
    """Return the shape of an array or the length of a sequence as ``(n,)`` without reading it."""

    shape = getattr(value, "shape", None)
    if shape is None:
        if isinstance(value, Sequence):
            return (len(value),)
        # Other objects have no size until NumPy has converted them.
        shape = np.shape(value)
    return tuple(int(size) for size in shape)


def _is_plain_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not hasattr(value, "shape")


def _count_coords(value: object, name: str) -> int:
    """Return the number of points, or refuse an array of another shape before it is copied."""

    shape = _declared_shape(value)
    if shape == (0,) or _is_plain_sequence(value) or (len(shape) == 2 and shape[1] == 3):
        return shape[0]
    msg = f"{name} must have shape (n, 3), got {shape}"
    raise ValueError(msg)


def _check_charge_count(value: object, expected_len: int, name: str) -> None:
    """Refuse charges of another length before they are copied."""

    shape = _declared_shape(value)
    if shape != (expected_len,):
        msg = f"{name} must have shape ({expected_len},), got {shape}"
        raise ValueError(msg)


def _validate_cell_bohr(
    cell_bohr: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    shape = _declared_shape(cell_bohr)
    if _is_plain_sequence(cell_bohr) and shape == (3,):
        rows = {_declared_shape(row) for row in cell_bohr}
        shape = (3, 3) if rows == {(3,)} else shape
    if shape != (3, 3):
        msg = f"cell_bohr must be a finite (3, 3) matrix, got shape {shape}"
        raise ValueError(msg)
    cell = _as_real_f64_copy(cell_bohr, "cell_bohr")
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
        msg = f"cell_bohr must be a finite (3, 3) matrix, got shape {cell.shape}"
        raise ValueError(msg)
    det = float(np.linalg.det(cell))
    if not math.isfinite(det) or abs(det) <= 1e-12:
        msg = f"cell_bohr must be non-singular with positive volume, got |det|={abs(det)!r}"
        raise ValueError(msg)
    try:
        inv_cell = np.linalg.inv(cell)
    except np.linalg.LinAlgError as exc:
        msg = "cell_bohr must be invertible"
        raise ValueError(msg) from exc
    if not np.all(np.isfinite(inv_cell)):
        msg = "cell_bohr inverse must be finite"
        raise ValueError(msg)
    return cell, np.ascontiguousarray(inv_cell, dtype=np.float64), abs(det)


def _validate_coords_2d(
    value: Sequence[Sequence[float]] | np.ndarray,
    name: str,
    *,
    allow_empty: bool = True,
) -> np.ndarray:
    _count_coords(value, name)
    if _is_plain_sequence(value) and any(_declared_shape(row) != (3,) for row in value):
        msg = f"{name} must have shape (n, 3), got a row of another length"
        raise ValueError(msg)
    arr = _as_real_f64_copy(value, name)
    if arr.ndim == 1 and arr.size == 0 and allow_empty:
        arr = np.empty((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        msg = f"{name} must have shape (n, 3), got {arr.shape}"
        raise ValueError(msg)
    if not allow_empty and arr.shape[0] == 0:
        msg = f"{name} must contain at least one point"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _validate_charges_1d(
    value: Sequence[float] | np.ndarray,
    expected_len: int,
    name: str,
) -> np.ndarray:
    _check_charge_count(value, expected_len, name)
    if _is_plain_sequence(value) and any(np.ndim(item) for item in value):
        msg = f"{name} must have shape ({expected_len},), got a nested sequence"
        raise ValueError(msg)
    arr = _as_real_f64_copy(value, name)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        msg = f"{name} must have shape ({expected_len},), got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _readonly_f64(array: np.ndarray, name: str) -> np.ndarray:
    out = np.array(array, dtype=np.float64, copy=True, order="C")
    if not np.all(np.isfinite(out)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class EwaldPotentialResult:
    """Immutable result of an exact 3D periodic Ewald potential and field evaluation.

    All array fields are defensively copied, C-contiguous, and marked read-only
    float64 arrays.

    Attributes:
        potential_ha_per_e: Electrostatic potential ``phi(r_p)`` at each probe
            point, shape ``(n_probes,)`` in Hartree per elementary charge.
        electric_field_ha_per_e_bohr: Electrostatic field ``-grad phi(r_p)`` at
            each probe point, shape ``(n_probes, 3)`` in Hartree / (e * Bohr).
        alpha_bohr_inv: Ewald splitting parameter ``alpha`` in ``Bohr^-1``.
        r_cut_bohr: Real-space spherical cutoff radius in Bohr.
        g_cut_bohr_inv: Reciprocal-space spherical cutoff in ``Bohr^-1``.
        surface_boundary: Macroscopic boundary condition, ``"tinfoil"`` or
            ``"vacuum"``.
        backend: Execution backend used, ``"cpu"`` or ``"mlx_fp32"``.
        n_real_shifts: Number of periodic image lattice shifts checked in real
            space.
        n_recip_vectors: Number of nonzero half-space reciprocal vectors ``G``
            included within ``g_cut_bohr_inv``.
        background_potential_ha_per_e: Uniform neutralizing background constant
            ``-pi * Q_tot / (alpha^2 * V)`` in Hartree / e.
    """

    potential_ha_per_e: np.ndarray
    electric_field_ha_per_e_bohr: np.ndarray
    alpha_bohr_inv: float
    r_cut_bohr: float
    g_cut_bohr_inv: float
    surface_boundary: SurfaceBoundary
    backend: EwaldBackend
    n_real_shifts: int
    n_recip_vectors: int
    background_potential_ha_per_e: float

    def __post_init__(self) -> None:
        phi = _readonly_f64(self.potential_ha_per_e, "potential_ha_per_e")
        if phi.ndim != 1:
            msg = f"potential_ha_per_e must be 1D, got shape {phi.shape}"
            raise ValueError(msg)
        e_field = _readonly_f64(
            self.electric_field_ha_per_e_bohr, "electric_field_ha_per_e_bohr"
        )
        if e_field.shape != (phi.shape[0], 3):
            msg = (
                f"electric_field_ha_per_e_bohr must have shape {(phi.shape[0], 3)}, "
                f"got {e_field.shape}"
            )
            raise ValueError(msg)
        object.__setattr__(self, "potential_ha_per_e", phi)
        object.__setattr__(self, "electric_field_ha_per_e_bohr", e_field)
        object.__setattr__(self, "alpha_bohr_inv", _require_pos_float(self.alpha_bohr_inv, "alpha"))
        object.__setattr__(self, "r_cut_bohr", _require_pos_float(self.r_cut_bohr, "r_cut"))
        object.__setattr__(
            self, "g_cut_bohr_inv", _require_pos_float(self.g_cut_bohr_inv, "g_cut")
        )
        object.__setattr__(
            self, "surface_boundary", _validate_surface_boundary(self.surface_boundary)
        )
        object.__setattr__(self, "backend", _validate_backend(self.backend))
        object.__setattr__(
            self, "n_real_shifts", _require_int_at_least(self.n_real_shifts, "n_real_shifts", 0)
        )
        object.__setattr__(
            self,
            "n_recip_vectors",
            _require_int_at_least(self.n_recip_vectors, "n_recip_vectors", 0),
        )
        bg = _require_finite_real(
            self.background_potential_ha_per_e, "background_potential_ha_per_e"
        )
        object.__setattr__(self, "background_potential_ha_per_e", bg)

    def __eq__(self, other: object) -> bool:
        """Compare two `EwaldPotentialResult` instances by exact value equality."""

        if not isinstance(other, EwaldPotentialResult):
            return NotImplemented
        return (
            self.alpha_bohr_inv == other.alpha_bohr_inv
            and self.r_cut_bohr == other.r_cut_bohr
            and self.g_cut_bohr_inv == other.g_cut_bohr_inv
            and self.surface_boundary == other.surface_boundary
            and self.backend == other.backend
            and self.n_real_shifts == other.n_real_shifts
            and self.n_recip_vectors == other.n_recip_vectors
            and self.background_potential_ha_per_e == other.background_potential_ha_per_e
            and np.array_equal(self.potential_ha_per_e, other.potential_ha_per_e)
            and np.array_equal(
                self.electric_field_ha_per_e_bohr, other.electric_field_ha_per_e_bohr
            )
        )


def _resolve_ewald_parameters(
    volume: float,
    n_mm: int,
    *,
    alpha: float | None,
    r_cut: float | None,
    g_cut: float | None,
    ewald_tol: float,
) -> tuple[float, float, float]:
    tol_val = _require_pos_float(ewald_tol, "ewald_tol")
    if tol_val >= 0.1:
        msg = f"ewald_tol must be strictly less than 0.1, got {tol_val!r}"
        raise ValueError(msg)
    eta = math.sqrt(-math.log(tol_val))
    if alpha is None:
        alpha_val = (math.sqrt(math.pi) / (volume ** (1.0 / 3.0))) * max(
            1.8, float(max(1, n_mm)) ** (1.0 / 6.0)
        )
    else:
        alpha_val = _require_pos_float(alpha, "alpha")

    r_cut_val = (eta + 0.35) / alpha_val if r_cut is None else _require_pos_float(r_cut, "r_cut")
    g_cut_val = (
        2.0 * alpha_val * (eta + 0.5) if g_cut is None else _require_pos_float(g_cut, "g_cut")
    )
    return alpha_val, r_cut_val, g_cut_val


def _real_index_limits(inv_cell: np.ndarray, r_cut: float) -> list[int]:
    """Return the largest image index along each cell vector within ``r_cut``."""

    heights = 1.0 / np.linalg.norm(inv_cell, axis=0)
    limits = [r_cut / float(height) + 0.5 for height in heights]
    if not all(map(math.isfinite, limits)):
        raise ValueError(f"r_cut is too large for the cell, got {r_cut!r}")
    return [math.ceil(limit) for limit in limits]


def _recip_index_limits(cell: np.ndarray, g_cut: float) -> list[int]:
    """Return the largest index of a reciprocal vector along each axis within ``g_cut``."""

    limits = [g_cut * float(length) / (2.0 * math.pi) for length in np.linalg.norm(cell, axis=1)]
    if not all(map(math.isfinite, limits)):
        raise ValueError(f"g_cut is too large for the cell, got {g_cut!r}")
    return [math.floor(limit) for limit in limits]


def _enumerate_real_shifts(
    cell: np.ndarray,
    inv_cell: np.ndarray,
    r_cut: float,
) -> np.ndarray:
    """Enumerate all periodic image shifts ``n @ H`` reachable within ``r_cut``."""

    axes = [np.arange(-m, m + 1, dtype=np.float64) for m in _real_index_limits(inv_cell, r_cut)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    int_shifts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    shifts = int_shifts @ cell
    # Any fractional base displacement in [-0.5, 0.5]^3 has norm <= half_diag.
    half_diag = 0.5 * float(np.sum(np.linalg.norm(cell, axis=1)))
    max_shift_norm = r_cut + half_diag + 1e-9
    keep = np.linalg.norm(shifts, axis=1) <= max_shift_norm
    return np.ascontiguousarray(shifts[keep], dtype=np.float64)


def _enumerate_half_recip_vectors(
    cell: np.ndarray,
    inv_cell: np.ndarray,
    g_cut: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate nonzero half-space reciprocal vectors ``0 < |G| <= g_cut``."""

    recip_basis = 2.0 * math.pi * inv_cell.T
    axes = [np.arange(-m, m + 1, dtype=np.int64) for m in _recip_index_limits(cell, g_cut)]
    mx0, mx1, mx2 = np.meshgrid(*axes, indexing="ij")
    m0 = mx0.ravel()
    m1 = mx1.ravel()
    m2 = mx2.ravel()
    half = (m0 > 0) | ((m0 == 0) & (m1 > 0)) | ((m0 == 0) & (m1 == 0) & (m2 > 0))
    if not np.any(half):
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64)
    m_half = np.column_stack((m0[half], m1[half], m2[half])).astype(np.float64)
    g_vecs = m_half @ recip_basis
    g2 = np.sum(g_vecs * g_vecs, axis=1)
    keep = g2 <= (g_cut * g_cut)
    return (
        np.ascontiguousarray(g_vecs[keep], dtype=np.float64),
        np.ascontiguousarray(g2[keep], dtype=np.float64),
    )


def _ewald_real_tile_cpu(
    base_disp: np.ndarray,
    q_sub: np.ndarray,
    shifts: np.ndarray,
    *,
    alpha: float,
    cutoff_sq: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate real-space Ewald potential and field for one ``(bp, bm)`` tile on CPU."""

    bp = int(base_disp.shape[0])
    phi_tile = np.zeros((bp,), dtype=np.float64)
    e_tile = np.zeros((bp, 3), dtype=np.float64)
    alpha_sq = alpha * alpha
    two_alpha_over_sqrt_pi = 2.0 * alpha / math.sqrt(math.pi)

    for shift in shifts:
        disp = base_disp + shift[None, None, :]
        r2 = np.sum(disp * disp, axis=2)
        coincident = r2 < _COINCIDENT_TOL_SQ
        if np.any(coincident):
            # Subtract the reciprocal-space self-Gaussian potential at r = 0 so
            # lattice-site (Madelung) evaluations remain exactly alpha-invariant.
            phi_tile -= two_alpha_over_sqrt_pi * (coincident.astype(np.float64) @ q_sub)
        within = (r2 <= cutoff_sq) & (~coincident)
        if not np.any(within):
            continue
        r2_safe = np.where(within, r2, 1.0)
        dist = np.sqrt(r2_safe)
        erfc_ar = scipy.special.erfc(alpha * dist)
        phi_kernel = np.where(within, erfc_ar / dist, 0.0)
        phi_tile += phi_kernel @ q_sub
        e_kernel = (
            np.where(
                within,
                erfc_ar / (r2_safe * dist)
                + two_alpha_over_sqrt_pi * np.exp(-alpha_sq * r2_safe) / r2_safe,
                0.0,
            )
            * q_sub[None, :]
        )
        e_tile += np.sum(e_kernel[:, :, None] * disp, axis=1)

    return phi_tile, e_tile


def _minimum_image_base_disp(
    p_sub: np.ndarray,
    mm_sub: np.ndarray,
    cell: np.ndarray,
    inv_cell: np.ndarray,
) -> np.ndarray:
    """Compute minimum-image displacements in fractional ``[-0.5, 0.5]^3`` cleanly."""

    raw_disp = p_sub[:, None, :] - mm_sub[None, :, :]
    frac = raw_disp @ inv_cell
    np.round(frac, out=frac)
    shift_cart = frac @ cell
    del frac
    raw_disp -= shift_cart
    return raw_disp


def _ewald_real_cpu(
    cell: np.ndarray,
    inv_cell: np.ndarray,
    mm_pos: np.ndarray,
    mm_q: np.ndarray,
    probes: np.ndarray,
    shifts: np.ndarray,
    *,
    alpha: float,
    r_cut: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate real-space Ewald potential and field in memory-bounded CPU float64."""

    n_probes = int(probes.shape[0])
    n_mm = int(mm_pos.shape[0])
    phi = np.zeros((n_probes,), dtype=np.float64)
    e_field = np.zeros((n_probes, 3), dtype=np.float64)
    cutoff_sq = r_cut * r_cut

    # Keep per-tile working set <= 64 MiB (budgeting 256 bytes per (probe, mm) pair).
    p_chunk = min(n_probes, 256)
    m_chunk = max(1, _EWALD_SCRATCH_CAP_BYTES // max(1, p_chunk * 256))
    for p0 in range(0, n_probes, p_chunk):
        p1 = min(n_probes, p0 + p_chunk)
        p_sub = probes[p0:p1]
        for m0 in range(0, n_mm, m_chunk):
            m1 = min(n_mm, m0 + m_chunk)
            base_disp = _minimum_image_base_disp(p_sub, mm_pos[m0:m1], cell, inv_cell)
            phi_blk, e_blk = _ewald_real_tile_cpu(
                base_disp,
                mm_q[m0:m1],
                shifts,
                alpha=alpha,
                cutoff_sq=cutoff_sq,
            )
            phi[p0:p1] += phi_blk
            e_field[p0:p1] += e_blk
    return phi, e_field


def _ewald_recip_cpu(
    cell: np.ndarray,
    inv_cell: np.ndarray,
    volume: float,
    mm_pos: np.ndarray,
    mm_q: np.ndarray,
    probes: np.ndarray,
    g_vecs: np.ndarray,
    g2: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate reciprocal-space Ewald potential and field in tiled CPU float64."""

    n_probes = int(probes.shape[0])
    n_mm = int(mm_pos.shape[0])
    n_g = int(g_vecs.shape[0])
    phi = np.zeros((n_probes,), dtype=np.float64)
    e_field = np.zeros((n_probes, 3), dtype=np.float64)
    if n_g == 0:
        return phi, e_field

    # Wrap coordinates modulo cell so trig arguments stay small with identical G . r mod 2*pi.
    mm_wrap = mm_pos - np.round(mm_pos @ inv_cell) @ cell
    p_wrap = probes - np.round(probes @ inv_cell) @ cell

    # Half-space symmetry doubles the (4 * pi / V) prefactor to (8 * pi / V).
    weights = (8.0 * math.pi / volume) * np.exp(-g2 / (4.0 * alpha * alpha)) / g2
    m_chunk = min(n_mm, 4096)
    p_chunk = min(n_probes, 1024)
    k_chunk = max(1, _EWALD_SCRATCH_CAP_BYTES // max(1, 32 * (m_chunk + p_chunk)))

    for k0 in range(0, n_g, k_chunk):
        k1 = min(n_g, k0 + k_chunk)
        k_sub = g_vecs[k0:k1]
        w_sub = weights[k0:k1]
        bk = k1 - k0

        cos_sum = np.zeros((bk,), dtype=np.float64)
        sin_sum = np.zeros((bk,), dtype=np.float64)
        for m0 in range(0, n_mm, m_chunk):
            m1 = min(n_mm, m0 + m_chunk)
            kr = k_sub @ mm_wrap[m0:m1].T
            q_sub = mm_q[m0:m1]
            cos_sum += np.cos(kr) @ q_sub
            sin_sum += np.sin(kr) @ q_sub

        wc = w_sub * cos_sum
        wd = w_sub * sin_sum
        for p0 in range(0, n_probes, p_chunk):
            p1 = min(n_probes, p0 + p_chunk)
            kp = p_wrap[p0:p1] @ k_sub.T
            cos_kp = np.cos(kp)
            sin_kp = np.sin(kp)
            phi[p0:p1] += cos_kp @ wc + sin_kp @ wd
            phase = sin_kp * wc[None, :] - cos_kp * wd[None, :]
            e_field[p0:p1] += phase @ k_sub

    return phi, e_field


def _metal_image_distance_bounds(
    shift_extents: np.ndarray, base_disp: np.ndarray
) -> np.ndarray:
    """Bound each shifted tile's squared distances from below in FP32.

    On the axis where the shift is largest, no displacement can cancel
    more than the largest absolute component in this tile. Rounding the
    extrema, difference and square as on the device keeps the bound
    conservative even at the cutoff. This also holds for skew cells.
    """

    extent = np.float32(max(-base_disp.min(), base_disp.max()))
    lower = shift_extents - extent
    np.maximum(lower, 0, out=lower)
    with np.errstate(over="ignore"):
        np.square(lower, out=lower)
    lower[~np.isfinite(lower)] = 0
    return lower


def _ewald_real_mlx_fp32(
    cell: np.ndarray,
    inv_cell: np.ndarray,
    mm_pos: np.ndarray,
    mm_q: np.ndarray,
    probes: np.ndarray,
    shifts: np.ndarray,
    *,
    alpha: float,
    r_cut: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate real-space Ewald potential and field on Metal GPU in tiled FP32.

    Caller must activate ``mx.stream(mx.gpu)`` and manage ``mx.set_cache_limit``.
    All 2D matrix products route through ``_gpu_gemm_fp32_nn`` to avoid Apple
    Silicon TF32 truncation. Any shift containing pairs closer than ``1e-5`` Bohr
    is evaluated in exact host float64 so singular or Madelung self-terms remain
    accurate.
    """

    n_probes = int(probes.shape[0])
    n_mm = int(mm_pos.shape[0])
    phi = np.zeros((n_probes,), dtype=np.float64)
    e_field = np.zeros((n_probes, 3), dtype=np.float64)

    cutoff_sq = r_cut * r_cut
    cutoff_sq_f32 = float(cutoff_sq)
    alpha_f32 = float(alpha)
    alpha_sq_f32 = float(alpha * alpha)
    two_alpha_over_sqrt_pi_f32 = float(2.0 * alpha / math.sqrt(math.pi))
    shift_extents = np.abs(shifts, dtype=np.float32).max(axis=1)
    # A close pair can require the FP64 self correction even for a smaller cutoff.
    check_radius_sq = max(float(np.float32(cutoff_sq)), _METAL_CLOSE_PAIR_SQ)
    shifts_gpu = mx.array(np.ascontiguousarray(shifts, dtype=np.float32), dtype=mx.float32)
    mx.eval(shifts_gpu)

    # Cap combined host + FP32 GPU tile scratch strictly within 64 MiB.
    p_chunk = min(n_probes, 256)
    m_chunk = max(1, _EWALD_SCRATCH_CAP_BYTES // max(1, p_chunk * 256))

    for p0 in range(0, n_probes, p_chunk):
        p1 = min(n_probes, p0 + p_chunk)
        bp = p1 - p0
        p_sub = probes[p0:p1]
        for m0 in range(0, n_mm, m_chunk):
            m1 = min(n_mm, m0 + m_chunk)
            base_disp_f64 = _minimum_image_base_disp(p_sub, mm_pos[m0:m1], cell, inv_cell)
            q_sub_f64 = mm_q[m0:m1]

            base_disp_gpu = mx.array(
                np.ascontiguousarray(base_disp_f64, dtype=np.float32), dtype=mx.float32
            )
            q_col_gpu = mx.array(
                np.ascontiguousarray(q_sub_f64[:, None], dtype=np.float32), dtype=mx.float32
            )
            q_row_gpu = q_col_gpu[:, 0][None, :]
            phi_acc = mx.zeros((bp,), dtype=mx.float32)
            e_acc = mx.zeros((bp, 3), dtype=mx.float32)

            bounds = _metal_image_distance_bounds(shift_extents, base_disp_f64)
            for s_idx, lower in enumerate(bounds):
                if lower > check_radius_sq:
                    continue
                disp = base_disp_gpu + shifts_gpu[s_idx][None, None, :]
                r2 = mx.sum(disp * disp, axis=2)
                if lower <= _METAL_CLOSE_PAIR_SQ and mx.any(r2 < _METAL_CLOSE_PAIR_SQ).item():
                    phi_c, e_c = _ewald_real_tile_cpu(
                        base_disp_f64,
                        q_sub_f64,
                        shifts[s_idx : s_idx + 1],
                        alpha=alpha,
                        cutoff_sq=cutoff_sq,
                    )
                    phi[p0:p1] += phi_c
                    e_field[p0:p1] += e_c
                    continue

                within = r2 <= cutoff_sq_f32
                safe_r2 = mx.where(within, mx.maximum(r2, _METAL_CLOSE_PAIR_SQ), 1.0)
                dist = mx.sqrt(safe_r2)
                erfc_val = 1.0 - mx.erf(alpha_f32 * dist)
                phi_kernel = mx.where(within, erfc_val / dist, 0.0)
                phi_acc = phi_acc + _gpu_gemm_fp32_nn(phi_kernel, q_col_gpu)[:, 0]

                e_kernel = (
                    mx.where(
                        within,
                        erfc_val / (safe_r2 * dist)
                        + two_alpha_over_sqrt_pi_f32
                        * mx.exp(-alpha_sq_f32 * safe_r2)
                        / safe_r2,
                        0.0,
                    )
                    * q_row_gpu
                )
                e_acc = e_acc + mx.sum(e_kernel[:, :, None] * disp, axis=1)
                mx.eval(phi_acc, e_acc)

            phi[p0:p1] += np.asarray(phi_acc, dtype=np.float64)
            e_field[p0:p1] += np.asarray(e_acc, dtype=np.float64)

    return phi, e_field


def _ewald_recip_mlx_fp32(
    cell: np.ndarray,
    inv_cell: np.ndarray,
    volume: float,
    mm_pos: np.ndarray,
    mm_q: np.ndarray,
    probes: np.ndarray,
    g_vecs: np.ndarray,
    g2: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate reciprocal-space Ewald sums on Metal GPU using IEEE FP32 GEMMs.

    Caller must activate ``mx.stream(mx.gpu)`` and manage ``mx.set_cache_limit``.
    All 2D contractions route through ``_gpu_gemm_fp32_nn`` and
    ``_gpu_gemm_fp32_nt`` so Apple Silicon never applies TF32 truncation.
    """

    n_probes = int(probes.shape[0])
    n_mm = int(mm_pos.shape[0])
    n_g = int(g_vecs.shape[0])
    phi = np.zeros((n_probes,), dtype=np.float64)
    e_field = np.zeros((n_probes, 3), dtype=np.float64)
    if n_g == 0:
        return phi, e_field

    mm_wrap = mm_pos - np.round(mm_pos @ inv_cell) @ cell
    p_wrap = probes - np.round(probes @ inv_cell) @ cell
    weights = (8.0 * math.pi / volume) * np.exp(-g2 / (4.0 * alpha * alpha)) / g2

    m_chunk = min(n_mm, 4096)
    p_chunk = min(n_probes, 1024)
    k_chunk = max(1, _EWALD_SCRATCH_CAP_BYTES // max(1, 32 * (m_chunk + p_chunk)))

    mm_wrap_f32 = np.ascontiguousarray(mm_wrap, dtype=np.float32)
    mm_q_f32 = np.ascontiguousarray(mm_q[:, None], dtype=np.float32)
    p_wrap_f32 = np.ascontiguousarray(p_wrap, dtype=np.float32)

    for k0 in range(0, n_g, k_chunk):
        k1 = min(n_g, k0 + k_chunk)
        bk = k1 - k0
        k_sub_gpu = mx.array(
            np.ascontiguousarray(g_vecs[k0:k1], dtype=np.float32),
            dtype=mx.float32,
        )
        w_sub_gpu = mx.array(
            np.ascontiguousarray(weights[k0:k1, None], dtype=np.float32), dtype=mx.float32
        )

        cos_sum = mx.zeros((bk, 1), dtype=mx.float32)
        sin_sum = mx.zeros((bk, 1), dtype=mx.float32)
        for m0 in range(0, n_mm, m_chunk):
            m1 = min(n_mm, m0 + m_chunk)
            pos_j_gpu = mx.array(mm_wrap_f32[m0:m1], dtype=mx.float32)
            q_j_gpu = mx.array(mm_q_f32[m0:m1], dtype=mx.float32)
            kr = _gpu_gemm_fp32_nt(k_sub_gpu, pos_j_gpu)
            cos_sum = cos_sum + _gpu_gemm_fp32_nn(mx.cos(kr), q_j_gpu)
            sin_sum = sin_sum + _gpu_gemm_fp32_nn(mx.sin(kr), q_j_gpu)
            mx.eval(cos_sum, sin_sum)

        wc = w_sub_gpu * cos_sum  # (bk, 1)
        wd = w_sub_gpu * sin_sum  # (bk, 1)
        wc_row = wc[:, 0][None, :]
        wd_row = wd[:, 0][None, :]

        for p0 in range(0, n_probes, p_chunk):
            p1 = min(n_probes, p0 + p_chunk)
            p_sub_gpu = mx.array(p_wrap_f32[p0:p1], dtype=mx.float32)
            kp = _gpu_gemm_fp32_nt(p_sub_gpu, k_sub_gpu)
            cos_kp = mx.cos(kp)
            sin_kp = mx.sin(kp)
            phi_blk = (
                _gpu_gemm_fp32_nn(cos_kp, wc) + _gpu_gemm_fp32_nn(sin_kp, wd)
            )[:, 0]
            phase = sin_kp * wc_row - cos_kp * wd_row
            e_blk = _gpu_gemm_fp32_nn(phase, k_sub_gpu)
            mx.eval(phi_blk, e_blk)
            phi[p0:p1] += np.asarray(phi_blk, dtype=np.float64)
            e_field[p0:p1] += np.asarray(e_blk, dtype=np.float64)

    return phi, e_field


def _block_pairs(n_targets: int, n_sources: int, bytes_per_pair: int) -> int:
    """Return the largest number of pairs in one block of a loop with the scratch limit."""

    return min(min(n_targets, 256) * n_sources, _EWALD_SCRATCH_CAP_BYTES // bytes_per_pair)


def _ewald_bytes(
    n_mm: int,
    n_probes: int,
    *,
    real_limits: Sequence[int],
    recip_limits: Sequence[int],
    backend: EwaldBackend,
) -> int:
    """Forecast an Ewald solve from Python integers, without its inputs."""

    # Potential and field of both sums, their total and the read-only copies.
    result = 160 * n_probes + 40 * n_mm + 65_536
    if n_mm == 0 or n_probes == 0:
        return result
    n_shifts = math.prod(2 * limit + 1 for limit in real_limits)
    n_waves = math.prod(2 * limit + 1 for limit in recip_limits)
    # Both grids are built in full before the cutoff removes points. The kept images stay while
    # the waves are listed, and at most half of the waves are kept.
    listing = max(144 * n_shifts, 24 * n_shifts + 96 * n_waves)
    kept = 24 * n_shifts + 16 * n_waves
    real = 256 * _block_pairs(n_probes, n_mm, 256)
    m_chunk, p_chunk = min(n_mm, 4096), min(n_probes, 1024)
    k_chunk = min(n_waves // 2, max(1, _EWALD_SCRATCH_CAP_BYTES // (32 * (m_chunk + p_chunk))))
    recip = 96 * (n_mm + n_probes) + 16 * n_waves + k_chunk * (24 * m_chunk + 48 * p_chunk + 64)
    metal = 0
    if backend == "mlx_fp32":
        # Single precision copies of the inputs and lists, and the idle buffers that MLX keeps.
        metal = 32 * (n_mm + n_probes) + kept + _EWALD_METAL_CACHE_LIMIT_BYTES
        # The three absolute shift components and their maximum also cover the tile bounds.
        metal += 16 * n_shifts
    return max(listing, kept + max(real, recip)) + metal + result


def compute_periodic_ewald_potential(
    cell_bohr: Sequence[Sequence[float]] | np.ndarray,
    mm_positions_bohr: Sequence[Sequence[float]] | np.ndarray,
    mm_charges: Sequence[float] | np.ndarray,
    probe_positions_bohr: Sequence[Sequence[float]] | np.ndarray,
    *,
    alpha: float | None = None,
    r_cut: float | None = None,
    g_cut: float | None = None,
    ewald_tol: float = 1e-12,
    surface_boundary: SurfaceBoundary = "tinfoil",
    backend: EwaldBackend = "cpu",
) -> EwaldPotentialResult:
    """Compute the exact 3D periodic Ewald electrostatic potential and field.

    Evaluates the periodic lattice sum for an arbitrary orthorhombic or
    triclinic cell with row-vector lattice matrix ``cell_bohr`` in Bohr:

    - Real-space sum ``sum_{j, n} q_j erfc(alpha * r) / r`` within ``r_cut``.
      If a probe coincides with a charge (``r < 1e-12`` Bohr, for example on a
      crystal lattice site), the singular ``r = 0`` image is skipped and the
      self-Gaussian correction ``-2 * alpha * q_j / sqrt(pi)`` is applied so
      lattice-site Madelung potentials remain exact and ``alpha``-invariant.
    - Reciprocal-space sum ``(4 * pi / V) sum_{G != 0} exp(-|G|^2 / (4 alpha^2))
      / |G|^2 * Re[exp(i G . r_p) S^*(G)]`` for ``0 < |G| <= g_cut``.
    - Neutralizing uniform background plasma term
      ``-pi * sum(q_j) / (alpha^2 * V)``. Non-neutral periodic cells carry an
      isotropic quadratic background curvature ``O(|Q_mm| r^2 / V)`` in their
      potential.
    - Macroscopic surface boundary term: zero for ``"tinfoil"`` (conducting
      boundary) and ``+(4 * pi / (3 * V)) * (r_p . M_cell)`` for potential
      (with field ``-(4 * pi / (3 * V)) * M_cell``, corresponding to cell
      dipole energy ``(2 * pi / (3 * V)) * |M_cell|^2``) for ``"vacuum"``.
      Note that the ``"vacuum"`` dipole term is origin-dependent whenever
      ``sum(mm_charges) != 0``.

    Args:
        cell_bohr: Non-singular ``(3, 3)`` row-vector periodic cell matrix in
            Bohr.
        mm_positions_bohr: Periodic MM point-charge coordinates of shape
            ``(n_mm, 3)`` in Bohr.
        mm_charges: MM point charges of shape ``(n_mm,)`` in elementary charge
            units ``e``.
        probe_positions_bohr: Target probe coordinates of shape
            ``(n_probes, 3)`` in Bohr.
        alpha: Optional Ewald splitting parameter in ``Bohr^-1``. Derived from
            cell volume and ``n_mm`` when ``None``.
        r_cut: Optional real-space spherical cutoff in Bohr. Derived from
            ``alpha`` and ``ewald_tol`` when ``None``.
        g_cut: Optional reciprocal-space spherical cutoff in ``Bohr^-1``.
            Derived from ``alpha`` and ``ewald_tol`` when ``None``.
        ewald_tol: Target convergence tolerance used when deriving default
            ``r_cut`` or ``g_cut``. Defaults to ``1e-12``.
        surface_boundary: Macroscopic surface boundary condition, ``"tinfoil"``
            or ``"vacuum"``. Defaults to ``"tinfoil"``.
        backend: Execution backend, ``"cpu"`` (float64 baseline) or
            ``"mlx_fp32"`` (explicit Metal GPU FP32 batched slabs using
            ``_gpu_gemm_fp32_nn`` and ``_gpu_gemm_fp32_nt``). Defaults to
            ``"cpu"``.

    Returns:
        Frozen `EwaldPotentialResult` containing ``potential_ha_per_e``,
        ``electric_field_ha_per_e_bohr``, and Ewald diagnostic metadata.

    Raises:
        ValueError: If cell, coordinates, charges, cutoffs, tolerance, boundary
            mode, or backend are invalid.
        RuntimeError: If ``backend="mlx_fp32"`` is requested without an
            available Apple Silicon Metal GPU.
        MemoryError: If the shared memory budget refuses the lattice sums. The
            request is made before the coordinates are read.
    """

    backend_val = _validate_backend(backend)
    boundary_val = _validate_surface_boundary(surface_boundary)
    cell, inv_cell, volume = _validate_cell_bohr(cell_bohr)
    n_mm = _count_coords(mm_positions_bohr, "mm_positions_bohr")
    _check_charge_count(mm_charges, n_mm, "mm_charges")
    n_probes = _count_coords(probe_positions_bohr, "probe_positions_bohr")
    parameters = _resolve_ewald_parameters(
        volume, n_mm, alpha=alpha, r_cut=r_cut, g_cut=g_cut, ewald_tol=ewald_tol
    )
    _require_metal(backend_val)
    # Converting an input takes one copy to read it and one to keep it.
    _admission.admit(
        additional_bytes=72 * n_mm
        + 56 * n_probes
        + _ewald_bytes(
            n_mm,
            n_probes,
            real_limits=_real_index_limits(inv_cell, parameters[1]),
            recip_limits=_recip_index_limits(cell, parameters[2]),
            backend=backend_val,
        )
    )
    mm_pos = _validate_coords_2d(mm_positions_bohr, "mm_positions_bohr", allow_empty=True)
    mm_q = _validate_charges_1d(mm_charges, int(mm_pos.shape[0]), "mm_charges")
    probes = _validate_coords_2d(probe_positions_bohr, "probe_positions_bohr", allow_empty=True)
    return _solve_ewald(
        cell,
        inv_cell,
        volume,
        mm_pos,
        mm_q,
        probes,
        parameters=parameters,
        boundary_val=boundary_val,
        backend_val=backend_val,
    )


def _require_metal(backend: EwaldBackend) -> None:
    if backend == "mlx_fp32" and not mx.metal.is_available():
        msg = "periodic Ewald backend='mlx_fp32' requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)


def _solve_ewald(
    cell: np.ndarray,
    inv_cell: np.ndarray,
    volume: float,
    mm_pos: np.ndarray,
    mm_q: np.ndarray,
    probes: np.ndarray,
    *,
    parameters: tuple[float, float, float],
    boundary_val: SurfaceBoundary,
    backend_val: EwaldBackend,
) -> EwaldPotentialResult:
    """Evaluate the lattice sums for checked inputs, whose caller has reserved the memory."""

    alpha_val, r_cut_val, g_cut_val = parameters
    n_probes = int(probes.shape[0])
    n_mm = int(mm_pos.shape[0])
    q_tot = math.fsum(mm_q.tolist()) if n_mm > 0 else 0.0
    phi_bg = -math.pi * q_tot / (alpha_val * alpha_val * volume)

    if n_probes == 0 or n_mm == 0:
        return EwaldPotentialResult(
            potential_ha_per_e=np.zeros((n_probes,), dtype=np.float64),
            electric_field_ha_per_e_bohr=np.zeros((n_probes, 3), dtype=np.float64),
            alpha_bohr_inv=alpha_val,
            r_cut_bohr=r_cut_val,
            g_cut_bohr_inv=g_cut_val,
            surface_boundary=boundary_val,
            backend=backend_val,
            n_real_shifts=0,
            n_recip_vectors=0,
            background_potential_ha_per_e=phi_bg,
        )

    shifts = _enumerate_real_shifts(cell, inv_cell, r_cut_val)
    g_vecs, g2 = _enumerate_half_recip_vectors(cell, inv_cell, g_cut_val)

    if backend_val == "mlx_fp32":
        with bounded_qc_cache(_EWALD_METAL_CACHE_LIMIT_BYTES), mx.stream(mx.gpu):
            phi_real, e_real = _ewald_real_mlx_fp32(
                cell,
                inv_cell,
                mm_pos,
                mm_q,
                probes,
                shifts,
                alpha=alpha_val,
                r_cut=r_cut_val,
            )
            phi_recip, e_recip = _ewald_recip_mlx_fp32(
                cell,
                inv_cell,
                volume,
                mm_pos,
                mm_q,
                probes,
                g_vecs,
                g2,
                alpha=alpha_val,
            )
    else:
        phi_real, e_real = _ewald_real_cpu(
            cell,
            inv_cell,
            mm_pos,
            mm_q,
            probes,
            shifts,
            alpha=alpha_val,
            r_cut=r_cut_val,
        )
        phi_recip, e_recip = _ewald_recip_cpu(
            cell,
            inv_cell,
            volume,
            mm_pos,
            mm_q,
            probes,
            g_vecs,
            g2,
            alpha=alpha_val,
        )

    phi = phi_real + phi_recip + phi_bg
    e_field = e_real + e_recip

    if boundary_val == "vacuum":
        m_cell = mm_q @ mm_pos
        surf_pref = 4.0 * math.pi / (3.0 * volume)
        phi = phi + surf_pref * (probes @ m_cell)
        e_field = e_field - surf_pref * m_cell[None, :]

    return EwaldPotentialResult(
        potential_ha_per_e=phi,
        electric_field_ha_per_e_bohr=e_field,
        alpha_bohr_inv=alpha_val,
        r_cut_bohr=r_cut_val,
        g_cut_bohr_inv=g_cut_val,
        surface_boundary=boundary_val,
        backend=backend_val,
        n_real_shifts=int(shifts.shape[0]),
        n_recip_vectors=int(g_vecs.shape[0]),
        background_potential_ha_per_e=phi_bg,
    )


def _finite_coulomb_potential(
    probes_bohr: np.ndarray,
    coords_bohr: np.ndarray,
    charges: np.ndarray,
) -> np.ndarray:
    """Compute finite-cluster Coulomb potential ``sum_j q_j / |r_p - R_j|``."""

    n_probes = int(probes_bohr.shape[0])
    n_charges = int(coords_bohr.shape[0])
    phi = np.zeros((n_probes,), dtype=np.float64)
    if n_probes == 0 or n_charges == 0:
        return phi

    p_chunk = min(n_probes, 256)
    m_chunk = max(1, _EWALD_SCRATCH_CAP_BYTES // max(1, p_chunk * 64))
    for p0 in range(0, n_probes, p_chunk):
        p1 = min(n_probes, p0 + p_chunk)
        p_sub = probes_bohr[p0:p1]
        for m0 in range(0, n_charges, m_chunk):
            m1 = min(n_charges, m0 + m_chunk)
            disp = p_sub[:, None, :] - coords_bohr[None, m0:m1, :]
            dists = np.linalg.norm(disp, axis=2)
            if np.any(dists < _COINCIDENT_TOL_BOHR):
                msg = "probe point coincides with a finite point charge"
                raise ValueError(msg)
            phi[p0:p1] += (1.0 / dists) @ charges[m0:m1]
    return phi


def _fibonacci_sphere_unit_vectors(
    n_points: int,
    *,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Generate deterministic Fibonacci-sphere unit vectors of shape ``(n, 3)``."""

    idx = np.arange(n_points, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / float(n_points)
    rho = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = _GOLDEN_ANGLE * (idx + phase_offset)
    return np.ascontiguousarray(
        np.column_stack((rho * np.cos(theta), rho * np.sin(theta), z)),
        dtype=np.float64,
    )


def _zero_sum_orthonormal_basis(dim: int) -> np.ndarray:
    """Return an exact ``(dim, dim - 1)`` orthonormal basis for ``1^T q = 0``."""

    inv_sqrt_m = 1.0 / math.sqrt(float(dim))
    v = np.full((dim,), inv_sqrt_m, dtype=np.float64)
    v[0] += 1.0
    beta = 1.0 / (1.0 + inv_sqrt_m)
    # Columns 1..dim-1 of Householder matrix H = I - beta * v v^T span 1^perp.
    eye_tail = np.eye(dim, dtype=np.float64)[:, 1:]
    return np.ascontiguousarray(eye_tail - beta * np.outer(v, v[1:]), dtype=np.float64)


def _min_distance_to_mm(
    points: np.ndarray,
    near_coords: np.ndarray,
    box_mm_pos: np.ndarray,
    basis: np.ndarray,
    inverse: np.ndarray,
) -> np.ndarray:
    """Return the distance from each point to the nearest MM atom.

    ``near_coords`` are taken as they are and ``box_mm_pos`` with all periodic images.
    ``basis`` and ``inverse`` come from `prepare_cell`, so the result does not depend on the
    vectors that describe the lattice.
    """

    nearest = np.full((points.shape[0],), np.inf, dtype=np.float64)

    def scan(
        rows: np.ndarray,
        sources: np.ndarray,
        displacements: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> None:
        for p0 in range(0, rows.size, _DISTANCE_POINTS_PER_BLOCK):
            block = rows[p0 : p0 + _DISTANCE_POINTS_PER_BLOCK]
            m_chunk = max(1, _EWALD_SCRATCH_CAP_BYTES // (block.size * 128))
            for m0 in range(0, sources.shape[0], m_chunk):
                vectors = displacements(points[block], sources[m0 : m0 + m_chunk])
                closest = np.min(np.linalg.norm(vectors, axis=2), axis=1)
                nearest[block] = np.minimum(nearest[block], closest)

    every_point = np.arange(points.shape[0])
    scan(every_point, near_coords, lambda p, m: p[:, None, :] - m[None, :, :])
    scan(every_point, box_mm_pos, lambda p, m: _minimum_image_base_disp(p, m, basis, inverse))
    # An image closer than half the smallest cell height has fractional coordinates below 1/2,
    # so rounding has found it. Only points without a neighbor in that range need the search.
    half_height = 0.5 / float(np.max(np.linalg.norm(inverse, axis=0)))
    scan(
        np.flatnonzero(nearest > half_height),
        box_mm_pos,
        lambda p, m: shortest_images(p[:, None, :] - m[None, :, :], basis, inverse),
    )
    return nearest


def _svd_bytes(n_rows: int, n_columns: int) -> int:
    """Forecast a thin decomposition with SciPy.

    The input is copied. The workspace follows the documented need of LAPACK's ``gesdd`` with
    blocks of 64. A library may choose a larger block.
    """

    rank = min(n_rows, n_columns)
    vectors = n_rows * n_columns + (n_rows + n_columns) * rank
    return 8 * (vectors + 5 * rank * rank + 64 * (n_rows + n_columns) + 16 * rank)


def _fit_bytes(n_train: int, n_surface: int, *, preserve_charge: bool) -> int:
    """Forecast the distance matrix, the decomposition and the solution of the surface fit."""

    elements = n_train * n_surface
    if preserve_charge:
        # Distances, their inverse, the centered matrix and its product with the zero-sum basis.
        solve = 40 * elements + 40 * n_surface * n_surface + _svd_bytes(n_train, n_surface - 1)
    else:
        solve = 24 * elements + _svd_bytes(n_train, n_surface)
    return max(80 * elements, solve)


def _embedding_bytes(
    *,
    n_qm: int,
    n_box: int,
    n_near: int,
    n_surface: int,
    n_shell_probes: int,
    preserve_charge: bool,
    ewald_bytes: Callable[[int], int],
) -> int:
    """Forecast a whole fit from Python integers, with its lattice sums at all probes."""

    n_train = n_qm + 1 + n_shell_probes
    n_held_out = max(_N_HELD_OUT_PROBES, n_qm)
    n_probes = n_train + n_held_out
    inputs = 72 * n_box + 56 * n_qm
    points = 192 * n_probes
    pairs = _block_pairs(max(n_shell_probes, _N_HELD_OUT_PROBES), max(n_box, n_near), 128)
    # The search of 27 cells holds a table for up to 4096 pairs.
    distances = 128 * pairs + 1800 * min(pairs, 4096)
    coulomb = 96 * max(_block_pairs(n_probes, n_near, 64), _block_pairs(n_held_out, n_surface, 64))
    fit = _fit_bytes(n_train, n_surface, preserve_charge=preserve_charge)
    result = 192 * (n_near + n_surface)
    return inputs + points + max(distances, ewald_bytes(n_probes), coulomb, fit) + result


@dataclass(frozen=True)
class PeriodicEmbeddingResult:
    """Immutable periodic-compensated QM/MM point-charge embedding result.

    Combines the explicit near-field `EmbeddingShell` charges with outer-sphere
    auxiliary charges fitted to reproduce the exact 3D periodic Ewald potential
    throughout the QM volume. All numerical arrays are defensively copied,
    C-contiguous, and read-only float64.

    Attributes:
        compensated_field: `PointChargeField` concatenating the explicit
            near-field MM charges and the outer-sphere periodic reaction
            charges, directly consumable by all `mlx_atomistic.qc` solvers.
        near_field: Original explicit near-field `PointChargeField`.
        surface_coords_bohr: Read-only float64 outer Fibonacci-sphere
            coordinates of shape ``(n_surface_charges, 3)`` in Bohr.
        surface_charges: Read-only float64 fitted outer-sphere charges of shape
            ``(n_surface_charges,)`` in elementary charge units ``e``.
        potential_offset_ha_per_e: Uniform gauge potential offset ``delta_phi_0``
            in Hartree/e not represented by zero-sum surface charges. For a QM
            state of net charge ``Q_qm``, the constant periodic energy shift is
            ``Q_qm * potential_offset_ha_per_e``.
        rms_potential_error_ha_per_e: RMS potential reproduction error in
            Hartree/e across held-out interior QM validation probes.
        max_abs_potential_error_ha_per_e: Maximum absolute potential error in
            Hartree/e across held-out interior QM validation probes.
        uncompensated_rms_error_ha_per_e: RMS long-range potential error in
            Hartree/e of the uncompensated finite near shell across the same
            held-out validation probes (mean-centered when
            ``preserve_shell_net_charge=True`` so only physical potential
            anisotropy is measured).
        qm_center_bohr: Read-only float64 centroid of the QM region in Bohr,
            shape ``(3,)``.
        surface_radius_bohr: Radius of the auxiliary outer charge sphere in
            Bohr.
        probe_radius_bohr: Maximum radius of the interior QM probe region in
            Bohr.
        preserve_shell_net_charge: Whether exact ``sum(surface_charges) == 0``
            was enforced to preserve the explicit shell net charge.
        n_near_charges: Number of explicit near-field MM charges.
        n_surface_charges: Number of auxiliary outer-sphere charges.
        ewald_alpha_bohr_inv: Ewald splitting parameter used in ``Bohr^-1``.
        surface_boundary: Macroscopic Ewald boundary condition used.
        backend: Execution backend used for Ewald reference evaluation.
    """

    compensated_field: PointChargeField
    near_field: PointChargeField
    surface_coords_bohr: np.ndarray
    surface_charges: np.ndarray
    potential_offset_ha_per_e: float
    rms_potential_error_ha_per_e: float
    max_abs_potential_error_ha_per_e: float
    uncompensated_rms_error_ha_per_e: float
    qm_center_bohr: np.ndarray
    surface_radius_bohr: float
    probe_radius_bohr: float
    preserve_shell_net_charge: bool
    n_near_charges: int
    n_surface_charges: int
    ewald_alpha_bohr_inv: float
    surface_boundary: SurfaceBoundary
    backend: EwaldBackend

    def __post_init__(self) -> None:
        if not isinstance(self.compensated_field, PointChargeField):
            msg = "compensated_field must be a PointChargeField"
            raise ValueError(msg)
        if not isinstance(self.near_field, PointChargeField):
            msg = "near_field must be a PointChargeField"
            raise ValueError(msg)
        surf_coords = _readonly_f64(self.surface_coords_bohr, "surface_coords_bohr")
        surf_q = _readonly_f64(self.surface_charges, "surface_charges")
        center = _readonly_f64(self.qm_center_bohr, "qm_center_bohr")
        if surf_coords.ndim != 2 or surf_coords.shape[1] != 3:
            msg = f"surface_coords_bohr must have shape (n_surf, 3), got {surf_coords.shape}"
            raise ValueError(msg)
        if surf_q.shape != (surf_coords.shape[0],):
            msg = f"surface_charges must have shape {(surf_coords.shape[0],)}, got {surf_q.shape}"
            raise ValueError(msg)
        if center.shape != (3,):
            msg = f"qm_center_bohr must have shape (3,), got {center.shape}"
            raise ValueError(msg)

        pot_offset = _require_finite_real(
            self.potential_offset_ha_per_e, "potential_offset_ha_per_e"
        )
        rms_err = _require_nonneg_float(
            self.rms_potential_error_ha_per_e, "rms_potential_error_ha_per_e"
        )
        max_err = _require_nonneg_float(
            self.max_abs_potential_error_ha_per_e, "max_abs_potential_error_ha_per_e"
        )
        uncomp_err = _require_nonneg_float(
            self.uncompensated_rms_error_ha_per_e, "uncompensated_rms_error_ha_per_e"
        )
        surf_r = _require_pos_float(self.surface_radius_bohr, "surface_radius_bohr")
        probe_r = _require_pos_float(self.probe_radius_bohr, "probe_radius_bohr")
        n_near = _require_int_at_least(self.n_near_charges, "n_near_charges", 0)
        n_surf = _require_int_at_least(self.n_surface_charges, "n_surface_charges", 0)
        ewald_alpha = _require_pos_float(self.ewald_alpha_bohr_inv, "ewald_alpha_bohr_inv")
        preserve_q = _require_bool(self.preserve_shell_net_charge, "preserve_shell_net_charge")
        boundary_val = _validate_surface_boundary(self.surface_boundary)
        backend_val = _validate_backend(self.backend)

        if n_near != self.near_field.n_charges:
            msg = (
                f"n_near_charges ({n_near}) must match near_field.n_charges "
                f"({self.near_field.n_charges})"
            )
            raise ValueError(msg)
        if n_surf != surf_coords.shape[0]:
            msg = (
                f"n_surface_charges ({n_surf}) must match surface_coords_bohr rows "
                f"({surf_coords.shape[0]})"
            )
            raise ValueError(msg)
        if self.compensated_field.n_charges != n_near + n_surf:
            msg = (
                f"compensated_field.n_charges ({self.compensated_field.n_charges}) must equal "
                f"n_near_charges + n_surface_charges ({n_near + n_surf})"
            )
            raise ValueError(msg)

        object.__setattr__(self, "surface_coords_bohr", surf_coords)
        object.__setattr__(self, "surface_charges", surf_q)
        object.__setattr__(self, "qm_center_bohr", center)
        object.__setattr__(self, "potential_offset_ha_per_e", pot_offset)
        object.__setattr__(self, "rms_potential_error_ha_per_e", rms_err)
        object.__setattr__(self, "max_abs_potential_error_ha_per_e", max_err)
        object.__setattr__(self, "uncompensated_rms_error_ha_per_e", uncomp_err)
        object.__setattr__(self, "surface_radius_bohr", surf_r)
        object.__setattr__(self, "probe_radius_bohr", probe_r)
        object.__setattr__(self, "preserve_shell_net_charge", preserve_q)
        object.__setattr__(self, "n_near_charges", n_near)
        object.__setattr__(self, "n_surface_charges", n_surf)
        object.__setattr__(self, "ewald_alpha_bohr_inv", ewald_alpha)
        object.__setattr__(self, "surface_boundary", boundary_val)
        object.__setattr__(self, "backend", backend_val)

    def __eq__(self, other: object) -> bool:
        """Compare two `PeriodicEmbeddingResult` instances by exact value equality."""

        if not isinstance(other, PeriodicEmbeddingResult):
            return NotImplemented
        return (
            self.compensated_field == other.compensated_field
            and self.near_field == other.near_field
            and self.potential_offset_ha_per_e == other.potential_offset_ha_per_e
            and self.rms_potential_error_ha_per_e == other.rms_potential_error_ha_per_e
            and self.max_abs_potential_error_ha_per_e == other.max_abs_potential_error_ha_per_e
            and self.uncompensated_rms_error_ha_per_e == other.uncompensated_rms_error_ha_per_e
            and self.surface_radius_bohr == other.surface_radius_bohr
            and self.probe_radius_bohr == other.probe_radius_bohr
            and self.preserve_shell_net_charge == other.preserve_shell_net_charge
            and self.n_near_charges == other.n_near_charges
            and self.n_surface_charges == other.n_surface_charges
            and self.ewald_alpha_bohr_inv == other.ewald_alpha_bohr_inv
            and self.surface_boundary == other.surface_boundary
            and self.backend == other.backend
            and np.array_equal(self.surface_coords_bohr, other.surface_coords_bohr)
            and np.array_equal(self.surface_charges, other.surface_charges)
            and np.array_equal(self.qm_center_bohr, other.qm_center_bohr)
        )

    def energy_offset_ha(self, qm_charge: int | float) -> float:
        """Return the constant periodic gauge energy correction in Hartree.

        Evaluates ``qm_charge * potential_offset_ha_per_e`` for a QM state of
        net charge ``qm_charge`` in elementary charge units ``e``.

        Args:
            qm_charge: Net charge of the QM subsystem in elementary charge
                units ``e``.

        Returns:
            Constant energy offset in Hartree.

        Raises:
            ValueError: If ``qm_charge`` is not a finite real number.
        """

        q_val = _require_finite_real(qm_charge, "qm_charge")
        return q_val * self.potential_offset_ha_per_e


def build_periodic_compensated_embedding(
    qm_positions_bohr: Sequence[Sequence[float]] | np.ndarray,
    near_shell: EmbeddingShell,
    cell_bohr: Sequence[Sequence[float]] | np.ndarray,
    box_mm_positions_bohr: Sequence[Sequence[float]] | np.ndarray,
    box_mm_charges: Sequence[float] | np.ndarray,
    *,
    n_surface_charges: int = 64,
    surface_radius_bohr: float | None = None,
    surface_margin_bohr: float = 2.0,
    r_probe_max_bohr: float | None = None,
    n_probe_points: int | None = None,
    preserve_shell_net_charge: bool = True,
    regularization: float = 1e-8,
    alpha: float | None = None,
    r_cut: float | None = None,
    g_cut: float | None = None,
    ewald_tol: float = 1e-12,
    surface_boundary: SurfaceBoundary = "tinfoil",
    backend: EwaldBackend = "cpu",
) -> PeriodicEmbeddingResult:
    """Build a periodic-compensated QM/MM `PointChargeField` around ``near_shell``.

    Preserves every explicit near-field MM coordinate and charge from
    ``near_shell`` and appends ``n_surface_charges`` deterministic
    Fibonacci-sphere auxiliary charges outside the near shell. The auxiliary
    charges are fitted via Tikhonov/SVD-regularized constrained least squares
    to match the long-range periodic residual potential
    ``delta_phi(r) = phi_ewald(r) - phi_near_shell(r)`` inside the QM volume,
    subject to exact ``sum(surface_charges) == 0`` when
    ``preserve_shell_net_charge=True``. When the periodic MM box carries a
    nonzero net charge ``Q_mm = sum(box_mm_charges) != 0``, the neutralizing
    Ewald background plasma contributes a non-harmonic isotropic quadratic
    curvature floor ``O(|Q_mm| r_probe^2 / V)`` that exterior point charges
    cannot cancel, and ``surface_boundary="vacuum"`` is origin-dependent.

    Args:
        qm_positions_bohr: QM nuclear coordinates of shape ``(n_qm, 3)`` in
            Bohr.
        near_shell: Selected explicit near-field `EmbeddingShell` from
            `select_embedding_shell`.
        cell_bohr: Non-singular ``(3, 3)`` row-vector periodic cell matrix in
            Bohr.
        box_mm_positions_bohr: Full periodic-box MM atom coordinates of shape
            ``(n_box_mm, 3)`` in Bohr (with QM atoms already excluded).
        box_mm_charges: Full periodic-box MM charges of shape ``(n_box_mm,)``
            in elementary charge units ``e``.
        n_surface_charges: Number of auxiliary outer Fibonacci-sphere charges
            (must be at least ``32``). Defaults to ``64``.
        surface_radius_bohr: Optional explicit outer sphere radius in Bohr
            centered on the QM centroid. Must exceed both the probe radius and
            the maximum near-shell radius. Defaults to
            ``max(max_shell_radius, r_probe_max_bohr) + surface_margin_bohr``.
        surface_margin_bohr: Margin in Bohr added beyond the near-field shell
            when deriving ``surface_radius_bohr``. Defaults to ``2.0``.
        r_probe_max_bohr: Optional maximum radius in Bohr of the concentric
            interior QM probe shells. Derived automatically from the QM extent
            and nearest MM cavity distance when ``None``. Periodic atoms count
            with their nearest image, whichever vectors describe the cell.
        n_probe_points: Optional number of concentric-shell probe points (in
            addition to ``qm_positions_bohr``). Defaults to
            ``max(3 * n_surface_charges, 192)``.
        preserve_shell_net_charge: When ``True``, enforce exact
            ``sum(surface_charges) == 0`` and record the constant gauge offset
            in ``potential_offset_ha_per_e``. When ``False``, allow surface
            charges to absorb the constant offset as well. Defaults to ``True``.
        regularization: Relative SVD Tikhonov damping factor ``reg`` giving
            ridge weight ``(reg * sigma_max)^2``. Defaults to ``1e-8``.
        alpha: Optional Ewald splitting parameter in ``Bohr^-1``.
        r_cut: Optional real-space Ewald cutoff in Bohr.
        g_cut: Optional reciprocal-space Ewald cutoff in ``Bohr^-1``.
        ewald_tol: Target Ewald convergence tolerance. Defaults to ``1e-12``.
        surface_boundary: Macroscopic Ewald boundary condition, ``"tinfoil"``
            or ``"vacuum"``. Defaults to ``"tinfoil"``.
        backend: Execution backend for Ewald reference evaluation, ``"cpu"`` or
            ``"mlx_fp32"``. Defaults to ``"cpu"``.

    Returns:
        Frozen `PeriodicEmbeddingResult` with the augmented `PointChargeField`,
        fitted outer-sphere charges, exact gauge offset, and held-out interior
        QM potential error diagnostics.

    Raises:
        ValueError: If any geometric, shell, periodic cell, regularization, or
            Ewald parameter is invalid, or if the cell vectors are too skewed to
            find the nearest image in float64.
        RuntimeError: If ``backend="mlx_fp32"`` is requested without an
            available Apple Silicon Metal GPU.
        MemoryError: If the shared memory budget refuses the fit. One request
            covers the lattice sums and the fit before the coordinates are read.
    """

    if not isinstance(near_shell, EmbeddingShell):
        msg = f"near_shell must be an EmbeddingShell, got {type(near_shell).__name__}"
        raise ValueError(msg)
    cell, inv_cell, volume = _validate_cell_bohr(cell_bohr)
    # Distances to the periodic atoms use compact vectors of the same lattice.
    basis, inverse = prepare_cell(cell)

    n_surf = _require_int_at_least(n_surface_charges, "n_surface_charges", _MIN_SURFACE_CHARGES)
    margin = _require_pos_float(surface_margin_bohr, "surface_margin_bohr")
    preserve_q = _require_bool(preserve_shell_net_charge, "preserve_shell_net_charge")
    reg = _require_nonneg_float(regularization, "regularization")
    boundary_val = _validate_surface_boundary(surface_boundary)
    backend_val = _validate_backend(backend)
    if n_probe_points is None:
        n_outer = max(2 * n_surf, 128)
        n_inner = max(n_surf, 64)
    else:
        n_total_shell = _require_int_at_least(n_probe_points, "n_probe_points", n_surf + 8)
        n_outer = (2 * n_total_shell) // 3
        n_inner = n_total_shell - n_outer

    n_qm = _count_coords(qm_positions_bohr, "qm_positions_bohr")
    n_box = _count_coords(box_mm_positions_bohr, "box_mm_positions_bohr")
    _check_charge_count(box_mm_charges, n_box, "box_mm_charges")
    parameters = _resolve_ewald_parameters(
        volume, n_box, alpha=alpha, r_cut=r_cut, g_cut=g_cut, ewald_tol=ewald_tol
    )
    _require_metal(backend_val)
    _admission.admit(
        additional_bytes=_embedding_bytes(
            n_qm=n_qm,
            n_box=n_box,
            n_near=near_shell.field.n_charges,
            n_surface=n_surf,
            n_shell_probes=n_outer + n_inner,
            preserve_charge=preserve_q,
            ewald_bytes=partial(
                _ewald_bytes,
                n_box,
                real_limits=_real_index_limits(inv_cell, parameters[1]),
                recip_limits=_recip_index_limits(cell, parameters[2]),
                backend=backend_val,
            ),
        )
    )
    qm_pos = _validate_coords_2d(qm_positions_bohr, "qm_positions_bohr", allow_empty=False)
    box_pos = _validate_coords_2d(box_mm_positions_bohr, "box_mm_positions_bohr", allow_empty=True)
    box_q = _validate_charges_1d(box_mm_charges, int(box_pos.shape[0]), "box_mm_charges")

    qm_center = np.mean(qm_pos, axis=0)
    r_qm = float(np.max(np.linalg.norm(qm_pos - qm_center[None, :], axis=1)))
    near_field = near_shell.field
    near_coords = near_field.coords_bohr
    near_charges = near_field.charges
    max_shell_radius = (
        float(np.max(np.linalg.norm(near_coords - qm_center[None, :], axis=1)))
        if near_coords.shape[0] > 0
        else r_qm
    )

    d_min_mm = float(
        _min_distance_to_mm(qm_center[None, :], near_coords, box_pos, basis, inverse)[0]
    )
    if r_probe_max_bohr is not None:
        probe_radius = _require_pos_float(r_probe_max_bohr, "r_probe_max_bohr")
    elif math.isfinite(d_min_mm):
        target = max(r_qm + 1.0, 0.5 * d_min_mm)
        if d_min_mm > r_qm + 0.5:
            probe_radius = min(target, 0.75 * d_min_mm)
        else:
            probe_radius = max(r_qm, 0.5 * d_min_mm, 1.0)
    else:
        probe_radius = max(r_qm + 1.0, 2.0)

    if surface_radius_bohr is not None:
        surf_radius = _require_pos_float(surface_radius_bohr, "surface_radius_bohr")
        min_inner_radius = max(probe_radius, r_qm)
        if surf_radius <= min_inner_radius:
            msg = (
                f"surface_radius_bohr ({surf_radius:.3f}) must exceed both "
                f"r_probe_max_bohr ({probe_radius:.3f}) and QM extent r_qm ({r_qm:.3f})"
            )
            raise ValueError(msg)
        if near_coords.shape[0] > 0 and surf_radius <= max_shell_radius:
            msg = (
                f"surface_radius_bohr ({surf_radius:.3f}) must exceed "
                f"max near-shell radius ({max_shell_radius:.3f})"
            )
            raise ValueError(msg)
    else:
        surf_radius = max(
            max_shell_radius + margin,
            r_qm + margin,
            probe_radius + max(margin, 2.0),
        )

    # Build deterministic training probes: QM nuclei + centroid + 2 concentric Fibonacci shells.
    shell_outer = qm_center[None, :] + probe_radius * _fibonacci_sphere_unit_vectors(
        n_outer, phase_offset=0.19
    )
    shell_inner = qm_center[None, :] + (0.60 * probe_radius) * _fibonacci_sphere_unit_vectors(
        n_inner, phase_offset=0.37
    )
    shell_candidates = np.vstack((shell_inner, shell_outer))
    clear_train = (
        _min_distance_to_mm(shell_candidates, near_coords, box_pos, basis, inverse)
        >= _MIN_PROBE_MM_CLEARANCE_BOHR
    )
    kept_shell_train = shell_candidates[clear_train]
    train_blocks = [qm_pos]
    if (
        float(np.min(np.linalg.norm(qm_pos - qm_center[None, :], axis=1))) > 1e-6
        and d_min_mm >= _MIN_PROBE_MM_CLEARANCE_BOHR
    ):
        train_blocks.append(qm_center[None, :])
    if kept_shell_train.shape[0] > 0:
        train_blocks.append(kept_shell_train)
    train_probes = np.ascontiguousarray(np.vstack(train_blocks), dtype=np.float64)

    # Build strictly disjoint held-out validation probes on 3 rotated interior shells.
    val_blocks: list[np.ndarray] = []
    for idx_s, frac_r in enumerate((0.25, 0.55, 0.85)):
        unit_v = (
            _fibonacci_sphere_unit_vectors(
                _N_HELD_OUT_PROBES // 3, phase_offset=0.61 + 0.23 * idx_s
            )
            @ _VAL_ROTATION.T
        )
        val_blocks.append(qm_center[None, :] + (frac_r * probe_radius) * unit_v)
    val_candidates = np.vstack(val_blocks)
    clear_val = (
        _min_distance_to_mm(val_candidates, near_coords, box_pos, basis, inverse)
        >= _MIN_PROBE_MM_CLEARANCE_BOHR
    )
    val_probes = np.ascontiguousarray(val_candidates[clear_val], dtype=np.float64)
    if val_probes.shape[0] == 0:
        val_probes = np.ascontiguousarray(qm_pos, dtype=np.float64)

    n_train = int(train_probes.shape[0])
    all_probes = np.ascontiguousarray(np.vstack((train_probes, val_probes)), dtype=np.float64)

    # The request above includes this solve.
    ewald_res = _solve_ewald(
        cell,
        inv_cell,
        volume,
        box_pos,
        box_q,
        all_probes,
        parameters=parameters,
        boundary_val=boundary_val,
        backend_val=backend_val,
    )
    phi_near_all = _finite_coulomb_potential(all_probes, near_coords, near_charges)
    delta_phi_all = ewald_res.potential_ha_per_e - phi_near_all
    delta_phi_train = delta_phi_all[:n_train]
    delta_phi_val = delta_phi_all[n_train:]

    surface_coords = np.ascontiguousarray(
        qm_center[None, :] + surf_radius * _fibonacci_sphere_unit_vectors(n_surf, phase_offset=0.0),
        dtype=np.float64,
    )
    a_dists = np.linalg.norm(train_probes[:, None, :] - surface_coords[None, :, :], axis=2)
    if np.any(a_dists < _COINCIDENT_TOL_BOHR):
        msg = "auxiliary surface charge coincides with a QM training probe point"
        raise ValueError(msg)
    a_train = 1.0 / a_dists

    if preserve_q:
        # Jointly optimize q_surf and constant offset delta_phi_0 subject to 1^T q_surf = 0.
        a_centered = a_train - np.mean(a_train, axis=0, keepdims=True)
        b_centered = delta_phi_train - float(np.mean(delta_phi_train))
        z_basis = _zero_sum_orthonormal_basis(n_surf)
        u_mat, s_vals, vt_mat = scipy.linalg.svd(a_centered @ z_basis, full_matrices=False)
        lam = (reg * float(s_vals[0])) ** 2 if s_vals.size > 0 and s_vals[0] > 0.0 else 0.0
        denom = s_vals * s_vals + lam
        filt = np.divide(s_vals, denom, out=np.zeros_like(s_vals), where=s_vals > 0.0)
        y_sol = vt_mat.T @ (filt * (u_mat.T @ b_centered))
        q_surf = z_basis @ y_sol
        q_surf = q_surf - math.fsum(q_surf.tolist()) / float(n_surf)
        delta_phi_0 = float(np.mean(delta_phi_train - a_train @ q_surf))
    else:
        u_mat, s_vals, vt_mat = scipy.linalg.svd(a_train, full_matrices=False)
        lam = (reg * float(s_vals[0])) ** 2 if s_vals.size > 0 and s_vals[0] > 0.0 else 0.0
        denom = s_vals * s_vals + lam
        filt = np.divide(s_vals, denom, out=np.zeros_like(s_vals), where=s_vals > 0.0)
        q_surf = vt_mat.T @ (filt * (u_mat.T @ delta_phi_train))
        delta_phi_0 = 0.0

    phi_surf_val = _finite_coulomb_potential(val_probes, surface_coords, q_surf)
    comp_err = (phi_surf_val + delta_phi_0) - delta_phi_val
    rms_err = float(np.sqrt(np.mean(comp_err * comp_err)))
    max_err = float(np.max(np.abs(comp_err)))

    if preserve_q:
        uncomp_var = delta_phi_val - float(np.mean(delta_phi_val))
        uncomp_rms = float(np.sqrt(np.mean(uncomp_var * uncomp_var)))
    else:
        uncomp_rms = float(np.sqrt(np.mean(delta_phi_val * delta_phi_val)))

    if near_coords.shape[0] > 0:
        comp_coords = np.vstack((near_coords, surface_coords))
        comp_charges = np.concatenate((near_charges, q_surf))
    else:
        comp_coords = surface_coords
        comp_charges = q_surf

    compensated_field = PointChargeField(
        comp_coords,
        comp_charges,
        include_nuc_mm=near_field.include_nuc_mm,
    )

    return PeriodicEmbeddingResult(
        compensated_field=compensated_field,
        near_field=near_field,
        surface_coords_bohr=surface_coords,
        surface_charges=q_surf,
        potential_offset_ha_per_e=delta_phi_0,
        rms_potential_error_ha_per_e=rms_err,
        max_abs_potential_error_ha_per_e=max_err,
        uncompensated_rms_error_ha_per_e=uncomp_rms,
        qm_center_bohr=qm_center,
        surface_radius_bohr=surf_radius,
        probe_radius_bohr=probe_radius,
        preserve_shell_net_charge=preserve_q,
        n_near_charges=int(near_coords.shape[0]),
        n_surface_charges=n_surf,
        ewald_alpha_bohr_inv=ewald_res.alpha_bohr_inv,
        surface_boundary=boundary_val,
        backend=backend_val,
    )
