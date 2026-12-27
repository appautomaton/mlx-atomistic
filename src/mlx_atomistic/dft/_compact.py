"""Private compact plane-wave layouts and batched FFT boundaries."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, pi, sqrt
from typing import Any, ClassVar

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft.grids import RealSpaceGrid, ReciprocalGrid

_COMPACT_DEFAULT_MAX_PADDING_FRACTION = 0.25
_COMPACT_DEFAULT_MAX_TRANSIENT_BYTES = 512 * 1024 * 1024
_ROD_FFT_PLAN_CACHE_LIMIT = 64
_ROD_FFT_MIN_GRID_SIZE = 1024

_COMPACT_SCATTER_COMPLEX_KERNEL: Any = None
_ROD_TO_SLAB_SCATTER_KERNEL: Any = None
_COMPACT_GATHER_COMPLEX_KERNEL: Any = None

_COMPACT_SCATTER_COMPLEX_SOURCE = """
    uint tid = thread_position_in_grid.x;
    uint lanes = uint(dims[0]);
    uint vectors = uint(dims[1]);
    uint c_width = uint(dims[2]);
    uint n_out = uint(dims[3]);
    uint total = lanes * vectors * c_width;
    if (tid >= total) {
        return;
    }
    uint col = tid % c_width;
    uint row = tid / c_width;
    uint lane = row / vectors;
    int dst_col = indices[ulong(lane) * ulong(c_width) + ulong(col)];
    if (dst_col >= 0 && uint(dst_col) < n_out) {
        ulong src_base = ulong(tid) * 2ul;
        ulong dst_base = (ulong(row) * ulong(n_out) + ulong(dst_col)) * 2ul;
        out[dst_base] = values_f2[src_base];
        out[dst_base + 1ul] = values_f2[src_base + 1ul];
    }
"""

_ROD_TO_SLAB_SCATTER_SOURCE = """
    uint tid = thread_position_in_grid.x;
    uint m_count = uint(dims[0]);
    uint n_rods = uint(dims[1]);
    uint n_xy = uint(dims[2]);
    uint nz = uint(dims[3]);
    uint total = m_count * n_rods * nz;
    if (tid >= total) {
        return;
    }
    uint z = tid % nz;
    uint rod_total = tid / nz;
    uint rod = rod_total % n_rods;
    uint row = rod_total / n_rods;
    int dst_xy = rod_xy[rod];
    if (dst_xy >= 0 && uint(dst_xy) < n_xy) {
        ulong src_base = ulong(tid) * 2ul;
        ulong dst_base = ((ulong(row) * ulong(n_xy) + ulong(dst_xy)) * ulong(nz) + ulong(z)) * 2ul;
        out[dst_base] = rods_f2[src_base];
        out[dst_base + 1ul] = rods_f2[src_base + 1ul];
    }
"""

_COMPACT_GATHER_COMPLEX_SOURCE = """
    uint tid = thread_position_in_grid.x;
    uint lanes = uint(dims[0]);
    uint vectors = uint(dims[1]);
    uint c_width = uint(dims[2]);
    uint n_in = uint(dims[3]);
    uint total = lanes * vectors * c_width;
    if (tid >= total) {
        return;
    }
    uint col = tid % c_width;
    uint row = tid / c_width;
    uint lane = row / vectors;
    int src_col = indices[ulong(lane) * ulong(c_width) + ulong(col)];
    ulong dst_base = ulong(tid) * 2ul;
    if (src_col >= 0 && uint(src_col) < n_in) {
        ulong src_base = (ulong(row) * ulong(n_in) + ulong(src_col)) * 2ul;
        out[dst_base] = src_f2[src_base];
        out[dst_base + 1ul] = src_f2[src_base + 1ul];
    } else {
        out[dst_base] = 0.0f;
        out[dst_base + 1ul] = 0.0f;
    }
"""


def _is_gpu_device() -> bool:
    return mx.default_device().type == mx.DeviceType.gpu


def _as_complex64(values: mx.array) -> mx.array:
    if isinstance(values, mx.array):
        return values if values.dtype == mx.complex64 else values.astype(mx.complex64)
    return mx.array(values, dtype=mx.complex64)


def _as_mx_array(values: mx.array) -> mx.array:
    return values if isinstance(values, mx.array) else mx.array(values)


def _compact_scatter_complex_kernel() -> Any:
    global _COMPACT_SCATTER_COMPLEX_KERNEL
    if _COMPACT_SCATTER_COMPLEX_KERNEL is None:
        _COMPACT_SCATTER_COMPLEX_KERNEL = mx.fast.metal_kernel(
            name="dft_compact_scatter_complex_f2",
            input_names=["values_f2", "indices", "dims"],
            output_names=["out"],
            source=_COMPACT_SCATTER_COMPLEX_SOURCE,
        )
    return _COMPACT_SCATTER_COMPLEX_KERNEL


def _rod_to_slab_scatter_kernel() -> Any:
    global _ROD_TO_SLAB_SCATTER_KERNEL
    if _ROD_TO_SLAB_SCATTER_KERNEL is None:
        _ROD_TO_SLAB_SCATTER_KERNEL = mx.fast.metal_kernel(
            name="dft_rod_to_slab_scatter_f2",
            input_names=["rods_f2", "rod_xy", "dims"],
            output_names=["out"],
            source=_ROD_TO_SLAB_SCATTER_SOURCE,
        )
    return _ROD_TO_SLAB_SCATTER_KERNEL


def _compact_gather_complex_kernel() -> Any:
    global _COMPACT_GATHER_COMPLEX_KERNEL
    if _COMPACT_GATHER_COMPLEX_KERNEL is None:
        _COMPACT_GATHER_COMPLEX_KERNEL = mx.fast.metal_kernel(
            name="dft_compact_gather_complex_f2",
            input_names=["src_f2", "indices", "dims"],
            output_names=["out"],
            source=_COMPACT_GATHER_COMPLEX_SOURCE,
        )
    return _COMPACT_GATHER_COMPLEX_KERNEL


def _compact_scatter_complex_gpu(
    lanes: int,
    vectors: int,
    n_out: int,
    lane_indices: mx.array,
    values: mx.array,
) -> mx.array:
    c_width = int(lane_indices.shape[-1])
    total = lanes * vectors * c_width
    if total == 0:
        return mx.zeros((lanes, vectors, n_out), dtype=mx.complex64)
    values_c64 = _as_complex64(values)
    values_f2 = mx.reshape(values_c64, (lanes, vectors, c_width, 1)).view(mx.float32)
    indices_i32 = (
        lane_indices
        if lane_indices.dtype == mx.int32
        else lane_indices.astype(mx.int32)
    )
    dims = mx.array([lanes, vectors, c_width, n_out], dtype=mx.int32)
    threads = min(256, total)
    (out_f2,) = _compact_scatter_complex_kernel()(
        inputs=[values_f2, indices_i32, dims],
        output_shapes=[(lanes, vectors, n_out, 2)],
        output_dtypes=[mx.float32],
        grid=(total, 1, 1),
        threadgroup=(threads, 1, 1),
        init_value=0.0,
    )
    return mx.squeeze(out_f2.view(mx.complex64), axis=-1)


def _rod_to_slab_scatter_gpu(
    m_count: int,
    n_rods: int,
    n_xy: int,
    nz: int,
    rod_xy: mx.array,
    rods_z: mx.array,
) -> mx.array:
    total = m_count * n_rods * nz
    if total == 0:
        return mx.zeros((m_count, n_xy, nz), dtype=mx.complex64)
    rods_c64 = _as_complex64(rods_z)
    rods_f2 = mx.reshape(rods_c64, (m_count, n_rods, nz, 1)).view(mx.float32)
    dims = mx.array([m_count, n_rods, n_xy, nz], dtype=mx.int32)
    threads = min(256, total)
    (out_f2,) = _rod_to_slab_scatter_kernel()(
        inputs=[rods_f2, rod_xy, dims],
        output_shapes=[(m_count, n_xy, nz, 2)],
        output_dtypes=[mx.float32],
        grid=(total, 1, 1),
        threadgroup=(threads, 1, 1),
        init_value=0.0,
    )
    return mx.squeeze(out_f2.view(mx.complex64), axis=-1)


def _compact_gather_complex_gpu(
    lanes: int,
    vectors: int,
    c_width: int,
    n_in: int,
    lane_indices: mx.array,
    source: mx.array,
) -> mx.array:
    total = lanes * vectors * c_width
    if total == 0:
        return mx.zeros((lanes, vectors, c_width), dtype=mx.complex64)
    src_c64 = _as_complex64(source)
    src_f2 = mx.reshape(src_c64, (lanes, vectors, n_in, 1)).view(mx.float32)
    dims = mx.array([lanes, vectors, c_width, n_in], dtype=mx.int32)
    threads = min(256, total)
    (out_f2,) = _compact_gather_complex_kernel()(
        inputs=[src_f2, lane_indices, dims],
        output_shapes=[(lanes, vectors, c_width, 2)],
        output_dtypes=[mx.float32],
        grid=(total, 1, 1),
        threadgroup=(threads, 1, 1),
    )
    return mx.squeeze(out_f2.view(mx.complex64), axis=-1)


@dataclass(frozen=True)
class _CompactBatchPolicy:
    """Validated physical bounds for compact DFT batch submissions."""

    batch_cap: int = 1
    max_padding_fraction: float = _COMPACT_DEFAULT_MAX_PADDING_FRACTION
    max_transient_bytes: int = _COMPACT_DEFAULT_MAX_TRANSIENT_BYTES
    shape_policy: str = "stable"
    hpsi_precision: str = "standard"

    LANE_CAPACITY_BUCKETS: ClassVar[tuple[int, ...]] = (1, 2, 4, 8)
    VECTOR_CAPACITY_BUCKETS: ClassVar[tuple[int, ...]] = (4, 8, 16)

    def __post_init__(self) -> None:
        if type(self.batch_cap) is not int or self.batch_cap <= 0:
            msg = "compact batch_cap must be a positive non-bool integer"
            raise ValueError(msg)
        if (
            not isinstance(self.max_padding_fraction, int | float)
            or isinstance(self.max_padding_fraction, bool)
            or not np.isfinite(float(self.max_padding_fraction))
            or not 0.0 <= float(self.max_padding_fraction) < 1.0
        ):
            msg = "compact max_padding_fraction must be finite and lie in [0, 1)"
            raise ValueError(msg)
        if type(self.max_transient_bytes) is not int or self.max_transient_bytes <= 0:
            msg = "compact max_transient_bytes must be a positive non-bool integer"
            raise ValueError(msg)
        if self.hpsi_precision not in ("standard", "compensated"):
            raise ValueError("hpsi_precision must be 'standard' or 'compensated'")
        if self.shape_policy not in {"stable", "finite-buckets"}:
            msg = "compact shape_policy must be 'stable' or 'finite-buckets'"
            raise ValueError(msg)


_DEFAULT_COMPACT_BATCH_POLICY = _CompactBatchPolicy()


def _update_array_digest(digest: object, values: np.ndarray) -> None:
    array = np.ascontiguousarray(values)
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())


def _scatter_complex_zeros(
    shape: tuple[int, ...],
    indices: mx.array,
    values: mx.array,
    *,
    axis: int,
) -> mx.array:
    """Scatter complex64 values into an exact-zero output array."""

    if int(values.size) == 0:
        return mx.zeros(shape, dtype=mx.complex64)
    normalized_axis = axis + len(shape) if axis < 0 else axis
    if _is_gpu_device() and normalized_axis == len(shape) - 1:
        n_out = int(shape[-1])
        c_width = int(values.shape[-1])
        m_count = int(values.size) // c_width
        scattered = _compact_scatter_complex_gpu(
            m_count,
            1,
            n_out,
            mx.reshape(indices, (m_count, c_width)),
            mx.reshape(values, (m_count, 1, c_width)),
        )
        return mx.reshape(scattered, shape)
    real = mx.put_along_axis(
        mx.zeros(shape, dtype=mx.float32),
        indices,
        mx.real(values),
        axis=axis,
    )
    imaginary = mx.put_along_axis(
        mx.zeros(shape, dtype=mx.float32),
        indices,
        mx.imag(values),
        axis=axis,
    )
    return mx.squeeze(
        mx.stack([real, imaginary], axis=-1).view(mx.complex64),
        axis=-1,
    )


def _ascending_true_indices(mask: mx.array) -> tuple[mx.array, int]:
    """Select true positions on MLX and return them in ascending order."""

    values = mx.reshape(_as_mx_array(mask), (-1,))
    count = int(mx.sum(values))
    if count == 0:
        return mx.zeros((0,), dtype=mx.int32), 0
    keys = mx.where(values, 0, 1)
    partitioned = mx.argpartition(keys, count - 1)[:count]
    return mx.sort(partitioned).astype(mx.int32), count


def _first_inactive_indices(
    active: np.ndarray,
    *,
    grid_size: int,
    count: int,
) -> np.ndarray:
    """Return the first distinct FFT slots outside one sorted active set."""

    if count == 0:
        result = np.empty((0,), dtype=np.int32)
        result.setflags(write=False)
        return result
    if grid_size - int(active.size) < count:
        msg = "compact FFT layout has insufficient inactive padding indices"
        raise ValueError(msg)
    occupied = np.zeros((grid_size,), dtype=np.bool_)
    occupied[active] = True
    inactive = np.flatnonzero(~occupied)
    if inactive.size < count:
        msg = "compact FFT layout has insufficient inactive padding indices"
        raise ValueError(msg)
    result = np.ascontiguousarray(inactive[:count], dtype=np.int32)
    result.setflags(write=False)
    return result


def _reduce_2d_lattice(
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Lagrange-Gauss reduced 2D basis vectors and unimodular integer rows."""

    u0 = np.array(b0, dtype=np.float64, copy=True)
    u1 = np.array(b1, dtype=np.float64, copy=True)
    t0 = np.array([1, 0], dtype=np.int64)
    t1 = np.array([0, 1], dtype=np.int64)
    if float(np.dot(u1, u1)) < float(np.dot(u0, u0)):
        u0, u1 = u1, u0
        t0, t1 = t1, t0
    for _ in range(128):
        norm0 = float(np.dot(u0, u0))
        if norm0 <= 0.0:
            break
        mu = int(np.rint(float(np.dot(u0, u1)) / norm0))
        if mu != 0:
            u1 = u1 - mu * u0
            t1 = t1 - mu * t0
        if float(np.dot(u1, u1)) >= norm0 * (1.0 - 1.0e-12):
            break
        u0, u1 = u1, u0
        t0, t1 = t1, t0
    return u0, u1, t0, t1


def _closest_2d_plane_wave(
    offset: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
) -> tuple[tuple[int, int], float]:
    """Find the exact integer pair minimizing 0.5 * ||offset + m0 * b0 + m1 * b1||^2."""

    g00 = float(np.dot(u0, u0))
    g01 = float(np.dot(u0, u1))
    g11 = float(np.dot(u1, u1))
    r0 = -float(np.dot(u0, offset))
    r1 = -float(np.dot(u1, offset))
    det = g00 * g11 - g01 * g01
    y1 = (g00 * r1 - g01 * r0) / det
    n1_center = int(np.rint(y1))

    best_kinetic = float("inf")
    best_pair = (0, 0)
    for dn1 in (-1, 0, 1):
        n1 = n1_center + dn1
        shifted = offset + n1 * u1
        n0_center = int(np.rint(-float(np.dot(shifted, u0)) / g00))
        for dn0 in (-1, 0, 1):
            n0 = n0_center + dn0
            vec = shifted + n0 * u0
            kinetic = 0.5 * float(np.dot(vec, vec))
            if kinetic < best_kinetic:
                best_kinetic = kinetic
                m0 = int(n0 * t0[0] + n1 * t1[0])
                m1 = int(n0 * t0[1] + n1 * t1[1])
                best_pair = (m0, m1)
    return best_pair, best_kinetic


def _find_clipped_plane_wave(
    grid_shape: tuple[int, int, int],
    cell_matrix: np.ndarray,
    cutoff_hartree: float,
    reduced_kpoint: Sequence[float],
    *,
    cutoff_tol: float = 1.0e-12,
    _cached_direct_norms: np.ndarray | None = None,
    _cached_recip: np.ndarray | None = None,
    _cached_2d_bases: (
        dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None
    ) = None,
) -> tuple[tuple[int, int, int], float] | None:
    """Return one missing integer-G wave inside the cutoff sphere, or None if complete.

    Checks wavefunction-sphere representability (``0.5 |G + k|^2 <= cutoff_hartree``)
    against the exact signed FFT integer bounds ``[-(N // 2), (N - 1) // 2]`` without
    conflating it with the denser 2x charge-density quadrature grid. The admissible
    interior case exits in O(1) without enumerating lattice points.
    """

    direct = np.asarray(cell_matrix, dtype=np.float64)
    kappa = np.asarray(reduced_kpoint, dtype=np.float64)
    if kappa.shape != (3,) or not np.isfinite(kappa).all():
        msg = "reduced_kpoint must contain three finite coordinates"
        raise ValueError(msg)
    cutoff = float(cutoff_hartree)
    if not np.isfinite(cutoff) or cutoff <= 0.0:
        msg = "cutoff_hartree must be finite and positive"
        raise ValueError(msg)

    threshold = cutoff + float(cutoff_tol)
    radius = sqrt(2.0 * threshold)
    lengths = (
        np.linalg.norm(direct, axis=1)
        if _cached_direct_norms is None
        else _cached_direct_norms
    )
    m_min = tuple(-(int(n) // 2) for n in grid_shape)
    m_max = tuple((int(n) - 1) // 2 for n in grid_shape)

    # Exact continuous ellipsoid projection onto each Miller index axis:
    # m_a + kappa_a = (q . a_a) / (2 * pi) with |q| <= radius.
    half_spans = radius * lengths / (2.0 * pi)
    lowers = tuple(
        int(np.ceil(-kappa[a] - half_spans[a] - 1.0e-12)) for a in range(3)
    )
    uppers = tuple(
        int(np.floor(-kappa[a] + half_spans[a] + 1.0e-12)) for a in range(3)
    )

    if all(lowers[a] >= m_min[a] and uppers[a] <= m_max[a] for a in range(3)):
        return None

    recip = (
        2.0 * pi * np.linalg.inv(direct).T
        if _cached_recip is None
        else _cached_recip
    )
    for axis in range(3):
        intervals: list[tuple[int, int]] = []
        if uppers[axis] > m_max[axis]:
            c_lo = max(m_max[axis] + 1, lowers[axis])
            if c_lo <= uppers[axis]:
                intervals.append((c_lo, uppers[axis]))
        if lowers[axis] < m_min[axis]:
            c_hi = min(m_min[axis] - 1, uppers[axis])
            if lowers[axis] <= c_hi:
                intervals.append((lowers[axis], c_hi))
        if not intervals:
            continue
        other = [idx for idx in range(3) if idx != axis]
        b_axis = recip[axis]
        b0 = recip[other[0]]
        b1 = recip[other[1]]
        if _cached_2d_bases is not None and axis in _cached_2d_bases:
            u0, u1, t0, t1 = _cached_2d_bases[axis]
        else:
            u0, u1, t0, t1 = _reduce_2d_lattice(b0, b1)
            if _cached_2d_bases is not None:
                _cached_2d_bases[axis] = (u0, u1, t0, t1)
        k_other = kappa[other[0]] * b0 + kappa[other[1]] * b1
        for c_lo, c_hi in intervals:
            center = int(np.rint(-kappa[axis]))
            c_best = min(c_hi, max(c_lo, center))
            offset_step = 0
            while True:
                candidates: list[int] = []
                if offset_step == 0:
                    candidates.append(c_best)
                else:
                    if c_best + offset_step <= c_hi:
                        candidates.append(c_best + offset_step)
                    if c_best - offset_step >= c_lo:
                        candidates.append(c_best - offset_step)
                if not candidates:
                    break
                for plane in candidates:
                    offset = (plane + kappa[axis]) * b_axis + k_other
                    (m_o0, m_o1), kinetic = _closest_2d_plane_wave(
                        offset, u0, u1, t0, t1
                    )
                    if kinetic <= threshold:
                        miller = [0, 0, 0]
                        miller[axis] = int(plane)
                        miller[other[0]] = m_o0
                        miller[other[1]] = m_o1
                        return (miller[0], miller[1], miller[2]), kinetic
                offset_step += 1
    return None


def _validate_kpoints_cutoff_grid_coverage(
    grid: RealSpaceGrid,
    cutoff_hartree: float,
    kpoints: Sequence[object],
    *,
    context: str,
) -> None:
    """Reject physical plane-wave cutoffs whose wavefunction sphere clips the FFT grid."""

    direct = np.asarray(grid.cell.matrix, dtype=np.float64)
    direct_norms = np.linalg.norm(direct, axis=1)
    cached_recip: np.ndarray | None = None
    cached_2d: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    cutoff = float(cutoff_hartree)
    for point in kpoints:
        reduced = getattr(point, "vector", point)
        clipped = _find_clipped_plane_wave(
            grid.shape,
            direct,
            cutoff,
            reduced,
            _cached_direct_norms=direct_norms,
            _cached_recip=cached_recip,
            _cached_2d_bases=cached_2d,
        )
        if clipped is not None:
            miller, kinetic = clipped
            k_tuple = tuple(float(value) for value in reduced)
            msg = (
                f"{context} cutoff_hartree={cutoff:.6g} Ha clips the plane-wave "
                f"wavefunction basis on FFT grid {grid.shape} at reduced k-point "
                f"{k_tuple} (missing integer wave {miller} has kinetic energy "
                f"{kinetic:.6g} Ha). Increase grid_shape (for example via "
                "recommend_fft_grid) or lower cutoff_hartree"
            )
            raise ValueError(msg)
        if cached_2d and cached_recip is None:
            cached_recip = 2.0 * pi * np.linalg.inv(direct).T


@dataclass(frozen=True)
class _CompactBasisLayout:
    """Immutable active-plane-wave ordering for one k-point lane."""

    reciprocal: ReciprocalGrid
    cutoff_hartree: float
    kpoint_cartesian: tuple[float, float, float]
    _active_flat_indices: mx.array
    _active_integer_g: mx.array
    _active_shifted_vectors: mx.array
    _active_kinetic_energies: mx.array
    active_count: int
    order_fingerprint: str
    basis_fingerprint: str
    lane_id: str
    _volume_snapshot: float
    _active_flat_indices_np: np.ndarray
    _active_integer_g_np: np.ndarray
    _padding_flat_indices: mx.array
    _padding_flat_indices_np: np.ndarray

    @classmethod
    def build(
        cls,
        reciprocal: ReciprocalGrid,
        cutoff_hartree: float,
        kpoint_cartesian: Sequence[float],
        *,
        lane_label: str,
        active_integer_g: Sequence[Sequence[int]] | np.ndarray | None = None,
    ) -> _CompactBasisLayout:
        """Build a cutoff-selected or explicitly transported compact layout."""

        if cutoff_hartree <= 0.0:
            msg = "cutoff_hartree must be positive"
            raise ValueError(msg)
        if len(kpoint_cartesian) != 3:
            msg = "kpoint_cartesian must have three components"
            raise ValueError(msg)
        kpoint = np.asarray(kpoint_cartesian, dtype=np.float64)
        reciprocal_flat = mx.reshape(reciprocal.vectors, (-1, 3))
        kpoint_f32 = mx.array(kpoint.astype(np.float32))
        if active_integer_g is None:
            shifted = reciprocal_flat + kpoint_f32[None, :]
            kinetic = 0.5 * mx.sum(shifted * shifted, axis=1)
            mask_np = np.asarray(
                kinetic <= float(cutoff_hartree) + 1e-12,
                dtype=np.bool_,
            )
            active = np.flatnonzero(mask_np).astype(np.int32)
            active_count = int(active.size)
            if active_count == 0:
                msg = "plane-wave cutoff admits no reciprocal coefficients"
                raise ValueError(msg)
            active_indices = mx.array(active)
            active_shifted = mx.take(shifted, active_indices, axis=0)
            active_kinetic = mx.take(kinetic, active_indices, axis=0)
        else:
            requested = np.asarray(active_integer_g, dtype=np.int32)
            shape = np.asarray(reciprocal.real_grid.shape, dtype=np.int32)
            if requested.ndim != 2 or requested.shape[1:] != (3,) or not requested.size:
                msg = "active_integer_g must have shape (n, 3) with n > 0"
                raise ValueError(msg)
            coordinates = np.mod(requested, shape[None, :]).astype(np.int32)
            recovered = np.where(
                coordinates <= (shape[None, :] - 1) // 2,
                coordinates,
                coordinates - shape[None, :],
            ).astype(np.int32)
            if not np.array_equal(recovered, requested):
                msg = "active_integer_g is not representable on the FFT grid"
                raise ValueError(msg)
            flat = np.ravel_multi_index(
                coordinates.T,
                reciprocal.real_grid.shape,
            ).astype(np.int32)
            if np.unique(flat).size != flat.size:
                msg = "active_integer_g must contain unique reciprocal vectors"
                raise ValueError(msg)
            active = np.sort(flat)
            active_indices = mx.array(active)
            active_count = int(active.size)
            active_shifted = (
                mx.take(reciprocal_flat, active_indices, axis=0) + kpoint_f32[None, :]
            )
            active_kinetic = 0.5 * mx.sum(active_shifted * active_shifted, axis=1)
        ny, nz = reciprocal.real_grid.shape[1:]
        coordinate_indices = np.stack(
            [
                active // (ny * nz),
                (active // nz) % ny,
                active % nz,
            ],
            axis=1,
        ).astype(np.int32)
        grid_shape = np.asarray(reciprocal.real_grid.shape, dtype=np.int32)
        integer_g_np = np.where(
            coordinate_indices <= (grid_shape[None, :] - 1) // 2,
            coordinate_indices,
            coordinate_indices - grid_shape[None, :],
        ).astype(np.int32)
        active_integer_g = mx.array(integer_g_np)
        padding_count = min(
            reciprocal.real_grid.size - active_count,
            ceil(active_count / 3),
        )
        padding_indices_np = _first_inactive_indices(
            active,
            grid_size=reciprocal.real_grid.size,
            count=padding_count,
        )
        padding_indices = mx.array(padding_indices_np)
        mx.eval(
            active_indices,
            active_integer_g,
            active_shifted,
            active_kinetic,
            padding_indices,
        )
        active.setflags(write=False)
        integer_g_np.setflags(write=False)

        order_digest = sha256()
        order_digest.update(b"mlx-atomistic.compact-plane-wave-order.v1\0")
        order_digest.update(reciprocal.fingerprint.encode("ascii"))
        order_digest.update(b"ascending-flat-fft-index\0")
        _update_array_digest(order_digest, active)
        _update_array_digest(order_digest, integer_g_np)
        order_fingerprint = order_digest.hexdigest()

        basis_digest = sha256()
        basis_digest.update(b"mlx-atomistic.compact-plane-wave-basis.v1\0")
        basis_digest.update(order_fingerprint.encode("ascii"))
        basis_digest.update(np.asarray([cutoff_hartree], dtype=np.float64).tobytes())
        basis_digest.update(kpoint.tobytes())
        basis_digest.update(b"complex64-float32\0")
        basis_fingerprint = basis_digest.hexdigest()

        lane_digest = sha256()
        lane_digest.update(b"mlx-atomistic.compact-plane-wave-lane.v1\0")
        lane_digest.update(basis_fingerprint.encode("ascii"))
        lane_digest.update(lane_label.encode("utf-8"))
        volume_snapshot = float(reciprocal.real_grid.volume)
        return cls(
            reciprocal=reciprocal,
            cutoff_hartree=float(cutoff_hartree),
            kpoint_cartesian=tuple(float(value) for value in kpoint),
            _active_flat_indices=active_indices,
            _active_integer_g=active_integer_g,
            _active_shifted_vectors=active_shifted,
            _active_kinetic_energies=active_kinetic,
            active_count=active_count,
            order_fingerprint=order_fingerprint,
            basis_fingerprint=basis_fingerprint,
            lane_id=lane_digest.hexdigest(),
            _volume_snapshot=volume_snapshot,
            _active_flat_indices_np=active,
            _active_integer_g_np=integer_g_np,
            _padding_flat_indices=padding_indices,
            _padding_flat_indices_np=padding_indices_np,
        )

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        """Return the shared FFT shape."""

        return self.reciprocal.real_grid.shape

    @property
    def grid_size(self) -> int:
        """Return the shared FFT entry count."""

        return self.reciprocal.real_grid.size

    @property
    def volume(self) -> float:
        """Return the cell volume captured when the layout was built."""

        return self._volume_snapshot

    @staticmethod
    def _fresh(values: mx.array) -> mx.array:
        copied = mx.array(values)
        mx.eval(copied)
        return copied

    def active_flat_indices_fresh(self) -> mx.array:
        """Return a caller-owned copy of active FFT indices."""

        return self._fresh(self._active_flat_indices)

    def active_integer_g_fresh(self) -> mx.array:
        """Return a caller-owned copy of active integer reciprocal vectors."""

        return self._fresh(self._active_integer_g)

    def active_shifted_vectors_fresh(self) -> mx.array:
        """Return a caller-owned copy of shifted active reciprocal vectors."""

        return self._fresh(self._active_shifted_vectors)

    def active_kinetic_energies_fresh(self) -> mx.array:
        """Return a caller-owned copy of active kinetic energies."""

        return self._fresh(self._active_kinetic_energies)

    def mask_fresh(self) -> mx.array:
        """Materialize a fresh full-grid cutoff mask."""

        flat = mx.put_along_axis(
            mx.zeros((self.grid_size,), dtype=mx.float32),
            self._active_flat_indices,
            mx.ones((self.active_count,), dtype=mx.float32),
            axis=0,
        )
        return mx.reshape(flat > 0.0, self.grid_shape)

    def shifted_vectors_fresh(self) -> mx.array:
        """Materialize fresh full-grid shifted reciprocal vectors."""

        kpoint = mx.array(np.asarray(self.kpoint_cartesian, dtype=np.float32))
        return self.reciprocal.vectors + kpoint

    def kinetic_energies_fresh(self) -> mx.array:
        """Materialize fresh full-grid kinetic energies."""

        shifted = self.shifted_vectors_fresh()
        return 0.5 * mx.sum(shifted * shifted, axis=-1)

    def pack_full(self, coefficients: mx.array) -> tuple[mx.array, bool]:
        """Gather a public full-grid value into canonical compact order."""

        values = _as_complex64(coefficients)
        was_single = values.shape == self.grid_shape
        if was_single:
            stack = mx.reshape(values, (1, self.grid_size))
        elif len(values.shape) == 4 and values.shape[1:] == self.grid_shape:
            stack = mx.reshape(values, (values.shape[0], self.grid_size))
        else:
            msg = "coefficients must have shape grid.shape or (n, *grid.shape)"
            raise ValueError(msg)
        return mx.take(stack, self._active_flat_indices, axis=1), was_single

    def unpack_fresh(self, coefficients: mx.array, *, single: bool = False) -> mx.array:
        """Scatter compact coefficients into a fresh exact-zero full grid."""

        values = _as_complex64(coefficients)
        if len(values.shape) == 1:
            values = mx.reshape(values, (1, values.shape[0]))
            single = True
        if len(values.shape) != 2 or values.shape[1] != self.active_count:
            msg = "compact coefficients must have shape (vectors, active_count)"
            raise ValueError(msg)
        if _is_gpu_device():
            flat = _compact_scatter_complex_gpu(
                1,
                int(values.shape[0]),
                self.grid_size,
                self._active_flat_indices[None, :],
                values[None, :, :],
            )[0]
        else:
            indices = mx.broadcast_to(
                self._active_flat_indices[None, :],
                values.shape,
            )
            flat = _scatter_complex_zeros(
                (values.shape[0], self.grid_size),
                indices,
                values,
                axis=1,
            )
        full = mx.reshape(flat, (values.shape[0], *self.grid_shape))
        return full[0] if single else full


@dataclass(frozen=True)
class _CompactLaneState:
    """Unpadded persistent coefficients bound to one immutable layout."""

    values: mx.array
    layout: _CompactBasisLayout
    kind: str = "coefficients"

    def __post_init__(self) -> None:
        values = mx.array(self.values).astype(mx.complex64)
        if len(values.shape) == 1:
            values = mx.reshape(values, (1, values.shape[0]))
        if len(values.shape) != 2 or values.shape[1] != self.layout.active_count:
            msg = "compact lane values must have shape (vectors, active_count)"
            raise ValueError(msg)
        if self.kind not in {"coefficients", "hamiltonian_action"}:
            msg = "compact lane kind must be coefficients or hamiltonian_action"
            raise ValueError(msg)
        object.__setattr__(self, "values", values)

    @property
    def vector_count(self) -> int:
        """Return the number of coefficient vectors."""

        return int(self.values.shape[0])

    def full_grid_fresh(self) -> mx.array:
        """Return a fresh public full-grid coefficient stack."""

        return self.layout.unpack_fresh(self.values)


@dataclass(frozen=True)
class _CompatibilityCoefficientState:
    """Sparse exact round-trip state for the legacy public result constructor."""

    values: mx.array
    flat_indices: mx.array
    grid_shape: tuple[int, int, int]

    @classmethod
    def from_full(cls, coefficients: mx.array) -> _CompatibilityCoefficientState:
        """Pack exact nonzero support when no physical basis was supplied."""

        full = mx.array(coefficients).astype(mx.complex64)
        if len(full.shape) != 4:
            msg = "public result coefficients must have shape (vectors, *grid_shape)"
            raise ValueError(msg)
        grid_shape = tuple(int(value) for value in full.shape[1:])
        if len(grid_shape) != 3 or any(value <= 0 for value in grid_shape):
            msg = "public result coefficient grids must have three positive axes"
            raise ValueError(msg)
        flat = mx.reshape(full, (full.shape[0], int(np.prod(grid_shape))))
        support, _ = _ascending_true_indices(mx.any(flat != 0.0, axis=0))
        values = mx.take(flat, support, axis=1)
        return cls(
            values=values,
            flat_indices=support,
            grid_shape=grid_shape,
        )

    @property
    def vector_count(self) -> int:
        """Return the number of stored vectors."""

        return int(self.values.shape[0])

    def full_grid_fresh(self) -> mx.array:
        """Materialize a fresh exact full-grid coefficient stack."""

        grid_size = int(np.prod(self.grid_shape))
        if int(self.flat_indices.size) == 0:
            return mx.zeros(
                (self.vector_count, *self.grid_shape),
                dtype=mx.complex64,
            )
        if _is_gpu_device():
            flat = _compact_scatter_complex_gpu(
                1,
                self.vector_count,
                grid_size,
                self.flat_indices[None, :],
                self.values[None, :, :],
            )[0]
        else:
            indices = mx.broadcast_to(
                self.flat_indices[None, :],
                self.values.shape,
            )
            flat = _scatter_complex_zeros(
                (self.vector_count, grid_size),
                indices,
                self.values,
                axis=1,
            )
        return mx.reshape(flat, (self.vector_count, *self.grid_shape))


def _require_layout(state: _CompactLaneState, layout: _CompactBasisLayout) -> None:
    if (
        state.layout.basis_fingerprint != layout.basis_fingerprint
        or state.layout.order_fingerprint != layout.order_fingerprint
        or state.layout.lane_id != layout.lane_id
    ):
        msg = "compact coefficient state does not match the lane basis identity"
        raise ValueError(msg)


def _remap_initial_coefficients(
    state: _CompactLaneState,
    target: _CompactBasisLayout,
) -> _CompactLaneState:
    """Explicitly remap an initial state by exact integer ``G`` identity."""

    if state.kind == "hamiltonian_action":
        msg = "cached Hamiltonian actions cannot be remapped across basis identities"
        raise ValueError(msg)
    source_slots = {
        tuple(int(value) for value in integer_g): index
        for index, integer_g in enumerate(state.layout._active_integer_g_np)
    }
    slots = np.asarray(
        [
            source_slots.get(tuple(int(value) for value in integer_g), -1)
            for integer_g in target._active_integer_g_np
        ],
        dtype=np.int32,
    )
    present = slots >= 0
    safe_slots = np.where(present, slots, 0).astype(np.int32)
    gathered = mx.take(state.values, mx.array(safe_slots), axis=1)
    values = mx.where(
        mx.array(present)[None, :],
        gathered,
        mx.zeros_like(gathered),
    )
    return _CompactLaneState(values, target)


@dataclass(frozen=True)
class _CompactBatchPlan:
    """Physical dimensions and padding for a batch before packing its operands."""

    lane_capacity: int
    vector_capacity: int
    active_capacity: int
    grid_shape: tuple[int, int, int]
    grid_size: int
    hpsi_precision: str
    vector_counts: tuple[int, ...]
    padding_elements: int
    lane_padding_elements: int
    vector_padding_elements: int
    estimated_transient_bytes: int

    @property
    def vector_count(self) -> int:
        return self.vector_capacity

    @property
    def bucket_size(self) -> int:
        return self.active_capacity


def _compact_batch_plan(
    states: Sequence[_CompactLaneState],
    *,
    policy: _CompactBatchPolicy,
    lane_capacity: int | None = None,
    vector_capacity: int | None = None,
    active_capacity: int | None = None,
) -> _CompactBatchPlan:
    if not states:
        msg = "a compact batch requires at least one lane"
        raise ValueError(msg)
    reciprocal = states[0].layout.reciprocal
    if any(state.layout.reciprocal is not reciprocal for state in states):
        msg = "compact batch lanes must share one reciprocal descriptor"
        raise ValueError(msg)
    logical_lane_count = len(states)
    lane_bucket = logical_lane_count if lane_capacity is None else lane_capacity
    if type(lane_bucket) is not int or lane_bucket < logical_lane_count:
        msg = "compact lane capacity must cover every logical lane"
        raise ValueError(msg)
    vector_counts = tuple(state.vector_count for state in states)
    vector_bucket = max(vector_counts) if vector_capacity is None else vector_capacity
    if type(vector_bucket) is not int or vector_bucket < max(vector_counts):
        msg = "compact vector capacity must cover every logical vector"
        raise ValueError(msg)
    largest_active_count = max(state.layout.active_count for state in states)
    active_bucket = largest_active_count if active_capacity is None else active_capacity
    if type(active_bucket) is not int or active_bucket < largest_active_count:
        msg = "compact active capacity must cover every logical coefficient"
        raise ValueError(msg)
    padding_elements = sum(active_bucket - state.layout.active_count for state in states)
    worst_padding_fraction = max(
        (active_bucket - state.layout.active_count) / active_bucket for state in states
    )
    if worst_padding_fraction > policy.max_padding_fraction:
        msg = "compact batch active counts exceed the padding-fraction cap"
        raise ValueError(msg)
    lane_padding = (lane_bucket - logical_lane_count) * vector_bucket * active_bucket
    vector_padding = sum(vector_bucket - count for count in vector_counts) * active_bucket
    payload_bytes = lane_bucket * vector_bucket * active_bucket * 8
    index_and_mask_bytes = lane_bucket * active_bucket * (4 + 1)
    grid_size = states[0].layout.grid_size
    fft_workspace_bytes = 2 * lane_bucket * vector_bucket * grid_size * 8
    estimated_bytes = payload_bytes + index_and_mask_bytes + fft_workspace_bytes
    if estimated_bytes > policy.max_transient_bytes:
        msg = "compact batch exceeds the transient byte budget"
        raise ValueError(msg)
    if active_bucket > grid_size:
        msg = "compact FFT layout has insufficient inactive padding indices"
        raise ValueError(msg)
    return _CompactBatchPlan(
        lane_capacity=lane_bucket,
        vector_capacity=vector_bucket,
        active_capacity=active_bucket,
        grid_shape=states[0].layout.grid_shape,
        grid_size=grid_size,
        hpsi_precision=policy.hpsi_precision,
        vector_counts=vector_counts,
        padding_elements=padding_elements,
        lane_padding_elements=lane_padding,
        vector_padding_elements=vector_padding,
        estimated_transient_bytes=estimated_bytes,
    )


def _padded_compact_lane(
    state: _CompactLaneState,
    *,
    active_capacity: int,
    vector_capacity: int,
) -> tuple[mx.array, mx.array, mx.array]:
    count = state.layout.active_count
    active_padding = active_capacity - count
    values = state.values
    if active_padding:
        values = mx.concatenate(
            [
                values,
                mx.zeros((state.vector_count, active_padding), dtype=mx.complex64),
            ],
            axis=1,
        )
        if state.layout._padding_flat_indices_np.size >= active_padding:
            inactive = state.layout._padding_flat_indices[:active_padding]
        else:
            inactive = mx.array(
                _first_inactive_indices(
                    state.layout._active_flat_indices_np,
                    grid_size=state.layout.grid_size,
                    count=active_padding,
                )
            )
        if int(inactive.size) < active_padding:
            msg = "compact FFT bucket has insufficient distinct padding indices"
            raise ValueError(msg)
        indices = mx.concatenate([state.layout._active_flat_indices, inactive])
        mask = mx.arange(active_capacity) < count
    else:
        indices = state.layout._active_flat_indices
        mask = mx.ones((active_capacity,), dtype=mx.bool_)
    vector_padding = vector_capacity - state.vector_count
    if vector_padding:
        values = mx.concatenate(
            [
                values,
                mx.zeros((vector_padding, active_capacity), dtype=mx.complex64),
            ],
            axis=0,
        )
    return values, indices, mask


@dataclass(frozen=True)
class _RodFFTPlan:
    """Cached 3-axis shifted rod-pruned FFT plan for one compact batch layout."""

    grid_shape: tuple[int, int, int]
    box_shape: tuple[int, int, int]
    g_min: tuple[int, int, int]
    n_rods: int
    has_padding: bool
    scatter_slots_gpu: mx.array
    scatter_slots_cpu: mx.array
    gather_slots_gpu: mx.array
    gather_slots_cpu: mx.array
    rod_xy_slab: mx.array
    rod_xy_full: mx.array
    phase_x: mx.array
    phase_y: mx.array
    phase_z: mx.array


_ROD_FFT_PLAN_CACHE: OrderedDict[tuple[object, ...], _RodFFTPlan | None] = OrderedDict()


def _build_rod_fft_plan(
    layouts: tuple[_CompactBasisLayout, ...],
    *,
    lane_capacity: int,
    bucket_size: int,
) -> _RodFFTPlan | None:
    """Build a 3-axis shifted rod-pruned FFT plan when pruning is profitable."""

    grid_shape = layouts[0].grid_shape
    nx, ny, nz = grid_shape
    grid_size = nx * ny * nz
    if grid_size < _ROD_FFT_MIN_GRID_SIZE:
        return None
    g_mins = np.min(
        np.stack([layout._active_integer_g_np.min(axis=0) for layout in layouts], axis=0),
        axis=0,
    )
    g_maxs = np.max(
        np.stack([layout._active_integer_g_np.max(axis=0) for layout in layouts], axis=0),
        axis=0,
    )
    box_dims = g_maxs - g_mins + 1
    n_ax, n_ay, n_az = (int(box_dims[0]), int(box_dims[1]), int(box_dims[2]))
    if (
        n_ax >= nx
        or n_ay >= ny
        or n_az >= nz
        or n_ax * n_ay * n_az * 2 > grid_size
    ):
        return None

    g_xmin, g_ymin, g_zmin = (int(g_mins[0]), int(g_mins[1]), int(g_mins[2]))
    lane_xy_keys: list[np.ndarray] = []
    lane_mz_list: list[np.ndarray] = []
    for layout in layouts:
        integer_g = layout._active_integer_g_np
        mx_coord = integer_g[:, 0] - g_xmin
        my_coord = integer_g[:, 1] - g_ymin
        mz_coord = integer_g[:, 2] - g_zmin
        lane_xy_keys.append((mx_coord * n_ay + my_coord).astype(np.int32))
        lane_mz_list.append(mz_coord.astype(np.int32))

    rod_xy_slab_np = np.unique(np.concatenate(lane_xy_keys, axis=0)).astype(np.int32)
    n_rods = int(rod_xy_slab_np.size)
    rod_mx = rod_xy_slab_np // n_ay
    rod_my = rod_xy_slab_np % n_ay
    rod_xy_full_np = (rod_mx * ny + rod_my).astype(np.int32)

    has_padding = lane_capacity > len(layouts) or any(
        layout.active_count < bucket_size for layout in layouts
    )
    scatter_sentinel = n_rods * n_az
    scatter_slots_gpu_np = np.full((lane_capacity, bucket_size), -1, dtype=np.int32)
    scatter_slots_cpu_np = np.full(
        (lane_capacity, bucket_size),
        scatter_sentinel if has_padding else 0,
        dtype=np.int32,
    )
    gather_slots_gpu_np = np.full((lane_capacity, bucket_size), -1, dtype=np.int32)
    gather_slots_cpu_np = np.zeros((lane_capacity, bucket_size), dtype=np.int32)

    for lane_index, (xy_key, mz_coord) in enumerate(
        zip(lane_xy_keys, lane_mz_list, strict=True)
    ):
        count = int(xy_key.size)
        rod_indices = np.searchsorted(rod_xy_slab_np, xy_key).astype(np.int32)
        scatter_lane = rod_indices * n_az + mz_coord
        gather_lane = rod_indices * nz + mz_coord
        scatter_slots_gpu_np[lane_index, :count] = scatter_lane
        scatter_slots_cpu_np[lane_index, :count] = scatter_lane
        gather_slots_gpu_np[lane_index, :count] = gather_lane
        gather_slots_cpu_np[lane_index, :count] = gather_lane

    phase_x_np = np.exp(
        2j * np.pi * np.arange(nx, dtype=np.float64) * g_xmin / nx
    ).astype(np.complex64)
    phase_y_np = np.exp(
        2j * np.pi * np.arange(ny, dtype=np.float64) * g_ymin / ny
    ).astype(np.complex64)
    phase_z_np = np.exp(
        2j * np.pi * np.arange(nz, dtype=np.float64) * g_zmin / nz
    ).astype(np.complex64)

    scatter_slots_gpu = mx.array(scatter_slots_gpu_np)
    scatter_slots_cpu = (
        scatter_slots_gpu if not has_padding else mx.array(scatter_slots_cpu_np)
    )
    gather_slots_gpu = mx.array(gather_slots_gpu_np)
    gather_slots_cpu = (
        gather_slots_gpu if not has_padding else mx.array(gather_slots_cpu_np)
    )
    rod_xy_slab = mx.array(rod_xy_slab_np)
    rod_xy_full = mx.array(rod_xy_full_np)
    phase_x = mx.array(phase_x_np)
    phase_y = mx.array(phase_y_np)
    phase_z = mx.array(phase_z_np)
    mx.eval(
        scatter_slots_gpu,
        scatter_slots_cpu,
        gather_slots_gpu,
        gather_slots_cpu,
        rod_xy_slab,
        rod_xy_full,
        phase_x,
        phase_y,
        phase_z,
    )
    return _RodFFTPlan(
        grid_shape=grid_shape,
        box_shape=(n_ax, n_ay, n_az),
        g_min=(g_xmin, g_ymin, g_zmin),
        n_rods=n_rods,
        has_padding=has_padding,
        scatter_slots_gpu=scatter_slots_gpu,
        scatter_slots_cpu=scatter_slots_cpu,
        gather_slots_gpu=gather_slots_gpu,
        gather_slots_cpu=gather_slots_cpu,
        rod_xy_slab=rod_xy_slab,
        rod_xy_full=rod_xy_full,
        phase_x=phase_x,
        phase_y=phase_y,
        phase_z=phase_z,
    )


def _cached_rod_fft_plan(
    layouts: tuple[_CompactBasisLayout, ...],
    *,
    lane_capacity: int,
    bucket_size: int,
) -> _RodFFTPlan | None:
    key: tuple[object, ...] = (
        tuple(layout.order_fingerprint for layout in layouts),
        lane_capacity,
        bucket_size,
        str(mx.default_device()),
    )
    if key in _ROD_FFT_PLAN_CACHE:
        _ROD_FFT_PLAN_CACHE.move_to_end(key)
        return _ROD_FFT_PLAN_CACHE[key]
    plan = _build_rod_fft_plan(
        layouts,
        lane_capacity=lane_capacity,
        bucket_size=bucket_size,
    )
    _ROD_FFT_PLAN_CACHE[key] = plan
    _ROD_FFT_PLAN_CACHE.move_to_end(key)
    while len(_ROD_FFT_PLAN_CACHE) > _ROD_FFT_PLAN_CACHE_LIMIT:
        _ROD_FFT_PLAN_CACHE.popitem(last=False)
    return plan


@dataclass(frozen=True)
class _CompactBatch:
    """Transient batch-first payload for compact plane-wave operators."""

    values: mx.array
    layouts: tuple[_CompactBasisLayout, ...]
    active_counts: tuple[int, ...]
    vector_counts: tuple[int, ...]
    fft_indices: mx.array
    valid_mask: mx.array
    kinds: tuple[str, ...]
    padding_elements: int
    lane_padding_elements: int
    vector_padding_elements: int
    estimated_transient_bytes: int
    hpsi_precision: str = "standard"

    _DEFAULT_MAX_PADDING_FRACTION = _COMPACT_DEFAULT_MAX_PADDING_FRACTION
    _DEFAULT_MAX_TRANSIENT_BYTES = _COMPACT_DEFAULT_MAX_TRANSIENT_BYTES

    @classmethod
    def from_states(
        cls,
        states: Sequence[_CompactLaneState],
        *,
        policy: _CompactBatchPolicy = _DEFAULT_COMPACT_BATCH_POLICY,
        lane_capacity: int | None = None,
        vector_capacity: int | None = None,
        active_capacity: int | None = None,
    ) -> _CompactBatch:
        """Pack logical lane states into one capacity-stable transient batch."""

        plan = _compact_batch_plan(
            states,
            policy=policy,
            lane_capacity=lane_capacity,
            vector_capacity=vector_capacity,
            active_capacity=active_capacity,
        )
        padded_values = []
        padded_indices: list[mx.array] = []
        masks: list[mx.array] = []
        for state in states:
            values, indices, mask = _padded_compact_lane(
                state,
                active_capacity=plan.active_capacity,
                vector_capacity=plan.vector_capacity,
            )
            padded_values.append(values)
            padded_indices.append(indices)
            masks.append(mask)
        for _ in range(plan.lane_capacity - len(states)):
            padded_values.append(
                mx.zeros(
                    (plan.vector_capacity, plan.active_capacity),
                    dtype=mx.complex64,
                )
            )
            padded_indices.append(padded_indices[0])
            masks.append(mx.zeros((plan.active_capacity,), dtype=mx.bool_))
        return cls(
            values=mx.stack(padded_values, axis=0),
            layouts=tuple(state.layout for state in states),
            active_counts=tuple(state.layout.active_count for state in states),
            vector_counts=plan.vector_counts,
            fft_indices=mx.stack(padded_indices, axis=0).astype(mx.int32),
            valid_mask=mx.stack(masks, axis=0),
            kinds=tuple(state.kind for state in states),
            padding_elements=plan.padding_elements,
            lane_padding_elements=plan.lane_padding_elements,
            vector_padding_elements=plan.vector_padding_elements,
            estimated_transient_bytes=plan.estimated_transient_bytes,
            hpsi_precision=policy.hpsi_precision,
        )

    @property
    def lane_count(self) -> int:
        """Return the number of logical lanes."""

        return len(self.layouts)

    @property
    def lane_capacity(self) -> int:
        """Return the stable submitted lane width."""

        return int(self.values.shape[0])

    @property
    def vector_count(self) -> int:
        """Return the stable submitted vector width."""

        return int(self.values.shape[1])

    @property
    def logical_vector_count(self) -> int:
        """Return the total number of non-padding vectors."""

        return sum(self.vector_counts)

    @property
    def bucket_size(self) -> int:
        """Return the transient active-slot width."""

        return int(self.values.shape[2])

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        """Return the shared spatial FFT shape."""

        return self.layouts[0].grid_shape

    @property
    def grid_size(self) -> int:
        """Return the shared spatial FFT entry count."""

        return self.layouts[0].grid_size

    @property
    def volume(self) -> float:
        """Return the shared cell volume."""

        return self.layouts[0].volume

    def _expanded_indices(self) -> mx.array:
        return mx.broadcast_to(self.fft_indices[:, None, :], self.values.shape)

    def _has_padding(self) -> bool:
        return bool(self.padding_elements or self.lane_padding_elements)

    def _rod_fft_plan(self) -> _RodFFTPlan | None:
        return _cached_rod_fft_plan(
            self.layouts,
            lane_capacity=self.lane_capacity,
            bucket_size=self.bucket_size,
        )

    def _rod_inverse_unscaled(self, plan: _RodFFTPlan) -> mx.array:
        """Transform compact coefficients to phase-shifted unscaled real space."""

        lanes = self.lane_capacity
        vectors = self.vector_count
        nx, ny, nz = plan.grid_shape
        n_ax, n_ay, n_az = plan.box_shape
        n_rods = plan.n_rods
        n_rod_slots = n_rods * n_az
        if _is_gpu_device():
            rods_flat = _compact_scatter_complex_gpu(
                lanes,
                vectors,
                n_rod_slots,
                plan.scatter_slots_gpu,
                self.values,
            )
            rods_k = mx.reshape(rods_flat, (lanes, vectors, n_rods, n_az))
            rods_z = mx.fft.ifft(rods_k, n=nz, axis=-1)
            slab_flat = _rod_to_slab_scatter_gpu(
                lanes * vectors,
                n_rods,
                n_ax * n_ay,
                nz,
                plan.rod_xy_slab,
                rods_z,
            )
            slab_xy = mx.reshape(slab_flat, (lanes, vectors, n_ax, n_ay, nz))
        else:
            indices = mx.broadcast_to(
                plan.scatter_slots_cpu[:, None, :],
                self.values.shape,
            )
            if plan.has_padding:
                masked = mx.where(
                    self.valid_mask[:, None, :],
                    self.values,
                    mx.zeros_like(self.values),
                )
                rods_flat = _scatter_complex_zeros(
                    (lanes, vectors, n_rod_slots + 1),
                    indices,
                    masked,
                    axis=2,
                )[:, :, :n_rod_slots]
            else:
                rods_flat = _scatter_complex_zeros(
                    (lanes, vectors, n_rod_slots),
                    indices,
                    self.values,
                    axis=2,
                )
            rods_k = mx.reshape(rods_flat, (lanes, vectors, n_rods, n_az))
            rods_z = mx.fft.ifft(rods_k, n=nz, axis=-1)
            slab_indices = mx.broadcast_to(
                plan.rod_xy_slab[None, None, :, None],
                rods_z.shape,
            )
            slab_flat = mx.put_along_axis(
                mx.zeros((lanes, vectors, n_ax * n_ay, nz), dtype=mx.uint64),
                slab_indices,
                rods_z.view(mx.uint64),
                axis=2,
            ).view(mx.complex64)
            slab_xy = mx.reshape(slab_flat, (lanes, vectors, n_ax, n_ay, nz))
        slab_y = mx.fft.ifft(slab_xy, n=ny, axis=-2)
        return mx.fft.ifft(slab_y, n=nx, axis=-3)

    def _rod_forward_unscaled(self, plan: _RodFFTPlan, field: mx.array) -> mx.array:
        """Transform phase-shifted real-space fields back into compact slots."""

        lanes = self.lane_capacity
        vectors = self.vector_count
        _, ny, nz = plan.grid_shape
        n_ax, _, _ = plan.box_shape
        n_rods = plan.n_rods
        x_k = mx.fft.fft(field, axis=-3)[..., :n_ax, :, :]
        xy_k_full = mx.fft.fft(x_k, axis=-2)
        xy_flat = mx.reshape(xy_k_full, (lanes, vectors, n_ax * ny, nz))
        rods_z = mx.take(xy_flat, plan.rod_xy_full, axis=2)
        rods_k_full = mx.fft.fft(rods_z, axis=-1)
        rods_flat = mx.reshape(rods_k_full, (lanes, vectors, n_rods * nz))
        if _is_gpu_device():
            return _compact_gather_complex_gpu(
                lanes,
                vectors,
                self.bucket_size,
                n_rods * nz,
                plan.gather_slots_gpu,
                rods_flat,
            )
        indices = mx.broadcast_to(
            plan.gather_slots_cpu[:, None, :],
            self.values.shape,
        )
        gathered = mx.take_along_axis(rods_flat, indices, axis=2)
        if plan.has_padding:
            return mx.where(
                self.valid_mask[:, None, :],
                gathered,
                mx.zeros_like(gathered),
            )
        return gathered

    def _to_unscaled_real(self) -> mx.array:
        """Return unscaled real-space orbitals up to a unit-modulus phase."""

        plan = self._rod_fft_plan()
        if plan is not None:
            return self._rod_inverse_unscaled(plan)
        return mx.fft.ifftn(
            self.scatter(),
            s=self.grid_shape,
            axes=(-3, -2, -1),
        )

    def scatter(self) -> mx.array:
        """Scatter into one bounded batch-first full-grid FFT workspace."""

        if self._has_padding():
            masked = mx.where(
                self.valid_mask[:, None, :],
                self.values,
                mx.zeros_like(self.values),
            )
        else:
            masked = self.values
        if _is_gpu_device():
            flat = _compact_scatter_complex_gpu(
                self.lane_capacity,
                self.vector_count,
                self.grid_size,
                self.fft_indices,
                masked,
            )
        else:
            flat = _scatter_complex_zeros(
                (self.lane_capacity, self.vector_count, self.grid_size),
                self._expanded_indices(),
                masked,
                axis=2,
            )
        return mx.reshape(
            flat,
            (self.lane_capacity, self.vector_count, *self.grid_shape),
        )

    def gather(self, full_grid: mx.array) -> mx.array:
        """Gather a batch-first full grid into padded compact slots."""

        values = _as_complex64(full_grid)
        expected = (self.lane_capacity, self.vector_count, *self.grid_shape)
        if values.shape != expected:
            msg = "full-grid batch shape does not match the compact batch"
            raise ValueError(msg)
        flat = mx.reshape(
            values,
            (self.lane_capacity, self.vector_count, self.grid_size),
        )
        gathered = mx.take_along_axis(flat, self._expanded_indices(), axis=2)
        if self._has_padding():
            return mx.where(
                self.valid_mask[:, None, :],
                gathered,
                mx.zeros_like(gathered),
            )
        return gathered

    def to_real(self, *, scattered: mx.array | None = None) -> mx.array:
        """Run one inverse FFT across the final three spatial axes."""

        expected = (self.lane_capacity, self.vector_count, *self.grid_shape)
        scale = self.grid_size / sqrt(self.volume)
        if scattered is not None:
            full_grid = _as_complex64(scattered)
            if full_grid.shape != expected:
                msg = "scattered coefficient workspace has the wrong shape"
                raise ValueError(msg)
            return (
                mx.fft.ifftn(
                    full_grid,
                    s=self.grid_shape,
                    axes=(-3, -2, -1),
                )
                * scale
            )
        plan = self._rod_fft_plan()
        if plan is not None:
            tilde_real = self._rod_inverse_unscaled(plan)
            phase_scale = (
                (plan.phase_x * mx.array(scale, dtype=mx.float32))[:, None, None]
                * plan.phase_y[None, :, None]
                * plan.phase_z[None, None, :]
            )
            return tilde_real * phase_scale[None, None, ...]
        full_grid = self.scatter()
        return (
            mx.fft.ifftn(
                full_grid,
                s=self.grid_shape,
                axes=(-3, -2, -1),
            )
            * scale
        )

    def from_real(self, orbitals: mx.array) -> mx.array:
        """Run one forward FFT and gather the canonical compact slots."""

        values = _as_complex64(orbitals)
        expected = (self.lane_capacity, self.vector_count, *self.grid_shape)
        if values.shape != expected:
            msg = "real-space orbital batch has the wrong shape"
            raise ValueError(msg)
        scale = sqrt(self.volume) / self.grid_size
        plan = self._rod_fft_plan()
        if plan is not None:
            inv_phase_scale = (
                (mx.conjugate(plan.phase_x) * mx.array(scale, dtype=mx.float32))[
                    :, None, None
                ]
                * mx.conjugate(plan.phase_y)[None, :, None]
                * mx.conjugate(plan.phase_z)[None, None, :]
            )
            return self._rod_forward_unscaled(
                plan,
                values * inv_phase_scale[None, None, ...],
            )
        reciprocal = (
            mx.fft.fftn(
                values,
                s=self.grid_shape,
                axes=(-3, -2, -1),
            )
            * scale
        )
        return self.gather(reciprocal)

    def _batched_potential_field(self, potential: mx.array) -> mx.array:
        field = _as_mx_array(potential)
        if field.shape == self.grid_shape:
            return field[None, None, ...]
        if field.shape == (self.lane_count, *self.grid_shape):
            if self.lane_capacity > self.lane_count:
                field = mx.concatenate(
                    [
                        field,
                        mx.zeros(
                            (
                                self.lane_capacity - self.lane_count,
                                *self.grid_shape,
                            ),
                            dtype=field.dtype,
                        ),
                    ],
                    axis=0,
                )
            return field[:, None, ...]
        msg = "local potential must be shared grid-shaped or lane-batched"
        raise ValueError(msg)

    def _apply_local_with_unscaled_real(
        self,
        potential: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Apply a local potential and return unscaled phase-shifted orbitals."""

        batched_field = self._batched_potential_field(potential)
        if self.hpsi_precision == "compensated":
            from mlx_atomistic.dft._compensated_fourier import compensated_local_pair

            raw, orbitals = compensated_local_pair(self.scatter(), batched_field)
            return self.gather(raw) / self.grid_size, orbitals
        plan = self._rod_fft_plan()
        if plan is not None:
            tilde_real = self._rod_inverse_unscaled(plan)
            local_action = self._rod_forward_unscaled(
                plan,
                _as_complex64(tilde_real * batched_field),
            )
            return local_action, tilde_real
        full_grid = self.scatter()
        unscaled_real = mx.fft.ifftn(
            full_grid,
            s=self.grid_shape,
            axes=(-3, -2, -1),
        )
        reciprocal = mx.fft.fftn(
            _as_complex64(unscaled_real * batched_field),
            s=self.grid_shape,
            axes=(-3, -2, -1),
        )
        return self.gather(reciprocal), unscaled_real

    def apply_local(
        self,
        potential: mx.array,
        *,
        scattered: mx.array | None = None,
        real_orbitals: mx.array | None = None,
    ) -> mx.array:
        """Apply lane-local or shared potentials with one FFT pair."""

        if scattered is not None and real_orbitals is not None:
            msg = "local application accepts either scattered or real orbitals"
            raise ValueError(msg)

        if real_orbitals is None and scattered is None:
            local_action, _ = self._apply_local_with_unscaled_real(potential)
            return local_action
        batched_field = self._batched_potential_field(potential)
        expected = (self.lane_capacity, self.vector_count, *self.grid_shape)
        if real_orbitals is None:
            full_grid = _as_complex64(scattered)
            if full_grid.shape != expected:
                msg = "scattered coefficient workspace has the wrong shape"
                raise ValueError(msg)
            # The inverse and forward FFT normalizations cancel when real-space
            # orbitals are not retained, avoiding two full-grid complex64 scales.
            unscaled_real = mx.fft.ifftn(
                full_grid,
                s=self.grid_shape,
                axes=(-3, -2, -1),
            )
            reciprocal = mx.fft.fftn(
                _as_complex64(unscaled_real * batched_field),
                s=self.grid_shape,
                axes=(-3, -2, -1),
            )
            return self.gather(reciprocal)
        real = _as_complex64(real_orbitals)
        if real.shape != expected:
            msg = "real-space orbital batch has the wrong shape"
            raise ValueError(msg)
        return self.from_real(real * batched_field)

    def unpad(self, values: mx.array, *, kind: str | None = None) -> tuple[_CompactLaneState, ...]:
        """Return unpadded persistent states from a padded operator payload."""

        payload = _as_complex64(values)
        if payload.shape != self.values.shape:
            msg = "compact batch payload shape does not match the bucket"
            raise ValueError(msg)
        states = []
        for index, (layout, active_count, vector_count) in enumerate(
            zip(
                self.layouts,
                self.active_counts,
                self.vector_counts,
                strict=True,
            )
        ):
            state_kind = self.kinds[index] if kind is None else kind
            states.append(
                _CompactLaneState(
                    payload[index, :vector_count, :active_count],
                    layout,
                    state_kind,
                )
            )
        return tuple(states)
