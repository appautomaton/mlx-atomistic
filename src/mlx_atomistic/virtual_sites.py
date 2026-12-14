"""Virtual-site geometry definitions for molecular mechanics."""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array

TIP4P_EW_OH_DISTANCE_ANGSTROM = 0.9572
TIP4P_EW_HOH_ANGLE_DEGREES = 104.52
TIP4P_EW_OM_DISTANCE_ANGSTROM = 0.1250


def tip4p_ew_m_site_weights(
    *,
    oh_distance: float = TIP4P_EW_OH_DISTANCE_ANGSTROM,
    hoh_angle_degrees: float = TIP4P_EW_HOH_ANGLE_DEGREES,
    om_distance: float = TIP4P_EW_OM_DISTANCE_ANGSTROM,
) -> tuple[float, float, float]:
    """Return OpenMM-compatible O/H/H weights for the TIP4P-Ew M site."""

    half_angle = np.deg2rad(float(hoh_angle_degrees)) / 2.0
    hydrogen_weight = float(om_distance) / (2.0 * float(oh_distance) * np.cos(half_angle))
    oxygen_weight = 1.0 - 2.0 * hydrogen_weight
    return float(oxygen_weight), float(hydrogen_weight), float(hydrogen_weight)


def tip4p_ew_virtual_site(
    oxygen: int,
    hydrogen1: int,
    hydrogen2: int,
    *,
    oh_distance: float = TIP4P_EW_OH_DISTANCE_ANGSTROM,
    hoh_angle_degrees: float = TIP4P_EW_HOH_ANGLE_DEGREES,
    om_distance: float = TIP4P_EW_OM_DISTANCE_ANGSTROM,
) -> ThreeParticleAverage:
    """Create the TIP4P-Ew charge-site geometry for one water molecule."""

    w_oxygen, w_h1, w_h2 = tip4p_ew_m_site_weights(
        oh_distance=oh_distance,
        hoh_angle_degrees=hoh_angle_degrees,
        om_distance=om_distance,
    )
    return ThreeParticleAverage(
        particle1=int(oxygen),
        particle2=int(hydrogen1),
        particle3=int(hydrogen2),
        weight1=w_oxygen,
        weight2=w_h1,
        weight3=w_h2,
    )


def tip4p_ew_reference_positions() -> np.ndarray:
    """Return O, H1, H2, M coordinates for an ideal TIP4P-Ew water in angstrom."""

    half_angle = np.deg2rad(TIP4P_EW_HOH_ANGLE_DEGREES) / 2.0
    oxygen = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
    h1 = np.asarray(
        [
            TIP4P_EW_OH_DISTANCE_ANGSTROM * np.cos(half_angle),
            TIP4P_EW_OH_DISTANCE_ANGSTROM * np.sin(half_angle),
            0.0,
        ],
        dtype=np.float32,
    )
    h2 = np.asarray([h1[0], -h1[1], 0.0], dtype=np.float32)
    m_site = tip4p_ew_virtual_site(0, 1, 2)
    m = np.asarray(m_site.compute_position(mx.array(np.stack([oxygen, h1, h2]))), dtype=np.float32)
    return np.stack([oxygen, h1, h2, m]).astype(np.float32)


def _cross(a: mx.array, b: mx.array) -> mx.array:
    return mx.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


@dataclass(frozen=True)
class TwoParticleAverage:
    """Virtual site at a weighted average of two parent atom positions."""

    particle1: int
    particle2: int
    weight1: float
    weight2: float

    def __post_init__(self) -> None:
        if self.particle1 < 0 or self.particle2 < 0:
            msg = "particle indices must be non-negative"
            raise ValueError(msg)
        if self.particle1 == self.particle2:
            msg = "particle1 and particle2 must be distinct"
            raise ValueError(msg)

    @property
    def parent_atoms(self) -> tuple[int, int]:
        """Indices of the two parent atoms."""

        return (self.particle1, self.particle2)

    def compute_position(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the virtual-site position from the parent-atom positions.

        Args:
            positions: Cartesian positions of all atoms, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell used to reconstruct parent
                displacements with the minimum-image convention. Defaults to
                ``None``.

        Returns:
            The virtual-site position, shape ``(3,)``.
        """

        positions = as_mx_array(positions)
        p1 = positions[self.particle1]
        p2 = positions[self.particle2]
        if cell is None:
            return self.weight1 * p1 + self.weight2 * p2
        d12 = cell.minimum_image(p2 - p1)
        weight_sum = self.weight1 + self.weight2
        base = p1 if weight_sum == 1.0 else weight_sum * p1
        return base + self.weight2 * d12


@dataclass(frozen=True)
class ThreeParticleAverage:
    """Virtual site at a weighted average of three parent atom positions."""

    particle1: int
    particle2: int
    particle3: int
    weight1: float
    weight2: float
    weight3: float

    def __post_init__(self) -> None:
        if self.particle1 < 0 or self.particle2 < 0 or self.particle3 < 0:
            msg = "particle indices must be non-negative"
            raise ValueError(msg)
        if len({self.particle1, self.particle2, self.particle3}) != 3:
            msg = "particle1, particle2, and particle3 must be distinct"
            raise ValueError(msg)

    @property
    def parent_atoms(self) -> tuple[int, int, int]:
        """Indices of the three parent atoms."""

        return (self.particle1, self.particle2, self.particle3)

    def compute_position(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the virtual-site position from the parent-atom positions.

        Args:
            positions: Cartesian positions of all atoms, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell used to reconstruct parent
                displacements with the minimum-image convention. Defaults to
                ``None``.

        Returns:
            The virtual-site position, shape ``(3,)``.
        """

        positions = as_mx_array(positions)
        p1 = positions[self.particle1]
        p2 = positions[self.particle2]
        p3 = positions[self.particle3]
        if cell is None:
            return self.weight1 * p1 + self.weight2 * p2 + self.weight3 * p3
        d12 = cell.minimum_image(p2 - p1)
        d13 = cell.minimum_image(p3 - p1)
        weight_sum = self.weight1 + self.weight2 + self.weight3
        base = p1 if weight_sum == 1.0 else weight_sum * p1
        return base + self.weight2 * d12 + self.weight3 * d13


@dataclass(frozen=True)
class OutOfPlane:
    """Virtual site computed from three parent atoms using cross-product offset.

    Following the OpenMM convention, the position is computed as:
        p = p1*w1 + p2*w2 + p3*w3 + d*(cross(p2-p1, p3-p1) / |cross(p2-p1, p3-p1)|)
    where d is the out-of-plane distance.
    """

    particle1: int
    particle2: int
    particle3: int
    weight1: float
    weight2: float
    weight3: float
    distance: float

    def __post_init__(self) -> None:
        if self.particle1 < 0 or self.particle2 < 0 or self.particle3 < 0:
            msg = "particle indices must be non-negative"
            raise ValueError(msg)
        if len({self.particle1, self.particle2, self.particle3}) != 3:
            msg = "particle1, particle2, and particle3 must be distinct"
            raise ValueError(msg)

    @property
    def parent_atoms(self) -> tuple[int, int, int]:
        """Indices of the three parent atoms."""

        return (self.particle1, self.particle2, self.particle3)

    def compute_position(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the virtual-site position from the parent-atom positions.

        Args:
            positions: Cartesian positions of all atoms, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell used to reconstruct parent
                displacements with the minimum-image convention. Defaults to
                ``None``.

        Returns:
            The virtual-site position, shape ``(3,)``.
        """

        positions = as_mx_array(positions)
        p1 = positions[self.particle1]
        p2 = positions[self.particle2]
        p3 = positions[self.particle3]
        v12 = p2 - p1 if cell is None else cell.minimum_image(p2 - p1)
        v13 = p3 - p1 if cell is None else cell.minimum_image(p3 - p1)
        cross = _cross(v12, v13)
        cross_norm = mx.sqrt(mx.maximum(mx.sum(cross * cross), 1e-12))
        cross_unit = cross / cross_norm
        if cell is None:
            base = self.weight1 * p1 + self.weight2 * p2 + self.weight3 * p3
        else:
            weight_sum = self.weight1 + self.weight2 + self.weight3
            origin = p1 if weight_sum == 1.0 else weight_sum * p1
            base = origin + self.weight2 * v12 + self.weight3 * v13
        return base + self.distance * cross_unit


@dataclass(frozen=True)
class LocalCoordinates:
    """Virtual site defined by local coordinate offsets from three parent atoms.

    Three orthonormal basis vectors are constructed from the parent atoms:
        u1 = (p2 - p1) / |p2 - p1|
        u3 = cross(u1, p3 - p1) / |cross(u1, p3 - p1)|
        u2 = cross(u3, u1)
    The virtual site position is:
        p = p1*w1 + p2*w2 + p3*w3 + x*u1 + y*u2 + z*u3
    """

    particle1: int
    particle2: int
    particle3: int
    weight1: float
    weight2: float
    weight3: float
    local_x: float
    local_y: float
    local_z: float

    def __post_init__(self) -> None:
        if self.particle1 < 0 or self.particle2 < 0 or self.particle3 < 0:
            msg = "particle indices must be non-negative"
            raise ValueError(msg)
        if len({self.particle1, self.particle2, self.particle3}) != 3:
            msg = "particle1, particle2, and particle3 must be distinct"
            raise ValueError(msg)

    @property
    def parent_atoms(self) -> tuple[int, int, int]:
        """Indices of the three parent atoms."""

        return (self.particle1, self.particle2, self.particle3)

    def compute_position(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the virtual-site position from the parent-atom positions.

        Args:
            positions: Cartesian positions of all atoms, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell used to reconstruct parent
                displacements with the minimum-image convention. Defaults to
                ``None``.

        Returns:
            The virtual-site position, shape ``(3,)``.
        """

        positions = as_mx_array(positions)
        p1 = positions[self.particle1]
        p2 = positions[self.particle2]
        p3 = positions[self.particle3]
        v12 = p2 - p1 if cell is None else cell.minimum_image(p2 - p1)
        v13 = p3 - p1 if cell is None else cell.minimum_image(p3 - p1)
        v12_norm = mx.sqrt(mx.maximum(mx.sum(v12 * v12), 1e-12))
        u1 = v12 / v12_norm
        cross = _cross(u1, v13)
        cross_norm = mx.sqrt(mx.maximum(mx.sum(cross * cross), 1e-12))
        u3 = cross / cross_norm
        u2 = _cross(u3, u1)
        if cell is None:
            base = self.weight1 * p1 + self.weight2 * p2 + self.weight3 * p3
        else:
            weight_sum = self.weight1 + self.weight2 + self.weight3
            origin = p1 if weight_sum == 1.0 else weight_sum * p1
            base = origin + self.weight2 * v12 + self.weight3 * v13
        return base + self.local_x * u1 + self.local_y * u2 + self.local_z * u3


@dataclass(frozen=True)
class _TwoParticleBatch:
    """Structure-of-arrays batch for two-particle average virtual sites."""

    site_indices: mx.array
    p1: mx.array
    p2: mx.array
    w1: mx.array
    w2: mx.array
    w_sum: mx.array
    unit_weight_sum: bool
    is_contiguous_all: bool


@dataclass(frozen=True)
class _ThreeParticleBatch:
    """Structure-of-arrays batch for three-particle average virtual sites."""

    site_indices: mx.array
    p1: mx.array
    p2: mx.array
    p3: mx.array
    w1: mx.array
    w2: mx.array
    w3: mx.array
    w_sum: mx.array
    unit_weight_sum: bool
    is_contiguous_all: bool


@dataclass(frozen=True)
class _OutOfPlaneBatch:
    """Structure-of-arrays batch for out-of-plane virtual sites."""

    site_indices: mx.array
    p1: mx.array
    p2: mx.array
    p3: mx.array
    w1: mx.array
    w2: mx.array
    w3: mx.array
    w_sum: mx.array
    distance: mx.array
    unit_weight_sum: bool
    is_contiguous_all: bool


@dataclass(frozen=True)
class _LocalCoordinatesBatch:
    """Structure-of-arrays batch for local-coordinate virtual sites."""

    site_indices: mx.array
    p1: mx.array
    p2: mx.array
    p3: mx.array
    w1: mx.array
    w2: mx.array
    w3: mx.array
    w_sum: mx.array
    local_x: mx.array
    local_y: mx.array
    local_z: mx.array
    unit_weight_sum: bool
    is_contiguous_all: bool


def _is_contiguous_full(indices: list[int], total: int) -> bool:
    return len(indices) == total and indices == list(range(total))


def _compile_virtual_site_batches(
    virtual_sites: tuple,
) -> tuple[
    _TwoParticleBatch | None,
    _ThreeParticleBatch | None,
    _OutOfPlaneBatch | None,
    _LocalCoordinatesBatch | None,
    tuple[tuple[int, object], ...],
]:
    """Group virtual sites into vectorized structure-of-arrays family batches."""

    total = len(virtual_sites)
    two_idx: list[int] = []
    two_sites: list[TwoParticleAverage] = []
    three_idx: list[int] = []
    three_sites: list[ThreeParticleAverage] = []
    oop_idx: list[int] = []
    oop_sites: list[OutOfPlane] = []
    local_idx: list[int] = []
    local_sites: list[LocalCoordinates] = []
    fallback: list[tuple[int, object]] = []

    for idx, site in enumerate(virtual_sites):
        if type(site) is TwoParticleAverage:
            two_idx.append(idx)
            two_sites.append(site)
        elif type(site) is ThreeParticleAverage:
            three_idx.append(idx)
            three_sites.append(site)
        elif type(site) is OutOfPlane:
            oop_idx.append(idx)
            oop_sites.append(site)
        elif type(site) is LocalCoordinates:
            local_idx.append(idx)
            local_sites.append(site)
        else:
            fallback.append((idx, site))

    two_batch: _TwoParticleBatch | None = None
    if two_sites:
        w1_f64 = np.asarray([s.weight1 for s in two_sites], dtype=np.float64)
        w2_f64 = np.asarray([s.weight2 for s in two_sites], dtype=np.float64)
        w_sum_f64 = w1_f64 + w2_f64
        two_batch = _TwoParticleBatch(
            site_indices=mx.array(np.asarray(two_idx, dtype=np.int32), dtype=mx.int32),
            p1=mx.array(
                np.asarray([s.particle1 for s in two_sites], dtype=np.int32), dtype=mx.int32
            ),
            p2=mx.array(
                np.asarray([s.particle2 for s in two_sites], dtype=np.int32), dtype=mx.int32
            ),
            w1=as_mx_array(w1_f64.astype(np.float32)[:, None]),
            w2=as_mx_array(w2_f64.astype(np.float32)[:, None]),
            w_sum=as_mx_array(w_sum_f64.astype(np.float32)[:, None]),
            unit_weight_sum=bool(np.all(w_sum_f64 == 1.0)),
            is_contiguous_all=_is_contiguous_full(two_idx, total),
        )

    three_batch: _ThreeParticleBatch | None = None
    if three_sites:
        w1_f64 = np.asarray([s.weight1 for s in three_sites], dtype=np.float64)
        w2_f64 = np.asarray([s.weight2 for s in three_sites], dtype=np.float64)
        w3_f64 = np.asarray([s.weight3 for s in three_sites], dtype=np.float64)
        w_sum_f64 = w1_f64 + w2_f64 + w3_f64
        three_batch = _ThreeParticleBatch(
            site_indices=mx.array(np.asarray(three_idx, dtype=np.int32), dtype=mx.int32),
            p1=mx.array(
                np.asarray([s.particle1 for s in three_sites], dtype=np.int32), dtype=mx.int32
            ),
            p2=mx.array(
                np.asarray([s.particle2 for s in three_sites], dtype=np.int32), dtype=mx.int32
            ),
            p3=mx.array(
                np.asarray([s.particle3 for s in three_sites], dtype=np.int32), dtype=mx.int32
            ),
            w1=as_mx_array(w1_f64.astype(np.float32)[:, None]),
            w2=as_mx_array(w2_f64.astype(np.float32)[:, None]),
            w3=as_mx_array(w3_f64.astype(np.float32)[:, None]),
            w_sum=as_mx_array(w_sum_f64.astype(np.float32)[:, None]),
            unit_weight_sum=bool(np.all(w_sum_f64 == 1.0)),
            is_contiguous_all=_is_contiguous_full(three_idx, total),
        )

    oop_batch: _OutOfPlaneBatch | None = None
    if oop_sites:
        w1_f64 = np.asarray([s.weight1 for s in oop_sites], dtype=np.float64)
        w2_f64 = np.asarray([s.weight2 for s in oop_sites], dtype=np.float64)
        w3_f64 = np.asarray([s.weight3 for s in oop_sites], dtype=np.float64)
        w_sum_f64 = w1_f64 + w2_f64 + w3_f64
        dist_f32 = np.asarray([s.distance for s in oop_sites], dtype=np.float32)[:, None]
        oop_batch = _OutOfPlaneBatch(
            site_indices=mx.array(np.asarray(oop_idx, dtype=np.int32), dtype=mx.int32),
            p1=mx.array(
                np.asarray([s.particle1 for s in oop_sites], dtype=np.int32), dtype=mx.int32
            ),
            p2=mx.array(
                np.asarray([s.particle2 for s in oop_sites], dtype=np.int32), dtype=mx.int32
            ),
            p3=mx.array(
                np.asarray([s.particle3 for s in oop_sites], dtype=np.int32), dtype=mx.int32
            ),
            w1=as_mx_array(w1_f64.astype(np.float32)[:, None]),
            w2=as_mx_array(w2_f64.astype(np.float32)[:, None]),
            w3=as_mx_array(w3_f64.astype(np.float32)[:, None]),
            w_sum=as_mx_array(w_sum_f64.astype(np.float32)[:, None]),
            distance=as_mx_array(dist_f32),
            unit_weight_sum=bool(np.all(w_sum_f64 == 1.0)),
            is_contiguous_all=_is_contiguous_full(oop_idx, total),
        )

    local_batch: _LocalCoordinatesBatch | None = None
    if local_sites:
        w1_f64 = np.asarray([s.weight1 for s in local_sites], dtype=np.float64)
        w2_f64 = np.asarray([s.weight2 for s in local_sites], dtype=np.float64)
        w3_f64 = np.asarray([s.weight3 for s in local_sites], dtype=np.float64)
        w_sum_f64 = w1_f64 + w2_f64 + w3_f64
        local_batch = _LocalCoordinatesBatch(
            site_indices=mx.array(np.asarray(local_idx, dtype=np.int32), dtype=mx.int32),
            p1=mx.array(
                np.asarray([s.particle1 for s in local_sites], dtype=np.int32), dtype=mx.int32
            ),
            p2=mx.array(
                np.asarray([s.particle2 for s in local_sites], dtype=np.int32), dtype=mx.int32
            ),
            p3=mx.array(
                np.asarray([s.particle3 for s in local_sites], dtype=np.int32), dtype=mx.int32
            ),
            w1=as_mx_array(w1_f64.astype(np.float32)[:, None]),
            w2=as_mx_array(w2_f64.astype(np.float32)[:, None]),
            w3=as_mx_array(w3_f64.astype(np.float32)[:, None]),
            w_sum=as_mx_array(w_sum_f64.astype(np.float32)[:, None]),
            local_x=as_mx_array(
                np.asarray([s.local_x for s in local_sites], dtype=np.float32)[:, None]
            ),
            local_y=as_mx_array(
                np.asarray([s.local_y for s in local_sites], dtype=np.float32)[:, None]
            ),
            local_z=as_mx_array(
                np.asarray([s.local_z for s in local_sites], dtype=np.float32)[:, None]
            ),
            unit_weight_sum=bool(np.all(w_sum_f64 == 1.0)),
            is_contiguous_all=_is_contiguous_full(local_idx, total),
        )

    return two_batch, three_batch, oop_batch, local_batch, tuple(fallback)


def _batch_two_particle_positions(
    batch: _TwoParticleBatch,
    positions: mx.array,
    cell: Cell | None,
) -> mx.array:
    r1 = positions[batch.p1]
    r2 = positions[batch.p2]
    if cell is None:
        return batch.w1 * r1 + batch.w2 * r2
    d12 = cell.minimum_image(r2 - r1)
    base = r1 if batch.unit_weight_sum else batch.w_sum * r1
    return base + batch.w2 * d12


def _batch_three_particle_positions(
    batch: _ThreeParticleBatch,
    positions: mx.array,
    cell: Cell | None,
) -> mx.array:
    r1 = positions[batch.p1]
    r2 = positions[batch.p2]
    r3 = positions[batch.p3]
    if cell is None:
        return batch.w1 * r1 + batch.w2 * r2 + batch.w3 * r3
    d12 = cell.minimum_image(r2 - r1)
    d13 = cell.minimum_image(r3 - r1)
    base = r1 if batch.unit_weight_sum else batch.w_sum * r1
    return base + batch.w2 * d12 + batch.w3 * d13


def _batch_out_of_plane_positions(
    batch: _OutOfPlaneBatch,
    positions: mx.array,
    cell: Cell | None,
) -> mx.array:
    r1 = positions[batch.p1]
    r2 = positions[batch.p2]
    r3 = positions[batch.p3]
    v12 = r2 - r1 if cell is None else cell.minimum_image(r2 - r1)
    v13 = r3 - r1 if cell is None else cell.minimum_image(r3 - r1)
    cross = _cross(v12, v13)
    cross_sq = mx.sum(cross * cross, axis=-1, keepdims=True)
    cross_unit = cross / mx.sqrt(mx.maximum(cross_sq, 1e-12))
    if cell is None:
        base = batch.w1 * r1 + batch.w2 * r2 + batch.w3 * r3
    else:
        origin = r1 if batch.unit_weight_sum else batch.w_sum * r1
        base = origin + batch.w2 * v12 + batch.w3 * v13
    return base + batch.distance * cross_unit


def _batch_local_coordinates_positions(
    batch: _LocalCoordinatesBatch,
    positions: mx.array,
    cell: Cell | None,
) -> mx.array:
    r1 = positions[batch.p1]
    r2 = positions[batch.p2]
    r3 = positions[batch.p3]
    v12 = r2 - r1 if cell is None else cell.minimum_image(r2 - r1)
    v13 = r3 - r1 if cell is None else cell.minimum_image(r3 - r1)
    v12_sq = mx.sum(v12 * v12, axis=-1, keepdims=True)
    u1 = v12 / mx.sqrt(mx.maximum(v12_sq, 1e-12))
    cross = _cross(u1, v13)
    cross_sq = mx.sum(cross * cross, axis=-1, keepdims=True)
    u3 = cross / mx.sqrt(mx.maximum(cross_sq, 1e-12))
    u2 = _cross(u3, u1)
    if cell is None:
        base = batch.w1 * r1 + batch.w2 * r2 + batch.w3 * r3
    else:
        origin = r1 if batch.unit_weight_sum else batch.w_sum * r1
        base = origin + batch.w2 * v12 + batch.w3 * v13
    return base + batch.local_x * u1 + batch.local_y * u2 + batch.local_z * u3


def _batch_out_of_plane_forces(
    batch: _OutOfPlaneBatch,
    positions: mx.array,
    vs_forces: mx.array,
    cell: Cell | None,
) -> tuple[mx.array, mx.array, mx.array]:
    r1 = positions[batch.p1]
    r2 = positions[batch.p2]
    r3 = positions[batch.p3]
    v12 = r2 - r1 if cell is None else cell.minimum_image(r2 - r1)
    v13 = r3 - r1 if cell is None else cell.minimum_image(r3 - r1)
    cross = _cross(v12, v13)
    cross_sq = mx.sum(cross * cross, axis=-1, keepdims=True)
    cross_norm = mx.sqrt(mx.maximum(cross_sq, 1e-12))
    cross_unit = cross / cross_norm
    g_unit = batch.distance * vs_forces
    dot = mx.sum(g_unit * cross_unit, axis=-1, keepdims=True)
    g_cross = mx.where(cross_sq > 1e-12, g_unit - dot * cross_unit, g_unit) / cross_norm
    g_v12 = _cross(v13, g_cross)
    g_v13 = _cross(g_cross, v12)
    f1 = batch.w1 * vs_forces - g_v12 - g_v13
    f2 = batch.w2 * vs_forces + g_v12
    f3 = batch.w3 * vs_forces + g_v13
    return f1, f2, f3


def _batch_local_coordinates_forces(
    batch: _LocalCoordinatesBatch,
    positions: mx.array,
    vs_forces: mx.array,
    cell: Cell | None,
) -> tuple[mx.array, mx.array, mx.array]:
    r1 = positions[batch.p1]
    r2 = positions[batch.p2]
    r3 = positions[batch.p3]
    v12 = r2 - r1 if cell is None else cell.minimum_image(r2 - r1)
    v13 = r3 - r1 if cell is None else cell.minimum_image(r3 - r1)
    v12_sq = mx.sum(v12 * v12, axis=-1, keepdims=True)
    v12_norm = mx.sqrt(mx.maximum(v12_sq, 1e-12))
    u1 = v12 / v12_norm
    cross = _cross(u1, v13)
    cross_sq = mx.sum(cross * cross, axis=-1, keepdims=True)
    cross_norm = mx.sqrt(mx.maximum(cross_sq, 1e-12))
    u3 = cross / cross_norm
    g_u1 = batch.local_x * vs_forces
    g_u2 = batch.local_y * vs_forces
    g_u3 = batch.local_z * vs_forces
    g_u3 = g_u3 + _cross(u1, g_u2)
    g_u1 = g_u1 + _cross(g_u2, u3)
    dot_u3 = mx.sum(g_u3 * u3, axis=-1, keepdims=True)
    g_cross = mx.where(cross_sq > 1e-12, g_u3 - dot_u3 * u3, g_u3) / cross_norm
    g_u1 = g_u1 + _cross(v13, g_cross)
    g_v13 = _cross(g_cross, u1)
    dot_u1 = mx.sum(g_u1 * u1, axis=-1, keepdims=True)
    g_v12 = mx.where(v12_sq > 1e-12, g_u1 - dot_u1 * u1, g_u1) / v12_norm
    f1 = batch.w1 * vs_forces - g_v12 - g_v13
    f2 = batch.w2 * vs_forces + g_v12
    f3 = batch.w3 * vs_forces + g_v13
    return f1, f2, f3


def _compute_batched_positions(
    n_virtual_sites: int,
    positions: mx.array,
    cell: Cell | None,
    *,
    two_particle: _TwoParticleBatch | None,
    three_particle: _ThreeParticleBatch | None,
    out_of_plane: _OutOfPlaneBatch | None,
    local_coordinates: _LocalCoordinatesBatch | None,
    fallback_sites: tuple[tuple[int, object], ...],
) -> mx.array:
    """Compute all virtual-site positions from compiled family batches."""

    if n_virtual_sites == 0:
        return mx.zeros((0, 3), dtype=positions.dtype)
    if two_particle is not None and two_particle.is_contiguous_all:
        return _batch_two_particle_positions(two_particle, positions, cell)
    if three_particle is not None and three_particle.is_contiguous_all:
        return _batch_three_particle_positions(three_particle, positions, cell)
    if out_of_plane is not None and out_of_plane.is_contiguous_all:
        return _batch_out_of_plane_positions(out_of_plane, positions, cell)
    if local_coordinates is not None and local_coordinates.is_contiguous_all:
        return _batch_local_coordinates_positions(local_coordinates, positions, cell)

    vs_positions = mx.zeros((n_virtual_sites, 3), dtype=positions.dtype)
    if two_particle is not None:
        vs_positions = vs_positions.at[two_particle.site_indices].add(
            _batch_two_particle_positions(two_particle, positions, cell)
        )
    if three_particle is not None:
        vs_positions = vs_positions.at[three_particle.site_indices].add(
            _batch_three_particle_positions(three_particle, positions, cell)
        )
    if out_of_plane is not None:
        vs_positions = vs_positions.at[out_of_plane.site_indices].add(
            _batch_out_of_plane_positions(out_of_plane, positions, cell)
        )
    if local_coordinates is not None:
        vs_positions = vs_positions.at[local_coordinates.site_indices].add(
            _batch_local_coordinates_positions(local_coordinates, positions, cell)
        )
    for idx, site in fallback_sites:
        vs_positions = vs_positions.at[idx].add(site.compute_position(positions, cell=cell))
    return vs_positions


def compute_virtual_site_positions(
    virtual_sites: tuple,
    positions: mx.array,
    cell: Cell | None = None,
) -> mx.array:
    """Compute positions for a sequence of virtual sites given parent atom positions.

    Args:
        virtual_sites: Tuple of virtual-site geometry definitions.
        positions: Parent-atom Cartesian positions, shape ``(n_real_atoms, 3)``.
        cell: Optional periodic cell used to reconstruct parent displacements
            with the minimum-image convention. Defaults to ``None``.

    Returns:
        Array of reconstructed virtual-site positions with shape
        ``(len(virtual_sites), 3)``.
    """

    positions = as_mx_array(positions)
    if not virtual_sites:
        return mx.zeros((0, 3), dtype=positions.dtype)
    two_batch, three_batch, oop_batch, local_batch, fallback = _compile_virtual_site_batches(
        tuple(virtual_sites)
    )
    return _compute_batched_positions(
        len(virtual_sites),
        positions,
        cell,
        two_particle=two_batch,
        three_particle=three_batch,
        out_of_plane=oop_batch,
        local_coordinates=local_batch,
        fallback_sites=fallback,
    )


def _redistribute_vs_forces_linear(
    parents: tuple[int, ...], weights: tuple[float, ...], vs_force: mx.array
) -> dict[int, mx.array]:
    """Redistribute force for linear-combination virtual sites (constant weights)."""

    contributions = {}
    for idx, weight in zip(parents, weights, strict=True):
        contributions[idx] = weight * vs_force
    return contributions


def _redistribute_vs_forces_vjp(
    vs: OutOfPlane | LocalCoordinates,
    positions: mx.array,
    vs_force: mx.array,
    cell: Cell | None = None,
) -> dict[int, mx.array]:
    """Redistribute force via VJP for position-dependent virtual-site geometries."""

    def scalar_product(pos: mx.array) -> mx.array:
        vs_pos = vs.compute_position(pos, cell=cell)
        return mx.sum(vs_force * vs_pos)

    grad = mx.grad(scalar_product)(positions)
    contributions = {}
    for parent_idx in vs.parent_atoms:
        contributions[parent_idx] = grad[parent_idx]
    return contributions


def redistribute_virtual_site_force(
    vs: TwoParticleAverage | ThreeParticleAverage | OutOfPlane | LocalCoordinates,
    positions: mx.array,
    vs_force: mx.array,
    cell: Cell | None = None,
) -> dict[int, mx.array]:
    """Distribute the force on a single virtual site to its parent atoms.

    For linear-combination types (TwoParticleAverage, ThreeParticleAverage) the
    redistribution uses the constant weights. For position-dependent types
    (OutOfPlane, LocalCoordinates) a vector-Jacobian product (VJP) is computed
    via ``mx.grad``.

    Args:
        vs: Virtual-site geometry definition.
        positions: Cartesian positions containing the parent atoms.
        vs_force: Force vector acting on the virtual site, shape ``(3,)``.
        cell: Optional periodic cell used for minimum-image parent
            displacements in position-dependent virtual sites. Defaults to
            ``None``.

    Returns:
        Mapping from each parent atom index to its redistributed force vector.
    """

    if isinstance(vs, TwoParticleAverage):
        return _redistribute_vs_forces_linear(
            (vs.particle1, vs.particle2),
            (vs.weight1, vs.weight2),
            vs_force,
        )
    if isinstance(vs, ThreeParticleAverage):
        return _redistribute_vs_forces_linear(
            (vs.particle1, vs.particle2, vs.particle3),
            (vs.weight1, vs.weight2, vs.weight3),
            vs_force,
        )
    if isinstance(vs, (OutOfPlane, LocalCoordinates)):
        return _redistribute_vs_forces_vjp(vs, positions, vs_force, cell=cell)
    msg = f"Unsupported virtual site type: {type(vs).__name__}"
    raise TypeError(msg)


@dataclass(frozen=True)
class VirtualSiteManager:
    """Manages virtual site position reconstruction and force redistribution.

    Real atom indices occupy positions ``0 .. n_real_atoms - 1``. Virtual
    site indices follow at ``n_real_atoms .. n_real_atoms + n_virtual_sites - 1``
    in the same order as ``virtual_sites``.
    """

    virtual_sites: tuple
    n_real_atoms: int
    _two_particle: _TwoParticleBatch | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _three_particle: _ThreeParticleBatch | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _out_of_plane: _OutOfPlaneBatch | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _local_coordinates: _LocalCoordinatesBatch | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _fallback_sites: tuple[tuple[int, object], ...] = field(
        default=(), init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        sites = tuple(self.virtual_sites)
        object.__setattr__(self, "virtual_sites", sites)
        two_batch, three_batch, oop_batch, local_batch, fallback = _compile_virtual_site_batches(
            sites
        )
        object.__setattr__(self, "_two_particle", two_batch)
        object.__setattr__(self, "_three_particle", three_batch)
        object.__setattr__(self, "_out_of_plane", oop_batch)
        object.__setattr__(self, "_local_coordinates", local_batch)
        object.__setattr__(self, "_fallback_sites", fallback)

    @property
    def n_virtual_sites(self) -> int:
        """Number of managed virtual sites."""

        return len(self.virtual_sites)

    @property
    def n_total_atoms(self) -> int:
        """Total atom count: real atoms plus virtual sites."""

        return self.n_real_atoms + len(self.virtual_sites)

    def _compute_vs_positions(
        self,
        real_positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        return _compute_batched_positions(
            len(self.virtual_sites),
            real_positions,
            cell,
            two_particle=self._two_particle,
            three_particle=self._three_particle,
            out_of_plane=self._out_of_plane,
            local_coordinates=self._local_coordinates,
            fallback_sites=self._fallback_sites,
        )

    def extend_positions(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Append virtual site positions to real-atom positions.

        Args:
            positions: Real-atom Cartesian positions, shape
                ``(n_real_atoms, 3)``.
            cell: Optional periodic cell used to reconstruct parent
                displacements with the minimum-image convention. Defaults to
                ``None``.

        Returns:
            An array of shape ``(n_total_atoms, 3)`` whose first
            ``n_real_atoms`` rows equal ``positions`` and whose remaining rows
            are reconstructed from the parent atoms.
        """

        positions = as_mx_array(positions)
        if not self.virtual_sites:
            return positions
        vs_positions = self._compute_vs_positions(positions, cell=cell)
        return mx.concatenate([positions, vs_positions], axis=0)

    def reconstruct_positions(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Recompute virtual site rows from current parent atom positions.

        Args:
            positions: Full Cartesian positions with shape
                ``(n_total_atoms, 3)``. The first ``n_real_atoms`` rows are
                kept unchanged and the remaining rows are overwritten.
            cell: Optional periodic cell used to reconstruct parent
                displacements with the minimum-image convention. Defaults to
                ``None``.

        Returns:
            Positions array with refreshed virtual-site coordinates.
        """

        positions = as_mx_array(positions)
        if not self.virtual_sites:
            return positions
        real_positions = positions[: self.n_real_atoms]
        vs_positions = self._compute_vs_positions(real_positions, cell=cell)
        return mx.concatenate([real_positions, vs_positions], axis=0)

    def redistribute_forces(
        self,
        forces: mx.array,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Redistribute virtual site forces to parent atoms.

        Args:
            forces: Forces on real atoms and virtual sites, shape
                ``(n_total_atoms, 3)``.
            positions: Positions of real atoms and virtual sites, shape
                ``(n_total_atoms, 3)``.
            cell: Optional periodic cell used for minimum-image parent
                displacements in position-dependent virtual sites. Defaults to
                ``None``.

        Returns:
            Real-atom forces of shape ``(n_real_atoms, 3)`` with each virtual
            site's force accumulated onto its parent atoms.
        """

        forces = as_mx_array(forces)
        if not self.virtual_sites:
            return forces[: self.n_real_atoms]
        real_forces = forces[: self.n_real_atoms]
        vs_forces = forces[self.n_real_atoms :]

        if self._two_particle is not None:
            batch = self._two_particle
            f_vs = vs_forces if batch.is_contiguous_all else vs_forces[batch.site_indices]
            real_forces = (
                real_forces.at[batch.p1]
                .add(batch.w1 * f_vs)
                .at[batch.p2]
                .add(batch.w2 * f_vs)
            )
        if self._three_particle is not None:
            batch = self._three_particle
            f_vs = vs_forces if batch.is_contiguous_all else vs_forces[batch.site_indices]
            real_forces = (
                real_forces.at[batch.p1]
                .add(batch.w1 * f_vs)
                .at[batch.p2]
                .add(batch.w2 * f_vs)
                .at[batch.p3]
                .add(batch.w3 * f_vs)
            )
        if self._out_of_plane is not None:
            positions = as_mx_array(positions)
            batch = self._out_of_plane
            f_vs = vs_forces if batch.is_contiguous_all else vs_forces[batch.site_indices]
            f1, f2, f3 = _batch_out_of_plane_forces(batch, positions, f_vs, cell)
            real_forces = (
                real_forces.at[batch.p1]
                .add(f1)
                .at[batch.p2]
                .add(f2)
                .at[batch.p3]
                .add(f3)
            )
        if self._local_coordinates is not None:
            positions = as_mx_array(positions)
            batch = self._local_coordinates
            f_vs = vs_forces if batch.is_contiguous_all else vs_forces[batch.site_indices]
            f1, f2, f3 = _batch_local_coordinates_forces(batch, positions, f_vs, cell)
            real_forces = (
                real_forces.at[batch.p1]
                .add(f1)
                .at[batch.p2]
                .add(f2)
                .at[batch.p3]
                .add(f3)
            )
        if self._fallback_sites:
            positions = as_mx_array(positions)
            for idx, vs in self._fallback_sites:
                vs_force = vs_forces[idx]
                contributions = redistribute_virtual_site_force(
                    vs,
                    positions,
                    vs_force,
                    cell=cell,
                )
                for parent_idx, parent_force in contributions.items():
                    real_forces = real_forces.at[parent_idx].add(parent_force)
        return real_forces


__all__ = [
    "LocalCoordinates",
    "OutOfPlane",
    "TIP4P_EW_HOH_ANGLE_DEGREES",
    "TIP4P_EW_OH_DISTANCE_ANGSTROM",
    "TIP4P_EW_OM_DISTANCE_ANGSTROM",
    "ThreeParticleAverage",
    "TwoParticleAverage",
    "VirtualSiteManager",
    "compute_virtual_site_positions",
    "redistribute_virtual_site_force",
    "tip4p_ew_m_site_weights",
    "tip4p_ew_reference_positions",
    "tip4p_ew_virtual_site",
]
