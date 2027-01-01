"""Multi-image neighbor graphs for MLX interatomic potentials.

`MLIPGraph` keeps one nearest image for each pair. A model with a long cutoff needs
every image, because an atom in a small cell meets the same neighbor many times. This
module builds that graph in two stages:

1. The host lists all directed edges within the cutoff plus a skin. The list stays
   valid until the atoms or the cell have moved too far.
2. At each evaluation the device packs the edges that the model keeps into a smaller
   dense array.

Edge ``(i, j, S)`` has the vector ``x_j - x_i + S h``. Here ``h`` is the row-vector cell,
``S`` holds integer image shifts, and ``x`` are positions wrapped into the cell. The
reverse edge ``(j, i, -S)`` is always present. Lengths use the unit of the caller.

A model whose edge features depend on the distance alone can work on half of the edges.
`pair_table` lists each edge and its reverse once, and `PairList` holds such lists on the device.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from scipy.spatial import cKDTree

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, as_mx_array

CAPACITY_BUCKETS = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
MAX_CANDIDATE_EDGES = 1024
MAX_KEPT_EDGES = 256
_MAX_IMAGE_ROWS = 10_000_000
_GRAPH_BUILD_ADMISSION = _admission.Workspace()


def edge_capacity(
    counts: np.ndarray | mx.array,
    *,
    limit: int,
    minimum: int = 0,
    atom_indices: np.ndarray | None = None,
) -> int:
    """Choose the array width that holds the largest edge count.

    Widths come from a fixed list, so small changes in the count do not change array
    shapes. An excessive count is an error. Edges are never dropped to fit.

    Args:
        counts: Edge count of each local atom.
        limit: Largest accepted count.
        minimum: Width that the result must reach. Pass the current width to keep it
            from shrinking.
        atom_indices: Global index of each local atom for the error message.

    Returns:
        The smallest listed width that is not below any count or ``minimum``.

    Raises:
        ValueError: If an atom has more than ``limit`` edges, or if ``limit`` or
            ``minimum`` is above the largest listed width.
    """

    if max(limit, minimum) > CAPACITY_BUCKETS[-1]:
        raise ValueError(f"limit and minimum must not exceed {CAPACITY_BUCKETS[-1]}")
    counts = np.asarray(counts)
    worst = int(np.argmax(counts))
    largest = int(counts[worst])
    if largest > limit:
        atom = worst if atom_indices is None else int(atom_indices[worst])
        raise ValueError(f"atom {atom} has {largest} edges, above the limit of {limit}")
    return next(width for width in CAPACITY_BUCKETS if width >= max(largest, minimum))


@dataclass(frozen=True)
class CandidateGraph:
    """All directed edges within the cutoff plus the skin, for one reference geometry.

    ``A`` is the number of active atoms and ``K`` the array width. Unused slots point to
    their own atom and to their own slot, so every index is safe to gather.

    Attributes:
        neighbors: Local index of the neighbor in each slot, shape ``(A, K)``.
        shifts: Integer image shifts for the wrapped reference positions, shape
            ``(A, K, 3)``.
        mask: True for real edges, shape ``(A, K)``.
        reverse: Flat slot ``row * K + column`` of the reverse edge, shape ``(A, K)``.
        active_indices: Global index of each local atom, shape ``(A,)``.
        atom_count: Number of atoms in the complete system.
        cutoff: Interaction radius that the graph must cover.
        skin: Extra radius of the list.
        periodic: Periodicity of each cell axis.
        reference_positions: Wrapped positions used for the build, shape ``(A, 3)``.
        reference_cell: Cell used for the build, shape ``(3, 3)``. Rows of open axes are
            unit vectors orthogonal to the periodic rows.
    """

    neighbors: mx.array
    shifts: mx.array
    mask: mx.array
    reverse: mx.array
    active_indices: np.ndarray
    atom_count: int
    cutoff: float
    skin: float
    periodic: tuple[bool, bool, bool]
    reference_positions: np.ndarray
    reference_cell: np.ndarray
    _active_indices_mx: mx.array = field(init=False, repr=False, compare=False)
    _ref_positions_f32: mx.array = field(init=False, repr=False, compare=False)
    _ref_cell_f32: mx.array = field(init=False, repr=False, compare=False)
    _ref_cell_inv_f32: mx.array = field(init=False, repr=False, compare=False)
    _periodic_mx: mx.array = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_active_indices_mx",
            as_mx_array(self.active_indices, dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_ref_positions_f32",
            as_mx_array(self.reference_positions, dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "_ref_cell_f32",
            as_mx_array(self.reference_cell, dtype=mx.float32),
        )
        ref_inv = np.linalg.inv(self.reference_cell) if any(self.periodic) else np.eye(3)
        object.__setattr__(
            self,
            "_ref_cell_inv_f32",
            as_mx_array(ref_inv, dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "_periodic_mx",
            as_mx_array(np.asarray(self.periodic, dtype=bool), dtype=mx.bool_),
        )

    def _can_follow_on_device(
        self, positions: np.ndarray | mx.array, dtype: mx.Dtype
    ) -> bool:
        return (
            isinstance(positions, mx.array)
            and positions.dtype == mx.float32
            and dtype != mx.float64
        )

    def _cell_transform_3x3(
        self, cell: Cell | np.ndarray | None
    ) -> tuple[mx.array, mx.array, mx.array | None, float]:
        """Compute 3x3 FP32 cell arrays and shrink factor without touching atom coordinates."""

        if not any(self.periodic):
            return self._ref_cell_f32, self._ref_cell_inv_f32, None, 1.0
        matrix, _ = _host_cell(cell, self.periodic)
        if np.array_equal(matrix, self.reference_cell):
            return self._ref_cell_f32, self._ref_cell_inv_f32, None, 1.0
        axes = np.flatnonzero(self.periodic)
        start = self.reference_cell[axes]
        deformation = np.eye(3) + np.linalg.pinv(start) @ (matrix[axes] - start)
        shrink = float(np.linalg.svd(deformation, compute_uv=False)[-1])
        inv_matrix = np.linalg.inv(matrix)
        return (
            mx.array(matrix, dtype=mx.float32),
            mx.array(inv_matrix, dtype=mx.float32),
            mx.array(deformation, dtype=mx.float32),
            shrink,
        )

    def _follow_mx(
        self,
        positions: mx.array,
        cell: Cell | np.ndarray | None,
    ) -> tuple[mx.array, mx.array, mx.array, float]:
        """Unwrap active atoms and compute non-affine motion in FP32 on the active MLX device."""

        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
            raise ValueError("positions must have shape (N, 3) with at least one atom")
        if positions.shape[0] != self.atom_count:
            raise ValueError(f"expected {self.atom_count} atoms, got {positions.shape[0]}")
        mat_mx, inv_mat_mx, def_mx, shrink = self._cell_transform_3x3(cell)
        local = positions[self._active_indices_mx]
        ref_pos = self._ref_positions_f32
        mapped_ref = ref_pos if def_mx is None else _lattice_sum(ref_pos, def_mx)
        motion = local - mapped_ref
        if any(self.periodic):
            frac_motion = _lattice_sum(motion, inv_mat_mx)
            wraps = mx.where(self._periodic_mx, mx.round(frac_motion), mx.zeros_like(frac_motion))
            offset = _lattice_sum(wraps, mat_mx)
            return mat_mx, local - offset, motion - offset, shrink
        return mat_mx, local, motion, shrink

    def _covered_geometry_mx(
        self, positions: mx.array, cell: Cell | np.ndarray | None
    ) -> tuple[mx.array, mx.array] | None:
        """Return the cell and unwrapped positions if the current graph covers them."""

        matrix, unwrapped, motion, shrink = self._follow_mx(positions, cell)
        finite = mx.all(mx.isfinite(positions))
        max_sq = mx.max(mx.sum(motion * motion, axis=-1))
        mx.eval(finite, max_sq)
        if not bool(finite.item()):
            raise ValueError("positions must be finite")
        farthest = math.sqrt(float(max_sq.item()))
        if shrink * (self.cutoff + self.skin) - 2.0 * farthest >= self.cutoff:
            return matrix, unwrapped
        return None

    def _vectors_from_local(
        self, unwrapped: mx.array, mat_mx: mx.array, dtype: mx.Dtype
    ) -> mx.array:
        centered = unwrapped - mx.mean(unwrapped, axis=0, keepdims=True)
        points = centered.astype(dtype)
        images = _lattice_sum(self.shifts.astype(dtype), mat_mx.astype(dtype))
        vectors = points[self.neighbors] - points[:, None] + images
        unused = mx.array([self.cutoff + self.skin, 0.0, 0.0], dtype=dtype)
        return mx.where(self.mask[..., None], vectors, unused)

    def covers(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None = None,
    ) -> bool:
        """Report whether the list still holds every edge within the cutoff.

        Let ``F`` map the reference cell to the current cell, and let ``u`` be the motion
        of an atom beyond that map. An unlisted edge is longer than
        ``s (cutoff + skin) - 2 max|u|``, where ``s`` is the smallest singular value of
        ``F``. The list is valid while this bound is not below the cutoff. The periodic
        axes are those of the build.

        Args:
            positions: Positions of the complete system, shape ``(N, 3)``. Atoms may have
                been wrapped by any lattice vector since the build.
            cell: Current cell. Required when an axis is periodic.

        Returns:
            True if the graph can be reused for this geometry.
        """

        if self._can_follow_on_device(positions, mx.float32):
            assert isinstance(positions, mx.array)
            return self._covered_geometry_mx(positions, cell) is not None
        _, _, motion, deformation = self._follow(positions, cell)
        shrink = np.linalg.svd(deformation, compute_uv=False)[-1]
        farthest = np.sqrt(np.max(_squared_length(motion)))
        return bool(shrink * (self.cutoff + self.skin) - 2.0 * farthest >= self.cutoff)

    def edge_vectors(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None = None,
        *,
        dtype: mx.Dtype = mx.float32,
    ) -> mx.array:
        """Compute the vector of every slot for the current geometry.

        Atoms are first moved next to their reference positions, which removes
        wrapping by an integrator. Coordinates are then measured from the mean position,
        so a system far from the origin loses no precision in FP32. FP64 NumPy inputs
        retain FP64 host unwrapping while MLX FP32 inputs stay on device.

        Args:
            positions: Positions of the complete system, shape ``(N, 3)``.
            cell: Current cell. Required when an axis is periodic.
            dtype: Floating-point type of the result. FP64 needs the CPU device.

        Returns:
            Vectors from each atom to its neighbors, shape ``(A, K, 3)``. Unused slots
            hold a fixed nonzero vector, so a later square root has a finite gradient.
        """

        if self._can_follow_on_device(positions, dtype):
            assert isinstance(positions, mx.array)
            mat_mx, unwrapped, _, _ = self._follow_mx(positions, cell)
            if not bool(mx.all(mx.isfinite(positions)).item()):
                raise ValueError("positions must be finite")
            return self._vectors_from_local(unwrapped, mat_mx, dtype)
        matrix, local, _, _ = self._follow(positions, cell)
        points = mx.array(local - local.mean(axis=0), dtype=dtype)
        images = _lattice_sum(self.shifts.astype(dtype), mx.array(matrix, dtype=dtype))
        vectors = points[self.neighbors] - points[:, None] + images
        unused = mx.array([self.cutoff + self.skin, 0.0, 0.0], dtype=dtype)
        return mx.where(self.mask[..., None], vectors, unused)

    def _follow(
        self, positions: np.ndarray | mx.array, cell: Cell | np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the cell, unwrapped local positions, non-affine motion, and cell map."""

        points = _host_positions(positions)
        if len(points) != self.atom_count:
            raise ValueError(f"expected {self.atom_count} atoms, got {len(points)}")
        matrix, _ = _host_cell(cell, self.periodic)
        # This map takes the periodic reference vectors to the current ones and leaves
        # every direction outside their span unchanged.
        axes = np.flatnonzero(self.periodic)
        start = self.reference_cell[axes]
        deformation = np.eye(3) + np.linalg.pinv(start) @ (matrix[axes] - start)
        local = points[self.active_indices]
        motion = local - self.reference_positions @ deformation
        wraps = np.where(self.periodic, np.rint(motion @ np.linalg.inv(matrix)), 0.0)
        offset = _lattice_sum(wraps, matrix)
        return matrix, local - offset, motion - offset, deformation


def build_candidate_graph(
    positions: np.ndarray | mx.array,
    cell: Cell | np.ndarray | None = None,
    *,
    cutoff: float,
    skin: float = 0.5,
    pbc: Sequence[bool] | None = None,
    active_indices: Sequence[int] | np.ndarray | None = None,
    minimum_capacity: int = 0,
) -> CandidateGraph:
    """List every directed edge within ``cutoff + skin``, including all images.

    An atom is its own neighbor through a nonzero shift, but never at zero shift. The
    search runs on the host in FP64. Edges are sorted by atom, neighbor, and shift.

    Args:
        positions: Positions of the complete system, shape ``(N, 3)``. They may lie
            outside the cell.
        cell: Row-vector cell, or ``None`` for a molecule. Pass a NumPy matrix to keep
            FP64 precision, because `Cell` stores FP32.
        cutoff: Interaction radius of the model.
        skin: Extra radius that lets the list be reused.
        pbc: Periodicity of each axis. The default is periodic along all axes when a cell
            is given. The cell row of an open axis is ignored and may be zero.
        active_indices: Unique atom indices that become nodes, in local order. The
            default is all atoms. Other atoms do not enter the graph.
        minimum_capacity: Smallest array width to use.

    Returns:
        The graph with its reference geometry.

    Raises:
        ValueError: If an input is invalid or the density is above the edge limit.
    """

    _check_radii(cutoff, skin)
    points = _host_positions(positions)
    active = _active_atoms(active_indices, len(points))
    matrix, periodic = _host_cell(cell, pbc)
    local = points[active]
    wraps = np.where(periodic, np.floor(local @ np.linalg.inv(matrix)), 0.0)
    wrapped = local - _lattice_sum(wraps, matrix)
    source, target, shift, reverse = _directed_edges(wrapped, matrix, periodic, cutoff + skin)

    counts = np.bincount(source, minlength=len(active))
    width = edge_capacity(
        counts, limit=MAX_CANDIDATE_EDGES, minimum=minimum_capacity, atom_indices=active
    )
    # Dense index and image-shift staging plus the resulting MLX graph buffers.
    _GRAPH_BUILD_ADMISSION.check(len(active) * width * 64)
    first = np.cumsum(counts) - counts
    slot = source * width + np.arange(len(source)) - first[source]
    shape = (len(active), width)
    neighbors = np.repeat(np.arange(len(active)), width)
    reverse_slot = np.arange(neighbors.size)
    shifts = np.zeros((neighbors.size, 3), dtype=np.int32)
    mask = np.zeros(neighbors.size, dtype=bool)
    neighbors[slot], reverse_slot[slot], shifts[slot], mask[slot] = (
        target,
        slot[reverse],
        shift,
        True,
    )
    return CandidateGraph(
        neighbors=as_mx_array(neighbors.reshape(shape), dtype=mx.int32),
        shifts=as_mx_array(shifts.reshape(*shape, 3), dtype=mx.int32),
        mask=as_mx_array(mask.reshape(shape), dtype=mx.bool_),
        reverse=as_mx_array(reverse_slot.reshape(shape), dtype=mx.int32),
        active_indices=active,
        atom_count=len(points),
        cutoff=float(cutoff),
        skin=float(skin),
        periodic=tuple(bool(axis) for axis in periodic),
        reference_positions=wrapped,
        reference_cell=matrix,
    )


class CandidateGraphManager:
    """Reuse one candidate graph along a trajectory and rebuild it when needed.

    Attributes:
        graph: Current graph, or ``None`` before the first update.
        rebuild_count: Number of builds so far.
    """

    def __init__(
        self,
        cutoff: float,
        *,
        skin: float = 0.5,
        pbc: Sequence[bool] | None = None,
        active_indices: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Set the options that every build uses.

        Args:
            cutoff: Interaction radius of the model.
            skin: Extra radius that lets the list be reused.
            pbc: Periodicity of each axis. See `build_candidate_graph`.
            active_indices: Atoms that become nodes. See `build_candidate_graph`.

        Raises:
            ValueError: If a radius or ``pbc`` is invalid. ``active_indices`` is checked at the
                first build, when the number of atoms is known.
        """

        _check_radii(cutoff, skin)
        self.graph: CandidateGraph | None = None
        self.rebuild_count = 0
        self._options = {
            "cutoff": cutoff,
            "skin": skin,
            # Copies, so later changes to the arrays of the caller have no effect.
            "pbc": None if pbc is None else _periodic_axes(pbc),
            "active_indices": None if active_indices is None else np.array(active_indices),
        }

    def _rebuild(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None,
    ) -> CandidateGraph:
        width = 0 if self.graph is None else self.graph.neighbors.shape[1]
        self.graph = build_candidate_graph(positions, cell, minimum_capacity=width, **self._options)
        self.rebuild_count += 1
        return self.graph

    def update(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None = None,
    ) -> CandidateGraph:
        """Return a graph that covers this geometry.

        The array width never shrinks between rebuilds, so shapes settle quickly. The
        atom count must stay the same.

        Args:
            positions: Positions of the complete system, shape ``(N, 3)``.
            cell: Current cell, or ``None`` for a molecule.

        Returns:
            The previous graph if it is still valid, otherwise a new one.
        """

        # Without an explicit ``pbc``, adding or removing the cell changes the periodic axes.
        periodic = tuple(_host_cell(cell, self._options["pbc"])[1])
        if (
            self.graph is None
            or self.graph.periodic != periodic
            or not self.graph.covers(positions, cell)
        ):
            return self._rebuild(positions, cell)
        return self.graph

    def update_and_edge_vectors(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None = None,
        *,
        dtype: mx.Dtype = mx.float32,
    ) -> tuple[CandidateGraph, mx.array]:
        """Update the candidate graph and compute edge vectors in a single pass.

        On device-resident MLX FP32 coordinates, avoids redundant unwrapping and
        host copies when the cached candidate graph still covers the geometry.

        Args:
            positions: Positions of the complete system, shape ``(N, 3)``.
            cell: Current cell, or ``None`` for a molecule.
            dtype: Floating-point type of the returned edge vectors.

        Returns:
            Tuple ``(graph, vectors)`` for the current geometry.
        """

        periodic = tuple(_host_cell(cell, self._options["pbc"])[1])
        if (
            self.graph is not None
            and self.graph.periodic == periodic
            and self.graph._can_follow_on_device(positions, dtype)
        ):
            assert isinstance(positions, mx.array)
            covered = self.graph._covered_geometry_mx(positions, cell)
            if covered is not None:
                mat_mx, unwrapped = covered
                return self.graph, self.graph._vectors_from_local(unwrapped, mat_mx, dtype)
            # The failed device check already decided that this list must be rebuilt.
            graph = self._rebuild(positions, cell)
        else:
            graph = self.update(positions, cell)
        return graph, graph.edge_vectors(positions, cell, dtype=dtype)


@dataclass(frozen=True)
class PackedEdges:
    """Edges kept by a model, packed to the front of a dense array of width ``M``.

    The arrays are valid only if no entry of ``counts`` exceeds ``M``. Otherwise discard
    the result, choose a larger width with `edge_capacity`, and pack again.

    Attributes:
        columns: Candidate column of each packed slot, shape ``(A, M)``.
        mask: True for kept edges, shape ``(A, M)``.
        reverse: Flat packed slot ``row * M + column`` of the reverse edge, shape
            ``(A, M)``. Unused slots point to themselves.
        counts: Number of kept edges of each atom, shape ``(A,)``.
    """

    columns: mx.array
    mask: mx.array
    reverse: mx.array
    counts: mx.array

    def gather(self, values: mx.array) -> mx.array:
        """Select packed values from a candidate array.

        Args:
            values: Array of shape ``(A, K)`` or ``(A, K, D)``.

        Returns:
            The values of the packed slots, shape ``(A, M)`` or ``(A, M, D)``. Unused
            slots hold values of rejected edges and must be masked.
        """

        columns = self.columns if values.ndim == 2 else self.columns[..., None]
        return mx.take_along_axis(values, columns, axis=1)


def pack_edges(graph: CandidateGraph, keep: mx.array, capacity: int) -> PackedEdges:
    """Pack the kept edges of each atom and map their reverse edges.

    The keep rule enters through ``mx.stop_gradient``, so this function can run inside a
    differentiated energy.

    Args:
        graph: Candidate graph.
        keep: Boolean array of shape ``(A, K)``. The rule must be symmetric, which means
            that an edge and its reverse edge are both kept or both rejected.
        capacity: Requested width ``M``. The result is never wider than ``K``.

    Returns:
        The packed edges with their counts.

    Raises:
        ValueError: If ``capacity`` is not positive.
    """

    if capacity <= 0:
        raise ValueError("capacity must be positive")
    rows, candidates = graph.neighbors.shape
    width = min(capacity, candidates)
    keep = mx.stop_gradient(keep & graph.mask)
    column = mx.arange(candidates)
    order = mx.argsort(mx.where(keep, column, column + candidates), axis=1)[:, :width]
    # A count above the width is reported to the caller. The clip only keeps the
    # discarded reverse map inside the array.
    packed_column = mx.minimum(mx.cumsum(keep.astype(mx.int32), axis=1) - 1, width - 1)
    mask = mx.take_along_axis(keep, order, axis=1)
    neighbor = mx.take_along_axis(graph.neighbors, order, axis=1)
    reverse_candidate = mx.take_along_axis(graph.reverse, order, axis=1)
    reverse = neighbor * width + packed_column.reshape(-1)[reverse_candidate]
    own = mx.arange(rows * width).reshape(rows, width)
    return PackedEdges(
        columns=order,
        mask=mask,
        reverse=mx.where(mask, reverse, own),
        counts=mx.sum(keep, axis=1),
    )


def edge_derivatives(
    graph: CandidateGraph, vectors: mx.array, gradient: mx.array
) -> tuple[mx.array, mx.array]:
    """Convert the energy gradient on edge vectors to forces and a strain derivative.

    Energy depends on geometry only through the edge vectors ``d``. With
    ``g = dE/dd``, the force on atom ``i`` is the sum of ``g`` over its edges minus the
    sum over the edges that point to it. The strain derivative at fixed fractional
    coordinates is the sum of ``d_a g_b`` over all edges.

    Args:
        graph: Candidate graph.
        vectors: Edge vectors of all candidates, shape ``(A, K, 3)``.
        gradient: Energy gradient for ``vectors``, same shape.

    Returns:
        Forces of the complete system with shape ``(N, 3)``, zero for inactive atoms, and
        the strain derivative with shape ``(3, 3)``. Divide its symmetric part by the
        volume for the stress. The MD virial is its negative.
    """

    gradient = mx.where(graph.mask[..., None], gradient, 0.0)
    incoming = gradient.reshape(-1, 3)[graph.reverse]
    forces = mx.zeros((graph.atom_count, 3), dtype=gradient.dtype)
    forces[graph._active_indices_mx] = mx.sum(gradient - incoming, axis=1)
    strain = mx.sum(vectors[..., None] * gradient[..., None, :], axis=(0, 1))
    return forces, strain


class PairTable(NamedTuple):
    """Unpadded host arrays of the pairs in one structure. See `PairList` for the meaning.

    ``source`` is the flat candidate slot that holds the vector of each pair.
    """

    first: np.ndarray
    second: np.ndarray
    neighbors: np.ndarray
    slots: np.ndarray
    signs: np.ndarray
    degree: np.ndarray
    source: np.ndarray


@dataclass(frozen=True)
class PairList:
    """Pairs of neighboring atoms, each stored once, for one structure or several.

    ``P`` is the number of pairs, ``A`` the number of atoms and ``S`` the width of the neighbor
    table. The vector of a pair points from ``first`` to ``second``. The neighbor table lists
    each pair twice, once for each atom, with the used slots in front.

    Attributes:
        first: First atom of each pair, shape ``(P,)``. Padding holds -1.
        second: Second atom of each pair, shape ``(P,)``. Padding holds -1.
        neighbors: Neighbor in each slot, shape ``(A, S)``.
        slots: Pair in each slot, shape ``(A, S)``.
        signs: 1 if the pair vector points to the neighbor, -1 if it points to the atom itself,
            and 0 in unused slots, shape ``(A, S)``. The type is that of the model.
        degree: Number of used slots of each atom, shape ``(A,)``.
    """

    first: mx.array
    second: mx.array
    neighbors: mx.array
    slots: mx.array
    signs: mx.array
    degree: mx.array

    @property
    def width(self) -> int:
        """Width of the neighbor table."""

        return self.slots.shape[1]

    def arrays(self) -> tuple[mx.array, ...]:
        """Return all arrays in the order of the attributes, for a compiled function."""

        return self.first, self.second, self.neighbors, self.slots, self.signs, self.degree

    def directed_slots(self) -> mx.array:
        """Return the slots for arrays with one row for each direction of each pair.

        Row ``p`` belongs to the first atom of pair ``p`` as the owner of the slot, and row
        ``P + p`` to the second atom.

        Returns:
            Rows with the shape ``(A, S)`` of the neighbor table.
        """

        return self.slots + self.first.shape[0] * (self.signs < 0).astype(self.slots.dtype)

    def forces(self, gradient: mx.array) -> mx.array:
        """Convert the energy gradient on pair vectors to forces.

        Args:
            gradient: Derivative of the energy for each pair vector, shape ``(P, 3)``.

        Returns:
            Forces on all atoms, shape ``(A, 3)``.
        """

        return mx.sum(gradient[self.slots] * self.signs[..., None], axis=1)


def pad_count(count: int, *, minimum: int = 1) -> int:
    """Round a count up so that small changes keep the array shape.

    Args:
        count: Number of used entries.
        minimum: Size that the result must reach.

    Returns:
        A size that exceeds ``count`` by at most one part in 16, or by less than one entry for
        small counts.
    """

    size = max(count, minimum, 1)
    step = max(1, 2 ** (size.bit_length() - 5))
    return -(-size // step) * step


def pair_table(graph: CandidateGraph) -> PairTable:
    """List each edge of a graph and its reverse edge as one pair.

    Args:
        graph: Candidate graph.

    Returns:
        Host arrays without padding. The neighbor table is as wide as the largest degree.
    """

    mask = np.asarray(graph.mask)
    rows, columns = mask.shape
    degree = mask.sum(axis=1)
    width = max(int(degree.max(initial=0)), 1)
    own = np.arange(rows * columns).reshape(rows, columns)
    reverse = np.asarray(graph.reverse)
    # An edge is never its own reverse, so exactly one of the two comes first.
    source = own[mask & (own < reverse)]
    index = np.zeros(rows * columns, dtype=np.int64)
    index[source] = np.arange(len(source))
    neighbors = np.asarray(graph.neighbors)
    signs = np.where(mask, np.where(own < reverse, 1, -1), 0)
    return PairTable(
        first=source // columns,
        second=neighbors.reshape(-1)[source],
        neighbors=neighbors[:, :width],
        slots=np.where(mask, index[np.minimum(own, reverse)], 0)[:, :width],
        signs=signs[:, :width],
        degree=degree,
        source=source,
    )


def stack_pairs(
    tables: Sequence[PairTable],
    *,
    atoms: int,
    pairs: int,
    width: int,
    dtype: mx.Dtype = mx.float32,
) -> PairList:
    """Join the pairs of several structures and pad them to a fixed shape.

    Args:
        tables: Pairs of each structure. Atoms are numbered through in this order.
        atoms: Number of atoms after padding.
        pairs: Number of pairs after padding.
        width: Width of the neighbor table after padding.
        dtype: Floating-point type of the signs.

    Returns:
        The joined list on the current device.

    Raises:
        ValueError: If the structures do not fit in the requested shape.
    """

    used_atoms = sum(len(table.degree) for table in tables)
    used_pairs = sum(len(table.first) for table in tables)
    used_width = max(table.neighbors.shape[1] for table in tables)
    if used_atoms > atoms or used_pairs > pairs or used_width > width:
        raise ValueError(
            f"{used_atoms} atoms, {used_pairs} pairs and {used_width} neighbors do not fit in "
            f"{atoms}, {pairs} and {width}"
        )
    first, second = (np.full(pairs, -1, dtype=np.int32) for _ in range(2))
    neighbors, slots, signs = (np.zeros((atoms, width), dtype=np.int32) for _ in range(3))
    degree = np.zeros(atoms, dtype=np.int32)
    atom, pair = 0, 0
    for table in tables:
        rows, columns = table.neighbors.shape
        block = np.s_[atom : atom + rows, :columns]
        used = table.signs != 0
        neighbors[block] = np.where(used, table.neighbors + atom, 0)
        slots[block] = np.where(used, table.slots + pair, 0)
        signs[block] = table.signs
        degree[atom : atom + rows] = table.degree
        count = len(table.first)
        first[pair : pair + count] = table.first + atom
        second[pair : pair + count] = table.second + atom
        atom, pair = atom + rows, pair + count
    return PairList(
        *(mx.array(array) for array in (first, second, neighbors, slots)),
        signs=mx.array(signs, dtype=dtype),
        degree=mx.array(degree),
    )


def _check_radii(cutoff: float, skin: float) -> None:
    if not (np.isfinite(cutoff) and cutoff > 0 and np.isfinite(skin) and skin >= 0):
        raise ValueError("cutoff must be positive and skin must not be negative")


def _periodic_axes(pbc: Sequence[bool]) -> np.ndarray:
    periodic = np.array(pbc, dtype=bool)
    if periodic.shape != (3,):
        raise ValueError("pbc must have one value for each of the three axes")
    return periodic


def _host_positions(positions: np.ndarray | mx.array) -> np.ndarray:
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("positions must have shape (N, 3) with at least one atom")
    if not np.isfinite(points).all():
        raise ValueError("positions must be finite")
    return points


def _active_atoms(active_indices: Sequence[int] | np.ndarray | None, count: int) -> np.ndarray:
    if active_indices is None:
        return np.arange(count)
    active = np.asarray(active_indices)
    if (
        active.ndim != 1
        or not active.size
        or not np.issubdtype(active.dtype, np.integer)
        or np.any((active < 0) | (active >= count))
        or np.unique(active).size != active.size
    ):
        raise ValueError("active_indices must be nonempty, unique, in-range atom indices")
    return active.astype(np.int64)


def _host_cell(
    cell: Cell | np.ndarray | None, pbc: Sequence[bool] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the FP64 cell with replaced open rows, and the periodic axes."""

    periodic = np.full(3, cell is not None) if pbc is None else _periodic_axes(pbc)
    if not periodic.any():
        return np.eye(3), periodic
    if cell is None:
        raise ValueError("a periodic axis needs a cell")
    matrix = np.array(cell.matrix if isinstance(cell, Cell) else cell, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("cell must be a finite (3, 3) matrix")
    # No image is taken along an open axis, so its row is free. Orthogonal unit vectors
    # keep motion along open axes out of the periodic coordinates.
    if not periodic.all():
        given = matrix[periodic]
        matrix[~periodic] = np.linalg.svd(given)[2][len(given) :]
    lengths = np.linalg.norm(matrix, axis=1)
    if abs(np.linalg.det(matrix)) <= 1e-9 * np.prod(lengths):
        raise ValueError("cell vectors must be linearly independent")
    return matrix, periodic


def _lattice_sum(coefficients, matrix):
    """Return ``coefficients @ matrix`` from separate products, for NumPy or MLX arrays.

    Negated coefficients give exactly negated results. A matrix product does not promise
    this, and on Metal it can also round its inputs to TF32.
    """

    return (
        coefficients[..., 0:1] * matrix[0]
        + coefficients[..., 1:2] * matrix[1]
        + coefficients[..., 2:3] * matrix[2]
    )


def _squared_length(vectors: np.ndarray) -> np.ndarray:
    return vectors[:, 0] ** 2 + vectors[:, 1] ** 2 + vectors[:, 2] ** 2


def _periodic_images(
    wrapped: np.ndarray, matrix: np.ndarray, periodic: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """List the atom and shift of every image within ``radius`` of the cell."""

    inverse = np.linalg.inv(matrix)
    fractional = wrapped @ inverse
    atom = np.arange(len(wrapped))
    shift = np.zeros((len(wrapped), 3), dtype=np.int64)
    for axis in np.flatnonzero(periodic):
        # A column norm of the inverse is one over the spacing of the cell planes, so
        # this range is correct for skewed cells as well.
        reach = radius * np.linalg.norm(inverse[:, axis]) + 1e-9
        # Rounding can leave a wrapped atom slightly outside the cell, so the range uses
        # the actual coordinates instead of 0 and 1.
        start = fractional[atom, axis]
        low, high = start.min(), start.max()
        steps_per_side = int(reach + high - low)
        image_rows = len(atom) * (2 * steps_per_side + 1)
        if image_rows > _MAX_IMAGE_ROWS:
            raise ValueError("too many periodic images, check the units of positions and cell")
        # Image-selection indices and three-component shifts, plus tree coordinates.
        _GRAPH_BUILD_ADMISSION.check(64 * image_rows)
        steps = np.arange(-steps_per_side, steps_per_side + 1)
        coordinate = start + steps[:, None]
        near = (coordinate >= low - reach) & (coordinate <= high + reach)
        step, row = np.nonzero(near)
        atom, shift = atom[row], shift[row]
        shift[:, axis] = steps[step]
    return atom, shift


def _directed_edges(
    wrapped: np.ndarray, matrix: np.ndarray, periodic: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted sources, targets, shifts, and the position of each reverse edge."""

    count = len(wrapped)
    image_atom, image_shift = _periodic_images(wrapped, matrix, periodic, radius)
    images = cKDTree(wrapped[image_atom] + _lattice_sum(image_shift, matrix))
    centers = cKDTree(wrapped)
    # Search slightly too far. The exact test below decides.
    search = radius * (1.0 + 1e-9)
    found_count = centers.count_neighbors(images, search)
    if found_count > (MAX_CANDIDATE_EDGES + 1) * count:
        raise ValueError(
            f"atoms have more than {MAX_CANDIDATE_EDGES} edges on average, "
            "check the units of positions and cell"
        )
    # Sparse records, FP64 displacement scratch and sorted edge/reverse arrays.
    _GRAPH_BUILD_ADMISSION.check(int(found_count) * 128)
    found = centers.sparse_distance_matrix(images, search, output_type="ndarray")
    source = found["i"].astype(np.int64)
    target, shift = image_atom[found["j"]], image_shift[found["j"]]
    # An edge and its reverse give exactly opposite vectors here, so rounding at the
    # radius can never keep one of them without the other.
    vectors = (wrapped[target] - wrapped[source]) + _lattice_sum(shift, matrix)
    keep = (_squared_length(vectors) <= radius**2) & ((source != target) | shift.any(axis=1))
    source, target, shift = source[keep], target[keep], shift[keep]

    reach = int(np.abs(shift).max(initial=0))
    span = 2 * reach + 1

    def key(first: np.ndarray, second: np.ndarray, steps: np.ndarray) -> np.ndarray:
        digits = steps + reach
        return (
            ((first * count + second) * span + digits[:, 0]) * span + digits[:, 1]
        ) * span + digits[:, 2]

    forward = key(source, target, shift)
    order = np.argsort(forward)
    forward, backward = forward[order], key(target, source, -shift)[order]
    # Both key lists hold the same values, so equal ranks identify an edge and its reverse.
    matching = np.argsort(backward)
    if not np.array_equal(forward, backward[matching]):
        raise RuntimeError("an edge has no reverse edge")
    reverse = np.empty_like(order)
    reverse[matching] = np.arange(len(order))
    return source[order], target[order], shift[order], reverse
