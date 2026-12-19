"""Periodic, active-region MLX energy models for the MD force pipeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array


@dataclass(frozen=True)
class MLIPGraph:
    """Directed minimum-image graph in the simulation's length units.

    Each unique candidate contributes a forward edge and a reverse edge.
    The model must mask messages with ``edge_mask`` before aggregating them.
    Its cutoff envelope determines the smoothness of energy and forces.

    Attributes:
        active_indices: Global atom index of each local node, shape ``(A,)``.
        atomic_numbers: Atomic numbers in local order, shape ``(A,)``.
        positions: Cartesian positions in local order, shape ``(A, 3)``.
        cell: Row-vector periodic cell matrix, shape ``(3, 3)``.
        edge_index: Local source and destination indices, shape ``(2, E)``.
        edge_shifts: Integer image shifts of destinations, shape ``(E, 3)``.
        edge_vectors: Cartesian vectors ``positions[dst] - positions[src] +
            edge_shifts @ cell``, shape ``(E, 3)``.
        edge_mask: Boolean ``(E,)`` mask for distances strictly below the
            physical cutoff. Skin candidates stay in the graph until rebuild.
    """

    active_indices: mx.array
    atomic_numbers: mx.array
    positions: mx.array
    cell: mx.array
    edge_index: mx.array
    edge_shifts: mx.array
    edge_vectors: mx.array
    edge_mask: mx.array


def _induced_pairs(pairs: mx.array, lookup: mx.array) -> mx.array:
    """Compact active pairs in input order, reading only their count on the host."""

    local = lookup[pairs]
    keep = mx.all(local >= 0, axis=1)
    prefix = mx.cumsum(keep.astype(mx.int32))
    count = int(prefix[-1].item())
    if count == 0:
        return mx.zeros((0, 2), dtype=mx.int32)
    # Give rejected rows distinct slots after the kept rows to avoid scatter races.
    rows = mx.arange(pairs.shape[0], dtype=mx.int32)
    slots = mx.where(keep, prefix - 1, count + rows - prefix)
    order = mx.zeros_like(rows)
    order[slots] = rows
    return local[order[:count]]


class MLIPForceTerm:
    """Differentiate a scalar MLX energy on a fixed set of active atoms.

    Supply a periodic neighbor manager whose cutoff covers the model cutoff.
    Only pairs with both endpoints active reach the model. This is an additive
    energy term with no environment embedding or subtraction of classical terms.
    Use a delta model when retaining the corresponding classical interactions.

    The graph includes one nearest image per pair and no periodic self-images.
    Use fixed-cell NVE or NVT without pressure diagnostics. Virials and NPT are
    unsupported.
    """

    uses_neighbor_list = True
    supports_virial = False
    supports_npt = False

    def __init__(
        self,
        model: Callable[[MLIPGraph], mx.array],
        atomic_numbers: Sequence[int] | np.ndarray | mx.array,
        cutoff: float,
        active_indices: Sequence[int] | np.ndarray | mx.array | None = None,
        name: str = "mlip",
    ) -> None:
        """Configure the model and the fixed mapping from system to local indices.

        Args:
            model: Differentiable callable returning one floating-point MLX
                scalar in the simulation's energy units. It must apply the
                graph's edge mask to all edge-dependent contributions.
            atomic_numbers: Atomic numbers for the complete system in atom order.
            cutoff: Positive physical interaction radius in simulation length units.
            active_indices: Unique global indices in the desired local node order.
                Defaults to all atoms in system order.
            name: Energy component label for MD diagnostics.
        """

        if not callable(model):
            raise TypeError("model must be callable")
        if isinstance(cutoff, (bool, np.bool_)) or not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        numbers = np.asarray(atomic_numbers)
        if (
            numbers.ndim != 1
            or not numbers.size
            or not np.issubdtype(numbers.dtype, np.integer)
            or np.any((numbers < 1) | (numbers > 118))
        ):
            raise ValueError("atomic_numbers must be a nonempty vector of integers in [1, 118]")
        self.model = model
        self.name = name
        self.cutoff = float(cutoff)
        self._n_atoms = numbers.size
        self._lookup = None
        if active_indices is None:
            active = np.arange(numbers.size, dtype=np.int32)
        else:
            active = np.asarray(active_indices)
            if (
                active.ndim != 1
                or not active.size
                or not np.issubdtype(active.dtype, np.integer)
                or np.any((active < 0) | (active >= numbers.size))
                or np.unique(active).size != active.size
            ):
                raise ValueError("active_indices must be nonempty, unique, in-range atom indices")
            lookup = np.full(numbers.size, -1, dtype=np.int32)
            lookup[active] = np.arange(active.size, dtype=np.int32)
            self._lookup = as_mx_array(lookup, dtype=mx.int32)
        self._active = as_mx_array(active, dtype=mx.int32)
        self._numbers = as_mx_array(numbers[active], dtype=mx.int32)
        self._cached_edges: tuple[mx.array, mx.array] | None = None

    @property
    def required_neighbor_cutoff(self) -> float:
        """Return the physical radius that the MD neighbor list must cover."""

        return self.cutoff

    def _edge_index(self, pairs: object | None) -> mx.array:
        if not isinstance(pairs, mx.array) or pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("MLIP requires compact periodic neighbor pairs of shape (P, 2)")
        if pairs.dtype != mx.int32:
            raise ValueError("compact neighbor pairs must use int32 indices")
        cached = self._cached_edges
        if cached is not None and cached[0] is pairs:
            return cached[1]

        local = pairs
        if pairs.shape[0]:
            i, j = pairs[:, 0], pairs[:, 1]
            if not mx.all((i >= 0) & (i < j) & (j < self._n_atoms)).item():
                raise ValueError("compact pairs must satisfy 0 <= i < j < atom count")
            if self._lookup is not None:
                local = _induced_pairs(pairs, self._lookup)
        edge_index = mx.concatenate((local.T, local.T[::-1]), axis=1)
        # Keep the generation alive. A new array can reuse a released Python id.
        self._cached_edges = (pairs, edge_index)
        return edge_index

    def graph(self, positions: mx.array, cell: Cell | None, pairs: object | None) -> MLIPGraph:
        """Build the current directed graph from a compact Verlet list.

        Args:
            positions: Full-system coordinates of shape ``(N, 3)``.
            cell: Periodic cell used to build the list.
            pairs: Immutable ``NeighborList.pairs`` with unique global ``i < j``
                candidates. The caller maintains coverage of the physical cutoff
                and supplies a new array on each rebuild.

        Returns:
            Active nodes and candidate edges with current image shifts and mask.
        """

        if cell is None:
            raise ValueError("MLIP requires a periodic cell")
        positions = as_mx_array(positions)
        if positions.shape != (self._n_atoms, 3):
            raise ValueError("positions must have shape (len(atomic_numbers), 3)")
        edge_index = self._edge_index(pairs)
        if self._lookup is not None:
            positions = positions[self._active]

        # Select each image just once so reverse edges are exact negatives even
        # for ties on a cell boundary. Differentiate through the displacement.
        half = edge_index.shape[1] // 2
        src, dst = edge_index[0, :half], edge_index[1, :half]
        delta = positions[dst] - positions[src]
        vectors = cell.minimum_image(delta)
        translation = mx.stop_gradient(vectors - delta)
        shifts = mx.round(cell.fractional_coordinates(translation)).astype(mx.int32)
        mask = mx.sum(vectors * vectors, axis=1) < self.cutoff**2
        return MLIPGraph(
            active_indices=self._active,
            atomic_numbers=self._numbers,
            positions=positions,
            cell=cell.matrix,
            edge_index=edge_index,
            edge_shifts=mx.concatenate((shifts, -shifts)),
            edge_vectors=mx.concatenate((vectors, -vectors)),
            edge_mask=mx.concatenate((mask, mask)),
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the model energy and its negative coordinate gradient.

        Args:
            positions: Full-system coordinates of shape ``(N, 3)``.
            cell: Required periodic cell.
            pairs: Required compact ``NeighborList.pairs`` as described in `graph`.

        Returns:
            Scalar energy and ``(N, 3)`` forces, zero on all inactive atoms.
        """

        def energy(pos: mx.array) -> mx.array:
            value = self.model(self.graph(pos, cell, pairs))
            if (
                not isinstance(value, mx.array)
                or value.ndim != 0
                or not mx.issubdtype(value.dtype, mx.floating)
            ):
                raise ValueError("model must return a floating-point scalar MLX array")
            return value

        value, gradient = mx.value_and_grad(energy)(as_mx_array(positions))
        return value, -gradient
