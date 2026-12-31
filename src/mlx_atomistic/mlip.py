"""Periodic and isolated active-region MLX energy models for the MD force pipeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, as_mx_array


@dataclass(frozen=True)
class MLIPGraph:
    """Directed interaction graph in the simulation's length units.

    Each unique candidate contributes a forward edge and a reverse edge.
    The model must mask messages with ``edge_mask`` before aggregating them.
    Its cutoff envelope determines the smoothness of energy and forces.

    Attributes:
        active_indices: Global atom index of each local node, shape ``(A,)``.
        atomic_numbers: Atomic numbers in local order, shape ``(A,)``.
        positions: Cartesian positions in local order, shape ``(A, 3)``.
        cell: Row-vector periodic cell matrix of shape ``(3, 3)``, or ``None``
            for isolated non-periodic graphs.
        edge_index: Local source and destination indices, shape ``(2, E)``.
        edge_shifts: Integer image shifts of destinations, shape ``(E, 3)``.
        edge_vectors: Cartesian vectors ``positions[dst] - positions[src] +
            edge_shifts @ cell`` (or ``positions[dst] - positions[src]`` when
            ``cell`` is ``None``), shape ``(E, 3)``.
        edge_mask: Boolean ``(E,)`` mask for distances strictly below the
            physical cutoff. Skin candidates stay in the graph until rebuild.
    """

    active_indices: mx.array
    atomic_numbers: mx.array
    positions: mx.array
    cell: mx.array | None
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

    For periodic runs (``periodic=True``), supply a periodic neighbor manager
    whose cutoff covers the model cutoff. For isolated gas-phase runs
    (``periodic=False``), pass ``cell=None`` and omit ``neighbor_manager`` to
    evaluate cached dense active pairs without periodic wrapping. If supplied,
    a shared candidate list must cover the term cutoff in either mode. Only
    pairs with both endpoints active reach the model. This is an additive energy term
    with no environment embedding or subtraction of classical terms. Use a delta
    model when retaining the corresponding classical interactions.

    Periodic graphs include one nearest image per pair and no periodic
    self-images. Use fixed-cell NVE or NVT without pressure diagnostics.
    Virials and NPT are unsupported.
    """

    uses_neighbor_list: bool | None = True
    supports_virial = False
    supports_npt = False

    def __init__(
        self,
        model: Callable[[MLIPGraph], mx.array],
        atomic_numbers: Sequence[int] | np.ndarray | mx.array,
        cutoff: float,
        active_indices: Sequence[int] | np.ndarray | mx.array | None = None,
        name: str = "mlip",
        periodic: bool = True,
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
            periodic: Whether the term expects periodic minimum-image cells and
                compact neighbor pairs. Set ``False`` for isolated gas-phase
                systems with ``cell=None``.
        """

        if not callable(model):
            raise TypeError("model must be callable")
        if not isinstance(periodic, bool):
            raise TypeError("periodic must be a bool")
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
        self.periodic = periodic
        # None permits dense evaluation but makes supplied pairs a force dependency.
        self.uses_neighbor_list = True if periodic else None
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
        self._n_active = int(active.size)
        active_numbers = numbers[active]
        supported_species = getattr(
            model,
            "species",
            getattr(getattr(model, "config", None), "species", None),
        )
        if supported_species is not None:
            supported_set = {int(z) for z in supported_species}
            unsupported = sorted({int(z) for z in np.unique(active_numbers)} - supported_set)
            if unsupported:
                raise ValueError(
                    f"model does not support atomic numbers {unsupported} "
                    f"(supported: {sorted(supported_set)})"
                )
        model_cutoff = getattr(getattr(model, "config", None), "cutoff", None)
        if (
            model_cutoff is not None
            and not isinstance(model_cutoff, (bool, np.bool_))
            and isinstance(model_cutoff, (int, float, np.number))
            and float(cutoff) < float(model_cutoff) - 1e-6
        ):
            raise ValueError(
                f"cutoff ({float(cutoff)}) must be >= model.config.cutoff ({float(model_cutoff)})"
            )
        self._active = as_mx_array(active, dtype=mx.int32)
        self._numbers = as_mx_array(active_numbers, dtype=mx.int32)
        self._cached_edges: tuple[mx.array, mx.array] | None = None
        self._cached_dense_edges: mx.array | None = None
        self._graph_admission = _admission.Workspace()

    @property
    def required_neighbor_cutoff(self) -> float:
        """Return the physical radius any supplied MD neighbor list must cover."""

        return self.cutoff

    def _dense_active_edge_index(self) -> mx.array:
        if self._cached_dense_edges is None:
            # NumPy index staging and one directed graph's index, shift, vector
            # and mask buffers.
            self._graph_admission.check(self._n_active * (self._n_active - 1) * 64)
            src, dst = np.triu_indices(self._n_active, k=1)
            src_i32 = src.astype(np.int32)
            dst_i32 = dst.astype(np.int32)
            edges = np.vstack(
                (
                    np.concatenate((src_i32, dst_i32)),
                    np.concatenate((dst_i32, src_i32)),
                )
            )
            self._cached_dense_edges = as_mx_array(edges, dtype=mx.int32)
        return self._cached_dense_edges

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
            self._graph_admission.check(2 * pairs.shape[0] * 64)
            if self._lookup is not None:
                local = _induced_pairs(pairs, self._lookup)
        edge_index = mx.concatenate((local.T, local.T[::-1]), axis=1)
        # Keep the generation alive. A new array can reuse a released Python id.
        self._cached_edges = (pairs, edge_index)
        return edge_index

    def _prepared_edge_index(self, pairs: object | None) -> mx.array:
        """Bind optional model-specific rows to the immutable candidate generation."""
        edge_index = self._edge_index(pairs)
        prepare = getattr(self.model, "_prepare_graph_edges", None)
        if callable(prepare):
            prepare(edge_index, self._numbers)
        return edge_index

    def graph(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> MLIPGraph:
        """Build the current directed graph for periodic or isolated coordinates.

        Args:
            positions: Full-system coordinates of shape ``(N, 3)``.
            cell: Periodic cell when ``periodic=True``, or ``None`` when
                ``periodic=False``.
            pairs: Immutable ``NeighborList.pairs`` with unique global ``i < j``
                candidates. Required when ``periodic=True``. Optional when
                ``periodic=False``, defaulting to cached dense active pairs.

        Returns:
            Active nodes and candidate edges with current image shifts and mask.
        """

        if self.periodic:
            if cell is None:
                raise ValueError("MLIP requires a periodic cell")
            positions = as_mx_array(positions)
            if positions.shape != (self._n_atoms, 3):
                raise ValueError("positions must have shape (len(atomic_numbers), 3)")
            edge_index = self._prepared_edge_index(pairs)
        else:
            if cell is not None:
                raise ValueError("non-periodic MLIPForceTerm requires cell=None")
            positions = as_mx_array(positions)
            if positions.shape != (self._n_atoms, 3):
                raise ValueError("positions must have shape (len(atomic_numbers), 3)")
            edge_index = (
                self._dense_active_edge_index()
                if pairs is None
                else self._prepared_edge_index(pairs)
            )
        if self._lookup is not None:
            positions = positions[self._active]

        # Select each image just once so reverse edges are exact negatives even
        # for ties on a cell boundary. Differentiate through the displacement.
        half = edge_index.shape[1] // 2
        src, dst = edge_index[0, :half], edge_index[1, :half]
        delta = positions[dst] - positions[src]
        if self.periodic:
            assert cell is not None
            vectors = cell.minimum_image(delta)
            translation = mx.stop_gradient(vectors - delta)
            shifts = mx.round(cell.fractional_coordinates(translation)).astype(mx.int32)
            edge_shifts = mx.concatenate((shifts, -shifts), axis=0)
            cell_matrix: mx.array | None = cell.matrix
        else:
            vectors = delta
            edge_shifts = mx.zeros((edge_index.shape[1], 3), dtype=mx.int32)
            cell_matrix = None
        mask = mx.sum(vectors * vectors, axis=1) < self.cutoff**2
        return MLIPGraph(
            active_indices=self._active,
            atomic_numbers=self._numbers,
            positions=positions,
            cell=cell_matrix,
            edge_index=edge_index,
            edge_shifts=edge_shifts,
            edge_vectors=mx.concatenate((vectors, -vectors), axis=0),
            edge_mask=mx.concatenate((mask, mask), axis=0),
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
            cell: Periodic cell when ``periodic=True``, or ``None`` when
                ``periodic=False``.
            pairs: Compact ``NeighborList.pairs`` as described in ``graph``.
                Required when ``periodic=True`` and optional when
                ``periodic=False``.

        Returns:
            Scalar energy and ``(N, 3)`` forces, zero on all inactive atoms.
        """

        # Prepare static topology before differentiating any position-dependent work.
        if pairs is not None and callable(getattr(self.model, "_prepare_graph_edges", None)):
            self._prepared_edge_index(pairs)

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


__all__ = ["MLIPForceTerm", "MLIPGraph"]
