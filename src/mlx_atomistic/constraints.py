"""Pair-distance constraints for molecular dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.metal_kernels import (
    _dense_constraint_apply,
    _settle_water_position_kernel,
    _settle_water_velocity_kernel,
    _shake_cluster_position_kernel,
    _shake_cluster_velocity_kernel,
    _small_constraint_cluster_position_kernel,
    _small_constraint_cluster_velocity_kernel,
)


def _empty_pairs() -> mx.array:
    return mx.array(np.empty((0, 2), dtype=np.int32), dtype=mx.int32)


def _orthorhombic_box(
    cell: Cell | None,
    unit_box_cache: dict[str, mx.array],
) -> mx.array:
    """Return cached orthorhombic box lengths without per-step allocations."""

    if cell is not None:
        return cell._lengths if cell._lengths is not None else mx.diag(cell.matrix)
    device = str(mx.default_device())
    box = unit_box_cache.get(device)
    if box is None:
        box = mx.ones((3,), dtype=mx.float32)
        unit_box_cache[device] = box
    return box


def _build_small_constraint_clusters(
    pairs: np.ndarray,
    distances: np.ndarray,
) -> tuple[np.ndarray, ...] | None:
    """Pack disjoint graph components that fit the four-atom Metal solver."""

    if pairs.shape[0] == 0:
        return None
    max_atom = int(np.max(pairs))
    parent = np.arange(max_atom + 1, dtype=np.int32)
    rank = np.zeros((max_atom + 1,), dtype=np.int8)

    def find(atom: int) -> int:
        root = atom
        while parent[root] != root:
            root = int(parent[root])
        while parent[atom] != atom:
            next_atom = int(parent[atom])
            parent[atom] = root
            atom = next_atom
        return root

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if rank[left_root] < rank[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        if rank[left_root] == rank[right_root]:
            rank[left_root] += 1

    for left, right in pairs:
        union(int(left), int(right))

    component_edges: dict[int, list[int]] = {}
    for edge, (left, _) in enumerate(pairs):
        component_edges.setdefault(find(int(left)), []).append(edge)
    component_count = len(component_edges)
    cluster_atoms = np.full((component_count, 4), -1, dtype=np.int32)
    atom_counts = np.zeros((component_count,), dtype=np.int32)
    pair_slots = np.zeros((component_count, 3, 2), dtype=np.int32)
    pair_counts = np.zeros((component_count,), dtype=np.int32)
    target_distances = np.ones((component_count, 3), dtype=np.float32)
    scatter_atoms: list[int] = []
    scatter_rows: list[int] = []
    scatter_slots: list[int] = []
    for row, edge_indices in enumerate(component_edges.values()):
        atoms = sorted(set(int(value) for value in pairs[edge_indices].reshape(-1)))
        if len(atoms) > 4 or len(edge_indices) > 3:
            return None
        atom_counts[row] = len(atoms)
        pair_counts[row] = len(edge_indices)
        cluster_atoms[row, : len(atoms)] = atoms
        local_slots = {atom: slot for slot, atom in enumerate(atoms)}
        for local_pair, edge in enumerate(edge_indices):
            left, right = pairs[edge]
            pair_slots[row, local_pair] = (
                local_slots[int(left)],
                local_slots[int(right)],
            )
            target_distances[row, local_pair] = distances[edge]
        for slot, atom in enumerate(atoms):
            scatter_atoms.append(atom)
            scatter_rows.append(row)
            scatter_slots.append(slot)
    return (
        cluster_atoms,
        atom_counts,
        pair_slots,
        pair_counts,
        target_distances,
        np.asarray(scatter_atoms, dtype=np.int32),
        np.asarray(scatter_rows, dtype=np.int32),
        np.asarray(scatter_slots, dtype=np.int32),
    )


@dataclass(frozen=True)
class DistanceConstraints:
    """Fixed pair-distance constraints."""

    pairs: object
    distances: object
    tolerance: float = 1e-5
    max_iterations: int = 20

    def __post_init__(self) -> None:
        pairs = np.asarray(self.pairs, dtype=np.int32)
        if pairs.size == 0:
            pairs = np.empty((0, 2), dtype=np.int32)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            msg = "constraint pairs must have shape (n, 2)"
            raise ValueError(msg)
        if np.any(pairs < 0):
            msg = "constraint pairs must be non-negative"
            raise ValueError(msg)
        distances = np.asarray(self.distances, dtype=np.float32)
        if distances.ndim == 0:
            distances = np.full((pairs.shape[0],), float(distances), dtype=np.float32)
        if distances.shape != (pairs.shape[0],):
            msg = "constraint distances must be scalar or have shape (n_constraints,)"
            raise ValueError(msg)
        if np.any(distances <= 0.0):
            msg = "constraint distances must be positive"
            raise ValueError(msg)
        if self.tolerance <= 0.0:
            msg = "constraint tolerance must be positive"
            raise ValueError(msg)
        if self.max_iterations <= 0:
            msg = "max_iterations must be positive"
            raise ValueError(msg)
        max_pair_index = int(np.max(pairs)) if pairs.size else -1
        object.__setattr__(self, "pairs", mx.array(pairs, dtype=mx.int32))
        object.__setattr__(self, "distances", as_mx_array(distances))
        object.__setattr__(self, "_max_pair_index", max_pair_index)
        cluster_schedule = _build_small_constraint_clusters(pairs, distances)
        object.__setattr__(self, "_small_cluster_supported", cluster_schedule is not None)
        if cluster_schedule is None:
            empty_vector = mx.zeros((0,), dtype=mx.int32)
            object.__setattr__(self, "_small_cluster_atoms", mx.zeros((0, 4), dtype=mx.int32))
            object.__setattr__(self, "_small_cluster_atom_counts", empty_vector)
            object.__setattr__(
                self,
                "_small_cluster_pair_slots",
                mx.zeros((0, 3, 2), dtype=mx.int32),
            )
            object.__setattr__(self, "_small_cluster_pair_counts", empty_vector)
            object.__setattr__(
                self,
                "_small_cluster_distances",
                mx.zeros((0, 3), dtype=mx.float32),
            )
            object.__setattr__(self, "_small_cluster_scatter_atoms", empty_vector)
            object.__setattr__(self, "_small_cluster_scatter_rows", empty_vector)
            object.__setattr__(self, "_small_cluster_scatter_slots", empty_vector)
        else:
            (
                cluster_atoms,
                atom_counts,
                pair_slots,
                pair_counts,
                cluster_distances,
                scatter_atoms,
                scatter_rows,
                scatter_slots,
            ) = cluster_schedule
            object.__setattr__(
                self,
                "_small_cluster_atoms",
                mx.array(cluster_atoms, dtype=mx.int32),
            )
            object.__setattr__(
                self,
                "_small_cluster_atom_counts",
                mx.array(atom_counts, dtype=mx.int32),
            )
            object.__setattr__(
                self,
                "_small_cluster_pair_slots",
                mx.array(pair_slots, dtype=mx.int32),
            )
            object.__setattr__(
                self,
                "_small_cluster_pair_counts",
                mx.array(pair_counts, dtype=mx.int32),
            )
            object.__setattr__(
                self,
                "_small_cluster_distances",
                mx.array(cluster_distances, dtype=mx.float32),
            )
            object.__setattr__(
                self,
                "_small_cluster_scatter_atoms",
                mx.array(scatter_atoms, dtype=mx.int32),
            )
            object.__setattr__(
                self,
                "_small_cluster_scatter_rows",
                mx.array(scatter_rows, dtype=mx.int32),
            )
            object.__setattr__(
                self,
                "_small_cluster_scatter_slots",
                mx.array(scatter_slots, dtype=mx.int32),
            )
        object.__setattr__(self, "_small_cluster_params_cache", {})
        object.__setattr__(self, "_unit_box_cache", {})

    @property
    def _profile_family(self) -> str | None:
        """Return the active profiling family for the current MLX backend."""

        if (
            self._small_cluster_supported
            and mx.metal.is_available()
            and "gpu" in str(mx.default_device()).lower()
        ):
            return "small_constraint_clusters"
        return None

    def _displacements(self, positions: mx.array, cell: Cell | None) -> mx.array:
        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        displacement = positions[i] - positions[j]
        if cell is not None:
            displacement = cell.minimum_image(displacement)
        return displacement

    def _small_cluster_metal_ready(
        self,
        arrays: tuple[mx.array, ...],
        cell: Cell | None,
    ) -> bool:
        return bool(
            self._small_cluster_supported
            and all(values.dtype == mx.float32 for values in arrays)
            and mx.metal.is_available()
            and "gpu" in str(mx.default_device()).lower()
            and (cell is None or cell.is_orthorhombic)
        )

    def _small_cluster_box(self, cell: Cell | None) -> mx.array:
        return _orthorhombic_box(cell, self._unit_box_cache)

    def _small_cluster_params(self, *, periodic: bool) -> mx.array:
        key = (str(mx.default_device()), periodic)
        params = self._small_cluster_params_cache.get(key)
        if params is None:
            params = mx.array(
                [int(self._small_cluster_atoms.shape[0]), self.max_iterations, int(periodic)],
                dtype=mx.int32,
            )
            self._small_cluster_params_cache[key] = params
        return params

    def _scatter_small_cluster_deltas(
        self,
        values: mx.array,
        deltas: mx.array,
    ) -> mx.array:
        return values.at[self._small_cluster_scatter_atoms].add(
            deltas[
                self._small_cluster_scatter_rows,
                self._small_cluster_scatter_slots,
            ]
        )

    def _small_cluster_position_step(
        self,
        reference_positions: mx.array,
        predicted_positions: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array | None:
        if not self._small_cluster_metal_ready(
            (reference_positions, predicted_positions, masses),
            cell,
        ):
            return None
        cluster_count = int(self._small_cluster_atoms.shape[0])
        if cluster_count == 0:
            return predicted_positions
        if masses.shape != (predicted_positions.shape[0],):
            raise ValueError("masses must have shape (n_atoms,)")
        (deltas,) = _small_constraint_cluster_position_kernel()(
            inputs=[
                reference_positions,
                predicted_positions,
                masses,
                self._small_cluster_atoms,
                self._small_cluster_atom_counts,
                self._small_cluster_pair_slots,
                self._small_cluster_pair_counts,
                self._small_cluster_distances,
                self._small_cluster_box(cell),
                self._small_cluster_params(periodic=cell is not None),
            ],
            output_shapes=[(cluster_count, 4, 3)],
            output_dtypes=[mx.float32],
            grid=(cluster_count, 1, 1),
            threadgroup=(min(256, cluster_count), 1, 1),
            init_value=0.0,
        )
        return self._scatter_small_cluster_deltas(predicted_positions, deltas)

    def _small_cluster_velocities(
        self,
        positions: mx.array,
        velocities: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array | None:
        if not self._small_cluster_metal_ready((positions, velocities, masses), cell):
            return None
        cluster_count = int(self._small_cluster_atoms.shape[0])
        if cluster_count == 0:
            return velocities
        if positions.shape != velocities.shape:
            raise ValueError("positions and velocities must have matching shapes")
        if masses.shape != (positions.shape[0],):
            raise ValueError("masses must have shape (n_atoms,)")
        (deltas,) = _small_constraint_cluster_velocity_kernel()(
            inputs=[
                positions,
                velocities,
                masses,
                self._small_cluster_atoms,
                self._small_cluster_atom_counts,
                self._small_cluster_pair_slots,
                self._small_cluster_pair_counts,
                self._small_cluster_box(cell),
                self._small_cluster_params(periodic=cell is not None),
            ],
            output_shapes=[(cluster_count, 4, 3)],
            output_dtypes=[mx.float32],
            grid=(cluster_count, 1, 1),
            threadgroup=(min(256, cluster_count), 1, 1),
            init_value=0.0,
        )
        return self._scatter_small_cluster_deltas(velocities, deltas)

    def max_error(self, positions, cell: Cell | None = None) -> mx.array:
        """Return the maximum absolute distance error."""

        positions = as_mx_array(positions)
        if self.pairs.shape[0] == 0:
            return mx.sum(positions[:, 0] * 0.0)
        displacement = self._displacements(positions, cell)
        distances = mx.sqrt(mx.maximum(mx.sum(displacement * displacement, axis=-1), 1e-12))
        return mx.max(mx.abs(distances - self.distances))

    def _apply_positions_unchecked(
        self,
        positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Project positions onto configured pair distances without an error graph."""

        constrained = as_mx_array(positions)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return constrained
        if self._max_pair_index >= constrained.shape[0]:
            msg = "constraint pair index outside positions"
            raise ValueError(msg)

        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        inverse_masses = 1.0 / masses
        for _ in range(self.max_iterations):
            displacement = self._displacements(constrained, cell)
            distances = mx.sqrt(mx.maximum(mx.sum(displacement * displacement, axis=-1), 1e-12))
            errors = distances - self.distances
            unit = displacement / distances[:, None]
            weight_i = inverse_masses[i] / (inverse_masses[i] + inverse_masses[j])
            weight_j = inverse_masses[j] / (inverse_masses[i] + inverse_masses[j])
            correction = errors[:, None] * unit
            constrained = constrained.at[i].add(-weight_i[:, None] * correction)
            constrained = constrained.at[j].add(weight_j[:, None] * correction)
        return constrained

    def apply_positions(
        self,
        positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Project positions onto the configured pair distances."""

        constrained = self._apply_positions_unchecked(positions, masses, cell)
        return constrained, self.max_error(constrained, cell)

    def _apply_position_step_unchecked(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Apply a dynamics position step without constructing an error graph."""

        reference = as_mx_array(reference_positions)
        predicted = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return predicted
        if reference.shape != predicted.shape:
            raise ValueError("reference_positions and predicted_positions must match")
        if self._max_pair_index >= predicted.shape[0]:
            raise ValueError("constraint pair index outside positions")
        clustered = self._small_cluster_position_step(
            reference,
            predicted,
            masses,
            cell,
        )
        if clustered is not None:
            return clustered
        return self._generic_position_step(
            reference,
            predicted,
            masses,
            cell,
        )

    def _generic_position_step(
        self,
        reference: mx.array,
        constrained: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        """Apply the graph-based SHAKE fallback without building an error graph."""

        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        inverse_masses = 1.0 / masses
        reference_displacement = reference[i] - reference[j]
        if cell is not None:
            reference_displacement = cell.minimum_image(reference_displacement)
        inverse_mass_sum = inverse_masses[i] + inverse_masses[j]
        target_squared = self.distances * self.distances
        for _ in range(self.max_iterations):
            displacement = self._displacements(constrained, cell)
            error_squared = target_squared - mx.sum(displacement * displacement, axis=-1)
            denominator = (
                2.0
                * inverse_mass_sum
                * mx.sum(
                    displacement * reference_displacement,
                    axis=-1,
                )
            )
            safe_denominator = mx.where(
                mx.abs(denominator) > 1.0e-20,
                denominator,
                mx.where(denominator < 0.0, -1.0e-20, 1.0e-20),
            )
            multiplier = error_squared / safe_denominator
            correction = multiplier[:, None] * reference_displacement
            constrained = constrained.at[i].add(inverse_masses[i, None] * correction)
            constrained = constrained.at[j].add(-inverse_masses[j, None] * correction)
        return constrained

    def apply_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Apply a SHAKE position step from a constrained reference geometry."""

        reference = as_mx_array(reference_positions)
        constrained = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return constrained, self.max_error(constrained, cell)
        if reference.shape != constrained.shape:
            msg = "reference_positions and predicted_positions must have matching shapes"
            raise ValueError(msg)
        if self._max_pair_index >= constrained.shape[0]:
            msg = "constraint pair index outside positions"
            raise ValueError(msg)

        clustered = self._small_cluster_position_step(
            reference,
            constrained,
            masses,
            cell,
        )
        if clustered is not None:
            return clustered, self.max_error(clustered, cell)

        constrained = self._generic_position_step(
            reference,
            constrained,
            masses,
            cell,
        )
        return constrained, self.max_error(constrained, cell)

    def apply_velocities(
        self,
        positions,
        velocities,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Remove constrained relative velocity components."""

        positions = as_mx_array(positions)
        constrained = as_mx_array(velocities)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return constrained
        if self._max_pair_index >= positions.shape[0]:
            msg = "constraint pair index outside positions"
            raise ValueError(msg)

        clustered = self._small_cluster_velocities(
            positions,
            constrained,
            masses,
            cell,
        )
        if clustered is not None:
            return clustered

        return self._generic_velocities(positions, constrained, masses, cell)

    def _generic_velocities(
        self,
        positions: mx.array,
        constrained: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        """Apply the graph-based RATTLE fallback."""

        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        inverse_masses = 1.0 / masses
        displacement = self._displacements(positions, cell)
        distances = mx.sqrt(mx.maximum(mx.sum(displacement * displacement, axis=-1), 1e-12))
        unit = displacement / distances[:, None]
        weight_i = inverse_masses[i] / (inverse_masses[i] + inverse_masses[j])
        weight_j = inverse_masses[j] / (inverse_masses[i] + inverse_masses[j])
        for _ in range(self.max_iterations):
            relative_velocity = constrained[i] - constrained[j]
            relative_along_bond = mx.sum(relative_velocity * unit, axis=-1)
            correction = relative_along_bond[:, None] * unit
            constrained = constrained.at[i].add(-weight_i[:, None] * correction)
            constrained = constrained.at[j].add(weight_j[:, None] * correction)
        return constrained


@dataclass(frozen=True)
class _ShakeClusterConstraints:
    """Disjoint central-atom SHAKE clusters with one to three peripherals."""

    cluster_atoms: object
    peripheral_counts: object
    distances: object
    tolerance: float = 1e-5
    max_iterations: int = 8

    def __post_init__(self) -> None:
        cluster_atoms = np.asarray(self.cluster_atoms, dtype=np.int32)
        if cluster_atoms.size == 0:
            cluster_atoms = np.empty((0, 4), dtype=np.int32)
        if cluster_atoms.ndim != 2 or cluster_atoms.shape[1] != 4:
            msg = "SHAKE cluster atoms must have shape (n_clusters, 4)"
            raise ValueError(msg)
        peripheral_counts = np.asarray(self.peripheral_counts, dtype=np.int32)
        if peripheral_counts.shape != (cluster_atoms.shape[0],):
            msg = "SHAKE peripheral counts must have shape (n_clusters,)"
            raise ValueError(msg)
        if np.any((peripheral_counts < 1) | (peripheral_counts > 3)):
            msg = "SHAKE clusters require one to three peripheral atoms"
            raise ValueError(msg)
        distances = np.asarray(self.distances, dtype=np.float32)
        if distances.ndim == 0:
            distances = np.full(
                (cluster_atoms.shape[0],),
                float(distances),
                dtype=np.float32,
            )
        if distances.shape != (cluster_atoms.shape[0],):
            msg = "SHAKE distances must be scalar or have shape (n_clusters,)"
            raise ValueError(msg)
        if np.any(distances <= 0.0):
            msg = "SHAKE distances must be positive"
            raise ValueError(msg)
        if self.tolerance <= 0.0:
            msg = "SHAKE tolerance must be positive"
            raise ValueError(msg)
        if self.max_iterations <= 0:
            msg = "SHAKE max_iterations must be positive"
            raise ValueError(msg)

        pair_rows: list[tuple[int, int]] = []
        pair_distances: list[float] = []
        scatter_rows: list[int] = []
        scatter_slots: list[int] = []
        scatter_atoms: list[int] = []
        owned_atoms: set[int] = set()
        for row, count in enumerate(peripheral_counts.tolist()):
            active = cluster_atoms[row, : count + 1]
            padding = cluster_atoms[row, count + 1 :]
            if np.any(active < 0) or np.any(padding != -1):
                msg = "SHAKE clusters require active atoms followed by -1 padding"
                raise ValueError(msg)
            active_atoms = [int(value) for value in active.tolist()]
            if len(set(active_atoms)) != len(active_atoms):
                msg = "SHAKE cluster atoms must be distinct"
                raise ValueError(msg)
            if owned_atoms.intersection(active_atoms):
                msg = "SHAKE clusters must own disjoint atom sets"
                raise ValueError(msg)
            owned_atoms.update(active_atoms)
            center = active_atoms[0]
            for slot, peripheral in enumerate(active_atoms[1:], start=1):
                pair_rows.append((center, peripheral))
                pair_distances.append(float(distances[row]))
                scatter_rows.append(row)
                scatter_slots.append(slot)
                scatter_atoms.append(peripheral)
            scatter_rows.append(row)
            scatter_slots.append(0)
            scatter_atoms.append(center)

        pairs = np.asarray(pair_rows, dtype=np.int32).reshape((-1, 2))
        object.__setattr__(self, "cluster_atoms", mx.array(cluster_atoms, dtype=mx.int32))
        object.__setattr__(
            self,
            "peripheral_counts",
            mx.array(peripheral_counts, dtype=mx.int32),
        )
        object.__setattr__(self, "distances", as_mx_array(distances))
        object.__setattr__(
            self,
            "_pair_constraints",
            DistanceConstraints(
                pairs,
                distances=np.asarray(pair_distances, dtype=np.float32),
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            ),
        )
        object.__setattr__(self, "pairs", self._pair_constraints.pairs)
        object.__setattr__(
            self,
            "_scatter_rows",
            mx.array(np.asarray(scatter_rows, dtype=np.int32), dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_scatter_slots",
            mx.array(np.asarray(scatter_slots, dtype=np.int32), dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_scatter_atoms",
            mx.array(np.asarray(scatter_atoms, dtype=np.int32), dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_max_pair_index",
            max(owned_atoms, default=-1),
        )
        object.__setattr__(self, "_profile_family", "shake_clusters")
        object.__setattr__(self, "_pos_params_cache", {})
        object.__setattr__(self, "_vel_params_cache", {})
        object.__setattr__(self, "_unit_box_cache", {})

    @property
    def cluster_count(self) -> int:
        """Number of independent SHAKE clusters."""

        return int(self.cluster_atoms.shape[0])

    def _metal_compatible(self, cell: Cell | None) -> bool:
        return bool(
            mx.metal.is_available()
            and "gpu" in str(mx.default_device()).lower()
            and (cell is None or cell.is_orthorhombic)
        )

    def _box(self, cell: Cell | None) -> mx.array:
        return _orthorhombic_box(cell, self._unit_box_cache)

    def _pos_params(self, *, periodic: bool) -> mx.array:
        key = (str(mx.default_device()), periodic)
        params = self._pos_params_cache.get(key)
        if params is None:
            params = mx.array(
                [self.cluster_count, self.max_iterations, int(periodic)],
                dtype=mx.int32,
            )
            self._pos_params_cache[key] = params
        return params

    def _vel_params(self, *, periodic: bool) -> mx.array:
        key = (str(mx.default_device()), periodic)
        params = self._vel_params_cache.get(key)
        if params is None:
            params = mx.array(
                [self.cluster_count, 0, int(periodic)],
                dtype=mx.int32,
            )
            self._vel_params_cache[key] = params
        return params

    def _metal_position_deltas(
        self,
        reference_positions: mx.array,
        predicted_positions: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        cluster_count = self.cluster_count
        if cluster_count == 0:
            return mx.zeros((0, 4, 3), dtype=mx.float32)
        (deltas,) = _shake_cluster_position_kernel()(
            inputs=[
                reference_positions,
                predicted_positions,
                masses,
                self.cluster_atoms,
                self.peripheral_counts,
                self.distances,
                self._box(cell),
                self._pos_params(periodic=cell is not None),
            ],
            output_shapes=[(cluster_count, 4, 3)],
            output_dtypes=[mx.float32],
            grid=(cluster_count, 1, 1),
            threadgroup=(min(256, cluster_count), 1, 1),
            init_value=0.0,
        )
        return deltas

    def _metal_velocity_deltas(
        self,
        positions: mx.array,
        velocities: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        cluster_count = self.cluster_count
        if cluster_count == 0:
            return mx.zeros((0, 4, 3), dtype=mx.float32)
        (deltas,) = _shake_cluster_velocity_kernel()(
            inputs=[
                positions,
                velocities,
                masses,
                self.cluster_atoms,
                self.peripheral_counts,
                self._box(cell),
                self._vel_params(periodic=cell is not None),
            ],
            output_shapes=[(cluster_count, 4, 3)],
            output_dtypes=[mx.float32],
            grid=(cluster_count, 1, 1),
            threadgroup=(min(256, cluster_count), 1, 1),
            init_value=0.0,
        )
        return deltas

    def _scatter_deltas(self, values: mx.array, deltas: mx.array) -> mx.array:
        return values.at[self._scatter_atoms].add(
            deltas[self._scatter_rows, self._scatter_slots]
        )

    def max_error(self, positions, cell: Cell | None = None) -> mx.array:
        """Return the maximum absolute distance error across all clusters."""

        return self._pair_constraints.max_error(positions, cell)

    def _apply_positions_unchecked(
        self,
        positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Project an arbitrary geometry without constructing an error graph."""

        return self._pair_constraints._apply_positions_unchecked(positions, masses, cell)

    def apply_positions(
        self,
        positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Project an arbitrary geometry through the reference SHAKE fallback."""

        return self._pair_constraints.apply_positions(positions, masses, cell)

    def _project_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Project one dynamics step and preserve any fallback error result."""

        reference = as_mx_array(reference_positions)
        predicted = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        if self.cluster_count == 0:
            return predicted, None
        if reference.shape != predicted.shape:
            msg = "reference_positions and predicted_positions must have matching shapes"
            raise ValueError(msg)
        if self._max_pair_index >= predicted.shape[0]:
            msg = "SHAKE cluster atom index outside positions"
            raise ValueError(msg)
        if masses.shape != (predicted.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        if not self._metal_compatible(cell):
            return self._pair_constraints.apply_position_step(
                reference,
                predicted,
                masses,
                cell,
            )
        deltas = self._metal_position_deltas(reference, predicted, masses, cell)
        constrained = self._scatter_deltas(predicted, deltas)
        return constrained, None

    def apply_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Project one dynamics step with cluster-local Metal ownership."""

        constrained, fallback_error = self._project_position_step(
            reference_positions,
            predicted_positions,
            masses,
            cell,
        )
        error = (
            self.max_error(constrained, cell)
            if fallback_error is None
            else fallback_error
        )
        return constrained, error

    def _apply_position_step_unchecked(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Project one step without constructing a Metal error diagnostic."""

        constrained, _ = self._project_position_step(
            reference_positions,
            predicted_positions,
            masses,
            cell,
        )
        return constrained

    def apply_velocities(
        self,
        positions,
        velocities,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Remove cluster-constrained relative velocity components."""

        positions = as_mx_array(positions)
        velocities = as_mx_array(velocities)
        masses = as_mx_array(masses)
        if self.cluster_count == 0:
            return velocities
        if self._max_pair_index >= positions.shape[0]:
            msg = "SHAKE cluster atom index outside positions"
            raise ValueError(msg)
        if positions.shape != velocities.shape:
            msg = "positions and velocities must have matching shapes"
            raise ValueError(msg)
        if masses.shape != (positions.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        if not self._metal_compatible(cell):
            return self._pair_constraints.apply_velocities(
                positions,
                velocities,
                masses,
                cell,
            )
        deltas = self._metal_velocity_deltas(positions, velocities, masses, cell)
        return self._scatter_deltas(velocities, deltas)


@dataclass(frozen=True)
class SettleWaterConstraints:
    """Analytical rigid-water constraints for `(oxygen, hydrogen, hydrogen)` triplets."""

    waters: object
    oh_distance: float = 1.0
    hh_distance: float = 1.6329932
    tolerance: float = 1e-5
    max_velocity_iterations: int = 200

    def __post_init__(self) -> None:
        waters = np.asarray(self.waters, dtype=np.int32)
        if waters.size == 0:
            waters = np.empty((0, 3), dtype=np.int32)
        if waters.ndim != 2 or waters.shape[1] != 3:
            msg = "SETTLE waters must have shape (n_waters, 3)"
            raise ValueError(msg)
        if np.any(waters < 0):
            msg = "SETTLE water atom indices must be non-negative"
            raise ValueError(msg)
        if any(len(set(row.tolist())) != 3 for row in waters):
            msg = "SETTLE water triplets must contain three distinct atom indices"
            raise ValueError(msg)
        if self.oh_distance <= 0.0 or self.hh_distance <= 0.0:
            msg = "SETTLE distances must be positive"
            raise ValueError(msg)
        if self.hh_distance >= 2.0 * self.oh_distance:
            msg = "SETTLE H-H distance must be shorter than twice the O-H distance"
            raise ValueError(msg)
        if self.tolerance <= 0.0:
            msg = "SETTLE tolerance must be positive"
            raise ValueError(msg)
        if self.max_velocity_iterations <= 0:
            msg = "SETTLE max_velocity_iterations must be positive"
            raise ValueError(msg)

        pair_rows = []
        for oxygen, hydrogen_a, hydrogen_b in waters:
            pair_rows.extend(
                [
                    (int(oxygen), int(hydrogen_a)),
                    (int(oxygen), int(hydrogen_b)),
                    (int(hydrogen_a), int(hydrogen_b)),
                ]
            )
        distances = np.tile(
            np.asarray([self.oh_distance, self.oh_distance, self.hh_distance], dtype=np.float32),
            waters.shape[0],
        )
        object.__setattr__(self, "waters", mx.array(waters, dtype=mx.int32))
        object.__setattr__(
            self,
            "_flat_water_atoms",
            mx.array(waters.reshape(-1), dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_pair_constraints",
            DistanceConstraints(
                np.asarray(pair_rows, dtype=np.int32).reshape((-1, 2)),
                distances=distances,
                tolerance=self.tolerance,
                max_iterations=1,
            ),
        )
        object.__setattr__(self, "pairs", self._pair_constraints.pairs)
        object.__setattr__(self, "distances", self._pair_constraints.distances)
        max_index = int(np.max(waters)) if waters.size else -1
        object.__setattr__(self, "_max_pair_index", max_index)
        object.__setattr__(
            self,
            "_disjoint_waters",
            len(set(int(value) for value in waters.reshape(-1))) == waters.size,
        )
        object.__setattr__(self, "_profile_family", "settle")
        object.__setattr__(self, "_geometry_cache", {})
        object.__setattr__(self, "_params_cache", {})
        object.__setattr__(self, "_unit_box_cache", {})

    def _metal_compatible(self, cell: Cell | None) -> bool:
        return bool(
            self._disjoint_waters
            and mx.metal.is_available()
            and "gpu" in str(mx.default_device()).lower()
            and (cell is None or cell.is_orthorhombic)
        )

    def _box(self, cell: Cell | None) -> mx.array:
        return _orthorhombic_box(cell, self._unit_box_cache)

    def _geometry(self) -> mx.array:
        device = str(mx.default_device())
        geometry = self._geometry_cache.get(device)
        if geometry is None:
            geometry = mx.array([self.oh_distance, self.hh_distance], dtype=mx.float32)
            self._geometry_cache[device] = geometry
        return geometry

    def _params(self, *, periodic: bool) -> mx.array:
        key = (str(mx.default_device()), periodic)
        params = self._params_cache.get(key)
        if params is None:
            params = mx.array(
                [int(self.waters.shape[0]), int(periodic)],
                dtype=mx.int32,
            )
            self._params_cache[key] = params
        return params

    def _metal_position_deltas(
        self,
        reference_positions: mx.array,
        predicted_positions: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        water_count = int(self.waters.shape[0])
        if water_count == 0:
            return mx.zeros((0, 3, 3), dtype=mx.float32)
        (deltas,) = _settle_water_position_kernel()(
            inputs=[
                reference_positions,
                predicted_positions,
                masses,
                self.waters,
                self._geometry(),
                self._box(cell),
                self._params(periodic=cell is not None),
            ],
            output_shapes=[(water_count, 3, 3)],
            output_dtypes=[mx.float32],
            grid=(water_count, 1, 1),
            threadgroup=(min(256, water_count), 1, 1),
            init_value=0.0,
        )
        return deltas

    def _metal_velocity_deltas(
        self,
        positions: mx.array,
        velocities: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        water_count = int(self.waters.shape[0])
        if water_count == 0:
            return mx.zeros((0, 3, 3), dtype=mx.float32)
        (deltas,) = _settle_water_velocity_kernel()(
            inputs=[
                positions,
                velocities,
                masses,
                self.waters,
                self._box(cell),
                self._params(periodic=cell is not None),
            ],
            output_shapes=[(water_count, 3, 3)],
            output_dtypes=[mx.float32],
            grid=(water_count, 1, 1),
            threadgroup=(min(256, water_count), 1, 1),
            init_value=0.0,
        )
        return deltas

    def _scatter_deltas(self, values: mx.array, deltas: mx.array) -> mx.array:
        return values.at[self._flat_water_atoms].add(
            mx.reshape(deltas, (-1, 3))
        )

    def max_error(self, positions, cell: Cell | None = None) -> mx.array:
        """Return the maximum absolute SETTLE distance error."""

        return self._pair_constraints.max_error(positions, cell)

    def _apply_positions_unchecked(
        self,
        positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Project water triplets onto rigid geometry without an error graph."""

        constrained = as_mx_array(positions)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return constrained
        if self._max_pair_index >= constrained.shape[0]:
            msg = "SETTLE water atom index outside positions"
            raise ValueError(msg)
        if masses.shape != (constrained.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)

        oxygen = self.waters[:, 0]
        hydrogen_a = self.waters[:, 1]
        hydrogen_b = self.waters[:, 2]
        origins = constrained[oxygen]
        first = constrained[hydrogen_a] - origins
        second = constrained[hydrogen_b] - origins
        if cell is not None:
            first = cell.minimum_image(first)
            second = cell.minimum_image(second)

        bisector = _unit_vectors_mx(first + second, first)
        difference = first - second
        difference = difference - mx.sum(
            difference * bisector,
            axis=-1,
            keepdims=True,
        ) * bisector
        fallback_axis = mx.where(
            (mx.abs(bisector[:, :1]) > 0.9),
            mx.array([[0.0, 1.0, 0.0]], dtype=constrained.dtype),
            mx.array([[1.0, 0.0, 0.0]], dtype=constrained.dtype),
        )
        difference = _unit_vectors_mx(
            difference,
            _cross_vectors_mx(bisector, fallback_axis),
        )

        half_hh = 0.5 * float(self.hh_distance)
        along_bisector = float(
            np.sqrt(float(self.oh_distance) ** 2 - half_hh * half_hh)
        )
        target_a = along_bisector * bisector + half_hh * difference
        target_b = along_bisector * bisector - half_hh * difference
        oxygen_mass = masses[oxygen]
        hydrogen_a_mass = masses[hydrogen_a]
        hydrogen_b_mass = masses[hydrogen_b]
        total_mass = oxygen_mass + hydrogen_a_mass + hydrogen_b_mass
        current_center = origins + (
            hydrogen_a_mass[:, None] * first
            + hydrogen_b_mass[:, None] * second
        ) / total_mass[:, None]
        target_center_offset = (
            hydrogen_a_mass[:, None] * target_a
            + hydrogen_b_mass[:, None] * target_b
        ) / total_mass[:, None]
        projected_oxygen = current_center - target_center_offset
        projected_a = projected_oxygen + target_a
        projected_b = projected_oxygen + target_b
        deltas = mx.stack(
            [
                projected_oxygen - constrained[oxygen],
                projected_a - constrained[hydrogen_a],
                projected_b - constrained[hydrogen_b],
            ],
            axis=1,
        )
        return self._scatter_deltas(constrained, deltas)

    def apply_positions(
        self,
        positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Project water triplets onto the configured rigid geometry."""

        constrained = self._apply_positions_unchecked(positions, masses, cell)
        return constrained, self.max_error(constrained, cell)

    def _project_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Project one SETTLE step without constructing its error diagnostic."""

        reference = as_mx_array(reference_positions)
        predicted = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return predicted, None
        if reference.shape != predicted.shape:
            msg = "reference_positions and predicted_positions must have matching shapes"
            raise ValueError(msg)
        if self._max_pair_index >= predicted.shape[0]:
            msg = "SETTLE water atom index outside positions"
            raise ValueError(msg)
        if masses.shape != (predicted.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)

        if self._metal_compatible(cell):
            deltas = self._metal_position_deltas(reference, predicted, masses, cell)
            constrained = self._scatter_deltas(predicted, deltas)
            return constrained, None

        oxygen = self.waters[:, 0]
        hydrogen_a = self.waters[:, 1]
        hydrogen_b = self.waters[:, 2]

        def displacement(first: mx.array, second: mx.array) -> mx.array:
            value = first - second
            return cell.minimum_image(value) if cell is not None else value

        old_b = displacement(reference[hydrogen_a], reference[oxygen])
        old_c = displacement(reference[hydrogen_b], reference[oxygen])
        step_o = displacement(predicted[oxygen], reference[oxygen])
        step_a = displacement(predicted[hydrogen_a], reference[hydrogen_a])
        step_b = displacement(predicted[hydrogen_b], reference[hydrogen_b])

        # Vectorized transcription of OpenMM's ReferenceSETTLEAlgorithm::apply:
        # preserve the predicted center of mass, solve the rigid geometry in a
        # frame defined by the prior constrained water, then rotate it back.
        mass_o = masses[oxygen]
        mass_a = masses[hydrogen_a]
        mass_b = masses[hydrogen_b]
        total_mass = mass_o + mass_a + mass_b
        center = (
            mass_o[:, None] * step_o
            + mass_a[:, None] * (old_b + step_a)
            + mass_b[:, None] * (old_c + step_b)
        ) / total_mass[:, None]
        centered_o = step_o - center
        centered_a = old_b + step_a - center
        centered_b = old_c + step_b - center

        axis_z = _cross_vectors_mx(old_b, old_c)
        axis_z = axis_z / mx.sqrt(
            mx.maximum(mx.sum(axis_z * axis_z, axis=-1), 1.0e-20)
        )[:, None]
        axis_x = _cross_vectors_mx(centered_o, axis_z)
        axis_x = axis_x / mx.sqrt(
            mx.maximum(mx.sum(axis_x * axis_x, axis=-1), 1.0e-20)
        )[:, None]
        axis_y = _cross_vectors_mx(axis_z, axis_x)
        axis_y = axis_y / mx.sqrt(
            mx.maximum(mx.sum(axis_y * axis_y, axis=-1), 1.0e-20)
        )[:, None]

        def component(values: mx.array, axis: mx.array) -> mx.array:
            return mx.sum(values * axis, axis=-1)

        old_b_x = component(old_b, axis_x)
        old_b_y = component(old_b, axis_y)
        old_c_x = component(old_c, axis_x)
        old_c_y = component(old_c, axis_y)
        centered_o_z = component(centered_o, axis_z)
        centered_a_x = component(centered_a, axis_x)
        centered_a_y = component(centered_a, axis_y)
        centered_a_z = component(centered_a, axis_z)
        centered_b_x = component(centered_b, axis_x)
        centered_b_y = component(centered_b, axis_y)
        centered_b_z = component(centered_b, axis_z)

        half_hh = 0.5 * float(self.hh_distance)
        oxygen_to_h_axis = float(
            np.sqrt(float(self.oh_distance) ** 2 - half_hh * half_hh)
        )
        oxygen_radius = oxygen_to_h_axis * (mass_a + mass_b) / total_mass
        hydrogen_radius = oxygen_to_h_axis - oxygen_radius
        sin_phi = mx.clip(centered_o_z / oxygen_radius, -1.0, 1.0)
        cos_phi = mx.sqrt(mx.maximum(1.0 - sin_phi * sin_phi, 0.0))
        sin_psi = mx.clip(
            (centered_a_z - centered_b_z)
            / mx.maximum(2.0 * half_hh * cos_phi, 1.0e-20),
            -1.0,
            1.0,
        )
        cos_psi = mx.sqrt(mx.maximum(1.0 - sin_psi * sin_psi, 0.0))

        oxygen_y = oxygen_radius * cos_phi
        hydrogen_x = -half_hh * cos_psi
        hydrogen_a_y = -hydrogen_radius * cos_phi - half_hh * sin_psi * sin_phi
        hydrogen_b_y = -hydrogen_radius * cos_phi + half_hh * sin_psi * sin_phi
        hydrogen_x_squared = hydrogen_x * hydrogen_x
        current_hh_squared = (
            4.0 * hydrogen_x_squared
            + (hydrogen_a_y - hydrogen_b_y) ** 2
            + (centered_a_z - centered_b_z) ** 2
        )
        delta_x = 2.0 * hydrogen_x + mx.sqrt(
            mx.maximum(
                4.0 * hydrogen_x_squared
                - current_hh_squared
                + float(self.hh_distance) ** 2,
                0.0,
            )
        )
        hydrogen_x = hydrogen_x - 0.5 * delta_x

        alpha = (
            hydrogen_x * (old_b_x - old_c_x)
            + old_b_y * hydrogen_a_y
            + old_c_y * hydrogen_b_y
        )
        beta = (
            hydrogen_x * (old_c_y - old_b_y)
            + old_b_x * hydrogen_a_y
            + old_c_x * hydrogen_b_y
        )
        gamma = (
            old_b_x * centered_a_y
            - centered_a_x * old_b_y
            + old_c_x * centered_b_y
            - centered_b_x * old_c_y
        )
        alpha_beta_squared = alpha * alpha + beta * beta
        sin_theta = (
            alpha * gamma
            - beta
            * mx.sqrt(mx.maximum(alpha_beta_squared - gamma * gamma, 0.0))
        ) / mx.maximum(alpha_beta_squared, 1.0e-20)
        sin_theta = mx.clip(sin_theta, -1.0, 1.0)
        cos_theta = mx.sqrt(mx.maximum(1.0 - sin_theta * sin_theta, 0.0))

        oxygen_x = -oxygen_y * sin_theta
        oxygen_y = oxygen_y * cos_theta
        hydrogen_a_x = hydrogen_x * cos_theta - hydrogen_a_y * sin_theta
        hydrogen_a_y = hydrogen_x * sin_theta + hydrogen_a_y * cos_theta
        hydrogen_b_x = -hydrogen_x * cos_theta - hydrogen_b_y * sin_theta
        hydrogen_b_y = -hydrogen_x * sin_theta + hydrogen_b_y * cos_theta

        def from_frame(x, y, z) -> mx.array:
            return x[:, None] * axis_x + y[:, None] * axis_y + z[:, None] * axis_z

        projected_o = reference[oxygen] + center + from_frame(
            oxygen_x,
            oxygen_y,
            centered_o_z,
        )
        projected_a = reference[oxygen] + center + from_frame(
            hydrogen_a_x,
            hydrogen_a_y,
            centered_a_z,
        )
        projected_b = reference[oxygen] + center + from_frame(
            hydrogen_b_x,
            hydrogen_b_y,
            centered_b_z,
        )
        deltas = mx.stack(
            [
                projected_o - predicted[oxygen],
                projected_a - predicted[hydrogen_a],
                projected_b - predicted[hydrogen_b],
            ],
            axis=1,
        )
        constrained = self._scatter_deltas(predicted, deltas)
        return constrained, None

    def apply_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Apply the SETTLE dynamics projection from a constrained reference state."""

        constrained, _ = self._project_position_step(
            reference_positions,
            predicted_positions,
            masses,
            cell,
        )
        return constrained, self.max_error(constrained, cell)

    def _apply_position_step_unchecked(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Project one SETTLE step without constructing its error diagnostic."""

        constrained, _ = self._project_position_step(
            reference_positions,
            predicted_positions,
            masses,
            cell,
        )
        return constrained

    def apply_velocities(
        self,
        positions,
        velocities,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Remove constrained relative velocity components for SETTLE pairs."""

        positions = as_mx_array(positions)
        constrained = as_mx_array(velocities)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return constrained
        if self._max_pair_index >= positions.shape[0]:
            msg = "SETTLE water atom index outside positions"
            raise ValueError(msg)
        if masses.shape != (positions.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)

        if self._metal_compatible(cell):
            deltas = self._metal_velocity_deltas(positions, constrained, masses, cell)
            return self._scatter_deltas(constrained, deltas)

        oxygen = self.waters[:, 0]
        hydrogen_a = self.waters[:, 1]
        hydrogen_b = self.waters[:, 2]
        q_oh_a = positions[oxygen] - positions[hydrogen_a]
        q_oh_b = positions[oxygen] - positions[hydrogen_b]
        q_hh = positions[hydrogen_a] - positions[hydrogen_b]
        if cell is not None:
            q_oh_a = cell.minimum_image(q_oh_a)
            q_oh_b = cell.minimum_image(q_oh_b)
            q_hh = cell.minimum_image(q_hh)

        inverse_oxygen = 1.0 / masses[oxygen]
        inverse_hydrogen_a = 1.0 / masses[hydrogen_a]
        inverse_hydrogen_b = 1.0 / masses[hydrogen_b]
        dot_oh = mx.sum(q_oh_a * q_oh_b, axis=-1)
        dot_a_hh = mx.sum(q_oh_a * q_hh, axis=-1)
        dot_b_hh = mx.sum(q_oh_b * q_hh, axis=-1)
        matrix = mx.stack(
            [
                mx.stack(
                    [
                        (inverse_oxygen + inverse_hydrogen_a)
                        * mx.sum(q_oh_a * q_oh_a, axis=-1),
                        inverse_oxygen * dot_oh,
                        -inverse_hydrogen_a * dot_a_hh,
                    ],
                    axis=-1,
                ),
                mx.stack(
                    [
                        inverse_oxygen * dot_oh,
                        (inverse_oxygen + inverse_hydrogen_b)
                        * mx.sum(q_oh_b * q_oh_b, axis=-1),
                        inverse_hydrogen_b * dot_b_hh,
                    ],
                    axis=-1,
                ),
                mx.stack(
                    [
                        -inverse_hydrogen_a * dot_a_hh,
                        inverse_hydrogen_b * dot_b_hh,
                        (inverse_hydrogen_a + inverse_hydrogen_b)
                        * mx.sum(q_hh * q_hh, axis=-1),
                    ],
                    axis=-1,
                ),
            ],
            axis=-2,
        )
        rhs = -mx.stack(
            [
                mx.sum(
                    q_oh_a
                    * (constrained[oxygen] - constrained[hydrogen_a]),
                    axis=-1,
                ),
                mx.sum(
                    q_oh_b
                    * (constrained[oxygen] - constrained[hydrogen_b]),
                    axis=-1,
                ),
                mx.sum(
                    q_hh
                    * (
                        constrained[hydrogen_a]
                        - constrained[hydrogen_b]
                    ),
                    axis=-1,
                ),
            ],
            axis=-1,
        )
        row_0 = matrix[:, 0, :]
        row_1 = matrix[:, 1, :]
        row_2 = matrix[:, 2, :]
        cross_12 = _cross_vectors_mx(row_1, row_2)
        determinant = mx.sum(row_0 * cross_12, axis=-1)
        safe_determinant = mx.where(
            mx.abs(determinant) > 1.0e-20,
            determinant,
            1.0,
        )
        multipliers = (
            rhs[:, :1] * cross_12
            + rhs[:, 1:2] * _cross_vectors_mx(row_2, row_0)
            + rhs[:, 2:3] * _cross_vectors_mx(row_0, row_1)
        ) / safe_determinant[:, None]
        lambda_oh_a = multipliers[:, 0]
        lambda_oh_b = multipliers[:, 1]
        lambda_hh = multipliers[:, 2]
        oxygen_correction = inverse_oxygen[:, None] * (
            lambda_oh_a[:, None] * q_oh_a
            + lambda_oh_b[:, None] * q_oh_b
        )
        hydrogen_a_correction = inverse_hydrogen_a[:, None] * (
            -lambda_oh_a[:, None] * q_oh_a
            + lambda_hh[:, None] * q_hh
        )
        hydrogen_b_correction = inverse_hydrogen_b[:, None] * (
            -lambda_oh_b[:, None] * q_oh_b
            - lambda_hh[:, None] * q_hh
        )
        deltas = mx.stack(
            [oxygen_correction, hydrogen_a_correction, hydrogen_b_correction],
            axis=1,
        )
        return self._scatter_deltas(constrained, deltas)

    def _apply_pre_force_velocities(
        self,
        positions,
        velocities,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Skip the redundant first of two SETTLE velocity projections."""

        del positions, masses, cell
        return as_mx_array(velocities)


@dataclass(frozen=True)
class CompositeConstraints:
    """Apply multiple constraint objects through the standard constraint protocol."""

    constraints: tuple[object, ...]

    def __post_init__(self) -> None:
        if not self.constraints:
            msg = "CompositeConstraints requires at least one constraint object"
            raise ValueError(msg)
        pairs = []
        child_atoms: list[set[int]] = []
        for constraint in self.constraints:
            constraint_pairs = getattr(constraint, "pairs", None)
            if constraint_pairs is None:
                msg = "constraint objects must expose pairs"
                raise ValueError(msg)
            pair_array = np.asarray(
                constraint_pairs,
                dtype=np.int32,
            ).reshape((-1, 2))
            pairs.append(pair_array)
            child_atoms.append(set(int(value) for value in pair_array.reshape(-1)))
        object.__setattr__(
            self,
            "pairs",
            mx.array(np.concatenate(pairs, axis=0), dtype=mx.int32) if pairs else _empty_pairs(),
        )
        requires_iteration = any(
            bool(child_atoms[left] & child_atoms[right])
            for left in range(len(child_atoms))
            for right in range(left + 1, len(child_atoms))
        )
        object.__setattr__(self, "_requires_iteration", requires_iteration)

        settle_children = [
            child
            for child in self.constraints
            if type(child) is SettleWaterConstraints
        ]
        shake_children = [
            child
            for child in self.constraints
            if type(child) is _ShakeClusterConstraints
        ]
        dense_children_supported = bool(
            not requires_iteration
            and len(self.constraints) == 2
            and len(settle_children) == 1
            and len(shake_children) == 1
            and settle_children[0].waters.shape[0] > 0
            and shake_children[0].cluster_count > 0
        )
        dense_settle = settle_children[0] if dense_children_supported else None
        dense_shake = shake_children[0] if dense_children_supported else None
        owner_maps = None
        if dense_settle is not None and dense_shake is not None:
            waters = np.asarray(dense_settle.waters, dtype=np.int32)
            cluster_atoms = np.asarray(dense_shake.cluster_atoms, dtype=np.int32)
            peripheral_counts = np.asarray(
                dense_shake.peripheral_counts,
                dtype=np.int32,
            )
            owner_count = 1 + max(
                int(np.max(waters)),
                int(np.max(cluster_atoms)),
            )
            owner_family = np.zeros((owner_count,), dtype=np.int32)
            owner_rows = np.zeros((owner_count,), dtype=np.int32)
            owner_slots = np.zeros((owner_count,), dtype=np.int32)
            for row, atoms in enumerate(waters):
                for slot, atom in enumerate(atoms):
                    owner_family[atom] = 1
                    owner_rows[atom] = row
                    owner_slots[atom] = slot
            for row, count in enumerate(peripheral_counts):
                for slot, atom in enumerate(cluster_atoms[row, : int(count) + 1]):
                    owner_family[atom] = 2
                    owner_rows[atom] = row
                    owner_slots[atom] = slot
            owner_maps = (owner_family, owner_rows, owner_slots)
        object.__setattr__(self, "_dense_settle", dense_settle)
        object.__setattr__(self, "_dense_shake", dense_shake)
        object.__setattr__(self, "_dense_owner_maps", owner_maps)
        object.__setattr__(self, "_dense_owner_device_cache", {})
        object.__setattr__(self, "_dense_params_cache", {})
        object.__setattr__(self, "_dense_placeholder_cache", {})

    def _dense_metal_ready(
        self,
        arrays: tuple[mx.array, ...],
        cell: Cell | None,
    ) -> bool:
        return bool(
            self._dense_owner_maps is not None
            and all(values.dtype == mx.float32 for values in arrays)
            and mx.metal.is_available()
            and "gpu" in str(mx.default_device()).lower()
            and (cell is None or cell.is_orthorhombic)
        )

    def _dense_device_state(
        self,
        atom_count: int,
        *,
        apply_settle: bool,
        apply_shake: bool,
    ) -> tuple[tuple[mx.array, mx.array, mx.array], mx.array, mx.array]:
        device = str(mx.default_device())
        owners = self._dense_owner_device_cache.get(device)
        if owners is None:
            owners = tuple(
                mx.array(values, dtype=mx.int32)
                for values in self._dense_owner_maps
            )
            self._dense_owner_device_cache[device] = owners
        params_key = (device, atom_count, apply_settle, apply_shake)
        params = self._dense_params_cache.get(params_key)
        if params is None:
            params = mx.array(
                [
                    atom_count,
                    int(self._dense_owner_maps[0].shape[0]),
                    int(apply_settle),
                    int(apply_shake),
                ],
                dtype=mx.int32,
            )
            self._dense_params_cache[params_key] = params
        settle_placeholder = self._dense_placeholder_cache.get(device)
        if settle_placeholder is None:
            settle_placeholder = mx.zeros((1, 3, 3), dtype=mx.float32)
            self._dense_placeholder_cache[device] = settle_placeholder
        return owners, params, settle_placeholder

    def _dense_position_step(
        self,
        reference_positions: mx.array,
        predicted_positions: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array | None:
        if not self._dense_metal_ready(
            (reference_positions, predicted_positions, masses),
            cell,
        ):
            return None
        if reference_positions.shape != predicted_positions.shape:
            msg = "reference_positions and predicted_positions must have matching shapes"
            raise ValueError(msg)
        if predicted_positions.ndim != 2 or predicted_positions.shape[1] != 3:
            msg = "positions must have shape (n_particles, 3)"
            raise ValueError(msg)
        if masses.shape != (predicted_positions.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        if self._dense_owner_maps[0].shape[0] > predicted_positions.shape[0]:
            msg = "constraint atom index outside positions"
            raise ValueError(msg)

        settle = self._dense_settle
        shake = self._dense_shake
        settle_deltas = settle._metal_position_deltas(
            reference_positions,
            predicted_positions,
            masses,
            cell,
        )
        shake_deltas = shake._metal_position_deltas(
            reference_positions,
            predicted_positions,
            masses,
            cell,
        )
        owners, params, _ = self._dense_device_state(
            predicted_positions.shape[0],
            apply_settle=True,
            apply_shake=True,
        )
        return _dense_constraint_apply(
            predicted_positions,
            *owners,
            settle_deltas,
            shake_deltas,
            params,
        )

    def _dense_velocities(
        self,
        positions: mx.array,
        velocities: mx.array,
        masses: mx.array,
        cell: Cell | None,
        *,
        apply_settle: bool,
    ) -> mx.array | None:
        if not self._dense_metal_ready((positions, velocities, masses), cell):
            return None
        if positions.shape != velocities.shape:
            msg = "positions and velocities must have matching shapes"
            raise ValueError(msg)
        if positions.ndim != 2 or positions.shape[1] != 3:
            msg = "positions must have shape (n_particles, 3)"
            raise ValueError(msg)
        if masses.shape != (positions.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        if self._dense_owner_maps[0].shape[0] > positions.shape[0]:
            msg = "constraint atom index outside positions"
            raise ValueError(msg)

        settle = self._dense_settle
        shake = self._dense_shake
        shake_deltas = shake._metal_velocity_deltas(
            positions,
            velocities,
            masses,
            cell,
        )
        owners, params, settle_placeholder = self._dense_device_state(
            positions.shape[0],
            apply_settle=apply_settle,
            apply_shake=True,
        )
        settle_deltas = (
            settle._metal_velocity_deltas(
                positions,
                velocities,
                masses,
                cell,
            )
            if apply_settle
            else settle_placeholder
        )
        return _dense_constraint_apply(
            velocities,
            *owners,
            settle_deltas,
            shake_deltas,
            params,
        )

    def max_error(self, positions, cell: Cell | None = None) -> mx.array:
        """Return the maximum absolute error across child constraints."""

        errors = [constraint.max_error(positions, cell) for constraint in self.constraints]
        return mx.max(mx.stack(errors))

    def apply_positions(
        self,
        positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Apply child position constraints in sequence."""

        constrained = as_mx_array(positions)
        cycles = 8 if self._requires_iteration else 1
        for _ in range(cycles):
            for constraint in self.constraints:
                constrained, _ = constraint.apply_positions(
                    constrained,
                    masses,
                    cell,
                )
        return constrained, self.max_error(constrained, cell)

    def apply_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Apply dynamics-aware child position constraints in sequence."""

        reference = as_mx_array(reference_positions)
        constrained = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        dense = self._dense_position_step(
            reference,
            constrained,
            masses,
            cell,
        )
        if dense is not None:
            return dense, self.max_error(dense, cell)
        cycles = 8 if self._requires_iteration else 1
        for _ in range(cycles):
            for constraint in self.constraints:
                step_projector = getattr(constraint, "apply_position_step", None)
                if step_projector is None:
                    constrained, _ = constraint.apply_positions(
                        constrained,
                        masses,
                        cell,
                    )
                else:
                    constrained, _ = step_projector(
                        reference,
                        constrained,
                        masses,
                        cell,
                    )
        return constrained, self.max_error(constrained, cell)

    def apply_velocities(
        self,
        positions,
        velocities,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Apply child velocity constraints in sequence."""

        positions = as_mx_array(positions)
        constrained = as_mx_array(velocities)
        masses = as_mx_array(masses)
        dense = self._dense_velocities(
            positions,
            constrained,
            masses,
            cell,
            apply_settle=True,
        )
        if dense is not None:
            return dense
        cycles = 8 if self._requires_iteration else 1
        for _ in range(cycles):
            for constraint in self.constraints:
                constrained = constraint.apply_velocities(
                    positions,
                    constrained,
                    masses,
                    cell,
                )
        return constrained

    def _apply_pre_force_velocities(
        self,
        positions,
        velocities,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Project non-SETTLE children before the final constrained kick."""

        if self._requires_iteration:
            return self.apply_velocities(positions, velocities, masses, cell)
        positions = as_mx_array(positions)
        constrained = as_mx_array(velocities)
        masses = as_mx_array(masses)
        dense = self._dense_velocities(
            positions,
            constrained,
            masses,
            cell,
            apply_settle=False,
        )
        if dense is not None:
            return dense
        for constraint in self.constraints:
            if isinstance(constraint, SettleWaterConstraints):
                continue
            constrained = constraint.apply_velocities(
                positions,
                constrained,
                masses,
                cell,
            )
        return constrained


def _project_constraint_positions_unchecked(
    constraints: object,
    predicted_positions,
    masses,
    cell: Cell | None = None,
    *,
    reference_positions=None,
) -> mx.array:
    """Project positions without constructing a retained error diagnostic."""

    constrained = as_mx_array(predicted_positions)
    if isinstance(constraints, CompositeConstraints):
        if reference_positions is not None:
            dense = constraints._dense_position_step(
                as_mx_array(reference_positions),
                constrained,
                as_mx_array(masses),
                cell,
            )
            if dense is not None:
                return dense
        cycles = 8 if constraints._requires_iteration else 1
        for _ in range(cycles):
            for child in constraints.constraints:
                constrained = _project_constraint_positions_unchecked(
                    child,
                    constrained,
                    masses,
                    cell,
                    reference_positions=reference_positions,
                )
        return constrained
    unchecked_step_projector = getattr(
        constraints,
        "_apply_position_step_unchecked",
        None,
    )
    unchecked_position_projector = getattr(
        constraints,
        "_apply_positions_unchecked",
        None,
    )
    step_projector = getattr(constraints, "apply_position_step", None)
    if reference_positions is not None and unchecked_step_projector is not None:
        constrained = unchecked_step_projector(
            reference_positions,
            constrained,
            masses,
            cell,
        )
    elif reference_positions is None and unchecked_position_projector is not None:
        constrained = unchecked_position_projector(
            constrained,
            masses,
            cell,
        )
    elif reference_positions is None or step_projector is None:
        constrained, _ = constraints.apply_positions(constrained, masses, cell)
    else:
        constrained, _ = step_projector(
            reference_positions,
            constrained,
            masses,
            cell,
        )
    return constrained


def _unit_vectors_mx(values: mx.array, fallback: mx.array) -> mx.array:
    norm = mx.sqrt(mx.maximum(mx.sum(values * values, axis=-1), 1.0e-20))
    fallback_norm = mx.sqrt(
        mx.maximum(mx.sum(fallback * fallback, axis=-1), 1.0e-20)
    )
    normalized = values / norm[:, None]
    normalized_fallback = fallback / fallback_norm[:, None]
    default = mx.broadcast_to(
        mx.array([[1.0, 0.0, 0.0]], dtype=values.dtype),
        values.shape,
    )
    normalized_fallback = mx.where(
        (fallback_norm > 1.0e-8)[:, None],
        normalized_fallback,
        default,
    )
    return mx.where(
        (norm > 1.0e-8)[:, None],
        normalized,
        normalized_fallback,
    )


def _cross_vectors_mx(left: mx.array, right: mx.array) -> mx.array:
    return mx.stack(
        [
            left[:, 1] * right[:, 2] - left[:, 2] * right[:, 1],
            left[:, 2] * right[:, 0] - left[:, 0] * right[:, 2],
            left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0],
        ],
        axis=-1,
    )


__all__ = ["CompositeConstraints", "DistanceConstraints", "SettleWaterConstraints"]
