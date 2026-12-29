"""Pair-distance constraints for molecular dynamics."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.metal_kernels import (
    _SETTLE_NEWTON_ITERATIONS,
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
        if not np.isfinite(distances).all() or np.any(distances <= 0.0):
            msg = "constraint distances must be positive"
            raise ValueError(msg)
        if not np.isfinite(self.tolerance) or self.tolerance <= 0.0:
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

    def _small_cluster_position_displacement(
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
            return mx.zeros_like(predicted_positions)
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
        return self._scatter_small_cluster_deltas(
            mx.zeros_like(predicted_positions),
            deltas,
        )

    def _small_cluster_position_step(
        self,
        reference_positions: mx.array,
        predicted_positions: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array | None:
        displacement = self._small_cluster_position_displacement(
            reference_positions,
            predicted_positions,
            masses,
            cell,
        )
        if displacement is None:
            return None
        return predicted_positions + displacement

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

        predicted = as_mx_array(predicted_positions)
        displacement = self._position_step_displacement(
            reference_positions,
            predicted,
            masses,
            cell,
        )
        return predicted + displacement

    def _generic_position_step_displacement(
        self,
        reference: mx.array,
        predicted: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        """Return graph-based SHAKE displacements relative to predicted bonds."""

        i = self.pairs[:, 0]
        j = self.pairs[:, 1]
        inverse_masses = 1.0 / masses
        reference_displacement = reference[i] - reference[j]
        predicted_displacement = predicted[i] - predicted[j]
        if cell is not None:
            reference_displacement = cell.minimum_image(reference_displacement)
            predicted_displacement = cell.minimum_image(predicted_displacement)
        inverse_mass_sum = inverse_masses[i] + inverse_masses[j]
        target_squared = self.distances * self.distances
        delta = mx.zeros_like(predicted)
        for _ in range(self.max_iterations):
            displacement = predicted_displacement + (delta[i] - delta[j])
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
            delta = delta.at[i].add(inverse_masses[i, None] * correction)
            delta = delta.at[j].add(-inverse_masses[j, None] * correction)
        return delta

    def _generic_position_step(
        self,
        reference: mx.array,
        constrained: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        """Apply the graph-based SHAKE fallback without building an error graph."""

        return constrained + self._generic_position_step_displacement(
            reference,
            constrained,
            masses,
            cell,
        )

    def _position_step_displacement(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the SHAKE displacement of one dynamics step."""

        reference = as_mx_array(reference_positions)
        predicted = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return mx.zeros_like(predicted)
        if reference.shape != predicted.shape:
            msg = "reference_positions and predicted_positions must have matching shapes"
            raise ValueError(msg)
        if self._max_pair_index >= predicted.shape[0]:
            msg = "constraint pair index outside positions"
            raise ValueError(msg)
        clustered = self._small_cluster_position_displacement(
            reference,
            predicted,
            masses,
            cell,
        )
        if clustered is not None:
            return clustered
        return self._generic_position_step_displacement(
            reference,
            predicted,
            masses,
            cell,
        )

    def apply_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Apply a SHAKE position step from a constrained reference geometry."""

        constrained = self._apply_position_step_unchecked(
            reference_positions,
            predicted_positions,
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
        delta = mx.zeros_like(constrained)
        for _ in range(self.max_iterations):
            relative_velocity = (
                (constrained[i] + delta[i]) - (constrained[j] + delta[j])
            )
            relative_along_bond = mx.sum(relative_velocity * unit, axis=-1)
            correction = relative_along_bond[:, None] * unit
            delta = delta.at[i].add(-weight_i[:, None] * correction)
            delta = delta.at[j].add(weight_j[:, None] * correction)
        return constrained + delta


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
        if not np.isfinite(distances).all() or np.any(distances <= 0.0):
            msg = "SHAKE distances must be positive"
            raise ValueError(msg)
        if not np.isfinite(self.tolerance) or self.tolerance <= 0.0:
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
        center_atoms = cluster_atoms[:, 0]
        safe_outer_atoms = np.where(
            cluster_atoms[:, 1:] >= 0,
            cluster_atoms[:, 1:],
            cluster_atoms[:, :1],
        )
        active_outer_mask = (
            peripheral_counts[:, None] > np.arange(3, dtype=np.int32)[None, :]
        )
        object.__setattr__(self, "cluster_atoms", mx.array(cluster_atoms, dtype=mx.int32))
        object.__setattr__(
            self,
            "_center_atoms",
            mx.array(center_atoms, dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_safe_outer_atoms",
            mx.array(safe_outer_atoms, dtype=mx.int32),
        )
        object.__setattr__(
            self,
            "_active_outer_mask",
            mx.array(active_outer_mask, dtype=mx.bool_),
        )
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

    def _metal_compatible(self, cell: Cell | None, *arrays: mx.array) -> bool:
        return bool(
            bool(arrays)
            and mx.metal.is_available()
            and "gpu" in str(mx.default_device()).lower()
            and (cell is None or cell.is_orthorhombic)
            and all(values.dtype == mx.float32 for values in arrays)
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

    def apply_positions(
        self,
        positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Project an arbitrary geometry through the reference SHAKE fallback."""

        return self._pair_constraints.apply_positions(positions, masses, cell)

    def _reference_position_deltas(
        self,
        reference: mx.array,
        predicted: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        """Solve coupled cluster SHAKE impulses with the same steps as Metal."""

        if self.cluster_count == 0:
            return mx.zeros((0, 4, 3), dtype=predicted.dtype)

        def dot(left: mx.array, right: mx.array) -> mx.array:
            return mx.sum(left * right, axis=-1, keepdims=True)

        active_0 = self._active_outer_mask[:, 0:1]
        active_1 = self._active_outer_mask[:, 1:2]
        active_2 = self._active_outer_mask[:, 2:3]
        active_masks = (active_0, active_1, active_2)

        def cluster_bonds(positions: mx.array) -> tuple[mx.array, mx.array, mx.array]:
            center_pos = positions[self._center_atoms]
            vectors = []
            for slot, active_mask in enumerate(active_masks):
                vector = center_pos - positions[self._safe_outer_atoms[:, slot]]
                if cell is not None:
                    vector = cell.minimum_image(vector)
                vectors.append(mx.where(active_mask, vector, 0.0))
            return vectors[0], vectors[1], vectors[2]

        old_0, old_1, old_2 = cluster_bonds(reference)
        new_0, new_1, new_2 = cluster_bonds(predicted)
        inv_center = (1.0 / masses[self._center_atoms])[:, None]
        inv_outer_0 = mx.where(
            active_0,
            (1.0 / masses[self._safe_outer_atoms[:, 0]])[:, None],
            0.0,
        )
        inv_outer_1 = mx.where(
            active_1,
            (1.0 / masses[self._safe_outer_atoms[:, 1]])[:, None],
            0.0,
        )
        inv_outer_2 = mx.where(
            active_2,
            (1.0 / masses[self._safe_outer_atoms[:, 2]])[:, None],
            0.0,
        )
        target_squared = (self.distances * self.distances)[:, None]
        exit_tolerance = 2.5e-7 * target_squared

        multiplier_0 = mx.zeros_like(inv_center)
        multiplier_1 = mx.zeros_like(inv_center)
        multiplier_2 = mx.zeros_like(inv_center)
        delta_center = mx.zeros_like(old_0)
        delta_0 = mx.zeros_like(old_0)
        delta_1 = mx.zeros_like(old_0)
        delta_2 = mx.zeros_like(old_0)
        still_active = mx.ones((self.cluster_count, 1), dtype=mx.bool_)

        for _ in range(self.max_iterations):
            bond_0 = mx.where(active_0, new_0 + (delta_center - delta_0), 0.0)
            bond_1 = mx.where(active_1, new_1 + (delta_center - delta_1), 0.0)
            bond_2 = mx.where(active_2, new_2 + (delta_center - delta_2), 0.0)
            error_0 = mx.where(active_0, target_squared - dot(bond_0, bond_0), 0.0)
            error_1 = mx.where(active_1, target_squared - dot(bond_1, bond_1), 0.0)
            error_2 = mx.where(active_2, target_squared - dot(bond_2, bond_2), 0.0)
            max_abs_error = mx.maximum(
                mx.abs(error_0),
                mx.maximum(mx.abs(error_1), mx.abs(error_2)),
            )
            still_active = still_active & (max_abs_error > exit_tolerance)

            row_0 = mx.concatenate(
                [
                    mx.where(
                        active_0,
                        2.0 * (inv_center + inv_outer_0) * dot(bond_0, old_0),
                        1.0,
                    ),
                    mx.where(active_1, 2.0 * inv_center * dot(bond_0, old_1), 0.0),
                    mx.where(active_2, 2.0 * inv_center * dot(bond_0, old_2), 0.0),
                ],
                axis=-1,
            )
            row_1 = mx.concatenate(
                [
                    mx.where(active_1, 2.0 * inv_center * dot(bond_1, old_0), 0.0),
                    mx.where(
                        active_1,
                        2.0 * (inv_center + inv_outer_1) * dot(bond_1, old_1),
                        1.0,
                    ),
                    mx.where(active_2, 2.0 * inv_center * dot(bond_1, old_2), 0.0),
                ],
                axis=-1,
            )
            row_2 = mx.concatenate(
                [
                    mx.where(active_2, 2.0 * inv_center * dot(bond_2, old_0), 0.0),
                    mx.where(active_2, 2.0 * inv_center * dot(bond_2, old_1), 0.0),
                    mx.where(
                        active_2,
                        2.0 * (inv_center + inv_outer_2) * dot(bond_2, old_2),
                        1.0,
                    ),
                ],
                axis=-1,
            )
            cross_12 = _cross_vectors_mx(row_1, row_2)
            determinant = dot(row_0, cross_12)
            valid = mx.abs(determinant) > 1.0e-20
            still_active = still_active & valid
            safe_determinant = mx.where(valid, determinant, 1.0)
            step = mx.where(
                still_active,
                (
                    error_0 * cross_12
                    + error_1 * _cross_vectors_mx(row_2, row_0)
                    + error_2 * _cross_vectors_mx(row_0, row_1)
                )
                / safe_determinant,
                0.0,
            )
            multiplier_0 = multiplier_0 + step[:, 0:1]
            multiplier_1 = multiplier_1 + step[:, 1:2]
            multiplier_2 = multiplier_2 + step[:, 2:3]
            delta_center = inv_center * (
                multiplier_0 * old_0 + multiplier_1 * old_1 + multiplier_2 * old_2
            )
            delta_0 = -inv_outer_0 * multiplier_0 * old_0
            delta_1 = -inv_outer_1 * multiplier_1 * old_1
            delta_2 = -inv_outer_2 * multiplier_2 * old_2

        return mx.stack([delta_center, delta_0, delta_1, delta_2], axis=1)

    def _reference_velocity_deltas(
        self,
        positions: mx.array,
        velocities: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        """Solve the coupled cluster velocity projection on CPU."""

        if self.cluster_count == 0:
            return mx.zeros((0, 4, 3), dtype=velocities.dtype)

        def dot(left: mx.array, right: mx.array) -> mx.array:
            return mx.sum(left * right, axis=-1, keepdims=True)

        active_0 = self._active_outer_mask[:, 0:1]
        active_1 = self._active_outer_mask[:, 1:2]
        active_2 = self._active_outer_mask[:, 2:3]
        center_pos = positions[self._center_atoms]
        units = []
        for slot, active_mask in enumerate((active_0, active_1, active_2)):
            vector = center_pos - positions[self._safe_outer_atoms[:, slot]]
            if cell is not None:
                vector = cell.minimum_image(vector)
            norm = mx.sqrt(mx.maximum(dot(vector, vector), 1.0e-20))
            units.append(mx.where(active_mask, vector / norm, 0.0))
        unit_0, unit_1, unit_2 = units

        inv_center = (1.0 / masses[self._center_atoms])[:, None]
        inv_outer_0 = mx.where(
            active_0,
            (1.0 / masses[self._safe_outer_atoms[:, 0]])[:, None],
            0.0,
        )
        inv_outer_1 = mx.where(
            active_1,
            (1.0 / masses[self._safe_outer_atoms[:, 1]])[:, None],
            0.0,
        )
        inv_outer_2 = mx.where(
            active_2,
            (1.0 / masses[self._safe_outer_atoms[:, 2]])[:, None],
            0.0,
        )
        coupling_01 = inv_center * dot(unit_0, unit_1)
        coupling_02 = inv_center * dot(unit_0, unit_2)
        coupling_12 = inv_center * dot(unit_1, unit_2)
        row_0 = mx.concatenate(
            [
                mx.where(active_0, inv_center + inv_outer_0, 1.0),
                mx.where(active_1, coupling_01, 0.0),
                mx.where(active_2, coupling_02, 0.0),
            ],
            axis=-1,
        )
        row_1 = mx.concatenate(
            [
                mx.where(active_1, coupling_01, 0.0),
                mx.where(active_1, inv_center + inv_outer_1, 1.0),
                mx.where(active_2, coupling_12, 0.0),
            ],
            axis=-1,
        )
        row_2 = mx.concatenate(
            [
                mx.where(active_2, coupling_02, 0.0),
                mx.where(active_2, coupling_12, 0.0),
                mx.where(active_2, inv_center + inv_outer_2, 1.0),
            ],
            axis=-1,
        )
        cross_12 = _cross_vectors_mx(row_1, row_2)
        cross_20 = _cross_vectors_mx(row_2, row_0)
        cross_01 = _cross_vectors_mx(row_0, row_1)
        determinant = dot(row_0, cross_12)
        valid = mx.abs(determinant) > 1.0e-20
        safe_determinant = mx.where(valid, determinant, 1.0)

        center_vel = velocities[self._center_atoms]
        outer_vel_0 = velocities[self._safe_outer_atoms[:, 0]]
        outer_vel_1 = velocities[self._safe_outer_atoms[:, 1]]
        outer_vel_2 = velocities[self._safe_outer_atoms[:, 2]]

        multipliers = mx.zeros((self.cluster_count, 3), dtype=velocities.dtype)
        delta_center = mx.zeros_like(center_vel)
        delta_0 = mx.zeros_like(center_vel)
        delta_1 = mx.zeros_like(center_vel)
        delta_2 = mx.zeros_like(center_vel)
        # Two passes refine the 3x3 Cramer solve to FP32 machine precision.
        for _ in range(2):
            rel_0 = mx.where(
                active_0,
                dot((center_vel + delta_center) - (outer_vel_0 + delta_0), unit_0),
                0.0,
            )
            rel_1 = mx.where(
                active_1,
                dot((center_vel + delta_center) - (outer_vel_1 + delta_1), unit_1),
                0.0,
            )
            rel_2 = mx.where(
                active_2,
                dot((center_vel + delta_center) - (outer_vel_2 + delta_2), unit_2),
                0.0,
            )
            step = mx.where(
                valid,
                (-rel_0 * cross_12 - rel_1 * cross_20 - rel_2 * cross_01)
                / safe_determinant,
                0.0,
            )
            multipliers = multipliers + step
            delta_center = inv_center * (
                multipliers[:, 0:1] * unit_0
                + multipliers[:, 1:2] * unit_1
                + multipliers[:, 2:3] * unit_2
            )
            delta_0 = -inv_outer_0 * multipliers[:, 0:1] * unit_0
            delta_1 = -inv_outer_1 * multipliers[:, 1:2] * unit_1
            delta_2 = -inv_outer_2 * multipliers[:, 2:3] * unit_2

        return mx.stack([delta_center, delta_0, delta_1, delta_2], axis=1)

    def _project_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Project one dynamics step without building an error graph."""

        predicted = as_mx_array(predicted_positions)
        displacement = self._position_step_displacement(
            reference_positions,
            predicted,
            masses,
            cell,
        )
        return predicted + displacement, None

    def apply_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Project one dynamics step with cluster-local impulse ownership."""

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

    def _position_step_displacement(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the SHAKE impulse displacement of one dynamics step."""

        reference = as_mx_array(reference_positions)
        predicted = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        if self.cluster_count == 0:
            return mx.zeros_like(predicted)
        if reference.shape != predicted.shape:
            msg = "reference_positions and predicted_positions must have matching shapes"
            raise ValueError(msg)
        if self._max_pair_index >= predicted.shape[0]:
            msg = "SHAKE cluster atom index outside positions"
            raise ValueError(msg)
        if masses.shape != (predicted.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        solve = (
            self._metal_position_deltas
            if self._metal_compatible(cell, reference, predicted, masses)
            else self._reference_position_deltas
        )
        deltas = solve(reference, predicted, masses, cell)
        return self._scatter_deltas(mx.zeros_like(predicted), deltas)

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
        solve = (
            self._metal_velocity_deltas
            if self._metal_compatible(cell, positions, velocities, masses)
            else self._reference_velocity_deltas
        )
        deltas = solve(positions, velocities, masses, cell)
        return self._scatter_deltas(velocities, deltas)


@dataclass(frozen=True)
class SettleWaterConstraints:
    """Rigid-water constraints for `(oxygen, hydrogen, hydrogen)` triplets."""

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
        if not np.isfinite(self.tolerance) or self.tolerance <= 0.0:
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

    def _metal_compatible(self, cell: Cell | None, *arrays: mx.array) -> bool:
        return bool(
            bool(arrays)
            and self._disjoint_waters
            and mx.metal.is_available()
            and "gpu" in str(mx.default_device()).lower()
            and (cell is None or cell.is_orthorhombic)
            and all(values.dtype == mx.float32 for values in arrays)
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
                [int(self.waters.shape[0]), int(periodic), _SETTLE_NEWTON_ITERATIONS],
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

    def _position_step_displacement(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the displacement that makes each water rigid after one drift.

        The constraint impulses act along the reference bonds, as RATTLE requires.
        Newton iterations solve for their three multipliers in each water. The
        displacement is a sum of small products, so its FP32 rounding is relative
        to its own size and not to the size of the coordinates.
        """

        reference = as_mx_array(reference_positions)
        predicted = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        if self.pairs.shape[0] == 0:
            return mx.zeros_like(predicted)
        if reference.shape != predicted.shape:
            msg = "reference_positions and predicted_positions must have matching shapes"
            raise ValueError(msg)
        if self._max_pair_index >= predicted.shape[0]:
            msg = "SETTLE water atom index outside positions"
            raise ValueError(msg)
        if masses.shape != (predicted.shape[0],):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        solve = (
            self._metal_position_deltas
            if self._metal_compatible(cell, reference, predicted, masses)
            else self._reference_position_deltas
        )
        deltas = solve(reference, predicted, masses, cell)
        return self._scatter_deltas(mx.zeros_like(predicted), deltas)

    def _reference_position_deltas(
        self,
        reference: mx.array,
        predicted: mx.array,
        masses: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        """Solve the constraint impulses with the same steps as the Metal kernel."""

        def bonds(positions: mx.array) -> tuple[mx.array, ...]:
            oxygen, first, second = (positions[self.waters[:, slot]] for slot in range(3))
            vectors = (oxygen - first, oxygen - second, first - second)
            if cell is None:
                return vectors
            return tuple(cell.minimum_image(vector) for vector in vectors)

        def dot(left: mx.array, right: mx.array) -> mx.array:
            return mx.sum(left * right, axis=-1, keepdims=True)

        old_a, old_b, old_h = bonds(reference)
        new_a, new_b, new_h = bonds(predicted)
        inverse_o, inverse_a, inverse_b = (
            1.0 / masses[self.waters[:, slot]][:, None] for slot in range(3)
        )
        target_oh = self.oh_distance * self.oh_distance
        target_hh = self.hh_distance * self.hh_distance
        multiplier_a = multiplier_b = multiplier_h = mx.zeros_like(inverse_o)
        delta_o = delta_a = delta_b = mx.zeros_like(old_a)
        for _ in range(_SETTLE_NEWTON_ITERATIONS):
            bond_a = new_a + (delta_o - delta_a)
            bond_b = new_b + (delta_o - delta_b)
            bond_h = new_h + (delta_a - delta_b)
            row_0 = 2.0 * mx.concatenate(
                [
                    (inverse_o + inverse_a) * dot(bond_a, old_a),
                    inverse_o * dot(bond_a, old_b),
                    -inverse_a * dot(bond_a, old_h),
                ],
                axis=-1,
            )
            row_1 = 2.0 * mx.concatenate(
                [
                    inverse_o * dot(bond_b, old_a),
                    (inverse_o + inverse_b) * dot(bond_b, old_b),
                    inverse_b * dot(bond_b, old_h),
                ],
                axis=-1,
            )
            row_2 = 2.0 * mx.concatenate(
                [
                    -inverse_a * dot(bond_h, old_a),
                    inverse_b * dot(bond_h, old_b),
                    (inverse_a + inverse_b) * dot(bond_h, old_h),
                ],
                axis=-1,
            )
            cross_12 = _cross_vectors_mx(row_1, row_2)
            determinant = dot(row_0, cross_12)
            safe_determinant = mx.where(mx.abs(determinant) > 1.0e-20, determinant, 1.0)
            step = (
                (target_oh - dot(bond_a, bond_a)) * cross_12
                + (target_oh - dot(bond_b, bond_b)) * _cross_vectors_mx(row_2, row_0)
                + (target_hh - dot(bond_h, bond_h)) * _cross_vectors_mx(row_0, row_1)
            ) / safe_determinant
            multiplier_a = multiplier_a + step[:, 0:1]
            multiplier_b = multiplier_b + step[:, 1:2]
            multiplier_h = multiplier_h + step[:, 2:3]
            delta_o = inverse_o * (multiplier_a * old_a + multiplier_b * old_b)
            delta_a = inverse_a * (multiplier_h * old_h - multiplier_a * old_a)
            delta_b = -inverse_b * (multiplier_b * old_b + multiplier_h * old_h)
        return mx.stack([delta_o, delta_a, delta_b], axis=1)

    def apply_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Apply the SETTLE dynamics projection from a constrained reference state."""

        predicted = as_mx_array(predicted_positions)
        constrained = predicted + self._position_step_displacement(
            reference_positions,
            predicted,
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

        if self._metal_compatible(cell, positions, constrained, masses):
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

    def _dense_position_displacement(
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
            mx.zeros_like(predicted_positions),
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

    def _position_step_displacement(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the summed displacement of all children for one dynamics step."""

        reference = as_mx_array(reference_positions)
        predicted = as_mx_array(predicted_positions)
        masses = as_mx_array(masses)
        dense = self._dense_position_displacement(reference, predicted, masses, cell)
        if dense is not None:
            return dense
        displacement = mx.zeros_like(predicted)
        if not self._requires_iteration:
            for constraint in self.constraints:
                displacement = displacement + _constraint_step_displacement(
                    constraint,
                    reference,
                    predicted,
                    masses,
                    cell,
                )
            return displacement
        for _ in range(8):
            for constraint in self.constraints:
                displacement = displacement + _constraint_step_displacement(
                    constraint,
                    reference,
                    predicted + displacement,
                    masses,
                    cell,
                )
        return displacement

    def apply_position_step(
        self,
        reference_positions,
        predicted_positions,
        masses,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Apply dynamics-aware child position constraints in sequence."""

        predicted = as_mx_array(predicted_positions)
        constrained = predicted + self._position_step_displacement(
            reference_positions,
            predicted,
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


def _distance_check(
    constraints: object,
    positions: mx.array,
    cell: Cell | None,
    error: mx.array | None = None,
) -> mx.array:
    """Check each stored bond against its own tolerance and FP32 resolution."""
    if isinstance(constraints, CompositeConstraints):
        checks = [_distance_check(c, positions, cell) for c in constraints.constraints]
        return mx.all(mx.stack(checks))
    tolerance = getattr(constraints, "tolerance", 1e-5)
    pairs = getattr(constraints, "_pair_constraints", constraints)
    if not isinstance(pairs, DistanceConstraints):
        # Third-party projectors need only expose their maximum error.
        if error is None:
            error = constraints.max_error(positions, cell)
        return mx.all(mx.isfinite(error) & (error <= tolerance))
    if not pairs.pairs.shape[0]:
        return mx.array(True)

    # Check even unsampled drifts on device. A scalar maximum cannot tell
    # which endpoints were rounded, especially on an unwrapped trajectory.
    left = positions[..., pairs.pairs[:, 0], :]
    right = positions[..., pairs.pairs[:, 1], :]
    delta = left - right
    image = delta if cell is None else cell.minimum_image(delta)
    length = mx.sqrt(mx.sum(image * image, axis=-1))
    residual = mx.abs(length - pairs.distances)
    valid = residual <= tolerance
    if positions.dtype == mx.float32:
        # Each rounded endpoint contributes at most one unit roundoff
        # times its coordinate magnitude. Include a periodic translation
        # only on bonds that actually use an image. The triangle inequality
        # bounds the resulting change in length by the norm of this vector.
        magnitude = mx.abs(left) + mx.abs(right)
        if cell is not None:
            magnitude = magnitude + mx.abs(delta - image)
        uncertainty = (2.0 ** -24) * mx.sqrt(mx.sum(magnitude * magnitude, axis=-1))
        # Never excuse a large distortion just because coordinates have
        # drifted far from the origin. Require 12 bits of bond resolution
        # before allowing for storage rounding (half the FP32 significand).
        resolved = uncertainty <= (2.0 ** -12) * pairs.distances
        valid = valid | (resolved & (residual <= tolerance + uncertainty))
    return mx.all(valid)


def _require_valid_distances(
    constraints: object | None,
    positions: mx.array,
    cell: Cell | None,
    *,
    label: str,
    error: mx.array | None = None,
) -> None:
    """Validate one synchronous boundary without reprojecting its coordinates."""
    if constraints is None or not constraints.pairs.shape[0]:
        return
    if error is not None:
        # Initialization and cell proposals already supply the maximum.
        # Only resolve individual bonds when this scalar is inconclusive.
        children = getattr(constraints, "constraints", (constraints,))
        minimum = min(getattr(c, "tolerance", 0.0) for c in children)
        measured = float(error)
        if not np.isfinite(measured):
            raise FloatingPointError(f"{label} has a nonfinite distance constraint error")
        if measured <= minimum:
            return
    if not bool(_distance_check(constraints, positions, cell, error)):
        if error is None:
            error = constraints.max_error(positions, cell)
        raise FloatingPointError(
            f"{label} failed the distance constraint tolerance "
            f"(maximum absolute error {float(error):.8g})"
        )


class _ConstraintMonitor:
    """Carry one failure flag across lazy steps, including unsampled drifts."""

    def __init__(self, constraints: object | None, cell: Cell | None):
        self.constraints = constraints
        self.cell = cell
        self.pending: mx.array | None = None

    def observe(self, positions: mx.array, error: mx.array | None) -> None:
        if self.constraints is None or not self.constraints.pairs.shape[0]:
            return
        ok = _distance_check(self.constraints, positions, self.cell, error)
        self.pending = ok if self.pending is None else self.pending & ok

    def values(self) -> tuple[mx.array, ...]:
        return () if self.pending is None else (self.pending,)

    def check(self, step: int) -> None:
        if self.pending is not None and not bool(self.pending):
            raise FloatingPointError(
                f"distance constraint tolerance failed at or before step {step}. "
                "Check coordinates and constraint iterations or reduce the time step"
            )
        self.pending = None


def _constraint_step_displacement(
    constraints: object,
    reference_positions: mx.array,
    predicted_positions: mx.array,
    masses: mx.array,
    cell: Cell | None = None,
) -> mx.array:
    """Return the displacement that restores the constraints after one drift.

    Integrators add this displacement to the positions and its value over the time
    step to the velocities. Subtracting two stored positions instead would turn the
    rounding of large coordinates into a velocity error that grows as the time step
    shrinks.
    """

    displacement_step = getattr(constraints, "_position_step_displacement", None)
    if displacement_step is not None:
        return displacement_step(reference_positions, predicted_positions, masses, cell)
    # Constraint objects from outside this module only return positions.
    position_step = getattr(constraints, "apply_position_step", None)
    if position_step is None:
        constrained, _ = constraints.apply_positions(predicted_positions, masses, cell)
    else:
        constrained, _ = position_step(reference_positions, predicted_positions, masses, cell)
    displacement = constrained - predicted_positions
    return displacement if cell is None else cell.minimum_image(displacement)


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
