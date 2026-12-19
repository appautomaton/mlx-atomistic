"""Prepared force-evaluation bindings for the molecular-dynamics hot loop."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from time import perf_counter
from types import NotImplementedType
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.forcefields import _prepare_fused_bonded_force_binding
from mlx_atomistic.interaction_engine import _DeviceFusedHalfSchedule32
from mlx_atomistic.neighbors import NeighborList, NeighborTiles
from mlx_atomistic.virtual_sites import VirtualSiteManager


class _ExclusiveRouteProfiler:
    """Collect opt-in, synchronized, non-overlapping runtime route timings."""

    def __init__(self) -> None:
        self._wall_started = perf_counter()
        self._routes: dict[str, dict[str, int | float]] = {}

    @staticmethod
    def start() -> float:
        """Return a route start timestamp."""

        return perf_counter()

    def finish(self, name: str, started: float, *values: Any) -> None:
        """Complete queued route work and record exclusive wall ownership."""

        arrays = tuple(_profile_arrays(values))
        completion_started = perf_counter()
        if arrays:
            mx.eval(*arrays)
        completion_seconds = perf_counter() - completion_started
        wall_seconds = perf_counter() - started
        route = self._routes.setdefault(
            name,
            {
                "count": 0,
                "wall_seconds": 0.0,
                "completion_seconds": 0.0,
            },
        )
        route["count"] = int(route["count"]) + 1
        route["wall_seconds"] = float(route["wall_seconds"]) + wall_seconds
        route["completion_seconds"] = float(route["completion_seconds"]) + completion_seconds

    def report(self) -> dict[str, Any]:
        """Return reconciled route totals for the instrumented execution."""

        instrumented_wall_seconds = perf_counter() - self._wall_started
        routes = {
            name: {
                **values,
                "graph_and_host_seconds": max(
                    0.0,
                    float(values["wall_seconds"]) - float(values["completion_seconds"]),
                ),
            }
            for name, values in sorted(self._routes.items())
        }
        accounted_seconds = sum(float(values["wall_seconds"]) for values in routes.values())
        residual_seconds = instrumented_wall_seconds - accounted_seconds
        tolerance_seconds = max(1.0e-9, instrumented_wall_seconds * 1.0e-9)
        reconciled = residual_seconds >= -tolerance_seconds
        if residual_seconds < 0.0 and reconciled:
            residual_seconds = 0.0
        return {
            "mode": "synchronized_exclusive_routes",
            "instrumented_wall_seconds": instrumented_wall_seconds,
            "accounted_route_seconds": accounted_seconds,
            "residual_seconds": residual_seconds,
            "reconciliation_error_seconds": (
                instrumented_wall_seconds - accounted_seconds - residual_seconds
            ),
            "reconciled": reconciled,
            "routes": routes,
        }


def _profile_arrays(values: tuple[Any, ...]):
    for value in values:
        if isinstance(value, mx.array):
            yield value
        elif isinstance(value, dict):
            yield from _profile_arrays(tuple(value.values()))
        elif isinstance(value, tuple | list):
            yield from _profile_arrays(tuple(value))


def _term_is_neighbor_independent(term: object) -> bool:
    uses_neighbor_list = getattr(term, "uses_neighbor_list", None)
    if uses_neighbor_list is False:
        return True
    if uses_neighbor_list is True:
        return False
    return getattr(term, "_neighbor_tile_diagnostic_policy", None) == "ignore"


def _binding_supports_split(term: object, binding: object | NotImplementedType) -> bool:
    if binding is NotImplemented:
        return False
    if not callable(getattr(term, "_neighbor_dependent_forces_from_binding", None)):
        return False
    if not callable(getattr(term, "_neighbor_independent_forces_from_binding", None)):
        return False
    return not (
        getattr(binding, "pair_force_ready", True) is False
        and getattr(binding, "tile_decline_reason", None) is not None
    )


def _accumulate_force_array(
    total_forces: mx.array | None,
    force_array: mx.array,
    *,
    route_profiler: _ExclusiveRouteProfiler | None = None,
) -> mx.array:
    if total_forces is None:
        return force_array
    aggregation_started = None if route_profiler is None else route_profiler.start()
    combined = total_forces + force_array
    if aggregation_started is not None:
        route_profiler.finish(
            "force_term_aggregation",
            aggregation_started,
            combined,
        )
    return combined


@dataclass(frozen=True)
class _BoundForcePipeline:
    """Force terms bound to one exact neighbor-list generation."""

    force_terms: tuple[object, ...]
    term_bindings: tuple[object | NotImplementedType, ...]
    interactions: object | None
    cell: Cell | None
    virtual_sites: VirtualSiteManager | None
    fused_bonded_binding: object | None = None
    fused_sparse_correction_term_index: int | None = None
    fused_sparse_correction_binding: object | None = None
    route_profiler: _ExclusiveRouteProfiler | None = None

    @cached_property
    def _split_signature(self) -> tuple[object, ...]:
        """Classify the fixed terms once for this neighbor-list generation."""

        fused_indices = (
            frozenset()
            if self.fused_bonded_binding is None
            else self.fused_bonded_binding.term_indices
        )
        independent_indices: list[int] = []
        split_indices: list[int] = []
        dependent_indices: list[int] = []
        for term_index, (term, binding) in enumerate(
            zip(self.force_terms, self.term_bindings, strict=True)
        ):
            if term_index in fused_indices:
                continue
            if _binding_supports_split(term, binding):
                split_indices.append(term_index)
            elif _term_is_neighbor_independent(term):
                independent_indices.append(term_index)
            else:
                dependent_indices.append(term_index)
        return (
            self.fused_bonded_binding is not None,
            self.fused_sparse_correction_term_index,
            tuple(independent_indices),
            tuple(split_indices),
            tuple(dependent_indices),
        )

    @property
    def has_neighbor_independent_forces(self) -> bool:
        """Whether this pipeline contains any neighbor-independent force work."""

        has_fused, _, independent_indices, split_indices, _ = self._split_signature
        return bool(has_fused or independent_indices or split_indices)

    @property
    def has_neighbor_dependent_forces(self) -> bool:
        """Whether this pipeline contains any neighbor-dependent force work."""

        _, _, _, split_indices, dependent_indices = self._split_signature
        return bool(split_indices or dependent_indices)

    @property
    def has_split_forces(self) -> bool:
        """Whether this pipeline separates independent and dependent force work."""

        return self.has_neighbor_independent_forces and self.has_neighbor_dependent_forces

    def _evaluate_unsplit_term(
        self,
        term_index: int,
        term: object,
        binding: object | NotImplementedType,
        eval_positions: mx.array,
    ) -> mx.array:
        fused_sparse_owner = term_index == self.fused_sparse_correction_term_index
        bound_method = getattr(
            term,
            (
                "_forces_from_binding_without_sparse_corrections"
                if fused_sparse_owner
                else "_forces_from_binding"
            ),
            None,
        )
        profiled_bound_method = getattr(
            term,
            (
                "_profile_forces_from_binding_without_sparse_corrections"
                if fused_sparse_owner
                else "_profile_forces_from_binding"
            ),
            None,
        )
        route_started = None
        if (
            self.route_profiler is not None
            and binding is not NotImplemented
            and callable(profiled_bound_method)
        ):
            forces = profiled_bound_method(
                eval_positions,
                binding,
                self.route_profiler,
            )
        else:
            if self.route_profiler is not None:
                route_started = self.route_profiler.start()
            forces = (
                bound_method(eval_positions, binding)
                if binding is not NotImplemented and callable(bound_method)
                else NotImplemented
            )
        if forces is NotImplemented:
            runtime_method = getattr(term, "_runtime_forces", None)
            forces = (
                runtime_method(
                    eval_positions,
                    cell=self.cell,
                    pairs=self.interactions,
                )
                if callable(runtime_method)
                else NotImplemented
            )
        if forces is NotImplemented:
            _, forces = term.energy_forces(
                eval_positions,
                self.cell,
                pairs=self.interactions,
            )
        if route_started is not None:
            self.route_profiler.finish(
                str(getattr(term, "_force_profile_route", "other_force_terms")),
                route_started,
                forces,
            )
        return as_mx_array(forces)

    def _independent_eval_forces(self, eval_positions: mx.array) -> mx.array | None:
        total_forces: mx.array | None = None
        fused_term_indices: frozenset[int] = frozenset()
        if self.fused_bonded_binding is not None:
            fused_term_indices = self.fused_bonded_binding.term_indices
            fused_started = None if self.route_profiler is None else self.route_profiler.start()
            fused_forces = self.fused_bonded_binding.forces(
                eval_positions,
                self.fused_sparse_correction_binding,
            )
            if fused_started is not None:
                self.route_profiler.finish(
                    "bonded_fused",
                    fused_started,
                    fused_forces,
                )
            total_forces = as_mx_array(fused_forces)
        for term_index, (term, binding) in enumerate(
            zip(self.force_terms, self.term_bindings, strict=True)
        ):
            if term_index in fused_term_indices:
                continue
            if _binding_supports_split(term, binding):
                include_sparse = term_index != self.fused_sparse_correction_term_index
                if (
                    total_forces is not None
                    and self.route_profiler is None
                    and getattr(term, "_supports_base_forces_epilogue", False)
                ):
                    forces = term._neighbor_independent_forces_from_binding(
                        eval_positions,
                        binding,
                        include_sparse_corrections=include_sparse,
                        base_forces=total_forces,
                    )
                    if forces is NotImplemented:
                        msg = (
                            "split-bound force term unexpectedly declined "
                            "independent evaluation"
                        )
                        raise RuntimeError(msg)
                    total_forces = as_mx_array(forces)
                else:
                    forces = term._neighbor_independent_forces_from_binding(
                        eval_positions,
                        binding,
                        include_sparse_corrections=include_sparse,
                    )
                    if forces is NotImplemented:
                        msg = (
                            "split-bound force term unexpectedly declined "
                            "independent evaluation"
                        )
                        raise RuntimeError(msg)
                    total_forces = _accumulate_force_array(
                        total_forces,
                        as_mx_array(forces),
                        route_profiler=self.route_profiler,
                    )
            elif _term_is_neighbor_independent(term):
                force_array = self._evaluate_unsplit_term(
                    term_index,
                    term,
                    binding,
                    eval_positions,
                )
                total_forces = _accumulate_force_array(
                    total_forces,
                    force_array,
                    route_profiler=self.route_profiler,
                )
        return total_forces

    def _dependent_eval_forces(self, eval_positions: mx.array) -> mx.array | None:
        total_forces: mx.array | None = None
        fused_term_indices: frozenset[int] = (
            frozenset()
            if self.fused_bonded_binding is None
            else self.fused_bonded_binding.term_indices
        )
        for term_index, (term, binding) in enumerate(
            zip(self.force_terms, self.term_bindings, strict=True)
        ):
            if term_index in fused_term_indices:
                continue
            if _binding_supports_split(term, binding):
                forces = term._neighbor_dependent_forces_from_binding(
                    eval_positions,
                    binding,
                )
                if forces is NotImplemented:
                    msg = "split-bound force term unexpectedly declined dependent evaluation"
                    raise RuntimeError(msg)
                total_forces = _accumulate_force_array(
                    total_forces,
                    as_mx_array(forces),
                    route_profiler=self.route_profiler,
                )
            elif not _term_is_neighbor_independent(term):
                force_array = self._evaluate_unsplit_term(
                    term_index,
                    term,
                    binding,
                    eval_positions,
                )
                total_forces = _accumulate_force_array(
                    total_forces,
                    force_array,
                    route_profiler=self.route_profiler,
                )
        return total_forces

    def _finalize_forces(
        self,
        total_forces: mx.array | None,
        real_positions: mx.array,
        eval_positions: mx.array,
    ) -> mx.array:
        if total_forces is None:
            return mx.zeros_like(real_positions)
        redistribution_started = (
            None
            if self.route_profiler is None
            or self.virtual_sites is None
            or self.virtual_sites.n_virtual_sites == 0
            else self.route_profiler.start()
        )
        redistributed = _redistribute_forces(
            total_forces,
            eval_positions,
            self.virtual_sites,
            cell=self.cell,
        )
        if redistribution_started is not None:
            self.route_profiler.finish(
                "virtual_site_force_redistribution",
                redistribution_started,
                redistributed,
            )
        return redistributed

    def neighbor_independent_forces(
        self,
        positions: mx.array,
        *,
        evaluation_positions: mx.array | None = None,
    ) -> mx.array:
        """Evaluate only the neighbor-list-independent force contributions.

        Args:
            positions: Real-atom coordinates.
            evaluation_positions: Already validated coordinates including any
                virtual sites. ``None`` derives them from ``positions``.

        Returns:
            Neighbor-independent forces on the real atoms.
        """

        if not self.force_terms:
            msg = "force_terms must not be empty"
            raise ValueError(msg)
        real_positions = as_mx_array(positions)
        eval_positions = (
            _evaluation_positions(real_positions, self.virtual_sites, cell=self.cell)
            if evaluation_positions is None
            else as_mx_array(evaluation_positions)
        )
        total_forces = self._independent_eval_forces(eval_positions)
        return self._finalize_forces(total_forces, real_positions, eval_positions)

    def neighbor_dependent_forces(
        self,
        positions: mx.array,
        *,
        evaluation_positions: mx.array | None = None,
    ) -> mx.array:
        """Evaluate only the neighbor-list-dependent force contributions.

        Args:
            positions: Real-atom coordinates.
            evaluation_positions: Already validated coordinates including any
                virtual sites. ``None`` derives them from ``positions``.

        Returns:
            Neighbor-dependent forces on the real atoms.
        """

        if not self.force_terms:
            msg = "force_terms must not be empty"
            raise ValueError(msg)
        real_positions = as_mx_array(positions)
        eval_positions = (
            _evaluation_positions(real_positions, self.virtual_sites, cell=self.cell)
            if evaluation_positions is None
            else as_mx_array(evaluation_positions)
        )
        total_forces = self._dependent_eval_forces(eval_positions)
        return self._finalize_forces(total_forces, real_positions, eval_positions)

    def split_forces(
        self,
        positions: mx.array,
        *,
        evaluation_positions: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Evaluate independent and dependent force contributions as two tensors.

        Args:
            positions: Real-atom coordinates.
            evaluation_positions: Already validated coordinates including any
                virtual sites. ``None`` derives them from ``positions``.

        Returns:
            A tuple ``(independent_forces, dependent_forces)`` on the real atoms.
        """

        if not self.force_terms:
            msg = "force_terms must not be empty"
            raise ValueError(msg)
        real_positions = as_mx_array(positions)
        eval_positions = (
            _evaluation_positions(real_positions, self.virtual_sites, cell=self.cell)
            if evaluation_positions is None
            else as_mx_array(evaluation_positions)
        )
        independent = self._finalize_forces(
            self._independent_eval_forces(eval_positions),
            real_positions,
            eval_positions,
        )
        dependent = self._finalize_forces(
            self._dependent_eval_forces(eval_positions),
            real_positions,
            eval_positions,
        )
        return independent, dependent

    def forces(
        self,
        positions: mx.array,
        *,
        evaluation_positions: mx.array | None = None,
    ) -> mx.array:
        """Evaluate forces without repeating setup or neighbor admission.

        Args:
            positions: Real-atom coordinates.
            evaluation_positions: Already validated coordinates including any
                virtual sites. ``None`` derives them from ``positions``.

        Returns:
            Forces on the real atoms.
        """

        real_positions = as_mx_array(positions)
        eval_positions = (
            _evaluation_positions(real_positions, self.virtual_sites, cell=self.cell)
            if evaluation_positions is None
            else as_mx_array(evaluation_positions)
        )
        total_forces: mx.array | None = None
        fused_term_indices: frozenset[int] = frozenset()
        if self.fused_bonded_binding is not None:
            fused_term_indices = self.fused_bonded_binding.term_indices
            fused_started = None if self.route_profiler is None else self.route_profiler.start()
            fused_forces = self.fused_bonded_binding.forces(
                eval_positions,
                self.fused_sparse_correction_binding,
            )
            if fused_started is not None:
                self.route_profiler.finish(
                    "bonded_fused",
                    fused_started,
                    fused_forces,
                )
            total_forces = fused_forces
        for term_index, (term, binding) in enumerate(
            zip(
                self.force_terms,
                self.term_bindings,
                strict=True,
            )
        ):
            if term_index in fused_term_indices:
                continue
            force_array = self._evaluate_unsplit_term(
                term_index,
                term,
                binding,
                eval_positions,
            )
            total_forces = _accumulate_force_array(
                total_forces,
                force_array,
                route_profiler=self.route_profiler,
            )
        if not self.force_terms:
            msg = "force_terms must not be empty"
            raise ValueError(msg)
        if total_forces is None:
            msg = "force pipeline did not produce forces"
            raise RuntimeError(msg)
        return self._finalize_forces(total_forces, real_positions, eval_positions)


class _PreparedForcePipeline:
    """Own setup-validated force terms and cache their neighbor binding."""

    def __init__(
        self,
        force_terms: tuple[object, ...],
        *,
        cell: Cell | None,
        virtual_sites: VirtualSiteManager | None,
        route_profiler: _ExclusiveRouteProfiler | None,
    ) -> None:
        if not force_terms:
            msg = "force_terms must not be empty"
            raise ValueError(msg)
        self.force_terms = force_terms
        self.cell = cell
        self.virtual_sites = virtual_sites
        self.route_profiler = route_profiler
        self.fused_bonded_binding = _prepare_fused_bonded_force_binding(
            force_terms,
            cell,
        )
        self._cached_neighbor_list: NeighborList | None = None
        self._cached_binding: _BoundForcePipeline | None = None
        self._cached_context_identity: tuple[object, ...] | None = None

    @classmethod
    def prepare(
        cls,
        force_terms: tuple[object, ...],
        *,
        cell: Cell | None,
        virtual_sites: VirtualSiteManager | None = None,
        route_profiler: _ExclusiveRouteProfiler | None = None,
    ) -> _PreparedForcePipeline:
        """Create a fixed-cell force pipeline.

        Args:
            force_terms: Immutable force terms for this run segment.
            cell: Current periodic cell, or ``None`` for nonperiodic work.
            virtual_sites: Optional virtual-site mapping.
            route_profiler: Optional synchronized benchmark-only route profiler.

        Returns:
            A pipeline ready to bind a neighbor-list generation.
        """

        return cls(
            tuple(force_terms),
            cell=cell,
            virtual_sites=virtual_sites,
            route_profiler=route_profiler,
        )

    def bind(self, neighbor_list: NeighborList | None) -> _BoundForcePipeline:
        """Bind the current neighbor representation once.

        Args:
            neighbor_list: Current neighbor list, or ``None`` for dense work.

        Returns:
            A force evaluator bound to the exact list object.
        """

        structured = (
            None if neighbor_list is None else neighbor_list.force_candidates(prefer_tiles=True)
        )
        tiles = structured if isinstance(structured, NeighborTiles) else None
        interaction32 = (
            structured if isinstance(structured, _DeviceFusedHalfSchedule32) else None
        )
        tile_policies = tuple(
            getattr(term, "_neighbor_tile_diagnostic_policy", None) for term in self.force_terms
        )
        structured_owned = bool(
            (tiles is not None or interaction32 is not None)
            and "consume" in tile_policies
            and all(policy in {"consume", "ignore"} for policy in tile_policies)
        )
        interactions = (
            None if neighbor_list is None or structured_owned else neighbor_list.diagnostic_pairs
        )

        def prepare_bindings(
            pair_interactions: object | None,
        ) -> list[object | NotImplementedType]:
            bindings: list[object | NotImplementedType] = []
            for term in self.force_terms:
                prepare = getattr(term, "_prepare_force_binding", None)
                prepare_tiles = getattr(term, "_prepare_tile_force_binding", None)
                prepare_interaction32 = getattr(
                    term,
                    "_prepare_interaction32_force_binding",
                    None,
                )
                if (
                    interaction32 is not None
                    and pair_interactions is None
                    and callable(prepare_interaction32)
                ):
                    binding = prepare_interaction32(
                        self.cell,
                        pair_interactions,
                        interaction32,
                    )
                elif tiles is not None and callable(prepare_tiles):
                    binding = prepare_tiles(self.cell, pair_interactions, tiles)
                else:
                    binding = (
                        prepare(self.cell, pair_interactions)
                        if callable(prepare)
                        else NotImplemented
                    )
                bindings.append(binding)
            return bindings

        def binding_identity(pair_interactions: object | None) -> tuple[object, ...]:
            term_context = []
            for term in self.force_terms:
                identify = getattr(term, "_force_binding_context_identity", None)
                term_context.append(
                    identify(self.cell, pair_interactions, tiles)
                    if callable(identify)
                    else id(term)
                )
            return (
                None
                if self.cell is None
                else np.asarray(self.cell.matrix, dtype=np.float32).tobytes(),
                str(mx.default_device()),
                None if pair_interactions is None else id(pair_interactions),
                None if pair_interactions is None else str(pair_interactions.dtype),
                None if tiles is None else id(tiles),
                None if tiles is None else tiles.generation,
                None if interaction32 is None else id(interaction32),
                (
                    None
                    if interaction32 is None or interaction32.generation is None
                    else interaction32.generation.value
                ),
                tuple(term_context),
            )

        context_identity = binding_identity(interactions)
        if (
            neighbor_list is self._cached_neighbor_list
            and self._cached_binding is not None
            and context_identity == self._cached_context_identity
        ):
            return self._cached_binding
        term_bindings = prepare_bindings(interactions)
        if structured_owned and any(
            getattr(term, "cutoff", None) is not None and binding is NotImplemented
            for term, binding in zip(self.force_terms, term_bindings, strict=True)
        ):
            interactions = None if neighbor_list is None else neighbor_list.diagnostic_pairs
            context_identity = binding_identity(interactions)
            if (
                neighbor_list is self._cached_neighbor_list
                and self._cached_binding is not None
                and context_identity == self._cached_context_identity
            ):
                return self._cached_binding
            term_bindings = prepare_bindings(interactions)
        fused_sparse_correction_term_index = None
        fused_sparse_correction_binding = None
        if self.fused_bonded_binding is not None:
            for term_index, (term, binding) in enumerate(
                zip(self.force_terms, term_bindings, strict=True)
            ):
                prepare_fused_corrections = getattr(
                    term,
                    "_fused_sparse_pme_correction_binding",
                    None,
                )
                if binding is NotImplemented or not callable(prepare_fused_corrections):
                    continue
                correction_binding = prepare_fused_corrections(binding)
                if correction_binding is not None:
                    fused_sparse_correction_term_index = term_index
                    fused_sparse_correction_binding = correction_binding
                    break
        bound = _BoundForcePipeline(
            force_terms=self.force_terms,
            term_bindings=tuple(term_bindings),
            interactions=interactions,
            cell=self.cell,
            virtual_sites=self.virtual_sites,
            fused_bonded_binding=self.fused_bonded_binding,
            fused_sparse_correction_term_index=fused_sparse_correction_term_index,
            fused_sparse_correction_binding=fused_sparse_correction_binding,
            route_profiler=self.route_profiler,
        )
        self._cached_neighbor_list = neighbor_list
        self._cached_binding = bound
        self._cached_context_identity = context_identity
        return bound

    def forces_with_neighbors(
        self,
        positions: mx.array,
        neighbor_list: NeighborList | None,
        *,
        evaluation_positions: mx.array | None = None,
    ) -> mx.array:
        """Bind a neighbor list if needed and evaluate total forces.

        Args:
            positions: Real-atom coordinates.
            neighbor_list: Active neighbor list, or ``None`` for dense evaluation.
            evaluation_positions: Optional pre-extended coordinates including
                virtual sites. Defaults to ``None``.

        Returns:
            Total forces on the real atoms.
        """

        return self.bind(neighbor_list).forces(
            positions,
            evaluation_positions=evaluation_positions,
        )


def _evaluation_positions(
    positions: mx.array,
    virtual_sites: VirtualSiteManager | None,
    cell: Cell | None = None,
) -> mx.array:
    if virtual_sites is None or virtual_sites.n_virtual_sites == 0:
        return positions
    if positions.shape[0] != virtual_sites.n_real_atoms:
        msg = "positions must contain real atoms only when virtual sites are configured"
        raise ValueError(msg)
    return virtual_sites.extend_positions(positions, cell=cell)


def _redistribute_forces(
    forces: mx.array,
    positions: mx.array,
    virtual_sites: VirtualSiteManager | None,
    cell: Cell | None = None,
) -> mx.array:
    if virtual_sites is None or virtual_sites.n_virtual_sites == 0:
        return forces
    return virtual_sites.redistribute_forces(forces, positions, cell=cell)
