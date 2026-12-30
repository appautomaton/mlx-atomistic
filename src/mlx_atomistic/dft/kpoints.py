"""k-point meshes and band-structure diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import permutations, product
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.dft._memory import _dense_hamiltonian_bytes
from mlx_atomistic.dft.nonlocal_pseudopotential import NonlocalPseudopotentialOperator
from mlx_atomistic.dft.operators import DenseHamiltonianReference, KohnShamOperator
from mlx_atomistic.dft.scf import SCFResult
from mlx_atomistic.dft.system import DFTSystem
from mlx_atomistic.dft.xc import ExchangeCorrelationFunctional

_TIME_REVERSAL_COORDINATE_ATOL = 1e-10
_TIME_REVERSAL_WEIGHT_RTOL = 1e-12
_TIME_REVERSAL_WEIGHT_ATOL = 1e-15


def _reciprocal_shift_if_close(
    values: Sequence[float],
    *,
    atol: float = _TIME_REVERSAL_COORDINATE_ATOL,
) -> tuple[int, int, int] | None:
    shifts = tuple(int(round(float(value))) for value in values)
    if all(abs(float(value) - shift) <= atol for value, shift in zip(values, shifts, strict=True)):
        return shifts
    return None


def _time_reversal_shift(
    first: Sequence[float],
    second: Sequence[float],
) -> tuple[int, int, int] | None:
    return _reciprocal_shift_if_close(
        tuple(float(left) + float(right) for left, right in zip(first, second, strict=True))
    )


@dataclass(frozen=True, eq=False)
class TimeReversalOwnershipEntry:
    """Ownership metadata for one explicit reduced-coordinate k-point.

    The time-reversal permutation maps each active compact coefficient index at
    this explicit point to its signed-``G`` index at ``partner_index``. It is
    populated only after active-basis admission succeeds.

    Args:
        explicit_index: Original index in the caller's k-point mesh.
        reduced_kpoint: Original reduced-coordinate point.
        original_weight: Original normalized integration weight.
        owner_index: Explicit point whose compact eigenstate is retained.
        partner_index: Time-reversed explicit point, or ``None`` when absent.
        role: ``"owner"``, ``"partner"``, or ``"independent"``.
        aggregated_weight: Integration weight consumed by the owner lane.
        reciprocal_shift: Integer vector satisfying
            ``k + k_partner = reciprocal_shift``.
        _time_reversal_permutation: Private source-to-partner compact-index
            permutation snapshot, or ``None`` when reuse is not admitted.
        fallback_reason: Stable independent-lane reason, or ``None``.
    """

    explicit_index: int
    reduced_kpoint: tuple[float, float, float]
    original_weight: float
    owner_index: int
    partner_index: int | None
    role: str
    aggregated_weight: float
    reciprocal_shift: tuple[int, int, int] | None
    _time_reversal_permutation: np.ndarray | None = None
    fallback_reason: str | None = None

    @property
    def time_reversal_permutation(self) -> np.ndarray | None:
        """Return a caller-owned copy of the signed-``G`` permutation."""

        if self._time_reversal_permutation is None:
            return None
        return np.array(self._time_reversal_permutation, copy=True)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe ownership record.

        Returns:
            Explicit point, weight, owner, partner, role, permutation, and
            fallback diagnostics.
        """

        return {
            "explicit_index": self.explicit_index,
            "reduced_kpoint": list(self.reduced_kpoint),
            "original_weight": self.original_weight,
            "owner_index": self.owner_index,
            "partner_index": self.partner_index,
            "role": self.role,
            "aggregated_weight": self.aggregated_weight,
            "reciprocal_shift": (
                None if self.reciprocal_shift is None else list(self.reciprocal_shift)
            ),
            "time_reversal_permutation": (
                None
                if self._time_reversal_permutation is None
                else self._time_reversal_permutation.tolist()
            ),
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True, eq=False)
class TimeReversalOwnership:
    """Deterministic owner/partner topology for an explicit k-point mesh.

    Args:
        entries: One ownership entry per explicit mesh point, in original order.
        active_bases_admitted: Whether exact active-basis permutations have been
            checked and attached.
    """

    entries: tuple[TimeReversalOwnershipEntry, ...]
    active_bases_admitted: bool = False

    @property
    def owned_indices(self) -> tuple[int, ...]:
        """Return explicit indices whose compact states are retained."""

        return tuple(
            entry.explicit_index
            for entry in self.entries
            if entry.owner_index == entry.explicit_index
        )

    @property
    def representative_indices(self) -> tuple[int, ...]:
        """Return admitted time-reversal representative indices."""

        return tuple(entry.explicit_index for entry in self.entries if entry.role == "owner")

    @property
    def partner_indices(self) -> tuple[int, ...]:
        """Return explicit indices published from owner time-reversal views."""

        return tuple(entry.explicit_index for entry in self.entries if entry.role == "partner")

    @property
    def fallback_reasons(self) -> dict[int, str]:
        """Return independent-lane fallback reasons keyed by explicit index."""

        return {
            entry.explicit_index: entry.fallback_reason
            for entry in self.entries
            if entry.fallback_reason is not None
        }

    def entry_for(self, explicit_index: int) -> TimeReversalOwnershipEntry:
        """Return ownership metadata for one explicit index.

        Args:
            explicit_index: Original mesh index.

        Returns:
            Matching ownership entry.

        Raises:
            IndexError: If the index is outside the explicit mesh.
        """

        if explicit_index < 0 or explicit_index >= len(self.entries):
            raise IndexError(explicit_index)
        return self.entries[explicit_index]

    def to_dict(self) -> dict[str, object]:
        """Return JSON-safe topology metadata.

        Returns:
            Admission state, counts, and ordered ownership entries.
        """

        return {
            "active_bases_admitted": self.active_bases_admitted,
            "explicit_count": len(self.entries),
            "owned_count": len(self.owned_indices),
            "representative_count": len(self.representative_indices),
            "entries": [entry.to_dict() for entry in self.entries],
        }


def _independent_pair(
    ownership: TimeReversalOwnership,
    explicit_index: int,
    reason: str,
) -> TimeReversalOwnership:
    entry = ownership.entry_for(explicit_index)
    affected = {explicit_index}
    if entry.partner_index is not None:
        affected.add(entry.partner_index)
    updated = list(ownership.entries)
    for index in sorted(affected):
        current = updated[index]
        updated[index] = replace(
            current,
            owner_index=index,
            role="independent",
            aggregated_weight=current.original_weight,
            _time_reversal_permutation=None,
            fallback_reason=reason,
        )
    return TimeReversalOwnership(
        tuple(updated),
        active_bases_admitted=ownership.active_bases_admitted,
    )


def _validated_reduced_mesh(
    points: Sequence[KPoint],
) -> tuple[list[tuple[float, float, float]], list[float]]:
    vectors: list[tuple[float, float, float]] = []
    weights: list[float] = []
    for index, point in enumerate(points):
        vector = tuple(float(value) for value in point.vector)
        weight = float(point.weight)
        if point.coordinate_system != "reduced":
            msg = "time-reversal ownership requires reduced-coordinate k-points"
            raise ValueError(msg)
        if not np.isfinite(np.asarray(vector, dtype=np.float64)).all():
            msg = f"k-point {index} has non-finite reduced coordinates"
            raise ValueError(msg)
        if not np.isfinite(weight) or weight <= 0.0:
            msg = f"k-point {index} has a non-finite or non-positive weight"
            raise ValueError(msg)
        vectors.append(vector)
        weights.append(weight)
    return vectors, weights


def _reject_duplicate_reduced_points(
    vectors: Sequence[tuple[float, float, float]],
) -> None:
    count = len(vectors)
    if count < 2:
        return
    coords = np.asarray(vectors, dtype=np.float64)
    differences = coords[:, None, :] - coords[None, :, :]
    wrapped = np.abs(differences - np.rint(differences))
    duplicates = np.all(wrapped <= _TIME_REVERSAL_COORDINATE_ATOL, axis=-1)
    rows, cols = np.nonzero(np.triu(duplicates, k=1))
    if rows.size:
        first = int(rows[0])
        second = int(cols[0])
        msg = (
            "ambiguous duplicate k-points modulo the reciprocal lattice: "
            f"{first} and {second}"
        )
        raise ValueError(msg)


def _time_reversal_candidates(
    vectors: Sequence[tuple[float, float, float]],
) -> list[list[tuple[int, tuple[int, int, int]]]]:
    count = len(vectors)
    if count == 0:
        return []
    coords = np.asarray(vectors, dtype=np.float64)
    totals = coords[:, None, :] + coords[None, :, :]
    shifts = np.rint(totals)
    matches = np.all(
        np.abs(totals - shifts) <= _TIME_REVERSAL_COORDINATE_ATOL,
        axis=-1,
    )
    shifts_int = shifts.astype(np.int64)
    partner_candidates: list[list[tuple[int, tuple[int, int, int]]]] = []
    for index in range(count):
        matched_indices = np.flatnonzero(matches[index])
        if matched_indices.size > 1:
            msg = f"k-point {index} has multiple time-reversal partners"
            raise ValueError(msg)
        if matched_indices.size == 1:
            candidate_index = int(matched_indices[0])
            shift = (
                int(shifts_int[index, candidate_index, 0]),
                int(shifts_int[index, candidate_index, 1]),
                int(shifts_int[index, candidate_index, 2]),
            )
            partner_candidates.append([(candidate_index, shift)])
        else:
            partner_candidates.append([])
    return partner_candidates


def _validate_partner_map(
    partner_candidates: Sequence[Sequence[tuple[int, tuple[int, int, int]]]],
) -> None:
    for index, candidates in enumerate(partner_candidates):
        if not candidates:
            continue
        partner_index, _ = candidates[0]
        reverse = partner_candidates[partner_index]
        if len(reverse) != 1 or reverse[0][0] != index:
            msg = f"k-point {index} is multiply claimed by the partner map"
            raise ValueError(msg)


def _independent_ownership_entry(
    index: int,
    *,
    vectors: Sequence[tuple[float, float, float]],
    weights: Sequence[float],
    partner_index: int | None,
    shift: tuple[int, int, int] | None,
    reason: str,
) -> TimeReversalOwnershipEntry:
    return TimeReversalOwnershipEntry(
        explicit_index=index,
        reduced_kpoint=vectors[index],
        original_weight=weights[index],
        owner_index=index,
        partner_index=partner_index,
        role="independent",
        aggregated_weight=weights[index],
        reciprocal_shift=shift,
        fallback_reason=reason,
    )


def _self_inverse_ownership_entry(
    index: int,
    shift: tuple[int, int, int],
    *,
    vectors: Sequence[tuple[float, float, float]],
    weights: Sequence[float],
) -> TimeReversalOwnershipEntry:
    return TimeReversalOwnershipEntry(
        explicit_index=index,
        reduced_kpoint=vectors[index],
        original_weight=weights[index],
        owner_index=index,
        partner_index=index,
        role="owner",
        aggregated_weight=weights[index],
        reciprocal_shift=shift,
    )


def _assign_paired_ownership_entries(
    entries: list[TimeReversalOwnershipEntry | None],
    index: int,
    partner_index: int,
    shift: tuple[int, int, int],
    *,
    vectors: Sequence[tuple[float, float, float]],
    weights: Sequence[float],
) -> None:
    if not np.isclose(
        weights[index],
        weights[partner_index],
        rtol=_TIME_REVERSAL_WEIGHT_RTOL,
        atol=_TIME_REVERSAL_WEIGHT_ATOL,
    ):
        for affected, counterpart in ((index, partner_index), (partner_index, index)):
            entries[affected] = _independent_ownership_entry(
                affected,
                vectors=vectors,
                weights=weights,
                partner_index=counterpart,
                shift=shift,
                reason="unequal_time_reversal_weight",
            )
        return
    owner_index = min(index, partner_index)
    aggregated_weight = weights[index] + weights[partner_index]
    for affected, counterpart in ((index, partner_index), (partner_index, index)):
        entries[affected] = TimeReversalOwnershipEntry(
            explicit_index=affected,
            reduced_kpoint=vectors[affected],
            original_weight=weights[affected],
            owner_index=owner_index,
            partner_index=counterpart,
            role="owner" if affected == owner_index else "partner",
            aggregated_weight=aggregated_weight,
            reciprocal_shift=shift,
        )


def _build_ownership_entries(
    vectors: Sequence[tuple[float, float, float]],
    weights: Sequence[float],
    partner_candidates: Sequence[Sequence[tuple[int, tuple[int, int, int]]]],
) -> tuple[TimeReversalOwnershipEntry, ...]:
    entries: list[TimeReversalOwnershipEntry | None] = [None] * len(vectors)
    for index, candidates in enumerate(partner_candidates):
        if entries[index] is not None:
            continue
        if not candidates:
            entries[index] = _independent_ownership_entry(
                index,
                vectors=vectors,
                weights=weights,
                partner_index=None,
                shift=None,
                reason="missing_time_reversal_partner",
            )
            continue
        partner_index, shift = candidates[0]
        if partner_index == index:
            entries[index] = _self_inverse_ownership_entry(
                index,
                shift,
                vectors=vectors,
                weights=weights,
            )
            continue
        _assign_paired_ownership_entries(
            entries,
            index,
            partner_index,
            shift,
            vectors=vectors,
            weights=weights,
        )
    return tuple(entry for entry in entries if entry is not None)


def build_time_reversal_ownership(kpoint_mesh: KPointMesh) -> TimeReversalOwnership:
    """Build deterministic reduced-coordinate owner/partner topology.

    Geometry is matched modulo integer reciprocal-lattice shifts. Missing or
    unequal-weight partners become independent lanes, while duplicate or
    multiply claimed maps fail closed. Active-basis permutations are admitted
    separately after bases exist.

    Args:
        kpoint_mesh: Explicit weighted reduced-coordinate mesh.

    Returns:
        Ordered topology without active-basis permutations.

    Raises:
        ValueError: If input is non-finite, non-reduced, duplicated, or has an
            ambiguous/multiply-claimed time-reversal map.
    """

    vectors, weights = _validated_reduced_mesh(kpoint_mesh.points)
    _reject_duplicate_reduced_points(vectors)
    partner_candidates = _time_reversal_candidates(vectors)
    _validate_partner_map(partner_candidates)
    entries = _build_ownership_entries(vectors, weights, partner_candidates)
    return TimeReversalOwnership(entries)


_TIME_REVERSAL_LUT_MAX_GRID_SIZE = 4_000_000


def _active_time_reversal_permutation_indices(
    source_basis: Any,
    target_basis: Any,
    shift: tuple[int, int, int],
    *,
    lookup: np.ndarray | None = None,
    arange_buffer: np.ndarray | None = None,
) -> np.ndarray | None:
    if (
        source_basis.reciprocal_grid.fingerprint != target_basis.reciprocal_grid.fingerprint
        or source_basis.cutoff_hartree != target_basis.cutoff_hartree
    ):
        return None
    source = source_basis._layout._active_integer_g_np
    target = target_basis._layout._active_integer_g_np
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        return None
    count = int(source.shape[0])
    if count == 0:
        return np.empty((0,), dtype=np.int32)
    grid_shape = target_basis._layout.grid_shape
    nx, ny, nz = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    sx = -source[:, 0].astype(np.int32, copy=False) - np.int32(shift[0])
    sy = -source[:, 1].astype(np.int32, copy=False) - np.int32(shift[1])
    sz = -source[:, 2].astype(np.int32, copy=False) - np.int32(shift[2])
    if (
        int(sx.min()) < -(nx // 2)
        or int(sx.max()) > (nx - 1) // 2
        or int(sy.min()) < -(ny // 2)
        or int(sy.max()) > (ny - 1) // 2
        or int(sz.min()) < -(nz // 2)
        or int(sz.max()) > (nz - 1) // 2
    ):
        return None
    signed_flat = (
        np.where(sx >= 0, sx, sx + nx) * (ny * nz)
        + np.where(sy >= 0, sy, sy + ny) * nz
        + np.where(sz >= 0, sz, sz + nz)
    ).astype(np.int32, copy=False)
    target_flat = target_basis._layout._active_flat_indices_np
    if target_flat.size != count:
        return None
    if (
        lookup is not None
        and arange_buffer is not None
        and lookup.size == nx * ny * nz
        and arange_buffer.size >= count
    ):
        lookup[target_flat] = arange_buffer[:count]
        values = lookup[signed_flat]
        lookup[target_flat] = -1
        if int(values.min()) < 0:
            return None
    else:
        positions = np.searchsorted(target_flat, signed_flat)
        if int(positions.max()) >= count:
            return None
        values = positions.astype(np.int32)
        if not np.array_equal(target_flat[values], signed_flat):
            return None
    seen = np.zeros((count,), dtype=np.bool_)
    seen[values] = True
    if not bool(seen.all()):
        return None
    if (
        not np.array_equal(target[values, 0], sx)
        or not np.array_equal(target[values, 1], sy)
        or not np.array_equal(target[values, 2], sz)
    ):
        return None
    return values


def _time_reversal_vector_error(
    source_basis: Any,
    target_basis: Any,
    values: np.ndarray,
) -> mx.array:
    mapped_target = mx.take(
        target_basis._layout._active_shifted_vectors,
        mx.array(values),
        axis=0,
    )
    return mx.max(
        mx.abs(mapped_target + source_basis._layout._active_shifted_vectors)
    )


def _active_time_reversal_permutation(
    source_basis: Any,
    target_basis: Any,
    shift: tuple[int, int, int],
) -> np.ndarray | None:
    values = _active_time_reversal_permutation_indices(source_basis, target_basis, shift)
    if values is None:
        return None
    maximum_vector_error = _time_reversal_vector_error(source_basis, target_basis, values)
    if float(maximum_vector_error) > 2e-6:
        return None
    return np.frombuffer(values.tobytes(), dtype=np.int32)


def admit_time_reversal_bases(
    ownership: TimeReversalOwnership,
    bases: Sequence[Any],
) -> TimeReversalOwnership:
    """Admit exact signed-``G`` permutations for active compact bases.

    Args:
        ownership: Geometry/weight topology built before basis construction.
        bases: One compact plane-wave basis per explicit point.

    Returns:
        Topology with read-only source-to-partner permutations. Only pairs whose
        active bases are exact one-to-one time reversals remain reused.

    Raises:
        ValueError: If the basis count differs or admission was already run.
    """

    if ownership.active_bases_admitted:
        msg = "time-reversal active bases were already admitted"
        raise ValueError(msg)
    if len(bases) != len(ownership.entries):
        msg = "active basis count must match the explicit k-point topology"
        raise ValueError(msg)
    visited: set[int] = set()
    updated = list(ownership.entries)
    pending_checks: list[
        tuple[int, int, np.ndarray, np.ndarray, tuple[mx.array, ...]]
    ] = []
    all_error_arrays: list[mx.array] = []
    lookup_by_grid_size: dict[int, np.ndarray] = {}
    max_active_count = max((int(basis._layout.active_count) for basis in bases), default=0)
    arange_buffer = np.arange(max_active_count, dtype=np.int32)

    def lookup_for(basis: Any) -> np.ndarray | None:
        grid_size = int(basis._layout.grid_size)
        if grid_size > _TIME_REVERSAL_LUT_MAX_GRID_SIZE:
            return None
        table = lookup_by_grid_size.get(grid_size)
        if table is None:
            table = np.full((grid_size,), -1, dtype=np.int32)
            lookup_by_grid_size[grid_size] = table
        return table

    for entry in ownership.entries:
        index = entry.explicit_index
        if index in visited or entry.role == "independent":
            continue
        partner_index = entry.partner_index
        if partner_index is None:
            continue
        partner_entry = ownership.entry_for(partner_index)
        shift = entry.reciprocal_shift
        reverse_shift = partner_entry.reciprocal_shift
        if shift is None or reverse_shift is None:
            fallback = _independent_pair(
                TimeReversalOwnership(tuple(updated)),
                index,
                "active_basis_time_reversal_mismatch",
            )
            updated = list(fallback.entries)
            visited.update({index, partner_index})
            continue
        forward = _active_time_reversal_permutation_indices(
            bases[index],
            bases[partner_index],
            shift,
            lookup=lookup_for(bases[partner_index]),
            arange_buffer=arange_buffer,
        )
        if forward is None:
            fallback = _independent_pair(
                TimeReversalOwnership(tuple(updated)),
                index,
                "active_basis_time_reversal_mismatch",
            )
            updated = list(fallback.entries)
            visited.update({index, partner_index})
            continue
        if partner_index == index:
            if reverse_shift == shift and np.array_equal(
                forward[forward],
                arange_buffer[: forward.size],
            ):
                reverse = forward
                errors = (_time_reversal_vector_error(bases[index], bases[index], forward),)
            else:
                reverse = None
                errors = ()
        elif reverse_shift == shift:
            reverse = np.empty_like(forward)
            reverse[forward] = arange_buffer[: forward.size]
            errors = (
                _time_reversal_vector_error(bases[index], bases[partner_index], forward),
            )
        else:
            reverse = _active_time_reversal_permutation_indices(
                bases[partner_index],
                bases[index],
                reverse_shift,
                lookup=lookup_for(bases[index]),
                arange_buffer=arange_buffer,
            )
            if reverse is not None and np.array_equal(
                reverse[forward],
                arange_buffer[: forward.size],
            ):
                errors = (
                    _time_reversal_vector_error(bases[index], bases[partner_index], forward),
                    _time_reversal_vector_error(bases[partner_index], bases[index], reverse),
                )
            else:
                reverse = None
                errors = ()
        if reverse is None:
            fallback = _independent_pair(
                TimeReversalOwnership(tuple(updated)),
                index,
                "active_basis_time_reversal_mismatch",
            )
            updated = list(fallback.entries)
        else:
            pending_checks.append((index, partner_index, forward, reverse, errors))
            all_error_arrays.extend(errors)
        visited.update({index, partner_index})

    if all_error_arrays:
        mx.eval(*all_error_arrays)
    for index, partner_index, forward, reverse, errors in pending_checks:
        if any(float(error) > 2e-6 for error in errors):
            fallback = _independent_pair(
                TimeReversalOwnership(tuple(updated)),
                index,
                "active_basis_time_reversal_mismatch",
            )
            updated = list(fallback.entries)
            continue
        updated[index] = replace(
            updated[index],
            _time_reversal_permutation=np.frombuffer(forward.tobytes(), dtype=np.int32),
        )
        if partner_index != index:
            updated[partner_index] = replace(
                updated[partner_index],
                _time_reversal_permutation=np.frombuffer(reverse.tobytes(), dtype=np.int32),
            )
    return TimeReversalOwnership(tuple(updated), active_bases_admitted=True)


@dataclass(frozen=True)
class KPoint:
    """One reciprocal-space k point.

    Args:
        vector: Three-component k-point vector. Cartesian vectors are in the
            same reciprocal units as `ReciprocalGrid.vectors`; reduced vectors
            are fractional diagnostic coordinates and are not accepted by
            Hamiltonian evaluation.
        weight: Positive integration weight. Defaults to ``1.0``.
        label: Optional display label such as ``"Γ"``. Defaults to ``None``.
        coordinate_system: Either ``"cartesian"`` or ``"reduced"``. Defaults
            to ``"cartesian"``.
    """

    vector: tuple[float, float, float]
    weight: float = 1.0
    label: str | None = None
    coordinate_system: str = "cartesian"

    def __init__(
        self,
        vector: Sequence[float],
        *,
        weight: float = 1.0,
        label: str | None = None,
        coordinate_system: str = "cartesian",
    ):
        if len(vector) != 3:
            msg = "k-point vector must have three components"
            raise ValueError(msg)
        parsed_vector = tuple(float(value) for value in vector)
        parsed_weight = float(weight)
        if not np.isfinite(np.asarray(parsed_vector, dtype=np.float64)).all():
            msg = "k-point vector components must be finite"
            raise ValueError(msg)
        if not np.isfinite(parsed_weight) or parsed_weight <= 0.0:
            msg = "k-point weight must be finite and positive"
            raise ValueError(msg)
        if coordinate_system not in {"cartesian", "reduced"}:
            msg = "coordinate_system must be 'cartesian' or 'reduced'"
            raise ValueError(msg)
        object.__setattr__(self, "vector", parsed_vector)
        object.__setattr__(self, "weight", parsed_weight)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "coordinate_system", coordinate_system)

    @classmethod
    def gamma(cls) -> KPoint:
        """Return Γ in Cartesian coordinates with unit weight.

        For periodic SCF, use ``GammaCenteredGrid((1, 1, 1))`` to supply
        Γ in reduced coordinates.
        """

        return cls((0.0, 0.0, 0.0), label="Γ")

    def to_dict(self) -> dict:
        """Return a JSON-safe representation."""

        return {
            "vector": list(self.vector),
            "weight": self.weight,
            "label": self.label,
            "coordinate_system": self.coordinate_system,
        }


@dataclass(frozen=True)
class _KPointSymmetryOrbitMember:
    full_index: int
    reduced_kpoint: tuple[float, float, float]
    original_weight: float
    reciprocal_operation: tuple[tuple[int, int, int], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "full_index": self.full_index,
            "reduced_kpoint": list(self.reduced_kpoint),
            "original_weight": self.original_weight,
            "reciprocal_operation": [list(row) for row in self.reciprocal_operation],
        }

    @classmethod
    def from_dict(cls, payload: object) -> _KPointSymmetryOrbitMember:
        if not isinstance(payload, Mapping):
            raise ValueError("k-point symmetry orbit member is invalid")
        raw_operation = payload.get("reciprocal_operation")
        try:
            operation = np.asarray(raw_operation, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("k-point symmetry reciprocal operation is invalid") from exc
        if operation.shape != (3, 3) or not np.isfinite(operation).all():
            raise ValueError("k-point symmetry reciprocal operation is invalid")
        rounded = np.rint(operation)
        if not np.array_equal(operation, rounded):
            raise ValueError("k-point symmetry reciprocal operation must be integral")
        raw_kpoint = payload.get("reduced_kpoint")
        if (
            not isinstance(raw_kpoint, Sequence)
            or isinstance(raw_kpoint, (str, bytes))
        ):
            raise ValueError("k-point symmetry member coordinate is invalid")
        full_index = payload.get("full_index")
        if isinstance(full_index, bool) or not isinstance(full_index, int):
            raise ValueError("k-point symmetry full index is invalid")
        return cls(
            full_index=full_index,
            reduced_kpoint=tuple(float(value) for value in raw_kpoint),
            original_weight=float(payload.get("original_weight", np.nan)),
            reciprocal_operation=tuple(
                tuple(int(value) for value in row) for row in rounded.astype(np.int64)
            ),
        )


@dataclass(frozen=True)
class _KPointSymmetryOrbit:
    representative_full_index: int
    members: tuple[_KPointSymmetryOrbitMember, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "representative_full_index": self.representative_full_index,
            "members": [member.to_dict() for member in self.members],
        }

    @classmethod
    def from_dict(cls, payload: object) -> _KPointSymmetryOrbit:
        if not isinstance(payload, Mapping):
            raise ValueError("k-point symmetry orbit is invalid")
        raw_members = payload.get("members")
        if (
            not isinstance(raw_members, Sequence)
            or isinstance(raw_members, (str, bytes))
            or not raw_members
        ):
            raise ValueError("k-point symmetry orbit members are invalid")
        representative = payload.get("representative_full_index")
        if isinstance(representative, bool) or not isinstance(representative, int):
            raise ValueError("k-point symmetry representative index is invalid")
        return cls(
            representative_full_index=representative,
            members=tuple(
                _KPointSymmetryOrbitMember.from_dict(member)
                for member in raw_members
            ),
        )


@dataclass(frozen=True)
class _KPointSymmetryReduction:
    full_point_count: int
    orbits: tuple[_KPointSymmetryOrbit, ...]

    def validate(self, points: Sequence[KPoint]) -> None:
        if type(self.full_point_count) is not int or self.full_point_count <= 0:
            raise ValueError("k-point symmetry full point count is invalid")
        if len(self.orbits) != len(points):
            raise ValueError("k-point symmetry orbits must match representatives")
        observed_indices = []
        total_weight = 0.0
        for point, orbit in zip(points, self.orbits, strict=True):
            if not orbit.members:
                raise ValueError("k-point symmetry orbit cannot be empty")
            if orbit.representative_full_index not in {
                member.full_index for member in orbit.members
            }:
                raise ValueError("k-point symmetry representative is outside its orbit")
            orbit_weight = 0.0
            representative = np.asarray(point.vector, dtype=np.float64)
            for member in orbit.members:
                if (
                    type(member.full_index) is not int
                    or member.full_index < 0
                    or member.full_index >= self.full_point_count
                ):
                    raise ValueError("k-point symmetry full index is invalid")
                vector = np.asarray(member.reduced_kpoint, dtype=np.float64)
                operation = np.asarray(member.reciprocal_operation, dtype=np.int64)
                if vector.shape != (3,) or not np.isfinite(vector).all():
                    raise ValueError("k-point symmetry member coordinate is invalid")
                if operation.shape != (3, 3) or abs(
                    int(round(float(np.linalg.det(operation))))
                ) != 1:
                    raise ValueError("k-point symmetry operation must be unimodular")
                difference = operation @ representative - vector
                difference -= np.rint(difference)
                if float(np.max(np.abs(difference))) > 1.0e-10:
                    raise ValueError("k-point symmetry operation does not map its member")
                if not np.isfinite(member.original_weight) or member.original_weight <= 0.0:
                    raise ValueError("k-point symmetry member weight is invalid")
                observed_indices.append(member.full_index)
                orbit_weight += member.original_weight
            if not np.isclose(orbit_weight, point.weight, rtol=1.0e-12, atol=1.0e-15):
                raise ValueError("k-point symmetry orbit weight does not match representative")
            total_weight += orbit_weight
        if sorted(observed_indices) != list(range(self.full_point_count)):
            raise ValueError("k-point symmetry orbits do not partition the full mesh")
        if not np.isclose(total_weight, 1.0, rtol=1.0e-12, atol=1.0e-15):
            raise ValueError("k-point symmetry full-mesh weights are not normalized")

    def to_dict(self) -> dict[str, object]:
        return {
            "full_point_count": self.full_point_count,
            "orbits": [orbit.to_dict() for orbit in self.orbits],
        }

    @classmethod
    def from_dict(cls, payload: object) -> _KPointSymmetryReduction:
        if not isinstance(payload, Mapping):
            raise ValueError("k-point symmetry reduction payload is invalid")
        raw_orbits = payload.get("orbits")
        if (
            not isinstance(raw_orbits, Sequence)
            or isinstance(raw_orbits, (str, bytes))
            or not raw_orbits
        ):
            raise ValueError("k-point symmetry reduction orbits are invalid")
        full_point_count = payload.get("full_point_count")
        if isinstance(full_point_count, bool) or not isinstance(full_point_count, int):
            raise ValueError("k-point symmetry full point count is invalid")
        return cls(
            full_point_count=full_point_count,
            orbits=tuple(_KPointSymmetryOrbit.from_dict(orbit) for orbit in raw_orbits),
        )


@dataclass(frozen=True)
class KPointMesh:
    """Weighted k-point mesh with optional point-group orbit metadata."""

    points: tuple[KPoint, ...]
    _symmetry_reduction: _KPointSymmetryReduction | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __init__(
        self,
        points: Sequence[KPoint],
        *,
        _symmetry_reduction: _KPointSymmetryReduction | None = None,
    ):
        if not points:
            msg = "KPointMesh requires at least one point"
            raise ValueError(msg)
        weight_sum = sum(point.weight for point in points)
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            msg = "KPointMesh weights must have a finite positive sum"
            raise ValueError(msg)
        normalized = tuple(
            KPoint(
                point.vector,
                weight=point.weight / weight_sum,
                label=point.label,
                coordinate_system=point.coordinate_system,
            )
            for point in points
        )
        object.__setattr__(self, "points", normalized)
        if _symmetry_reduction is not None:
            _symmetry_reduction.validate(normalized)
        object.__setattr__(self, "_symmetry_reduction", _symmetry_reduction)

    @property
    def point_group_symmetry_reduced(self) -> bool:
        """Return whether SCF density orbit reconstruction is required."""

        return self._symmetry_reduction is not None

    @classmethod
    def gamma(cls) -> KPointMesh:
        """Return a one-point Γ mesh in Cartesian coordinates.

        Periodic SCF requires reduced coordinates. For a single Γ point,
        use ``GammaCenteredGrid((1, 1, 1))``.
        """

        return cls([KPoint.gamma()])

    def to_dict(self) -> dict:
        """Return a JSON-safe representation."""

        payload = {"points": [point.to_dict() for point in self.points]}
        if self._symmetry_reduction is not None:
            payload["point_group_symmetry"] = self._symmetry_reduction.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> KPointMesh:
        """Rebuild a weighted mesh and its optional symmetry orbit metadata."""

        raw_points = payload.get("points")
        if (
            not isinstance(raw_points, Sequence)
            or isinstance(raw_points, (str, bytes))
            or not raw_points
        ):
            raise ValueError("k-point mesh payload requires a non-empty point list")
        points = []
        for value in raw_points:
            if not isinstance(value, Mapping):
                raise ValueError("k-point mesh point payload is invalid")
            raw_vector = value.get("vector")
            if (
                not isinstance(raw_vector, Sequence)
                or isinstance(raw_vector, (str, bytes))
            ):
                raise ValueError("k-point mesh point vector is invalid")
            raw_label = value.get("label")
            if raw_label is not None and not isinstance(raw_label, str):
                raise ValueError("k-point mesh point label is invalid")
            raw_coordinate_system = value.get("coordinate_system", "reduced")
            if not isinstance(raw_coordinate_system, str):
                raise ValueError("k-point mesh coordinate system is invalid")
            points.append(
                KPoint(
                    raw_vector,
                    weight=float(value.get("weight", 1.0)),
                    label=raw_label,
                    coordinate_system=raw_coordinate_system,
                )
            )
        raw_symmetry = payload.get("point_group_symmetry")
        reduction = (
            None
            if raw_symmetry is None
            else _KPointSymmetryReduction.from_dict(raw_symmetry)
        )
        return cls(points, _symmetry_reduction=reduction)


@dataclass(frozen=True)
class MonkhorstPackGrid(KPointMesh):
    """Uniform Monkhorst-Pack mesh in reduced coordinates.

    Each axis with an odd count includes zero. An even count shifts that
    axis by half a grid spacing, so the mesh contains Γ only when all three
    counts are odd. Use ``GammaCenteredGrid`` to include Γ for any size.

    Args:
        size: Number of points along each reciprocal lattice vector.
    """

    size: tuple[int, int, int] = (1, 1, 1)

    def __init__(self, size: Sequence[int]):
        parsed = tuple(int(value) for value in size)
        if len(parsed) != 3 or any(value <= 0 for value in parsed):
            msg = "MonkhorstPackGrid size must contain three positive integers"
            raise ValueError(msg)
        points = []
        total = int(np.prod(parsed))
        for indices in np.ndindex(parsed):
            vector = tuple(
                (index - (count - 1) / 2.0) / count
                for index, count in zip(indices, parsed, strict=True)
            )
            points.append(KPoint(vector, weight=1.0 / total, coordinate_system="reduced"))
        KPointMesh.__init__(self, points)
        object.__setattr__(self, "size", parsed)


@dataclass(frozen=True)
class GammaCenteredGrid(KPointMesh):
    """Regular reduced-coordinate mesh that includes the Γ point.

    Args:
        size: Number of points along each reciprocal lattice vector.
    """

    size: tuple[int, int, int] = (1, 1, 1)

    def __init__(self, size: Sequence[int]):
        parsed = tuple(int(value) for value in size)
        if len(parsed) != 3 or any(value <= 0 for value in parsed):
            msg = "GammaCenteredGrid size must contain three positive integers"
            raise ValueError(msg)
        points = []
        total = int(np.prod(parsed))
        for indices in np.ndindex(parsed):
            vector = tuple(
                (index if index <= count // 2 else index - count) / count
                for index, count in zip(indices, parsed, strict=True)
            )
            points.append(KPoint(vector, weight=1.0 / total, coordinate_system="reduced"))
        KPointMesh.__init__(self, points)
        object.__setattr__(self, "size", parsed)


def cubic_reciprocal_symmetry_operations() -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Return the 48 signed axis permutations of the full cubic point group.

    Returns:
        Integer reciprocal-coordinate operations, including inversion.
    """

    operations = []
    for axes in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            operation = np.zeros((3, 3), dtype=np.int64)
            for row, column in enumerate(axes):
                operation[row, column] = signs[row]
            operations.append(tuple(tuple(int(value) for value in row) for row in operation))
    return tuple(operations)


def reciprocal_symmetry_operations_for_cell(
    cell_matrix: Sequence[Sequence[float]],
    cartesian_operations: Sequence[Sequence[Sequence[int | float]]],
    *,
    coordinate_atol: float = 1.0e-12,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Express Cartesian reciprocal symmetries in one cell's reduced basis.

    Args:
        cell_matrix: Full-rank direct-cell row vectors.
        cartesian_operations: Cartesian column-vector symmetry operations.
        coordinate_atol: Absolute tolerance for integer reduced operations.

    Returns:
        Unique integer operations acting on reduced reciprocal coordinates.

    Raises:
        ValueError: If the cell, tolerance, operation, or transformed symmetry
            is invalid for the requested cell basis.
    """

    direct = np.asarray(cell_matrix, dtype=np.float64)
    if direct.shape != (3, 3) or not np.isfinite(direct).all():
        raise ValueError("cell_matrix must be a finite 3 x 3 matrix")
    determinant = float(np.linalg.det(direct))
    if not np.isfinite(determinant) or determinant <= 0.0:
        raise ValueError("cell_matrix must be right-handed and full-rank")
    if not np.isfinite(coordinate_atol) or coordinate_atol <= 0.0:
        raise ValueError("coordinate_atol must be finite and positive")
    if not cartesian_operations:
        raise ValueError("at least one Cartesian symmetry operation is required")
    reciprocal = 2.0 * np.pi * np.linalg.inv(direct).T
    cartesian_from_reduced = reciprocal.T
    reduced_from_cartesian = np.linalg.inv(cartesian_from_reduced)
    transformed_operations = []
    for index, operation in enumerate(cartesian_operations):
        cartesian = np.asarray(operation, dtype=np.float64)
        if cartesian.shape != (3, 3) or not np.isfinite(cartesian).all():
            raise ValueError(
                f"Cartesian symmetry operation {index} must be a finite 3 x 3 matrix"
            )
        if not np.allclose(
            cartesian.T @ cartesian,
            np.eye(3),
            atol=coordinate_atol,
            rtol=0.0,
        ):
            raise ValueError(f"Cartesian symmetry operation {index} must be orthogonal")
        transformed = reduced_from_cartesian @ cartesian @ cartesian_from_reduced
        rounded = np.rint(transformed).astype(np.int64)
        if not np.allclose(
            transformed,
            rounded,
            atol=coordinate_atol,
            rtol=0.0,
        ):
            raise ValueError(
                f"Cartesian symmetry operation {index} is not integral in the cell basis"
            )
        transformed_operations.append(
            tuple(tuple(int(value) for value in row) for row in rounded)
        )
    return tuple(dict.fromkeys(transformed_operations))


def _reduced_coordinate_key(
    vector: Sequence[float] | np.ndarray,
    *,
    atol: float,
) -> tuple[int, int, int]:
    wrapped = np.remainder(np.asarray(vector, dtype=np.float64), 1.0)
    wrapped[np.abs(wrapped - 1.0) <= atol] = 0.0
    return tuple(int(value) for value in np.rint(wrapped / atol))


def _validated_reciprocal_operations(
    operations: Sequence[Sequence[Sequence[int | float]]],
    *,
    atol: float,
) -> tuple[np.ndarray, ...]:
    if not operations:
        raise ValueError("reciprocal symmetry reduction requires at least one operation")
    validated: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for index, operation in enumerate(operations):
        values = np.asarray(operation, dtype=np.float64)
        if values.shape != (3, 3) or not np.isfinite(values).all():
            msg = f"reciprocal symmetry operation {index} must be a finite 3 x 3 matrix"
            raise ValueError(msg)
        rounded = np.rint(values)
        if not np.allclose(values, rounded, rtol=0.0, atol=atol):
            msg = f"reciprocal symmetry operation {index} must contain integers"
            raise ValueError(msg)
        integer = rounded.astype(np.int64)
        determinant = int(round(float(np.linalg.det(integer))))
        if abs(determinant) != 1:
            msg = f"reciprocal symmetry operation {index} must be unimodular"
            raise ValueError(msg)
        key = tuple(int(value) for value in integer.flat)
        if key not in seen:
            seen.add(key)
            validated.append(integer)
    return tuple(validated)


def _reduced_mesh_lookup(
    vectors: Sequence[Sequence[float]],
    *,
    atol: float,
) -> dict[tuple[int, int, int], int]:
    lookup: dict[tuple[int, int, int], int] = {}
    for index, vector in enumerate(vectors):
        key = _reduced_coordinate_key(vector, atol=atol)
        if key in lookup:
            msg = (
                "ambiguous duplicate k-points modulo the reciprocal lattice: "
                f"{lookup[key]} and {index}"
            )
            raise ValueError(msg)
        lookup[key] = index
    return lookup


def _reciprocal_symmetry_orbit(
    representative: int,
    vectors: Sequence[Sequence[float]],
    lookup: Mapping[tuple[int, int, int], int],
    symmetry: Sequence[np.ndarray],
    *,
    atol: float,
) -> dict[int, np.ndarray]:
    identity = np.eye(3, dtype=np.int64)
    orbit = {representative: identity}
    pending = [representative]
    while pending:
        current = pending.pop()
        vector = np.asarray(vectors[current], dtype=np.float64)
        for operation in symmetry:
            transformed = operation @ vector
            match = lookup.get(_reduced_coordinate_key(transformed, atol=atol))
            if match is None:
                msg = f"k-point mesh is not closed under reciprocal symmetry: point {current}"
                raise ValueError(msg)
            difference = transformed - np.asarray(vectors[match], dtype=np.float64)
            difference -= np.rint(difference)
            if float(np.max(np.abs(difference))) > atol:
                raise ValueError("reciprocal symmetry coordinate match exceeded tolerance")
            if match not in orbit:
                orbit[match] = operation @ orbit[current]
                pending.append(match)
    return orbit


def reduce_kpoint_mesh_by_symmetry(
    kpoint_mesh: KPointMesh,
    operations: Sequence[Sequence[Sequence[int | float]]],
    *,
    coordinate_atol: float = 1.0e-10,
    weight_rtol: float = 1.0e-12,
    weight_atol: float = 1.0e-15,
) -> KPointMesh:
    """Aggregate a reduced-coordinate mesh into explicit symmetry orbits.

    This function validates the mesh action but cannot prove that the supplied
    operations are symmetries of a particular cell, ionic structure, or
    Hamiltonian. Callers must establish that scientific precondition.

    Args:
        kpoint_mesh: Full weighted reduced-coordinate mesh.
        operations: Integer unimodular matrices acting on reduced k-point
            column vectors.
        coordinate_atol: Absolute modulo-lattice matching tolerance.
        weight_rtol: Relative tolerance for symmetry-related input weights.
        weight_atol: Absolute tolerance for symmetry-related input weights.

    Returns:
        Deterministic representative points with orbit-aggregated weights.

    Raises:
        ValueError: If inputs are invalid, duplicated, not closed under the
            operations, or have unequal weights inside an orbit.
    """

    if not np.isfinite(coordinate_atol) or coordinate_atol <= 0.0:
        raise ValueError("coordinate_atol must be finite and positive")
    if not np.isfinite(weight_rtol) or weight_rtol < 0.0:
        raise ValueError("weight_rtol must be finite and non-negative")
    if not np.isfinite(weight_atol) or weight_atol < 0.0:
        raise ValueError("weight_atol must be finite and non-negative")
    symmetry = _validated_reciprocal_operations(operations, atol=coordinate_atol)
    vectors, weights = _validated_reduced_mesh(kpoint_mesh.points)
    lookup = _reduced_mesh_lookup(vectors, atol=coordinate_atol)

    remaining = set(range(len(vectors)))
    reduced: list[KPoint] = []
    orbits: list[_KPointSymmetryOrbit] = []
    while remaining:
        representative = min(remaining)
        orbit = _reciprocal_symmetry_orbit(
            representative,
            vectors,
            lookup,
            symmetry,
            atol=coordinate_atol,
        )
        reference_weight = weights[representative]
        if any(
            not np.isclose(
                weights[index],
                reference_weight,
                rtol=weight_rtol,
                atol=weight_atol,
            )
            for index in orbit
        ):
            msg = "symmetry-related k-points must have equal input weights"
            raise ValueError(msg)
        reduced.append(
            KPoint(
                vectors[representative],
                weight=sum(weights[index] for index in orbit),
                label=kpoint_mesh.points[representative].label,
                coordinate_system="reduced",
            )
        )
        remaining.difference_update(orbit)
        orbits.append(
            _KPointSymmetryOrbit(
                representative_full_index=representative,
                members=tuple(
                    _KPointSymmetryOrbitMember(
                        full_index=index,
                        reduced_kpoint=tuple(vectors[index]),
                        original_weight=weights[index],
                        reciprocal_operation=tuple(
                            tuple(int(value) for value in row)
                            for row in orbit[index]
                        ),
                    )
                    for index in sorted(orbit)
                ),
            )
        )
    reduction = _KPointSymmetryReduction(
        full_point_count=len(vectors),
        orbits=tuple(orbits),
    )
    return KPointMesh(reduced, _symmetry_reduction=reduction)


@dataclass(frozen=True)
class BandPath:
    """Explicit k-point path for non-SCF band diagnostics."""

    points: tuple[KPoint, ...]

    def __init__(self, points: Sequence[KPoint]):
        if not points:
            msg = "BandPath requires at least one point"
            raise ValueError(msg)
        object.__setattr__(self, "points", tuple(points))

    @classmethod
    def line(
        cls,
        start: Sequence[float],
        end: Sequence[float],
        *,
        count: int,
        start_label: str | None = None,
        end_label: str | None = None,
        coordinate_system: str = "cartesian",
    ) -> BandPath:
        """Build a linear path between two k points.

        Args:
            start: Starting three-component k-point vector.
            end: Ending three-component k-point vector.
            count: Number of points, including both endpoints.
            start_label: Optional label for the first point.
            end_label: Optional label for the last point.
            coordinate_system: ``"cartesian"`` or ``"reduced"``. Defaults
                to ``"cartesian"`` for compatibility with the toy band path.

        Returns:
            Explicit uniformly sampled band path.
        """

        if count <= 0:
            msg = "count must be positive"
            raise ValueError(msg)
        start_np = np.asarray(start, dtype=np.float64)
        end_np = np.asarray(end, dtype=np.float64)
        points = []
        for index in range(count):
            fraction = 0.0 if count == 1 else index / (count - 1)
            label = start_label if index == 0 else end_label if index == count - 1 else None
            points.append(
                KPoint(
                    (1.0 - fraction) * start_np + fraction * end_np,
                    label=label,
                    coordinate_system=coordinate_system,
                )
            )
        return cls(points)


@dataclass(frozen=True)
class BandStructureResult:
    """Non-SCF band energies along a path.

    Args:
        kpoints: Cartesian k-points evaluated in path order.
        eigenvalues: Eigenvalue array with shape ``(n_kpoints, n_bands)``.
        reused_density: Whether the calculation reused the SCF density without
            another SCF cycle.
        nonlocal_available: Whether ion-backed nonlocal projector metadata was
            available on the system.
        nonlocal_applied: Whether nonlocal projectors were applied to the band
            Hamiltonian.
        nonlocal_projector_count: Number of projector channels included when
            nonlocal projectors were applied.
    """

    kpoints: tuple[KPoint, ...]
    eigenvalues: mx.array
    reused_density: bool
    nonlocal_available: bool = False
    nonlocal_applied: bool = False
    nonlocal_projector_count: int = 0

    def to_dict(self) -> dict:
        """Return JSON-safe band data."""

        return {
            "kpoints": [point.to_dict() for point in self.kpoints],
            "eigenvalues": np.array(self.eigenvalues).tolist(),
            "reused_density": self.reused_density,
            "nonlocal_available": self.nonlocal_available,
            "nonlocal_applied": self.nonlocal_applied,
            "nonlocal_projector_count": self.nonlocal_projector_count,
        }


def _is_gamma(point: KPoint, *, atol: float = 1e-12) -> bool:
    return all(abs(component) <= atol for component in point.vector)


def _validate_cartesian_band_path(band_path: BandPath) -> None:
    for point in band_path.points:
        if point.coordinate_system != "cartesian":
            msg = "run_band_structure requires cartesian k-points"
            raise ValueError(msg)


def run_band_structure(
    system: DFTSystem,
    scf_result: SCFResult,
    band_path: BandPath,
    *,
    n_bands: int = 1,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    apply_nonlocal: bool | None = None,
) -> BandStructureResult:
    """Evaluate non-SCF bands on top of a converged density.

    Args:
        system: DFT system that supplied the SCF density.
        scf_result: Converged or diagnostic SCF result whose density is reused.
        band_path: Explicit k-point path.
        n_bands: Number of eigenvalues to report at each k-point. Defaults to ``1``.
        xc_functional: Exchange-correlation functional for the fixed-density operator;
            ``None`` uses LDA. Defaults to ``None``.
        apply_nonlocal: Whether to include ion-backed nonlocal pseudopotential
            projectors. ``None`` mirrors ``scf_result.nonlocal_applied``. Defaults to
            ``None``.

    Returns:
        Non-SCF band energies and pseudopotential diagnostics.
    """

    if n_bands <= 0:
        msg = "n_bands must be positive"
        raise ValueError(msg)
    if n_bands > system.grid.size:
        msg = "n_bands cannot exceed the real-space grid size"
        raise ValueError(msg)
    _validate_cartesian_band_path(band_path)
    nonlocal_available = bool(system.ions is not None and system.ions.nonlocal_available)
    should_apply_nonlocal = (
        scf_result.nonlocal_applied if apply_nonlocal is None else bool(apply_nonlocal)
    )
    if (
        should_apply_nonlocal
        and nonlocal_available
        and any(not _is_gamma(point) for point in band_path.points)
    ):
        msg = "nonlocal band diagnostics are currently limited to Γ-point paths"
        raise ValueError(msg)
    workspace_bytes = (
        _dense_hamiltonian_bytes(system.grid.size)
        + 4 * int(n_bands) * len(band_path.points)
    )
    _admission.admit(additional_bytes=workspace_bytes)
    v_local = system.pseudopotential.field(system.grid)
    nonlocal_operator = None
    nonlocal_projector_count = 0
    if should_apply_nonlocal and nonlocal_available and system.ions is not None:
        nonlocal_operator = NonlocalPseudopotentialOperator.from_ions(system.ions, system.grid)
        nonlocal_projector_count = nonlocal_operator.projectors.count
    nonlocal_applied = bool(nonlocal_operator is not None and nonlocal_operator.available)
    values = []
    for point in band_path.points:
        operator = KohnShamOperator.from_density(
            system.grid,
            v_local,
            scf_result.density,
            xc_functional=xc_functional,
            nonlocal_operator=nonlocal_operator,
            kpoint=point.vector,
        )
        diagonalized = DenseHamiltonianReference(operator)._diagonalize(n_bands)
        values.append(np.array(diagonalized.eigenvalues, dtype=np.float32))
    return BandStructureResult(
        kpoints=band_path.points,
        eigenvalues=mx.array(np.stack(values)),
        reused_density=True,
        nonlocal_available=nonlocal_available,
        nonlocal_applied=nonlocal_applied,
        nonlocal_projector_count=nonlocal_projector_count,
    )
