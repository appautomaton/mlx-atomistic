"""Point-group reconstruction for periodic SCF densities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from mlx_atomistic.dft.kpoints import KPointMesh, TimeReversalOwnership

_OperationKey = tuple[tuple[int, int, int], ...]


@dataclass(frozen=True)
class _DensitySymmetryTerm:
    weight: float
    permutation_index: int


@dataclass(frozen=True)
class _DensitySymmetryBucketTerm:
    bucket_index: int
    weight: float


@dataclass(frozen=True)
class _DensitySymmetryPlan:
    """Reusable device permutations that expand representative densities."""

    grid_shape: tuple[int, int, int]
    permutations: tuple[mx.array, ...] = field(repr=False, compare=False)
    terms_by_explicit_index: tuple[tuple[_DensitySymmetryTerm, ...], ...]
    full_point_count: int
    bucket_index_by_explicit_index: tuple[int | None, ...] = ()
    owner_weight_by_explicit_index: tuple[float, ...] = ()
    bucket_terms_by_permutation: tuple[tuple[_DensitySymmetryBucketTerm, ...], ...] = ()
    bucket_count: int = 0
    identity_permutation_index: int | None = None

    @property
    def persistent_bytes(self) -> int:
        """Return storage retained by the grid permutations."""

        return sum(permutation.size * 4 for permutation in self.permutations)

    def expand(self, explicit_index: int | None, density: mx.array) -> mx.array:
        """Expand one owner density over its point-group and time-reversal orbits."""

        if explicit_index is None or not 0 <= explicit_index < len(
            self.terms_by_explicit_index
        ):
            raise ValueError("symmetry density expansion requires a valid explicit index")
        values = mx.real(mx.array(density))
        if values.shape != self.grid_shape:
            raise ValueError("symmetry density expansion shape differs from its grid")
        terms = self.terms_by_explicit_index[explicit_index]
        if not terms:
            raise ValueError("symmetry density expansion requires an owner k-point")
        flat = mx.reshape(values, (-1,))
        expanded = [
            term.weight
            * (
                values
                if term.permutation_index == self.identity_permutation_index
                else mx.reshape(
                    mx.take(flat, self.permutations[term.permutation_index]),
                    self.grid_shape,
                )
            )
            for term in terms
        ]
        return sum(expanded[1:], expanded[0])

    def finalize_buckets(
        self,
        bucket_densities: Sequence[mx.array | None],
    ) -> mx.array:
        """Apply each unique permutation once across accumulated orbit buckets."""

        if len(bucket_densities) != self.bucket_count:
            raise ValueError("symmetry bucket count does not match the plan")
        total = mx.zeros(self.grid_shape, dtype=mx.float32)
        for permutation_index, bucket_terms in enumerate(
            self.bucket_terms_by_permutation
        ):
            combined: mx.array | None = None
            for bucket_term in bucket_terms:
                bucket = bucket_densities[bucket_term.bucket_index]
                if bucket is None:
                    continue
                weighted = bucket_term.weight * bucket
                combined = weighted if combined is None else combined + weighted
            if combined is None:
                continue
            if permutation_index == self.identity_permutation_index:
                total = total + combined
            else:
                flat = mx.reshape(combined, (-1,))
                total = total + mx.reshape(
                    mx.take(flat, self.permutations[permutation_index]),
                    self.grid_shape,
                )
        return total

    def expand_all(
        self,
        densities_by_explicit_index: Mapping[int, mx.array],
    ) -> mx.array:
        """Expand all owner densities using bucketed single-pass permutation gathers."""

        buckets: list[mx.array | None] = [None] * self.bucket_count
        for explicit_index, density in densities_by_explicit_index.items():
            if not 0 <= explicit_index < len(self.bucket_index_by_explicit_index):
                raise ValueError(
                    "symmetry density expansion requires a valid explicit index"
                )
            bucket_index = self.bucket_index_by_explicit_index[explicit_index]
            if bucket_index is None:
                raise ValueError(
                    "symmetry density expansion requires an owner k-point"
                )
            values = mx.real(mx.array(density))
            if values.shape != self.grid_shape:
                raise ValueError(
                    "symmetry density expansion shape differs from its grid"
                )
            weighted = self.owner_weight_by_explicit_index[explicit_index] * values
            existing = buckets[bucket_index]
            buckets[bucket_index] = (
                weighted if existing is None else existing + weighted
            )
        return self.finalize_buckets(buckets)


def _grid_source_permutation(
    grid_shape: Sequence[int],
    reciprocal_operation: Sequence[Sequence[int]],
) -> np.ndarray:
    """Map each target FFT index to its symmetry-related source index."""

    shape = np.asarray(tuple(grid_shape), dtype=np.int64)
    operation = np.asarray(reciprocal_operation, dtype=np.int64)
    if shape.shape != (3,) or np.any(shape <= 0):
        raise ValueError("symmetry density grid shape must contain three positive values")
    if operation.shape != (3, 3):
        raise ValueError("symmetry density operation must be a 3 x 3 matrix")
    target = np.indices(tuple(int(value) for value in shape), dtype=np.int64)
    target = target.reshape(3, -1).T
    source_scaled = (target.astype(np.float64) / shape) @ operation * shape
    source_indices = np.rint(source_scaled).astype(np.int64)
    if not np.allclose(source_scaled, source_indices, rtol=0.0, atol=1.0e-10):
        raise ValueError("symmetry operation is incompatible with the FFT grid shape")
    source_indices = np.remainder(source_indices, shape)
    source_flat = np.ravel_multi_index(source_indices.T, tuple(shape)).astype(np.int32)
    if np.unique(source_flat).size != source_flat.size:
        raise ValueError("symmetry operation is not bijective on the FFT grid")
    return source_flat


def _operation_key(operation: Sequence[Sequence[int]]) -> _OperationKey:
    return tuple(tuple(int(value) for value in row) for row in operation)


def _build_density_symmetry_plan(
    kpoint_mesh: KPointMesh,
    ownership: TimeReversalOwnership,
    grid_shape: Sequence[int],
) -> _DensitySymmetryPlan | None:
    """Build exact grid permutations for a point-group-reduced k-point mesh."""

    reduction = kpoint_mesh._symmetry_reduction
    if reduction is None:
        return None
    if len(ownership.entries) != len(reduction.orbits):
        raise ValueError("symmetry density ownership differs from the reduced mesh")

    weights_by_owner: list[dict[_OperationKey, float]] = [
        {} for _ in ownership.entries
    ]
    for explicit_index, orbit in enumerate(reduction.orbits):
        owner_index = ownership.entry_for(explicit_index).owner_index
        owner_weights = weights_by_owner[owner_index]
        for member in orbit.members:
            key = _operation_key(member.reciprocal_operation)
            owner_weights[key] = owner_weights.get(key, 0.0) + member.original_weight

    for entry in ownership.entries:
        weights = weights_by_owner[entry.explicit_index]
        if entry.owner_index != entry.explicit_index:
            if weights:
                raise ValueError("symmetry density partner unexpectedly owns orbit weights")
            continue
        if not np.isclose(
            sum(weights.values()),
            entry.aggregated_weight,
            rtol=1.0e-12,
            atol=1.0e-15,
        ):
            raise ValueError("symmetry density orbit weights differ from k-point ownership")

    operation_keys = tuple(
        sorted({key for weights in weights_by_owner for key in weights})
    )
    parsed_shape = tuple(int(value) for value in grid_shape)
    unique_permutations: list[np.ndarray] = []
    permutation_by_bytes: dict[bytes, int] = {}
    permutation_indices: dict[_OperationKey, int] = {}
    for key in operation_keys:
        permutation = _grid_source_permutation(parsed_shape, key)
        permutation_bytes = permutation.tobytes()
        permutation_index = permutation_by_bytes.get(permutation_bytes)
        if permutation_index is None:
            permutation_index = len(unique_permutations)
            permutation_by_bytes[permutation_bytes] = permutation_index
            unique_permutations.append(permutation)
        permutation_indices[key] = permutation_index
    identity_flat = np.arange(int(np.prod(parsed_shape)), dtype=np.int32)
    identity_permutation_index: int | None = None
    for index, permutation in enumerate(unique_permutations):
        if np.array_equal(permutation, identity_flat):
            identity_permutation_index = index
            break
    permutations = tuple(
        mx.array(permutation, dtype=mx.int32) for permutation in unique_permutations
    )
    terms_by_explicit_index = []
    for weights in weights_by_owner:
        weights_by_permutation: dict[int, float] = {}
        for key, weight in weights.items():
            permutation_index = permutation_indices[key]
            weights_by_permutation[permutation_index] = (
                weights_by_permutation.get(permutation_index, 0.0) + weight
            )
        terms_by_explicit_index.append(
            tuple(
                _DensitySymmetryTerm(weight, permutation_index)
                for permutation_index, weight in sorted(weights_by_permutation.items())
            )
        )
    frozen_terms = tuple(terms_by_explicit_index)
    total_weight = sum(
        term.weight for terms in frozen_terms for term in terms
    )
    if not np.isclose(total_weight, 1.0, rtol=1.0e-12, atol=1.0e-15):
        raise ValueError("symmetry density plan does not cover the full k-point mesh")

    bucket_index_by_signature: dict[tuple[tuple[int, float], ...], int] = {}
    bucket_normalized_terms: list[tuple[_DensitySymmetryTerm, ...]] = []
    bucket_index_by_explicit: list[int | None] = []
    owner_weight_by_explicit: list[float] = []
    for terms in frozen_terms:
        if not terms:
            bucket_index_by_explicit.append(None)
            owner_weight_by_explicit.append(0.0)
            continue
        owner_weight = float(sum(term.weight for term in terms))
        normalized = tuple(
            _DensitySymmetryTerm(
                term.weight / owner_weight,
                term.permutation_index,
            )
            for term in terms
        )
        signature = tuple(
            (term.permutation_index, round(term.weight, 12))
            for term in normalized
        )
        bucket_index = bucket_index_by_signature.get(signature)
        if bucket_index is None:
            bucket_index = len(bucket_normalized_terms)
            bucket_index_by_signature[signature] = bucket_index
            bucket_normalized_terms.append(normalized)
        bucket_index_by_explicit.append(bucket_index)
        owner_weight_by_explicit.append(owner_weight)

    per_permutation_buckets: list[list[_DensitySymmetryBucketTerm]] = [
        [] for _ in permutations
    ]
    for bucket_index, normalized_terms in enumerate(bucket_normalized_terms):
        for term in normalized_terms:
            per_permutation_buckets[term.permutation_index].append(
                _DensitySymmetryBucketTerm(bucket_index, term.weight)
            )
    return _DensitySymmetryPlan(
        grid_shape=parsed_shape,
        permutations=permutations,
        terms_by_explicit_index=frozen_terms,
        full_point_count=reduction.full_point_count,
        bucket_index_by_explicit_index=tuple(bucket_index_by_explicit),
        owner_weight_by_explicit_index=tuple(owner_weight_by_explicit),
        bucket_terms_by_permutation=tuple(
            tuple(items) for items in per_permutation_buckets
        ),
        bucket_count=len(bucket_normalized_terms),
        identity_permutation_index=identity_permutation_index,
    )
