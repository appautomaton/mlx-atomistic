"""Charge displacement and conductivity resolved by species.

`mlx_atomistic.displacement` reads the trajectory and owns the total. This module splits the
same displacements by species and fits the parts with the line that it is given.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from mlx_atomistic import _admission

# Labels of more sites than this are read only after a memory request of their own.
_MAX_UNREQUESTED_SITES = 1_048_576
# Number of matrix elements that one check converts to float64 at a time.
_CHUNK = 65_536


@dataclass(frozen=True)
class SpeciesChargeDisplacement:
    """Collective charge displacement split by species.

    ``M_a`` is the sum of ``q_i * d_i`` over the sites of species ``a``, where
    ``d_i`` is the displacement of site ``i`` during one lag. All averages run over
    the same time origins as the total. Arrays are read-only if the library made them.

    Attributes:
        labels: Distinct species labels in ascending order, with shape
            ``(n_species,)``. Axis ``a`` of every other array belongs to ``labels[a]``.
        site_counts: Number of selected sites of each species.
        net_charges: Sum of the charges of each species.
        moment_products: Signed mean of ``M_a . M_b`` for each lag, with shape
            ``(n_lags, n_species, n_species)`` in ``(charge * length)**2``. The sum
            over both axes is ``total_mean_squared``. A pair of different species is
            stored at ``(a, b)`` and at ``(b, a)``, so it adds twice one element.
        self_mean_squared: Mean of the sum of ``q_i**2 * |d_i|**2`` over the sites of
            each species, with shape ``(n_lags, n_species)``. Subtract it from the
            diagonal of ``moment_products`` for the correlation between different
            sites of one species.
        drift_correction: Kind of the subtracted mean motion and number of particles
            in the reference group (``"none"``, ``"mean of N particles"``, or
            ``"weighted mean of N particles"``), or ``None`` if not known. An equal
            count cannot verify equal reference particles or weights.
    """

    labels: np.ndarray
    site_counts: np.ndarray
    net_charges: np.ndarray
    moment_products: np.ndarray
    self_mean_squared: np.ndarray
    drift_correction: str | None = None


@dataclass(frozen=True)
class SpeciesConductivityFit:
    """Apparent conductivity split by species. Conductivities are signed and in S/m.

    The parts depend on the reference frame even when the total does not. All arrays
    are read-only.

    A standard error belongs to one element. For a sum of elements, form the sum for
    each replica first and take the standard error of these values, because the
    errors of the elements are correlated. A pair of different species contributes
    twice its element, and its standard error doubles with it.

    Attributes:
        labels: Species label of each axis, with shape ``(n_species,)``.
        site_counts: Number of sites of each species.
        net_charges: Sum of the charges of each species in e.
        total_conductivities: Fits of ``moment_products`` with shape
            ``(n_replicas, n_species, n_species)``. They add up to
            ``apparent_conductivities``.
        self_conductivities: Fits of the self terms with shape
            ``(n_replicas, n_species)``.
        distinct_conductivities: Correlation between different sites, with the shape
            of ``total_conductivities``. The self terms are subtracted from the
            diagonal, and the other elements are the same.
        total_intercepts: Free intercepts of ``total_conductivities`` in
            ``e**2 * Angstrom**2``.
        self_intercepts: Free intercepts of ``self_conductivities`` in the same unit.
        mean_total_conductivities: Mean over the replicas.
        total_standard_errors: Between-replica standard error of the mean, or
            ``None`` for one replica.
        mean_self_conductivities: Mean over the replicas.
        self_standard_errors: As ``total_standard_errors``.
        mean_distinct_conductivities: Mean over the replicas.
        distinct_standard_errors: As ``total_standard_errors``.
    """

    labels: np.ndarray
    site_counts: np.ndarray
    net_charges: np.ndarray
    total_conductivities: np.ndarray
    self_conductivities: np.ndarray
    distinct_conductivities: np.ndarray
    total_intercepts: np.ndarray
    self_intercepts: np.ndarray
    mean_total_conductivities: np.ndarray
    total_standard_errors: np.ndarray | None
    mean_self_conductivities: np.ndarray
    self_standard_errors: np.ndarray | None
    mean_distinct_conductivities: np.ndarray
    distinct_standard_errors: np.ndarray | None


def read_species(values: Sequence[int] | np.ndarray, n_sites: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct labels in ascending order and the axis of each selected site."""

    is_array = hasattr(values, "shape")
    if isinstance(values, (str, bytes, bytearray)) or not (
        is_array or isinstance(values, Sequence)
    ):
        raise TypeError("species must be a sequence or array of integers")
    shape = tuple(values.shape) if is_array else (len(values),)
    if shape != (n_sites,):
        raise ValueError(
            f"species must hold one label for each of the {n_sites} selected particles, "
            f"got shape {shape}"
        )
    if n_sites > _MAX_UNREQUESTED_SITES:
        _admission.admit(additional_bytes=56 * n_sites)
    has_flags = not is_array and any(isinstance(item, (bool, np.bool_)) for item in values)
    raw = np.asarray(values)
    if has_flags or raw.dtype.kind not in "iu":
        raise TypeError("species must contain integers")
    if int(raw.max()) > np.iinfo(np.int64).max:
        raise ValueError("species exceeds int64 range")
    return np.unique(raw.astype(np.int64), return_inverse=True)


def species_workspace_bytes(*, n_sites: int, n_species: int, n_lags: int) -> int:
    """Forecast the result, the finiteness check and the scratch of one lag."""

    result = 9 * n_lags * n_species * (n_species + 1)
    # The strided columns of the displacements pass through NumPy buffers of up to 64 KiB.
    return result + 16 * n_sites + 8 * n_species * (n_species + 16) + 65_536


class SpeciesSums:
    """Sums over time origins, split by species, for each requested lag."""

    def __init__(
        self,
        labels: np.ndarray,
        axes: np.ndarray,
        charges: np.ndarray,
        charges_sq: np.ndarray,
        n_lags: int,
    ) -> None:
        n_species = labels.size
        self._labels, self._axes = labels, axes
        self._charges, self._charges_sq = charges, charges_sq
        self._site_values = np.empty(axes.size)
        self._moments = np.empty((n_species, 3))
        self._products = np.zeros((n_lags, n_species, n_species))
        self._self = np.zeros((n_lags, n_species))

    def _by_species(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self._axes, weights=values, minlength=self._labels.size)

    def add_displacements(self, slot: int, displacements: np.ndarray) -> None:
        """Add the products of the species moments for one origin."""

        for axis in range(3):
            np.multiply(self._charges, displacements[:, axis], out=self._site_values)
            self._moments[:, axis] = self._by_species(self._site_values)
        self._products[slot] += self._moments @ self._moments.T

    def add_squared_lengths(self, slot: int, squared_lengths: np.ndarray) -> None:
        """Add the self terms for one origin."""

        np.multiply(self._charges_sq, squared_lengths, out=self._site_values)
        self._self[slot] += self._by_species(self._site_values)

    def average(
        self, origin_counts: np.ndarray, zero_slot: int | None, drift_correction: str
    ) -> SpeciesChargeDisplacement:
        """Divide by the number of origins and return the read-only result."""

        counts = origin_counts.astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            self._products /= counts[:, None, None]
            self._self /= counts[:, None]
        if zero_slot is not None:
            self._products[zero_slot] = 0.0
            self._self[zero_slot] = 0.0
        if not (np.isfinite(self._products).all() and np.isfinite(self._self).all()):
            raise ValueError("the charge displacement of a species overflowed float64")
        result = SpeciesChargeDisplacement(
            labels=self._labels,
            site_counts=np.bincount(self._axes, minlength=self._labels.size),
            net_charges=self._by_species(self._charges),
            moment_products=self._products,
            self_mean_squared=self._self,
            drift_correction=drift_correction,
        )
        for name in ("labels", "site_counts", "net_charges", "moment_products"):
            getattr(result, name).setflags(write=False)
        result.self_mean_squared.setflags(write=False)
        return result


def inspect_species(
    species: SpeciesChargeDisplacement,
    first: SpeciesChargeDisplacement,
    *,
    idx: int,
    n_lags: int,
    net_charge: float,
) -> None:
    """Compare the species of one replica with the first one, without reading the curves."""

    if not isinstance(species, SpeciesChargeDisplacement):
        raise TypeError(f"replica {idx} species must be a SpeciesChargeDisplacement")
    labels, counts, charges = (
        np.asarray(values) for values in (species.labels, species.site_counts, species.net_charges)
    )
    products, own = np.asarray(species.moment_products), np.asarray(species.self_mean_squared)
    if any(values.dtype.kind not in "iu" for values in (labels, counts)) or any(
        values.dtype.kind not in "iuf" for values in (charges, products, own)
    ):
        raise TypeError(f"replica {idx} species arrays must contain numbers")
    n_species = labels.size
    if (
        n_species == 0
        or any(values.shape != (n_species,) for values in (labels, counts, charges))
        or products.shape != (n_lags, n_species, n_species)
        or own.shape != (n_lags, n_species)
    ):
        raise ValueError(
            f"replica {idx} species arrays must have shapes (n_species,), "
            "(n_lags, n_species, n_species) and (n_lags, n_species)"
        )
    if np.unique(labels).size != n_species or counts.min() < 1 or not np.isfinite(charges).all():
        raise ValueError(
            f"replica {idx} species must have distinct labels, at least one site each and "
            "finite charges"
        )
    tolerance = 1e-9 * max(1.0, float(np.sum(np.abs(charges))))
    if abs(float(np.sum(charges)) - net_charge) > tolerance:
        raise ValueError(f"replica {idx} net_charges do not add up to its net_charge")
    if species is first:
        return
    if not np.array_equal(labels, first.labels) or not np.array_equal(counts, first.site_counts):
        raise ValueError(f"replica {idx} has other species or populations than replica 0")
    if np.max(np.abs(charges - first.net_charges)) > tolerance:
        raise ValueError(f"replica {idx} has other species charges than replica 0")


def _validate_drift_correction(value: str | None, *, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{label} drift_correction must be a string or None")
    if not value.strip():
        raise ValueError(f"{label} drift_correction must be a non-empty string")
    return value


def resolve_drift_correction(
    drift_correction: str | None,
    species: SpeciesChargeDisplacement | None,
    *,
    idx: int,
) -> str | None:
    """Validate and reconcile aggregate and species drift metadata on one replica."""

    aggregate = _validate_drift_correction(drift_correction, label=f"replica {idx}")
    part = (
        None
        if species is None
        else _validate_drift_correction(
            species.drift_correction,
            label=f"replica {idx} species",
        )
    )
    if aggregate is not None and part is not None and aggregate != part:
        raise ValueError(
            f"replica {idx} has conflicting drift corrections: {aggregate!r} and {part!r}"
        )
    return aggregate if aggregate is not None else part


def check_common_frame(corrections: Sequence[str | None]) -> None:
    """Refuse replicas whose recorded drift corrections differ, wherever a record is missing."""

    known = [
        (idx, correction)
        for idx, correction in enumerate(corrections)
        if correction is not None
    ]
    for idx, correction in known[1:]:
        if correction != known[0][1]:
            raise ValueError(
                f"replica {idx} is in another reference frame than replica {known[0][0]}: drift "
                f"correction {correction!r} instead of {known[0][1]!r}"
            )


def fit_workspace_bytes(*, n_replicas: int, n_species: int, n_lags: int) -> int:
    """Forecast one curve, one chunk of the checks, and the fits with their statistics."""

    elements = n_species * n_species
    fits = 8 * (6 * n_replicas * elements + 3 * n_replicas * n_species + 9 * elements)
    chunk = min(n_lags * elements, max(_CHUNK, elements))
    return 24 * n_lags + 64 * chunk + fits


def check_species_sums(
    species: SpeciesChargeDisplacement,
    total: np.ndarray,
    own_total: np.ndarray,
    *,
    idx: int,
    rtol: float,
) -> None:
    """Check in chunks that the parts are valid and add up to the total and self terms."""

    n_lags, n_species = species.self_mean_squared.shape
    rtol = max(
        rtol,
        *(
            64.0 * float(np.finfo(values.dtype).eps) if values.dtype.kind == "f" else 0.0
            for values in map(np.asarray, (species.moment_products, species.self_mean_squared))
        ),
    )
    n_rows = max(1, _CHUNK // (n_species * n_species))
    for start in range(0, n_lags, n_rows):
        rows = slice(start, start + n_rows)
        products = np.asarray(species.moment_products[rows], dtype=np.float64)
        own = np.asarray(species.self_mean_squared[rows], dtype=np.float64)
        if not (np.isfinite(products).all() and np.isfinite(own).all()):
            raise ValueError(f"replica {idx} species curves must be finite")
        if own.min() < 0.0 or np.einsum("kaa->ka", products).min() < 0.0:
            raise ValueError(f"replica {idx} species have a negative mean square")
        with np.errstate(over="ignore", invalid="ignore"):
            own_sum = np.sum(own, axis=1)
            limit = rtol * (np.sum(np.abs(products), axis=(1, 2)) + own_sum)
            skew = np.max(np.abs(products - products.transpose(0, 2, 1)), axis=(1, 2))
            if not np.all(skew <= limit):
                raise ValueError(f"replica {idx} moment_products must be symmetric")
            if not (
                np.all(np.abs(np.sum(products, axis=(1, 2)) - total[rows]) <= limit)
                and np.all(np.abs(own_sum - own_total[rows]) <= limit)
            ):
                raise ValueError(
                    f"replica {idx} species do not add up to total_mean_squared and "
                    "self_mean_squared"
                )


def _statistics(values: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Return the mean over replicas and its standard error, which needs two of them."""

    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(values, axis=0)
        error = np.std(values, axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else None
    if not np.isfinite(mean).all() or (error is not None and not np.isfinite(error).all()):
        raise ValueError("the conductivity of a species overflowed float64")
    return mean, error


class SpeciesFits:
    """Line fits of every species curve, one replica at a time."""

    def __init__(self, n_replicas: int, n_species: int, scale: float) -> None:
        # The first axis holds the intercept and the slope in S/m.
        self._total = np.empty((2, n_replicas, n_species, n_species))
        self._self = np.empty((2, n_replicas, n_species))
        self._scale = scale

    def add(
        self,
        idx: int,
        species: SpeciesChargeDisplacement,
        window: np.ndarray,
        fit_line: Callable[[np.ndarray], tuple[float, float]],
    ) -> None:
        """Fit the curves of one replica at the lags of ``window``."""

        def fit(curve: np.ndarray) -> tuple[float, float]:
            intercept, slope = fit_line(np.asarray(curve[window], dtype=np.float64))
            return intercept, slope * self._scale

        for a in range(self._self.shape[2]):
            self._self[:, idx, a] = fit(species.self_mean_squared[:, a])
            for b in range(a + 1):
                self._total[:, idx, a, b] = fit(species.moment_products[:, a, b])
                self._total[:, idx, b, a] = self._total[:, idx, a, b]

    def summarize(self, species: SpeciesChargeDisplacement) -> SpeciesConductivityFit:
        """Return the fits of all replicas with their means and standard errors."""

        distinct = self._total[1].copy()
        diagonal = np.arange(distinct.shape[1])
        distinct[:, diagonal, diagonal] -= self._self[1]
        mean_total, total_error = _statistics(self._total[1])
        mean_self, self_error = _statistics(self._self[1])
        mean_distinct, distinct_error = _statistics(distinct)
        result = SpeciesConductivityFit(
            labels=np.array(species.labels),
            site_counts=np.array(species.site_counts),
            net_charges=np.array(species.net_charges, dtype=np.float64),
            total_conductivities=self._total[1],
            self_conductivities=self._self[1],
            distinct_conductivities=distinct,
            total_intercepts=self._total[0],
            self_intercepts=self._self[0],
            mean_total_conductivities=mean_total,
            total_standard_errors=total_error,
            mean_self_conductivities=mean_self,
            self_standard_errors=self_error,
            mean_distinct_conductivities=mean_distinct,
            distinct_standard_errors=distinct_error,
        )
        for values in vars(result).values():
            if values is not None:
                values.setflags(write=False)
        return result
