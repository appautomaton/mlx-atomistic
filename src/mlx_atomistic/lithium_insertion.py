"""Zero-temperature lithium insertion voltage profiles from total energies."""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

__all__ = [
    "HullVertex",
    "LithiumInsertionProfile",
    "PhaseEnergy",
    "VoltagePlateau",
    "compute_lithium_insertion_profile",
]

_ELEMENT_SYMBOL_RE = re.compile(r"^[A-Z][a-z]?$")


def _is_bool_like(value: object) -> bool:
    if isinstance(value, bool):
        return True
    cls = type(value)
    return cls.__module__ == "numpy" and cls.__name__ == "bool_"


def _validate_identifier(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a non-empty string")
    if not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty string without leading or trailing space")
    return value


def _validate_finite_energy(value: object, label: str) -> float:
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        raise TypeError(f"{label} must be a finite real number")
    try:
        energy = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float64") from exc
    if not math.isfinite(energy):
        raise ValueError(f"{label} must be finite")
    return 0.0 if energy == 0.0 else energy


def _validate_int_count(value: object, label: str, *, allow_zero: bool) -> int:
    if _is_bool_like(value) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{label} must be an integer")
    count = int(value)
    if count < 0 or (count == 0 and not allow_zero):
        bound = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{label} must be a {bound} integer")
    return count


def _validate_element_symbol(symbol: object) -> str:
    if not isinstance(symbol, str):
        raise TypeError(f"element symbol must be a string, got {type(symbol).__name__}")
    if symbol.casefold() == "li" and symbol != "Li":
        raise ValueError(f"lithium must use canonical element symbol 'Li', got {symbol!r}")
    if not _ELEMENT_SYMBOL_RE.fullmatch(symbol):
        raise ValueError(f"invalid element symbol {symbol!r}")
    return symbol


def _validate_counts(counts: object, label: str) -> Mapping[str, int]:
    if not isinstance(counts, Mapping):
        raise TypeError(f"{label} counts must be a mapping from element symbol to integer")
    if not counts:
        raise ValueError(f"{label} counts must be non-empty")
    parsed: list[tuple[str, int]] = []
    total_atoms = 0
    for raw_symbol, raw_count in counts.items():
        symbol = _validate_element_symbol(raw_symbol)
        count = _validate_int_count(
            raw_count, f"{label} count for {symbol!r}", allow_zero=(symbol == "Li")
        )
        parsed.append((symbol, count))
        total_atoms += count
    if total_atoms <= 0:
        raise ValueError(f"{label} counts must include at least one atom")
    parsed.sort(key=lambda item: item[0])
    return MappingProxyType(dict(parsed))


def _divide_energy(energy: float, divisor: int, label: str) -> float:
    try:
        quotient = energy / divisor
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float64") from exc
    if not math.isfinite(quotient):
        raise ValueError(f"{label} overflowed float64")
    return 0.0 if quotient == 0.0 else quotient


def _fraction_to_finite_float(value: Fraction, label: str) -> float:
    try:
        scalar = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float64") from exc
    if not math.isfinite(scalar):
        raise ValueError(f"{label} overflowed float64")
    return 0.0 if scalar == 0.0 else scalar


def _format_formula(reduced_counts: tuple[tuple[str, int], ...]) -> str:
    return "".join(f"{symbol}{'' if count == 1 else count}" for symbol, count in reduced_counts)


@dataclass(frozen=True)
class PhaseEnergy:
    """Validated total energy and cell composition for one phase or Li reference.

    Use this record both for candidate host phases (at least one non-Li element
    with positive counts and optional nonnegative ``"Li"``) and for the pure-Li
    metal reference (only ``"Li"`` with a positive count). The caller must
    certify that ``total_energy_ev`` is in eV under ``energy_convention``.

    Attributes:
        phase_id: Non-empty unique identifier without leading or trailing space.
        total_energy_ev: Finite cell total energy in eV.
        counts: Read-only mapping of canonical element symbols to integer atom
            counts. Non-Li counts must be positive, ``"Li"`` must be
            nonnegative, and at least one atom must be present.
        energy_convention: Non-empty explicit identifier of the common energy
            convention without leading or trailing space.
    """

    phase_id: str
    total_energy_ev: float
    counts: Mapping[str, int]
    energy_convention: str

    def __post_init__(self) -> None:
        phase_id = _validate_identifier(self.phase_id, "phase_id")
        energy = _validate_finite_energy(
            self.total_energy_ev, f"phase {phase_id!r} total_energy_ev"
        )
        counts = _validate_counts(self.counts, f"phase {phase_id!r}")
        convention = _validate_identifier(
            self.energy_convention, f"phase {phase_id!r} energy_convention"
        )
        object.__setattr__(self, "phase_id", phase_id)
        object.__setattr__(self, "total_energy_ev", energy)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "energy_convention", convention)


@dataclass(frozen=True)
class HullVertex:
    """Normalized host phase retained as a vertex of the lower convex envelope.

    Attributes:
        phase: Original validated `PhaseEnergy` input record.
        host_formula_units: Positive integer count of reduced non-Li host
            formula units in ``phase.counts``.
        loading: Float64 lithium loading per reduced host formula unit.
        normalized_energy_ev: Float64 energy per reduced host formula unit in
            eV.
    """

    phase: PhaseEnergy
    host_formula_units: int
    loading: float
    normalized_energy_ev: float


@dataclass(frozen=True)
class VoltagePlateau:
    """Adjacent two-phase voltage step along the lower convex envelope.

    Attributes:
        start: Lower-loading `HullVertex` endpoint.
        end: Higher-loading `HullVertex` endpoint.
        voltage_v: Signed zero-temperature insertion voltage in volts for one
            electron per inserted Li atom. Negative voltages are preserved.
    """

    start: HullVertex
    end: HullVertex
    voltage_v: float

    @property
    def delta_loading(self) -> float:
        """Return transferred lithium per reduced host formula unit."""
        return self.end.loading - self.start.loading


@dataclass(frozen=True)
class LithiumInsertionProfile:
    """Zero-temperature lithium insertion voltage profile with provenance.

    Voltages assume one electron per inserted Li atom and reflect only the
    lower convex envelope of the supplied host phases at ``0 K``. This profile
    does not imply phase completeness, temperature dependence, volume work,
    kinetics, or a mass convention for gravimetric capacity.

    Attributes:
        host_formula: Read-only reduced non-Li host stoichiometry
            (for example ``{"O": 2, "Ti": 1}``).
        reference: Original validated pure-Li `PhaseEnergy` reference record.
        hull: Vertices of the lower convex envelope in strictly increasing
            loading order.
        plateaus: Adjacent two-phase plateaus along ``hull`` in strictly
            increasing loading order and non-increasing voltage order.
        mean_voltage_v: Signed charge-weighted mean voltage in volts over
            ``[min_loading, max_loading]``. Negative values are preserved.
    """

    host_formula: Mapping[str, int]
    reference: PhaseEnergy
    hull: tuple[HullVertex, ...]
    plateaus: tuple[VoltagePlateau, ...]
    mean_voltage_v: float

    @property
    def energy_convention(self) -> str:
        """Return the common energy convention verified across all inputs."""
        return self.reference.energy_convention

    @property
    def reference_energy_per_li_ev(self) -> float:
        """Return the Li-metal chemical potential in eV per Li atom."""
        return _divide_energy(
            self.reference.total_energy_ev,
            self.reference.counts["Li"],
            "reference_energy_per_li_ev",
        )

    @property
    def min_loading(self) -> float:
        """Return the minimum sampled lithium loading per reduced host unit."""
        return self.hull[0].loading

    @property
    def max_loading(self) -> float:
        """Return the maximum sampled lithium loading per reduced host unit."""
        return self.hull[-1].loading

    @property
    def delta_loading(self) -> float:
        """Return the sampled lithium loading span per reduced host unit."""
        return self.hull[-1].loading - self.hull[0].loading


@dataclass(frozen=True)
class _Candidate:
    vertex: HullVertex
    loading_ratio: Fraction


def _validate_phase_record(phase: object, label: str) -> PhaseEnergy:
    if not isinstance(phase, PhaseEnergy):
        raise TypeError(f"{label} must be a PhaseEnergy")
    phase_id = _validate_identifier(phase.phase_id, f"{label}.phase_id")
    energy = _validate_finite_energy(phase.total_energy_ev, f"{label}.total_energy_ev")
    counts = _validate_counts(phase.counts, label)
    convention = _validate_identifier(phase.energy_convention, f"{label}.energy_convention")
    if (
        phase_id == phase.phase_id
        and type(phase.total_energy_ev) is float
        and energy == phase.total_energy_ev
        and isinstance(phase.counts, MappingProxyType)
        and counts == phase.counts
        and list(counts) == list(phase.counts)
        and convention == phase.energy_convention
    ):
        return phase
    return PhaseEnergy(phase_id, energy, counts, convention)


def _validate_lithium_reference(reference: object) -> tuple[PhaseEnergy, float]:
    ref = _validate_phase_record(reference, "lithium_reference")
    unexpected = [symbol for symbol in ref.counts if symbol != "Li"]
    if unexpected:
        listed = ", ".join(repr(symbol) for symbol in unexpected)
        raise ValueError(f"lithium_reference must contain only 'Li', found {listed}")
    li_count = ref.counts.get("Li", 0)
    if li_count <= 0:
        raise ValueError("lithium_reference must contain a positive integer 'Li' count")
    mu_li = _divide_energy(ref.total_energy_ev, li_count, "lithium_reference energy per Li")
    return ref, mu_li


def _normalize_single_phase(
    phase: PhaseEnergy,
    *,
    reference: PhaseEnergy,
) -> tuple[tuple[tuple[str, int], ...], _Candidate]:
    if phase.energy_convention != reference.energy_convention:
        raise ValueError(
            f"phase {phase.phase_id!r} energy_convention {phase.energy_convention!r} "
            f"does not match lithium_reference {reference.energy_convention!r}"
        )
    non_li = [(symbol, count) for symbol, count in phase.counts.items() if symbol != "Li"]
    if not non_li:
        raise ValueError(f"host phase {phase.phase_id!r} must include at least one non-Li atom")
    host_units = math.gcd(*(count for _, count in non_li))
    host_key = tuple(sorted((symbol, count // host_units) for symbol, count in non_li))
    loading_ratio = Fraction(phase.counts.get("Li", 0), host_units)
    loading = _fraction_to_finite_float(loading_ratio, f"phase {phase.phase_id!r} loading")
    norm_energy = _divide_energy(
        phase.total_energy_ev, host_units, f"phase {phase.phase_id!r} normalized energy"
    )
    vertex = HullVertex(
        phase=phase,
        host_formula_units=host_units,
        loading=loading,
        normalized_energy_ev=norm_energy,
    )
    return host_key, _Candidate(vertex=vertex, loading_ratio=loading_ratio)


def _normalize_host_phases(
    phases: Iterable[PhaseEnergy],
    *,
    reference: PhaseEnergy,
) -> tuple[Mapping[str, int], list[_Candidate]]:
    if isinstance(phases, (str, bytes, bytearray, Mapping, PhaseEnergy)) or not isinstance(
        phases, Iterable
    ):
        raise TypeError("phases must be an iterable of PhaseEnergy entries")

    candidates: list[_Candidate] = []
    seen_ids: set[str] = set()
    reduced_host: tuple[tuple[str, int], ...] | None = None

    for index, raw_phase in enumerate(phases):
        phase = _validate_phase_record(raw_phase, f"phases[{index}]")
        if phase.phase_id == reference.phase_id:
            raise ValueError(
                f"phase_id {phase.phase_id!r} collides with lithium_reference phase_id"
            )
        if phase.phase_id in seen_ids:
            raise ValueError(f"duplicate phase_id {phase.phase_id!r}")
        seen_ids.add(phase.phase_id)

        host_key, candidate = _normalize_single_phase(phase, reference=reference)
        if reduced_host is None:
            reduced_host = host_key
        elif host_key != reduced_host:
            raise ValueError(
                f"phase {phase.phase_id!r} has reduced non-Li host framework "
                f"{_format_formula(host_key)!r}, expected {_format_formula(reduced_host)!r}"
            )
        candidates.append(candidate)

    if len(candidates) < 2 or reduced_host is None:
        raise ValueError("at least two host phases with distinct Li loadings are required")
    return MappingProxyType(dict(reduced_host)), candidates


def _collapse_equal_loadings(candidates: list[_Candidate]) -> list[_Candidate]:
    # Sort once by exact rational loading, lowest float64 normalized energy, and unique phase_id.
    candidates.sort(
        key=lambda item: (
            item.loading_ratio,
            item.vertex.normalized_energy_ev,
            item.vertex.phase.phase_id,
        )
    )
    collapsed: list[_Candidate] = []
    for candidate in candidates:
        if not collapsed or candidate.loading_ratio != collapsed[-1].loading_ratio:
            collapsed.append(candidate)
    if len(collapsed) < 2:
        raise ValueError("at least two distinct Li loadings are required to build a profile")
    return collapsed


def _segment_slope(left: _Candidate, right: _Candidate) -> float:
    dx = _fraction_to_finite_float(right.loading_ratio - left.loading_ratio, "loading step")
    slope = (right.vertex.normalized_energy_ev - left.vertex.normalized_energy_ev) / dx
    if not math.isfinite(slope):
        raise ValueError("hull energy slope overflowed float64")
    return slope


def _lower_convex_hull(collapsed: list[_Candidate]) -> list[_Candidate]:
    hull: list[_Candidate] = []
    for candidate in collapsed:
        while len(hull) >= 2:
            if _segment_slope(hull[-1], candidate) <= _segment_slope(hull[-2], hull[-1]):
                hull.pop()
            else:
                break
        hull.append(candidate)
    return hull


def _voltage_between(left: _Candidate, right: _Candidate, mu_li: float, label: str) -> float:
    voltage = mu_li - _segment_slope(left, right)
    if not math.isfinite(voltage):
        raise ValueError(f"{label} overflowed float64")
    return 0.0 if voltage == 0.0 else voltage


def _build_plateaus(hull: list[_Candidate], mu_li: float) -> tuple[VoltagePlateau, ...]:
    return tuple(
        VoltagePlateau(
            start=hull[index].vertex,
            end=hull[index + 1].vertex,
            voltage_v=_voltage_between(hull[index], hull[index + 1], mu_li, f"plateau {index}"),
        )
        for index in range(len(hull) - 1)
    )


def compute_lithium_insertion_profile(
    phases: Iterable[PhaseEnergy],
    *,
    lithium_reference: PhaseEnergy,
) -> LithiumInsertionProfile:
    """Compute a zero-temperature Li insertion voltage profile on the CPU.

    Host phases are normalized by their reduced non-Li host formula unit count
    (greatest common divisor of non-Li integer counts), using exact rational
    stoichiometry internally to match equal loadings across scaled supercells
    while keeping all energies and voltages in float64.

    Equal loadings collapse to their lowest normalized energy with exact ties
    broken deterministically by lexicographically smallest ``phase_id``.
    Candidate phases are sorted once and the lower convex envelope is built in
    one linear pass. Collinear intermediate vertices with non-increasing
    adjacent slope are omitted from ``hull`` so adjacent plateaus stay distinct
    without labeling omitted collinear phases unstable. For one electron per
    inserted Li atom, each plateau has signed voltage
    ``V = mu_Li - (e_end - e_start) / (x_end - x_start)`` in volts, and the
    charge-weighted mean over ``[x_min, x_max]`` equals
    ``mu_Li - (e_max - e_min) / (x_max - x_min)``. Negative voltages stay
    signed.

    Caller-certified claims and model limits:
        The caller must certify that all host energies and the Li reference
        share one computational protocol under ``energy_convention``
        (functional, pseudopotentials, basis or cutoff, k-point sampling,
        Hubbard U, spin state, compatibility corrections, and eV units) and
        describe topotactic Li insertion into one fixed non-Li host with one
        electron per Li atom. This function verifies only matching
        ``energy_convention`` labels, finite values, integer counts, and
        matching reduced non-Li stoichiometry. It does not claim phase
        completeness, temperature dependence, volume work, kinetics, or a mass
        convention for gravimetric capacity.

    Args:
        phases: Iterable of `PhaseEnergy` host phases sharing one reduced
            non-Li host framework and matching ``lithium_reference`` on
            ``energy_convention``, with at least two distinct Li loadings and
            unique ``phase_id`` values.
        lithium_reference: Separate pure-Li `PhaseEnergy` reference with a
            positive integer ``"Li"`` count, finite total energy in eV, and
            matching ``energy_convention``.

    Returns:
        A `LithiumInsertionProfile` containing the reduced host stoichiometry,
        retained Li reference, lower convex hull vertices, adjacent voltage
        plateaus, and signed charge-weighted mean voltage over the sampled
        interval.

    Raises:
        TypeError: If ``lithium_reference`` is not a `PhaseEnergy`, if
            ``phases`` is not an iterable of `PhaseEnergy` entries, or if
            identifiers, energies, or atomic counts have invalid types.
        ValueError: If ``lithium_reference`` is not pure Li, if identifiers or
            energy conventions are invalid or mismatched, if phase IDs
            duplicate each other or collide with ``lithium_reference``, if host
            frameworks differ, if counts or energies are malformed or
            non-finite, if fewer than two distinct Li loadings are supplied, or
            if float64 slopes or voltages overflow.
    """
    reference, mu_li = _validate_lithium_reference(lithium_reference)
    host_formula, candidates = _normalize_host_phases(phases, reference=reference)
    collapsed = _collapse_equal_loadings(candidates)
    hull = _lower_convex_hull(collapsed)
    plateaus = _build_plateaus(hull, mu_li)
    mean_voltage_v = _voltage_between(hull[0], hull[-1], mu_li, "mean_voltage_v")
    return LithiumInsertionProfile(
        host_formula=host_formula,
        reference=reference,
        hull=tuple(item.vertex for item in hull),
        plateaus=plateaus,
        mean_voltage_v=mean_voltage_v,
    )
