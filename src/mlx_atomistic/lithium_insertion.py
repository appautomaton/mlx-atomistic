"""Zero-temperature lithium insertion voltage profiles from total energies."""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Literal

__all__ = [
    "HullVertex",
    "InsertionCapacitySummary",
    "LithiumInsertionProfile",
    "MassConvention",
    "PhaseEnergy",
    "VoltagePlateau",
    "compute_lithium_insertion_capacity",
    "compute_lithium_insertion_profile",
]

MassConvention = Literal["bare_host", "max_sampled_loading", "selected_end_loading"]

_ELEMENT_SYMBOL_RE = re.compile(r"^[A-Z][a-z]?$")
_MASS_CONVENTIONS = ("bare_host", "max_sampled_loading", "selected_end_loading")
# Exact 2019 SI definitions: e = 1.602176634e-19 C, N_A = 6.02214076e23 mol^-1.
_ELEMENTARY_CHARGE_C = 1.602176634e-19
_AVOGADRO_PER_MOL = 6.02214076e23
_MAH_PER_MOL_ELECTRON = (_ELEMENTARY_CHARGE_C * _AVOGADRO_PER_MOL) / 3.6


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
class InsertionCapacitySummary:
    """Active-electrode gravimetric capacity and specific energy summary.

    Uses one electron per Li atom, exact 2019 SI constants, and one fixed molar
    mass denominator across selected plateaus. Excludes counter-electrode,
    electrolyte, inactive cell mass, volume work, kinetics, and cycling losses.

    Attributes:
        mass_convention: Denominator convention (``"bare_host"``,
            ``"max_sampled_loading"``, or ``"selected_end_loading"``).
        molar_mass_g_per_mol: Denominator mass in ``g/mol`` per reduced host.
        start_loading: Start lithium loading of the selected interval.
        end_loading: End lithium loading of the selected interval.
        delta_loading: Transferred lithium per reduced host across selected
            plateaus.
        mean_voltage_v: Signed charge-weighted mean voltage in volts.
        capacity_mah_per_g: Gravimetric capacity in ``mAh/g``.
        specific_energy_wh_per_kg: Signed specific energy in ``Wh/kg``.
        plateau_count: Number of whole plateaus included.
        voltage_window_v: Applied closed voltage window ``(min_v, max_v)``.
    """

    mass_convention: MassConvention
    molar_mass_g_per_mol: float
    start_loading: float
    end_loading: float
    delta_loading: float
    mean_voltage_v: float
    capacity_mah_per_g: float
    specific_energy_wh_per_kg: float
    plateau_count: int
    voltage_window_v: tuple[float | None, float | None]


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


def compute_lithium_insertion_capacity(
    profile: LithiumInsertionProfile,
    *,
    molar_masses_g_per_mol: Mapping[str, float],
    mass_convention: MassConvention,
    voltage_window_v: tuple[float | None, float | None] | None = None,
) -> InsertionCapacitySummary:
    """Reduce a `LithiumInsertionProfile` to active-electrode capacity and specific energy.

    Selects whole plateaus in the optional closed ``voltage_window_v`` in one
    O(1)-space pass without copying plateaus or rebuilding the hull. Uses one
    electron per Li atom, exact 2019 SI constants (``e * N_A / 3.6`` in
    ``mAh/mol``), and one fixed denominator mass under ``mass_convention``.
    Negative voltages stay signed. The highest sampled loading need not be the
    physical limit of insertion, and cell-level inactive mass is excluded.

    Args:
        profile: Existing `LithiumInsertionProfile` with consistent hull and
            plateau endpoints.
        molar_masses_g_per_mol: Mapping from canonical element symbol to
            positive finite molar mass in ``g/mol`` (making isotopes explicit).
        mass_convention: Denominator convention: ``"bare_host"``,
            ``"max_sampled_loading"``, or ``"selected_end_loading"``.
        voltage_window_v: Optional closed ``(min_v, max_v)`` interval in volts
            with ``None`` for an unbounded side, or ``None`` for all plateaus.

    Returns:
        Immutable `InsertionCapacitySummary` for the selected plateaus.

    Raises:
        TypeError: If arguments or nested profile fields have invalid types.
        ValueError: If ``mass_convention``, ``voltage_window_v``, masses, or
            hull/plateau consistency fail, no plateau is selected, or float64
            cannot represent the answer.
    """
    if not isinstance(profile, LithiumInsertionProfile):
        raise TypeError("profile must be a LithiumInsertionProfile")
    host_formula = _validate_counts(profile.host_formula, "profile.host_formula")
    if "Li" in host_formula:
        raise ValueError("profile.host_formula must contain only non-Li host elements")
    if not isinstance(mass_convention, str):
        raise TypeError("mass_convention must be a string")
    if mass_convention not in _MASS_CONVENTIONS:
        choices = ", ".join(repr(item) for item in _MASS_CONVENTIONS)
        raise ValueError(f"mass_convention must be one of {choices}, got {mass_convention!r}")
    if not isinstance(molar_masses_g_per_mol, Mapping):
        raise TypeError("molar_masses_g_per_mol must be a mapping from element symbol to g/mol")

    low_v: float | None = None
    high_v: float | None = None
    if voltage_window_v is not None:
        if not isinstance(voltage_window_v, tuple):
            raise TypeError("voltage_window_v must be a 2-tuple of (min_v, max_v) or None")
        if len(voltage_window_v) != 2:
            raise ValueError("voltage_window_v must contain exactly two bounds (min_v, max_v)")
        raw_low, raw_high = voltage_window_v
        low_v = None if raw_low is None else _validate_finite_energy(raw_low, "voltage_window_v[0]")
        high_v = (
            None if raw_high is None else _validate_finite_energy(raw_high, "voltage_window_v[1]")
        )
        if low_v is not None and high_v is not None and low_v > high_v:
            raise ValueError("voltage_window_v lower bound must not exceed upper bound")

    hull, plateaus = profile.hull, profile.plateaus
    if (
        not isinstance(hull, tuple)
        or not isinstance(plateaus, tuple)
        or not plateaus
        or len(plateaus) + 1 != len(hull)
    ):
        raise ValueError("profile.plateaus must span all adjacent vertices of profile.hull")

    selected_count = 0
    start_loading = end_loading = delta_loading = charge_voltage_sum = 0.0
    prev_voltage: float | None = None
    max_loading = 0.0

    for index, plateau in enumerate(plateaus):
        if not isinstance(plateau, VoltagePlateau):
            raise TypeError(f"profile.plateaus[{index}] must be a VoltagePlateau")
        h_start, h_end = hull[index], hull[index + 1]
        if not isinstance(h_start, HullVertex) or not isinstance(h_end, HullVertex):
            raise TypeError("profile.hull entries must be HullVertex instances")
        if plateau.start != h_start or plateau.end != h_end:
            raise ValueError(
                f"profile.plateaus[{index}] endpoints must match adjacent profile.hull vertices"
            )
        p_start = _validate_finite_energy(h_start.loading, f"profile.hull[{index}].loading")
        p_end = _validate_finite_energy(h_end.loading, f"profile.hull[{index + 1}].loading")
        p_volt = _validate_finite_energy(plateau.voltage_v, f"profile.plateaus[{index}].voltage_v")
        if p_start < 0.0 or p_end <= p_start:
            raise ValueError(
                f"profile.plateaus[{index}] must have 0 <= start.loading < end.loading"
            )
        if prev_voltage is not None and p_volt > prev_voltage:
            raise ValueError("profile.plateaus must be in non-increasing voltage order")
        prev_voltage = p_volt
        max_loading = p_end

        if (low_v is not None and p_volt < low_v) or (high_v is not None and p_volt > high_v):
            continue
        dx = p_end - p_start
        if not math.isfinite(dx) or dx <= 0.0:
            raise ValueError(f"profile.plateaus[{index}] delta_loading is invalid")
        if selected_count == 0:
            start_loading = p_start
        end_loading = p_end
        selected_count += 1
        delta_loading += dx
        charge_voltage_sum += dx * p_volt
        if not math.isfinite(delta_loading) or not math.isfinite(charge_voltage_sum):
            raise ValueError("selected insertion charge or energy overflowed float64")

    if selected_count == 0:
        raise ValueError("voltage_window_v selected no plateau")

    host_mass = 0.0
    for symbol, count in host_formula.items():
        if symbol not in molar_masses_g_per_mol:
            raise ValueError(f"missing molar mass for host element {symbol!r}")
        mass = _validate_finite_energy(molar_masses_g_per_mol[symbol], f"molar mass for {symbol!r}")
        if mass <= 0.0:
            raise ValueError(f"molar mass for {symbol!r} must be positive")
        host_mass += count * mass
        if not math.isfinite(host_mass):
            raise ValueError("host molar mass overflowed float64")

    li_mass = 0.0
    if mass_convention != "bare_host" or "Li" in molar_masses_g_per_mol:
        if "Li" not in molar_masses_g_per_mol:
            raise ValueError(
                f"missing molar mass for 'Li' required by mass_convention={mass_convention!r}"
            )
        li_mass = _validate_finite_energy(molar_masses_g_per_mol["Li"], "molar mass for 'Li'")
        if li_mass <= 0.0:
            raise ValueError("molar mass for 'Li' must be positive")

    mass_loading = (
        0.0
        if mass_convention == "bare_host"
        else max_loading
        if mass_convention == "max_sampled_loading"
        else end_loading
    )
    molar_mass = host_mass if mass_convention == "bare_host" else host_mass + mass_loading * li_mass
    if not math.isfinite(molar_mass) or molar_mass <= 0.0:
        raise ValueError("resolved molar mass cannot be represented in float64")

    mean_voltage_v = charge_voltage_sum / delta_loading
    capacity_mah_per_g = (delta_loading / molar_mass) * _MAH_PER_MOL_ELECTRON
    specific_energy_wh_per_kg = (charge_voltage_sum / molar_mass) * _MAH_PER_MOL_ELECTRON
    if (
        not math.isfinite(mean_voltage_v)
        or not math.isfinite(capacity_mah_per_g)
        or capacity_mah_per_g <= 0.0
        or not math.isfinite(specific_energy_wh_per_kg)
    ):
        raise ValueError("insertion capacity or specific energy cannot be represented in float64")

    return InsertionCapacitySummary(
        mass_convention=mass_convention,  # type: ignore[arg-type]
        molar_mass_g_per_mol=molar_mass,
        start_loading=start_loading,
        end_loading=end_loading,
        delta_loading=delta_loading,
        mean_voltage_v=0.0 if mean_voltage_v == 0.0 else mean_voltage_v,
        capacity_mah_per_g=capacity_mah_per_g,
        specific_energy_wh_per_kg=(
            0.0 if specific_energy_wh_per_kg == 0.0 else specific_energy_wh_per_kg
        ),
        plateau_count=selected_count,
        voltage_window_v=(low_v, high_v),
    )
