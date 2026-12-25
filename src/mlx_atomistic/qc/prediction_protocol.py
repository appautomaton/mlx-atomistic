"""Frozen photophysical prediction protocol, OADF holdout validation, and mechanism selection.

Implements cryptographic protocol freezing with per-component SHA-256 tamper
detection, explicit provenance tracking for assumed and calibration-fitted rate
parameters, blind held-out optically activated delayed fluorescence (OADF)
intensity validation, parameter uncertainty sweeps, and parsimony-enforced
Bayesian information criterion (BIC) discrimination between competing 4-state
and 5-state dark-state kinetic mechanisms.

All numerical operations execute in deterministic CPU float64 with bounded
in-memory handoffs across ``photophysics``, ``oadf_inference``,
``isc_channels``, ``embedding_selection``, and ``state_tracking``.

The fingerprint covers every field of `ProtocolInputs`, and
`evaluate_frozen_oadf_holdout` reads everything except the held-out observation
from there. It does not cover:

- Whether the declared geometry, method, rates, or software revision were really
  used. These are recorded as declared.
- SAFIRe, Stokes-shift, and dark-state comparisons. They do not go through the
  frozen evaluation.
- When the held-out data became known. Freeze before that, and keep the
  fingerprint somewhere with an independent date.

To evaluate in a later session, pickle the frozen record together with its
`ProtocolInputs`. Loading validates both again, and the evaluation checks them
against each other. Only load pickle files you trust, because loading one can run
code.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from operator import index
from types import MappingProxyType
from typing import Literal

import numpy as np
from scipy.special import ndtri, stdtrit

from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import EmbeddingShell
from mlx_atomistic.qc.isc_channels import ISCChannelRates
from mlx_atomistic.qc.oadf_inference import OADFIntensityFit, fit_oadf_intensity_series
from mlx_atomistic.qc.photophysics import (
    OADFGateResult,
    PhotophysicalRates,
    SAFIReFrequencyResult,
    _as_gate_windows_f64,
    _as_real_f64_1d,
    _require_nonneg_float,
    _require_nonneg_int,
    _require_pos_float,
    _require_real_float,
    simulate_oadf_gate,
    simulate_safire_frequency_response,
)
from mlx_atomistic.qc.state_tracking import StateTrackingResult

__all__ = [
    "FrozenHoldoutReport",
    "FrozenPredictionProtocol",
    "HoldoutSettings",
    "MechanismComparisonResult",
    "MechanismHypothesis",
    "MechanismScore",
    "ParameterOrigin",
    "ParameterSensitivitySpan",
    "ProtocolInputs",
    "ProtocolIntegrityReport",
    "ProtocolInvalidatedError",
    "RateParameterEntry",
    "UncertaintySweepResult",
    "compare_dark_state_mechanisms",
    "evaluate_frozen_oadf_holdout",
    "freeze_prediction_protocol",
    "rate_entry_from_isc_channels",
    "sweep_assumed_rate_uncertainty",
    "verify_protocol_integrity",
]

ParameterOrigin = Literal[
    "ab_initio",
    "experimental_source",
    "calibration_fitted",
    "assumed",
]

_VALID_PARAMETER_ORIGINS: tuple[str, ...] = (
    "ab_initio",
    "experimental_source",
    "calibration_fitted",
    "assumed",
)

_ASSUMED_OR_FITTED_ORIGINS: frozenset[str] = frozenset({"assumed", "calibration_fitted"})

_COMPONENT_NAMES: tuple[str, ...] = (
    "geometry",
    "embedding",
    "state_map",
    "method",
    "illumination",
    "parameters",
    "budgets",
    "evaluation",
)

# Every field except the on/off switch, so a new rate needs a provenance entry too.
_PHOTOPHYSICAL_RATE_FLOAT_FIELDS: frozenset[str] = frozenset(
    f.name for f in fields(PhotophysicalRates) if f.name != "include_second_dark"
)

_HOLDOUT_LEAKAGE_REL_TOL: float = 1e-9
_GATE_WIDTH_REL_TOL: float = 1e-9
_MM_NET_CHARGE_ABS_TOL: float = 1e-6
_INT64_MAX: int = int(np.iinfo(np.int64).max)


class ProtocolInvalidatedError(RuntimeError):
    """Raised when a frozen prediction protocol is tampered, leaked, or unverified."""


def _rebuild_record(cls: type, values: dict[str, object]) -> object:
    """Rebuild a pickled or copied record through its validating constructor."""

    return cls(**values)


def _reduce_record(self: object) -> tuple[object, ...]:
    """Implement ``__reduce__`` so pickled and copied records re-run constructor validation."""

    values = {f.name: getattr(self, f.name) for f in fields(self)}  # type: ignore[arg-type]
    plain = {k: dict(v) if isinstance(v, MappingProxyType) else v for k, v in values.items()}
    return _rebuild_record, (type(self), plain)


def _canonical_float(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _require_nonblank_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = f"{name} must be a nonblank string, got {value!r}"
        raise ValueError(msg)
    return value


def _require_opt_nonblank_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _require_nonblank_str(value, name)


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        msg = f"{name} must be a bool, got {value!r}"
        raise ValueError(msg)
    return value


def _require_unit_interval_float(value: object, name: str) -> float:
    out = _require_real_float(value, name)
    if out < 0.0 or out > 1.0:
        msg = f"{name} must lie in [0.0, 1.0], got {out!r}"
        raise ValueError(msg)
    return _canonical_float(out)


def _as_int_tuple(
    values: Sequence[int] | np.ndarray,
    name: str,
    *,
    min_value: int,
    allow_empty: bool,
    require_unique: bool,
) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        msg = f"{name} must be a 1D sequence of integers, not str or bytes"
        raise ValueError(msg)
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1:
        msg = f"{name} must be a 1D sequence of integers, got shape {raw.shape}"
        raise ValueError(msg)
    if not allow_empty and raw.size == 0:
        msg = f"{name} must be nonempty"
        raise ValueError(msg)
    out: list[int] = []
    seen: set[int] = set()
    for elem in raw:
        if isinstance(elem, (bool, np.bool_)):
            msg = f"{name} must contain integers, not booleans"
            raise ValueError(msg)
        try:
            iv = index(elem)
        except TypeError as exc:
            msg = f"{name} must contain integers, got {elem!r}"
            raise ValueError(msg) from exc
        if iv < min_value:
            msg = f"{name} entries must be >= {min_value}, got {iv}"
            raise ValueError(msg)
        if iv > _INT64_MAX:
            msg = f"{name} entries must be <= {_INT64_MAX}, got {iv}"
            raise ValueError(msg)
        if require_unique:
            if iv in seen:
                msg = f"{name} must not contain duplicate entry {iv}"
                raise ValueError(msg)
            seen.add(iv)
        out.append(iv)
    return tuple(out)


def _as_geometry_f64(value: object) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        msg = "geometry_positions_bohr must be a 2D numeric array of shape (n_qm, 3)"
        raise ValueError(msg)
    if np.iscomplexobj(value):
        msg = "geometry_positions_bohr must be real-valued"
        raise ValueError(msg)
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        msg = f"geometry_positions_bohr must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 3:
        msg = (
            "geometry_positions_bohr must have shape (n_qm, 3) with n_qm >= 1, "
            f"got {arr.shape}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = "geometry_positions_bohr must contain only finite values"
        raise ValueError(msg)
    # Canonicalize -0.0 to +0.0 while preserving every nonzero bit.
    arr = np.ascontiguousarray(arr + 0.0, dtype=np.float64)
    arr.setflags(write=False)
    return arr


def _as_equal_width_nonoverlapping_gates(value: object) -> np.ndarray:
    windows = _as_gate_windows_f64(value)
    n_gates = windows.shape[0]
    order = np.lexsort((windows[:, 1], windows[:, 0]))
    ordered = windows[order]
    for idx in range(n_gates - 1):
        tol_ov = 1e-15 * max(1.0, float(ordered[idx, 1]))
        if float(ordered[idx + 1, 0]) < float(ordered[idx, 1]) - tol_ov:
            msg = "oadf_gate_windows_s must be strictly non-overlapping"
            raise ValueError(msg)
    widths = ordered[:, 1] - ordered[:, 0]
    w0 = float(widths[0])
    if bool(np.any(np.abs(widths - w0) > _GATE_WIDTH_REL_TOL * max(w0, 1e-30))):
        msg = (
            "oadf_gate_windows_s must use strictly equal-width gates for "
            "pump-off lifetime inference"
        )
        raise ValueError(msg)
    clean = np.ascontiguousarray(windows + 0.0, dtype=np.float64)
    clean.setflags(write=False)
    return clean


def _require_sha256_hex(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        msg = f"{name} must be a 64-character lowercase SHA-256 hex digest"
        raise ValueError(msg)
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        msg = f"{name} must be valid hexadecimal"
        raise ValueError(msg) from exc
    if value != value.lower():
        msg = f"{name} must be lowercase hexadecimal"
        raise ValueError(msg)
    return value


def _rates_match(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_HOLDOUT_LEAKAGE_REL_TOL, abs_tol=0.0)


def _update_bytes(hasher: hashlib._Hash, payload: bytes) -> None:
    hasher.update(struct.pack("<Q", len(payload)))
    hasher.update(payload)


def _update_str(hasher: hashlib._Hash, text: str) -> None:
    hasher.update(b"S")
    _update_bytes(hasher, text.encode("utf-8"))


def _update_opt_str(hasher: hashlib._Hash, text: str | None) -> None:
    if text is None:
        hasher.update(b"N")
    else:
        hasher.update(b"Y")
        _update_str(hasher, text)


def _update_f64(hasher: hashlib._Hash, value: float) -> None:
    clean = _canonical_float(value)
    if not math.isfinite(clean):
        msg = f"cannot hash non-finite float value {value!r}"
        raise ValueError(msg)
    hasher.update(b"F")
    hasher.update(struct.pack("<d", clean))


def _update_i64_seq(hasher: hashlib._Hash, values: Sequence[int]) -> None:
    hasher.update(b"ISEQ")
    hasher.update(struct.pack("<Q", len(values)))
    if values:
        arr = np.asarray(values, dtype="<i8")
        hasher.update(arr.tobytes())


def _update_f64_seq(hasher: hashlib._Hash, values: Sequence[float]) -> None:
    arr = np.asarray([_canonical_float(v) for v in values], dtype="<f8")
    if arr.size and not np.all(np.isfinite(arr)):
        msg = "cannot hash non-finite float sequence"
        raise ValueError(msg)
    hasher.update(b"FSEQ")
    hasher.update(struct.pack("<Q", len(values)))
    if arr.size:
        hasher.update(arr.tobytes())


def _update_f64_array(hasher: hashlib._Hash, arr: np.ndarray) -> None:
    clean = np.ascontiguousarray(np.asarray(arr, dtype="<f8") + 0.0, dtype="<f8")
    if clean.size and not np.all(np.isfinite(clean)):
        msg = "cannot hash non-finite float array"
        raise ValueError(msg)
    hasher.update(b"FARR")
    hasher.update(struct.pack("<Q", clean.ndim))
    for dim in clean.shape:
        hasher.update(struct.pack("<Q", int(dim)))
    hasher.update(clean.tobytes())


def _update_record(hasher: hashlib._Hash, record: object) -> None:
    """Hash every field of a flat dataclass, so a field added later is covered too."""

    for item in fields(record):  # type: ignore[arg-type]
        value = getattr(record, item.name)
        _update_str(hasher, item.name)
        if value is None:
            hasher.update(b"N")
        elif isinstance(value, bool):
            hasher.update(b"T" if value else b"F")
        elif isinstance(value, float):
            hasher.update(b"D")
            _update_f64(hasher, value)
        elif isinstance(value, tuple):
            hasher.update(b"S")
            _update_f64_seq(hasher, value)
        else:
            msg = f"cannot hash {item.name!r} of type {type(value).__name__}"
            raise TypeError(msg)


@dataclass(frozen=True)
class RateParameterEntry:
    """Provenanced kinetic or spectroscopic rate parameter entry.

    Enforces explicit origin labeling so assumed or calibration-fitted rates are
    tracked separately from ab-initio calculations and experimental sources.

    Attributes:
        name: Nonblank parameter identifier (matching a ``PhotophysicalRates``
            field name when swept by ``sweep_assumed_rate_uncertainty``).
        value: Finite nonnegative nominal parameter value.
        unit: Nonblank physical unit string (for example ``"s^-1"`` or
            ``"cm^2"``).
        origin: Provenance label, one of ``"ab_initio"``,
            ``"experimental_source"``, ``"calibration_fitted"``, or
            ``"assumed"``.
        uncertainty_bounds: Optional ``(low, high)`` interval satisfying
            ``0.0 <= low <= value <= high``.
        reference_note: Free-text provenance citation or justification note.
    """

    name: str
    value: float
    unit: str
    origin: ParameterOrigin
    uncertainty_bounds: tuple[float, float] | None = None
    reference_note: str = ""

    __reduce__ = _reduce_record

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_nonblank_str(self.name, "name"))
        val = _canonical_float(_require_nonneg_float(self.value, "value"))
        object.__setattr__(self, "value", val)
        object.__setattr__(self, "unit", _require_nonblank_str(self.unit, "unit"))
        if not isinstance(self.origin, str) or self.origin not in _VALID_PARAMETER_ORIGINS:
            msg = f"origin must be one of {_VALID_PARAMETER_ORIGINS}, got {self.origin!r}"
            raise ValueError(msg)
        if not isinstance(self.reference_note, str):
            msg = f"reference_note must be a string, got {type(self.reference_note).__name__}"
            raise ValueError(msg)
        if self.uncertainty_bounds is not None:
            if isinstance(self.uncertainty_bounds, (str, bytes)):
                msg = "uncertainty_bounds must be a 2-tuple of (low, high) floats"
                raise ValueError(msg)
            bounds_seq = tuple(self.uncertainty_bounds)
            if len(bounds_seq) != 2:
                msg = f"uncertainty_bounds must have length 2, got {len(bounds_seq)}"
                raise ValueError(msg)
            low = _canonical_float(_require_nonneg_float(bounds_seq[0], "uncertainty_bounds[0]"))
            high = _canonical_float(_require_nonneg_float(bounds_seq[1], "uncertainty_bounds[1]"))
            if not (0.0 <= low <= val <= high):
                msg = (
                    "uncertainty_bounds must satisfy 0.0 <= low <= value <= high, "
                    f"got low={low!r}, value={val!r}, high={high!r}"
                )
                raise ValueError(msg)
            object.__setattr__(self, "uncertainty_bounds", (low, high))

    @property
    def is_assumed_or_fitted(self) -> bool:
        """Return ``True`` when the entry originates from an assumption or calibration fit."""

        return self.origin in _ASSUMED_OR_FITTED_ORIGINS


def rate_entry_from_isc_channels(
    name: str,
    isc_rates: ISCChannelRates,
    *,
    origin: ParameterOrigin = "ab_initio",
    uncertainty_bounds: tuple[float, float] | None = None,
    reference_note: str | None = None,
) -> RateParameterEntry:
    """Create a provenanced `RateParameterEntry` from an `ISCChannelRates` result.

    Args:
        name: Parameter name in the protocol (for example ``"k_isc"``).
        isc_rates: Computed `ISCChannelRates` object from
            `compute_isc_channel_rates`.
        origin: Provenance label. Defaults to ``"ab_initio"``.
        uncertainty_bounds: Optional ``(low, high)`` bounds containing
            ``isc_rates.total_rate_s_inv``.
        reference_note: Optional citation note. When ``None``, generates a
            deterministic summary of the contributing ISC channels.

    Returns:
        Validated `RateParameterEntry` with unit ``"s^-1"``.

    Raises:
        ValueError: If ``isc_rates`` is not an `ISCChannelRates` instance or
            entry validation fails.
    """

    if not isinstance(isc_rates, ISCChannelRates):
        msg = f"isc_rates must be an ISCChannelRates instance, got {type(isc_rates).__name__}"
        raise ValueError(msg)
    if reference_note is None:
        finals = ",".join(ch.final_state for ch in isc_rates.channels)
        note = (
            f"compute_isc_channel_rates({isc_rates.initial_state} "
            f"[{isc_rates.initial_spin}] -> [{finals}])"
        )
    else:
        note = reference_note
    return RateParameterEntry(
        name=name,
        value=isc_rates.total_rate_s_inv,
        unit="s^-1",
        origin=origin,
        uncertainty_bounds=uncertainty_bounds,
        reference_note=note,
    )


@dataclass(frozen=True)
class HoldoutSettings:
    """Settings of the held-out OADF evaluation, fixed before the held-out data are known.

    Attributes:
        holdout_secondary_intensity_w_cm2: Withheld positive secondary irradiance in
            ``W cm^-2``.
        prep_primary_intensity_w_cm2: Nonnegative preparation-stage primary
            irradiance in ``W cm^-2``.
        prep_duration_s: Positive preparation duration in seconds, or ``None`` for
            the exact steady state.
        calibration_observed_rates_s_inv: Measured positive decay rates in ``s^-1``,
            one per calibration intensity. When ``None``, the rates come from
            forward `simulate_oadf_gate` traces.
        calibration_rate_standard_errors_s_inv: Positive absolute standard errors of
            the calibration rates in ``s^-1``, or ``None``.
        min_state_overlap_threshold: Minimum ``min_state_overlap`` in ``[0.0, 1.0]``
            for the state assignment to count as verified.
        detection_efficiency: Photon collection efficiency in ``(0, 1]``.
        include_stimulated_emission: Forwarded to `simulate_oadf_gate`.
        signal_floor: Nonnegative delayed-photon floor forwarded to
            `simulate_oadf_gate`.
    """

    holdout_secondary_intensity_w_cm2: float
    prep_primary_intensity_w_cm2: float
    prep_duration_s: float | None = None
    calibration_observed_rates_s_inv: tuple[float, ...] | None = None
    calibration_rate_standard_errors_s_inv: tuple[float, ...] | None = None
    min_state_overlap_threshold: float = 0.5
    detection_efficiency: float = 1.0
    include_stimulated_emission: bool = False
    signal_floor: float = 1e-12

    __reduce__ = _reduce_record

    def __post_init__(self) -> None:
        clean: dict[str, object] = {
            "holdout_secondary_intensity_w_cm2": _canonical_float(
                _require_pos_float(
                    self.holdout_secondary_intensity_w_cm2, "holdout_secondary_intensity_w_cm2"
                )
            ),
            "prep_primary_intensity_w_cm2": _canonical_float(
                _require_nonneg_float(
                    self.prep_primary_intensity_w_cm2, "prep_primary_intensity_w_cm2"
                )
            ),
            "min_state_overlap_threshold": _require_unit_interval_float(
                self.min_state_overlap_threshold, "min_state_overlap_threshold"
            ),
            "detection_efficiency": _require_pos_float(
                self.detection_efficiency, "detection_efficiency"
            ),
            "include_stimulated_emission": _require_bool(
                self.include_stimulated_emission, "include_stimulated_emission"
            ),
            "signal_floor": _canonical_float(
                _require_nonneg_float(self.signal_floor, "signal_floor")
            ),
        }
        if clean["detection_efficiency"] > 1.0:  # type: ignore[operator]
            msg = f"detection_efficiency must be in (0, 1], got {self.detection_efficiency!r}"
            raise ValueError(msg)
        if self.prep_duration_s is not None:
            clean["prep_duration_s"] = _require_pos_float(self.prep_duration_s, "prep_duration_s")
        for name in ("calibration_observed_rates_s_inv", "calibration_rate_standard_errors_s_inv"):
            raw = getattr(self, name)
            if raw is None:
                continue
            arr = _as_real_f64_1d(raw, name)
            if bool(np.any(arr <= 0.0)):
                msg = f"{name} must contain strictly positive values"
                raise ValueError(msg)
            clean[name] = tuple(float(v) for v in arr)
        for name, value in clean.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ProtocolInputs:
    """Complete pre-registered inputs defining a frozen photophysical prediction protocol.

    Attributes:
        construct_id: Nonblank construct identifier (for example
            ``"mVenus_7PNN_chainA"``).
        geometry_positions_bohr: Read-only contiguous float64 array of shape
            ``(n_qm, 3)`` holding QM nuclear coordinates in Bohr.
        atomic_numbers: Tuple of ``n_qm`` strictly positive atomic numbers.
        selected_mm_indices: Tuple of unique zero-based MM atom indices from
            `EmbeddingShell`.
        mm_net_charge: Total net charge of the selected MM field in elementary
            charge units.
        mm_field: Selected `PointChargeField`, with one row per entry of
            ``selected_mm_indices``.
        qm_charge: Total charge of the QM region in elementary charge units.
        qm_spin: Number of unpaired electrons in the QM reference state.
        state_assignment_map: Nonempty tuple of unique nonnegative matched
            target state indices from `StateTrackingResult`.
        min_state_overlap: Minimum assigned excited-state overlap in
            ``[0.0, 1.0]``.
        electronic_method: Nonblank electronic structure method name.
        orbital_basis: Nonblank orbital basis set name.
        aux_basis: Optional auxiliary RI basis set name.
        software_revision: Nonblank revision of the code that produces the
            prediction, for example a commit hash. It is recorded as declared
            and is not checked against the running code.
        primary_wavelength_nm: Primary excitation laser wavelength in nm.
        secondary_wavelength_nm: Secondary modulation laser wavelength in nm.
        oadf_gate_windows_s: Read-only contiguous float64 array of shape
            ``(n_gates, 2)`` containing strictly equal-width non-overlapping
            gate windows in seconds.
        calibration_secondary_intensities_w_cm2: Tuple of at least three
            distinct nonnegative secondary calibration intensities in
            ``W cm^-2``.
        safire_frequencies_hz: Tuple of strictly positive SAFIRe modulation
            frequencies in Hz.
        rates: Complete `PhotophysicalRates` model used by the evaluation. Its
            wavelengths must match the two above.
        rate_parameters: Tuple of uniquely named `RateParameterEntry` records.
            Every nonzero rate and cross section in ``rates`` needs an entry
            with the same name and value. Entries with other names are kept as
            notes, so a misspelled name is only reported when the real rate is
            nonzero.
        holdout_settings: `HoldoutSettings` of the held-out evaluation.
        error_budgets: Immutable mapping of budget names to strictly positive
            tolerances.
    """

    construct_id: str
    geometry_positions_bohr: np.ndarray
    atomic_numbers: tuple[int, ...]
    selected_mm_indices: tuple[int, ...]
    mm_net_charge: float
    mm_field: PointChargeField
    qm_charge: int
    qm_spin: int
    state_assignment_map: tuple[int, ...]
    min_state_overlap: float
    electronic_method: str
    orbital_basis: str
    aux_basis: str | None
    software_revision: str
    primary_wavelength_nm: float
    secondary_wavelength_nm: float
    oadf_gate_windows_s: np.ndarray
    calibration_secondary_intensities_w_cm2: tuple[float, ...]
    safire_frequencies_hz: tuple[float, ...]
    rates: PhotophysicalRates
    rate_parameters: tuple[RateParameterEntry, ...]
    holdout_settings: HoldoutSettings
    error_budgets: Mapping[str, float]

    __reduce__ = _reduce_record

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "construct_id",
            _require_nonblank_str(self.construct_id, "construct_id"),
        )
        geom = _as_geometry_f64(self.geometry_positions_bohr)
        object.__setattr__(self, "geometry_positions_bohr", geom)

        z_tuple = _as_int_tuple(
            self.atomic_numbers,
            "atomic_numbers",
            min_value=1,
            allow_empty=False,
            require_unique=False,
        )
        if len(z_tuple) != geom.shape[0]:
            msg = (
                f"atomic_numbers length ({len(z_tuple)}) must match "
                f"geometry_positions_bohr rows ({geom.shape[0]})"
            )
            raise ValueError(msg)
        object.__setattr__(self, "atomic_numbers", z_tuple)

        mm_indices = _as_int_tuple(
            self.selected_mm_indices,
            "selected_mm_indices",
            min_value=0,
            allow_empty=True,
            require_unique=True,
        )
        object.__setattr__(self, "selected_mm_indices", mm_indices)
        object.__setattr__(
            self,
            "mm_net_charge",
            _canonical_float(_require_real_float(self.mm_net_charge, "mm_net_charge")),
        )
        if not isinstance(self.mm_field, PointChargeField):
            msg = f"mm_field must be a PointChargeField, got {type(self.mm_field).__name__}"
            raise ValueError(msg)
        if self.mm_field.n_charges != len(mm_indices):
            msg = (
                f"mm_field rows ({self.mm_field.n_charges}) must match "
                f"selected_mm_indices length ({len(mm_indices)})"
            )
            raise ValueError(msg)
        try:
            field_charge = math.fsum(self.mm_field.charges)
        except OverflowError as exc:
            msg = "sum of the mm_field charges overflowed float64"
            raise ValueError(msg) from exc
        if not math.isfinite(field_charge):
            msg = f"sum of the mm_field charges must be finite, got {field_charge!r}"
            raise ValueError(msg)
        charge_diff = field_charge - self.mm_net_charge
        if not math.isfinite(charge_diff) or abs(charge_diff) > _MM_NET_CHARGE_ABS_TOL:
            msg = (
                f"mm_net_charge ({self.mm_net_charge:.12g}) must match the sum of the "
                f"mm_field charges ({field_charge:.12g}, diff={charge_diff:+.6g})"
            )
            raise ValueError(msg)
        for name, low in (("qm_charge", -_INT64_MAX), ("qm_spin", 0)):
            value = _as_int_tuple(
                (getattr(self, name),),
                name,
                min_value=low,
                allow_empty=False,
                require_unique=False,
            )[0]
            object.__setattr__(self, name, value)

        state_map = _as_int_tuple(
            self.state_assignment_map,
            "state_assignment_map",
            min_value=0,
            allow_empty=False,
            require_unique=True,
        )
        object.__setattr__(self, "state_assignment_map", state_map)
        object.__setattr__(
            self,
            "min_state_overlap",
            _require_unit_interval_float(self.min_state_overlap, "min_state_overlap"),
        )

        object.__setattr__(
            self,
            "electronic_method",
            _require_nonblank_str(self.electronic_method, "electronic_method"),
        )
        object.__setattr__(
            self,
            "orbital_basis",
            _require_nonblank_str(self.orbital_basis, "orbital_basis"),
        )
        object.__setattr__(
            self,
            "aux_basis",
            _require_opt_nonblank_str(self.aux_basis, "aux_basis"),
        )
        object.__setattr__(
            self,
            "software_revision",
            _require_nonblank_str(self.software_revision, "software_revision"),
        )
        object.__setattr__(
            self,
            "primary_wavelength_nm",
            _canonical_float(
                _require_pos_float(self.primary_wavelength_nm, "primary_wavelength_nm")
            ),
        )
        object.__setattr__(
            self,
            "secondary_wavelength_nm",
            _canonical_float(
                _require_pos_float(self.secondary_wavelength_nm, "secondary_wavelength_nm")
            ),
        )

        gates = _as_equal_width_nonoverlapping_gates(self.oadf_gate_windows_s)
        object.__setattr__(self, "oadf_gate_windows_s", gates)

        cal_arr = _as_real_f64_1d(
            self.calibration_secondary_intensities_w_cm2,
            "calibration_secondary_intensities_w_cm2",
        )
        if cal_arr.size < 3:
            msg = (
                "calibration_secondary_intensities_w_cm2 must contain at least 3 "
                f"intensities, got {cal_arr.size}"
            )
            raise ValueError(msg)
        if bool(np.any(cal_arr < 0.0)):
            msg = "calibration_secondary_intensities_w_cm2 must contain nonnegative values"
            raise ValueError(msg)
        cal_tuple = tuple(_canonical_float(float(v)) for v in cal_arr)
        for i_idx in range(len(cal_tuple)):
            for j_idx in range(i_idx + 1, len(cal_tuple)):
                if math.isclose(
                    cal_tuple[i_idx],
                    cal_tuple[j_idx],
                    rel_tol=_HOLDOUT_LEAKAGE_REL_TOL,
                    abs_tol=0.0,
                ):
                    msg = (
                        "calibration_secondary_intensities_w_cm2 must contain at least "
                        "3 distinct intensities"
                    )
                    raise ValueError(msg)
        object.__setattr__(self, "calibration_secondary_intensities_w_cm2", cal_tuple)

        freq_arr = _as_real_f64_1d(
            self.safire_frequencies_hz,
            "safire_frequencies_hz",
            allow_empty=True,
        )
        if freq_arr.size > 0 and bool(np.any(freq_arr <= 0.0)):
            msg = "safire_frequencies_hz must contain strictly positive values"
            raise ValueError(msg)
        object.__setattr__(
            self,
            "safire_frequencies_hz",
            tuple(_canonical_float(float(v)) for v in freq_arr),
        )

        if isinstance(self.rate_parameters, (str, bytes)):
            msg = "rate_parameters must be a sequence of RateParameterEntry objects"
            raise ValueError(msg)
        entries = tuple(self.rate_parameters)
        seen_names: set[str] = set()
        for entry in entries:
            if not isinstance(entry, RateParameterEntry):
                msg = (
                    "rate_parameters must contain RateParameterEntry instances, "
                    f"got {type(entry).__name__}"
                )
                raise ValueError(msg)
            if entry.name in seen_names:
                msg = f"Duplicate rate_parameters entry name {entry.name!r}"
                raise ValueError(msg)
            seen_names.add(entry.name)
        object.__setattr__(self, "rate_parameters", entries)
        self._check_rates_and_settings()

        if not isinstance(self.error_budgets, Mapping):
            msg = "error_budgets must be a mapping from budget names to positive floats"
            raise ValueError(msg)
        budgets_clean: dict[str, float] = {}
        for key, raw_val in self.error_budgets.items():
            clean_key = _require_nonblank_str(key, "error_budgets key")
            clean_val = _canonical_float(
                _require_pos_float(raw_val, f"error_budgets[{clean_key!r}]")
            )
            budgets_clean[clean_key] = clean_val
        object.__setattr__(self, "error_budgets", MappingProxyType(budgets_clean))

    def _check_rates_and_settings(self) -> None:
        """Require a consistent rate model, provenance entries, and holdout settings."""

        if not isinstance(self.rates, PhotophysicalRates):
            msg = f"rates must be a PhotophysicalRates instance, got {type(self.rates).__name__}"
            raise ValueError(msg)
        for name in ("primary_wavelength_nm", "secondary_wavelength_nm"):
            if not _rates_match(getattr(self.rates, name), getattr(self, name)):
                msg = (
                    f"PhotophysicalRates laser wavelengths do not match the protocol: {name} is "
                    f"{getattr(self.rates, name):g} nm in rates and {getattr(self, name):g} nm here"
                )
                raise ValueError(msg)
        entries = {entry.name: entry for entry in self.rate_parameters}
        for name in sorted(_PHOTOPHYSICAL_RATE_FLOAT_FIELDS):
            model_value = float(getattr(self.rates, name))
            entry = entries.get(name)
            if entry is not None and not _rates_match(model_value, entry.value):
                msg = (
                    f"PhotophysicalRates.{name} ({model_value!r}) does not match "
                    f"rate_parameters entry {name!r} ({entry.value!r})"
                )
                raise ValueError(msg)
            if entry is None and model_value != 0.0 and not name.endswith("_wavelength_nm"):
                msg = f"rate_parameters needs an entry for nonzero PhotophysicalRates.{name}"
                raise ValueError(msg)

        if not isinstance(self.holdout_settings, HoldoutSettings):
            msg = (
                "holdout_settings must be a HoldoutSettings instance, "
                f"got {type(self.holdout_settings).__name__}"
            )
            raise ValueError(msg)
        n_cal = len(self.calibration_secondary_intensities_w_cm2)
        for name in ("calibration_observed_rates_s_inv", "calibration_rate_standard_errors_s_inv"):
            series = getattr(self.holdout_settings, name)
            if series is not None and len(series) != n_cal:
                msg = f"{name} length ({len(series)}) must match calibration intensities ({n_cal})"
                raise ValueError(msg)

    @classmethod
    def from_components(
        cls,
        *,
        construct_id: str,
        geometry_positions_bohr: Sequence[Sequence[float]] | np.ndarray,
        atomic_numbers: Sequence[int] | np.ndarray,
        embedding_shell: EmbeddingShell,
        qm_charge: int,
        qm_spin: int,
        state_tracking: StateTrackingResult,
        electronic_method: str,
        orbital_basis: str,
        aux_basis: str | None,
        software_revision: str,
        primary_wavelength_nm: float,
        secondary_wavelength_nm: float,
        oadf_gate_windows_s: Sequence[tuple[float, float]] | np.ndarray,
        calibration_secondary_intensities_w_cm2: Sequence[float] | np.ndarray,
        safire_frequencies_hz: Sequence[float] | np.ndarray,
        rates: PhotophysicalRates,
        rate_parameters: Sequence[RateParameterEntry],
        holdout_settings: HoldoutSettings,
        error_budgets: Mapping[str, float],
        allow_ambiguous_state_tracking: bool = False,
    ) -> ProtocolInputs:
        """Assemble `ProtocolInputs` directly from `EmbeddingShell` and `StateTrackingResult`.

        Args:
            construct_id: Nonblank molecular construct identifier.
            geometry_positions_bohr: QM nuclear coordinates of shape ``(n_qm, 3)``
                in Bohr.
            atomic_numbers: Positive atomic numbers matching the QM coordinates.
            embedding_shell: Finite MM charge selection from
                `select_embedding_shell`. Its positions and charges are frozen too.
            qm_charge: Total charge of the QM region.
            qm_spin: Number of unpaired electrons in the QM reference state.
            state_tracking: Excited-state assignment from `match_excited_states`.
            electronic_method: Electronic structure method identifier.
            orbital_basis: Orbital basis set name.
            aux_basis: Optional auxiliary RI basis set name.
            software_revision: Declared code revision, not checked against the
                running code.
            primary_wavelength_nm: Primary laser wavelength in nm.
            secondary_wavelength_nm: Secondary laser wavelength in nm.
            oadf_gate_windows_s: Strictly equal-width non-overlapping gate
                windows in seconds.
            calibration_secondary_intensities_w_cm2: At least three distinct
                nonnegative secondary calibration intensities in ``W cm^-2``.
            safire_frequencies_hz: Strictly positive SAFIRe frequencies in Hz.
            rates: Complete `PhotophysicalRates` model used by the evaluation.
            rate_parameters: `RateParameterEntry` objects, one for every nonzero
                rate and cross section in ``rates``.
            holdout_settings: `HoldoutSettings` of the held-out evaluation.
            error_budgets: Mapping of budget names to positive tolerances.
            allow_ambiguous_state_tracking: If ``False``, reject ambiguous
                `StateTrackingResult` assignments with `ProtocolInvalidatedError`.
                Defaults to ``False``.

        Returns:
            Validated `ProtocolInputs` instance.

        Raises:
            ValueError: If component types or field constraints are invalid.
            ProtocolInvalidatedError: If ``state_tracking`` is ambiguous while
                ``allow_ambiguous_state_tracking`` is ``False``.
        """

        if not isinstance(embedding_shell, EmbeddingShell):
            msg = (
                "embedding_shell must be an EmbeddingShell instance, "
                f"got {type(embedding_shell).__name__}"
            )
            raise ValueError(msg)
        if not isinstance(state_tracking, StateTrackingResult):
            msg = (
                "state_tracking must be a StateTrackingResult instance, "
                f"got {type(state_tracking).__name__}"
            )
            raise ValueError(msg)
        allow_ambig = _require_bool(
            allow_ambiguous_state_tracking, "allow_ambiguous_state_tracking"
        )
        if not allow_ambig and state_tracking.is_ambiguous:
            msg = (
                "State tracking is ambiguous for reference states "
                f"{state_tracking.ambiguous_reference_states}"
            )
            raise ProtocolInvalidatedError(msg)
        return cls(
            construct_id=construct_id,
            geometry_positions_bohr=geometry_positions_bohr,  # type: ignore[arg-type]
            atomic_numbers=atomic_numbers,  # type: ignore[arg-type]
            selected_mm_indices=embedding_shell.selected_indices,
            mm_net_charge=embedding_shell.net_charge,
            mm_field=embedding_shell.field,
            qm_charge=qm_charge,
            qm_spin=qm_spin,
            state_assignment_map=state_tracking.reference_to_target,  # type: ignore[arg-type]
            min_state_overlap=state_tracking.min_assigned_overlap,
            electronic_method=electronic_method,
            orbital_basis=orbital_basis,
            aux_basis=aux_basis,
            software_revision=software_revision,
            primary_wavelength_nm=primary_wavelength_nm,
            secondary_wavelength_nm=secondary_wavelength_nm,
            oadf_gate_windows_s=oadf_gate_windows_s,  # type: ignore[arg-type]
            calibration_secondary_intensities_w_cm2=(
                calibration_secondary_intensities_w_cm2  # type: ignore[arg-type]
            ),
            safire_frequencies_hz=safire_frequencies_hz,  # type: ignore[arg-type]
            rates=rates,
            rate_parameters=rate_parameters,  # type: ignore[arg-type]
            holdout_settings=holdout_settings,
            error_budgets=error_budgets,
        )

    def __eq__(self, other: object) -> bool:
        """Compare two `ProtocolInputs` instances by exact value equality."""

        if not isinstance(other, ProtocolInputs):
            return NotImplemented
        return (
            self.construct_id == other.construct_id
            and np.array_equal(self.geometry_positions_bohr, other.geometry_positions_bohr)
            and self.atomic_numbers == other.atomic_numbers
            and self.selected_mm_indices == other.selected_mm_indices
            and self.mm_net_charge == other.mm_net_charge
            and self.mm_field == other.mm_field
            and self.qm_charge == other.qm_charge
            and self.qm_spin == other.qm_spin
            and self.state_assignment_map == other.state_assignment_map
            and self.min_state_overlap == other.min_state_overlap
            and self.electronic_method == other.electronic_method
            and self.orbital_basis == other.orbital_basis
            and self.aux_basis == other.aux_basis
            and self.software_revision == other.software_revision
            and self.primary_wavelength_nm == other.primary_wavelength_nm
            and self.secondary_wavelength_nm == other.secondary_wavelength_nm
            and np.array_equal(self.oadf_gate_windows_s, other.oadf_gate_windows_s)
            and self.calibration_secondary_intensities_w_cm2
            == other.calibration_secondary_intensities_w_cm2
            and self.safire_frequencies_hz == other.safire_frequencies_hz
            and self.rates == other.rates
            and self.rate_parameters == other.rate_parameters
            and self.holdout_settings == other.holdout_settings
            and dict(self.error_budgets) == dict(other.error_budgets)
        )


def _compute_component_digests(inputs: ProtocolInputs) -> dict[str, str]:
    """Compute canonical per-component and master SHA-256 digests for `ProtocolInputs`."""

    h_geom = hashlib.sha256()
    _update_str(h_geom, "protocol.component.geometry.v1")
    _update_str(h_geom, inputs.construct_id)
    _update_i64_seq(h_geom, inputs.atomic_numbers)
    _update_f64_array(h_geom, inputs.geometry_positions_bohr)

    h_emb = hashlib.sha256()
    _update_str(h_emb, "protocol.component.embedding.v2")
    _update_i64_seq(h_emb, inputs.selected_mm_indices)
    _update_f64(h_emb, inputs.mm_net_charge)
    # Adding 0.0 maps -0.0 to 0.0, as for the QM geometry.
    _update_f64_array(h_emb, inputs.mm_field.coords_bohr + 0.0)
    _update_f64_seq(h_emb, tuple(float(q) + 0.0 for q in inputs.mm_field.charges))
    h_emb.update(b"T" if inputs.mm_field.include_nuc_mm else b"F")

    h_state = hashlib.sha256()
    _update_str(h_state, "protocol.component.state_map.v1")
    _update_i64_seq(h_state, inputs.state_assignment_map)
    _update_f64(h_state, inputs.min_state_overlap)

    h_method = hashlib.sha256()
    _update_str(h_method, "protocol.component.method.v2")
    _update_str(h_method, inputs.electronic_method)
    _update_str(h_method, inputs.orbital_basis)
    _update_opt_str(h_method, inputs.aux_basis)
    _update_i64_seq(h_method, (inputs.qm_charge, inputs.qm_spin))
    _update_str(h_method, inputs.software_revision)

    h_illum = hashlib.sha256()
    _update_str(h_illum, "protocol.component.illumination.v1")
    _update_f64(h_illum, inputs.primary_wavelength_nm)
    _update_f64(h_illum, inputs.secondary_wavelength_nm)
    _update_f64_array(h_illum, inputs.oadf_gate_windows_s)
    _update_f64_seq(h_illum, inputs.calibration_secondary_intensities_w_cm2)
    _update_f64_seq(h_illum, inputs.safire_frequencies_hz)

    h_params = hashlib.sha256()
    _update_str(h_params, "protocol.component.parameters.v2")
    sorted_entries = sorted(inputs.rate_parameters, key=lambda entry: entry.name)
    h_params.update(struct.pack("<Q", len(sorted_entries)))
    for entry in sorted_entries:
        _update_str(h_params, entry.name)
        _update_f64(h_params, entry.value)
        _update_str(h_params, entry.unit)
        _update_str(h_params, entry.origin)
        if entry.uncertainty_bounds is None:
            h_params.update(b"N")
        else:
            h_params.update(b"Y")
            _update_f64(h_params, entry.uncertainty_bounds[0])
            _update_f64(h_params, entry.uncertainty_bounds[1])
        _update_str(h_params, entry.reference_note)
    _update_record(h_params, inputs.rates)

    h_budgets = hashlib.sha256()
    _update_str(h_budgets, "protocol.component.budgets.v1")
    sorted_budgets = sorted(inputs.error_budgets.items())
    h_budgets.update(struct.pack("<Q", len(sorted_budgets)))
    for key, val in sorted_budgets:
        _update_str(h_budgets, key)
        _update_f64(h_budgets, val)

    h_eval = hashlib.sha256()
    _update_str(h_eval, "protocol.component.evaluation.v1")
    _update_record(h_eval, inputs.holdout_settings)

    digests = {
        "geometry": h_geom.hexdigest(),
        "embedding": h_emb.hexdigest(),
        "state_map": h_state.hexdigest(),
        "method": h_method.hexdigest(),
        "illumination": h_illum.hexdigest(),
        "parameters": h_params.hexdigest(),
        "budgets": h_budgets.hexdigest(),
        "evaluation": h_eval.hexdigest(),
    }

    h_master = hashlib.sha256()
    _update_str(h_master, "protocol.master.v2")
    for comp in _COMPONENT_NAMES:
        _update_str(h_master, comp)
        _update_str(h_master, digests[comp])
    digests["master"] = h_master.hexdigest()
    return digests


@dataclass(frozen=True)
class FrozenPredictionProtocol:
    """Cryptographically frozen prediction protocol record.

    Attributes:
        construct_id: Molecular construct identifier.
        protocol_fingerprint: Master SHA-256 hex digest over all component
            digests.
        geometry_sha256: SHA-256 digest of construct id, atomic numbers, and
            little-endian float64 coordinates.
        embedding_sha256: SHA-256 digest of selected MM indices, net charge, and
            MM positions and charges.
        state_map_sha256: SHA-256 digest of state assignment map and minimum
            overlap.
        method_sha256: SHA-256 digest of electronic method, basis names, QM charge
            and spin, and declared software revision.
        illumination_sha256: SHA-256 digest of wavelengths, OADF gate windows,
            calibration intensities, and SAFIRe frequencies.
        parameters_sha256: SHA-256 digest of the complete rate model and the sorted
            rate parameter entries with their provenance metadata.
        budgets_sha256: SHA-256 digest of sorted pre-registered error budgets.
        calibration_secondary_intensities_w_cm2: Frozen tuple of calibration
            secondary intensities in ``W cm^-2``.
        error_budgets: Immutable mapping of pre-registered error budgets.
        parameter_origins: Immutable mapping from parameter name to its
            `ParameterOrigin` label.
        assumed_or_fitted_parameters: Sorted tuple of parameter names labeled
            ``"assumed"`` or ``"calibration_fitted"``.
        evaluation_sha256: SHA-256 digest of the holdout settings. ``None`` marks
            a record from format v1, which cannot be verified.
    """

    construct_id: str
    protocol_fingerprint: str
    geometry_sha256: str
    embedding_sha256: str
    state_map_sha256: str
    method_sha256: str
    illumination_sha256: str
    parameters_sha256: str
    budgets_sha256: str
    calibration_secondary_intensities_w_cm2: tuple[float, ...]
    error_budgets: Mapping[str, float]
    parameter_origins: Mapping[str, ParameterOrigin]
    assumed_or_fitted_parameters: tuple[str, ...]
    evaluation_sha256: str | None = None

    __reduce__ = _reduce_record

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "construct_id",
            _require_nonblank_str(self.construct_id, "construct_id"),
        )
        for field_name in (
            "protocol_fingerprint",
            "geometry_sha256",
            "embedding_sha256",
            "state_map_sha256",
            "method_sha256",
            "illumination_sha256",
            "parameters_sha256",
            "budgets_sha256",
        ):
            object.__setattr__(
                self,
                field_name,
                _require_sha256_hex(getattr(self, field_name), field_name),
            )
        if self.evaluation_sha256 is not None:
            object.__setattr__(
                self,
                "evaluation_sha256",
                _require_sha256_hex(self.evaluation_sha256, "evaluation_sha256"),
            )
        cal_arr = _as_real_f64_1d(
            self.calibration_secondary_intensities_w_cm2,
            "calibration_secondary_intensities_w_cm2",
        )
        object.__setattr__(
            self,
            "calibration_secondary_intensities_w_cm2",
            tuple(_canonical_float(float(v)) for v in cal_arr),
        )
        if not isinstance(self.error_budgets, Mapping):
            msg = "error_budgets must be a mapping"
            raise ValueError(msg)
        budgets_copy = {
            _require_nonblank_str(k, "error_budgets key"): _canonical_float(
                _require_pos_float(v, f"error_budgets[{k!r}]")
            )
            for k, v in self.error_budgets.items()
        }
        object.__setattr__(self, "error_budgets", MappingProxyType(budgets_copy))

        if not isinstance(self.parameter_origins, Mapping):
            msg = "parameter_origins must be a mapping"
            raise ValueError(msg)
        origins_copy: dict[str, ParameterOrigin] = {}
        for k, v in self.parameter_origins.items():
            clean_k = _require_nonblank_str(k, "parameter_origins key")
            if not isinstance(v, str) or v not in _VALID_PARAMETER_ORIGINS:
                msg = f"Invalid ParameterOrigin {v!r} for {clean_k!r}"
                raise ValueError(msg)
            origins_copy[clean_k] = v  # type: ignore[assignment]
        object.__setattr__(self, "parameter_origins", MappingProxyType(origins_copy))
        if isinstance(self.assumed_or_fitted_parameters, (str, bytes)):
            msg = (
                "assumed_or_fitted_parameters must be a sequence of parameter names, "
                "not str or bytes"
            )
            raise ValueError(msg)
        object.__setattr__(
            self,
            "assumed_or_fitted_parameters",
            tuple(
                _require_nonblank_str(p, "assumed_or_fitted_parameters")
                for p in self.assumed_or_fitted_parameters
            ),
        )


@dataclass(frozen=True)
class ProtocolIntegrityReport:
    """Result of verifying live `ProtocolInputs` against a `FrozenPredictionProtocol`.

    Attributes:
        valid: ``True`` if every component digest and the master fingerprint
            match exactly.
        changed_components: Tuple of component names whose digests differ from
            the frozen protocol.
        expected_fingerprint: Master SHA-256 fingerprint stored in the frozen
            protocol.
        observed_fingerprint: Master SHA-256 fingerprint recomputed from the
            live inputs.
        component_matches: Immutable mapping from each component name to a
            boolean match indicator.
    """

    valid: bool
    changed_components: tuple[str, ...]
    expected_fingerprint: str
    observed_fingerprint: str
    component_matches: Mapping[str, bool]

    __reduce__ = _reduce_record

    def __post_init__(self) -> None:
        matches = MappingProxyType(dict(self.component_matches))
        object.__setattr__(self, "component_matches", matches)


def _require_gradable_holdout(inputs: ProtocolInputs) -> None:
    """Reject inputs whose held-out evaluation could never be graded."""

    settings = inputs.holdout_settings
    if inputs.min_state_overlap < settings.min_state_overlap_threshold:
        msg = (
            f"Unverified state assignment: min_state_overlap "
            f"({inputs.min_state_overlap:.6f}) is below required threshold "
            f"({settings.min_state_overlap_threshold:.6f})"
        )
        raise ProtocolInvalidatedError(msg)

    if "oadf_holdout_rel_rate" not in inputs.error_budgets:
        msg = (
            "Protocol error_budgets must include 'oadf_holdout_rel_rate' "
            "for OADF holdout grading"
        )
        raise ProtocolInvalidatedError(msg)

    holdout_i2 = settings.holdout_secondary_intensity_w_cm2
    for cal_i2 in inputs.calibration_secondary_intensities_w_cm2:
        if _rates_match(holdout_i2, cal_i2):
            msg = (
                f"Calibration-into-holdout leakage detected: holdout intensity "
                f"{holdout_i2:g} W/cm^2 matches calibration intensity "
                f"{cal_i2:g} W/cm^2 within 1e-9 relative tolerance"
            )
            raise ProtocolInvalidatedError(msg)


def freeze_prediction_protocol(inputs: ProtocolInputs) -> FrozenPredictionProtocol:
    """Freeze `ProtocolInputs` into a tamper-evident cryptographic protocol record.

    Computes deterministic per-component SHA-256 digests and a master
    ``protocol_fingerprint`` over canonical length-prefixed UTF-8 and IEEE-754
    little-endian ``<f8`` and ``<i8`` byte representations.

    Protocols that could never be graded are rejected here, while they can still be
    corrected without losing the blind test. Whether every simulated trace resolves
    is only known after a simulation, so run `evaluate_frozen_oadf_holdout` once
    without an observation right after freezing.

    Args:
        inputs: Validated `ProtocolInputs`. Every field is covered.

    Returns:
        Immutable `FrozenPredictionProtocol` carrying all component digests,
        master fingerprint, calibration intensities, error budgets, and
        parameter provenance summary.

    Raises:
        ValueError: If ``inputs`` is not a `ProtocolInputs` instance.
        ProtocolInvalidatedError: If state assignment overlap is below its threshold,
            the held-out intensity matches a calibration intensity within ``1e-9``
            relative tolerance, or ``error_budgets`` has no
            ``"oadf_holdout_rel_rate"``.
    """

    if not isinstance(inputs, ProtocolInputs):
        msg = f"inputs must be a ProtocolInputs instance, got {type(inputs).__name__}"
        raise ValueError(msg)
    _require_gradable_holdout(inputs)
    digests = _compute_component_digests(inputs)
    origins = {entry.name: entry.origin for entry in inputs.rate_parameters}
    assumed_or_fitted = tuple(
        sorted(entry.name for entry in inputs.rate_parameters if entry.is_assumed_or_fitted)
    )
    return FrozenPredictionProtocol(
        construct_id=inputs.construct_id,
        protocol_fingerprint=digests["master"],
        geometry_sha256=digests["geometry"],
        embedding_sha256=digests["embedding"],
        state_map_sha256=digests["state_map"],
        method_sha256=digests["method"],
        illumination_sha256=digests["illumination"],
        parameters_sha256=digests["parameters"],
        budgets_sha256=digests["budgets"],
        calibration_secondary_intensities_w_cm2=inputs.calibration_secondary_intensities_w_cm2,
        error_budgets=inputs.error_budgets,
        parameter_origins=origins,
        assumed_or_fitted_parameters=assumed_or_fitted,
        evaluation_sha256=digests["evaluation"],
    )


def verify_protocol_integrity(
    frozen: FrozenPredictionProtocol,
    live_inputs: ProtocolInputs,
) -> ProtocolIntegrityReport:
    """Verify live `ProtocolInputs` against a previously frozen protocol.

    Recomputes every component SHA-256 digest from ``live_inputs`` and reports
    the exact list of mutated components. Any change to a `ProtocolInputs` field is
    detected, down to 1 ULP.

    Args:
        frozen: Previously frozen `FrozenPredictionProtocol`.
        live_inputs: Live `ProtocolInputs` to verify before blind evaluation.

    Returns:
        `ProtocolIntegrityReport` with ``valid`` flag, ``changed_components``
        tuple, fingerprints, and per-component match flags.

    Raises:
        ValueError: If ``frozen`` or ``live_inputs`` has an invalid type.
        ProtocolInvalidatedError: If ``frozen`` has no evaluation digest, as in
            format v1.
    """

    if not isinstance(frozen, FrozenPredictionProtocol):
        msg = (
            "frozen must be a FrozenPredictionProtocol instance, "
            f"got {type(frozen).__name__}"
        )
        raise ValueError(msg)
    if not isinstance(live_inputs, ProtocolInputs):
        msg = f"live_inputs must be a ProtocolInputs instance, got {type(live_inputs).__name__}"
        raise ValueError(msg)

    if frozen.evaluation_sha256 is None:
        msg = (
            f"Protocol {frozen.protocol_fingerprint[:12]} has no evaluation digest, as in format "
            "v1. That format did not record the MM field, QM charge and spin, complete rate "
            "model, holdout settings, or software revision, so the record cannot be verified. "
            "Freeze the protocol again before the held-out data are known. If they are already "
            "known, the new freeze is not blind."
        )
        raise ProtocolInvalidatedError(msg)

    live_digests = _compute_component_digests(live_inputs)
    frozen_map = {
        "geometry": frozen.geometry_sha256,
        "embedding": frozen.embedding_sha256,
        "state_map": frozen.state_map_sha256,
        "method": frozen.method_sha256,
        "illumination": frozen.illumination_sha256,
        "parameters": frozen.parameters_sha256,
        "budgets": frozen.budgets_sha256,
        "evaluation": frozen.evaluation_sha256,
    }

    matches: dict[str, bool] = {}
    changed: list[str] = []
    for comp in _COMPONENT_NAMES:
        is_match = frozen_map[comp] == live_digests[comp]
        matches[comp] = is_match
        if not is_match:
            changed.append(comp)

    expected_origins = {entry.name: entry.origin for entry in live_inputs.rate_parameters}
    expected_assumed = tuple(
        sorted(entry.name for entry in live_inputs.rate_parameters if entry.is_assumed_or_fitted)
    )
    fingerprint_match = frozen.protocol_fingerprint == live_digests["master"]
    metadata_match = (
        frozen.construct_id == live_inputs.construct_id
        and frozen.calibration_secondary_intensities_w_cm2
        == live_inputs.calibration_secondary_intensities_w_cm2
        and dict(frozen.error_budgets) == dict(live_inputs.error_budgets)
        and dict(frozen.parameter_origins) == expected_origins
        and frozen.assumed_or_fitted_parameters == expected_assumed
    )
    if not changed and (not fingerprint_match or not metadata_match):
        changed.append("protocol_fingerprint")

    valid = (len(changed) == 0) and fingerprint_match and metadata_match
    return ProtocolIntegrityReport(
        valid=valid,
        changed_components=tuple(changed),
        expected_fingerprint=frozen.protocol_fingerprint,
        observed_fingerprint=live_digests["master"],
        component_matches=matches,
    )


def _predict_rate_se_and_halfwidth(
    calibration_intensities_w_cm2: Sequence[float],
    calibration_rates_s_inv: Sequence[float],
    holdout_secondary_intensity_w_cm2: float,
    *,
    rate_standard_errors_s_inv: Sequence[float] | None,
) -> tuple[float, float]:
    """Compute exact OLS/WLS held-out rate standard error and 95% CI half-width."""

    intensity = np.asarray(calibration_intensities_w_cm2, dtype=np.float64)
    rates = np.asarray(calibration_rates_s_inv, dtype=np.float64)
    sigma = (
        None
        if rate_standard_errors_s_inv is None
        else np.asarray(rate_standard_errors_s_inv, dtype=np.float64)
    )
    scale = float(intensity.max())
    design = np.column_stack((np.ones_like(intensity), intensity / scale))
    if sigma is None:
        u, s, vt = np.linalg.svd(design, full_matrices=False)
        inverse = vt.T / s
        # Anchor residuals in shifted coordinates so large baseline offsets
        # never cancel when estimating unweighted OLS residual variance.
        anchor = float(rates[0])
        with np.errstate(over="ignore", invalid="ignore"):
            shifted = rates - anchor
        if np.all(np.isfinite(shifted)):
            residuals = shifted - u @ (u.T @ shifted)
        else:
            residuals = rates - u @ (u.T @ rates)
        noise = float(np.hypot.reduce(residuals)) / math.sqrt(rates.size - 2)
        critical = float(stdtrit(rates.size - 2, 0.975))
    else:
        weights = sigma.min() / sigma
        _, s, vt = np.linalg.svd(design * weights[:, None], full_matrices=False)
        inverse = vt.T / s
        noise = float(sigma.min())
        critical = float(ndtri(0.975))

    x_new = np.array([1.0, holdout_secondary_intensity_w_cm2 / scale], dtype=np.float64)
    se_pred = float(np.linalg.norm(inverse.T @ x_new)) * noise
    half = critical * se_pred
    return se_pred, half


@dataclass(frozen=True)
class FrozenHoldoutReport:
    """Blind held-out OADF multi-intensity validation report against a frozen protocol.

    Attributes:
        protocol_fingerprint: Verified master SHA-256 fingerprint.
        integrity: Passing `ProtocolIntegrityReport`.
        calibration_secondary_intensities_w_cm2: Calibration irradiances in
            ``W cm^-2``.
        calibration_rates_used_s_inv: Decay rates in ``s^-1`` passed to
            `fit_oadf_intensity_series`.
        calibration_simulated_rates_s_inv: Decay rates in ``s^-1`` inferred from
            forward `simulate_oadf_gate` calibration traces (``None`` only if
            external observed calibration rates were supplied and a simulated
            trace was unresolved).
        calibration_gate_results: Forward `OADFGateResult` objects for every
            calibration intensity.
        intensity_fit: Linear low-flux `OADFIntensityFit` over the calibration
            series.
        holdout_secondary_intensity_w_cm2: Withheld test secondary irradiance in
            ``W cm^-2``.
        predicted_holdout_rate_s_inv: Blind linear prediction at the held-out
            intensity in ``s^-1``.
        predicted_holdout_rate_se_s_inv: Standard error of the mean blind
            prediction at the held-out intensity in ``s^-1``.
        predicted_holdout_rate_ci95_s_inv: Two-sided 95% confidence interval
            ``(low, high)`` for the blind prediction in ``s^-1``.
        holdout_gate_result: Forward `OADFGateResult` simulated at the held-out
            intensity.
        simulated_holdout_rate_s_inv: Decay rate ``1 / tau`` from the held-out
            forward simulation in ``s^-1``.
        simulated_holdout_rel_error: Relative error between the blind prediction
            and the forward simulated held-out rate.
        holdout_observed_rate_s_inv: Optional experimental held-out decay rate
            in ``s^-1``.
        observed_holdout_rel_error: Relative error between the blind prediction
            and ``holdout_observed_rate_s_inv``, or ``None`` if not supplied.
        simulated_vs_observed_rel_error: Relative error between the forward
            simulated held-out rate and ``holdout_observed_rate_s_inv``, or
            ``None`` if not supplied.
        oadf_holdout_rel_rate_budget: Pre-registered relative error budget from
            ``frozen.error_budgets["oadf_holdout_rel_rate"]``.
        passed_error_budget: ``True`` if the primary held-out relative error
            meets ``oadf_holdout_rel_rate_budget``.
        assumed_or_fitted_parameters: Tuple of parameter names labeled
            ``"assumed"`` or ``"calibration_fitted"`` in the frozen protocol.
    """

    protocol_fingerprint: str
    integrity: ProtocolIntegrityReport
    calibration_secondary_intensities_w_cm2: tuple[float, ...]
    calibration_rates_used_s_inv: tuple[float, ...]
    calibration_simulated_rates_s_inv: tuple[float | None, ...]
    calibration_gate_results: tuple[OADFGateResult, ...]
    intensity_fit: OADFIntensityFit
    holdout_secondary_intensity_w_cm2: float
    predicted_holdout_rate_s_inv: float
    predicted_holdout_rate_se_s_inv: float
    predicted_holdout_rate_ci95_s_inv: tuple[float, float]
    holdout_gate_result: OADFGateResult
    simulated_holdout_rate_s_inv: float
    simulated_holdout_rel_error: float
    holdout_observed_rate_s_inv: float | None
    observed_holdout_rel_error: float | None
    simulated_vs_observed_rel_error: float | None
    oadf_holdout_rel_rate_budget: float
    passed_error_budget: bool
    assumed_or_fitted_parameters: tuple[str, ...]


def evaluate_frozen_oadf_holdout(
    frozen: FrozenPredictionProtocol,
    live_inputs: ProtocolInputs,
    *,
    holdout_observed_rate_s_inv: float | None = None,
) -> FrozenHoldoutReport:
    """Evaluate a blind held-out OADF intensity prediction under a frozen protocol.

    Reads the rate model and all evaluation settings from the verified
    ``live_inputs``, so the held-out observation is the only new input after the
    freeze. Simulates matched fixed-gate OADF traces across every calibration
    intensity, fits the low-flux linear rate model via `fit_oadf_intensity_series`,
    predicts the held-out decay rate and 95% confidence interval, compares against
    both the forward held-out simulation and the optional experimental observation,
    and grades against ``frozen.error_budgets["oadf_holdout_rel_rate"]``.

    Args:
        frozen: Previously frozen `FrozenPredictionProtocol`.
        live_inputs: Live `ProtocolInputs` verified against ``frozen``.
        holdout_observed_rate_s_inv: Optional experimental decay rate in ``s^-1``
            measured at the frozen held-out intensity. Without it, the result only
            shows that the model agrees with its own simulation.

    Returns:
        Frozen `FrozenHoldoutReport` summarizing verification, calibration fit,
        held-out prediction, confidence interval, errors, and budget grade.

    Raises:
        ProtocolInvalidatedError: If protocol integrity fails, the frozen record has
            no evaluation digest, state assignment overlap is below the frozen threshold, the
            held-out intensity matches a calibration intensity within ``1e-9``
            relative tolerance, or ``"oadf_holdout_rel_rate"`` is absent from
            ``frozen.error_budgets``.
        ValueError: If ``holdout_observed_rate_s_inv`` is invalid or any required
            OADF trace is unresolved.
    """

    integrity = verify_protocol_integrity(frozen, live_inputs)
    if not integrity.valid:
        changed_str = ", ".join(integrity.changed_components)
        msg = (
            "Frozen prediction protocol invalidated before held-out evaluation "
            f"(changed components: {changed_str})"
        )
        raise ProtocolInvalidatedError(msg)

    rates = live_inputs.rates
    settings = live_inputs.holdout_settings
    _require_gradable_holdout(live_inputs)
    budget = float(frozen.error_budgets["oadf_holdout_rel_rate"])
    holdout_i2 = settings.holdout_secondary_intensity_w_cm2
    cal_intensities = live_inputs.calibration_secondary_intensities_w_cm2

    obs_holdout: float | None = (
        None
        if holdout_observed_rate_s_inv is None
        else _require_pos_float(holdout_observed_rate_s_inv, "holdout_observed_rate_s_inv")
    )
    cal_obs_rates = settings.calibration_observed_rates_s_inv

    cal_gate_results: list[OADFGateResult] = []
    cal_sim_rates: list[float | None] = []
    for cal_i2 in cal_intensities:
        gate_res = simulate_oadf_gate(
            rates,
            gate_windows_s=live_inputs.oadf_gate_windows_s,
            prep_primary_intensity_w_cm2=settings.prep_primary_intensity_w_cm2,
            secondary_intensity_w_cm2=cal_i2,
            prep_duration_s=settings.prep_duration_s,
            detection_efficiency=settings.detection_efficiency,
            primary_wavelength_nm=live_inputs.primary_wavelength_nm,
            secondary_wavelength_nm=live_inputs.secondary_wavelength_nm,
            include_stimulated_emission=settings.include_stimulated_emission,
            signal_floor=settings.signal_floor,
        )
        cal_gate_results.append(gate_res)
        if gate_res.inferred_decay_lifetime_s is None:
            if cal_obs_rates is None:
                msg = (
                    f"Unresolved calibration OADF trace at secondary intensity "
                    f"{cal_i2:g} W/cm^2: inferred_decay_lifetime_s is None"
                )
                raise ValueError(msg)
            cal_sim_rates.append(None)
        else:
            cal_sim_rates.append(1.0 / gate_res.inferred_decay_lifetime_s)

    rates_for_fit: tuple[float, ...] = (
        cal_obs_rates
        if cal_obs_rates is not None
        else tuple(float(r) for r in cal_sim_rates if r is not None)
    )

    intensity_fit = fit_oadf_intensity_series(
        cal_intensities,
        rates_for_fit,
        secondary_wavelength_nm=live_inputs.secondary_wavelength_nm,
        rate_standard_errors_s_inv=settings.calibration_rate_standard_errors_s_inv,
    )
    pred_rate = intensity_fit.predict_rate_s_inv(holdout_i2)
    pred_se, pred_half = _predict_rate_se_and_halfwidth(
        cal_intensities,
        rates_for_fit,
        holdout_i2,
        rate_standard_errors_s_inv=settings.calibration_rate_standard_errors_s_inv,
    )
    pred_ci95 = (pred_rate - pred_half, pred_rate + pred_half)

    holdout_gate = simulate_oadf_gate(
        rates,
        gate_windows_s=live_inputs.oadf_gate_windows_s,
        prep_primary_intensity_w_cm2=settings.prep_primary_intensity_w_cm2,
        secondary_intensity_w_cm2=holdout_i2,
        prep_duration_s=settings.prep_duration_s,
        detection_efficiency=settings.detection_efficiency,
        primary_wavelength_nm=live_inputs.primary_wavelength_nm,
        secondary_wavelength_nm=live_inputs.secondary_wavelength_nm,
        include_stimulated_emission=settings.include_stimulated_emission,
        signal_floor=settings.signal_floor,
    )
    if holdout_gate.inferred_decay_lifetime_s is None:
        msg = (
            f"Unresolved held-out OADF simulation trace at secondary intensity "
            f"{holdout_i2:g} W/cm^2: inferred_decay_lifetime_s is None"
        )
        raise ValueError(msg)
    sim_holdout_rate = 1.0 / holdout_gate.inferred_decay_lifetime_s
    sim_rel_err = abs(pred_rate - sim_holdout_rate) / sim_holdout_rate

    if obs_holdout is not None:
        obs_rel_err: float | None = abs(pred_rate - obs_holdout) / obs_holdout
        sim_vs_obs_rel_err: float | None = abs(sim_holdout_rate - obs_holdout) / obs_holdout
        passed = obs_rel_err <= budget
    else:
        obs_rel_err = None
        sim_vs_obs_rel_err = None
        passed = sim_rel_err <= budget

    return FrozenHoldoutReport(
        protocol_fingerprint=frozen.protocol_fingerprint,
        integrity=integrity,
        calibration_secondary_intensities_w_cm2=cal_intensities,
        calibration_rates_used_s_inv=rates_for_fit,
        calibration_simulated_rates_s_inv=tuple(cal_sim_rates),
        calibration_gate_results=tuple(cal_gate_results),
        intensity_fit=intensity_fit,
        holdout_secondary_intensity_w_cm2=holdout_i2,
        predicted_holdout_rate_s_inv=pred_rate,
        predicted_holdout_rate_se_s_inv=pred_se,
        predicted_holdout_rate_ci95_s_inv=pred_ci95,
        holdout_gate_result=holdout_gate,
        simulated_holdout_rate_s_inv=sim_holdout_rate,
        simulated_holdout_rel_error=sim_rel_err,
        holdout_observed_rate_s_inv=obs_holdout,
        observed_holdout_rel_error=obs_rel_err,
        simulated_vs_observed_rel_error=sim_vs_obs_rel_err,
        oadf_holdout_rel_rate_budget=budget,
        passed_error_budget=passed,
        assumed_or_fitted_parameters=frozen.assumed_or_fitted_parameters,
    )


@dataclass(frozen=True)
class ParameterSensitivitySpan:
    """One-at-a-time sensitivity sweep result for one assumed or fitted rate parameter.

    Attributes:
        name: Rate parameter field name on `PhotophysicalRates`.
        origin: Provenance label (``"assumed"`` or ``"calibration_fitted"``).
        unit: Physical unit string.
        low_bound: Lower bound of the swept uncertainty interval.
        nominal_parameter: Nominal parameter value.
        high_bound: Upper bound of the swept uncertainty interval.
        grid_parameters: Tuple of evaluated parameter values across
            ``[low_bound, high_bound]``.
        grid_observables: Tuple of scalar observable values corresponding to
            ``grid_parameters``.
        min_observable: Minimum observable across the grid and nominal point.
        nominal_observable: Observable evaluated at nominal ``rates``.
        max_observable: Maximum observable across the grid and nominal point.
        span: Total sensitivity range ``max_observable - min_observable``.
    """

    name: str
    origin: ParameterOrigin
    unit: str
    low_bound: float
    nominal_parameter: float
    high_bound: float
    grid_parameters: tuple[float, ...]
    grid_observables: tuple[float, ...]
    min_observable: float
    nominal_observable: float
    max_observable: float
    span: float


@dataclass(frozen=True)
class UncertaintySweepResult:
    """Per-parameter and joint-corner uncertainty sweep over assumed and fitted rates.

    Attributes:
        nominal_observable: Scalar observable at nominal `PhotophysicalRates`.
        per_parameter_spans: Tuple of `ParameterSensitivitySpan` records in
            input order for every swept ``"assumed"`` or
            ``"calibration_fitted"`` entry carrying ``uncertainty_bounds``.
        spans_by_name: Immutable mapping from parameter name to its
            `ParameterSensitivitySpan`.
        joint_min_observable: Minimum observable across nominal, 1D grids, and
            all joint uncertainty-interval corners.
        joint_max_observable: Maximum observable across nominal, 1D grids, and
            all joint uncertainty-interval corners.
        joint_span: Total joint envelope ``joint_max_observable - joint_min_observable``.
        n_corner_evaluations: Number of distinct joint corner evaluations.
        min_corner_parameters: Immutable mapping of swept parameter values
            achieving ``joint_min_observable``.
        max_corner_parameters: Immutable mapping of swept parameter values
            achieving ``joint_max_observable``.
        unbounded_assumed_or_fitted: Tuple of ``"assumed"`` or
            ``"calibration_fitted"`` entry names that lacked
            ``uncertainty_bounds`` and could not be swept.
    """

    nominal_observable: float
    per_parameter_spans: tuple[ParameterSensitivitySpan, ...]
    spans_by_name: Mapping[str, ParameterSensitivitySpan]
    joint_min_observable: float
    joint_max_observable: float
    joint_span: float
    n_corner_evaluations: int
    min_corner_parameters: Mapping[str, float]
    max_corner_parameters: Mapping[str, float]
    unbounded_assumed_or_fitted: tuple[str, ...]


def sweep_assumed_rate_uncertainty(
    rates: PhotophysicalRates,
    entries: Sequence[RateParameterEntry],
    observable_fn: Callable[[PhotophysicalRates], float],
    *,
    n_grid: int = 5,
    max_joint_corners: int = 1024,
) -> UncertaintySweepResult:
    """Sweep uncertainty intervals of assumed and calibration-fitted rate parameters.

    Selects every `RateParameterEntry` in ``entries`` whose ``origin`` is
    ``"assumed"`` or ``"calibration_fitted"`` and whose ``uncertainty_bounds``
    is not ``None``. Evaluates ``observable_fn`` across an ``n_grid``-point
    one-at-a-time sweep on ``[low, high]`` for each selected parameter and
    across the Cartesian product of interval endpoints to bound joint
    sensitivity.

    Args:
        rates: Nominal `PhotophysicalRates` parameter set.
        entries: Sequence of uniquely named `RateParameterEntry` provenance
            records.
        observable_fn: Callable mapping a `PhotophysicalRates` instance to a
            finite scalar float observable.
        n_grid: Number of evenly spaced grid points per parameter sweep
            (at least ``2``). Defaults to ``5``.
        max_joint_corners: Maximum allowed Cartesian corner evaluations across
            swept parameters. Defaults to ``1024``.

    Returns:
        Frozen `UncertaintySweepResult` containing per-parameter spans, joint
        corner envelope, attaining corner parameter values, and any unbounded
        assumed or fitted parameter names.

    Raises:
        ValueError: If arguments fail validation, a swept entry does not match
            a numeric field on ``rates``, or the corner count exceeds
            ``max_joint_corners``.
    """

    if not isinstance(rates, PhotophysicalRates):
        msg = f"rates must be a PhotophysicalRates instance, got {type(rates).__name__}"
        raise ValueError(msg)
    if not callable(observable_fn):
        msg = "observable_fn must be callable"
        raise ValueError(msg)
    n_pts = _require_nonneg_int(n_grid, "n_grid")
    if n_pts < 2:
        msg = f"n_grid must be at least 2, got {n_pts}"
        raise ValueError(msg)
    corner_cap = _require_nonneg_int(max_joint_corners, "max_joint_corners")
    if corner_cap < 1:
        msg = f"max_joint_corners must be at least 1, got {corner_cap}"
        raise ValueError(msg)
    if isinstance(entries, (str, bytes)):
        msg = "entries must be a sequence of RateParameterEntry objects"
        raise ValueError(msg)

    entry_list = tuple(entries)
    seen_names: set[str] = set()
    swept: list[RateParameterEntry] = []
    unbounded: list[str] = []
    for entry in entry_list:
        if not isinstance(entry, RateParameterEntry):
            msg = (
                "entries must contain RateParameterEntry instances, "
                f"got {type(entry).__name__}"
            )
            raise ValueError(msg)
        if entry.name in seen_names:
            msg = f"Duplicate RateParameterEntry name {entry.name!r}"
            raise ValueError(msg)
        seen_names.add(entry.name)
        if entry.is_assumed_or_fitted:
            if entry.uncertainty_bounds is None:
                unbounded.append(entry.name)
            else:
                if entry.name not in _PHOTOPHYSICAL_RATE_FLOAT_FIELDS:
                    msg = (
                        f"Swept parameter {entry.name!r} is not a numeric field on "
                        "PhotophysicalRates"
                    )
                    raise ValueError(msg)
                rate_val = float(getattr(rates, entry.name))
                if not math.isclose(
                    rate_val,
                    entry.value,
                    rel_tol=_HOLDOUT_LEAKAGE_REL_TOL,
                    abs_tol=0.0,
                ):
                    msg = (
                        f"Nominal PhotophysicalRates.{entry.name} ({rate_val!r}) does not "
                        f"match RateParameterEntry.value ({entry.value!r})"
                    )
                    raise ValueError(msg)
                swept.append(entry)

    corner_choices: list[tuple[float, ...]] = []
    n_corners = 1
    for entry in swept:
        assert entry.uncertainty_bounds is not None
        low, high = entry.uncertainty_bounds
        opts = (low,) if low == high else (low, high)
        corner_choices.append(opts)
        n_corners *= len(opts)
        if n_corners > corner_cap:
            msg = (
                f"Joint uncertainty corner count ({n_corners}) exceeds "
                f"max_joint_corners ({corner_cap})"
            )
            raise ValueError(msg)

    nominal_obs = _require_real_float(observable_fn(rates), "observable_fn(rates)")
    nominal_swept_map = {entry.name: entry.value for entry in swept}

    joint_min = nominal_obs
    joint_max = nominal_obs
    min_params: dict[str, float] = dict(nominal_swept_map)
    max_params: dict[str, float] = dict(nominal_swept_map)

    spans: list[ParameterSensitivitySpan] = []
    for entry in swept:
        assert entry.uncertainty_bounds is not None
        low, high = entry.uncertainty_bounds
        grid = np.linspace(low, high, n_pts, dtype=np.float64)
        grid[0] = low
        grid[-1] = high
        grid_params = tuple(_canonical_float(float(v)) for v in grid)
        grid_obs: list[float] = []
        for val in grid_params:
            cand_rates = replace(rates, **{entry.name: val})
            obs_val = _require_real_float(
                observable_fn(cand_rates),
                f"observable_fn({entry.name}={val!r})",
            )
            grid_obs.append(obs_val)
            if obs_val < joint_min:
                joint_min = obs_val
                min_params = dict(nominal_swept_map)
                min_params[entry.name] = val
            if obs_val > joint_max:
                joint_max = obs_val
                max_params = dict(nominal_swept_map)
                max_params[entry.name] = val
        min_obs = min(min(grid_obs), nominal_obs)
        max_obs = max(max(grid_obs), nominal_obs)
        spans.append(
            ParameterSensitivitySpan(
                name=entry.name,
                origin=entry.origin,
                unit=entry.unit,
                low_bound=low,
                nominal_parameter=entry.value,
                high_bound=high,
                grid_parameters=grid_params,
                grid_observables=tuple(grid_obs),
                min_observable=min_obs,
                nominal_observable=nominal_obs,
                max_observable=max_obs,
                span=max_obs - min_obs,
            )
        )

    if swept:
        swept_names = [entry.name for entry in swept]
        for corner in itertools.product(*corner_choices):
            overrides = dict(zip(swept_names, corner, strict=True))
            cand_rates = replace(rates, **overrides)
            obs_val = _require_real_float(
                observable_fn(cand_rates),
                f"observable_fn(corner={overrides!r})",
            )
            if obs_val < joint_min:
                joint_min = obs_val
                min_params = dict(overrides)
            if obs_val > joint_max:
                joint_max = obs_val
                max_params = dict(overrides)

    return UncertaintySweepResult(
        nominal_observable=nominal_obs,
        per_parameter_spans=tuple(spans),
        spans_by_name=MappingProxyType({span.name: span for span in spans}),
        joint_min_observable=joint_min,
        joint_max_observable=joint_max,
        joint_span=joint_max - joint_min,
        n_corner_evaluations=n_corners,
        min_corner_parameters=MappingProxyType(min_params),
        max_corner_parameters=MappingProxyType(max_params),
        unbounded_assumed_or_fitted=tuple(unbounded),
    )


@dataclass(frozen=True)
class MechanismHypothesis:
    """Candidate dark-state kinetic mechanism for joint optical model selection.

    Attributes:
        name: Unique nonblank mechanism label (for example
            ``"single_triplet_T1"`` or ``"triplet_plus_photoisomer_D"``).
        rates: `PhotophysicalRates` parameter set defining the 4-state or
            5-state kinetic model.
        n_free_parameters: Nonnegative integer count of free kinetic parameters
            used in the BIC complexity penalty.
        requires_independent_structural_evidence: Tuple of nonblank descriptions
            of structural or spectroscopic measurements still required to assign
            molecular identity beyond kinetic fits.
    """

    name: str
    rates: PhotophysicalRates
    n_free_parameters: int
    requires_independent_structural_evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_nonblank_str(self.name, "name"))
        if not isinstance(self.rates, PhotophysicalRates):
            msg = f"rates must be a PhotophysicalRates instance, got {type(self.rates).__name__}"
            raise ValueError(msg)
        object.__setattr__(
            self,
            "n_free_parameters",
            _require_nonneg_int(self.n_free_parameters, "n_free_parameters"),
        )
        if isinstance(self.requires_independent_structural_evidence, (str, bytes)):
            msg = "requires_independent_structural_evidence must be a sequence of strings"
            raise ValueError(msg)
        ev_tuple = tuple(
            _require_nonblank_str(item, "requires_independent_structural_evidence item")
            for item in self.requires_independent_structural_evidence
        )
        object.__setattr__(self, "requires_independent_structural_evidence", ev_tuple)


@dataclass(frozen=True)
class MechanismScore:
    """Joint SAFIRe and held-out OADF evaluation score for one `MechanismHypothesis`.

    Attributes:
        name: Hypothesis name.
        include_second_dark: ``True`` for 5-state ``T1 + D`` models and
            ``False`` for 4-state ``T1``-only models.
        n_free_parameters: Free parameter count ``k``.
        safire_depth_sse: Normalized sum of squared residuals on SAFIRe
            modulation depths.
        safire_phase_sse: Normalized sum of squared circular residuals on SAFIRe
            phase lags in radians.
        holdout_oadf_sse: Normalized sum of squared residuals on held-out OADF
            net delayed photon counts.
        joint_normalized_sse: Sum of the three normalized SSE components.
        bic: Bayesian information criterion
            ``N_obs * log(max(SSE / N_obs, sse_floor)) + k * log(N_obs)``.
        holdout_oadf_rel_error: L2 relative error on the held-out OADF delayed
            photon trace.
        safire_result: Forward `SAFIReFrequencyResult` for this hypothesis.
        holdout_oadf_result: Forward `OADFGateResult` at the held-out condition.
        requires_independent_structural_evidence: Unverified structural or
            spectroscopic evidence retained from the hypothesis.
    """

    name: str
    include_second_dark: bool
    n_free_parameters: int
    safire_depth_sse: float
    safire_phase_sse: float
    holdout_oadf_sse: float
    joint_normalized_sse: float
    bic: float
    holdout_oadf_rel_error: float
    safire_result: SAFIReFrequencyResult
    holdout_oadf_result: OADFGateResult
    requires_independent_structural_evidence: tuple[str, ...]


@dataclass(frozen=True)
class MechanismComparisonResult:
    """Parsimony-enforced joint model selection report over competing dark-state mechanisms.

    Attributes:
        selected_mechanism: Name of the selected winning `MechanismHypothesis`.
        selected_include_second_dark: ``True`` if the selected mechanism uses a
            5-state ``T1 + D`` model, ``False`` if it uses a 4-state ``T1``
            model.
        selected_bic: BIC value of the selected mechanism.
        selected_holdout_oadf_rel_error: Held-out OADF L2 relative error of the
            selected mechanism.
        n_observations: Total number of joint observations
            ``2 * n_freq + n_gates``.
        delta_bic_threshold: Minimum BIC improvement required before a 5-state
            mechanism may displace a 4-state mechanism.
        delta_bic_four_vs_five: ``best_4state_bic - best_5state_bic`` when both
            model classes are present (positive favors 5-state), otherwise
            ``None``.
        parsimony_rejected_five_state: ``True`` when at least one 5-state
            candidate was evaluated alongside a 4-state candidate and the
            4-state model was retained by parsimony or held-out error gating.
        unverified_structural_evidence: Independent structural or spectroscopic
            evidence still required by the selected mechanism. Kinetic fitting
            alone never resolves molecular identity.
        indistinguishable_hypotheses: Names of competing hypotheses whose BIC
            lies within ``delta_bic_threshold`` of ``selected_bic``.
        scores: Tuple of `MechanismScore` records with the selected mechanism
            first and remaining candidates ordered by ascending BIC.
        scores_by_name: Immutable mapping from hypothesis name to its
            `MechanismScore`.
    """

    selected_mechanism: str
    selected_include_second_dark: bool
    selected_bic: float
    selected_holdout_oadf_rel_error: float
    n_observations: int
    delta_bic_threshold: float
    delta_bic_four_vs_five: float | None
    parsimony_rejected_five_state: bool
    unverified_structural_evidence: tuple[str, ...]
    indistinguishable_hypotheses: tuple[str, ...]
    scores: tuple[MechanismScore, ...]
    scores_by_name: Mapping[str, MechanismScore]


def _mechanism_rank_key(score: MechanismScore) -> tuple[float, int, float, float, str]:
    return (
        score.bic,
        score.n_free_parameters,
        score.holdout_oadf_rel_error,
        score.joint_normalized_sse,
        score.name,
    )


def compare_dark_state_mechanisms(
    hypotheses: Sequence[MechanismHypothesis],
    *,
    primary_intensity_w_cm2: float,
    safire_frequencies_hz: Sequence[float],
    observed_safire_depths: Sequence[float],
    observed_safire_phases_rad: Sequence[float],
    secondary_high_w_cm2: float,
    holdout_oadf_windows_s: Sequence[tuple[float, float]],
    holdout_secondary_w_cm2: float,
    observed_holdout_oadf_photons: Sequence[float],
    secondary_low_w_cm2: float = 0.0,
    safire_waveform: Literal["square", "sine"] = "square",
    safire_duty_cycle: float = 0.5,
    prep_duration_s: float | None = None,
    detection_efficiency: float = 1.0,
    delta_bic_threshold: float = 6.0,
    sse_floor: float = 1e-12,
) -> MechanismComparisonResult:
    """Compare competing 4-state and 5-state dark-state mechanisms jointly on SAFIRe and OADF.

    Evaluates every candidate hypothesis against both pump-on frequency-domain
    SAFIRe modulation depth and phase lag and held-out pump-off OADF delayed
    photon counts. Computes data-normalized joint SSE, complexity-penalized BIC
    ``N_obs * log(max(SSE / N_obs, sse_floor)) + k * log(N_obs)``, and held-out
    OADF L2 relative error.

    Enforces parsimony and structural identifiability: a 5-state
    (``include_second_dark=True``) mechanism is never preferred over a 4-state
    (``T1``-only) mechanism unless it strictly improves held-out OADF relative
    error and lowers BIC by at least ``delta_bic_threshold``. Always retains
    ``unverified_structural_evidence`` from the winning hypothesis so kinetic
    selection alone never assigns molecular identity.

    Args:
        hypotheses: Nonempty sequence of uniquely named `MechanismHypothesis`
            candidates.
        primary_intensity_w_cm2: Constant primary excitation irradiance in
            ``W cm^-2`` used for SAFIRe and OADF preparation.
        safire_frequencies_hz: Nonempty 1D sequence of strictly positive SAFIRe
            modulation frequencies in Hz.
        observed_safire_depths: Observed dimensionless SAFIRe modulation depths
            matching ``safire_frequencies_hz``.
        observed_safire_phases_rad: Observed SAFIRe phase lags in radians
            matching ``safire_frequencies_hz``.
        secondary_high_w_cm2: High-phase secondary irradiance in ``W cm^-2``
            for SAFIRe modulation.
        holdout_oadf_windows_s: Nonempty sequence of ``(t_start, t_end)`` gate
            windows in seconds for the held-out pump-off OADF evaluation.
        holdout_secondary_w_cm2: Secondary irradiance in ``W cm^-2`` for the
            held-out OADF gate evaluation.
        observed_holdout_oadf_photons: Observed net delayed photon counts
            matching ``holdout_oadf_windows_s``.
        secondary_low_w_cm2: Low-phase secondary irradiance in ``W cm^-2`` for
            SAFIRe modulation. Defaults to ``0.0``.
        safire_waveform: SAFIRe modulation waveform, ``"square"`` or
            ``"sine"``. Defaults to ``"square"``.
        safire_duty_cycle: High-phase duty cycle for ``"square"`` SAFIRe
            modulation. Defaults to ``0.5``.
        prep_duration_s: Optional positive preparation duration in seconds for
            the held-out OADF simulation. Defaults to ``None`` (steady state).
        detection_efficiency: Photon detection efficiency in ``(0, 1]``.
            Defaults to ``1.0``.
        delta_bic_threshold: Nonnegative BIC margin required for a 5-state
            mechanism to beat a 4-state mechanism. Defaults to ``6.0``.
        sse_floor: Strictly positive floor on mean normalized squared residual
            ``SSE / N_obs`` preventing ``log(0)`` and float64 roundoff bias on
            noiseless synthetic traces. Defaults to ``1e-12``.

    Returns:
        Frozen `MechanismComparisonResult` reporting the selected mechanism,
        BIC diagnostics, parsimony decision, unverified structural evidence,
        indistinguishable competitors, and full per-hypothesis scores.

    Raises:
        ValueError: If hypotheses, observed arrays, intensities, windows,
            wavelengths across hypotheses, or thresholds fail validation.
    """

    if isinstance(hypotheses, (str, bytes)):
        msg = "hypotheses must be a nonempty sequence of MechanismHypothesis objects"
        raise ValueError(msg)
    hyp_list = tuple(hypotheses)
    if len(hyp_list) < 1:
        msg = "hypotheses must contain at least one MechanismHypothesis"
        raise ValueError(msg)
    seen_names: set[str] = set()
    ref_primary_wl: float | None = None
    ref_secondary_wl: float | None = None
    for hyp in hyp_list:
        if not isinstance(hyp, MechanismHypothesis):
            msg = (
                "hypotheses must contain MechanismHypothesis instances, "
                f"got {type(hyp).__name__}"
            )
            raise ValueError(msg)
        if hyp.name in seen_names:
            msg = f"Duplicate MechanismHypothesis name {hyp.name!r}"
            raise ValueError(msg)
        seen_names.add(hyp.name)
        if ref_primary_wl is None:
            ref_primary_wl = hyp.rates.primary_wavelength_nm
            ref_secondary_wl = hyp.rates.secondary_wavelength_nm
        else:
            assert ref_secondary_wl is not None
            if not math.isclose(
                hyp.rates.primary_wavelength_nm,
                ref_primary_wl,
                rel_tol=_HOLDOUT_LEAKAGE_REL_TOL,
                abs_tol=0.0,
            ) or not math.isclose(
                hyp.rates.secondary_wavelength_nm,
                ref_secondary_wl,
                rel_tol=_HOLDOUT_LEAKAGE_REL_TOL,
                abs_tol=0.0,
            ):
                msg = (
                    f"MechanismHypothesis {hyp.name!r} laser wavelengths "
                    f"({hyp.rates.primary_wavelength_nm:g}/"
                    f"{hyp.rates.secondary_wavelength_nm:g} nm) do not match "
                    f"reference wavelengths ({ref_primary_wl:g}/{ref_secondary_wl:g} nm)"
                )
                raise ValueError(msg)

    i1 = _require_nonneg_float(primary_intensity_w_cm2, "primary_intensity_w_cm2")
    i2_high = _require_nonneg_float(secondary_high_w_cm2, "secondary_high_w_cm2")
    i2_low = _require_nonneg_float(secondary_low_w_cm2, "secondary_low_w_cm2")
    i2_holdout = _require_nonneg_float(holdout_secondary_w_cm2, "holdout_secondary_w_cm2")
    bic_thresh = _require_nonneg_float(delta_bic_threshold, "delta_bic_threshold")
    floor = _require_pos_float(sse_floor, "sse_floor")

    freqs = _as_real_f64_1d(safire_frequencies_hz, "safire_frequencies_hz")
    if bool(np.any(freqs <= 0.0)):
        msg = "safire_frequencies_hz must contain strictly positive values"
        raise ValueError(msg)
    obs_depths = _as_real_f64_1d(observed_safire_depths, "observed_safire_depths")
    obs_phases = _as_real_f64_1d(observed_safire_phases_rad, "observed_safire_phases_rad")
    if obs_depths.shape != freqs.shape or obs_phases.shape != freqs.shape:
        msg = (
            "observed_safire_depths and observed_safire_phases_rad must match "
            f"safire_frequencies_hz length ({freqs.size})"
        )
        raise ValueError(msg)

    windows = _as_gate_windows_f64(holdout_oadf_windows_s)
    obs_oadf = _as_real_f64_1d(
        observed_holdout_oadf_photons, "observed_holdout_oadf_photons"
    )
    if obs_oadf.size != windows.shape[0]:
        msg = (
            "observed_holdout_oadf_photons length "
            f"({obs_oadf.size}) must match holdout_oadf_windows_s rows ({windows.shape[0]})"
        )
        raise ValueError(msg)

    n_obs = 2 * int(freqs.size) + int(windows.shape[0])
    log_n_obs = math.log(float(n_obs))

    # Hypothesis-independent RMS scales put depth, phase, and photon counts on a
    # common dimensionless likelihood scale without favoring any candidate.
    obs_phases_wrapped = np.arctan2(np.sin(obs_phases), np.cos(obs_phases))
    depth_scale = max(float(np.sqrt(np.mean(np.square(obs_depths)))), 1e-12)
    phase_scale = max(float(np.sqrt(np.mean(np.square(obs_phases_wrapped)))), 1e-12)
    oadf_scale = max(float(np.sqrt(np.mean(np.square(obs_oadf)))), 1e-12)
    obs_oadf_norm = float(np.linalg.norm(obs_oadf))

    evaluated: list[MechanismScore] = []
    for hyp in hyp_list:
        safire_res = simulate_safire_frequency_response(
            hyp.rates,
            primary_intensity_w_cm2=i1,
            secondary_high_w_cm2=i2_high,
            secondary_low_w_cm2=i2_low,
            frequencies_hz=freqs,
            waveform=safire_waveform,
            duty_cycle=safire_duty_cycle,
            detection_efficiency=detection_efficiency,
        )
        oadf_res = simulate_oadf_gate(
            hyp.rates,
            gate_windows_s=windows,
            prep_primary_intensity_w_cm2=i1,
            secondary_intensity_w_cm2=i2_holdout,
            prep_duration_s=prep_duration_s,
            detection_efficiency=detection_efficiency,
        )

        pred_depths = np.where(
            np.isfinite(safire_res.modulation_depths),
            safire_res.modulation_depths,
            0.0,
        )
        raw_phase_diff = safire_res.phase_lags_rad - obs_phases_wrapped
        wrapped_phase_diff = np.where(
            np.isfinite(safire_res.phase_lags_rad),
            np.arctan2(np.sin(raw_phase_diff), np.cos(raw_phase_diff)),
            math.pi,
        )
        pred_oadf = oadf_res.net_delayed_photons

        r_depth = (pred_depths - obs_depths) / depth_scale
        r_phase = wrapped_phase_diff / phase_scale
        r_oadf = (pred_oadf - obs_oadf) / oadf_scale

        depth_sse = float(np.sum(np.square(r_depth)))
        phase_sse = float(np.sum(np.square(r_phase)))
        oadf_sse = float(np.sum(np.square(r_oadf)))
        joint_sse = depth_sse + phase_sse + oadf_sse

        mean_sq = max(joint_sse / float(n_obs), floor)
        bic = float(n_obs) * math.log(mean_sq) + float(hyp.n_free_parameters) * log_n_obs

        oadf_diff_norm = float(np.linalg.norm(pred_oadf - obs_oadf))
        oadf_rel_err = (
            oadf_diff_norm / obs_oadf_norm if obs_oadf_norm > 0.0 else oadf_diff_norm
        )

        evaluated.append(
            MechanismScore(
                name=hyp.name,
                include_second_dark=hyp.rates.include_second_dark,
                n_free_parameters=hyp.n_free_parameters,
                safire_depth_sse=depth_sse,
                safire_phase_sse=phase_sse,
                holdout_oadf_sse=oadf_sse,
                joint_normalized_sse=joint_sse,
                bic=bic,
                holdout_oadf_rel_error=oadf_rel_err,
                safire_result=safire_res,
                holdout_oadf_result=oadf_res,
                requires_independent_structural_evidence=(
                    hyp.requires_independent_structural_evidence
                ),
            )
        )

    four_state = [s for s in evaluated if not s.include_second_dark]
    five_state = [s for s in evaluated if s.include_second_dark]

    if four_state and five_state:
        best_4 = min(four_state, key=_mechanism_rank_key)
        best_5 = min(five_state, key=_mechanism_rank_key)
        delta_bic_4_vs_5: float | None = best_4.bic - best_5.bic
        eligible_5 = [
            s
            for s in five_state
            if (best_4.bic - s.bic) >= bic_thresh
            and s.holdout_oadf_rel_error < (best_4.holdout_oadf_rel_error - 1e-12)
        ]
        if eligible_5:
            selected = min(eligible_5, key=_mechanism_rank_key)
            parsimony_rejected = False
        else:
            selected = best_4
            parsimony_rejected = True
    elif four_state:
        selected = min(four_state, key=_mechanism_rank_key)
        delta_bic_4_vs_5 = None
        parsimony_rejected = False
    else:
        selected = min(five_state, key=_mechanism_rank_key)
        delta_bic_4_vs_5 = None
        parsimony_rejected = False

    ordered_scores = tuple(
        sorted(
            evaluated,
            key=lambda s: (0 if s.name == selected.name else 1, *_mechanism_rank_key(s)),
        )
    )
    indistinguishable = tuple(
        s.name
        for s in ordered_scores
        if s.name != selected.name
        and (s.bic == selected.bic or abs(s.bic - selected.bic) < bic_thresh)
    )

    return MechanismComparisonResult(
        selected_mechanism=selected.name,
        selected_include_second_dark=selected.include_second_dark,
        selected_bic=selected.bic,
        selected_holdout_oadf_rel_error=selected.holdout_oadf_rel_error,
        n_observations=n_obs,
        delta_bic_threshold=bic_thresh,
        delta_bic_four_vs_five=delta_bic_4_vs_5,
        parsimony_rejected_five_state=parsimony_rejected,
        unverified_structural_evidence=selected.requires_independent_structural_evidence,
        indistinguishable_hypotheses=indistinguishable,
        scores=ordered_scores,
        scores_by_name=MappingProxyType({s.name: s for s in ordered_scores}),
    )
