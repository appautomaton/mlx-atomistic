"""Candidate model applicability, paired panel grading, and quantum fallback gates."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

HARTREE_TO_EV: float = 27.211386245988
EV_TO_MEV: float = 1000.0
HARTREE_TO_MEV: float = HARTREE_TO_EV * EV_TO_MEV

ObservableKind = Literal[
    "sequence_fitness",
    "ground_energy_forces",
    "singlet_excitation",
    "singlet_excited_gradient",
    "triplet_excitation",
    "spin_orbit_coupling",
]
SplitKind = Literal["calibration", "holdout"]

_VALID_OBSERVABLES: frozenset[str] = frozenset(
    {
        "sequence_fitness",
        "ground_energy_forces",
        "singlet_excitation",
        "singlet_excited_gradient",
        "triplet_excitation",
        "spin_orbit_coupling",
    }
)
_EXCITED_SINGLET_OBSERVABLES: frozenset[str] = frozenset(
    {"singlet_excitation", "singlet_excited_gradient"}
)
_EXCITED_SHIFT_OBSERVABLES: frozenset[str] = frozenset(
    {"singlet_excitation", "singlet_excited_gradient", "triplet_excitation"}
)
_VALID_SPLITS: frozenset[str] = frozenset({"calibration", "holdout"})
_OVERLAP_UPPER_TOL: float = 1e-6

__all__ = [
    "ApplicabilityReport",
    "CANONICAL_CANDIDATE_SPECS",
    "DEFAULT_QUANTUM_FALLBACK_POLICY",
    "EV_TO_MEV",
    "FallbackDecision",
    "HARTREE_TO_EV",
    "HARTREE_TO_MEV",
    "ModelDomainSpec",
    "ObservableKind",
    "PairedShiftEvaluation",
    "PanelEvaluationResult",
    "PanelGeometryCase",
    "PanelPrediction",
    "QuantumFallbackPolicy",
    "SplitEvaluationMetrics",
    "SplitKind",
    "StateMatchRecord",
    "WeightedBlockStats",
    "check_model_applicability",
    "compute_weighted_block_stats",
    "evaluate_candidate_panel",
    "evaluate_quantum_fallback",
]


def _require_nonblank_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = f"{name} must be a nonblank string, got {value!r}"
        raise ValueError(msg)
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        msg = f"{name} must be a bool, got {value!r}"
        raise ValueError(msg)
    return value


def _require_strict_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        msg = f"{name} must be an integer, got {value!r}"
        raise ValueError(msg)
    try:
        return operator.index(value)
    except TypeError as exc:
        msg = f"{name} must be an integer, got {value!r}"
        raise ValueError(msg) from exc


def _require_observable(value: object, name: str = "observable") -> ObservableKind:
    if not isinstance(value, str) or value not in _VALID_OBSERVABLES:
        msg = f"{name} must be one of {sorted(_VALID_OBSERVABLES)}, got {value!r}"
        raise ValueError(msg)
    return value  # type: ignore[return-value]


def _require_split(value: object, name: str = "split") -> SplitKind:
    if not isinstance(value, str) or value not in _VALID_SPLITS:
        msg = f"{name} must be 'calibration' or 'holdout', got {value!r}"
        raise ValueError(msg)
    return value  # type: ignore[return-value]


def _as_cpu_f64_scalar(
    value: object,
    name: str,
    *,
    allow_nonfinite: bool = False,
) -> float:
    """Convert a real numeric host or device scalar once into a float64 Python float."""
    if value is None or isinstance(value, (bool, np.bool_, str, bytes)):
        msg = f"{name} must be a real numeric scalar, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (int, float)):
        try:
            out = float(value)
        except OverflowError as exc:
            msg = f"{name} exceeds float64 range"
            raise ValueError(msg) from exc
    else:
        try:
            raw = np.asarray(value)
        except (TypeError, ValueError) as exc:
            msg = f"{name} must be a real numeric scalar"
            raise ValueError(msg) from exc
        if raw.ndim != 0 or raw.dtype.kind not in "iuf":
            msg = (
                f"{name} must be a real numeric scalar, "
                f"got shape {raw.shape} and dtype {raw.dtype}"
            )
            raise ValueError(msg)
        with np.errstate(over="ignore"):
            out = float(np.asarray(raw, dtype=np.float64))
    if not allow_nonfinite and not math.isfinite(out):
        msg = f"{name} must be finite, got {out!r}"
        raise ValueError(msg)
    return out


def _as_cpu_f64_array(
    value: object,
    name: str,
    *,
    allow_nonfinite: bool = False,
    readonly: bool = True,
) -> np.ndarray:
    """Convert a real numeric host or device array once into a float64 NumPy buffer."""
    if value is None or isinstance(value, (bool, np.bool_, str, bytes)):
        msg = f"{name} must be a real numeric array, got {value!r}"
        raise ValueError(msg)
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        msg = f"{name} must be a real numeric array"
        raise ValueError(msg) from exc
    if raw.dtype.kind not in "iuf":
        msg = f"{name} must contain real numeric values, got dtype {raw.dtype}"
        raise ValueError(msg)
    with np.errstate(over="ignore"):
        arr = np.array(raw, dtype=np.float64, copy=True, order="C")
    if not allow_nonfinite and not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    if readonly:
        arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class ModelDomainSpec:
    """Physical and observable applicability contract for one candidate model.

    Args:
        model_name: Unique identifier for the candidate model or engine.
        supported_observables: Observables the model is qualified to supply.
        allowed_charges: Allowed integer total charges, or ``None`` for
            arbitrary integer charges.
        allowed_multiplicities: Allowed positive integer spin multiplicities,
            or ``None`` for arbitrary spin multiplicities.
        supports_electrostatic_embedding: Whether the model accepts external
            point-charge electrostatic embedding in its electronic calculation.
        identifies_excited_roots_beyond_multiplicity: Whether the model
            resolves excited states within a spin sector (such as ``S1``)
            rather than only the lowest state of each spin multiplicity.
    """

    model_name: str
    supported_observables: frozenset[ObservableKind]
    allowed_charges: tuple[int, ...] | None
    allowed_multiplicities: tuple[int, ...] | None
    supports_electrostatic_embedding: bool
    identifies_excited_roots_beyond_multiplicity: bool

    def __post_init__(self) -> None:
        _require_nonblank_str(self.model_name, "model_name")
        if not isinstance(self.supported_observables, frozenset):
            msg = "supported_observables must be a frozenset of observable names"
            raise ValueError(msg)
        for obs in self.supported_observables:
            _require_observable(obs, "supported_observables entry")

        if self.allowed_charges is not None:
            if not isinstance(self.allowed_charges, tuple):
                msg = "allowed_charges must be a tuple of integers or None"
                raise ValueError(msg)
            validated_charges = tuple(
                _require_strict_int(charge, "allowed_charges entry")
                for charge in self.allowed_charges
            )
            object.__setattr__(self, "allowed_charges", validated_charges)

        if self.allowed_multiplicities is not None:
            if not isinstance(self.allowed_multiplicities, tuple):
                msg = "allowed_multiplicities must be a tuple of positive integers or None"
                raise ValueError(msg)
            validated_mults = []
            for mult in self.allowed_multiplicities:
                mult_int = _require_strict_int(mult, "allowed_multiplicities entry")
                if mult_int < 1:
                    msg = f"allowed_multiplicities entries must be >= 1, got {mult_int}"
                    raise ValueError(msg)
                validated_mults.append(mult_int)
            object.__setattr__(self, "allowed_multiplicities", tuple(validated_mults))

        _require_bool(self.supports_electrostatic_embedding, "supports_electrostatic_embedding")
        _require_bool(
            self.identifies_excited_roots_beyond_multiplicity,
            "identifies_excited_roots_beyond_multiplicity",
        )


@dataclass(frozen=True)
class ApplicabilityReport:
    """Result of checking a candidate model against one physical query.

    Args:
        model_name: Candidate model identifier.
        observable: Requested physical observable.
        eligible: ``True`` only when zero disqualifying conditions apply.
        disqualifying_reasons: Ordered machine-readable exclusion reasons.
    """

    model_name: str
    observable: ObservableKind
    eligible: bool
    disqualifying_reasons: tuple[str, ...]


CANONICAL_CANDIDATE_SPECS: dict[str, ModelDomainSpec] = {
    "aceff2": ModelDomainSpec(
        model_name="aceff2",
        supported_observables=frozenset({"ground_energy_forces"}),
        allowed_charges=(-2, -1, 0, 1, 2),
        allowed_multiplicities=(1,),
        supports_electrostatic_embedding=False,
        identifies_excited_roots_beyond_multiplicity=False,
    ),
    "omni_p3x": ModelDomainSpec(
        model_name="omni_p3x",
        supported_observables=frozenset(
            {
                "ground_energy_forces",
                "singlet_excitation",
                "singlet_excited_gradient",
            }
        ),
        allowed_charges=(-2, -1, 0, 1, 2),
        allowed_multiplicities=(1,),
        supports_electrostatic_embedding=False,
        identifies_excited_roots_beyond_multiplicity=True,
    ),
    "uma_ground": ModelDomainSpec(
        model_name="uma_ground",
        supported_observables=frozenset({"ground_energy_forces"}),
        allowed_charges=None,
        allowed_multiplicities=None,
        supports_electrostatic_embedding=False,
        identifies_excited_roots_beyond_multiplicity=False,
    ),
    "logos_sequence": ModelDomainSpec(
        model_name="logos_sequence",
        supported_observables=frozenset({"sequence_fitness"}),
        allowed_charges=None,
        allowed_multiplicities=None,
        supports_electrostatic_embedding=False,
        identifies_excited_roots_beyond_multiplicity=False,
    ),
    "xmace_neutral_singlet": ModelDomainSpec(
        model_name="xmace_neutral_singlet",
        supported_observables=frozenset(
            {
                "ground_energy_forces",
                "singlet_excitation",
                "singlet_excited_gradient",
            }
        ),
        allowed_charges=(0,),
        allowed_multiplicities=(1,),
        supports_electrostatic_embedding=False,
        identifies_excited_roots_beyond_multiplicity=True,
    ),
    "cismace_neutral": ModelDomainSpec(
        model_name="cismace_neutral",
        supported_observables=frozenset(
            {
                "ground_energy_forces",
                "singlet_excitation",
                "singlet_excited_gradient",
                "triplet_excitation",
                "spin_orbit_coupling",
            }
        ),
        allowed_charges=(0,),
        allowed_multiplicities=(1, 3),
        supports_electrostatic_embedding=False,
        identifies_excited_roots_beyond_multiplicity=True,
    ),
    "native_ri_qc": ModelDomainSpec(
        model_name="native_ri_qc",
        supported_observables=frozenset(
            {
                "ground_energy_forces",
                "singlet_excitation",
                "singlet_excited_gradient",
                "triplet_excitation",
                "spin_orbit_coupling",
            }
        ),
        allowed_charges=None,
        allowed_multiplicities=None,
        supports_electrostatic_embedding=True,
        identifies_excited_roots_beyond_multiplicity=True,
    ),
}


def check_model_applicability(
    spec: ModelDomainSpec,
    *,
    observable: ObservableKind,
    charge: int,
    multiplicity: int,
    has_point_charges: bool = False,
    requires_excited_root_identity: bool = False,
) -> ApplicabilityReport:
    """Check whether a candidate model is physically eligible for a query.

    This check never coerces an out-of-domain model into an unsupported charge,
    spin multiplicity, embedding mode, or excited-root regime.

    Args:
        spec: Candidate model domain descriptor.
        observable: Target physical observable.
        charge: Integer molecular or active-region net charge.
        multiplicity: Positive integer spin multiplicity ``2S + 1``.
        has_point_charges: Whether external MM point charges are coupled into
            the electronic calculation.
        requires_excited_root_identity: Whether the query must identify an
            excited root beyond the lowest state of a spin multiplicity sector.

    Returns:
        Applicability report containing eligibility and all disqualifying
        reasons.

    Raises:
        ValueError: If any argument is malformed.
    """
    if not isinstance(spec, ModelDomainSpec):
        msg = f"spec must be a ModelDomainSpec, got {type(spec).__name__}"
        raise ValueError(msg)
    obs = _require_observable(observable)
    charge_int = _require_strict_int(charge, "charge")
    mult_int = _require_strict_int(multiplicity, "multiplicity")
    if mult_int < 1:
        msg = f"multiplicity must be >= 1, got {mult_int}"
        raise ValueError(msg)
    has_pc = _require_bool(has_point_charges, "has_point_charges")
    needs_excited_root = _require_bool(
        requires_excited_root_identity, "requires_excited_root_identity"
    )

    reasons: list[str] = []
    if obs not in spec.supported_observables:
        reasons.append("observable_not_supported")
    if spec.allowed_charges is not None and charge_int not in spec.allowed_charges:
        reasons.append("charge_outside_domain")
    if spec.allowed_multiplicities is not None and mult_int not in spec.allowed_multiplicities:
        reasons.append("multiplicity_outside_domain")
    if has_pc and not spec.supports_electrostatic_embedding:
        reasons.append("electrostatic_embedding_unsupported")
    if (
        needs_excited_root or obs in _EXCITED_SINGLET_OBSERVABLES
    ) and not spec.identifies_excited_roots_beyond_multiplicity:
        reasons.append("multiplicity_cannot_identify_excited_singlet")

    return ApplicabilityReport(
        model_name=spec.model_name,
        observable=obs,
        eligible=len(reasons) == 0,
        disqualifying_reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class WeightedBlockStats:
    """Weighted mean and block-averaged standard error preserving sample weights.

    Args:
        mean: Exact sampling-weighted mean across all observations.
        block_variance: Unbiased reliability-weighted variance across block
            means, or ``None`` when fewer than two blocks carry resolvable weight.
        standard_error: Weighted block standard error of the grand mean, or
            ``None`` when fewer than two blocks carry resolvable weight. Check
            ``effective_blocks`` before relying on it, because one dominant block
            leaves too little information for a meaningful error estimate.
        n_observations: Number of input observations.
        n_blocks: Number of contiguous blocks formed.
        effective_blocks: Kish effective block count ``(sum W_b)^2 / sum W_b^2``.
        total_weight: Sum of all observation weights.
    """

    mean: float
    block_variance: float | None
    standard_error: float | None
    n_observations: int
    n_blocks: int
    effective_blocks: float
    total_weight: float


def compute_weighted_block_stats(
    values: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    block_size: int = 1,
) -> WeightedBlockStats:
    """Compute a sampling-weighted mean and block standard error in float64.

    Observations are partitioned in order into contiguous blocks of length
    ``block_size`` (keeping any trailing partial block with its exact combined
    weight so the weighted grand mean of block means matches the full-sample
    weighted mean). With normalized block weights ``p_b = W_b / sum(W_c)`` and
    Kish effective block count ``K_eff = 1 / sum(p_b^2)``, the unbiased
    reliability-weighted block variance is
    ``s_w^2 = sum(p_b * (x_b - mean)^2) / (1 - sum(p_b^2))`` and the standard
    error of the weighted grand mean is ``sqrt(s_w^2 / K_eff)``.

    Args:
        values: One-dimensional finite real observations.
        weights: Strictly positive finite sampling weights matching ``values``.
        block_size: Positive integer number of consecutive observations per
            block.

    Returns:
        Weighted mean, block variance, standard error, and block counts.

    Raises:
        ValueError: If inputs are empty, mismatched, nonfinite, or have
            nonpositive weights or block size.
    """
    bsize = _require_strict_int(block_size, "block_size")
    if bsize < 1:
        msg = f"block_size must be >= 1, got {bsize}"
        raise ValueError(msg)

    vals = _as_cpu_f64_array(values, "values", readonly=False)
    wts = _as_cpu_f64_array(weights, "weights", readonly=False)
    if vals.ndim != 1 or wts.ndim != 1 or vals.size != wts.size or vals.size == 0:
        msg = "values and weights must be non-empty 1D arrays of identical length"
        raise ValueError(msg)
    if np.any(wts <= 0.0):
        msg = "weights must be strictly positive"
        raise ValueError(msg)

    n_obs = int(vals.size)
    block_means_list: list[float] = []
    block_weights_list: list[float] = []
    for start in range(0, n_obs, bsize):
        end = min(start + bsize, n_obs)
        w_slice = wts[start:end]
        v_slice = vals[start:end]
        w_max = float(np.max(w_slice))
        w_rel = w_slice / w_max
        w_rel_sum = math.fsum(w_rel.tolist())
        try:
            w_block = math.fsum(w_slice.tolist())
        except OverflowError as exc:
            msg = "block weight sum must be finite and positive"
            raise ValueError(msg) from exc
        if not math.isfinite(w_block) or w_block <= 0.0:
            msg = "block weight sum must be finite and positive"
            raise ValueError(msg)
        v_anchor = float(v_slice[int(np.argmax(w_rel))])
        with np.errstate(over="ignore", invalid="ignore"):
            v_shifted = v_slice - v_anchor
        if np.all(np.isfinite(v_shifted)):
            try:
                weighted_shift = math.fsum((w_rel * v_shifted).tolist())
            except OverflowError as exc:
                msg = "weighted observation sum overflowed float64"
                raise ValueError(msg) from exc
            block_mean = v_anchor + weighted_shift / w_rel_sum
        else:
            try:
                weighted_sum = math.fsum((w_rel * v_slice).tolist())
            except OverflowError as exc:
                msg = "weighted observation sum overflowed float64"
                raise ValueError(msg) from exc
            block_mean = weighted_sum / w_rel_sum
        if not math.isfinite(block_mean):
            msg = "weighted observation sum overflowed float64"
            raise ValueError(msg)
        block_means_list.append(block_mean)
        block_weights_list.append(w_block)

    try:
        total_weight = math.fsum(block_weights_list)
    except OverflowError as exc:
        msg = "total weight must be finite and positive"
        raise ValueError(msg) from exc
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        msg = "total weight must be finite and positive"
        raise ValueError(msg)

    block_means = np.asarray(block_means_list, dtype=np.float64)
    block_weights = np.asarray(block_weights_list, dtype=np.float64)
    norm_weights = block_weights / total_weight

    k_max = int(np.argmax(norm_weights))
    mean_anchor = float(block_means[k_max])
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = block_means - mean_anchor
    use_shifted = bool(np.all(np.isfinite(shifted)))
    mean_shift = 0.0
    if use_shifted:
        try:
            mean_shift = math.fsum((norm_weights * shifted).tolist())
        except OverflowError as exc:
            msg = "weighted grand mean overflowed float64"
            raise ValueError(msg) from exc
        grand_mean = mean_anchor + mean_shift
    else:
        try:
            grand_mean = math.fsum((norm_weights * block_means).tolist())
        except OverflowError as exc:
            msg = "weighted grand mean overflowed float64"
            raise ValueError(msg) from exc
    if not math.isfinite(grand_mean):
        msg = "weighted grand mean overflowed float64"
        raise ValueError(msg)

    sum_p2 = math.fsum((norm_weights * norm_weights).tolist())
    effective_blocks = 1.0 / sum_p2
    n_blocks = len(block_means_list)

    p_max = float(norm_weights[k_max])
    other_weights = norm_weights[np.arange(n_blocks) != k_max]
    denom = math.fsum((other_weights * (1.0 + p_max - other_weights)).tolist())
    if n_blocks < 2 or denom <= 0.0 or not math.isfinite(denom):
        return WeightedBlockStats(
            mean=float(grand_mean),
            block_variance=None,
            standard_error=None,
            n_observations=n_obs,
            n_blocks=n_blocks,
            effective_blocks=float(effective_blocks),
            total_weight=float(total_weight),
        )

    with np.errstate(over="ignore", invalid="ignore"):
        deviations = (shifted - mean_shift) if use_shifted else (block_means - grand_mean)
        sq_terms = norm_weights * deviations * deviations
    if not np.all(np.isfinite(sq_terms)):
        msg = "weighted block variance overflowed float64"
        raise ValueError(msg)
    try:
        weighted_sq_dev = math.fsum(sq_terms.tolist())
    except OverflowError as exc:
        msg = "weighted block variance overflowed float64"
        raise ValueError(msg) from exc
    if not math.isfinite(weighted_sq_dev):
        msg = "weighted block variance overflowed float64"
        raise ValueError(msg)

    block_var = max(0.0, weighted_sq_dev / denom)
    if not math.isfinite(block_var):
        msg = "weighted block variance overflowed float64"
        raise ValueError(msg)
    se = math.sqrt(max(0.0, block_var * sum_p2))
    return WeightedBlockStats(
        mean=float(grand_mean),
        block_variance=float(block_var),
        standard_error=float(se),
        n_observations=n_obs,
        n_blocks=n_blocks,
        effective_blocks=float(effective_blocks),
        total_weight=float(total_weight),
    )


@dataclass(frozen=True)
class PanelGeometryCase:
    """Reference geometry record in a small-panel evaluation set.

    Args:
        case_id: Unique identifier for this geometry within the panel.
        split: Dataset split, either ``"calibration"`` or ``"holdout"``.
        variant_group: Construct or condition label such as ``"wt_7pnn"`` or
            ``"h148s_7pnn"``.
        pair_id: Optional identifier linking two matched geometries within the
            same split (for example S0-relaxed vs S1-relaxed or parent vs
            variant).
        charge: Integer net charge of the evaluated region.
        multiplicity: Positive integer spin multiplicity ``2S + 1``.
        has_point_charges: Whether external MM point charges are active for
            this case.
        ref_energy_ev: Optional reference energy in eV.
        ref_forces_ev_ang: Optional reference atomic forces of shape
            ``(n_atoms, 3)`` in eV/Angstrom.
        ref_excitation_energies_ev: Optional 1D reference vertical excitation
            energies in eV.
        ref_oscillator_strengths: Optional 1D nonnegative reference oscillator
            strengths matching ``ref_excitation_energies_ev``.
        weight: Strictly positive Boltzmann or cluster sampling weight.
    """

    case_id: str
    split: SplitKind
    variant_group: str
    pair_id: str | None = None
    charge: int = 0
    multiplicity: int = 1
    has_point_charges: bool = False
    ref_energy_ev: float | None = None
    ref_forces_ev_ang: np.ndarray | None = None
    ref_excitation_energies_ev: np.ndarray | None = None
    ref_oscillator_strengths: np.ndarray | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        _require_nonblank_str(self.case_id, "case_id")
        _require_split(self.split)
        _require_nonblank_str(self.variant_group, "variant_group")
        if self.pair_id is not None:
            _require_nonblank_str(self.pair_id, "pair_id")

        charge_int = _require_strict_int(self.charge, "charge")
        object.__setattr__(self, "charge", charge_int)
        mult_int = _require_strict_int(self.multiplicity, "multiplicity")
        if mult_int < 1:
            msg = f"multiplicity must be >= 1, got {mult_int}"
            raise ValueError(msg)
        object.__setattr__(self, "multiplicity", mult_int)
        _require_bool(self.has_point_charges, "has_point_charges")

        weight_val = _as_cpu_f64_scalar(self.weight, "weight")
        if weight_val <= 0.0:
            msg = f"weight must be strictly positive, got {weight_val}"
            raise ValueError(msg)
        object.__setattr__(self, "weight", weight_val)

        if self.ref_energy_ev is not None:
            object.__setattr__(
                self, "ref_energy_ev", _as_cpu_f64_scalar(self.ref_energy_ev, "ref_energy_ev")
            )

        if self.ref_forces_ev_ang is not None:
            forces = _as_cpu_f64_array(self.ref_forces_ev_ang, "ref_forces_ev_ang")
            if forces.ndim != 2 or forces.shape[1] != 3 or forces.shape[0] == 0:
                msg = (
                    "ref_forces_ev_ang must have shape (n_atoms, 3) with n_atoms >= 1, "
                    f"got {forces.shape}"
                )
                raise ValueError(msg)
            object.__setattr__(self, "ref_forces_ev_ang", forces)

        ref_exc: np.ndarray | None = None
        if self.ref_excitation_energies_ev is not None:
            ref_exc = _as_cpu_f64_array(
                self.ref_excitation_energies_ev, "ref_excitation_energies_ev"
            )
            if ref_exc.ndim != 1 or ref_exc.size == 0:
                msg = (
                    "ref_excitation_energies_ev must be a non-empty 1D array, "
                    f"got shape {ref_exc.shape}"
                )
                raise ValueError(msg)
            object.__setattr__(self, "ref_excitation_energies_ev", ref_exc)

        if self.ref_oscillator_strengths is not None:
            ref_osc = _as_cpu_f64_array(
                self.ref_oscillator_strengths, "ref_oscillator_strengths"
            )
            if ref_osc.ndim != 1 or ref_osc.size == 0:
                msg = (
                    "ref_oscillator_strengths must be a non-empty 1D array, "
                    f"got shape {ref_osc.shape}"
                )
                raise ValueError(msg)
            if np.any(ref_osc < 0.0):
                msg = "ref_oscillator_strengths must be nonnegative"
                raise ValueError(msg)
            if ref_exc is not None and ref_osc.size != ref_exc.size:
                msg = (
                    "ref_oscillator_strengths length must match ref_excitation_energies_ev "
                    f"({ref_osc.size} != {ref_exc.size})"
                )
                raise ValueError(msg)
            object.__setattr__(self, "ref_oscillator_strengths", ref_osc)


@dataclass(frozen=True)
class PanelPrediction:
    """Candidate model prediction for one reference geometry case.

    Host or device arrays and scalars (NumPy or MLX) are converted once at this
    boundary into CPU float64 values.

    Args:
        case_id: Reference geometry identifier matching a ``PanelGeometryCase``.
        pred_energy_ev: Optional predicted energy in eV.
        pred_forces_ev_ang: Optional predicted atomic forces of shape
            ``(n_atoms, 3)`` in eV/Angstrom.
        pred_excitation_energies_ev: Optional 1D predicted vertical excitation
            energies in eV.
        pred_oscillator_strengths: Optional 1D predicted oscillator strengths.
        state_overlap_matrix: Optional 2D wavefunction overlap matrix of shape
            ``(n_ref_states, n_pred_states)`` containing ``<ref_i | pred_j>``
            or ``|<ref_i | pred_j>|`` entries for character-matched grading.
        ensemble_energy_std_ev: Optional nonnegative ensemble energy standard
            deviation in eV.
        converged: Whether the candidate prediction converged cleanly.
    """

    case_id: str
    pred_energy_ev: float | None = None
    pred_forces_ev_ang: np.ndarray | None = None
    pred_excitation_energies_ev: np.ndarray | None = None
    pred_oscillator_strengths: np.ndarray | None = None
    state_overlap_matrix: np.ndarray | None = None
    ensemble_energy_std_ev: float | None = None
    converged: bool = True

    def __post_init__(self) -> None:
        _require_nonblank_str(self.case_id, "case_id")
        is_converged = _require_bool(self.converged, "converged")
        allow_nonfinite = not is_converged

        if self.pred_energy_ev is not None:
            object.__setattr__(
                self,
                "pred_energy_ev",
                _as_cpu_f64_scalar(
                    self.pred_energy_ev,
                    "pred_energy_ev",
                    allow_nonfinite=allow_nonfinite,
                ),
            )

        if self.pred_forces_ev_ang is not None:
            forces = _as_cpu_f64_array(
                self.pred_forces_ev_ang,
                "pred_forces_ev_ang",
                allow_nonfinite=allow_nonfinite,
            )
            if forces.ndim != 2 or forces.shape[1] != 3 or forces.shape[0] == 0:
                msg = (
                    "pred_forces_ev_ang must have shape (n_atoms, 3) with n_atoms >= 1, "
                    f"got {forces.shape}"
                )
                raise ValueError(msg)
            object.__setattr__(self, "pred_forces_ev_ang", forces)

        pred_exc: np.ndarray | None = None
        if self.pred_excitation_energies_ev is not None:
            pred_exc = _as_cpu_f64_array(
                self.pred_excitation_energies_ev,
                "pred_excitation_energies_ev",
                allow_nonfinite=allow_nonfinite,
            )
            if pred_exc.ndim != 1 or pred_exc.size == 0:
                msg = (
                    "pred_excitation_energies_ev must be a non-empty 1D array, "
                    f"got shape {pred_exc.shape}"
                )
                raise ValueError(msg)
            object.__setattr__(self, "pred_excitation_energies_ev", pred_exc)

        if self.pred_oscillator_strengths is not None:
            pred_osc = _as_cpu_f64_array(
                self.pred_oscillator_strengths,
                "pred_oscillator_strengths",
                allow_nonfinite=allow_nonfinite,
            )
            if pred_osc.ndim != 1 or pred_osc.size == 0:
                msg = (
                    "pred_oscillator_strengths must be a non-empty 1D array, "
                    f"got shape {pred_osc.shape}"
                )
                raise ValueError(msg)
            if is_converged and pred_exc is not None and pred_osc.size != pred_exc.size:
                msg = (
                    "pred_oscillator_strengths length must match pred_excitation_energies_ev "
                    f"({pred_osc.size} != {pred_exc.size})"
                )
                raise ValueError(msg)
            object.__setattr__(self, "pred_oscillator_strengths", pred_osc)

        if self.state_overlap_matrix is not None:
            overlap = _as_cpu_f64_array(
                self.state_overlap_matrix,
                "state_overlap_matrix",
                allow_nonfinite=allow_nonfinite,
            )
            if overlap.ndim != 2 or overlap.shape[0] == 0 or overlap.shape[1] == 0:
                msg = (
                    "state_overlap_matrix must be a non-empty 2D array, "
                    f"got shape {overlap.shape}"
                )
                raise ValueError(msg)
            if is_converged and float(np.max(np.abs(overlap))) > 1.0 + _OVERLAP_UPPER_TOL:
                msg = "state_overlap_matrix entries must have magnitude at most 1.0"
                raise ValueError(msg)
            object.__setattr__(self, "state_overlap_matrix", overlap)

        if self.ensemble_energy_std_ev is not None:
            std_val = _as_cpu_f64_scalar(
                self.ensemble_energy_std_ev,
                "ensemble_energy_std_ev",
                allow_nonfinite=allow_nonfinite,
            )
            if is_converged and std_val < 0.0:
                msg = f"ensemble_energy_std_ev must be nonnegative, got {std_val}"
                raise ValueError(msg)
            object.__setattr__(self, "ensemble_energy_std_ev", std_val)


@dataclass(frozen=True)
class StateMatchRecord:
    """Character-matched excited-state assignment summary for one case.

    Args:
        case_id: Reference geometry identifier.
        assigned_pred_indices: Predicted root index assigned to each reference
            root in reference-root order.
        overlaps: Matched absolute overlaps ``|<ref_i | pred_j>|`` for each
            reference root, or ``None`` when no overlap matrix was provided.
        resolved_mask: Per-root boolean flags indicating whether each matched
            overlap meets ``min_state_overlap``.
        state_order_swaps: Inversion count among resolved assigned predicted
            root indices.
        unresolved_count: Number of reference roots below ``min_state_overlap``.
    """

    case_id: str
    assigned_pred_indices: tuple[int, ...]
    overlaps: tuple[float, ...] | None
    resolved_mask: tuple[bool, ...]
    state_order_swaps: int
    unresolved_count: int


@dataclass(frozen=True)
class PairedShiftEvaluation:
    """Paired energy-shift comparison for two matched geometries.

    Args:
        pair_id: Shared pair identifier linking the two geometries.
        case_ids: Ordered pair ``(first_case_id, second_case_id)``.
        variant_groups: Variant group labels for the two cases.
        reference_shift_mev: Reference difference ``(E_second - E_first)`` in
            meV, or ``None`` if unavailable.
        predicted_shift_mev: Predicted difference ``(E_second - E_first)`` in
            meV, or ``None`` if unconverged or unresolved.
        shift_error_mev: Signed difference
            ``predicted_shift_mev - reference_shift_mev`` in meV, or ``None``
            when unresolved.
        abs_shift_error_mev: Absolute shift error in meV, or ``None`` when
            unresolved.
        weight: Average sampling weight of the two paired geometries.
        resolved: ``True`` when both paired geometries converged and any
            character-matched target root passed ``min_state_overlap``.
        within_budget: ``True`` when ``resolved`` and
            ``abs_shift_error_mev < paired_shift_budget_mev``.
    """

    pair_id: str
    case_ids: tuple[str, str]
    variant_groups: tuple[str, str]
    reference_shift_mev: float | None
    predicted_shift_mev: float | None
    shift_error_mev: float | None
    abs_shift_error_mev: float | None
    weight: float
    resolved: bool
    within_budget: bool


@dataclass(frozen=True)
class SplitEvaluationMetrics:
    """Weighted accuracy, uncertainty, and paired-shift metrics for one split.

    Args:
        split: Split name, either ``"calibration"`` or ``"holdout"``.
        n_cases: Total number of reference cases in this split.
        n_converged: Number of cases with ``converged=True``.
        convergence_failures: Number of cases with ``converged=False``.
        total_weight: Sum of sampling weights across all cases in this split.
        energy_mae_mev: Sampling-weighted energy MAE in meV, or ``None``.
        energy_rmse_mev: Sampling-weighted energy RMSE in meV, or ``None``.
        energy_mae_block_se_mev: Weighted block standard error of the energy
            MAE in meV, or ``None``.
        force_rmse_ev_ang: Sampling-weighted force component RMSE in
            eV/Angstrom, or ``None``.
        excitation_mae_mev: Sampling-weighted character-matched excitation MAE
            in meV over resolved states, or ``None``.
        excitation_max_abs_error_mev: Maximum absolute character-matched
            excitation error in meV over resolved states, or ``None``.
        excitation_mae_block_se_mev: Weighted block standard error of the
            excitation MAE in meV, or ``None``.
        state_order_swaps: Total resolved state-ordering swap inversions across
            this split.
        unresolved_state_matches: Total count of reference states whose best
            1-to-1 overlap fell below ``min_state_overlap``.
        state_matches: Per-case state assignment records.
        oscillator_strength_mae: Sampling-weighted character-matched oscillator
            strength MAE over resolved states, or ``None``.
        oscillator_strength_mae_block_se: Weighted block standard error of the
            oscillator strength MAE, or ``None``.
        mean_ensemble_energy_std_mev: Sampling-weighted mean ensemble energy
            standard deviation in meV, or ``None``.
        paired_shifts: Per-pair shift evaluations in input pair order.
        paired_shift_mae_mev: Sampling-weighted MAE of resolved paired shift
            errors in meV, or ``None``.
        paired_shift_mae_block_se_mev: Weighted block standard error of
            resolved paired shift absolute errors in meV, or ``None``.
        max_abs_paired_shift_error_mev: Maximum absolute paired shift error in
            meV across resolved pairs, or ``None``.
        paired_shift_budget_mev: Required strict upper bound in meV.
        passes_paired_shift_budget: ``True`` if at least one pair exists, all
            pairs are resolved, and every pair satisfies
            ``abs_shift_error_mev < paired_shift_budget_mev``. Returns
            ``False`` if any pair fails or is unresolved, and ``None`` if this
            split has no pairs.
    """

    split: SplitKind
    n_cases: int
    n_converged: int
    convergence_failures: int
    total_weight: float
    energy_mae_mev: float | None
    energy_rmse_mev: float | None
    energy_mae_block_se_mev: float | None
    force_rmse_ev_ang: float | None
    excitation_mae_mev: float | None
    excitation_max_abs_error_mev: float | None
    excitation_mae_block_se_mev: float | None
    state_order_swaps: int
    unresolved_state_matches: int
    state_matches: tuple[StateMatchRecord, ...]
    oscillator_strength_mae: float | None
    oscillator_strength_mae_block_se: float | None
    mean_ensemble_energy_std_mev: float | None
    paired_shifts: tuple[PairedShiftEvaluation, ...]
    paired_shift_mae_mev: float | None
    paired_shift_mae_block_se_mev: float | None
    max_abs_paired_shift_error_mev: float | None
    paired_shift_budget_mev: float
    passes_paired_shift_budget: bool | None


@dataclass(frozen=True)
class PanelEvaluationResult:
    """Split-separated candidate model grading report.

    Calibration and holdout metrics are always computed strictly independently.

    Args:
        model_name: Evaluated candidate model identifier.
        observable: Target physical observable graded across the panel.
        paired_shift_budget_mev: Strict paired shift error budget in meV.
        min_state_overlap: Minimum absolute state overlap for resolved
            character matching.
        block_size: Block size used for weighted block standard errors.
        calibration: Metrics for the ``"calibration"`` split, or ``None`` if no
            calibration cases were provided.
        holdout: Metrics for the ``"holdout"`` split, or ``None`` if no holdout
            cases were provided.
    """

    model_name: str
    observable: ObservableKind
    paired_shift_budget_mev: float
    min_state_overlap: float
    block_size: int
    calibration: SplitEvaluationMetrics | None
    holdout: SplitEvaluationMetrics | None


def _count_inversions(indices: Sequence[int]) -> int:
    swaps = 0
    n_items = len(indices)
    for i in range(n_items):
        left = indices[i]
        for j in range(i + 1, n_items):
            if left > indices[j]:
                swaps += 1
    return swaps


def _match_excited_states(
    case_id: str,
    n_ref: int,
    n_pred: int,
    overlap_matrix: np.ndarray | None,
    min_state_overlap: float,
) -> StateMatchRecord:
    if overlap_matrix is None:
        if n_pred != n_ref:
            msg = (
                f"case {case_id!r} requires equal reference and predicted state counts when "
                f"state_overlap_matrix is None ({n_ref} != {n_pred})"
            )
            raise ValueError(msg)
        return StateMatchRecord(
            case_id=case_id,
            assigned_pred_indices=tuple(range(n_ref)),
            overlaps=None,
            resolved_mask=(True,) * n_ref,
            state_order_swaps=0,
            unresolved_count=0,
        )

    if overlap_matrix.shape != (n_ref, n_pred):
        msg = (
            f"case {case_id!r} state_overlap_matrix shape {overlap_matrix.shape} does not match "
            f"(n_ref={n_ref}, n_pred={n_pred})"
        )
        raise ValueError(msg)
    if n_pred < n_ref:
        msg = (
            f"case {case_id!r} has fewer predicted states ({n_pred}) than reference states "
            f"({n_ref})"
        )
        raise ValueError(msg)

    abs_overlap = np.abs(overlap_matrix)
    row_ind, col_ind = linear_sum_assignment(abs_overlap, maximize=True)
    # linear_sum_assignment returns row_ind sorted as 0..n_ref-1 when n_ref <= n_pred.
    assigned = tuple(int(col_ind[pos]) for pos in range(n_ref))
    matched_overlaps = tuple(
        float(abs_overlap[int(row_ind[pos]), assigned[pos]]) for pos in range(n_ref)
    )
    resolved_mask = tuple(ov >= min_state_overlap for ov in matched_overlaps)
    resolved_pred_order = [
        assigned[pos] for pos in range(n_ref) if resolved_mask[pos]
    ]
    swaps = _count_inversions(resolved_pred_order)
    unresolved_count = sum(1 for ok in resolved_mask if not ok)

    return StateMatchRecord(
        case_id=case_id,
        assigned_pred_indices=assigned,
        overlaps=matched_overlaps,
        resolved_mask=resolved_mask,
        state_order_swaps=swaps,
        unresolved_count=unresolved_count,
    )


def _extract_pair_energy_ev(
    case: PanelGeometryCase,
    pred: PanelPrediction,
    match_record: StateMatchRecord | None,
    observable: ObservableKind,
    use_excitations: bool,
) -> tuple[float, float | None, bool]:
    """Return ``(ref_ev, pred_ev_or_none, resolved)`` for one member of a pair."""
    if use_excitations:
        assert case.ref_excitation_energies_ev is not None
        ref_val = float(case.ref_excitation_energies_ev[0])
        if not pred.converged:
            return ref_val, None, False
        assert pred.pred_excitation_energies_ev is not None
        assert match_record is not None
        if not match_record.resolved_mask[0]:
            return ref_val, None, False
        pred_idx = match_record.assigned_pred_indices[0]
        return ref_val, float(pred.pred_excitation_energies_ev[pred_idx]), True

    if case.ref_energy_ev is None:
        msg = (
            f"paired case {case.case_id!r} for observable {observable!r} is missing "
            "a reference energy for shift evaluation"
        )
        raise ValueError(msg)
    ref_val = float(case.ref_energy_ev)
    if not pred.converged:
        return ref_val, None, False
    if pred.pred_energy_ev is None:
        msg = f"converged paired case {case.case_id!r} is missing pred_energy_ev"
        raise ValueError(msg)
    return ref_val, float(pred.pred_energy_ev), True


def _evaluate_split(
    split: SplitKind,
    cases: Sequence[PanelGeometryCase],
    pred_by_id: dict[str, PanelPrediction],
    *,
    observable: ObservableKind,
    paired_shift_budget_mev: float,
    min_state_overlap: float,
    block_size: int,
) -> SplitEvaluationMetrics:
    total_weight = math.fsum(case.weight for case in cases)
    n_cases = len(cases)
    n_converged = 0
    convergence_failures = 0

    energy_abs_mev: list[float] = []
    energy_sq_mev: list[float] = []
    energy_weights: list[float] = []

    force_mse_per_case: list[float] = []
    force_weights: list[float] = []

    exc_case_mae_mev: list[float] = []
    exc_case_weights: list[float] = []
    exc_max_abs_mev: float | None = None
    total_state_swaps = 0
    total_unresolved = 0
    state_matches: list[StateMatchRecord] = []
    match_by_case: dict[str, StateMatchRecord] = {}

    osc_case_mae: list[float] = []
    osc_case_weights: list[float] = []

    ens_std_mev: list[float] = []
    ens_std_weights: list[float] = []

    pairs_in_order: dict[str, list[PanelGeometryCase]] = {}

    for case in cases:
        if case.pair_id is not None:
            pairs_in_order.setdefault(case.pair_id, []).append(case)

        pred = pred_by_id[case.case_id]
        if not pred.converged:
            convergence_failures += 1
            continue
        n_converged += 1

        if case.ref_energy_ev is not None:
            if pred.pred_energy_ev is None:
                msg = f"converged case {case.case_id!r} is missing pred_energy_ev"
                raise ValueError(msg)
            err_mev = (pred.pred_energy_ev - case.ref_energy_ev) * EV_TO_MEV
            energy_abs_mev.append(abs(err_mev))
            energy_sq_mev.append(err_mev * err_mev)
            energy_weights.append(case.weight)

        if case.ref_forces_ev_ang is not None:
            if pred.pred_forces_ev_ang is None:
                msg = f"converged case {case.case_id!r} is missing pred_forces_ev_ang"
                raise ValueError(msg)
            if pred.pred_forces_ev_ang.shape != case.ref_forces_ev_ang.shape:
                msg = (
                    f"case {case.case_id!r} force shape mismatch: "
                    f"pred {pred.pred_forces_ev_ang.shape} != ref {case.ref_forces_ev_ang.shape}"
                )
                raise ValueError(msg)
            diff_f = pred.pred_forces_ev_ang - case.ref_forces_ev_ang
            force_mse_per_case.append(float(np.mean(diff_f * diff_f)))
            force_weights.append(case.weight)

        match_rec: StateMatchRecord | None = None
        if case.ref_excitation_energies_ev is not None:
            if pred.pred_excitation_energies_ev is None:
                msg = f"converged case {case.case_id!r} is missing pred_excitation_energies_ev"
                raise ValueError(msg)
            match_rec = _match_excited_states(
                case.case_id,
                int(case.ref_excitation_energies_ev.size),
                int(pred.pred_excitation_energies_ev.size),
                pred.state_overlap_matrix,
                min_state_overlap,
            )
            state_matches.append(match_rec)
            match_by_case[case.case_id] = match_rec
            total_state_swaps += match_rec.state_order_swaps
            total_unresolved += match_rec.unresolved_count

            resolved_errs: list[float] = []
            for ref_idx, is_resolved in enumerate(match_rec.resolved_mask):
                if not is_resolved:
                    continue
                pred_idx = match_rec.assigned_pred_indices[ref_idx]
                abs_err = (
                    abs(
                        float(pred.pred_excitation_energies_ev[pred_idx])
                        - float(case.ref_excitation_energies_ev[ref_idx])
                    )
                    * EV_TO_MEV
                )
                resolved_errs.append(abs_err)
                if exc_max_abs_mev is None or abs_err > exc_max_abs_mev:
                    exc_max_abs_mev = abs_err

            if resolved_errs:
                exc_case_mae_mev.append(math.fsum(resolved_errs) / len(resolved_errs))
                exc_case_weights.append(case.weight)
        elif pred.state_overlap_matrix is not None and case.ref_oscillator_strengths is None:
            msg = (
                f"case {case.case_id!r} provides state_overlap_matrix without "
                "reference excitation energies or oscillator strengths"
            )
            raise ValueError(msg)

        if case.ref_oscillator_strengths is not None:
            if pred.pred_oscillator_strengths is None:
                msg = f"converged case {case.case_id!r} is missing pred_oscillator_strengths"
                raise ValueError(msg)
            if match_rec is None:
                match_rec = _match_excited_states(
                    case.case_id,
                    int(case.ref_oscillator_strengths.size),
                    int(pred.pred_oscillator_strengths.size),
                    pred.state_overlap_matrix,
                    min_state_overlap,
                )
                state_matches.append(match_rec)
                match_by_case[case.case_id] = match_rec
                total_state_swaps += match_rec.state_order_swaps
                total_unresolved += match_rec.unresolved_count
            elif pred.pred_oscillator_strengths.size != (
                int(pred.pred_excitation_energies_ev.size)
                if pred.pred_excitation_energies_ev is not None
                else int(case.ref_oscillator_strengths.size)
            ):
                msg = (
                    f"case {case.case_id!r} pred_oscillator_strengths length does not match "
                    "matched predicted states"
                )
                raise ValueError(msg)

            resolved_osc_errs = [
                abs(
                    float(pred.pred_oscillator_strengths[match_rec.assigned_pred_indices[ref_idx]])
                    - float(case.ref_oscillator_strengths[ref_idx])
                )
                for ref_idx, is_resolved in enumerate(match_rec.resolved_mask)
                if is_resolved
            ]
            if resolved_osc_errs:
                osc_case_mae.append(math.fsum(resolved_osc_errs) / len(resolved_osc_errs))
                osc_case_weights.append(case.weight)

        if pred.ensemble_energy_std_ev is not None:
            ens_std_mev.append(pred.ensemble_energy_std_ev * EV_TO_MEV)
            ens_std_weights.append(case.weight)

    energy_mae_mev: float | None = None
    energy_rmse_mev: float | None = None
    energy_mae_block_se_mev: float | None = None
    if energy_abs_mev:
        e_stats = compute_weighted_block_stats(
            energy_abs_mev, energy_weights, block_size=block_size
        )
        energy_mae_mev = e_stats.mean
        energy_mae_block_se_mev = e_stats.standard_error
        e_w_sum = math.fsum(energy_weights)
        energy_rmse_mev = math.sqrt(
            math.fsum(w * sq for w, sq in zip(energy_weights, energy_sq_mev, strict=True))
            / e_w_sum
        )

    force_rmse_ev_ang: float | None = None
    if force_mse_per_case:
        f_w_sum = math.fsum(force_weights)
        force_rmse_ev_ang = math.sqrt(
            math.fsum(w * mse for w, mse in zip(force_weights, force_mse_per_case, strict=True))
            / f_w_sum
        )

    excitation_mae_mev: float | None = None
    excitation_mae_block_se_mev: float | None = None
    if exc_case_mae_mev:
        exc_stats = compute_weighted_block_stats(
            exc_case_mae_mev, exc_case_weights, block_size=block_size
        )
        excitation_mae_mev = exc_stats.mean
        excitation_mae_block_se_mev = exc_stats.standard_error

    oscillator_strength_mae: float | None = None
    oscillator_strength_mae_block_se: float | None = None
    if osc_case_mae:
        osc_stats = compute_weighted_block_stats(
            osc_case_mae, osc_case_weights, block_size=block_size
        )
        oscillator_strength_mae = osc_stats.mean
        oscillator_strength_mae_block_se = osc_stats.standard_error

    mean_ens_std_mev: float | None = None
    if ens_std_mev:
        ens_stats = compute_weighted_block_stats(
            ens_std_mev, ens_std_weights, block_size=block_size
        )
        mean_ens_std_mev = ens_stats.mean

    paired_results: list[PairedShiftEvaluation] = []
    pair_abs_errs: list[float] = []
    pair_weights: list[float] = []
    max_abs_pair_err: float | None = None
    all_pairs_pass = True

    for pair_id, members in pairs_in_order.items():
        if len(members) != 2:
            msg = (
                f"pair_id {pair_id!r} in split {split!r} must link exactly 2 cases, "
                f"got {len(members)}"
            )
            raise ValueError(msg)
        first, second = members
        pred_first = pred_by_id[first.case_id]
        pred_second = pred_by_id[second.case_id]
        pair_weight = 0.5 * (first.weight + second.weight)

        both_have_exc = (
            first.ref_excitation_energies_ev is not None
            and second.ref_excitation_energies_ev is not None
        )
        either_has_exc = (
            first.ref_excitation_energies_ev is not None
            or second.ref_excitation_energies_ev is not None
        )
        use_exc = observable in _EXCITED_SHIFT_OBSERVABLES and both_have_exc
        if observable in _EXCITED_SHIFT_OBSERVABLES and either_has_exc and not both_have_exc:
            msg = (
                f"pair_id {pair_id!r} has inconsistent excitation reference presence across "
                f"cases {first.case_id!r} and {second.case_id!r}"
            )
            raise ValueError(msg)

        ref_first_ev, pred_first_ev, ok_first = _extract_pair_energy_ev(
            first, pred_first, match_by_case.get(first.case_id), observable, use_exc
        )
        ref_second_ev, pred_second_ev, ok_second = _extract_pair_energy_ev(
            second, pred_second, match_by_case.get(second.case_id), observable, use_exc
        )
        ref_shift_mev = (ref_second_ev - ref_first_ev) * EV_TO_MEV

        if ok_first and ok_second and pred_first_ev is not None and pred_second_ev is not None:
            pred_shift_mev = (pred_second_ev - pred_first_ev) * EV_TO_MEV
            shift_err_mev = pred_shift_mev - ref_shift_mev
            abs_shift_err_mev = abs(shift_err_mev)
            within_budget = abs_shift_err_mev < paired_shift_budget_mev
            pair_abs_errs.append(abs_shift_err_mev)
            pair_weights.append(pair_weight)
            if max_abs_pair_err is None or abs_shift_err_mev > max_abs_pair_err:
                max_abs_pair_err = abs_shift_err_mev
            if not within_budget:
                all_pairs_pass = False
            paired_results.append(
                PairedShiftEvaluation(
                    pair_id=pair_id,
                    case_ids=(first.case_id, second.case_id),
                    variant_groups=(first.variant_group, second.variant_group),
                    reference_shift_mev=ref_shift_mev,
                    predicted_shift_mev=pred_shift_mev,
                    shift_error_mev=shift_err_mev,
                    abs_shift_error_mev=abs_shift_err_mev,
                    weight=pair_weight,
                    resolved=True,
                    within_budget=within_budget,
                )
            )
        else:
            all_pairs_pass = False
            paired_results.append(
                PairedShiftEvaluation(
                    pair_id=pair_id,
                    case_ids=(first.case_id, second.case_id),
                    variant_groups=(first.variant_group, second.variant_group),
                    reference_shift_mev=ref_shift_mev,
                    predicted_shift_mev=None,
                    shift_error_mev=None,
                    abs_shift_error_mev=None,
                    weight=pair_weight,
                    resolved=False,
                    within_budget=False,
                )
            )

    paired_shift_mae_mev: float | None = None
    paired_shift_mae_block_se_mev: float | None = None
    if pair_abs_errs:
        p_stats = compute_weighted_block_stats(
            pair_abs_errs, pair_weights, block_size=block_size
        )
        paired_shift_mae_mev = p_stats.mean
        paired_shift_mae_block_se_mev = p_stats.standard_error

    passes_budget: bool | None = all_pairs_pass if paired_results else None

    return SplitEvaluationMetrics(
        split=split,
        n_cases=n_cases,
        n_converged=n_converged,
        convergence_failures=convergence_failures,
        total_weight=total_weight,
        energy_mae_mev=energy_mae_mev,
        energy_rmse_mev=energy_rmse_mev,
        energy_mae_block_se_mev=energy_mae_block_se_mev,
        force_rmse_ev_ang=force_rmse_ev_ang,
        excitation_mae_mev=excitation_mae_mev,
        excitation_max_abs_error_mev=exc_max_abs_mev,
        excitation_mae_block_se_mev=excitation_mae_block_se_mev,
        state_order_swaps=total_state_swaps,
        unresolved_state_matches=total_unresolved,
        state_matches=tuple(state_matches),
        oscillator_strength_mae=oscillator_strength_mae,
        oscillator_strength_mae_block_se=oscillator_strength_mae_block_se,
        mean_ensemble_energy_std_mev=mean_ens_std_mev,
        paired_shifts=tuple(paired_results),
        paired_shift_mae_mev=paired_shift_mae_mev,
        paired_shift_mae_block_se_mev=paired_shift_mae_block_se_mev,
        max_abs_paired_shift_error_mev=max_abs_pair_err,
        paired_shift_budget_mev=paired_shift_budget_mev,
        passes_paired_shift_budget=passes_budget,
    )


def evaluate_candidate_panel(
    spec: ModelDomainSpec,
    references: Sequence[PanelGeometryCase],
    predictions: Sequence[PanelPrediction],
    *,
    observable: ObservableKind,
    paired_shift_budget_mev: float = 15.0,
    min_state_overlap: float = 0.7,
    block_size: int = 1,
) -> PanelEvaluationResult:
    """Grade candidate model predictions on a split-separated validation panel.

    Calibration and holdout splits are evaluated independently and never
    pooled. The evaluator fails closed on calibration/holdout case or pair
    leakage, duplicate or mismatched case identifiers, or any case outside the
    candidate model's declared domain.

    Args:
        spec: Candidate model domain descriptor.
        references: Reference panel geometries carrying split labels, sampling
            weights, and reference observables.
        predictions: Candidate model predictions matching ``references`` 1-to-1
            by ``case_id``.
        observable: Target physical observable being graded.
        paired_shift_budget_mev: Strict upper bound in meV for every matched
            paired shift error (defaults to ``15.0`` meV).
        min_state_overlap: Minimum absolute wavefunction overlap
            ``|<ref_i | pred_j>|`` required to treat an excited-state match as
            resolved.
        block_size: Positive integer block length for sampling-weighted block
            standard errors.

    Returns:
        Split-separated evaluation metrics for calibration and holdout sets.

    Raises:
        ValueError: If inputs are empty or malformed, case identifiers overlap
            between calibration and holdout, duplicate identifiers exist, pair
            definitions are broken, or any case violates model applicability.
    """
    if not isinstance(spec, ModelDomainSpec):
        msg = f"spec must be a ModelDomainSpec, got {type(spec).__name__}"
        raise ValueError(msg)
    obs = _require_observable(observable)
    budget_mev = _as_cpu_f64_scalar(paired_shift_budget_mev, "paired_shift_budget_mev")
    if budget_mev <= 0.0:
        msg = f"paired_shift_budget_mev must be strictly positive, got {budget_mev}"
        raise ValueError(msg)
    min_ov = _as_cpu_f64_scalar(min_state_overlap, "min_state_overlap")
    if not (0.0 < min_ov <= 1.0):
        msg = f"min_state_overlap must lie in (0.0, 1.0], got {min_ov}"
        raise ValueError(msg)
    bsize = _require_strict_int(block_size, "block_size")
    if bsize < 1:
        msg = f"block_size must be >= 1, got {bsize}"
        raise ValueError(msg)

    if len(references) == 0:
        msg = "references must contain at least one PanelGeometryCase"
        raise ValueError(msg)

    cal_ids: set[str] = set()
    hold_ids: set[str] = set()
    pair_split_map: dict[str, SplitKind] = {}
    cal_cases: list[PanelGeometryCase] = []
    hold_cases: list[PanelGeometryCase] = []
    requires_excited = obs in _EXCITED_SINGLET_OBSERVABLES

    for ref in references:
        if not isinstance(ref, PanelGeometryCase):
            msg = f"references must contain PanelGeometryCase records, got {type(ref).__name__}"
            raise ValueError(msg)

        if ref.split == "calibration":
            if ref.case_id in hold_ids:
                msg = f"calibration and holdout case_ids overlap on {ref.case_id!r}"
                raise ValueError(msg)
            if ref.case_id in cal_ids:
                msg = f"duplicate reference case_id {ref.case_id!r}"
                raise ValueError(msg)
            cal_ids.add(ref.case_id)
            cal_cases.append(ref)
        else:
            if ref.case_id in cal_ids:
                msg = f"calibration and holdout case_ids overlap on {ref.case_id!r}"
                raise ValueError(msg)
            if ref.case_id in hold_ids:
                msg = f"duplicate reference case_id {ref.case_id!r}"
                raise ValueError(msg)
            hold_ids.add(ref.case_id)
            hold_cases.append(ref)

        if ref.pair_id is not None:
            prior_split = pair_split_map.get(ref.pair_id)
            if prior_split is not None and prior_split != ref.split:
                msg = f"pair_id {ref.pair_id!r} cannot span calibration and holdout splits"
                raise ValueError(msg)
            pair_split_map[ref.pair_id] = ref.split

        report = check_model_applicability(
            spec,
            observable=obs,
            charge=ref.charge,
            multiplicity=ref.multiplicity,
            has_point_charges=ref.has_point_charges,
            requires_excited_root_identity=requires_excited,
        )
        if not report.eligible:
            reasons_text = ", ".join(report.disqualifying_reasons)
            msg = (
                f"model {spec.model_name!r} is ineligible for case {ref.case_id!r} "
                f"on observable {obs!r}: {reasons_text}"
            )
            raise ValueError(msg)

    pred_by_id: dict[str, PanelPrediction] = {}
    for pred in predictions:
        if not isinstance(pred, PanelPrediction):
            msg = f"predictions must contain PanelPrediction records, got {type(pred).__name__}"
            raise ValueError(msg)
        if pred.case_id in pred_by_id:
            msg = f"duplicate prediction case_id {pred.case_id!r}"
            raise ValueError(msg)
        pred_by_id[pred.case_id] = pred

    all_ref_ids = cal_ids | hold_ids
    missing_preds = sorted(all_ref_ids - pred_by_id.keys())
    extra_preds = sorted(pred_by_id.keys() - all_ref_ids)
    if missing_preds or extra_preds:
        msg = (
            f"prediction case_ids must match references: "
            f"missing={missing_preds!r}, unexpected={extra_preds!r}"
        )
        raise ValueError(msg)

    cal_metrics = (
        _evaluate_split(
            "calibration",
            cal_cases,
            pred_by_id,
            observable=obs,
            paired_shift_budget_mev=budget_mev,
            min_state_overlap=min_ov,
            block_size=bsize,
        )
        if cal_cases
        else None
    )
    hold_metrics = (
        _evaluate_split(
            "holdout",
            hold_cases,
            pred_by_id,
            observable=obs,
            paired_shift_budget_mev=budget_mev,
            min_state_overlap=min_ov,
            block_size=bsize,
        )
        if hold_cases
        else None
    )

    return PanelEvaluationResult(
        model_name=spec.model_name,
        observable=obs,
        paired_shift_budget_mev=budget_mev,
        min_state_overlap=min_ov,
        block_size=bsize,
        calibration=cal_metrics,
        holdout=hold_metrics,
    )


@dataclass(frozen=True)
class QuantumFallbackPolicy:
    """Thresholds controlling runtime fallback from an ML model to native QC.

    Args:
        min_adiabatic_gap_ev: Minimum allowed energy gap in eV to an adjacent
            electronic state before falling back to quantum chemistry.
        max_energy_std_ev: Maximum allowed ensemble energy standard deviation
            in eV.
        max_force_std_ev_ang: Maximum allowed ensemble force standard deviation
            in eV/Angstrom.
        min_tracking_overlap: Minimum allowed state-tracking overlap before
            triggering fallback.
    """

    min_adiabatic_gap_ev: float = 0.15
    max_energy_std_ev: float = 0.05
    max_force_std_ev_ang: float = 0.10
    min_tracking_overlap: float = 0.70

    def __post_init__(self) -> None:
        gap = _as_cpu_f64_scalar(self.min_adiabatic_gap_ev, "min_adiabatic_gap_ev")
        if gap < 0.0:
            msg = f"min_adiabatic_gap_ev must be nonnegative, got {gap}"
            raise ValueError(msg)
        object.__setattr__(self, "min_adiabatic_gap_ev", gap)

        e_std = _as_cpu_f64_scalar(self.max_energy_std_ev, "max_energy_std_ev")
        if e_std < 0.0:
            msg = f"max_energy_std_ev must be nonnegative, got {e_std}"
            raise ValueError(msg)
        object.__setattr__(self, "max_energy_std_ev", e_std)

        f_std = _as_cpu_f64_scalar(self.max_force_std_ev_ang, "max_force_std_ev_ang")
        if f_std < 0.0:
            msg = f"max_force_std_ev_ang must be nonnegative, got {f_std}"
            raise ValueError(msg)
        object.__setattr__(self, "max_force_std_ev_ang", f_std)

        ov = _as_cpu_f64_scalar(self.min_tracking_overlap, "min_tracking_overlap")
        if not (0.0 <= ov <= 1.0):
            msg = f"min_tracking_overlap must lie in [0.0, 1.0], got {ov}"
            raise ValueError(msg)
        object.__setattr__(self, "min_tracking_overlap", ov)


DEFAULT_QUANTUM_FALLBACK_POLICY: QuantumFallbackPolicy = QuantumFallbackPolicy()


@dataclass(frozen=True)
class FallbackDecision:
    """Runtime decision on whether to route an evaluation to native QC.

    Args:
        use_quantum_fallback: ``True`` if native quantum chemistry must be used
            instead of the candidate ML model.
        reasons: Ordered machine-readable trigger reasons (empty when staying
            on the ML path).
        min_adjacent_gap_ev: Minimum adjacent electronic state gap in eV around
            the target root or across all supplied states, or ``None`` if fewer
            than two state energies were provided.
    """

    use_quantum_fallback: bool
    reasons: tuple[str, ...]
    min_adjacent_gap_ev: float | None


def evaluate_quantum_fallback(
    spec: ModelDomainSpec,
    *,
    policy: QuantumFallbackPolicy = DEFAULT_QUANTUM_FALLBACK_POLICY,
    observable: ObservableKind,
    charge: int,
    multiplicity: int,
    has_point_charges: bool = False,
    requires_excited_root_identity: bool = False,
    predicted_state_energies_ev: Sequence[float] | np.ndarray | None = None,
    target_root_index: int | None = None,
    energy_std_ev: float | None = None,
    force_std_ev_ang: float | None = None,
    tracking_overlap: float | None = None,
    tracking_ambiguous: bool = False,
) -> FallbackDecision:
    """Decide whether a runtime geometry requires fallback to native QC.

    Fallback triggers whenever the model is out of domain, an adjacent
    adiabatic state gap falls below ``policy.min_adiabatic_gap_ev``, ensemble
    energy or force uncertainty exceeds policy limits, or electronic state
    tracking is ambiguous or below ``policy.min_tracking_overlap``.

    Args:
        spec: Candidate model domain descriptor.
        policy: Fallback guard thresholds.
        observable: Target physical observable.
        charge: Integer net charge of the active region.
        multiplicity: Positive integer spin multiplicity ``2S + 1``.
        has_point_charges: Whether external MM point charges are active.
        requires_excited_root_identity: Whether the query requires identifying
            an excited root beyond the lowest state of a spin sector.
        predicted_state_energies_ev: Optional 1D sequence or array of state
            energies in eV (NumPy or MLX accepted, converted once to float64).
        target_root_index: Optional zero-based index into
            ``predicted_state_energies_ev`` selecting the tracked state. When
            ``None``, the global minimum adjacent gap across all supplied
            states is checked.
        energy_std_ev: Optional ensemble energy standard deviation in eV.
        force_std_ev_ang: Optional ensemble force standard deviation in
            eV/Angstrom.
        tracking_overlap: Optional state-tracking overlap magnitude in
            ``[0.0, 1.0]``.
        tracking_ambiguous: Whether state tracking flagged an unresolved or
            degenerate subspace ambiguity.

    Returns:
        Fallback verdict with ordered trigger reasons and computed minimum
        adjacent state gap.

    Raises:
        ValueError: If any input or policy parameter is malformed.
    """
    if not isinstance(policy, QuantumFallbackPolicy):
        msg = f"policy must be a QuantumFallbackPolicy, got {type(policy).__name__}"
        raise ValueError(msg)
    is_ambiguous = _require_bool(tracking_ambiguous, "tracking_ambiguous")

    applicability = check_model_applicability(
        spec,
        observable=observable,
        charge=charge,
        multiplicity=multiplicity,
        has_point_charges=has_point_charges,
        requires_excited_root_identity=requires_excited_root_identity,
    )
    reasons: list[str] = list(applicability.disqualifying_reasons)

    min_gap_ev: float | None = None
    if predicted_state_energies_ev is not None:
        energies = _as_cpu_f64_array(
            predicted_state_energies_ev, "predicted_state_energies_ev", readonly=False
        )
        if energies.ndim != 1 or energies.size == 0:
            msg = (
                "predicted_state_energies_ev must be a non-empty 1D sequence, "
                f"got shape {energies.shape}"
            )
            raise ValueError(msg)
        if target_root_index is not None:
            target_idx = _require_strict_int(target_root_index, "target_root_index")
            if not (0 <= target_idx < int(energies.size)):
                msg = (
                    f"target_root_index {target_idx} out of range for "
                    f"{int(energies.size)} state energies"
                )
                raise ValueError(msg)
            if energies.size >= 2:
                target_e = energies[target_idx]
                other_mask = np.arange(energies.size) != target_idx
                min_gap_ev = float(np.min(np.abs(energies[other_mask] - target_e)))
        elif energies.size >= 2:
            sorted_e = np.sort(energies)
            min_gap_ev = float(np.min(np.diff(sorted_e)))

        if min_gap_ev is not None and min_gap_ev < policy.min_adiabatic_gap_ev:
            reasons.append("small_adiabatic_gap")
    elif target_root_index is not None:
        msg = "target_root_index requires predicted_state_energies_ev to be provided"
        raise ValueError(msg)

    if energy_std_ev is not None:
        e_std = _as_cpu_f64_scalar(energy_std_ev, "energy_std_ev")
        if e_std < 0.0:
            msg = f"energy_std_ev must be nonnegative, got {e_std}"
            raise ValueError(msg)
        if e_std > policy.max_energy_std_ev:
            reasons.append("high_energy_uncertainty")

    if force_std_ev_ang is not None:
        f_std = _as_cpu_f64_scalar(force_std_ev_ang, "force_std_ev_ang")
        if f_std < 0.0:
            msg = f"force_std_ev_ang must be nonnegative, got {f_std}"
            raise ValueError(msg)
        if f_std > policy.max_force_std_ev_ang:
            reasons.append("high_force_uncertainty")

    if is_ambiguous:
        reasons.append("ambiguous_state_tracking")

    if tracking_overlap is not None:
        ov = _as_cpu_f64_scalar(tracking_overlap, "tracking_overlap")
        if not (0.0 <= ov <= 1.0):
            msg = f"tracking_overlap must lie in [0.0, 1.0], got {ov}"
            raise ValueError(msg)
        if ov < policy.min_tracking_overlap:
            reasons.append("low_tracking_overlap")

    return FallbackDecision(
        use_quantum_fallback=len(reasons) > 0,
        reasons=tuple(reasons),
        min_adjacent_gap_ev=min_gap_ev,
    )
