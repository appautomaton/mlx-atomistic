"""Axis-agnostic convergence reports for periodic DFT calculations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import mlx.core as mx
import numpy as np

from mlx_atomistic._artifact_identity import canonical_json_bytes, sha256_bytes
from mlx_atomistic.dft._compact import _validate_kpoints_cutoff_grid_coverage
from mlx_atomistic.dft._periodic_artifact_contracts import _config_payload
from mlx_atomistic.dft._periodic_models import (
    PeriodicDFTSystem,
    PeriodicSCFConfig,
    PeriodicSCFResult,
    _eigensolve_provenance,
)
from mlx_atomistic.dft.kpoints import KPointMesh
from mlx_atomistic.dft.periodic_forces import PeriodicForceResult, periodic_scf_forces
from mlx_atomistic.dft.periodic_scf import run_periodic_scf
from mlx_atomistic.dft.xc import ExchangeCorrelationFunctional


def _fingerprint(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _parameter_value(value: object) -> float | tuple[float, ...]:
    if isinstance(value, bool):
        raise ValueError("convergence parameter value must be finite numeric data")
    if isinstance(value, (int, float, np.integer, np.floating)):
        result = float(value)
        if not np.isfinite(result):
            raise ValueError("convergence parameter value must be finite numeric data")
        return result
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError("convergence parameter value must be finite numeric data")
    parsed = tuple(_parameter_value(item) for item in value)
    if any(isinstance(item, tuple) for item in parsed):
        raise ValueError("convergence parameter sequences must be one-dimensional")
    return tuple(float(item) for item in parsed)


@dataclass(frozen=True)
class PeriodicConvergenceCriterion:
    """Tolerance for one named scalar observable.

    Args:
        observable: Observable key shared by both calculation points.
        absolute_tolerance: Non-negative tolerance in the observable's unit.
        relative_tolerance: Non-negative fractional tolerance. Defaults to zero.
    """

    observable: str
    absolute_tolerance: float
    relative_tolerance: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.observable, str) or not self.observable:
            raise ValueError("convergence observable must be a non-empty string")
        for name in ("absolute_tolerance", "relative_tolerance"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, float(value))

    def to_dict(self) -> dict[str, object]:
        """Return the criterion as JSON-safe metadata."""

        return {
            "observable": self.observable,
            "absolute_tolerance": self.absolute_tolerance,
            "relative_tolerance": self.relative_tolerance,
        }


@dataclass(frozen=True)
class PeriodicConvergencePoint:
    """One source-bound periodic calculation in a convergence comparison.

    Args:
        parameter_value: Scalar or one-dimensional numerical axis value.
        calculation_fingerprint: Exact calculation-contract SHA-256 identity.
        source_fingerprint: Exact source/resource SHA-256 identity.
        runtime_fingerprint: Exact runtime/environment SHA-256 identity.
        observables: Named finite scalar values from the calculation.
    """

    parameter_value: float | tuple[float, ...]
    calculation_fingerprint: str
    source_fingerprint: str
    runtime_fingerprint: str
    observables: Mapping[str, float]

    def __post_init__(self) -> None:
        parameter = _parameter_value(self.parameter_value)
        calculation = _fingerprint(
            self.calculation_fingerprint,
            "calculation_fingerprint",
        )
        source = _fingerprint(self.source_fingerprint, "source_fingerprint")
        runtime = _fingerprint(self.runtime_fingerprint, "runtime_fingerprint")
        if not isinstance(self.observables, Mapping) or not self.observables:
            raise ValueError("convergence observables must be a non-empty mapping")
        observables: dict[str, float] = {}
        for name, value in self.observables.items():
            if not isinstance(name, str) or not name:
                raise ValueError("convergence observable names must be non-empty strings")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(float(value))
            ):
                raise ValueError("convergence observables must be finite scalars")
            observables[name] = float(value)
        object.__setattr__(self, "parameter_value", parameter)
        object.__setattr__(self, "calculation_fingerprint", calculation)
        object.__setattr__(self, "source_fingerprint", source)
        object.__setattr__(self, "runtime_fingerprint", runtime)
        object.__setattr__(self, "observables", MappingProxyType(observables))

    def to_dict(self) -> dict[str, object]:
        """Return the source-bound point as JSON-safe metadata."""

        parameter = self.parameter_value
        return {
            "parameter_value": list(parameter) if isinstance(parameter, tuple) else parameter,
            "calculation_fingerprint": self.calculation_fingerprint,
            "source_fingerprint": self.source_fingerprint,
            "runtime_fingerprint": self.runtime_fingerprint,
            "observables": dict(self.observables),
        }


@dataclass(frozen=True)
class PeriodicConvergenceMetric:
    """Evaluated convergence status for one scalar observable."""

    observable: str
    baseline_value: float
    check_value: float
    signed_difference: float
    absolute_difference: float
    relative_difference: float
    allowed_difference: float
    absolute_tolerance: float
    relative_tolerance: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        """Return the evaluated metric as JSON-safe metadata."""

        return {
            "observable": self.observable,
            "baseline_value": self.baseline_value,
            "check_value": self.check_value,
            "signed_difference": self.signed_difference,
            "absolute_difference": self.absolute_difference,
            "relative_difference": self.relative_difference,
            "allowed_difference": self.allowed_difference,
            "absolute_tolerance": self.absolute_tolerance,
            "relative_tolerance": self.relative_tolerance,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class PeriodicConvergenceReport:
    """Reusable comparison of two exact periodic calculation identities."""

    axis: str
    baseline: PeriodicConvergencePoint
    check: PeriodicConvergencePoint
    metrics: tuple[PeriodicConvergenceMetric, ...]
    passed: bool

    def to_dict(self) -> dict[str, object]:
        """Return the complete convergence report as JSON-safe metadata."""

        return {
            "axis": self.axis,
            "baseline": self.baseline.to_dict(),
            "check": self.check.to_dict(),
            "metrics": [metric.to_dict() for metric in self.metrics],
            "passed": self.passed,
        }


def compare_periodic_convergence(
    axis: str,
    baseline: PeriodicConvergencePoint,
    check: PeriodicConvergencePoint,
    criteria: Sequence[PeriodicConvergenceCriterion],
) -> PeriodicConvergenceReport:
    """Compare two source-bound periodic calculations on any numerical axis.

    Args:
        axis: Non-empty numerical-axis label such as ``cutoff_hartree``.
        baseline: Selected production or lower-resolution calculation.
        check: Independent refined calculation.
        criteria: Unique observable tolerances to evaluate.

    Returns:
        Per-observable differences and aggregate pass/fail status.

    Raises:
        TypeError: If points or criteria use unsupported types.
        ValueError: If identities, the axis, criteria, or observables are invalid.
    """

    if not isinstance(axis, str) or not axis:
        raise ValueError("convergence axis must be a non-empty string")
    if not isinstance(baseline, PeriodicConvergencePoint) or not isinstance(
        check,
        PeriodicConvergencePoint,
    ):
        raise TypeError("baseline and check must be PeriodicConvergencePoint values")
    if baseline.calculation_fingerprint == check.calculation_fingerprint:
        raise ValueError("convergence points must bind distinct calculations")
    if not isinstance(criteria, Sequence) or isinstance(criteria, (str, bytes)):
        raise TypeError("criteria must be a sequence of convergence criteria")
    parsed = tuple(criteria)
    if not parsed or any(
        not isinstance(criterion, PeriodicConvergenceCriterion)
        for criterion in parsed
    ):
        raise ValueError("criteria must contain convergence criterion values")
    names = tuple(criterion.observable for criterion in parsed)
    if len(set(names)) != len(names):
        raise ValueError("convergence criteria must name unique observables")
    missing = [
        name
        for name in names
        if name not in baseline.observables or name not in check.observables
    ]
    if missing:
        raise ValueError(f"convergence observables are missing: {', '.join(missing)}")
    metrics = []
    for criterion in parsed:
        baseline_value = baseline.observables[criterion.observable]
        check_value = check.observables[criterion.observable]
        signed = check_value - baseline_value
        absolute = abs(signed)
        scale = max(abs(baseline_value), abs(check_value))
        relative = 0.0 if scale == 0.0 else absolute / scale
        allowed = (
            criterion.absolute_tolerance
            + criterion.relative_tolerance * scale
        )
        metrics.append(
            PeriodicConvergenceMetric(
                observable=criterion.observable,
                baseline_value=baseline_value,
                check_value=check_value,
                signed_difference=signed,
                absolute_difference=absolute,
                relative_difference=relative,
                allowed_difference=allowed,
                absolute_tolerance=criterion.absolute_tolerance,
                relative_tolerance=criterion.relative_tolerance,
                passed=absolute <= allowed,
            )
        )
    result = tuple(metrics)
    return PeriodicConvergenceReport(
        axis=axis,
        baseline=baseline,
        check=check,
        metrics=result,
        passed=all(metric.passed for metric in result),
    )


DEFAULT_CUTOFF_CONVERGENCE_CRITERIA: tuple[PeriodicConvergenceCriterion, ...] = (
    PeriodicConvergenceCriterion("energy_hartree_per_atom", 1.0e-3),
    PeriodicConvergenceCriterion("force_max_abs_difference_hartree_per_bohr", 1.0e-3),
)


def _validated_cutoffs(cutoffs_hartree: Sequence[float]) -> tuple[float, ...]:
    if not isinstance(cutoffs_hartree, Sequence) or isinstance(
        cutoffs_hartree,
        (str, bytes),
    ):
        msg = "cutoffs_hartree must be a non-empty sequence of positive cutoffs"
        raise TypeError(msg)
    if not cutoffs_hartree:
        msg = "cutoffs_hartree must be non-empty"
        raise ValueError(msg)
    parsed: list[float] = []
    for raw in cutoffs_hartree:
        if isinstance(raw, bool) or not isinstance(
            raw,
            (int, float, np.integer, np.floating),
        ):
            msg = "cutoffs_hartree entries must be finite positive numbers"
            raise ValueError(msg)
        value = float(raw)
        if not np.isfinite(value) or value <= 0.0:
            msg = "cutoffs_hartree entries must be finite positive numbers"
            raise ValueError(msg)
        parsed.append(value)
    if len(set(parsed)) != len(parsed):
        msg = "cutoffs_hartree must contain unique cutoff values"
        raise ValueError(msg)
    return tuple(sorted(parsed))


def _validated_ladder_criteria(
    criteria: Sequence[PeriodicConvergenceCriterion] | None,
) -> tuple[PeriodicConvergenceCriterion, ...]:
    if criteria is None:
        return DEFAULT_CUTOFF_CONVERGENCE_CRITERIA
    if not isinstance(criteria, Sequence) or isinstance(criteria, (str, bytes)):
        msg = "criteria must be a sequence of PeriodicConvergenceCriterion values"
        raise TypeError(msg)
    parsed = tuple(criteria)
    if not parsed or any(
        not isinstance(item, PeriodicConvergenceCriterion) for item in parsed
    ):
        msg = "criteria must contain at least one PeriodicConvergenceCriterion"
        raise ValueError(msg)
    names = tuple(item.observable for item in parsed)
    if len(set(names)) != len(names):
        msg = "criteria must name unique observables"
        raise ValueError(msg)
    return parsed


def _ladder_runtime_fingerprint() -> str:
    payload = {
        "schema": "mlx-atomistic.periodic-convergence-runtime.v1",
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "default_device": str(mx.default_device()),
        "eigensolve": _eigensolve_provenance(),
    }
    return sha256_bytes(canonical_json_bytes(payload))


def _ladder_calculation_fingerprint(
    *,
    source_fingerprint: str,
    runtime_fingerprint: str,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None,
    config: PeriodicSCFConfig | None,
    xc_functional: ExchangeCorrelationFunctional | None,
    ewald_tolerance: float,
) -> str:
    scf_config = PeriodicSCFConfig() if config is None else config
    payload = {
        "schema": "mlx-atomistic.periodic-cutoff-ladder-point.v1",
        "source_fingerprint": source_fingerprint,
        "runtime_fingerprint": runtime_fingerprint,
        "cutoff_hartree": float(cutoff_hartree),
        "kpoint_mesh": kpoint_mesh.to_dict(),
        "n_bands": None if n_bands is None else int(n_bands),
        "xc_name": (
            "default"
            if xc_functional is None
            else str(getattr(xc_functional, "name", type(xc_functional).__name__))
        ),
        "scf_config": _config_payload(scf_config),
        "ewald_tolerance": float(ewald_tolerance),
    }
    return sha256_bytes(canonical_json_bytes(payload))


@dataclass(frozen=True)
class CutoffLadderResult:
    """Plane-wave kinetic cutoff convergence ladder against the highest cutoff.

    Attributes:
        cutoffs_hartree: Evaluated plane-wave cutoffs in ascending Hartree order.
        reference_cutoff_hartree: Highest cutoff used as the convergence check.
        energies_hartree: Converged total energies aligned with
            ``cutoffs_hartree``.
        forces_hartree_per_bohr: Read-only ``(n_ions, 3)`` float64 force arrays
            aligned with ``cutoffs_hartree``.
        points: Source-bound `PeriodicConvergencePoint` records aligned with
            ``cutoffs_hartree``.
        comparisons: `PeriodicConvergenceReport` comparisons of each lower
            cutoff against ``reference_cutoff_hartree``.
        criteria: Convergence criteria evaluated across the ladder.
        passed_by_cutoff: Immutable mapping from each cutoff in
            ``cutoffs_hartree`` to whether its comparison passed (the reference
            cutoff maps to ``True``).
        scf_results: Converged `PeriodicSCFResult` instances per cutoff.
        force_results: Evaluated `PeriodicForceResult` instances per cutoff.
    """

    cutoffs_hartree: tuple[float, ...]
    reference_cutoff_hartree: float
    energies_hartree: tuple[float, ...]
    forces_hartree_per_bohr: tuple[np.ndarray, ...]
    points: tuple[PeriodicConvergencePoint, ...]
    comparisons: tuple[PeriodicConvergenceReport, ...]
    criteria: tuple[PeriodicConvergenceCriterion, ...]
    passed_by_cutoff: Mapping[float, bool]
    scf_results: tuple[PeriodicSCFResult, ...]
    force_results: tuple[PeriodicForceResult, ...]

    def __post_init__(self) -> None:
        readonly_forces = []
        for force in self.forces_hartree_per_bohr:
            arr = np.array(force, dtype=np.float64, copy=True)
            arr.setflags(write=False)
            readonly_forces.append(arr)
        object.__setattr__(self, "forces_hartree_per_bohr", tuple(readonly_forces))
        object.__setattr__(
            self,
            "passed_by_cutoff",
            MappingProxyType(
                {float(key): bool(value) for key, value in self.passed_by_cutoff.items()}
            ),
        )

    @property
    def first_converged_cutoff_hartree(self) -> float | None:
        """Return the lowest non-reference cutoff passing all criteria, or ``None``."""

        for report in self.comparisons:
            if report.passed:
                return float(report.baseline.parameter_value)
        return None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe summary of the cutoff convergence ladder."""

        return {
            "cutoffs_hartree": list(self.cutoffs_hartree),
            "reference_cutoff_hartree": self.reference_cutoff_hartree,
            "energies_hartree": list(self.energies_hartree),
            "forces_hartree_per_bohr": [arr.tolist() for arr in self.forces_hartree_per_bohr],
            "points": [point.to_dict() for point in self.points],
            "comparisons": [report.to_dict() for report in self.comparisons],
            "criteria": [criterion.to_dict() for criterion in self.criteria],
            "passed_by_cutoff": {
                str(cutoff): passed for cutoff, passed in self.passed_by_cutoff.items()
            },
            "first_converged_cutoff_hartree": self.first_converged_cutoff_hartree,
        }


def run_cutoff_convergence_ladder(
    system: PeriodicDFTSystem,
    *,
    cutoffs_hartree: Sequence[float],
    kpoint_mesh: KPointMesh,
    criteria: Sequence[PeriodicConvergenceCriterion] | None = None,
    n_bands: int | None = None,
    config: PeriodicSCFConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    ewald_tolerance: float = 1.0e-10,
) -> CutoffLadderResult:
    """Run periodic SCF and analytic forces across a plane-wave cutoff ladder.

    Evaluates `run_periodic_scf` and `periodic_scf_forces` at each unique
    cutoff in ascending order, then compares every cutoff below
    ``max(cutoffs_hartree)`` against the highest-cutoff reference through
    `compare_periodic_convergence`. Every requested cutoff must fit its full
    plane-wave wavefunction sphere on ``system.grid`` for all mesh k-points
    without clipping, while leaving density-grid resolution explicit to the
    caller.

    Args:
        system: Periodic DFT system with GTH or UPF pseudopotentials.
        cutoffs_hartree: Non-empty sequence of unique positive kinetic cutoffs
            in Hartree.
        kpoint_mesh: Weighted reduced-coordinate k-point mesh.
        criteria: Optional sequence of `PeriodicConvergenceCriterion` tolerances.
            Defaults to 1e-3 Ha/atom energy and 1e-3 Ha/bohr max-abs force
            difference criteria.
        n_bands: Optional computed band count forwarded to `run_periodic_scf`.
            Defaults to ``None``.
        config: Optional `PeriodicSCFConfig` forwarded to `run_periodic_scf`.
            Defaults to ``None``.
        xc_functional: Optional exchange-correlation functional forwarded to
            `run_periodic_scf`. Defaults to ``None``.
        ewald_tolerance: Real/reciprocal Ewald truncation target forwarded to
            `periodic_scf_forces`. Defaults to ``1e-10``.

    Returns:
        A `CutoffLadderResult` containing per-cutoff energies, forces,
        source-bound points, convergence reports, and pass/fail status.

    Raises:
        TypeError: If ``system``, ``kpoint_mesh``, ``cutoffs_hartree``, or
            ``criteria`` has an unsupported type.
        ValueError: If cutoffs or criteria are invalid, or if any SCF step
            fails to converge before force evaluation.
    """

    if not isinstance(system, PeriodicDFTSystem):
        msg = "system must be a PeriodicDFTSystem"
        raise TypeError(msg)
    if not isinstance(kpoint_mesh, KPointMesh):
        msg = "kpoint_mesh must be a KPointMesh"
        raise TypeError(msg)
    if (
        isinstance(ewald_tolerance, bool)
        or not isinstance(ewald_tolerance, (int, float, np.integer, np.floating))
        or not np.isfinite(float(ewald_tolerance))
        or float(ewald_tolerance) <= 0.0
    ):
        msg = "ewald_tolerance must be finite and positive"
        raise ValueError(msg)
    cutoffs = _validated_cutoffs(cutoffs_hartree)
    resolved_criteria = _validated_ladder_criteria(criteria)
    if any(point.coordinate_system != "reduced" for point in kpoint_mesh.points):
        msg = "periodic cutoff convergence requires reduced-coordinate k-points"
        raise ValueError(msg)
    for cutoff in cutoffs:
        _validate_kpoints_cutoff_grid_coverage(
            system.grid,
            cutoff,
            kpoint_mesh.points,
            context="periodic cutoff convergence",
        )

    source_fp = system.fingerprint
    runtime_fp = _ladder_runtime_fingerprint()

    scf_results: list[PeriodicSCFResult] = []
    force_results: list[PeriodicForceResult] = []
    energies: list[float] = []
    forces_list: list[np.ndarray] = []

    for cutoff in cutoffs:
        scf = run_periodic_scf(
            system,
            cutoff_hartree=cutoff,
            kpoint_mesh=kpoint_mesh,
            n_bands=n_bands,
            config=config,
            xc_functional=xc_functional,
        )
        force = periodic_scf_forces(
            system,
            scf,
            ewald_tolerance=ewald_tolerance,
        )
        scf_results.append(scf)
        force_results.append(force)
        energies.append(float(scf.total_energy))
        forces_list.append(np.asarray(force.forces, dtype=np.float64))

    ref_forces = forces_list[-1]
    ion_count = float(system.ion_count)
    points: list[PeriodicConvergencePoint] = []
    for cutoff, energy, force_arr, force_res in zip(
        cutoffs,
        energies,
        forces_list,
        force_results,
        strict=True,
    ):
        diff = force_arr - ref_forces
        max_abs_diff = float(np.max(np.abs(diff)))
        rms_diff = float(np.sqrt(np.mean(diff * diff)))
        calc_fp = _ladder_calculation_fingerprint(
            source_fingerprint=source_fp,
            runtime_fingerprint=runtime_fp,
            cutoff_hartree=cutoff,
            kpoint_mesh=kpoint_mesh,
            n_bands=n_bands,
            config=config,
            xc_functional=xc_functional,
            ewald_tolerance=ewald_tolerance,
        )
        points.append(
            PeriodicConvergencePoint(
                parameter_value=cutoff,
                calculation_fingerprint=calc_fp,
                source_fingerprint=source_fp,
                runtime_fingerprint=runtime_fp,
                observables={
                    "total_energy_hartree": energy,
                    "energy_hartree_per_atom": energy / ion_count,
                    "max_force_hartree_per_bohr": float(force_res.max_force),
                    "force_max_abs_difference_hartree_per_bohr": max_abs_diff,
                    "force_rms_difference_hartree_per_bohr": rms_diff,
                },
            )
        )

    reference_point = points[-1]
    comparisons: list[PeriodicConvergenceReport] = []
    passed_by_cutoff: dict[float, bool] = {}
    for cutoff, point in zip(cutoffs[:-1], points[:-1], strict=True):
        report = compare_periodic_convergence(
            "cutoff_hartree",
            point,
            reference_point,
            resolved_criteria,
        )
        comparisons.append(report)
        passed_by_cutoff[cutoff] = report.passed
    passed_by_cutoff[cutoffs[-1]] = True

    return CutoffLadderResult(
        cutoffs_hartree=cutoffs,
        reference_cutoff_hartree=cutoffs[-1],
        energies_hartree=tuple(energies),
        forces_hartree_per_bohr=tuple(forces_list),
        points=tuple(points),
        comparisons=tuple(comparisons),
        criteria=resolved_criteria,
        passed_by_cutoff=passed_by_cutoff,
        scf_results=tuple(scf_results),
        force_results=tuple(force_results),
    )
