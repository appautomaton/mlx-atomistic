"""Controlled finite-difference stress for periodic plane-wave DFT."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.dft._memory import _bounded_dft_allocator
from mlx_atomistic.dft._periodic_analytic_stress import (
    _analytic_stress_workspace_bytes,
    _evaluate_periodic_analytic_stress,
    _spin_analytic_stress_workspace_bytes,
)
from mlx_atomistic.dft._periodic_frozen_energy import (
    _evaluate_periodic_frozen_energy,
    _evaluate_periodic_spin_frozen_energy,
    _frozen_energy_workspace_bytes,
    _spin_frozen_energy_workspace_bytes,
)
from mlx_atomistic.dft._periodic_models import (
    PeriodicDFTSystem,
    PeriodicFermiDiracSmearing,
    PeriodicKPointResult,
    PeriodicSCFConfig,
    PeriodicSCFResult,
)
from mlx_atomistic.dft._periodic_pseudopotential_runtime import (
    _validate_periodic_upf_nlcc_execution,
)
from mlx_atomistic.dft._periodic_spin_validation import (
    _validate_compact_orbital_finiteness,
    _validate_converged_fixed_spin_source,
    _validated_spin_channel_metadata,
)
from mlx_atomistic.dft._runtime_observer import RuntimeObserver
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.kpoints import KPointMesh
from mlx_atomistic.dft.periodic_scf import (
    _run_periodic_scf_fixed_topology,
    run_periodic_scf,
)
from mlx_atomistic.dft.potentials import _RECIPROCAL_DATA_CACHE_LIMIT
from mlx_atomistic.dft.spin_gga import ProductionSpinPBEExchangeCorrelation
from mlx_atomistic.dft.xc import ExchangeCorrelationFunctional

HARTREE_PER_BOHR3_TO_GPA = 29421.02648438959

PeriodicStressMode = Literal["isotropic", "diagonal", "symmetric"]
PeriodicStressElectronicResponse = Literal["frozen_variational", "reconverged"]

_STRAIN_COMPONENTS = (
    ("xx", 0, 0),
    ("yy", 1, 1),
    ("zz", 2, 2),
    ("yz", 1, 2),
    ("xz", 0, 2),
    ("xy", 0, 1),
)


@dataclass(frozen=True)
class PeriodicStressConfig:
    """Shared controls for analytic stress and its numerical oracle.

    Args:
        mode: `isotropic`, `diagonal`, or complete `symmetric` stress.
        strain_step: Dimensionless central-difference oracle strain.
        electronic_response: Oracle response: `frozen_variational` or
            diagnostic `reconverged`.
        variational_energy_tolerance: Maximum base frozen-functional mismatch
            in Hartree.
        stress_consistency_tolerance: Maximum oracle stress disagreement
            between primary and doubled frozen-variational strain steps.
        reuse_scf_state: Seed diagnostic reconverged oracle SCFs from the converged
            base density and compact orbitals.
        require_fixed_basis_topology: Transport the base integer-G topology in
            every oracle branch instead of reselecting at the cutoff.
    """

    mode: PeriodicStressMode = "symmetric"
    strain_step: float = 1.0e-3
    electronic_response: PeriodicStressElectronicResponse = "frozen_variational"
    variational_energy_tolerance: float = 5.0e-5
    stress_consistency_tolerance: float = 2.0e-5
    reuse_scf_state: bool = True
    require_fixed_basis_topology: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"isotropic", "diagonal", "symmetric"}:
            raise ValueError("stress mode must be 'isotropic', 'diagonal', or 'symmetric'")
        if (
            isinstance(self.strain_step, (bool, np.bool_))
            or not np.isfinite(self.strain_step)
            or not 0.0 < self.strain_step < 0.1
        ):
            raise ValueError("strain_step must be finite and lie in (0, 0.1)")
        if self.electronic_response not in {"frozen_variational", "reconverged"}:
            raise ValueError(
                "electronic_response must be 'frozen_variational' or 'reconverged'"
            )
        if (
            isinstance(self.variational_energy_tolerance, (bool, np.bool_))
            or not np.isfinite(self.variational_energy_tolerance)
            or self.variational_energy_tolerance <= 0.0
        ):
            raise ValueError("variational_energy_tolerance must be finite and positive")
        if (
            isinstance(self.stress_consistency_tolerance, (bool, np.bool_))
            or not np.isfinite(self.stress_consistency_tolerance)
            or self.stress_consistency_tolerance <= 0.0
        ):
            raise ValueError("stress_consistency_tolerance must be finite and positive")
        if type(self.reuse_scf_state) is not bool:
            raise ValueError("reuse_scf_state must be bool")
        if type(self.require_fixed_basis_topology) is not bool:
            raise ValueError("require_fixed_basis_topology must be bool")
        if (
            self.electronic_response == "frozen_variational"
            and not self.require_fixed_basis_topology
        ):
            raise ValueError(
                "frozen_variational response requires fixed basis topology"
            )

    def to_dict(self) -> dict[str, object]:
        """Return canonical JSON-safe stress controls."""

        return {
            "mode": self.mode,
            "strain_step": self.strain_step,
            "electronic_response": self.electronic_response,
            "variational_energy_tolerance_hartree": (
                self.variational_energy_tolerance
            ),
            "stress_consistency_tolerance_hartree_per_bohr3": (
                self.stress_consistency_tolerance
            ),
            "reuse_scf_state": self.reuse_scf_state,
            "require_fixed_basis_topology": self.require_fixed_basis_topology,
        }


@dataclass(frozen=True)
class PeriodicStressSample:
    """One converged strained-energy sample."""

    component: str
    level: str
    sign: int
    strain: np.ndarray
    energy: float
    energy_by_term: dict[str, float]
    volume: float
    scf_iterations: int | None
    density_residual: float | None
    energy_delta: float | None
    used_density_continuation: bool
    active_counts: tuple[int, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe strained sample."""

        return {
            "component": self.component,
            "level": self.level,
            "sign": self.sign,
            "strain": np.asarray(self.strain, dtype=np.float64).tolist(),
            "energy_hartree": self.energy,
            "energy_by_term_hartree": dict(self.energy_by_term),
            "volume_bohr3": self.volume,
            "scf_iterations": self.scf_iterations,
            "density_residual": self.density_residual,
            "energy_delta_hartree": self.energy_delta,
            "used_density_continuation": self.used_density_continuation,
            "active_counts": list(self.active_counts),
        }


@dataclass(frozen=True)
class PeriodicStressResult:
    """Compression-positive stress from a converged periodic free energy."""

    stress: np.ndarray
    pressure: float
    base_scf: PeriodicSCFResult
    samples: tuple[PeriodicStressSample, ...]
    config: PeriodicStressConfig
    elapsed_ms: float
    scf_evaluations: int
    continuation_density_uses: int
    effective_strain_steps: dict[str, float] = field(default_factory=dict)
    base_variational_energy_error: float | None = None
    stress_consistency_errors: dict[str, float] = field(default_factory=dict)
    method: Literal["analytic", "finite_difference"] = "finite_difference"
    base_energy_by_term: dict[str, float] = field(default_factory=dict)

    @property
    def stress_gpa(self) -> np.ndarray:
        """Return the compression-positive stress tensor in GPa."""

        return np.asarray(self.stress, dtype=np.float64) * HARTREE_PER_BOHR3_TO_GPA

    @property
    def pressure_gpa(self) -> float:
        """Return hydrostatic pressure in GPa."""

        return self.pressure * HARTREE_PER_BOHR3_TO_GPA

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe stress report without dense electronic arrays."""

        return {
            "stress_hartree_per_bohr3": np.asarray(
                self.stress,
                dtype=np.float64,
            ).tolist(),
            "stress_gpa": self.stress_gpa.tolist(),
            "pressure_hartree_per_bohr3": self.pressure,
            "pressure_gpa": self.pressure_gpa,
            "sign_convention": "compression-positive",
            "energy_convention": (
                "helmholtz_free_energy"
                if self.base_scf.smearing_width_hartree is not None
                else "total_energy"
            ),
            "method": self.method,
            "base_energy_by_term_hartree": dict(self.base_energy_by_term),
            "config": self.config.to_dict(),
            "elapsed_ms": self.elapsed_ms,
            "scf_evaluations": self.scf_evaluations,
            "continuation_density_uses": self.continuation_density_uses,
            "effective_strain_steps": dict(self.effective_strain_steps),
            "base_variational_energy_error_hartree": (
                self.base_variational_energy_error
            ),
            "stress_consistency_errors_hartree_per_bohr3": dict(
                self.stress_consistency_errors
            ),
            "samples": [sample.to_dict() for sample in self.samples],
        }


def _component_strain(component: tuple[str, int, int]) -> np.ndarray:
    _name, first, second = component
    strain = np.zeros((3, 3), dtype=np.float64)
    if first == second:
        strain[first, second] = 1.0
    else:
        strain[first, second] = 0.5
        strain[second, first] = 0.5
    return strain


def _requested_components(mode: PeriodicStressMode) -> tuple[tuple[str, int, int], ...]:
    if mode == "diagonal":
        return _STRAIN_COMPONENTS[:3]
    if mode == "symmetric":
        return _STRAIN_COMPONENTS
    return ()


def _result_kpoints(result: PeriodicSCFResult):
    return result.spin_channels[0].kpoints if result.spin_channels else result.kpoints


def _active_integer_sets(result: PeriodicSCFResult) -> tuple[np.ndarray, ...]:
    return tuple(
        np.asarray(point.basis.active_integer_g, dtype=np.int32)
        for point in _result_kpoints(result)
    )


def _active_counts(result: PeriodicSCFResult) -> tuple[int, ...]:
    return tuple(int(point.basis.active_count) for point in _result_kpoints(result))


def _explicit_xc_name(xc_functional: object) -> str | None:
    name = getattr(xc_functional, "name", None)
    if isinstance(name, str) and name:
        return name
    return None


def _validate_smearing_match(
    result: PeriodicSCFResult,
    scf_config: PeriodicSCFConfig,
    *,
    label: str,
) -> None:
    base_width = result.smearing_width_hartree
    if base_width is not None and (
        isinstance(base_width, (bool, np.bool_))
        or not np.isfinite(base_width)
        or float(base_width) <= 0.0
    ):
        raise ValueError(f"{label} smearing_width_hartree must be finite and positive")
    requested = scf_config.smearing
    if base_width is None and requested is not None:
        raise ValueError(
            f"{label} uses fixed occupations, which conflicts with requested smearing"
        )
    if base_width is not None and requested is None:
        raise ValueError(
            f"{label} uses Fermi-Dirac smearing, which conflicts with explicit "
            "fixed-occupation scf_config"
        )
    if (
        base_width is not None
        and requested is not None
        and not np.isclose(
            requested.width_hartree,
            float(base_width),
            rtol=1.0e-12,
            atol=0.0,
        )
    ):
        raise ValueError(
            f"{label} smearing width {float(base_width):.6g} Ha does not match "
            f"requested smearing width {requested.width_hartree:.6g} Ha"
        )


def _validate_xc_match(
    result: PeriodicSCFResult,
    xc_functional: ExchangeCorrelationFunctional | None,
    *,
    label: str,
) -> None:
    source_name = result._xc_functional_name
    if not isinstance(source_name, str) or not source_name:
        return
    requested = (
        ProductionPBEExchangeCorrelation()
        if xc_functional is None
        else xc_functional
    )
    requested_name = _explicit_xc_name(requested)
    if requested_name is not None and source_name != requested_name:
        raise ValueError(
            f"{label} XC functional {source_name!r} does not match requested "
            f"XC functional {requested_name!r}"
        )


def _validate_scf_state(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None,
    label: str,
    scf_config: PeriodicSCFConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
) -> int:
    if not isinstance(result, PeriodicSCFResult):
        raise TypeError(f"{label} must be PeriodicSCFResult")
    if result.spin_channels:
        raise ValueError(
            f"{label} is spin-polarized, which periodic stress does not support"
        )
    if result.point_group_symmetry_reduced:
        raise ValueError(
            f"{label} uses point-group symmetry reduction, which stress does not support"
        )
    if (
        not result.converged
        or not np.isfinite(result.total_energy)
        or not np.isfinite(result.electron_count)
        or abs(result.electron_count - system.electron_count) > 1.0e-4
        or result.system_fingerprint != system.fingerprint
    ):
        raise ValueError(f"{label} must be a converged finite state for the exact system")
    # The system fingerprint identifies the geometry and Hamiltonian inputs.
    # A different basis or mesh can still have exactly that fingerprint.
    if n_bands is not None and (type(n_bands) is not int or n_bands < 1):
        raise ValueError("n_bands must be a positive integer")
    if scf_config is not None:
        _validate_smearing_match(result, scf_config, label=label)
        _validate_xc_match(result, xc_functional, label=label)
    if len(result.kpoints) != len(kpoint_mesh.points):
        raise ValueError(f"{label} k-point count does not match the requested mesh")
    stored_bands: int | None = None
    for point, expected in zip(result.kpoints, kpoint_mesh.points, strict=True):
        if point.basis.cutoff_hartree != cutoff_hartree:
            raise ValueError(f"{label} plane-wave cutoff does not match cutoff_hartree")
        if (
            expected.coordinate_system != "reduced"
            or point.reduced_kpoint != expected.vector
            # A reconstructed mesh normalizes weights a second time.
            or not np.isclose(point.weight, expected.weight, rtol=8 * np.finfo(float).eps, atol=0)
        ):
            raise ValueError(f"{label} k-point coordinates or weights do not match the mesh")
        eig_shape = tuple(point.eigen.eigenvalues.shape)
        if len(eig_shape) != 1 or eig_shape[0] < 1:
            raise ValueError(f"{label} k-point eigenvalues must be non-empty 1D arrays")
        band_count = int(eig_shape[0])
        if stored_bands is None:
            stored_bands = band_count
        elif band_count != stored_bands:
            raise ValueError(f"{label} k-points have inconsistent band counts")
        if n_bands is not None and band_count != n_bands:
            raise ValueError(f"{label} band count does not match n_bands")
    if stored_bands is None:
        raise ValueError(f"{label} has no k-point band spectra")
    return stored_bands


def _resolve_stress_request(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None,
    config: PeriodicStressConfig | None,
    scf_config: PeriodicSCFConfig | None,
    xc_functional: ExchangeCorrelationFunctional | ProductionSpinPBEExchangeCorrelation | None,
    base_result: PeriodicSCFResult | None,
    route_label: str,
) -> tuple[
    PeriodicStressConfig,
    PeriodicSCFConfig,
    ExchangeCorrelationFunctional | ProductionSpinPBEExchangeCorrelation,
]:
    if not isinstance(system, PeriodicDFTSystem):
        raise TypeError("system must be PeriodicDFTSystem")
    if not isinstance(kpoint_mesh, KPointMesh):
        raise TypeError("kpoint_mesh must be KPointMesh")
    if kpoint_mesh.point_group_symmetry_reduced:
        raise ValueError(
            f"{route_label} does not support point-group-reduced k-point meshes"
        )
    if (
        isinstance(cutoff_hartree, (bool, np.bool_))
        or not np.isfinite(cutoff_hartree)
        or cutoff_hartree <= 0.0
    ):
        raise ValueError("cutoff_hartree must be finite and positive")
    if n_bands is not None and (type(n_bands) is not int or n_bands < 1):
        raise ValueError("n_bands must be a positive integer")
    resolved = PeriodicStressConfig() if config is None else config
    if not isinstance(resolved, PeriodicStressConfig):
        raise TypeError("config must be PeriodicStressConfig")
    if scf_config is not None and not isinstance(scf_config, PeriodicSCFConfig):
        raise TypeError("scf_config must be PeriodicSCFConfig")
    if base_result is not None and not isinstance(base_result, PeriodicSCFResult):
        raise TypeError("base_result must be PeriodicSCFResult")

    config_has_spin = scf_config is not None and scf_config.spin is not None
    base_has_spin = base_result is not None and bool(base_result.spin_channels)
    if config_has_spin or base_has_spin:
        if not config_has_spin:
            raise ValueError(
                "base_result is spin-polarized and requires explicit "
                "fixed_magnetization scf_config"
            )
        assert scf_config is not None and scf_config.spin is not None
        if resolved.electronic_response != "frozen_variational":
            raise ValueError(
                f"collinear spin {route_label} supports "
                "frozen_variational response only"
            )
        if scf_config.spin.mode != "fixed_magnetization":
            raise ValueError(
                f"collinear spin {route_label} supports fixed_magnetization mode only"
            )
        if scf_config.smearing is not None or (
            base_result is not None and base_result.smearing_width_hartree is not None
        ):
            raise ValueError(
                f"collinear spin {route_label} requires fixed "
                "integer occupations without smearing"
            )
        if scf_config.hpsi_precision != "standard":
            raise ValueError(
                f"collinear spin {route_label} requires standard Hpsi precision"
            )
        if (
            xc_functional is not None
            and type(xc_functional) is not ProductionSpinPBEExchangeCorrelation
        ):
            raise ValueError(
                f"collinear spin {route_label} supports "
                "ProductionSpinPBEExchangeCorrelation only"
            )
        if base_result is not None and not base_has_spin:
            raise ValueError(
                "base_result must be a collinear spin PeriodicSCFResult when "
                "spin is configured"
            )
        spin_functional = (
            ProductionSpinPBEExchangeCorrelation()
            if xc_functional is None
            else xc_functional
        )
        _validate_periodic_upf_nlcc_execution(
            system.pseudopotentials,
            spin=scf_config.spin,
            smearing=(
                scf_config.smearing is not None
                or (
                    base_result is not None
                    and base_result.smearing_width_hartree is not None
                )
            ),
            xc_functional=spin_functional,
            xc_functional_name=(
                base_result._xc_functional_name
                if base_result is not None
                else None
            ),
            require_xc_functional_name=base_result is not None,
            hpsi_precision=scf_config.hpsi_precision,
            point_group_symmetry_reduced=(
                kpoint_mesh.point_group_symmetry_reduced
                or (
                    base_result is not None
                    and base_result.point_group_symmetry_reduced
                )
            ),
            allow_gpu=True,
            allow_fixed_collinear_spin=True,
        )
        return resolved, scf_config, spin_functional

    if scf_config is not None:
        resolved_scf = scf_config
    elif base_result is not None and base_result.smearing_width_hartree is not None:
        base_width = base_result.smearing_width_hartree
        if (
            isinstance(base_width, (bool, np.bool_))
            or not np.isfinite(base_width)
            or float(base_width) <= 0.0
        ):
            raise ValueError(
                "base_result smearing_width_hartree must be finite and positive"
            )
        resolved_scf = PeriodicSCFConfig(
            smearing=PeriodicFermiDiracSmearing(width_hartree=float(base_width))
        )
    else:
        resolved_scf = PeriodicSCFConfig()

    functional = (
        ProductionPBEExchangeCorrelation()
        if xc_functional is None
        else xc_functional
    )
    _validate_periodic_upf_nlcc_execution(
        system.pseudopotentials,
        spin=False,
        smearing=(
            resolved_scf.smearing is not None
            or (
                base_result is not None
                and base_result.smearing_width_hartree is not None
            )
        ),
        xc_functional=functional,
        xc_functional_name=(
            base_result._xc_functional_name
            if base_result is not None
            else None
        ),
        require_xc_functional_name=base_result is not None,
        hpsi_precision=resolved_scf.hpsi_precision,
        point_group_symmetry_reduced=(
            kpoint_mesh.point_group_symmetry_reduced
            or (
                base_result is not None
                and base_result.point_group_symmetry_reduced
            )
        ),
        allow_gpu=True,
    )
    return resolved, resolved_scf, functional


def _topology_matches(
    reference: tuple[np.ndarray, ...],
    candidate: PeriodicSCFResult,
) -> bool:
    observed = _active_integer_sets(candidate)
    return len(reference) == len(observed) and all(
        np.array_equal(left, right)
        for left, right in zip(reference, observed, strict=True)
    )


@dataclass(frozen=True)
class _PreparedStressInputs:
    """Validated inputs shared by analytic and finite-difference stress."""

    resolved: PeriodicStressConfig
    resolved_scf: PeriodicSCFConfig
    functional: ExchangeCorrelationFunctional | ProductionSpinPBEExchangeCorrelation
    base_result: PeriodicSCFResult
    scf_evaluations: int
    resolved_n_bands: int
    is_spin: bool
    spin_occupied_counts: tuple[int, int] | None = None
    spin_owned_by_channel: tuple[
        tuple[PeriodicKPointResult, ...],
        tuple[PeriodicKPointResult, ...],
    ] | None = None


def _prepare_stress_inputs(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None,
    config: PeriodicStressConfig | None,
    scf_config: PeriodicSCFConfig | None,
    xc_functional: ExchangeCorrelationFunctional | ProductionSpinPBEExchangeCorrelation | None,
    observer: RuntimeObserver | None,
    base_result: PeriodicSCFResult | None,
    route_label: str,
) -> _PreparedStressInputs:
    resolved, resolved_scf, functional = _resolve_stress_request(
        system,
        cutoff_hartree=cutoff_hartree,
        kpoint_mesh=kpoint_mesh,
        n_bands=n_bands,
        config=config,
        scf_config=scf_config,
        xc_functional=xc_functional,
        base_result=base_result,
        route_label=route_label,
    )
    is_spin = resolved_scf.spin is not None
    scf_evaluations = 0
    if base_result is None:
        base_result = run_periodic_scf(
            system,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
            n_bands=n_bands,
            config=resolved_scf,
            xc_functional=None if is_spin else xc_functional,
            observer=observer,
        )
        scf_evaluations = 1

    if is_spin:
        assert resolved_scf.spin is not None
        assert isinstance(functional, ProductionSpinPBEExchangeCorrelation)
        base_result = _validate_converged_fixed_spin_source(
            system,
            base_result,
            context="collinear spin periodic stress",
            system_context="periodic spin stress system",
        )
        spin_meta = _validated_spin_channel_metadata(
            system,
            base_result,
            cell_matrix=np.asarray(system.grid.cell.matrix, dtype=np.float64),
            context="collinear spin periodic stress",
            system_context="periodic spin stress system",
            require_compact_states=True,
            require_consistent_cutoff=True,
            require_integrated_magnetization=True,
            expected_kpoint_mesh=kpoint_mesh,
            expected_cutoff_hartree=cutoff_hartree,
            expected_n_bands=n_bands,
            expected_magnetization=resolved_scf.spin.magnetization,
            require_explicit_owner_indices=True,
        )
        if spin_meta.occupied_band_counts is None:
            raise ValueError(
                "collinear spin periodic stress requires fixed integer channel occupations"
            )
        return _PreparedStressInputs(
            resolved=resolved,
            resolved_scf=resolved_scf,
            functional=functional,
            base_result=base_result,
            scf_evaluations=scf_evaluations,
            resolved_n_bands=spin_meta.band_count,
            is_spin=True,
            spin_occupied_counts=spin_meta.occupied_band_counts,
            spin_owned_by_channel=spin_meta.owned_by_channel,
        )

    resolved_n_bands = _validate_scf_state(
        system,
        base_result,
        cutoff_hartree=cutoff_hartree,
        kpoint_mesh=kpoint_mesh,
        n_bands=n_bands,
        label="base_result",
        scf_config=resolved_scf,
        xc_functional=xc_functional,
    )
    return _PreparedStressInputs(
        resolved=resolved,
        resolved_scf=resolved_scf,
        functional=functional,
        base_result=base_result,
        scf_evaluations=scf_evaluations,
        resolved_n_bands=resolved_n_bands,
        is_spin=False,
    )


@_bounded_dft_allocator()
def periodic_analytic_stress(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None = None,
    config: PeriodicStressConfig | None = None,
    scf_config: PeriodicSCFConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    observer: RuntimeObserver | None = None,
    base_result: PeriodicSCFResult | None = None,
) -> PeriodicStressResult:
    """Evaluate compression-positive periodic stress by energy differentiation.

    Args:
        system: Periodic GTH or scalar norm-conserving UPF system at the
            current cell. Scalar norm-conserving UPF inputs with nonlinear
            core correction are supported on CPU or Metal for spin-unpolarized
            fixed-occupation ``ProductionPBEExchangeCorrelation`` states and
            differentiate core volume normalization, core radial response,
            and the total-density PBE gradient with respect to cell strain
            (using float64 host preprocessing and Ewald derivatives, float64
            grid reductions on CPU, and double-float compensated grid
            reductions on Metal). Collinear
            spin analytic stress is supported on CPU and Metal for GTH and
            scalar norm-conserving UPF systems (with or without nonlinear core
            correction) with fixed-magnetization, fixed-occupation
            ``ProductionSpinPBEExchangeCorrelation``, standard ``Hpsi``
            precision, unreduced k-point meshes, and
            ``electronic_response="frozen_variational"``.
        cutoff_hartree: Fixed plane-wave kinetic cutoff in Hartree.
        kpoint_mesh: Fixed reduced-coordinate k-point mesh.
        n_bands: Fixed computed band count. When omitted with ``base_result``,
            the common stored band count across ``base_result.kpoints`` is
            validated and retained.
        config: Tensor mode and analytic admission tolerances.
        scf_config: Exact periodic SCF controls. For unpolarized calculations,
            omitting ``scf_config`` with a smeared ``base_result`` inherits the
            source Fermi-Dirac smearing width, while an explicit ``scf_config``
            must match the source occupation mode and smearing width. Collinear
            spin calculations require explicit ``fixed_magnetization`` controls.
        xc_functional: Exchange-correlation functional. Any explicit name
            conflict against a recorded ``base_result`` functional is rejected
            before frozen-energy evaluation.
        observer: Optional shared runtime observer.
        base_result: Optional converged SCF state for the exact base system.

    Returns:
        Analytic compression-positive stress and its converged base state.

    Raises:
        TypeError: If public inputs have unsupported types.
        ValueError: If state identity, occupation or functional consistency,
            energy reconciliation, or functional support fails.
    """

    started = perf_counter()
    prepared = _prepare_stress_inputs(
        system,
        cutoff_hartree=cutoff_hartree,
        kpoint_mesh=kpoint_mesh,
        n_bands=n_bands,
        config=config,
        scf_config=scf_config,
        xc_functional=xc_functional,
        observer=observer,
        base_result=base_result,
        route_label="analytic stress",
    )
    if prepared.is_spin:
        assert prepared.spin_owned_by_channel is not None
        assert prepared.spin_occupied_counts is not None
        assert isinstance(prepared.functional, ProductionSpinPBEExchangeCorrelation)
        frozen_bytes = _spin_frozen_energy_workspace_bytes(
            system,
            prepared.base_result,
            prepared.spin_owned_by_channel[0],
            band_count=prepared.resolved_n_bands,
            config=prepared.resolved_scf,
        )
        analytic_bytes = _spin_analytic_stress_workspace_bytes(
            system,
            prepared.spin_owned_by_channel[0],
            band_count=prepared.resolved_n_bands,
        )
        peak_bytes = max(frozen_bytes, analytic_bytes)
        _admission.admit(additional_bytes=peak_bytes)
        _validate_compact_orbital_finiteness(
            prepared.spin_owned_by_channel,
            context="collinear spin periodic stress",
        )
        frozen_reference = _evaluate_periodic_spin_frozen_energy(
            system,
            prepared.base_result,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
            config=prepared.resolved_scf,
            spin_xc=prepared.functional,
            observer=observer,
            occupied_band_counts=prepared.spin_occupied_counts,
            owned_by_channel=prepared.spin_owned_by_channel,
            check_base_channel_densities=True,
            retain_densities=True,
        )
        evaluation = _evaluate_periodic_analytic_stress(
            system,
            prepared.base_result,
            xc_functional=prepared.functional,
            mode=prepared.resolved.mode,
            variational_energy_tolerance=prepared.resolved.variational_energy_tolerance,
            frozen_reference=frozen_reference,
            spin_owned_by_channel=prepared.spin_owned_by_channel,
            spin_occupied_band_counts=prepared.spin_occupied_counts,
        )
    else:
        # The frozen energy releases its scratch before the graph starts.
        _admission.admit(
            additional_bytes=max(
                _frozen_energy_workspace_bytes(
                    system,
                    prepared.base_result,
                    cutoff_hartree=cutoff_hartree,
                    band_count=prepared.resolved_n_bands,
                    config=prepared.resolved_scf,
                ),
                _analytic_stress_workspace_bytes(
                    system,
                    prepared.base_result,
                    band_count=prepared.resolved_n_bands,
                ),
            )
        )
        frozen_reference = _evaluate_periodic_frozen_energy(
            system,
            prepared.base_result,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
            config=prepared.resolved_scf,
            xc_functional=prepared.functional,
            observer=observer,
        )
        evaluation = _evaluate_periodic_analytic_stress(
            system,
            prepared.base_result,
            xc_functional=prepared.functional,
            mode=prepared.resolved.mode,
            variational_energy_tolerance=prepared.resolved.variational_energy_tolerance,
            frozen_reference=frozen_reference,
        )
    return PeriodicStressResult(
        stress=evaluation.stress,
        pressure=evaluation.pressure,
        base_scf=prepared.base_result,
        samples=(),
        config=prepared.resolved,
        elapsed_ms=(perf_counter() - started) * 1000.0,
        scf_evaluations=prepared.scf_evaluations,
        continuation_density_uses=0,
        base_variational_energy_error=evaluation.base_energy_error,
        method="analytic",
        base_energy_by_term=evaluation.energy_by_term,
    )


@_bounded_dft_allocator()
def periodic_finite_difference_stress(
    system: PeriodicDFTSystem,
    *,
    cutoff_hartree: float,
    kpoint_mesh: KPointMesh,
    n_bands: int | None = None,
    config: PeriodicStressConfig | None = None,
    scf_config: PeriodicSCFConfig | None = None,
    xc_functional: ExchangeCorrelationFunctional | None = None,
    observer: RuntimeObserver | None = None,
    base_result: PeriodicSCFResult | None = None,
) -> PeriodicStressResult:
    """Evaluate compression-positive periodic stress by central strain.

    Args:
        system: Periodic GTH or scalar norm-conserving UPF system at the
            unstrained cell. Collinear spin frozen finite-difference stress is
            supported on CPU and Metal for GTH and scalar norm-conserving UPF
            systems (with or without nonlinear core correction) with
            fixed-magnetization, fixed-occupation
            ``ProductionSpinPBEExchangeCorrelation``, standard ``Hpsi``
            precision, unreduced k-point meshes, and
            ``electronic_response="frozen_variational"``.
        cutoff_hartree: Fixed plane-wave kinetic cutoff in Hartree.
        kpoint_mesh: Fixed reduced-coordinate k-point mesh.
        n_bands: Fixed computed band count. When omitted with ``base_result``,
            the common stored band count across ``base_result.kpoints`` is
            validated and retained for reconverged strain solves.
        config: Numerical strain and topology controls.
        scf_config: Exact periodic SCF controls. For unpolarized calculations,
            omitting ``scf_config`` with a smeared ``base_result`` inherits the
            source Fermi-Dirac smearing width, while an explicit ``scf_config``
            must match the source occupation mode and smearing width. Collinear
            spin calculations require explicit ``fixed_magnetization`` controls.
        xc_functional: Exchange-correlation functional. Any explicit name
            conflict against a recorded ``base_result`` functional is rejected
            before frozen-energy evaluation, seed preparation, or strained SCF
            runs.
        observer: Optional shared runtime observer.
        base_result: Optional converged SCF state for the exact base system.

    Returns:
        Compression-positive stress, pressure, and every strained sample.

    Raises:
        TypeError: If public inputs have unsupported types.
        ValueError: If SCF convergence, identity, occupation or functional
            consistency, or plane-wave topology fails.
    """

    started = perf_counter()
    prepared = _prepare_stress_inputs(
        system,
        cutoff_hartree=cutoff_hartree,
        kpoint_mesh=kpoint_mesh,
        n_bands=n_bands,
        config=config,
        scf_config=scf_config,
        xc_functional=xc_functional,
        observer=observer,
        base_result=base_result,
        route_label="finite-difference stress",
    )
    resolved = prepared.resolved
    resolved_scf = prepared.resolved_scf
    functional = prepared.functional
    base_result = prepared.base_result
    scf_evaluations = prepared.scf_evaluations
    resolved_n_bands = prepared.resolved_n_bands
    is_spin = prepared.is_spin
    spin_occupied_counts = prepared.spin_occupied_counts
    spin_owned_by_channel = prepared.spin_owned_by_channel
    continuation_uses = 0
    if resolved.electronic_response == "frozen_variational":
        strained_cells = (
            4
            if resolved.mode == "isotropic"
            else 4 * len(_requested_components(resolved.mode))
        )
        # Strained cells populate up to _RECIPROCAL_DATA_CACHE_LIMIT cached reciprocal grids.
        cached_reciprocal_bytes = (
            min(strained_cells, _RECIPROCAL_DATA_CACHE_LIMIT) * 69 * system.grid.size
        )
        if is_spin:
            assert spin_owned_by_channel is not None
            frozen_bytes = _spin_frozen_energy_workspace_bytes(
                system,
                base_result,
                spin_owned_by_channel[0],
                band_count=resolved_n_bands,
                config=resolved_scf,
            )
        else:
            frozen_bytes = _frozen_energy_workspace_bytes(
                system,
                base_result,
                cutoff_hartree=cutoff_hartree,
                band_count=resolved_n_bands,
                config=resolved_scf,
            )
        # Reconverged samples do not come here. Each of their SCF runs reserves its own memory.
        _admission.admit(additional_bytes=frozen_bytes + cached_reciprocal_bytes)
    if is_spin:
        assert spin_owned_by_channel is not None
        _validate_compact_orbital_finiteness(
            spin_owned_by_channel,
            context="collinear spin periodic stress",
        )

    def evaluate_frozen(
        target_system: PeriodicDFTSystem,
        *,
        check_base_densities: bool = False,
    ):
        if is_spin:
            assert spin_occupied_counts is not None
            assert spin_owned_by_channel is not None
            assert isinstance(functional, ProductionSpinPBEExchangeCorrelation)
            return _evaluate_periodic_spin_frozen_energy(
                target_system,
                base_result,
                cutoff_hartree=cutoff_hartree,
                kpoint_mesh=kpoint_mesh,
                config=resolved_scf,
                spin_xc=functional,
                observer=observer,
                occupied_band_counts=spin_occupied_counts,
                owned_by_channel=spin_owned_by_channel,
                check_base_channel_densities=check_base_densities,
            )
        return _evaluate_periodic_frozen_energy(
            target_system,
            base_result,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
            config=resolved_scf,
            xc_functional=xc_functional,
            observer=observer,
        )

    base_variational_error = None
    if resolved.electronic_response == "frozen_variational":
        frozen_base_energy = evaluate_frozen(
            system,
            check_base_densities=is_spin,
        ).total_energy
        base_variational_error = abs(frozen_base_energy - base_result.total_energy)
        if base_variational_error > resolved.variational_energy_tolerance:
            raise ValueError(
                "base frozen variational energy differs from the converged SCF by "
                f"{base_variational_error:.6g} Hartree"
            )
    use_seeds = (
        resolved.electronic_response == "reconverged" and resolved.reuse_scf_state
    )
    reference_topology = (
        _active_integer_sets(base_result)
        if resolved.electronic_response == "reconverged"
        else ()
    )
    base_matrix = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    base_volume = float(system.grid.volume)
    density_seed = base_result.density if use_seeds else None
    coefficient_seed = (
        base_result.continuation_coefficients if use_seeds else None
    )
    samples: list[PeriodicStressSample] = []
    effective_steps: dict[str, float] = {}
    consistency_errors: dict[str, float] = {}

    def strained_system(sign: int, strain: np.ndarray, step: float) -> PeriodicDFTSystem:
        deformation = np.eye(3) + sign * step * strain
        return system.with_cell(base_matrix @ deformation, scale_positions=True)

    def evaluate(
        component: str,
        level: str,
        sign: int,
        strain: np.ndarray,
        step: float,
        strained: PeriodicDFTSystem,
    ) -> tuple[float, PeriodicStressSample, bool]:
        nonlocal scf_evaluations, continuation_uses
        if resolved.electronic_response == "frozen_variational":
            frozen = evaluate_frozen(strained)
            if abs(frozen.electron_count - system.electron_count) > 1.0e-4:
                raise ValueError("frozen variational state changes the electron count")
            sample = PeriodicStressSample(
                component=component,
                level=level,
                sign=sign,
                strain=sign * step * strain,
                energy=frozen.total_energy,
                energy_by_term=frozen.energy_by_term,
                volume=float(strained.grid.volume),
                scf_iterations=None,
                density_residual=None,
                energy_delta=None,
                used_density_continuation=False,
                active_counts=frozen.active_counts,
            )
            return frozen.total_energy, sample, True
        scf_kwargs = {
            "cutoff_hartree": cutoff_hartree,
            "kpoint_mesh": kpoint_mesh,
            "n_bands": resolved_n_bands,
            "config": resolved_scf,
            "xc_functional": xc_functional,
            "initial_density": density_seed,
            "observer": observer,
        }
        if resolved.require_fixed_basis_topology:
            result = _run_periodic_scf_fixed_topology(
                strained,
                basis_integer_g=reference_topology,
                initial_coefficients=coefficient_seed,
                **scf_kwargs,
            )
        else:
            result = run_periodic_scf(strained, **scf_kwargs)
        scf_evaluations += 1
        continuation_uses += int(density_seed is not None)
        _validate_scf_state(
            strained,
            result,
            cutoff_hartree=cutoff_hartree,
            kpoint_mesh=kpoint_mesh,
            n_bands=resolved_n_bands,
            label=f"{component}:{sign:+d}",
            scf_config=resolved_scf,
            xc_functional=xc_functional,
        )
        sample = PeriodicStressSample(
            component=component,
            level=level,
            sign=sign,
            strain=sign * step * strain,
            energy=float(result.total_energy),
            energy_by_term=dict(result.energy_by_term),
            volume=float(strained.grid.volume),
            scf_iterations=int(result.iterations),
            density_residual=float(result.density_residual),
            energy_delta=(
                None if result.energy_delta is None else float(result.energy_delta)
            ),
            used_density_continuation=density_seed is not None,
            active_counts=_active_counts(result),
        )
        return result.total_energy, sample, _topology_matches(reference_topology, result)

    def evaluate_pair(
        component: str,
        strain: np.ndarray,
        *,
        stress_denominator: float,
    ) -> tuple[float, float, float]:
        step = resolved.strain_step
        plus, plus_sample, plus_matches = evaluate(
            component,
            "primary",
            1,
            strain,
            step,
            strained_system(1, strain, step),
        )
        minus, minus_sample, minus_matches = evaluate(
            component,
            "primary",
            -1,
            strain,
            step,
            strained_system(-1, strain, step),
        )
        if resolved.require_fixed_basis_topology and not (
            plus_matches and minus_matches
        ):
            raise ValueError(f"{component} fixed integer-G topology was not preserved")
        samples.extend((plus_sample, minus_sample))
        if resolved.electronic_response == "frozen_variational":
            outer_step = 2.0 * step
            outer_plus, outer_plus_sample, _ = evaluate(
                component,
                "doubled",
                1,
                strain,
                outer_step,
                strained_system(1, strain, outer_step),
            )
            outer_minus, outer_minus_sample, _ = evaluate(
                component,
                "doubled",
                -1,
                strain,
                outer_step,
                strained_system(-1, strain, outer_step),
            )
            samples.extend((outer_plus_sample, outer_minus_sample))
            primary_value = -(plus - minus) / (2.0 * step * stress_denominator)
            doubled_value = -(
                outer_plus - outer_minus
            ) / (2.0 * outer_step * stress_denominator)
            error = abs(primary_value - doubled_value)
            consistency_errors[component] = error
            if error > resolved.stress_consistency_tolerance:
                raise ValueError(
                    f"{component} frozen stress changes by {error:.6g} "
                    "Hartree/bohr^3 across strain scales"
                )
        effective_steps[component] = step
        return plus, minus, step

    stress = np.zeros((3, 3), dtype=np.float64)
    if resolved.mode == "isotropic":
        strain = np.eye(3, dtype=np.float64)
        plus, minus, step = evaluate_pair(
            "isotropic",
            strain,
            stress_denominator=3.0 * base_volume,
        )
        derivative = (plus - minus) / (2.0 * step)
        pressure = -float(derivative) / (3.0 * base_volume)
        np.fill_diagonal(stress, pressure)
    else:
        for component in _requested_components(resolved.mode):
            name, first, second = component
            strain = _component_strain(component)
            plus, minus, step = evaluate_pair(
                name,
                strain,
                stress_denominator=base_volume,
            )
            derivative = (plus - minus) / (2.0 * step)
            value = -float(derivative) / base_volume
            stress[first, second] = value
            stress[second, first] = value
        pressure = float(np.trace(stress) / 3.0)
    return PeriodicStressResult(
        stress=stress,
        pressure=pressure,
        base_scf=base_result,
        samples=tuple(samples),
        config=resolved,
        elapsed_ms=(perf_counter() - started) * 1000.0,
        scf_evaluations=scf_evaluations,
        continuation_density_uses=continuation_uses,
        effective_strain_steps=effective_steps,
        base_variational_energy_error=base_variational_error,
        stress_consistency_errors=consistency_errors,
        method="finite_difference",
        base_energy_by_term=dict(base_result.energy_by_term),
    )
