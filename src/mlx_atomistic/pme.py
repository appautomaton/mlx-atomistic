"""Standalone particle-mesh Ewald electrostatics for small periodic fixtures."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from math import ceil, prod
from typing import Literal, cast

import mlx.core as mx
import numpy as np
from scipy.special import erfc as _scipy_erfc

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, _matmul_3x3, as_mx_array
from mlx_atomistic.metal_kernels import (
    _pme_order5_energy_forces_from_normalized_real_grid,
    _pme_order5_forces_from_normalized_real_grid,
    pme_order5_charge_grid,
)
from mlx_atomistic.neighbors import NeighborBlocks
from mlx_atomistic.nonbonded import (
    FORCE_EVALUATION_SCOPES,
    ForceScopeReport,
    _MoleculeReduction,
    normalize_force_scope,
    normalize_molecule_ids,
)
from mlx_atomistic.runtime import (
    VIRIAL_SUPPORT_ANALYTIC,
    ReadinessReport,
)

PME_EXECUTION_BACKEND = "mlx_fft_cic"
PME_PRODUCTION_EXECUTABLE = True
PME_PRODUCTION_MAX_ATOMS = 100_000
PME_PRODUCTION_MAX_MESH_POINTS = 1_048_576
PME_SUPPORTED_ASSIGNMENT_ORDERS = (2, 4, 5)
PME_BACKGROUND_POLICIES = (
    "reject_non_neutral",
    "uniform_neutralizing_plasma",
)
PME_EXECUTION_PLAN_SCHEMA_VERSION = 1
_ENERGY_SUM_ROW = 1024
# One image shift keeps at most 48 FP32 values per ordered atom pair, with the
# pair virial included. Shifts share a lazy graph up to both group limits. The
# usual 125 shifts of a small system fit in one graph.
_DENSE_SHIFT_PAIR_BYTES = 48 * 4
_DENSE_SHIFT_GROUP_BYTES = 256 << 20
_DENSE_SHIFT_GROUP_COUNT = 128
# Building the shift table takes a tuple, its list slot and an integer (105),
# NumPy's sequence bookkeeping (about 40) and two FP64 rows (48), rounded up.
_SHIFT_TABLE_BYTES = 256
_COMPILED_RECIPROCAL_EVALUATORS: dict[
    tuple[tuple[int, int, int], int, str],
    object,
] = {}
_COMPILED_RECIPROCAL_FORCE_EVALUATORS: dict[
    tuple[tuple[int, int, int], int, str],
    object,
] = {}
_COMPILED_RECIPROCAL_ADD_FORCE_EVALUATORS: dict[
    tuple[tuple[int, int, int], int, str],
    object,
] = {}
PMEBackgroundPolicy = Literal[
    "reject_non_neutral",
    "uniform_neutralizing_plasma",
]


def normalize_pme_background_policy(value: object) -> PMEBackgroundPolicy:
    """Return a supported PME background-charge policy.

    Args:
        value: Policy name to normalize.

    Returns:
        A supported normalized policy string.

    Raises:
        ValueError: If ``value`` is not a supported policy.
    """

    normalized = str(value).strip().lower().replace("-", "_")
    if normalized not in PME_BACKGROUND_POLICIES:
        choices = ", ".join(PME_BACKGROUND_POLICIES)
        msg = f"PME background_policy must be one of: {choices}"
        raise ValueError(msg)
    return cast(PMEBackgroundPolicy, normalized)


@dataclass(frozen=True)
class PMEConfig:
    """Controls for the standalone PME mesh backend."""

    mesh_shape: tuple[int, int, int] = (32, 32, 32)
    alpha: float = 0.35
    real_cutoff: float | None = None
    assignment_order: int = 2
    charge_tolerance: float = 1e-5
    deconvolve_assignment: bool = True
    background_policy: PMEBackgroundPolicy = "reject_non_neutral"

    def __post_init__(self) -> None:
        if len(self.mesh_shape) != 3:
            msg = "mesh_shape must contain exactly three dimensions"
            raise ValueError(msg)
        if any(int(size) != size or size < 4 for size in self.mesh_shape):
            msg = "mesh_shape dimensions must be integers >= 4"
            raise ValueError(msg)
        object.__setattr__(self, "mesh_shape", tuple(int(size) for size in self.mesh_shape))
        alpha = float(self.alpha)
        if not np.isfinite(alpha) or alpha <= 0.0:
            msg = "alpha must be finite and positive"
            raise ValueError(msg)
        object.__setattr__(self, "alpha", alpha)
        if self.real_cutoff is not None:
            real_cutoff = float(self.real_cutoff)
            if not np.isfinite(real_cutoff) or real_cutoff <= 0.0:
                msg = "real_cutoff must be finite and positive when provided"
                raise ValueError(msg)
            object.__setattr__(self, "real_cutoff", real_cutoff)
        charge_tolerance = float(self.charge_tolerance)
        if not np.isfinite(charge_tolerance) or charge_tolerance < 0.0:
            msg = "charge_tolerance must be finite and non-negative"
            raise ValueError(msg)
        object.__setattr__(self, "charge_tolerance", charge_tolerance)
        object.__setattr__(
            self,
            "background_policy",
            normalize_pme_background_policy(self.background_policy),
        )
        object.__setattr__(
            self,
            "assignment_order",
            _validate_assignment_order(self.assignment_order),
        )


class PMEPlanMismatchError(ValueError):
    """Raised when a PME execution plan does not match an evaluation request."""

    def __init__(
        self,
        mismatches: tuple[str, ...],
        *,
        expected_fingerprint: str,
        actual_fingerprint: str,
    ) -> None:
        self.mismatches = mismatches
        self.expected_fingerprint = expected_fingerprint
        self.actual_fingerprint = actual_fingerprint
        fields = ",".join(mismatches)
        super().__init__(
            "pme_execution_plan_mismatch:"
            f"fields={fields}:expected={expected_fingerprint}:actual={actual_fingerprint}"
        )


class PMEExecutionPlan:
    """Reusable cell-invariant reciprocal state for fixed-cell PME evaluation.

    Args:
        cell: Periodic orthorhombic or triclinic cell whose reciprocal state is planned.
        config: PME parameters. Passing ``None`` uses `PMEConfig` defaults.
        coulomb_constant: Coulomb prefactor in the configured unit system.
        dtype: Reciprocal-array dtype. The current backend supports ``float32``.
        backend: PME execution backend identifier. The current backend is
            `PME_EXECUTION_BACKEND`.

    Raises:
        ValueError: If the cell, Coulomb constant, dtype, or backend is unsupported.
    """

    _IMMUTABLE_DEFINITION_FIELDS = frozenset(
        {
            "cell",
            "cell_matrix",
            "cell_lengths",
            "perpendicular_heights",
            "config",
            "real_cutoff",
            "coulomb_constant",
            "dtype",
            "backend",
            "device",
            "influence",
            "wavevectors",
            "grid_size",
            "reciprocal_modes",
            "fingerprint",
            "_signature",
            "_is_orthorhombic",
            "_cell_matrix_np",
            "_cell_matrix_mx",
            "_inv_cell_matrix_np",
            "_inv_cell_matrix_mx",
            "_inv_cell_matrix_T_mx",
            "_cell_lengths_np",
            "_cell_lengths_mx",
            "_inv_cell_lengths_mx",
            "_perpendicular_heights_np",
            "_volume_f64",
            "_influence_rfft",
            "_is_gpu",
        }
    )

    def __setattr__(self, name: str, value: object) -> None:
        if (
            getattr(self, "_definition_frozen", False)
            and name in self._IMMUTABLE_DEFINITION_FIELDS
        ):
            msg = (
                f"PMEExecutionPlan.{name} is immutable, "
                "use rebuild() for defining-input changes"
            )
            raise AttributeError(msg)
        object.__setattr__(self, name, value)

    def __init__(
        self,
        cell: Cell,
        *,
        config: PMEConfig | None = None,
        coulomb_constant: float = 1.0,
        dtype: object = mx.float32,
        backend: str = PME_EXECUTION_BACKEND,
    ) -> None:
        config = _resolve_plan_config(config)
        coulomb_constant = _validate_coulomb_constant(coulomb_constant)
        dtype_name = _normalize_plan_dtype(dtype)
        backend_name = _normalize_plan_backend(backend)
        if dtype_name != "float32":
            msg = "PME execution plans currently support dtype='float32' only"
            raise ValueError(msg)
        if backend_name != PME_EXECUTION_BACKEND:
            msg = (
                "PME execution plan backend is unsupported: "
                f"backend={backend_name!r},supported={PME_EXECUTION_BACKEND!r}"
            )
            raise ValueError(msg)
        (
            cell_matrix,
            inv_cell_matrix,
            cell_lengths,
            perpendicular_heights,
            volume_f64,
        ) = _validated_plan_cell(cell)
        real_cutoff = _resolve_real_cutoff(config, perpendicular_heights)
        device = str(mx.default_device())
        signature = _plan_signature(
            cell_matrix=cell_matrix,
            config=config,
            real_cutoff=real_cutoff,
            coulomb_constant=coulomb_constant,
            dtype=dtype_name,
            backend=backend_name,
            device=device,
        )

        setup_started = time.perf_counter()
        influence_geometry = cell_lengths if cell.is_orthorhombic else cell_matrix
        influence, wavevectors, reciprocal_modes = _influence_function_mx(
            influence_geometry,
            config.mesh_shape,
            alpha=config.alpha,
            coulomb_constant=coulomb_constant,
            deconvolve_assignment=config.deconvolve_assignment,
            assignment_order=config.assignment_order,
        )
        last_axis_modes = config.mesh_shape[-1] // 2 + 1
        influence_rfft = mx.contiguous(influence[..., :last_axis_modes])
        inv_cell_lengths_mx = mx.array(1.0 / cell_lengths, dtype=mx.float32)
        cell_matrix_mx = mx.array(cell_matrix, dtype=mx.float32)
        inv_cell_matrix_mx = mx.array(inv_cell_matrix, dtype=mx.float32)
        inv_cell_matrix_T_mx = mx.contiguous(mx.transpose(inv_cell_matrix_mx))
        mx.eval(
            influence,
            influence_rfft,
            inv_cell_lengths_mx,
            cell_matrix_mx,
            inv_cell_matrix_mx,
            inv_cell_matrix_T_mx,
            *wavevectors,
        )
        setup_seconds = time.perf_counter() - setup_started

        self.cell = cell
        self._is_orthorhombic = bool(cell.is_orthorhombic)
        self.cell_matrix = tuple(tuple(float(value) for value in row) for row in cell_matrix)
        self.cell_lengths = tuple(float(value) for value in cell_lengths)
        self.perpendicular_heights = tuple(float(value) for value in perpendicular_heights)
        self._cell_matrix_np = np.asarray(cell_matrix, dtype=np.float64)
        self._cell_matrix_mx = cell_matrix_mx
        self._inv_cell_matrix_np = np.asarray(inv_cell_matrix, dtype=np.float64)
        self._inv_cell_matrix_mx = inv_cell_matrix_mx
        self._inv_cell_matrix_T_mx = inv_cell_matrix_T_mx
        self._cell_lengths_np = np.asarray(cell_lengths, dtype=np.float64)
        self._cell_lengths_mx = mx.array(cell_lengths, dtype=mx.float32)
        self._inv_cell_lengths_mx = inv_cell_lengths_mx
        self._perpendicular_heights_np = np.asarray(perpendicular_heights, dtype=np.float64)
        self._volume_f64 = float(volume_f64)
        self.config = config
        self.real_cutoff = float(real_cutoff)
        self.coulomb_constant = coulomb_constant
        self.dtype = dtype_name
        self.backend = backend_name
        self.device = device
        self._is_gpu = "gpu" in device.lower()
        self.influence = influence
        self._influence_rfft = influence_rfft
        self.wavevectors = wavevectors
        self.grid_size = int(np.prod(config.mesh_shape, dtype=np.int64))
        self.reciprocal_modes = reciprocal_modes
        self.fingerprint = _plan_fingerprint(signature)
        self.build_count = 1
        self.setup_seconds = float(setup_seconds)
        self.estimated_resident_bytes = _estimated_plan_resident_bytes(
            self.grid_size,
            dtype=dtype_name,
        )
        self.reuse_count = 0
        self.reuse_validation_seconds = 0.0
        self.last_reuse_validation_seconds = 0.0
        self._signature = signature
        self._definition_frozen = True

    @classmethod
    def build(
        cls,
        cell: Cell,
        *,
        config: PMEConfig | None = None,
        coulomb_constant: float = 1.0,
        dtype: object = mx.float32,
        backend: str = PME_EXECUTION_BACKEND,
    ) -> PMEExecutionPlan:
        """Build a reusable PME execution plan.

        Args:
            cell: Periodic orthorhombic or triclinic cell whose reciprocal
                state is planned.
            config: PME parameters. ``None`` uses `PMEConfig` defaults.
            coulomb_constant: Coulomb prefactor in the configured unit system.
            dtype: Reciprocal-array dtype. The current backend supports ``float32``.
            backend: PME execution backend identifier.

        Returns:
            A materialized reusable execution plan.
        """

        return cls(
            cell,
            config=config,
            coulomb_constant=coulomb_constant,
            dtype=dtype,
            backend=backend,
        )

    def validate(
        self,
        cell: Cell,
        *,
        config: PMEConfig | None = None,
        coulomb_constant: float | None = None,
        dtype: object = mx.float32,
        backend: str = PME_EXECUTION_BACKEND,
    ) -> None:
        """Validate that requested PME inputs exactly match this plan.

        Args:
            cell: Cell requested by the evaluation.
            config: Requested PME configuration; ``None`` uses this plan's config.
            coulomb_constant: Requested Coulomb prefactor; ``None`` uses this plan's value.
            dtype: Requested reciprocal-array dtype.
            backend: Requested PME execution backend.

        Raises:
            PMEPlanMismatchError: If any plan-defining input differs.
            ValueError: If an input is invalid independently of the stored plan.
        """

        config = self.config if config is None else _resolve_plan_config(config)
        coulomb_constant = (
            self.coulomb_constant
            if coulomb_constant is None
            else _validate_coulomb_constant(coulomb_constant)
        )
        dtype_name = _normalize_plan_dtype(dtype)
        backend_name = _normalize_plan_backend(backend)
        cell_matrix, _, _, perpendicular_heights, _ = _validated_plan_cell(cell)
        actual_signature = _plan_signature(
            cell_matrix=cell_matrix,
            config=config,
            real_cutoff=_resolve_real_cutoff(config, perpendicular_heights),
            coulomb_constant=coulomb_constant,
            dtype=dtype_name,
            backend=backend_name,
            device=str(mx.default_device()),
        )
        mismatches = tuple(
            key
            for key in self._signature
            if self._signature[key] != actual_signature.get(key)
        )
        if mismatches:
            raise PMEPlanMismatchError(
                mismatches,
                expected_fingerprint=self.fingerprint,
                actual_fingerprint=_plan_fingerprint(actual_signature),
            )

    def rebuild(
        self,
        *,
        cell: Cell | None = None,
        config: PMEConfig | None = None,
        coulomb_constant: float | None = None,
        dtype: object | None = None,
        backend: str | None = None,
    ) -> PMEExecutionPlan:
        """Build a distinct plan after an explicit defining-input change.

        Args:
            cell: Replacement cell; ``None`` retains the current cell.
            config: Replacement configuration; ``None`` retains the current config.
            coulomb_constant: Replacement Coulomb prefactor; ``None`` retains the current value.
            dtype: Replacement reciprocal dtype; ``None`` retains the current dtype.
            backend: Replacement execution backend; ``None`` retains the current backend.

        Returns:
            A new materialized execution plan with counters independent of this plan.
        """

        return PMEExecutionPlan(
            self.cell if cell is None else cell,
            config=self.config if config is None else config,
            coulomb_constant=(
                self.coulomb_constant if coulomb_constant is None else coulomb_constant
            ),
            dtype=self.dtype if dtype is None else dtype,
            backend=self.backend if backend is None else backend,
        )

    @property
    def diagnostics(self) -> dict[str, object]:
        """Return JSON-serializable setup and reuse diagnostics for this plan."""

        return {
            "schema_version": PME_EXECUTION_PLAN_SCHEMA_VERSION,
            "fingerprint": self.fingerprint,
            "build_count": self.build_count,
            "setup_seconds": self.setup_seconds,
            "reuse_count": self.reuse_count,
            "reuse_validation_seconds": self.reuse_validation_seconds,
            "last_reuse_validation_seconds": self.last_reuse_validation_seconds,
            "mesh_shape": self.config.mesh_shape,
            "grid_size": self.grid_size,
            "reciprocal_modes": self.reciprocal_modes,
            "estimated_resident_bytes": self.estimated_resident_bytes,
            "backend": self.backend,
            "device": self.device,
            "dtype": self.dtype,
            "cell_lengths": self.cell_lengths,
            "alpha": self.config.alpha,
            "real_cutoff": self.real_cutoff,
            "assignment_order": self.config.assignment_order,
            "deconvolve_assignment": self.config.deconvolve_assignment,
            "coulomb_constant": self.coulomb_constant,
            "background_policy": self.config.background_policy,
        }

    def to_dict(self) -> dict[str, object]:
        """Return the plan diagnostics as a plain JSON-serializable dict.

        Returns:
            Setup, fingerprint, resident-size, backend, and reuse metadata.
        """

        return self.diagnostics

    def _record_reuse(self, validation_seconds: float) -> None:
        self.reuse_count += 1
        self.last_reuse_validation_seconds = float(validation_seconds)
        self.reuse_validation_seconds += float(validation_seconds)


@dataclass(frozen=True)
class _PMEStrainPlan:
    """Cell-differentiable reciprocal arrays used by the analytic virial."""

    influence: mx.array
    wavevectors: tuple[mx.array, mx.array, mx.array]
    grid_size: int
    reciprocal_modes: int


@dataclass(frozen=True)
class PMEDiagnostics:
    """Diagnostics emitted by one standalone PME evaluation."""

    mesh_shape: tuple[int, int, int]
    assignment_order: int
    alpha: float
    real_cutoff: float
    net_charge: float
    volume: float
    charge_grid_sum: float
    reciprocal_modes: int
    max_charge_grid_abs: float
    background_policy: PMEBackgroundPolicy = "reject_non_neutral"
    background_energy: float = 0.0
    direct_space_policy: str = "dense"
    direct_space_representation: str = "dense"
    direct_space_pair_count: int | None = None
    direct_space_candidate_count: int | None = None
    direct_space_fallback_reason: str | None = None
    plan_fingerprint: str | None = None
    plan_build_count: int = 0
    plan_reuse_count: int = 0
    plan_setup_seconds: float = 0.0
    plan_estimated_resident_bytes: int = 0
    plan_backend: str | None = None
    plan_device: str | None = None
    plan_dtype: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the diagnostics as a plain JSON-serializable dict.

        Returns:
            The diagnostics fields (mesh shape, alpha, cutoff, net charge, grid sums,
                direct-space policy, …) as a dict.
        """

        return {
            "mesh_shape": self.mesh_shape,
            "assignment_order": self.assignment_order,
            "alpha": self.alpha,
            "real_cutoff": self.real_cutoff,
            "net_charge": self.net_charge,
            "volume": self.volume,
            "charge_grid_sum": self.charge_grid_sum,
            "reciprocal_modes": self.reciprocal_modes,
            "max_charge_grid_abs": self.max_charge_grid_abs,
            "background_policy": self.background_policy,
            "background_energy": self.background_energy,
            "direct_space_policy": self.direct_space_policy,
            "direct_space_representation": self.direct_space_representation,
            "direct_space_pair_count": self.direct_space_pair_count,
            "direct_space_candidate_count": self.direct_space_candidate_count,
            "direct_space_fallback_reason": self.direct_space_fallback_reason,
            "plan_fingerprint": self.plan_fingerprint,
            "plan_build_count": self.plan_build_count,
            "plan_reuse_count": self.plan_reuse_count,
            "plan_setup_seconds": self.plan_setup_seconds,
            "plan_estimated_resident_bytes": self.plan_estimated_resident_bytes,
            "plan_backend": self.plan_backend,
            "plan_device": self.plan_device,
            "plan_dtype": self.plan_dtype,
        }


@dataclass(frozen=True)
class PMEReciprocalGrids:
    """Reciprocal-space PME mesh arrays for inspection and diagnostics.

    Attributes:
        charge_grid: Real-space B-spline assigned charge grid with shape
            ``(nx, ny, nz)``.
        structure_factor_k: Complex 3D FFT of ``charge_grid`` with shape
            ``(nx, ny, nz)``.
        influence_k: Reciprocal influence function on the FFT grid with shape
            ``(nx, ny, nz)``.
        potential_grid: Real-space electrostatic potential on the mesh with
            shape ``(nx, ny, nz)``, normalized so
            ``0.5 * mx.sum(charge_grid * potential_grid)`` equals the
            reciprocal-space Coulomb energy before self-energy subtraction.
    """

    charge_grid: mx.array
    structure_factor_k: mx.array
    influence_k: mx.array
    potential_grid: mx.array


@dataclass(frozen=True)
class PMEDirectSpacePolicyReport:
    """Execution policy selected for PME real/direct-space evaluation."""

    policy: str
    representation: str
    uses_shared_neighbor_policy: bool
    supported: bool
    real_cutoff: float
    minimum_image_safe: bool
    pair_count: int | None = None
    compact_pair_count: int | None = None
    candidate_count: int | None = None
    candidate_waste_count: int | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return the policy report as a plain JSON-serializable dict.

        Returns:
            The policy report fields (policy, representation, support, cutoff, pair
                counts, fallback reason) as a dict.
        """

        return {
            "policy": self.policy,
            "representation": self.representation,
            "uses_shared_neighbor_policy": self.uses_shared_neighbor_policy,
            "supported": self.supported,
            "real_cutoff": self.real_cutoff,
            "minimum_image_safe": self.minimum_image_safe,
            "pair_count": self.pair_count,
            "compact_pair_count": self.compact_pair_count,
            "candidate_count": self.candidate_count,
            "candidate_waste_count": self.candidate_waste_count,
            "fallback_reason": self.fallback_reason,
        }


def pme_force_scope_report(scope: str) -> dict[str, object]:
    """Return PME support metadata for a requested force-evaluation scope.

    Args:
        scope: Force-evaluation scope to query (``"total"``, ``"components"``,
            ``"direct_space"``, ``"reciprocal_space"``).

    Returns:
        A `ForceScopeReport` dict; every PME scope is supported and marked
            as requiring full-system evaluation.
    """

    normalized = normalize_force_scope(scope)
    if normalized == "total":
        return ForceScopeReport(
            scope=normalized,
            supported=True,
            execution_path="pme_total",
            backend=PME_EXECUTION_BACKEND,
            electrostatics="pme",
            production_total_only=True,
            requires_full_system=True,
        ).to_dict()
    if normalized == "components":
        return ForceScopeReport(
            scope=normalized,
            supported=True,
            execution_path="pme_components",
            backend=PME_EXECUTION_BACKEND,
            electrostatics="pme",
            diagnostic_components=True,
            component_work=True,
            requires_full_system=True,
        ).to_dict()
    if normalized == "direct_space":
        return ForceScopeReport(
            scope=normalized,
            supported=True,
            execution_path="pme_direct_space",
            backend=PME_EXECUTION_BACKEND,
            electrostatics="pme",
            direct_space=True,
            requires_full_system=True,
        ).to_dict()
    return ForceScopeReport(
        scope=normalized,
        supported=True,
        execution_path="pme_reciprocal_space",
        backend=PME_EXECUTION_BACKEND,
        electrostatics="pme",
        reciprocal_space=True,
        requires_full_system=True,
    ).to_dict()


def pme_readiness_report(
    *,
    atom_count: int,
    charges: object,
    cell_lengths: object,
    config: PMEConfig | None,
    nonbonded_cutoff: float | None,
    exclusion_count: int,
    one_four_count: int,
    explicit_exception_count: int,
    cell_matrix: object | None = None,
) -> dict[str, object]:
    """Return fail-closed PME readiness metadata for production run gates.

    Args:
        atom_count: Number of atoms in the system.
        charges: Per-atom partial charges, shape ``(atom_count,)``.
        cell_lengths: Orthorhombic box lengths, shape ``(3,)``.
        config: PME parameters (mesh, alpha, cutoffs); ``None`` is reported as a blocker.
        nonbonded_cutoff: Real-space nonbonded cutoff, cross-checked against the PME cutoff.
        exclusion_count: Number of excluded pairs.
        one_four_count: Number of 1-4 corrected pairs.
        explicit_exception_count: Number of explicit nonbonded exceptions.
        cell_matrix: Optional full cell matrix used to validate an invertible
            periodic cell (``"orthorhombic_or_triclinic"``) and record
            ``checks["orthorhombic_cell"]``. ``None`` treats valid lengths as
            orthorhombic.

    Returns:
        A readiness dict with a ``"status"``, a ``"blockers"`` list, and the
            individual boolean checks (neutrality, box, mesh, alpha, cutoff, …).
    """

    checks: dict[str, bool] = {}
    blockers: list[str] = []

    checks["production_executable_backend"] = PME_PRODUCTION_EXECUTABLE
    if not PME_PRODUCTION_EXECUTABLE:
        blockers.append(
            f"pme_backend_not_production_executable:current_backend={PME_EXECUTION_BACKEND}"
        )
    checks["atom_count"] = 0 <= int(atom_count) <= PME_PRODUCTION_MAX_ATOMS
    if not checks["atom_count"]:
        blockers.append(
            "atom_count:outside_pme_runtime_envelope:"
            f"atom_count={int(atom_count)},max_atoms={PME_PRODUCTION_MAX_ATOMS}"
        )

    box = np.asarray(cell_lengths, dtype=np.float64)
    checks["box"] = bool(box.shape == (3,) and np.all(np.isfinite(box)) and np.all(box > 0.0))
    if not checks["box"]:
        blockers.append("box:missing_or_invalid")
    perpendicular_heights = box.copy() if checks["box"] else np.zeros((3,), dtype=np.float64)
    if cell_matrix is None:
        checks["invertible_cell"] = checks["box"]
        checks["orthorhombic_cell"] = checks["box"]
    else:
        matrix = np.asarray(cell_matrix, dtype=np.float64)
        valid_matrix = bool(matrix.shape == (3, 3) and np.all(np.isfinite(matrix)))
        determinant = float(np.linalg.det(matrix)) if valid_matrix else float("nan")
        invertible = bool(valid_matrix and np.isfinite(determinant) and determinant > 0.0)
        if invertible:
            inv_matrix = np.linalg.inv(matrix)
            perpendicular_heights = 1.0 / np.linalg.norm(inv_matrix, axis=0)
            row_lengths = np.linalg.norm(matrix, axis=1)
            lengths_consistent = bool(
                checks["box"]
                and np.all(np.isfinite(perpendicular_heights))
                and np.all(perpendicular_heights > 0.0)
                and np.allclose(row_lengths, box, rtol=1e-5, atol=1e-6)
            )
            checks["invertible_cell"] = lengths_consistent
            diagonal = np.diag(np.diag(matrix))
            checks["orthorhombic_cell"] = bool(
                lengths_consistent
                and np.allclose(matrix, diagonal, rtol=0.0, atol=1e-7)
                and np.all(np.diag(matrix) > 0.0)
            )
        else:
            checks["invertible_cell"] = False
            checks["orthorhombic_cell"] = False
    if not checks["invertible_cell"]:
        blockers.append("cell_shape:invertible_positive_determinant_required")

    background_policy: PMEBackgroundPolicy = "reject_non_neutral"
    mesh_points: int | None = None
    if config is None or not isinstance(config, PMEConfig):
        checks["config"] = False
        blockers.append("pme_config:missing")
        charge_tolerance = 1e-5
        for name in (
            "mesh_shape",
            "mesh_points",
            "alpha",
            "cutoff",
            "cutoff_match",
            "minimum_image_cutoff",
            "assignment_order",
            "deconvolve_assignment",
            "background_policy",
            "charge_tolerance",
        ):
            checks[name] = False
    else:
        checks["config"] = True
        charge_tolerance = float(config.charge_tolerance)
        background_policy = config.background_policy
        checks["mesh_shape"] = (
            len(config.mesh_shape) == 3
            and all(isinstance(size, int) and size >= 4 for size in config.mesh_shape)
        )
        if checks["mesh_shape"]:
            mesh_points = int(config.mesh_shape[0]) * int(config.mesh_shape[1]) * int(
                config.mesh_shape[2]
            )
        checks["mesh_points"] = bool(
            mesh_points is not None
            and 0 < mesh_points <= PME_PRODUCTION_MAX_MESH_POINTS
        )
        checks["alpha"] = np.isfinite(float(config.alpha)) and float(config.alpha) > 0.0
        checks["cutoff"] = (
            config.real_cutoff is not None
            and np.isfinite(float(config.real_cutoff))
            and float(config.real_cutoff) > 0.0
            and nonbonded_cutoff is not None
            and np.isfinite(float(nonbonded_cutoff))
            and float(nonbonded_cutoff) > 0.0
        )
        checks["cutoff_match"] = bool(
            checks["cutoff"]
            and np.isclose(
                float(config.real_cutoff),
                float(nonbonded_cutoff),
                rtol=1e-6,
                atol=1e-7,
            )
        )
        checks["minimum_image_cutoff"] = bool(
            checks["cutoff"]
            and checks["invertible_cell"]
            and float(config.real_cutoff) < 0.5 * float(np.min(perpendicular_heights))
        )
        checks["assignment_order"] = bool(
            isinstance(config.assignment_order, int)
            and config.assignment_order in PME_SUPPORTED_ASSIGNMENT_ORDERS
        )
        checks["deconvolve_assignment"] = isinstance(config.deconvolve_assignment, bool)
        checks["background_policy"] = config.background_policy in PME_BACKGROUND_POLICIES
        checks["charge_tolerance"] = bool(
            np.isfinite(charge_tolerance) and charge_tolerance >= 0.0
        )
        for name in (
            "mesh_shape",
            "alpha",
            "cutoff",
            "assignment_order",
            "deconvolve_assignment",
            "background_policy",
            "charge_tolerance",
        ):
            if not checks[name]:
                blockers.append(f"pme_{name}:invalid")
        if not checks["mesh_points"]:
            blockers.append(
                "mesh_points:outside_pme_runtime_envelope:"
                f"mesh_points={mesh_points},max_mesh_points={PME_PRODUCTION_MAX_MESH_POINTS}"
            )
        if not checks["cutoff_match"]:
            blockers.append("pme_cutoff:mismatch_with_nonbonded_cutoff")
        if not checks["minimum_image_cutoff"]:
            blockers.append("pme_cutoff:exceeds_half_minimum_box_length")

    charge_values = np.asarray(charges, dtype=np.float64)
    net_charge = float(np.sum(charge_values, dtype=np.float64)) if charge_values.size else 0.0
    checks["neutrality"] = bool(
        charge_values.shape == (int(atom_count),)
        and np.all(np.isfinite(charge_values))
        and abs(net_charge) <= charge_tolerance
    )
    checks["charge_policy"] = bool(
        charge_values.shape == (int(atom_count),)
        and np.all(np.isfinite(charge_values))
        and (
            checks["neutrality"]
            or (
                checks.get("background_policy", False)
                and background_policy == "uniform_neutralizing_plasma"
            )
        )
    )
    if not checks["charge_policy"]:
        blockers.append(
            "charge_policy:non_neutral_requires_uniform_neutralizing_plasma:"
            f"net_charge={net_charge:g}"
        )

    checks["exclusions"] = int(exclusion_count) >= 0
    checks["one_four_corrections"] = int(one_four_count) >= 0
    checks["explicit_exceptions"] = int(explicit_exception_count) >= 0
    for name in ("exclusions", "one_four_corrections", "explicit_exceptions"):
        if not checks[name]:
            blockers.append(f"{name}:invalid")

    return {
        "status": "ready" if not blockers else "blocked",
        "backend": PME_EXECUTION_BACKEND,
        "production_executable": PME_PRODUCTION_EXECUTABLE,
        "atom_count": int(atom_count),
        "net_charge": net_charge,
        "background_policy": background_policy,
        "mesh_shape": None if not isinstance(config, PMEConfig) else config.mesh_shape,
        "mesh_points": mesh_points,
        "alpha": None if not isinstance(config, PMEConfig) else float(config.alpha),
        "real_cutoff": None if not isinstance(config, PMEConfig) else config.real_cutoff,
        "nonbonded_cutoff": nonbonded_cutoff,
        "assignment_order": None
        if not isinstance(config, PMEConfig)
        else config.assignment_order,
        "exclusion_count": int(exclusion_count),
        "one_four_count": int(one_four_count),
        "explicit_exception_count": int(explicit_exception_count),
        "runtime_envelope": {
            "max_atoms": PME_PRODUCTION_MAX_ATOMS,
            "max_mesh_points": PME_PRODUCTION_MAX_MESH_POINTS,
            "cell": "orthorhombic_or_triclinic",
            "assignment": None
            if not isinstance(config, PMEConfig)
            else f"cardinal_b_spline_order_{config.assignment_order}",
            "supported_assignment_orders": PME_SUPPORTED_ASSIGNMENT_ORDERS,
        },
        "virial": {
            "status": "analytic_full_3x3_cell_strain",
            "support_level": VIRIAL_SUPPORT_ANALYTIC,
            "analytic_supported": True,
            "production_pressure_ready": True,
        },
        "force_scopes": {
            scope: pme_force_scope_report(scope) for scope in FORCE_EVALUATION_SCOPES
        },
        "checks": checks,
        "blockers": tuple(blockers),
    }


def pme_platform_readiness_report(
    *,
    atom_count: int,
    charges: object,
    cell_lengths: object,
    config: PMEConfig | None,
    nonbonded_cutoff: float | None,
    exclusion_count: int,
    one_four_count: int,
    explicit_exception_count: int,
    cell_matrix: object | None = None,
) -> ReadinessReport:
    """Return PME readiness using the shared platform readiness schema.

    Args:
        atom_count: Number of atoms in the system.
        charges: Per-atom partial charges, shape ``(atom_count,)``.
        cell_lengths: Orthorhombic box lengths, shape ``(3,)``.
        config: PME parameters; ``None`` is reported as a blocker.
        nonbonded_cutoff: Real-space nonbonded cutoff, cross-checked against the PME cutoff.
        exclusion_count: Number of excluded pairs.
        one_four_count: Number of 1-4 corrected pairs.
        explicit_exception_count: Number of explicit nonbonded exceptions.
        cell_matrix: Optional full cell matrix for the orthorhombic-envelope check.

    Returns:
        A `ReadinessReport` (name ``"pme"``, status, blockers, and the
            remaining checks as metadata).
    """

    report = pme_readiness_report(
        atom_count=atom_count,
        charges=charges,
        cell_lengths=cell_lengths,
        config=config,
        nonbonded_cutoff=nonbonded_cutoff,
        exclusion_count=exclusion_count,
        one_four_count=one_four_count,
        explicit_exception_count=explicit_exception_count,
        cell_matrix=cell_matrix,
    )
    return ReadinessReport(
        name="pme",
        status=str(report["status"]),
        blockers=tuple(str(item) for item in report["blockers"]),
        metadata={key: value for key, value in report.items() if key != "blockers"},
    )


def pme_coulomb_energy_forces(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: PMEConfig | None = None,
    direct_space_pairs: mx.array | NeighborBlocks | None = None,
    plan: PMEExecutionPlan | None = None,
) -> tuple[mx.array, mx.array, dict[str, mx.array | PMEDiagnostics]]:
    """Evaluate periodic Coulomb energy and forces with PME.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``. Charged
            systems require the explicit uniform-plasma background policy.
        cell: Periodic orthorhombic or triclinic `Cell`.
        coulomb_constant: Coulomb prefactor in the configured unit system. Defaults to ``1.0``.
        config: PME parameters. ``None`` uses defaults. Defaults to ``None``.
        direct_space_pairs: Optional precomputed real-space pairs or neighbor blocks.
            Defaults to ``None``.
        plan: Optional reusable fixed-cell execution plan. A one-shot plan is
            built when omitted. Defaults to ``None``.

    Returns:
        An ``(energy, forces, components)`` tuple: scalar total Coulomb energy,
            ``(n_atoms, 3)`` forces, and a components dict including a
            `PMEDiagnostics` entry.

    Raises:
        ValueError: If shapes are wrong, the cell is singular or invalid, or
            charge is incompatible with the configured background policy.
    """

    total_energy, forces, components = _pme_coulomb_energy_forces_impl(
        positions,
        charges,
        cell,
        coulomb_constant=coulomb_constant,
        config=config,
        include_components=True,
        direct_space_pairs=direct_space_pairs,
        plan=plan,
    )
    if components is None:
        msg = "PME component evaluation did not produce components"
        raise RuntimeError(msg)
    return total_energy, forces, components


def pme_coulomb_total_energy_forces(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: PMEConfig | None = None,
    direct_space_pairs: mx.array | NeighborBlocks | None = None,
    plan: PMEExecutionPlan | None = None,
) -> tuple[mx.array, mx.array]:
    """Evaluate periodic Coulomb total energy and forces with PME.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``. Charged
            systems require the explicit uniform-plasma background policy.
        cell: Periodic orthorhombic or triclinic `Cell`.
        coulomb_constant: Coulomb prefactor in the configured unit system. Defaults to ``1.0``.
        config: PME parameters. ``None`` uses defaults. Defaults to ``None``.
        direct_space_pairs: Optional precomputed real-space pairs or neighbor blocks.
            Defaults to ``None``.
        plan: Optional reusable fixed-cell execution plan. A one-shot plan is
            built when omitted. Defaults to ``None``.

    Returns:
        An ``(energy, forces)`` tuple: scalar total Coulomb energy and ``(n_atoms, 3)`` forces.

    Raises:
        ValueError: If shapes, cell geometry, or the configured charge policy
            are invalid.
    """

    total_energy, forces, _ = _pme_coulomb_energy_forces_impl(
        positions,
        charges,
        cell,
        coulomb_constant=coulomb_constant,
        config=config,
        include_components=False,
        direct_space_pairs=direct_space_pairs,
        plan=plan,
    )
    return total_energy, forces


def _pme_coulomb_nonreciprocal_strain_components(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float,
    config: PMEConfig | None,
    direct_space_pairs: mx.array | NeighborBlocks | None,
) -> tuple[PMEConfig, mx.array, mx.array, Cell, mx.array, mx.array, mx.array]:
    """Build the differentiable non-reciprocal PME strain components."""

    config = _resolve_plan_config(config)
    if not isinstance(cell, Cell):
        msg = "analytic PME virial requires a periodic Cell"
        raise ValueError(msg)
    if config.real_cutoff is None:
        msg = "analytic PME virial requires an explicit real-space cutoff"
        raise ValueError(msg)
    if direct_space_pairs is None:
        msg = "analytic PME virial requires compact direct-space pairs or blocks"
        raise ValueError(msg)
    positions_mx = as_mx_array(positions, dtype=mx.float32)
    charges_mx = as_mx_array(charges, dtype=mx.float32)
    if positions_mx.ndim != 2 or positions_mx.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if charges_mx.shape != (positions_mx.shape[0],):
        msg = "charges must have shape (n_atoms,)"
        raise ValueError(msg)
    net_charge = float(np.asarray(mx.sum(charges_mx)))
    if (
        abs(net_charge) > config.charge_tolerance
        and config.background_policy != "uniform_neutralizing_plasma"
    ):
        msg = (
            "analytic PME virial requires a neutral system unless "
            "background_policy='uniform_neutralizing_plasma'"
        )
        raise ValueError(msg)

    wrapped = cell.wrap(positions_mx)
    if isinstance(direct_space_pairs, NeighborBlocks):
        real_energy, _ = _real_space_block_energy_forces_mx(
            wrapped,
            charges_mx,
            cell,
            direct_space_pairs,
            alpha=config.alpha,
            cutoff=config.real_cutoff,
            coulomb_constant=coulomb_constant,
        )
    else:
        pair_array = _validate_compact_pairs(
            mx.array(direct_space_pairs, dtype=mx.int32),
            positions_mx.shape[0],
        )
        real_energy, _ = _real_space_pair_energy_forces_mx(
            wrapped,
            charges_mx,
            cell,
            pair_array,
            alpha=config.alpha,
            cutoff=config.real_cutoff,
            coulomb_constant=coulomb_constant,
        )

    self_energy = (
        -float(coulomb_constant)
        * config.alpha
        / float(np.sqrt(np.pi))
        * mx.sum(charges_mx * charges_mx)
    )
    background_energy = _neutralizing_plasma_energy_mx(
        charges_mx,
        volume=cell.volume,
        alpha=config.alpha,
        coulomb_constant=coulomb_constant,
        background_policy=config.background_policy,
    )
    return (
        config,
        wrapped,
        charges_mx,
        cell,
        real_energy,
        self_energy,
        background_energy,
    )


def _pme_coulomb_nonreciprocal_strain_energy(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float,
    config: PMEConfig,
    direct_space_pairs: mx.array | NeighborBlocks,
) -> mx.array:
    """Return direct, self, and background energy for strain differentiation."""

    _, _, _, _, real_energy, self_energy, background_energy = (
        _pme_coulomb_nonreciprocal_strain_components(
            positions,
            charges,
            cell,
            coulomb_constant=coulomb_constant,
            config=config,
            direct_space_pairs=direct_space_pairs,
        )
    )
    return real_energy + self_energy + background_energy


def pme_coulomb_strain_components(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: PMEConfig | None = None,
    direct_space_pairs: mx.array | NeighborBlocks | None = None,
) -> dict[str, mx.array]:
    """Return cell-differentiable PME components for analytic virials.

    This path rebuilds the cell-dependent reciprocal arrays from MLX values so
    automatic differentiation sees the complete cell derivative. It is
    intentionally separate from the reusable fixed-cell execution plan.

    Args:
        positions: Molecularly strained coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``.
        cell: Strained orthorhombic or triclinic periodic cell.
        coulomb_constant: Coulomb prefactor in the configured unit system.
        config: PME parameters with an explicit real-space cutoff.
        direct_space_pairs: Compact pairs or neighbor blocks held fixed during
            the infinitesimal strain derivative.

    Returns:
        Differentiable real, reciprocal, self, and background energies.

    Raises:
        ValueError: If the cell, shapes, cutoff, charge policy, or direct-space
            pair representation is outside the analytic-virial envelope.
    """

    (
        config,
        wrapped,
        charges_mx,
        cell_obj,
        real_energy,
        self_energy,
        background_energy,
    ) = _pme_coulomb_nonreciprocal_strain_components(
        positions,
        charges,
        cell,
        coulomb_constant=coulomb_constant,
        config=config,
        direct_space_pairs=direct_space_pairs,
    )
    if cell_obj._from_1d:
        cell_lengths = cell_obj.lengths.astype(mx.float32)
        influence, wavevectors, reciprocal_modes = _differentiable_influence_function_mx(
            cell_lengths,
            config.mesh_shape,
            alpha=config.alpha,
            coulomb_constant=coulomb_constant,
            deconvolve_assignment=config.deconvolve_assignment,
            assignment_order=config.assignment_order,
        )
        inv_cell_matrix = None
        inv_cell_matrix_T = None
    else:
        cell_lengths = cell_obj.lengths.astype(mx.float32)
        influence, wavevectors, reciprocal_modes = _differentiable_influence_function_mx(
            cell_obj.matrix.astype(mx.float32),
            config.mesh_shape,
            alpha=config.alpha,
            coulomb_constant=coulomb_constant,
            deconvolve_assignment=config.deconvolve_assignment,
            assignment_order=config.assignment_order,
        )
        inv_cell_matrix = cell_obj._inv_matrix.astype(mx.float32)
        inv_cell_matrix_T = mx.transpose(inv_cell_matrix)
    strain_plan = _PMEStrainPlan(
        influence=influence,
        wavevectors=wavevectors,
        grid_size=int(np.prod(config.mesh_shape)),
        reciprocal_modes=reciprocal_modes,
    )
    reciprocal_energy, _, _, _ = _mesh_reciprocal_energy_forces_core_mx(
        wrapped,
        charges_mx,
        cell_lengths,
        influence=strain_plan.influence,
        wavevectors=strain_plan.wavevectors,
        mesh_shape=config.mesh_shape,
        assignment_order=config.assignment_order,
        grid_size=strain_plan.grid_size,
        allow_order5_metal=False,
        include_energy=True,
        is_orthorhombic=cell_obj._from_1d,
        inv_cell_matrix=inv_cell_matrix,
        inv_cell_matrix_T=inv_cell_matrix_T,
    )
    return {
        "coulomb_real": real_energy,
        "coulomb_reciprocal": reciprocal_energy,
        "coulomb_self": self_energy,
        "coulomb_background": background_energy,
    }


def pme_coulomb_strain_energy(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: PMEConfig | None = None,
    direct_space_pairs: mx.array | NeighborBlocks | None = None,
) -> mx.array:
    """Return the complete cell-differentiable PME energy for analytic virials.

    Args:
        positions: Molecularly strained coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``.
        cell: Strained orthorhombic or triclinic periodic cell.
        coulomb_constant: Coulomb prefactor in the configured unit system.
        config: PME parameters with an explicit real-space cutoff.
        direct_space_pairs: Compact pairs or neighbor blocks held fixed during
            the infinitesimal strain derivative.

    Returns:
        The sum of real, reciprocal, self, and background PME energies.
    """

    components = pme_coulomb_strain_components(
        positions,
        charges,
        cell,
        coulomb_constant=coulomb_constant,
        config=config,
        direct_space_pairs=direct_space_pairs,
    )
    return sum(components.values())


def _reciprocal_virial_tensor_from_rho_hat_mx(
    rho_hat: mx.array,
    *,
    influence: mx.array,
    wavevectors: tuple[mx.array, mx.array, mx.array],
    alpha: float,
    mesh_shape: tuple[int, int, int],
) -> mx.array:
    """Return the exact closed-form symmetric 3x3 atomic reciprocal PME virial."""

    kx, ky, kz = wavevectors
    use_rfft = rho_hat.shape[-1] != mesh_shape[-1]
    if use_rfft:
        nx, ny, nz = mesh_shape
        half_z = rho_hat.shape[-1]
        kx = kx[..., :half_z]
        ky = ky[..., :half_z]
        kz = kz[..., :half_z]
        inf = influence[..., :half_z]
        weights = np.full((half_z,), 2.0, dtype=np.float32)
        weights[0] = 1.0
        if nz % 2 == 0:
            weights[-1] = 1.0
        mode_weight = mx.array(weights, dtype=mx.float32)[None, None, :]
    else:
        inf = influence
        mode_weight = mx.array(1.0, dtype=mx.float32)

    rho_sq = mx.real(rho_hat * mx.conj(rho_hat))
    mode_energy = 0.5 * mode_weight * inf * rho_sq
    k2 = kx * kx + ky * ky + kz * kz
    nonzero = k2 > 0.0
    safe_k2 = mx.where(nonzero, k2, 1.0)
    inv_four_alpha2 = 1.0 / (4.0 * float(alpha) * float(alpha))
    factor = mx.where(nonzero, 2.0 * (1.0 / safe_k2 + inv_four_alpha2), 0.0)
    weighted = mode_energy * factor
    e_rec = mx.sum(mode_energy)

    kx_ky = kx * ky
    kx_kz = kx * kz
    ky_kz = ky * kz
    if use_rfft:
        # Interior z modes combine each mode with its omitted Hermitian partner
        # (-m_x mod nx, -m_y mod ny, -m_z). Even-axis Nyquist indices map back
        # to the same wavevector sign, so odd-parity cross products cancel.
        interior_z = mode_weight > 1.5
        ix = mx.arange(nx, dtype=mx.int32)[:, None, None]
        iy = mx.arange(ny, dtype=mx.int32)[None, :, None]
        nyq_x = (ix == (nx // 2)) if (nx % 2 == 0) else mx.zeros((nx, 1, 1), dtype=mx.bool_)
        nyq_y = (iy == (ny // 2)) if (ny % 2 == 0) else mx.zeros((1, ny, 1), dtype=mx.bool_)
        kx_ky = mx.where(interior_z & (nyq_x ^ nyq_y), 0.0, kx_ky)
        kx_kz = mx.where(interior_z & nyq_x, 0.0, kx_kz)
        ky_kz = mx.where(interior_z & nyq_y, 0.0, ky_kz)

    w_xx = e_rec - mx.sum(weighted * kx * kx)
    w_yy = e_rec - mx.sum(weighted * ky * ky)
    w_zz = e_rec - mx.sum(weighted * kz * kz)
    w_xy = -mx.sum(weighted * kx_ky)
    w_xz = -mx.sum(weighted * kx_kz)
    w_yz = -mx.sum(weighted * ky_kz)
    return mx.stack(
        [
            mx.stack([w_xx, w_xy, w_xz]),
            mx.stack([w_xy, w_yy, w_yz]),
            mx.stack([w_xz, w_yz, w_zz]),
        ]
    )


def _pme_coulomb_reciprocal_energy_forces_virial(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float,
    config: PMEConfig,
    plan: PMEExecutionPlan | None,
    masses: mx.array | None,
    molecule_ids: object | None,
    _plan_validated: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return reciprocal energy, forces, and full 3x3 virial from one mesh.

    Homogeneous atomic strain ``H -> H (I + eps)`` leaves fractional coordinates
    and the B-spline charge grid invariant, so the atomic reciprocal virial is
    evaluated directly in closed form over the reciprocal modes. Rigid molecular
    strain adds ``sum_i (R_m(i) - r_i)_a F_i,b`` using the exact negative
    coordinate gradient of the reciprocal mesh energy.
    """

    original_positions = mx.array(positions, dtype=mx.float32)
    config = _resolve_evaluation_config(config, plan)
    wrapped_positions, charges_mx, cell_lengths, _, _ = _validate_inputs_mx(
        original_positions,
        charges,
        cell,
        charge_tolerance=config.charge_tolerance,
        background_policy=config.background_policy,
    )
    particle_count = original_positions.shape[0]
    if masses is not None and mx.array(masses).shape != (particle_count,):
        msg = "masses must have shape (n_particles,)"
        raise ValueError(msg)
    if _plan_validated and plan is not None:
        execution_plan = plan
    else:
        execution_plan = _acquire_execution_plan(
            cell,
            config=config,
            coulomb_constant=coulomb_constant,
            plan=plan,
        )
    reciprocal_energy, reciprocal_forces, _, rho_hat = (
        _mesh_reciprocal_energy_forces_core_mx(
            wrapped_positions,
            charges_mx,
            cell_lengths,
            influence=execution_plan.influence,
            wavevectors=execution_plan.wavevectors,
            mesh_shape=config.mesh_shape,
            assignment_order=config.assignment_order,
            grid_size=execution_plan.grid_size,
            allow_order5_metal=execution_plan._is_orthorhombic,
            influence_rfft=execution_plan._influence_rfft,
            inv_cell_lengths=execution_plan._inv_cell_lengths_mx,
            is_gpu=execution_plan._is_gpu,
            is_orthorhombic=execution_plan._is_orthorhombic,
            inv_cell_matrix=execution_plan._inv_cell_matrix_mx,
            inv_cell_matrix_T=execution_plan._inv_cell_matrix_T_mx,
        )
    )
    atomic_virial = _reciprocal_virial_tensor_from_rho_hat_mx(
        rho_hat,
        influence=execution_plan.influence,
        wavevectors=execution_plan.wavevectors,
        alpha=config.alpha,
        mesh_shape=config.mesh_shape,
    )
    ids = normalize_molecule_ids(
        molecule_ids,
        particle_count=particle_count,
    )
    if np.array_equal(ids, np.arange(particle_count, dtype=np.int32)):
        reciprocal_virial = atomic_virial
    else:
        exact_forces = reciprocal_forces
        used_order5_metal = (
            execution_plan._is_orthorhombic
            and config.assignment_order == 5
            and execution_plan._is_gpu
        )
        if execution_plan._is_orthorhombic and not used_order5_metal:
            phi_hat = execution_plan.influence * rho_hat
            potential_grid = mx.real(mx.fft.ifftn(phi_hat)) * float(execution_plan.grid_size)
            _, exact_forces = _interpolate_bspline_potential_and_forces_mx(
                wrapped_positions,
                charges_mx,
                potential_grid,
                cell_lengths,
                assignment_order=config.assignment_order,
                inv_cell_matrix=None,
                inv_cell_matrix_T=None,
            )
        reduction = _MoleculeReduction.from_ids(ids, dtype=original_positions.dtype)
        centers = reduction.centers_by_atom(original_positions)
        delta = centers - original_positions
        molecular_correction = mx.sum(
            delta[:, :, None] * exact_forces[:, None, :],
            axis=0,
        )
        reciprocal_virial = atomic_virial + molecular_correction
    return (
        reciprocal_energy.astype(mx.float32),
        reciprocal_forces.astype(mx.float32),
        reciprocal_virial.astype(mx.float32),
    )


def _pme_coulomb_reciprocal_virial(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float,
    config: PMEConfig,
    plan: PMEExecutionPlan | None,
    masses: mx.array | None,
    molecule_ids: object | None,
) -> mx.array:
    """Return full 3x3 reciprocal PME virial without full mesh backpropagation."""

    _, _, reciprocal_virial = (
        _pme_coulomb_reciprocal_energy_forces_virial(
            positions,
            charges,
            cell,
            coulomb_constant=coulomb_constant,
            config=config,
            plan=plan,
            masses=masses,
            molecule_ids=molecule_ids,
        )
    )
    return reciprocal_virial


def pme_coulomb_energy_forces_virial(
    positions: object,
    charges: object,
    cell: Cell | np.ndarray,
    *,
    coulomb_constant: float = 1.0,
    config: PMEConfig | None = None,
    direct_space_pairs: mx.array | NeighborBlocks | np.ndarray | None = None,
    plan: PMEExecutionPlan | None = None,
    masses: mx.array | None = None,
    molecule_ids: object | None = None,
    precision: Literal["float32", "float64"] = "float32",
) -> tuple[mx.array | float, mx.array | np.ndarray, mx.array | np.ndarray, dict[str, object]]:
    """Evaluate PME Coulomb energy, forces, and full 3x3 analytic virial tensor.

    Supports both orthorhombic and general invertible triclinic cells under
    homogeneous strain ``H -> H (I + eps)``. Use ``precision="float32"`` for
    production MLX execution (CPU or Metal GPU) and ``precision="float64"``
    for high-precision CPU verification against central finite differences.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``.
        cell: Periodic `Cell` or ``(3, 3)`` row-vector cell matrix (the matrix
            form preserves full float64 precision when ``precision="float64"``).
        coulomb_constant: Coulomb prefactor in the configured unit system.
            Defaults to ``1.0``.
        config: PME parameters. Passing ``None`` uses ``plan.config`` or
            `PMEConfig` defaults. Defaults to ``None``.
        direct_space_pairs: Optional precomputed real-space pairs or neighbor
            blocks. Defaults to ``None``.
        plan: Optional reusable fixed-cell execution plan for ``float32``.
            Defaults to ``None``.
        masses: Optional per-particle masses validated for shape consistency.
            Defaults to ``None``.
        molecule_ids: Optional contiguous per-particle molecule identifiers for
            rigid molecular strain virials. Defaults to ``None``.
        precision: Evaluation precision, ``"float32"`` or ``"float64"``.
            Defaults to ``"float32"``.

    Returns:
        A ``(total_energy, forces, virial, components)`` tuple where ``virial``
        is the ``(3, 3)`` analytic configurational virial tensor ``-dE/d_eps``.

    Raises:
        ValueError: If precision, cell geometry, shapes, or charge policy are
            invalid.
    """

    if precision not in {"float32", "float64"}:
        msg = "precision must be 'float32' or 'float64'"
        raise ValueError(msg)
    if precision == "float64":
        return _pme_coulomb_energy_forces_virial_fp64(
            positions,
            charges,
            cell,
            coulomb_constant=coulomb_constant,
            config=config,
            direct_space_pairs=direct_space_pairs,
            masses=masses,
            molecule_ids=molecule_ids,
        )
    cell_obj = cell if isinstance(cell, Cell) else Cell(cell)
    resolved_config = _resolve_evaluation_config(config, plan)
    resolved_coulomb = _validate_coulomb_constant(coulomb_constant)
    original_positions = as_mx_array(positions, dtype=mx.float32)
    wrapped_positions, charges_mx, cell_lengths_mx, heights_np, volume_f64 = _validate_inputs_mx(
        original_positions,
        charges,
        cell_obj,
        charge_tolerance=resolved_config.charge_tolerance,
        background_policy=resolved_config.background_policy,
    )
    execution_plan = _acquire_execution_plan(
        cell_obj,
        config=resolved_config,
        coulomb_constant=resolved_coulomb,
        plan=plan,
    )
    real_cutoff = _resolve_real_cutoff(resolved_config, heights_np)
    real_energy, real_forces, real_virial_atom, direct_report = (
        _real_space_energy_forces_virial_with_policy_mx(
            wrapped_positions,
            charges_mx,
            cell_obj,
            heights_np,
            alpha=resolved_config.alpha,
            cutoff=real_cutoff,
            coulomb_constant=resolved_coulomb,
            pairs=direct_space_pairs,
        )
    )
    reciprocal_energy, reciprocal_forces, reciprocal_virial = (
        _pme_coulomb_reciprocal_energy_forces_virial(
            original_positions,
            charges_mx,
            cell_obj,
            coulomb_constant=resolved_coulomb,
            config=resolved_config,
            plan=execution_plan,
            masses=masses,
            molecule_ids=molecule_ids,
            _plan_validated=True,
        )
    )
    self_energy = (
        -float(resolved_coulomb)
        * resolved_config.alpha
        / float(np.sqrt(np.pi))
        * mx.sum(charges_mx * charges_mx)
    )
    background_energy = _neutralizing_plasma_energy_mx(
        charges_mx,
        volume=volume_f64,
        alpha=resolved_config.alpha,
        coulomb_constant=resolved_coulomb,
        background_policy=resolved_config.background_policy,
    )
    background_virial = background_energy * mx.eye(3, dtype=mx.float32)

    particle_count = int(original_positions.shape[0])
    ids = normalize_molecule_ids(molecule_ids, particle_count=particle_count)
    if np.array_equal(ids, np.arange(particle_count, dtype=np.int32)):
        real_virial = real_virial_atom
    else:
        reduction = _MoleculeReduction.from_ids(ids, dtype=original_positions.dtype)
        centers = reduction.centers_by_atom(original_positions)
        delta = centers - original_positions
        real_virial = real_virial_atom + mx.sum(
            delta[:, :, None] * real_forces[:, None, :],
            axis=0,
        )

    total_energy = (real_energy + reciprocal_energy + self_energy + background_energy).astype(
        mx.float32
    )
    total_forces = (real_forces + reciprocal_forces).astype(mx.float32)
    total_virial = (real_virial + reciprocal_virial + background_virial).astype(mx.float32)
    components: dict[str, object] = {
        "coulomb_real": real_energy.astype(mx.float32),
        "coulomb_reciprocal": reciprocal_energy.astype(mx.float32),
        "coulomb_self": self_energy.astype(mx.float32),
        "coulomb_background": background_energy.astype(mx.float32),
        "virial_real": real_virial.astype(mx.float32),
        "virial_reciprocal": reciprocal_virial.astype(mx.float32),
        "virial_background": background_virial.astype(mx.float32),
        "direct_space_policy": direct_report.policy,
    }
    return total_energy, total_forces, total_virial, components


def pme_direct_space_policy_report(
    cell: Cell,
    *,
    config: PMEConfig | None = None,
    pairs: mx.array | NeighborBlocks | None = None,
    plan: PMEExecutionPlan | None = None,
) -> dict[str, object]:
    """Report whether PME direct-space can use dense, pair, block, or fallback policy.

    Args:
        cell: Periodic orthorhombic or triclinic cell.
        config: PME parameters. Passing ``None`` uses defaults. Defaults to ``None``.
        pairs: Optional candidate real-space pairs or neighbor blocks to evaluate the
            policy against. Defaults to ``None``.
        plan: Optional plan whose configuration and fixed cell must match. The
            policy query does not advance its reuse counter. Defaults to ``None``.

    Returns:
        A `PMEDirectSpacePolicyReport` dict describing the selected policy,
        representation, support, cutoff, and pair-count provenance.

    Raises:
        ValueError: If the cell is missing or singular.
    """

    config = _resolve_evaluation_config(config, plan)
    if plan is not None:
        plan.validate(cell, config=config)
    _, _, _, perpendicular_heights, _ = _validated_plan_cell(cell)
    real_cutoff = _resolve_real_cutoff(config, perpendicular_heights)
    return _direct_space_policy_report(pairs, real_cutoff, perpendicular_heights).to_dict()


def pme_coulomb_direct_space_energy_forces(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: PMEConfig | None = None,
    pairs: mx.array | NeighborBlocks | None = None,
    plan: PMEExecutionPlan | None = None,
) -> tuple[mx.array, mx.array]:
    """Evaluate only the PME real/direct-space Coulomb energy and forces.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``. Charged systems
            require the explicit uniform-plasma background policy.
        cell: Periodic orthorhombic or triclinic `Cell`.
        coulomb_constant: Coulomb prefactor in the configured unit system. Defaults to ``1.0``.
        config: PME parameters. Passing ``None`` uses defaults. Defaults to ``None``.
        pairs: Optional real-space pairs or neighbor blocks. Defaults to ``None``.
        plan: Optional reusable fixed-cell execution plan. A one-shot plan is
            built when omitted. Defaults to ``None``.

    Returns:
        An ``(energy, forces)`` tuple: scalar real-space energy and ``(n_atoms, 3)`` forces.

    Raises:
        ValueError: If shapes, cell geometry, or the configured charge policy are invalid.
    """

    config = _resolve_evaluation_config(config, plan)
    positions_mx, charges_mx, _, heights_np, _ = _validate_inputs_mx(
        positions,
        charges,
        cell,
        charge_tolerance=config.charge_tolerance,
        background_policy=config.background_policy,
    )
    _acquire_execution_plan(
        cell,
        config=config,
        coulomb_constant=coulomb_constant,
        plan=plan,
    )
    real_cutoff = _resolve_real_cutoff(config, heights_np)
    energy, forces, _ = _real_space_energy_forces_with_policy_mx(
        positions_mx,
        charges_mx,
        cell,
        heights_np,
        alpha=config.alpha,
        cutoff=real_cutoff,
        coulomb_constant=coulomb_constant,
        pairs=pairs,
    )
    return (
        energy if energy.dtype == mx.float32 else energy.astype(mx.float32),
        forces if forces.dtype == mx.float32 else forces.astype(mx.float32),
    )


def pme_coulomb_reciprocal_space_energy_forces(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float = 1.0,
    config: PMEConfig | None = None,
    include_self_correction: bool = True,
    plan: PMEExecutionPlan | None = None,
) -> tuple[mx.array, mx.array]:
    """Evaluate PME mesh/reciprocal-space Coulomb forces.

    By default the scalar self correction is included so direct-space plus
    reciprocal-space equals the total PME Coulomb energy.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges, shape ``(n_atoms,)``. Charged systems
            require the explicit uniform-plasma background policy.
        cell: Periodic orthorhombic or triclinic `Cell`.
        coulomb_constant: Coulomb prefactor in the configured unit system. Defaults to ``1.0``.
        config: PME parameters. Passing ``None`` uses defaults. Defaults to ``None``.
        include_self_correction: Whether to add the scalar self-energy correction so
            direct + reciprocal equals the total. Defaults to ``True``.
        plan: Optional reusable fixed-cell execution plan. A one-shot plan is
            built when omitted. Defaults to ``None``.

    Returns:
        An ``(energy, forces)`` tuple: scalar reciprocal-space energy and ``(n_atoms, 3)`` forces.

    Raises:
        ValueError: If shapes, cell geometry, or the configured charge policy are invalid.
    """

    config = _resolve_evaluation_config(config, plan)
    positions_mx, charges_mx, cell_lengths_mx, heights_np, volume_f64 = _validate_inputs_mx(
        positions,
        charges,
        cell,
        charge_tolerance=config.charge_tolerance,
        background_policy=config.background_policy,
    )
    execution_plan = _acquire_execution_plan(
        cell,
        config=config,
        coulomb_constant=coulomb_constant,
        plan=plan,
    )
    energy, forces, _ = _mesh_reciprocal_energy_forces_mx(
        positions_mx,
        charges_mx,
        cell_lengths_mx,
        heights_np,
        config=config,
        coulomb_constant=coulomb_constant,
        plan=execution_plan,
        return_mesh_info=False,
    )
    if include_self_correction:
        energy = energy - float(coulomb_constant) * config.alpha / float(
            np.sqrt(np.pi)
        ) * mx.sum(charges_mx * charges_mx)
        energy = energy + _neutralizing_plasma_energy_mx(
            charges_mx,
            volume=volume_f64,
            alpha=config.alpha,
            coulomb_constant=coulomb_constant,
            background_policy=config.background_policy,
        )
    return (
        energy if energy.dtype == mx.float32 else energy.astype(mx.float32),
        forces if forces.dtype == mx.float32 else forces.astype(mx.float32),
    )


def pme_coulomb_reciprocal_grids(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    config: PMEConfig | None = None,
    *,
    coulomb_constant: float = 1.0,
    plan: PMEExecutionPlan | None = None,
) -> PMEReciprocalGrids:
    """Compute the 3D reciprocal-space PME mesh arrays for inspection.

    The returned ``potential_grid`` uses the same FFT normalization as
    `pme_coulomb_reciprocal_space_energy_forces`, so
    ``0.5 * mx.sum(grids.charge_grid * grids.potential_grid)`` reproduces the
    reciprocal-space Coulomb energy prior to self-energy and plasma corrections.

    Args:
        positions: Atomic coordinates with shape ``(n_atoms, 3)``.
        charges: Per-atom partial charges with shape ``(n_atoms,)``.
        cell: Periodic orthorhombic or triclinic `Cell`.
        config: PME mesh and splitting parameters. Defaults to ``None``, which
            uses ``plan.config`` when ``plan`` is provided or default
            `PMEConfig` settings otherwise.
        coulomb_constant: Coulomb prefactor in the configured unit system.
            Defaults to ``1.0``.
        plan: Optional reusable fixed-cell execution plan. When provided, its
            precomputed influence grid is validated and reused. Defaults to
            ``None``.

    Returns:
        A `PMEReciprocalGrids` bundle containing ``charge_grid``,
        ``structure_factor_k``, ``influence_k``, and ``potential_grid``.

    Raises:
        TypeError: If ``config`` or ``plan`` has an unsupported type.
        ValueError: If inputs, cell geometry, Coulomb constant, or charge
            policy are invalid.
    """

    resolved_config = _resolve_evaluation_config(config, plan)
    resolved_coulomb = _validate_coulomb_constant(coulomb_constant)
    wrapped_positions, charges_mx, _, _, _ = _validate_inputs_mx(
        positions,
        charges,
        cell,
        charge_tolerance=resolved_config.charge_tolerance,
        background_policy=resolved_config.background_policy,
    )
    charge_grid = assign_charges_bspline(
        wrapped_positions,
        charges_mx,
        cell,
        resolved_config.mesh_shape,
        assignment_order=resolved_config.assignment_order,
    )
    if plan is not None:
        execution_plan = _acquire_execution_plan(
            cell,
            config=resolved_config,
            coulomb_constant=resolved_coulomb,
            plan=plan,
        )
        influence_k = execution_plan.influence
    else:
        cell_matrix_np, _, cell_lengths_np, _, _ = _validated_plan_cell(cell)
        influence_geometry = cell_lengths_np if cell.is_orthorhombic else cell_matrix_np
        influence_k, _, _ = _influence_function_mx(
            influence_geometry,
            resolved_config.mesh_shape,
            alpha=resolved_config.alpha,
            coulomb_constant=resolved_coulomb,
            deconvolve_assignment=resolved_config.deconvolve_assignment,
            assignment_order=resolved_config.assignment_order,
        )
    structure_factor_k = mx.fft.fftn(charge_grid)
    grid_size = float(np.prod(resolved_config.mesh_shape, dtype=np.int64))
    potential_grid = (
        mx.real(mx.fft.ifftn(influence_k * structure_factor_k)) * grid_size
    ).astype(mx.float32)
    return PMEReciprocalGrids(
        charge_grid=charge_grid.astype(mx.float32),
        structure_factor_k=structure_factor_k,
        influence_k=influence_k.astype(mx.float32),
        potential_grid=potential_grid,
    )


def _prepared_reciprocal_inputs(
    positions: mx.array,
    charges: mx.array,
    plan: PMEExecutionPlan,
) -> tuple[mx.array, mx.array]:
    """Normalize setup-validated inputs for a bound reciprocal PME plan."""

    positions_mx = as_mx_array(positions, dtype=mx.float32)
    charges_mx = as_mx_array(charges, dtype=mx.float32)
    if positions_mx.ndim != 2 or positions_mx.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if charges_mx.shape != (positions_mx.shape[0],):
        msg = "charges must have shape (n_atoms,)"
        raise ValueError(msg)

    # Charge assignment and interpolation both apply periodic wrapping. Passing
    # the normalized array directly avoids materializing the same wrapped
    # coordinates once more ahead of those recurring stages.
    return positions_mx, charges_mx


def _prepared_pme_reciprocal_space_energy_forces(
    positions: mx.array,
    charges: mx.array,
    plan: PMEExecutionPlan,
    *,
    include_self_correction: bool = True,
) -> tuple[mx.array, mx.array]:
    """Evaluate reciprocal PME from setup-validated, plan-bound inputs.

    This private production path deliberately omits the public wrapper's
    recurring host-side finite, charge-policy, cell, and plan admission. Its
    caller must own a ``PMEExecutionPlan`` already validated against immutable
    charges and the current cell, and must perform dynamic position health
    checks before force evaluation.
    """

    wrapped_positions, charges_mx = _prepared_reciprocal_inputs(
        positions,
        charges,
        plan,
    )
    config = plan.config
    cell_lengths_np = plan._cell_lengths_np
    cell_lengths_mx = plan._cell_lengths_mx
    plan._record_reuse(0.0)
    energy, forces, _ = _mesh_reciprocal_energy_forces_mx(
        wrapped_positions,
        charges_mx,
        cell_lengths_mx,
        cell_lengths_np,
        config=config,
        coulomb_constant=plan.coulomb_constant,
        plan=plan,
        return_mesh_info=False,
    )
    if include_self_correction:
        energy = energy - float(plan.coulomb_constant) * config.alpha / float(
            np.sqrt(np.pi)
        ) * mx.sum(charges_mx * charges_mx)
        energy = energy + _neutralizing_plasma_energy_mx(
            charges_mx,
            volume=plan._volume_f64,
            alpha=config.alpha,
            coulomb_constant=plan.coulomb_constant,
            background_policy=config.background_policy,
        )
    return (
        energy if energy.dtype == mx.float32 else energy.astype(mx.float32),
        forces if forces.dtype == mx.float32 else forces.astype(mx.float32),
    )


def _prepared_pme_reciprocal_space_forces(
    positions: mx.array,
    charges: mx.array,
    plan: PMEExecutionPlan,
    *,
    base_forces: mx.array | None = None,
) -> mx.array:
    """Evaluate only reciprocal PME forces from a validated fixed-cell plan.

    Scalar self and neutralizing-plasma corrections are position-independent,
    so omitting reciprocal energy does not change the returned forces.
    """

    wrapped_positions, charges_mx = _prepared_reciprocal_inputs(
        positions,
        charges,
        plan,
    )
    plan._record_reuse(0.0)
    forces = _mesh_reciprocal_forces_mx(
        wrapped_positions,
        charges_mx,
        plan._cell_lengths_mx,
        plan._cell_lengths_np,
        config=plan.config,
        coulomb_constant=plan.coulomb_constant,
        plan=plan,
        base_forces=base_forces,
    )
    return forces if forces.dtype == mx.float32 else forces.astype(mx.float32)


def _pme_coulomb_energy_forces_impl(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    coulomb_constant: float,
    config: PMEConfig | None,
    include_components: bool,
    direct_space_pairs: mx.array | NeighborBlocks | None,
    plan: PMEExecutionPlan | None,
) -> tuple[mx.array, mx.array, dict[str, mx.array | PMEDiagnostics] | None]:
    config = _resolve_evaluation_config(config, plan)
    positions_mx, charges_mx, cell_lengths_mx, heights_np, volume_f64 = _validate_inputs_mx(
        positions,
        charges,
        cell,
        charge_tolerance=config.charge_tolerance,
        background_policy=config.background_policy,
    )
    execution_plan = _acquire_execution_plan(
        cell,
        config=config,
        coulomb_constant=coulomb_constant,
        plan=plan,
    )
    real_cutoff = _resolve_real_cutoff(config, heights_np)

    real_energy, real_forces, direct_space_report = _real_space_energy_forces_with_policy_mx(
        positions_mx,
        charges_mx,
        cell,
        heights_np,
        alpha=config.alpha,
        cutoff=real_cutoff,
        coulomb_constant=coulomb_constant,
        pairs=direct_space_pairs,
    )
    reciprocal_energy, reciprocal_forces, mesh_info = _mesh_reciprocal_energy_forces_mx(
        positions_mx,
        charges_mx,
        cell_lengths_mx,
        heights_np,
        config=config,
        coulomb_constant=coulomb_constant,
        plan=execution_plan,
        return_mesh_info=include_components,
    )
    self_energy = (
        -float(coulomb_constant)
        * config.alpha
        / float(np.sqrt(np.pi))
        * mx.sum(charges_mx * charges_mx)
    )
    background_energy = _neutralizing_plasma_energy_mx(
        charges_mx,
        volume=volume_f64,
        alpha=config.alpha,
        coulomb_constant=coulomb_constant,
        background_policy=config.background_policy,
    )

    total_energy = real_energy + reciprocal_energy + self_energy + background_energy
    forces = real_forces + reciprocal_forces
    if not include_components:
        return total_energy.astype(mx.float32), forces.astype(mx.float32), None

    mx.eval(
        total_energy,
        forces,
        real_energy,
        reciprocal_energy,
        self_energy,
        background_energy,
    )
    if mesh_info is None:
        msg = "PME component evaluation requires mesh diagnostics"
        raise RuntimeError(msg)
    diagnostics = PMEDiagnostics(
        mesh_shape=config.mesh_shape,
        assignment_order=config.assignment_order,
        alpha=config.alpha,
        real_cutoff=real_cutoff,
        net_charge=float(np.asarray(mx.sum(charges_mx))),
        volume=float(np.asarray(cell.volume)),
        charge_grid_sum=mesh_info["charge_grid_sum"],
        reciprocal_modes=int(mesh_info["reciprocal_modes"]),
        max_charge_grid_abs=mesh_info["max_charge_grid_abs"],
        background_policy=config.background_policy,
        background_energy=float(np.asarray(background_energy)),
        direct_space_policy=direct_space_report.policy,
        direct_space_representation=direct_space_report.representation,
        direct_space_pair_count=direct_space_report.compact_pair_count,
        direct_space_candidate_count=direct_space_report.candidate_count,
        direct_space_fallback_reason=direct_space_report.fallback_reason,
        plan_fingerprint=execution_plan.fingerprint,
        plan_build_count=execution_plan.build_count,
        plan_reuse_count=execution_plan.reuse_count,
        plan_setup_seconds=execution_plan.setup_seconds,
        plan_estimated_resident_bytes=execution_plan.estimated_resident_bytes,
        plan_backend=execution_plan.backend,
        plan_device=execution_plan.device,
        plan_dtype=execution_plan.dtype,
    )
    components = {
        "coulomb_real": real_energy.astype(mx.float32),
        "coulomb_reciprocal": reciprocal_energy.astype(mx.float32),
        "coulomb_self": self_energy.astype(mx.float32),
        "coulomb_background": background_energy.astype(mx.float32),
        "diagnostics": diagnostics,
    }
    return total_energy.astype(mx.float32), forces.astype(mx.float32), components


def assign_charges_cic(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    mesh_shape: tuple[int, int, int],
) -> mx.array:
    """Assign charges to a periodic mesh with cloud-in-cell weights.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom charges, shape ``(n_atoms,)``.
        cell: Periodic orthorhombic or triclinic cell.
        mesh_shape: Reciprocal-space mesh dimensions ``(nx, ny, nz)``.

    Returns:
        The charge density on the mesh, shape ``mesh_shape``.

    Raises:
        ValueError: If the cell is invalid or the shapes are invalid.
    """

    return assign_charges_bspline(
        positions,
        charges,
        cell,
        mesh_shape,
        assignment_order=2,
    )


def assign_charges_bspline(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    mesh_shape: tuple[int, int, int],
    *,
    assignment_order: int = 2,
) -> mx.array:
    """Assign charges to a periodic mesh with cardinal B-spline weights.

    Args:
        positions: Atomic coordinates, shape ``(n_atoms, 3)``.
        charges: Per-atom charges, shape ``(n_atoms,)``.
        cell: Periodic orthorhombic or triclinic cell.
        mesh_shape: Reciprocal-space mesh dimensions ``(nx, ny, nz)``.
        assignment_order: Cardinal B-spline order (2 = cloud-in-cell). Defaults to ``2``.

    Returns:
        The charge density on the mesh, shape ``mesh_shape``.

    Raises:
        ValueError: If the cell is invalid or the shapes are invalid.
    """

    positions_mx, charges_mx, cell_lengths_mx, _, _ = _validate_inputs_mx(
        positions,
        charges,
        cell,
        charge_tolerance=np.inf,
        background_policy="reject_non_neutral",
    )
    mesh_shape = _validate_mesh_shape(mesh_shape)
    assignment_order = _validate_assignment_order(assignment_order)
    inv_cell_matrix = None if cell.is_orthorhombic else cell._inv_matrix.astype(mx.float32)
    return _assign_charges_bspline_mx(
        positions_mx,
        charges_mx,
        cell_lengths_mx,
        mesh_shape,
        assignment_order=assignment_order,
        inv_cell_matrix=inv_cell_matrix,
    )


def _resolve_plan_config(config: PMEConfig | None) -> PMEConfig:
    if config is None:
        return PMEConfig()
    if not isinstance(config, PMEConfig):
        msg = "PME config must be a PMEConfig instance"
        raise TypeError(msg)
    return config


def _resolve_evaluation_config(
    config: PMEConfig | None,
    plan: PMEExecutionPlan | None,
) -> PMEConfig:
    if plan is not None and not isinstance(plan, PMEExecutionPlan):
        msg = "PME plan must be a PMEExecutionPlan instance"
        raise TypeError(msg)
    if config is None and plan is not None:
        return plan.config
    return _resolve_plan_config(config)


def _validate_coulomb_constant(value: float) -> float:
    normalized = float(value)
    if not np.isfinite(normalized):
        msg = "coulomb_constant must be finite"
        raise ValueError(msg)
    return normalized


def _normalize_plan_dtype(dtype: object) -> str:
    normalized = str(dtype).strip().lower()
    aliases = {
        "<class 'numpy.float16'>": "float16",
        "<class 'numpy.float32'>": "float32",
        "<class 'numpy.float64'>": "float64",
        "mlx.core.float16": "float16",
        "mlx.core.float32": "float32",
        "mlx.core.float64": "float64",
        "numpy.float16": "float16",
        "numpy.float32": "float32",
        "numpy.float64": "float64",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"float16", "float32", "float64"}:
        msg = f"unsupported PME plan dtype: {dtype!r}"
        raise ValueError(msg)
    return normalized


def _normalize_plan_backend(backend: str) -> str:
    normalized = str(backend).strip()
    if not normalized:
        msg = "PME execution plan backend must be non-empty"
        raise ValueError(msg)
    return normalized


def _validated_plan_cell(
    cell: Cell,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if not isinstance(cell, Cell):
        msg = "PME requires a periodic Cell"
        raise ValueError(msg)
    cell_matrix = np.asarray(cell.matrix, dtype=np.float64)
    if cell_matrix.shape != (3, 3) or not np.all(np.isfinite(cell_matrix)):
        msg = "PME requires a finite periodic cell matrix with shape (3, 3)"
        raise ValueError(msg)
    volume = float(np.linalg.det(cell_matrix))
    if not np.isfinite(volume) or volume <= 0.0:
        msg = "PME requires a cell matrix with a positive non-singular determinant"
        raise ValueError(msg)
    inv_matrix = np.linalg.inv(cell_matrix)
    if not np.all(np.isfinite(inv_matrix)):
        msg = "PME requires an invertible periodic cell matrix"
        raise ValueError(msg)
    cell_lengths = np.linalg.norm(cell_matrix, axis=1)
    perpendicular_heights = 1.0 / np.linalg.norm(inv_matrix, axis=0)
    if (
        cell_lengths.shape != (3,)
        or not np.all(np.isfinite(cell_lengths))
        or np.any(cell_lengths <= 0.0)
        or not np.all(np.isfinite(perpendicular_heights))
        or np.any(perpendicular_heights <= 0.0)
    ):
        msg = "PME requires positive periodic cell lengths and perpendicular heights"
        raise ValueError(msg)
    return cell_matrix, inv_matrix, cell_lengths, perpendicular_heights, volume


def _fingerprint_float(value: float) -> str:
    return float(value).hex()


def _plan_signature(
    *,
    cell_matrix: np.ndarray,
    config: PMEConfig,
    real_cutoff: float,
    coulomb_constant: float,
    dtype: str,
    backend: str,
    device: str,
) -> dict[str, object]:
    return {
        "schema_version": PME_EXECUTION_PLAN_SCHEMA_VERSION,
        "cell_matrix": [
            [_fingerprint_float(value) for value in row]
            for row in np.asarray(cell_matrix, dtype=np.float64)
        ],
        "mesh_shape": list(config.mesh_shape),
        "alpha": _fingerprint_float(config.alpha),
        "configured_real_cutoff": (
            None
            if config.real_cutoff is None
            else _fingerprint_float(config.real_cutoff)
        ),
        "real_cutoff": _fingerprint_float(real_cutoff),
        "assignment_order": config.assignment_order,
        "charge_tolerance": _fingerprint_float(config.charge_tolerance),
        "deconvolve_assignment": config.deconvolve_assignment,
        "coulomb_constant": _fingerprint_float(coulomb_constant),
        "background_policy": config.background_policy,
        "dtype": dtype,
        "backend": backend,
        "device": device,
    }


def _plan_fingerprint(signature: dict[str, object]) -> str:
    payload = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _estimated_plan_resident_bytes(grid_size: int, *, dtype: str) -> int:
    dtype_bytes = {"float16": 2, "float32": 4, "float64": 8}[dtype]
    reciprocal_arrays = 4  # influence plus kx, ky, and kz
    return int(grid_size) * dtype_bytes * reciprocal_arrays


def _acquire_execution_plan(
    cell: Cell,
    *,
    config: PMEConfig,
    coulomb_constant: float,
    plan: PMEExecutionPlan | None,
) -> PMEExecutionPlan:
    execution_plan = (
        PMEExecutionPlan(
            cell,
            config=config,
            coulomb_constant=coulomb_constant,
        )
        if plan is None
        else plan
    )
    validation_started = time.perf_counter()
    execution_plan.validate(
        cell,
        config=config,
        coulomb_constant=coulomb_constant,
        dtype=mx.float32,
        backend=PME_EXECUTION_BACKEND,
    )
    execution_plan._record_reuse(time.perf_counter() - validation_started)
    return execution_plan


def _validate_inputs_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    *,
    charge_tolerance: float,
    background_policy: PMEBackgroundPolicy,
) -> tuple[mx.array, mx.array, mx.array, np.ndarray, float]:
    _, _, cell_lengths_np, perpendicular_heights_np, volume_f64 = _validated_plan_cell(cell)
    positions_mx = as_mx_array(positions, dtype=mx.float32)
    charges_mx = as_mx_array(charges, dtype=mx.float32)
    if positions_mx.ndim != 2 or positions_mx.shape[1] != 3:
        msg = "positions must have shape (n_atoms, 3)"
        raise ValueError(msg)
    if charges_mx.shape != (positions_mx.shape[0],):
        msg = "charges must have shape (n_atoms,)"
        raise ValueError(msg)
    pos_finite_mx = mx.all(mx.isfinite(positions_mx))
    chg_finite_mx = mx.all(mx.isfinite(charges_mx))
    net_charge_mx = mx.sum(charges_mx)
    mx.eval(pos_finite_mx, chg_finite_mx, net_charge_mx)
    if not bool(pos_finite_mx.item()):
        msg = "positions must be finite"
        raise ValueError(msg)
    if not bool(chg_finite_mx.item()):
        msg = "charges must be finite"
        raise ValueError(msg)
    cell_lengths_mx = mx.array(cell_lengths_np, dtype=mx.float32)
    net_charge = float(net_charge_mx.item())
    if (
        abs(net_charge) > charge_tolerance
        and background_policy != "uniform_neutralizing_plasma"
    ):
        msg = (
            "PME requires a neutral system unless background_policy="
            "'uniform_neutralizing_plasma', "
            f"net_charge={net_charge:g}"
        )
        raise ValueError(msg)
    if cell.is_orthorhombic:
        wrapped_positions = (
            positions_mx - mx.floor(positions_mx / cell_lengths_mx) * cell_lengths_mx
        )
    else:
        wrapped_positions = cell.wrap(positions_mx)
    return wrapped_positions, charges_mx, cell_lengths_mx, perpendicular_heights_np, volume_f64


def _neutralizing_plasma_energy_mx(
    charges: mx.array,
    *,
    volume: float | mx.array,
    alpha: float,
    coulomb_constant: float,
    background_policy: PMEBackgroundPolicy,
) -> mx.array:
    if background_policy != "uniform_neutralizing_plasma":
        return mx.sum(charges * 0.0)
    net_charge = mx.sum(charges)
    scale = -float(coulomb_constant) * float(np.pi) / (
        2.0 * volume * float(alpha) * float(alpha)
    )
    return scale * net_charge * net_charge


def _validate_mesh_shape(mesh_shape: tuple[int, int, int]) -> tuple[int, int, int]:
    if len(mesh_shape) != 3:
        msg = "mesh_shape must contain exactly three dimensions"
        raise ValueError(msg)
    if any(int(size) != size or size < 4 for size in mesh_shape):
        msg = "mesh_shape dimensions must be integers >= 4"
        raise ValueError(msg)
    normalized = tuple(int(size) for size in mesh_shape)
    return normalized


def _validate_assignment_order(assignment_order: int) -> int:
    try:
        normalized = int(assignment_order)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = "assignment_order must be one of 2, 4, or 5"
        raise ValueError(msg) from exc
    if normalized != assignment_order or normalized not in PME_SUPPORTED_ASSIGNMENT_ORDERS:
        msg = "assignment_order must be one of 2, 4, or 5"
        raise ValueError(msg)
    return normalized


def _resolve_real_cutoff(config: PMEConfig, perpendicular_heights: np.ndarray) -> float:
    if config.real_cutoff is not None:
        return float(config.real_cutoff)
    return 0.5 * float(np.min(perpendicular_heights))


def _minimum_image_pair_policy_supported(
    cutoff: float,
    perpendicular_heights: np.ndarray,
) -> bool:
    return float(cutoff) < 0.5 * float(np.min(perpendicular_heights))


def _direct_space_policy_report(
    pairs: mx.array | NeighborBlocks | None,
    cutoff: float,
    cell_lengths: np.ndarray,
) -> PMEDirectSpacePolicyReport:
    minimum_image_safe = _minimum_image_pair_policy_supported(cutoff, cell_lengths)
    if pairs is None:
        return PMEDirectSpacePolicyReport(
            policy="dense",
            representation="dense",
            uses_shared_neighbor_policy=False,
            supported=True,
            real_cutoff=float(cutoff),
            minimum_image_safe=minimum_image_safe,
        )
    if isinstance(pairs, NeighborBlocks):
        if not minimum_image_safe:
            return PMEDirectSpacePolicyReport(
                policy="fallback",
                representation="dense",
                uses_shared_neighbor_policy=False,
                supported=True,
                real_cutoff=float(cutoff),
                minimum_image_safe=False,
                compact_pair_count=int(pairs.compact_pair_count),
                candidate_count=int(pairs.candidate_count),
                candidate_waste_count=int(pairs.candidate_waste_count),
                fallback_reason=(
                    "pme_direct_space_pair_policy_requires_cutoff_at_or_below_half_min_box"
                ),
            )
        return PMEDirectSpacePolicyReport(
            policy="block_candidate",
            representation="blocks",
            uses_shared_neighbor_policy=True,
            supported=True,
            real_cutoff=float(cutoff),
            minimum_image_safe=True,
            pair_count=int(pairs.candidate_count),
            compact_pair_count=int(pairs.compact_pair_count),
            candidate_count=int(pairs.candidate_count),
            candidate_waste_count=int(pairs.candidate_waste_count),
        )

    pair_array = mx.array(pairs, dtype=mx.int32)
    if pair_array.ndim != 2 or pair_array.shape[1] != 2:
        msg = "PME direct-space pairs must have shape (n_pairs, 2)"
        raise ValueError(msg)
    pair_count = int(pair_array.shape[0])
    if not minimum_image_safe:
        return PMEDirectSpacePolicyReport(
            policy="fallback",
            representation="dense",
            uses_shared_neighbor_policy=False,
            supported=True,
            real_cutoff=float(cutoff),
            minimum_image_safe=False,
            pair_count=pair_count,
            compact_pair_count=pair_count,
            candidate_count=pair_count,
            candidate_waste_count=0,
            fallback_reason=(
                "pme_direct_space_pair_policy_requires_cutoff_at_or_below_half_min_box"
            ),
        )
    return PMEDirectSpacePolicyReport(
        policy="compact_pair",
        representation="pairs",
        uses_shared_neighbor_policy=True,
        supported=True,
        real_cutoff=float(cutoff),
        minimum_image_safe=True,
        pair_count=pair_count,
        compact_pair_count=pair_count,
        candidate_count=pair_count,
        candidate_waste_count=0,
    )


def _validate_compact_pairs(pairs: mx.array, n_atoms: int) -> mx.array:
    pair_array = (
        pairs.astype(mx.int32)
        if isinstance(pairs, mx.array)
        else mx.array(pairs, dtype=mx.int32)
    )
    if pair_array.ndim != 2 or pair_array.shape[1] != 2:
        msg = "PME direct-space pairs must have shape (n_pairs, 2)"
        raise ValueError(msg)
    if pair_array.size > 0:
        min_idx = mx.min(pair_array)
        max_idx = mx.max(pair_array)
        mx.eval(min_idx, max_idx)
        if int(min_idx.item()) < 0 or int(max_idx.item()) >= n_atoms:
            msg = "PME direct-space pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
    return pair_array


def _validate_neighbor_blocks(blocks: NeighborBlocks, n_atoms: int) -> NeighborBlocks:
    if blocks.valid_mask.size > 0:
        bad = mx.any(
            blocks.valid_mask
            & (
                (blocks.left < 0)
                | (blocks.right < 0)
                | (blocks.left >= n_atoms)
                | (blocks.right >= n_atoms)
            )
        )
        if bool(bad.item()):
            msg = "PME direct-space blocks contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
    return blocks


def _minimum_image_displacement(displacement: mx.array, cell_lengths: mx.array) -> mx.array:
    image = mx.floor(displacement / cell_lengths + 0.5)
    return displacement - image * cell_lengths


def _real_space_shift_limits(perpendicular_heights: np.ndarray, cutoff: float) -> list[int]:
    """Return the largest image index of the dense sum along each cell vector."""

    return [int(ceil(float(cutoff) / float(height))) + 1 for height in perpendicular_heights]


def _real_space_shift_count(perpendicular_heights: np.ndarray, cutoff: float) -> int:
    """Count the rows of the shift table without building it."""

    return prod(2 * limit + 1 for limit in _real_space_shift_limits(perpendicular_heights, cutoff))


def _real_space_shifts(
    cell: Cell,
    perpendicular_heights: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    matrix = np.asarray(cell.matrix, dtype=np.float64)
    ranges = [
        range(-limit, limit + 1)
        for limit in _real_space_shift_limits(perpendicular_heights, cutoff)
    ]
    integer_offsets = np.asarray(
        [
            (nx, ny, nz)
            for nx in ranges[0]
            for ny in ranges[1]
            for nz in ranges[2]
        ],
        dtype=np.float64,
    )
    return integer_offsets @ matrix


def _real_space_energy_forces_with_policy_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    perpendicular_heights_np: np.ndarray,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
    pairs: mx.array | NeighborBlocks | None,
) -> tuple[mx.array, mx.array, PMEDirectSpacePolicyReport]:
    report = _direct_space_policy_report(pairs, cutoff, perpendicular_heights_np)
    if report.policy == "compact_pair":
        pair_array = _validate_compact_pairs(mx.array(pairs, dtype=mx.int32), positions.shape[0])
        energy, forces = _real_space_pair_energy_forces_mx(
            positions,
            charges,
            cell,
            pair_array,
            alpha=alpha,
            cutoff=cutoff,
            coulomb_constant=coulomb_constant,
        )
        return energy, forces, report
    if report.policy == "block_candidate":
        if not isinstance(pairs, NeighborBlocks):
            msg = "PME direct-space block policy requires NeighborBlocks"
            raise TypeError(msg)
        blocks = _validate_neighbor_blocks(pairs, positions.shape[0])
        energy, forces = _real_space_block_energy_forces_mx(
            positions,
            charges,
            cell,
            blocks,
            alpha=alpha,
            cutoff=cutoff,
            coulomb_constant=coulomb_constant,
        )
        return energy, forces, report
    energy, forces = _real_space_energy_forces_mx(
        positions,
        charges,
        cell,
        perpendicular_heights_np,
        alpha=alpha,
        cutoff=cutoff,
        coulomb_constant=coulomb_constant,
    )
    return energy, forces, report


def _real_space_energy_forces_virial_with_policy_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    perpendicular_heights_np: np.ndarray,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
    pairs: mx.array | NeighborBlocks | None,
) -> tuple[mx.array, mx.array, mx.array, PMEDirectSpacePolicyReport]:
    report = _direct_space_policy_report(pairs, cutoff, perpendicular_heights_np)
    if report.policy == "compact_pair":
        pair_array = _validate_compact_pairs(mx.array(pairs, dtype=mx.int32), positions.shape[0])
        energy, forces, virial = _real_space_pair_energy_forces_virial_mx(
            positions,
            charges,
            cell,
            pair_array,
            alpha=alpha,
            cutoff=cutoff,
            coulomb_constant=coulomb_constant,
        )
        return energy, forces, virial, report
    if report.policy == "block_candidate":
        if not isinstance(pairs, NeighborBlocks):
            msg = "PME direct-space block policy requires NeighborBlocks"
            raise TypeError(msg)
        blocks = _validate_neighbor_blocks(pairs, positions.shape[0])
        energy, forces, virial = _real_space_block_energy_forces_virial_mx(
            positions,
            charges,
            cell,
            blocks,
            alpha=alpha,
            cutoff=cutoff,
            coulomb_constant=coulomb_constant,
        )
        return energy, forces, virial, report
    energy, forces, virial = _real_space_energy_forces_virial_mx(
        positions,
        charges,
        cell,
        perpendicular_heights_np,
        alpha=alpha,
        cutoff=cutoff,
        coulomb_constant=coulomb_constant,
    )
    return energy, forces, virial, report


def _sum_pair_energies(pair_energy: mx.array) -> mx.array:
    """Return the sum of many FP32 pair energies without accumulated rounding.

    The CPU backend adds values one after another. Close to a million pairs, that
    loses several kJ/mol. Summing short rows first keeps the error near one FP32
    step of the total.
    """

    values = mx.reshape(pair_energy, (-1,))
    while values.size > _ENERGY_SUM_ROW:
        padding = -values.size % _ENERGY_SUM_ROW
        rows = mx.reshape(mx.pad(values, (0, padding)), (-1, _ENERGY_SUM_ROW))
        values = mx.sum(rows, axis=1)
    return mx.sum(values)


def _dense_shift_group(n_atoms: int) -> int:
    """Return how many image shifts of the dense sum may share one lazy graph."""

    fitting = _DENSE_SHIFT_GROUP_BYTES // (_DENSE_SHIFT_PAIR_BYTES * max(1, n_atoms) ** 2)
    return max(1, min(fitting, _DENSE_SHIFT_GROUP_COUNT))


def _dense_real_space_bytes(
    n_atoms: int, perpendicular_heights: np.ndarray, cutoff: float
) -> int:
    """Bound the shift table and pair arrays that the dense real-space sum holds at once."""

    return sum(_dense_real_space_workspace(n_atoms, perpendicular_heights, cutoff))


def _dense_real_space_workspace(
    n_atoms: int, perpendicular_heights: np.ndarray, cutoff: float
) -> tuple[int, int]:
    """Return the shared shift table and per-replica image workspace in bytes."""

    count = _real_space_shift_count(perpendicular_heights, cutoff)
    group = min(count, _dense_shift_group(n_atoms))
    return _SHIFT_TABLE_BYTES * count, _DENSE_SHIFT_PAIR_BYTES * n_atoms**2 * group


def _real_space_energy_forces_virial_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    perpendicular_heights_np: np.ndarray,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
    include_virial: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    n_atoms = int(positions.shape[0])
    # A long cutoff in a small cell needs a large table, so check before building it.
    _admission.ensure_workspace(
        _dense_real_space_bytes(n_atoms, perpendicular_heights_np, cutoff)
    )
    shifts = _real_space_shifts(cell, perpendicular_heights_np, cutoff)
    group = _dense_shift_group(n_atoms)
    atom_index = mx.arange(n_atoms)
    cutoff2 = float(cutoff) * float(cutoff)
    total_energy = mx.array(0.0, dtype=mx.float32)
    forces = mx.zeros_like(positions)
    virial = mx.zeros((3, 3), dtype=mx.float32)
    qij = charges[:, None] * charges[None, :]
    for index, shift in enumerate(shifts):
        if index and index % group == 0:
            # Without this, every shift stays in memory until the caller evaluates.
            mx.eval(total_energy, forces, virial)
        shift_value = mx.array(shift, dtype=mx.float32)
        displacement = positions[:, None, :] - positions[None, :, :] + shift_value
        r2 = mx.sum(displacement * displacement, axis=-1)
        pair_mask = (r2 > 0.0) & (r2 < cutoff2)
        if bool(np.sum(shift * shift) == 0.0):
            pair_mask = pair_mask & (atom_index[:, None] != atom_index[None, :])
        safe_r2 = mx.where(pair_mask, r2, 1.0)
        distance = mx.sqrt(safe_r2)
        erfc_term = 1.0 - mx.erf(float(alpha) * distance)
        pair_energy = float(coulomb_constant) * qij * erfc_term / distance
        pair_energy = mx.where(pair_mask, pair_energy, 0.0)
        scalar = float(coulomb_constant) * qij * (
            erfc_term / (safe_r2 * distance)
            + (2.0 * float(alpha) / float(np.sqrt(np.pi)))
            * mx.exp(-(float(alpha) * float(alpha)) * safe_r2)
            / safe_r2
        )
        scalar = mx.where(pair_mask, scalar, 0.0)
        pair_forces = scalar[:, :, None] * displacement
        forces = forces + mx.sum(pair_forces, axis=1)
        if include_virial:
            virial = virial + 0.5 * mx.sum(
                displacement[:, :, :, None] * pair_forces[:, :, None, :],
                axis=(0, 1),
            )
        total_energy = total_energy + 0.5 * _sum_pair_energies(pair_energy)
    return total_energy, forces, virial


def _real_space_energy_forces_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    perpendicular_heights_np: np.ndarray,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> tuple[mx.array, mx.array]:
    energy, forces, _ = _real_space_energy_forces_virial_mx(
        positions,
        charges,
        cell,
        perpendicular_heights_np,
        alpha=alpha,
        cutoff=cutoff,
        coulomb_constant=coulomb_constant,
        include_virial=False,
    )
    return energy, forces


def _real_space_pair_energy_forces_virial_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    pairs: mx.array,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> tuple[mx.array, mx.array, mx.array]:
    if pairs.shape[0] == 0:
        return (
            mx.sum(positions[:, 0] * 0.0),
            mx.zeros_like(positions),
            mx.zeros((3, 3), dtype=positions.dtype),
        )
    i = pairs[:, 0]
    j = pairs[:, 1]
    displacement = cell.minimum_image(positions[i] - positions[j])
    r2 = mx.sum(displacement * displacement, axis=-1)
    pair_mask = (r2 > 0.0) & (r2 < float(cutoff) * float(cutoff))
    safe_r2 = mx.where(pair_mask, r2, 1.0)
    distance = mx.sqrt(safe_r2)
    qij = charges[i] * charges[j]
    erfc_term = 1.0 - mx.erf(float(alpha) * distance)
    pair_energy = float(coulomb_constant) * qij * erfc_term / distance
    pair_energy = mx.where(pair_mask, pair_energy, 0.0)
    scalar = float(coulomb_constant) * qij * (
        erfc_term / (safe_r2 * distance)
        + (2.0 * float(alpha) / float(np.sqrt(np.pi)))
        * mx.exp(-(float(alpha) * float(alpha)) * safe_r2)
        / safe_r2
    )
    scalar = mx.where(pair_mask, scalar, 0.0)
    pair_forces = scalar[:, None] * displacement
    forces = mx.zeros_like(positions).at[i].add(pair_forces).at[j].add(-pair_forces)
    virial = mx.sum(displacement[:, :, None] * pair_forces[:, None, :], axis=0)
    return _sum_pair_energies(pair_energy), forces, virial


def _real_space_pair_energy_forces_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    pairs: mx.array,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> tuple[mx.array, mx.array]:
    energy, forces, _ = _real_space_pair_energy_forces_virial_mx(
        positions,
        charges,
        cell,
        pairs,
        alpha=alpha,
        cutoff=cutoff,
        coulomb_constant=coulomb_constant,
    )
    return energy, forces


def _real_space_block_energy_forces_virial_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    blocks: NeighborBlocks,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> tuple[mx.array, mx.array, mx.array]:
    if blocks.candidate_count == 0:
        return (
            mx.sum(positions[:, 0] * 0.0),
            mx.zeros_like(positions),
            mx.zeros((3, 3), dtype=positions.dtype),
        )
    i = blocks.left
    j = blocks.right
    displacement = cell.minimum_image(positions[i] - positions[j])
    r2 = mx.sum(displacement * displacement, axis=-1)
    pair_mask = blocks.valid_mask & (r2 > 0.0) & (r2 < float(cutoff) * float(cutoff))
    safe_r2 = mx.where(pair_mask, r2, 1.0)
    distance = mx.sqrt(safe_r2)
    qij = charges[i] * charges[j]
    erfc_term = 1.0 - mx.erf(float(alpha) * distance)
    pair_energy = float(coulomb_constant) * qij * erfc_term / distance
    pair_energy = mx.where(pair_mask, pair_energy, 0.0)
    scalar = float(coulomb_constant) * qij * (
        erfc_term / (safe_r2 * distance)
        + (2.0 * float(alpha) / float(np.sqrt(np.pi)))
        * mx.exp(-(float(alpha) * float(alpha)) * safe_r2)
        / safe_r2
    )
    scalar = mx.where(pair_mask, scalar, 0.0)
    pair_forces = scalar[..., None] * displacement
    flat_i = mx.reshape(i, (-1,))
    flat_j = mx.reshape(j, (-1,))
    flat_disp = mx.reshape(displacement, (-1, 3))
    flat_forces = mx.reshape(pair_forces, (-1, 3))
    forces = mx.zeros_like(positions).at[flat_i].add(flat_forces).at[flat_j].add(
        -flat_forces
    )
    virial = mx.sum(flat_disp[:, :, None] * flat_forces[:, None, :], axis=0)
    return _sum_pair_energies(pair_energy), forces, virial


def _real_space_block_energy_forces_mx(
    positions: mx.array,
    charges: mx.array,
    cell: Cell,
    blocks: NeighborBlocks,
    *,
    alpha: float,
    cutoff: float,
    coulomb_constant: float,
) -> tuple[mx.array, mx.array]:
    energy, forces, _ = _real_space_block_energy_forces_virial_mx(
        positions,
        charges,
        cell,
        blocks,
        alpha=alpha,
        cutoff=cutoff,
        coulomb_constant=coulomb_constant,
    )
    return energy, forces


def _mesh_reciprocal_forces_mx(
    positions: mx.array,
    charges: mx.array,
    cell_lengths: mx.array,
    cell_lengths_np: np.ndarray,
    *,
    config: PMEConfig,
    coulomb_constant: float,
    plan: PMEExecutionPlan,
    base_forces: mx.array | None = None,
) -> mx.array:
    """Evaluate the recurring reciprocal force graph without scalar energy."""

    del cell_lengths_np, coulomb_constant
    has_plan = isinstance(plan, PMEExecutionPlan)
    is_orthorhombic = plan._is_orthorhombic if has_plan else True
    device_name = plan.device if has_plan else str(mx.default_device())
    is_gpu = plan._is_gpu if has_plan else ("gpu" in device_name.lower())
    inv_cell_lengths = plan._inv_cell_lengths_mx if has_plan else None
    inv_cell_matrix = None if (not has_plan or is_orthorhombic) else plan._inv_cell_matrix_mx
    inv_cell_matrix_T = (
        None if (not has_plan or is_orthorhombic) else plan._inv_cell_matrix_T_mx
    )
    influence_rfft = plan._influence_rfft if has_plan else None
    cache_key = (
        config.mesh_shape,
        config.assignment_order,
        device_name,
    )
    if is_gpu and has_plan and is_orthorhombic:
        if base_forces is not None and config.assignment_order == 5:
            if (
                cache_key in _COMPILED_RECIPROCAL_ADD_FORCE_EVALUATORS
                or plan.reuse_count > 1
            ):
                evaluator = _compiled_reciprocal_add_force_evaluator(
                    config.mesh_shape,
                    assignment_order=config.assignment_order,
                    device_name=device_name,
                )
                return evaluator(
                    positions,
                    charges,
                    cell_lengths,
                    inv_cell_lengths,
                    influence_rfft,
                    base_forces,
                )
        elif (
            cache_key in _COMPILED_RECIPROCAL_FORCE_EVALUATORS
            or plan.reuse_count > 1
        ):
            evaluator = _compiled_reciprocal_force_evaluator(
                config.mesh_shape,
                assignment_order=config.assignment_order,
                device_name=device_name,
            )
            if config.assignment_order == 5:
                forces = evaluator(
                    positions,
                    charges,
                    cell_lengths,
                    inv_cell_lengths,
                    influence_rfft,
                )
            else:
                forces = evaluator(
                    positions,
                    charges,
                    cell_lengths,
                    plan.influence,
                    *plan.wavevectors,
                )
            return forces if base_forces is None else base_forces + forces

    _, forces, _, _ = _mesh_reciprocal_energy_forces_core_mx(
        positions,
        charges,
        cell_lengths,
        influence=plan.influence,
        wavevectors=plan.wavevectors,
        mesh_shape=config.mesh_shape,
        assignment_order=config.assignment_order,
        grid_size=plan.grid_size,
        allow_order5_metal=has_plan and is_orthorhombic,
        include_energy=False,
        influence_rfft=influence_rfft,
        inv_cell_lengths=inv_cell_lengths,
        base_forces=base_forces,
        is_gpu=is_gpu,
        is_orthorhombic=is_orthorhombic,
        inv_cell_matrix=inv_cell_matrix,
        inv_cell_matrix_T=inv_cell_matrix_T,
    )
    return forces


def _mesh_reciprocal_energy_forces_mx(
    positions: mx.array,
    charges: mx.array,
    cell_lengths: mx.array,
    cell_lengths_np: np.ndarray,
    *,
    config: PMEConfig,
    coulomb_constant: float,
    plan: PMEExecutionPlan,
    return_mesh_info: bool = True,
) -> tuple[mx.array, mx.array, dict[str, float | int] | None]:
    # Validation already folded these host values into ``plan``.
    del cell_lengths_np, coulomb_constant
    has_plan = isinstance(plan, PMEExecutionPlan)
    is_orthorhombic = plan._is_orthorhombic if has_plan else True
    device_name = plan.device if has_plan else str(mx.default_device())
    is_gpu = plan._is_gpu if has_plan else ("gpu" in device_name.lower())
    inv_cell_lengths = plan._inv_cell_lengths_mx if has_plan else None
    inv_cell_matrix = None if (not has_plan or is_orthorhombic) else plan._inv_cell_matrix_mx
    inv_cell_matrix_T = (
        None if (not has_plan or is_orthorhombic) else plan._inv_cell_matrix_T_mx
    )
    influence_rfft = plan._influence_rfft if has_plan else None
    cache_key = (
        config.mesh_shape,
        config.assignment_order,
        device_name,
    )
    if (
        not return_mesh_info
        and is_gpu
        and has_plan
        and is_orthorhombic
        and (
            cache_key in _COMPILED_RECIPROCAL_EVALUATORS
            or plan.reuse_count > 1
        )
    ):
        evaluator = _compiled_reciprocal_evaluator(
            config.mesh_shape,
            assignment_order=config.assignment_order,
            device_name=device_name,
        )
        if config.assignment_order == 5:
            energy, forces = evaluator(
                positions,
                charges,
                cell_lengths,
                inv_cell_lengths,
                influence_rfft,
            )
        else:
            energy, forces = evaluator(
                positions,
                charges,
                cell_lengths,
                plan.influence,
                *plan.wavevectors,
            )
        return energy, forces, None

    energy, forces, charge_grid, _ = _mesh_reciprocal_energy_forces_core_mx(
        positions,
        charges,
        cell_lengths,
        influence=plan.influence,
        wavevectors=plan.wavevectors,
        mesh_shape=config.mesh_shape,
        assignment_order=config.assignment_order,
        grid_size=plan.grid_size,
        allow_order5_metal=has_plan and is_orthorhombic,
        influence_rfft=influence_rfft,
        inv_cell_lengths=inv_cell_lengths,
        is_gpu=is_gpu,
        is_orthorhombic=is_orthorhombic,
        inv_cell_matrix=inv_cell_matrix,
        inv_cell_matrix_T=inv_cell_matrix_T,
    )
    if not return_mesh_info:
        return energy, forces, None
    mx.eval(energy, forces, charge_grid)
    return (
        energy,
        forces,
        {
            "charge_grid_sum": float(np.asarray(mx.sum(charge_grid))),
            "max_charge_grid_abs": float(np.asarray(mx.max(mx.abs(charge_grid))))
            if int(np.prod(config.mesh_shape)) > 0
            else 0.0,
            "reciprocal_modes": plan.reciprocal_modes,
        },
    )


def _mesh_reciprocal_energy_forces_core_mx(
    positions: mx.array,
    charges: mx.array,
    cell_lengths: mx.array,
    *,
    influence: mx.array,
    wavevectors: tuple[mx.array, mx.array, mx.array] | None,
    mesh_shape: tuple[int, int, int],
    assignment_order: int,
    grid_size: int,
    allow_order5_metal: bool,
    include_energy: bool = True,
    influence_rfft: mx.array | None = None,
    inv_cell_lengths: mx.array | None = None,
    base_forces: mx.array | None = None,
    is_gpu: bool | None = None,
    is_orthorhombic: bool = True,
    inv_cell_matrix: mx.array | None = None,
    inv_cell_matrix_T: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    gpu_active = (
        "gpu" in str(mx.default_device()).lower()
        if is_gpu is None
        else is_gpu
    )
    use_order5_metal = (
        allow_order5_metal
        and is_orthorhombic
        and assignment_order == 5
        and gpu_active
    )
    if use_order5_metal:
        charge_grid = pme_order5_charge_grid(
            positions,
            charges,
            cell_lengths,
            mesh_shape,
            inv_cell_lengths=inv_cell_lengths,
        )
        rfft_influence = (
            influence[..., : mesh_shape[-1] // 2 + 1]
            if influence_rfft is None
            else influence_rfft
        )
        rho_hat = mx.fft.rfftn(charge_grid)
        phi_hat = rfft_influence * rho_hat
        potential_grid = mx.fft.irfftn(
            phi_hat,
            s=mesh_shape,
            axes=(0, 1, 2),
        )
        if include_energy:
            energy, forces = _pme_order5_energy_forces_from_normalized_real_grid(
                positions,
                charges,
                potential_grid,
                cell_lengths,
                inv_cell_lengths=inv_cell_lengths,
            )
            if base_forces is not None:
                forces = base_forces + forces
        else:
            energy = mx.array(0.0, dtype=mx.float32)
            forces = _pme_order5_forces_from_normalized_real_grid(
                positions,
                charges,
                potential_grid,
                cell_lengths,
                inv_cell_lengths=inv_cell_lengths,
                base_forces=base_forces,
            )
        return energy, forces, charge_grid, rho_hat

    if not is_orthorhombic:
        charge_grid = _assign_charges_bspline_mx(
            positions,
            charges,
            cell_lengths,
            mesh_shape,
            assignment_order=assignment_order,
            inv_cell_matrix=inv_cell_matrix,
        )
        rho_hat = mx.fft.fftn(charge_grid)
        phi_hat = influence * rho_hat
        potential_grid = mx.real(mx.fft.ifftn(phi_hat)) * float(grid_size)
        energy, forces = _interpolate_bspline_potential_and_forces_mx(
            positions,
            charges,
            potential_grid,
            cell_lengths,
            assignment_order=assignment_order,
            inv_cell_matrix=inv_cell_matrix,
            inv_cell_matrix_T=inv_cell_matrix_T,
            include_energy=include_energy,
        )
        if base_forces is not None:
            forces = base_forces + forces
        return energy, forces, charge_grid, rho_hat

    charge_grid = _assign_charges_bspline_mx(
        positions,
        charges,
        cell_lengths,
        mesh_shape,
        assignment_order=assignment_order,
    )
    rho_hat = mx.fft.fftn(charge_grid)
    phi_hat = influence * rho_hat
    assert wavevectors is not None
    kx, ky, kz = wavevectors
    field_hat = mx.stack(
        (
            (-1j * kx) * phi_hat,
            (-1j * ky) * phi_hat,
            (-1j * kz) * phi_hat,
        ),
        axis=0,
    )
    field_grid = (
        mx.moveaxis(
            mx.real(mx.fft.ifftn(field_hat, axes=(-3, -2, -1))),
            0,
            -1,
        )
        * float(grid_size)
    )
    field_at_atoms = _interpolate_bspline_mx(
        positions,
        field_grid,
        cell_lengths,
        assignment_order=assignment_order,
    )
    if include_energy:
        potential_grid = mx.real(mx.fft.ifftn(phi_hat)) * float(grid_size)
        potential_at_atoms = _interpolate_bspline_mx(
            positions,
            potential_grid,
            cell_lengths,
            assignment_order=assignment_order,
        )
        energy = 0.5 * mx.sum(charges * potential_at_atoms)
    else:
        energy = mx.array(0.0, dtype=mx.float32)
    forces = charges[:, None] * field_at_atoms
    if base_forces is not None:
        forces = base_forces + forces
    return energy, forces, charge_grid, rho_hat


def _compiled_reciprocal_force_evaluator(
    mesh_shape: tuple[int, int, int],
    *,
    assignment_order: int,
    device_name: str | None = None,
):
    """Return a cached compiled reciprocal PME force-only graph."""

    resolved_device = str(mx.default_device()) if device_name is None else device_name
    cache_key = (
        mesh_shape,
        assignment_order,
        resolved_device,
    )
    cached = _COMPILED_RECIPROCAL_FORCE_EVALUATORS.get(cache_key)
    if cached is not None:
        return cached
    grid_size = int(np.prod(mesh_shape, dtype=np.int64))
    is_gpu = "gpu" in resolved_device.lower()

    if assignment_order == 5 and is_gpu:
        def evaluate_order5(
            positions: mx.array,
            charges: mx.array,
            cell_lengths: mx.array,
            inv_cell_lengths: mx.array,
            influence_rfft: mx.array,
        ) -> mx.array:
            _, forces, _, _ = _mesh_reciprocal_energy_forces_core_mx(
                positions,
                charges,
                cell_lengths,
                influence=influence_rfft,
                wavevectors=None,
                mesh_shape=mesh_shape,
                assignment_order=5,
                grid_size=grid_size,
                allow_order5_metal=True,
                include_energy=False,
                influence_rfft=influence_rfft,
                inv_cell_lengths=inv_cell_lengths,
                is_gpu=True,
            )
            return forces

        compiled = mx.compile(evaluate_order5)
        _COMPILED_RECIPROCAL_FORCE_EVALUATORS[cache_key] = compiled
        return compiled

    def evaluate(
        positions: mx.array,
        charges: mx.array,
        cell_lengths: mx.array,
        influence: mx.array,
        kx: mx.array,
        ky: mx.array,
        kz: mx.array,
    ) -> mx.array:
        _, forces, _, _ = _mesh_reciprocal_energy_forces_core_mx(
            positions,
            charges,
            cell_lengths,
            influence=influence,
            wavevectors=(kx, ky, kz),
            mesh_shape=mesh_shape,
            assignment_order=assignment_order,
            grid_size=grid_size,
            allow_order5_metal=True,
            include_energy=False,
            is_gpu=is_gpu,
        )
        return forces

    compiled = mx.compile(evaluate)
    _COMPILED_RECIPROCAL_FORCE_EVALUATORS[cache_key] = compiled
    return compiled


def _compiled_reciprocal_add_force_evaluator(
    mesh_shape: tuple[int, int, int],
    *,
    assignment_order: int,
    device_name: str | None = None,
):
    """Return a cached compiled order-five force graph with base-force epilogue."""

    resolved_device = str(mx.default_device()) if device_name is None else device_name
    cache_key = (
        mesh_shape,
        assignment_order,
        resolved_device,
    )
    cached = _COMPILED_RECIPROCAL_ADD_FORCE_EVALUATORS.get(cache_key)
    if cached is not None:
        return cached
    grid_size = int(np.prod(mesh_shape, dtype=np.int64))

    def evaluate_add_order5(
        positions: mx.array,
        charges: mx.array,
        cell_lengths: mx.array,
        inv_cell_lengths: mx.array,
        influence_rfft: mx.array,
        base_forces: mx.array,
    ) -> mx.array:
        _, forces, _, _ = _mesh_reciprocal_energy_forces_core_mx(
            positions,
            charges,
            cell_lengths,
            influence=influence_rfft,
            wavevectors=None,
            mesh_shape=mesh_shape,
            assignment_order=5,
            grid_size=grid_size,
            allow_order5_metal=True,
            include_energy=False,
            influence_rfft=influence_rfft,
            inv_cell_lengths=inv_cell_lengths,
            base_forces=base_forces,
            is_gpu=True,
        )
        return forces

    compiled = mx.compile(evaluate_add_order5)
    _COMPILED_RECIPROCAL_ADD_FORCE_EVALUATORS[cache_key] = compiled
    return compiled


def _compiled_reciprocal_evaluator(
    mesh_shape: tuple[int, int, int],
    *,
    assignment_order: int,
    device_name: str | None = None,
):
    resolved_device = str(mx.default_device()) if device_name is None else device_name
    cache_key = (
        mesh_shape,
        assignment_order,
        resolved_device,
    )
    cached = _COMPILED_RECIPROCAL_EVALUATORS.get(cache_key)
    if cached is not None:
        return cached
    grid_size = int(np.prod(mesh_shape, dtype=np.int64))
    is_gpu = "gpu" in resolved_device.lower()

    if assignment_order == 5 and is_gpu:
        def evaluate_order5(
            positions: mx.array,
            charges: mx.array,
            cell_lengths: mx.array,
            inv_cell_lengths: mx.array,
            influence_rfft: mx.array,
        ) -> tuple[mx.array, mx.array]:
            energy, forces, _, _ = _mesh_reciprocal_energy_forces_core_mx(
                positions,
                charges,
                cell_lengths,
                influence=influence_rfft,
                wavevectors=None,
                mesh_shape=mesh_shape,
                assignment_order=5,
                grid_size=grid_size,
                allow_order5_metal=True,
                include_energy=True,
                influence_rfft=influence_rfft,
                inv_cell_lengths=inv_cell_lengths,
                is_gpu=True,
            )
            return energy, forces

        compiled = mx.compile(evaluate_order5)
        _COMPILED_RECIPROCAL_EVALUATORS[cache_key] = compiled
        return compiled

    def evaluate(
        positions: mx.array,
        charges: mx.array,
        cell_lengths: mx.array,
        influence: mx.array,
        kx: mx.array,
        ky: mx.array,
        kz: mx.array,
    ) -> tuple[mx.array, mx.array]:
        energy, forces, _, _ = _mesh_reciprocal_energy_forces_core_mx(
            positions,
            charges,
            cell_lengths,
            influence=influence,
            wavevectors=(kx, ky, kz),
            mesh_shape=mesh_shape,
            assignment_order=assignment_order,
            grid_size=grid_size,
            allow_order5_metal=True,
            is_gpu=is_gpu,
        )
        return energy, forces

    compiled = mx.compile(evaluate)
    _COMPILED_RECIPROCAL_EVALUATORS[cache_key] = compiled
    return compiled


def _influence_function_np_f64(
    cell_matrix: np.ndarray,
    mesh_shape: tuple[int, int, int],
    *,
    alpha: float,
    coulomb_constant: float,
    deconvolve_assignment: bool,
    assignment_order: int = 2,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], int]:
    """Compute exact FP64 influence and reciprocal wavevectors for any invertible cell."""

    assignment_order = _validate_assignment_order(assignment_order)
    matrix = np.asarray(cell_matrix, dtype=np.float64)
    if matrix.shape == (3,):
        matrix = np.diag(matrix)
    volume = float(np.linalg.det(matrix))
    inv_matrix = np.linalg.inv(matrix)
    nx, ny, nz = mesh_shape
    m0 = (np.fft.fftfreq(nx) * float(nx))[:, None, None]
    m1 = (np.fft.fftfreq(ny) * float(ny))[None, :, None]
    m2 = (np.fft.fftfreq(nz) * float(nz))[None, None, :]
    two_pi = 2.0 * np.pi
    kx = two_pi * (inv_matrix[0, 0] * m0 + inv_matrix[0, 1] * m1 + inv_matrix[0, 2] * m2)
    ky = two_pi * (inv_matrix[1, 0] * m0 + inv_matrix[1, 1] * m1 + inv_matrix[1, 2] * m2)
    kz = two_pi * (inv_matrix[2, 0] * m0 + inv_matrix[2, 1] * m1 + inv_matrix[2, 2] * m2)
    k2 = kx * kx + ky * ky + kz * kz
    mask = k2 > 0.0
    denominator = k2.copy()
    if deconvolve_assignment:
        w0 = np.sinc(m0[:, 0, 0] / float(nx)) ** assignment_order
        w1 = np.sinc(m1[0, :, 0] / float(ny)) ** assignment_order
        w2 = np.sinc(m2[0, 0, :] / float(nz)) ** assignment_order
        window = w0[:, None, None] * w1[None, :, None] * w2[None, None, :]
        denominator = denominator * np.maximum(window * window, 1e-12)
    safe_denominator = np.where(mask, denominator, 1.0)
    influence = (
        float(coulomb_constant)
        * 4.0
        * np.pi
        / volume
        * np.exp(-k2 / (4.0 * float(alpha) * float(alpha)))
        / safe_denominator
    )
    influence = np.where(mask, influence, 0.0)
    return influence, (kx, ky, kz), int(np.prod(mesh_shape) - 1)


def _influence_function_mx(
    cell_lengths_or_matrix: np.ndarray,
    mesh_shape: tuple[int, int, int],
    *,
    alpha: float,
    coulomb_constant: float,
    deconvolve_assignment: bool,
    assignment_order: int = 2,
) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array], int]:
    geometry = np.asarray(cell_lengths_or_matrix, dtype=np.float64)
    if geometry.ndim == 2:
        influence_np, (kx_np, ky_np, kz_np), modes = _influence_function_np_f64(
            geometry,
            mesh_shape,
            alpha=alpha,
            coulomb_constant=coulomb_constant,
            deconvolve_assignment=deconvolve_assignment,
            assignment_order=assignment_order,
        )
        return (
            mx.array(influence_np, dtype=mx.float32),
            (
                mx.array(kx_np, dtype=mx.float32),
                mx.array(ky_np, dtype=mx.float32),
                mx.array(kz_np, dtype=mx.float32),
            ),
            modes,
        )
    assignment_order = _validate_assignment_order(assignment_order)
    k_components = []
    window = mx.ones(mesh_shape, dtype=mx.float32)
    for axis, (length, size) in enumerate(zip(geometry, mesh_shape, strict=True)):
        frequencies = mx.fft.fftfreq(size, d=float(length) / float(size))
        k_axis = 2.0 * float(np.pi) * frequencies
        shape = [1, 1, 1]
        shape[axis] = int(size)
        k_grid = mx.reshape(k_axis, tuple(shape))
        k_components.append(mx.broadcast_to(k_grid, mesh_shape))
        if deconvolve_assignment:
            window_axis = _sinc_mx(
                k_axis * float(length) / (2.0 * float(np.pi) * float(size))
            ) ** assignment_order
            window = window * mx.broadcast_to(mx.reshape(window_axis, tuple(shape)), mesh_shape)

    kx, ky, kz = k_components
    k2 = kx * kx + ky * ky + kz * kz
    mask = k2 > 0.0
    denominator = k2
    if deconvolve_assignment:
        denominator = denominator * mx.maximum(window * window, mx.array(1e-12))
    safe_denominator = mx.where(mask, denominator, 1.0)
    volume = float(np.prod(geometry, dtype=np.float64))
    influence = (
        float(coulomb_constant)
        * 4.0
        * float(np.pi)
        / volume
        * mx.exp(-k2 / (4.0 * float(alpha) * float(alpha)))
        / safe_denominator
    )
    influence = mx.where(mask, influence, 0.0)
    return influence, (kx, ky, kz), int(np.prod(mesh_shape) - 1)


def _differentiable_influence_function_mx(
    cell_lengths_or_matrix: mx.array,
    mesh_shape: tuple[int, int, int],
    *,
    alpha: float,
    coulomb_constant: float,
    deconvolve_assignment: bool,
    assignment_order: int = 2,
) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array], int]:
    """Build reciprocal arrays without detaching cell parameters from MLX."""

    assignment_order = _validate_assignment_order(assignment_order)
    if cell_lengths_or_matrix.ndim == 2:
        matrix = cell_lengths_or_matrix
        volume = (
            matrix[0, 0] * (matrix[1, 1] * matrix[2, 2] - matrix[1, 2] * matrix[2, 1])
            - matrix[0, 1] * (matrix[1, 0] * matrix[2, 2] - matrix[1, 2] * matrix[2, 0])
            + matrix[0, 2] * (matrix[1, 0] * matrix[2, 1] - matrix[1, 1] * matrix[2, 0])
        )
        from mlx_atomistic.core import _inv_3x3

        inv_matrix = _inv_3x3(matrix)
        nx, ny, nz = mesh_shape
        m0 = mx.reshape(mx.fft.fftfreq(nx) * float(nx), (nx, 1, 1))
        m1 = mx.reshape(mx.fft.fftfreq(ny) * float(ny), (1, ny, 1))
        m2 = mx.reshape(mx.fft.fftfreq(nz) * float(nz), (1, 1, nz))
        two_pi = 2.0 * float(np.pi)
        kx = two_pi * (inv_matrix[0, 0] * m0 + inv_matrix[0, 1] * m1 + inv_matrix[0, 2] * m2)
        ky = two_pi * (inv_matrix[1, 0] * m0 + inv_matrix[1, 1] * m1 + inv_matrix[1, 2] * m2)
        kz = two_pi * (inv_matrix[2, 0] * m0 + inv_matrix[2, 1] * m1 + inv_matrix[2, 2] * m2)
        window = mx.ones(mesh_shape, dtype=matrix.dtype)
        if deconvolve_assignment:
            for axis, size in enumerate(mesh_shape):
                modes = mx.fft.fftfreq(size) * float(size)
                window_axis = _sinc_mx(modes / float(size)) ** assignment_order
                shape = [1, 1, 1]
                shape[axis] = int(size)
                window = window * mx.broadcast_to(mx.reshape(window_axis, tuple(shape)), mesh_shape)
        k2 = kx * kx + ky * ky + kz * kz
        mask = k2 > 0.0
        denominator = k2
        if deconvolve_assignment:
            denominator = denominator * mx.maximum(window * window, mx.array(1e-12))
        safe_denominator = mx.where(mask, denominator, 1.0)
        influence = (
            float(coulomb_constant)
            * 4.0
            * float(np.pi)
            / volume
            * mx.exp(-k2 / (4.0 * float(alpha) * float(alpha)))
            / safe_denominator
        )
        influence = mx.where(mask, influence, 0.0)
        return influence, (kx, ky, kz), int(np.prod(mesh_shape) - 1)

    cell_lengths = cell_lengths_or_matrix
    k_components = []
    window = mx.ones(mesh_shape, dtype=mx.float32)
    for axis, size in enumerate(mesh_shape):
        modes = mx.fft.fftfreq(size) * float(size)
        k_axis = 2.0 * float(np.pi) * modes / cell_lengths[axis]
        shape = [1, 1, 1]
        shape[axis] = int(size)
        k_grid = mx.reshape(k_axis, tuple(shape))
        k_components.append(mx.broadcast_to(k_grid, mesh_shape))
        if deconvolve_assignment:
            window_axis = _sinc_mx(modes / float(size)) ** assignment_order
            window = window * mx.broadcast_to(
                mx.reshape(window_axis, tuple(shape)),
                mesh_shape,
            )

    kx, ky, kz = k_components
    k2 = kx * kx + ky * ky + kz * kz
    mask = k2 > 0.0
    denominator = k2
    if deconvolve_assignment:
        denominator = denominator * mx.maximum(window * window, mx.array(1e-12))
    safe_denominator = mx.where(mask, denominator, 1.0)
    influence = (
        float(coulomb_constant)
        * 4.0
        * float(np.pi)
        / mx.prod(cell_lengths)
        * mx.exp(-k2 / (4.0 * float(alpha) * float(alpha)))
        / safe_denominator
    )
    influence = mx.where(mask, influence, 0.0)
    return influence, (kx, ky, kz), int(np.prod(mesh_shape) - 1)


def _sinc_mx(values: mx.array) -> mx.array:
    argument = float(np.pi) * values
    near_zero = mx.abs(argument) < 1e-7
    safe_argument = mx.where(near_zero, 1.0, argument)
    return mx.where(near_zero, 1.0, mx.sin(argument) / safe_argument)


def _scaled_mesh_coordinates_mx(
    positions: mx.array,
    cell_lengths: mx.array,
    mesh_shape: tuple[int, int, int],
    *,
    inv_cell_matrix: mx.array | None = None,
) -> mx.array:
    mesh = mx.array(mesh_shape, dtype=mx.float32)
    if inv_cell_matrix is None:
        return (positions - mx.floor(positions / cell_lengths) * cell_lengths) / cell_lengths * mesh
    fractional = _matmul_3x3(positions, inv_cell_matrix)
    wrapped_fractional = fractional - mx.floor(fractional)
    return wrapped_fractional * mesh


def _assign_charges_cic_mx(
    positions: mx.array,
    charges: mx.array,
    cell_lengths: mx.array,
    mesh_shape: tuple[int, int, int],
) -> mx.array:
    return _assign_charges_bspline_mx(
        positions,
        charges,
        cell_lengths,
        mesh_shape,
        assignment_order=2,
    )


def _assign_charges_bspline_mx(
    positions: mx.array,
    charges: mx.array,
    cell_lengths: mx.array,
    mesh_shape: tuple[int, int, int],
    *,
    assignment_order: int,
    inv_cell_matrix: mx.array | None = None,
) -> mx.array:
    assignment_order = _validate_assignment_order(assignment_order)
    scaled = _scaled_mesh_coordinates_mx(
        positions,
        cell_lengths,
        mesh_shape,
        inv_cell_matrix=inv_cell_matrix,
    )
    base = mx.stop_gradient(
        mx.floor(scaled).astype(mx.int32)
    ) - ((assignment_order - 1) // 2)
    fractions = [scaled[:, axis] - mx.floor(scaled[:, axis]) for axis in range(3)]
    nx, ny, nz = mesh_shape
    grid = mx.zeros((nx * ny * nz,), dtype=mx.float32)
    weights = [
        [
            _bspline_weight_mx(fractions[axis], offset, assignment_order)
            for offset in range(assignment_order)
        ]
        for axis in range(3)
    ]
    for dx in range(assignment_order):
        wx = weights[0][dx]
        ix = (base[:, 0] + dx) % nx
        for dy in range(assignment_order):
            wy = weights[1][dy]
            iy = (base[:, 1] + dy) % ny
            for dz in range(assignment_order):
                wz = weights[2][dz]
                iz = (base[:, 2] + dz) % nz
                flat_index = (ix * ny + iy) * nz + iz
                grid = grid.at[flat_index].add(charges * wx * wy * wz)
    return mx.reshape(grid, mesh_shape)


def _interpolate_cic_mx(
    positions: mx.array,
    grid: mx.array,
    cell_lengths: mx.array,
) -> mx.array:
    return _interpolate_bspline_mx(
        positions,
        grid,
        cell_lengths,
        assignment_order=2,
    )


def _interpolate_bspline_mx(
    positions: mx.array,
    grid: mx.array,
    cell_lengths: mx.array,
    *,
    assignment_order: int,
    inv_cell_matrix: mx.array | None = None,
) -> mx.array:
    assignment_order = _validate_assignment_order(assignment_order)
    mesh_shape = grid.shape[:3]
    trailing_shape = grid.shape[3:]
    n_atoms = int(positions.shape[0])
    scaled = _scaled_mesh_coordinates_mx(
        positions,
        cell_lengths,
        mesh_shape,
        inv_cell_matrix=inv_cell_matrix,
    )
    base = mx.stop_gradient(
        mx.floor(scaled).astype(mx.int32)
    ) - ((assignment_order - 1) // 2)
    fractions = [scaled[:, axis] - mx.floor(scaled[:, axis]) for axis in range(3)]
    values = mx.zeros((n_atoms, *trailing_shape), dtype=grid.dtype)
    nx, ny, nz = mesh_shape
    weights = [
        [
            _bspline_weight_mx(fractions[axis], offset, assignment_order)
            for offset in range(assignment_order)
        ]
        for axis in range(3)
    ]
    for dx in range(assignment_order):
        wx = weights[0][dx]
        ix = (base[:, 0] + dx) % nx
        for dy in range(assignment_order):
            wy = weights[1][dy]
            iy = (base[:, 1] + dy) % ny
            for dz in range(assignment_order):
                wz = weights[2][dz]
                iz = (base[:, 2] + dz) % nz
                weight = wx * wy * wz
                corner_values = grid[ix, iy, iz]
                if trailing_shape:
                    weight = mx.reshape(weight, (n_atoms, *([1] * len(trailing_shape))))
                values = values + weight * corner_values
    return values


def _interpolate_bspline_potential_and_forces_mx(
    positions: mx.array,
    charges: mx.array,
    potential_grid: mx.array,
    cell_lengths: mx.array,
    *,
    assignment_order: int,
    inv_cell_matrix: mx.array | None,
    inv_cell_matrix_T: mx.array | None,
    include_energy: bool = True,
) -> tuple[mx.array, mx.array]:
    """Evaluate reciprocal energy and exact Cartesian forces ``F = -(dE/ds) H^-T``."""

    assignment_order = _validate_assignment_order(assignment_order)
    mesh_shape = potential_grid.shape[:3]
    nx, ny, nz = mesh_shape
    n_atoms = int(positions.shape[0])
    scaled = _scaled_mesh_coordinates_mx(
        positions,
        cell_lengths,
        mesh_shape,
        inv_cell_matrix=inv_cell_matrix,
    )
    base = mx.stop_gradient(
        mx.floor(scaled).astype(mx.int32)
    ) - ((assignment_order - 1) // 2)
    fractions = [scaled[:, axis] - mx.floor(scaled[:, axis]) for axis in range(3)]
    weights = [
        [
            _bspline_weight_mx(fractions[axis], offset, assignment_order)
            for offset in range(assignment_order)
        ]
        for axis in range(3)
    ]
    dweights = [
        [
            _bspline_weight_derivative_mx(fractions[axis], offset, assignment_order)
            for offset in range(assignment_order)
        ]
        for axis in range(3)
    ]
    potential_vals = mx.zeros((n_atoms,), dtype=mx.float32)
    dphi_ds0 = mx.zeros((n_atoms,), dtype=mx.float32)
    dphi_ds1 = mx.zeros((n_atoms,), dtype=mx.float32)
    dphi_ds2 = mx.zeros((n_atoms,), dtype=mx.float32)
    for dx in range(assignment_order):
        wx = weights[0][dx]
        dwx = dweights[0][dx]
        ix = (base[:, 0] + dx) % nx
        for dy in range(assignment_order):
            wy = weights[1][dy]
            dwy = dweights[1][dy]
            iy = (base[:, 1] + dy) % ny
            wx_wy = wx * wy
            dwx_wy = dwx * wy
            wx_dwy = wx * dwy
            for dz in range(assignment_order):
                wz = weights[2][dz]
                dwz = dweights[2][dz]
                iz = (base[:, 2] + dz) % nz
                phi = potential_grid[ix, iy, iz]
                if include_energy:
                    potential_vals = potential_vals + (wx_wy * wz) * phi
                dphi_ds0 = dphi_ds0 + (dwx_wy * wz) * phi
                dphi_ds1 = dphi_ds1 + (wx_dwy * wz) * phi
                dphi_ds2 = dphi_ds2 + (wx_wy * dwz) * phi

    dphi_ds = mx.stack(
        (dphi_ds0 * float(nx), dphi_ds1 * float(ny), dphi_ds2 * float(nz)),
        axis=-1,
    )
    forces_frac = -charges[:, None] * dphi_ds
    if inv_cell_matrix_T is None:
        forces = forces_frac / cell_lengths
    else:
        forces = _matmul_3x3(forces_frac, inv_cell_matrix_T)
    energy = (
        0.5 * mx.sum(charges * potential_vals)
        if include_energy
        else mx.array(0.0, dtype=mx.float32)
    )
    return energy, forces


def _bspline_weight_mx(fraction: mx.array, offset: int, assignment_order: int) -> mx.array:
    values = float(offset + 1) - fraction
    return _cardinal_bspline_mx(values, assignment_order)


def _bspline_weight_derivative_mx(
    fraction: mx.array,
    offset: int,
    assignment_order: int,
) -> mx.array:
    """Return ``dw / df`` where ``w(f) = M_p(offset + 1 - f)``."""

    if assignment_order == 2:
        value = -1.0 if offset == 0 else 1.0
        return mx.full(fraction.shape, value, dtype=mx.float32)
    values = float(offset + 1) - fraction
    return _cardinal_bspline_mx(values - 1.0, assignment_order - 1) - _cardinal_bspline_mx(
        values,
        assignment_order - 1,
    )


def _cardinal_bspline_mx(values: mx.array, order: int) -> mx.array:
    if order == 1:
        return mx.where((values >= 0.0) & (values < 1.0), 1.0, 0.0)
    previous = _cardinal_bspline_mx(values, order - 1)
    shifted_previous = _cardinal_bspline_mx(values - 1.0, order - 1)
    degree = float(order - 1)
    return (values / degree) * previous + ((float(order) - values) / degree) * shifted_previous


def _cardinal_bspline_np(values: np.ndarray, order: int) -> np.ndarray:
    if order == 1:
        return np.where((values >= 0.0) & (values < 1.0), 1.0, 0.0)
    previous = _cardinal_bspline_np(values, order - 1)
    shifted_previous = _cardinal_bspline_np(values - 1.0, order - 1)
    degree = float(order - 1)
    return (values / degree) * previous + ((float(order) - values) / degree) * shifted_previous


def _minimum_image_np_f64(
    displacement: np.ndarray,
    cell_matrix: np.ndarray,
    inv_cell_matrix: np.ndarray,
) -> np.ndarray:
    """Return exact FP64 minimum-image displacements for an invertible cell."""

    off_diag = cell_matrix - np.diag(np.diag(cell_matrix))
    if np.allclose(off_diag, 0.0, atol=1e-12) and np.all(np.diag(cell_matrix) > 0.0):
        lengths = np.diag(cell_matrix)
        return displacement - np.round(displacement / lengths) * lengths
    offsets = np.asarray(
        [(i, j, k) for i in (-1.0, 0.0, 1.0) for j in (-1.0, 0.0, 1.0) for k in (-1.0, 0.0, 1.0)],
        dtype=np.float64,
    )
    shifts = offsets @ cell_matrix
    base_offset = np.round(displacement @ inv_cell_matrix)
    base_disp = displacement - base_offset @ cell_matrix
    candidates = base_disp[..., None, :] + shifts
    dist_sq = np.sum(candidates * candidates, axis=-1)
    best_idx = np.argmin(dist_sq, axis=-1)
    chosen = offsets[best_idx]
    return displacement + (chosen - base_offset) @ cell_matrix


def _validate_fp64_direct_space_pairs(
    direct_space_pairs: mx.array | NeighborBlocks | np.ndarray,
    n_atoms: int,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(direct_space_pairs, NeighborBlocks):
        valid = np.asarray(direct_space_pairs.valid_mask, dtype=bool)
        left = np.asarray(direct_space_pairs.left)[valid]
        right = np.asarray(direct_space_pairs.right)[valid]
        if left.size > 0 and (
            np.any(left < 0)
            or np.any(left >= n_atoms)
            or np.any(right < 0)
            or np.any(right >= n_atoms)
        ):
            msg = "PME direct-space blocks contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
        return left.astype(np.int64, copy=False), right.astype(np.int64, copy=False)

    raw_pairs = np.asarray(direct_space_pairs)
    if raw_pairs.ndim != 2 or raw_pairs.shape[1] != 2:
        msg = "PME direct-space pairs must have shape (n_pairs, 2)"
        raise ValueError(msg)
    if raw_pairs.dtype == np.bool_ or not (
        np.issubdtype(raw_pairs.dtype, np.integer)
        or np.issubdtype(raw_pairs.dtype, np.floating)
    ):
        msg = "PME direct-space pairs must contain integer atom indices"
        raise ValueError(msg)
    if np.issubdtype(raw_pairs.dtype, np.floating):
        if not np.all(np.isfinite(raw_pairs)) or not np.all(raw_pairs == np.floor(raw_pairs)):
            msg = "PME direct-space pairs must contain integer atom indices"
            raise ValueError(msg)
        if raw_pairs.size > 0 and (
            float(np.min(raw_pairs)) < 0.0 or float(np.max(raw_pairs)) >= float(n_atoms)
        ):
            msg = "PME direct-space pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
    elif raw_pairs.size > 0:
        if np.issubdtype(raw_pairs.dtype, np.signedinteger):
            out_of_bounds = int(np.min(raw_pairs)) < 0 or int(np.max(raw_pairs)) >= n_atoms
        else:
            out_of_bounds = int(np.max(raw_pairs)) >= n_atoms
        if out_of_bounds:
            msg = "PME direct-space pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
    pair_arr = raw_pairs.astype(np.int64, copy=False)
    return pair_arr[:, 0], pair_arr[:, 1]


def _pme_coulomb_energy_forces_virial_fp64(
    positions: object,
    charges: object,
    cell: Cell | np.ndarray,
    *,
    coulomb_constant: float,
    config: PMEConfig | None,
    direct_space_pairs: mx.array | NeighborBlocks | np.ndarray | None,
    masses: mx.array | None,
    molecule_ids: object | None,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, object]]:
    """Evaluate exact IEEE-754 float64 triclinic PME energy, forces, and 3x3 virial."""

    resolved_config = _resolve_plan_config(config)
    resolved_coulomb = _validate_coulomb_constant(coulomb_constant)
    if isinstance(cell, Cell):
        cell_matrix = np.asarray(cell.matrix, dtype=np.float64)
    else:
        cell_matrix = np.asarray(cell, dtype=np.float64)
        if cell_matrix.shape == (3,):
            cell_matrix = np.diag(cell_matrix)
    if cell_matrix.shape != (3, 3) or not np.all(np.isfinite(cell_matrix)):
        msg = "PME requires a finite cell matrix with shape (3, 3)"
        raise ValueError(msg)
    volume = float(np.linalg.det(cell_matrix))
    if not np.isfinite(volume) or volume <= 0.0:
        msg = "PME requires a cell matrix with a positive non-singular determinant"
        raise ValueError(msg)
    inv_matrix = np.linalg.inv(cell_matrix)
    heights = 1.0 / np.linalg.norm(inv_matrix, axis=0)

    pos_orig = np.asarray(positions, dtype=np.float64)
    q = np.asarray(charges, dtype=np.float64)
    if pos_orig.ndim != 2 or pos_orig.shape[1] != 3 or not np.all(np.isfinite(pos_orig)):
        msg = "positions must be finite with shape (n_atoms, 3)"
        raise ValueError(msg)
    n_atoms = int(pos_orig.shape[0])
    if q.shape != (n_atoms,) or not np.all(np.isfinite(q)):
        msg = "charges must be finite with shape (n_atoms,)"
        raise ValueError(msg)
    if masses is not None and np.asarray(masses).shape != (n_atoms,):
        msg = "masses must have shape (n_particles,)"
        raise ValueError(msg)
    net_charge = float(np.sum(q))
    if (
        abs(net_charge) > resolved_config.charge_tolerance
        and resolved_config.background_policy != "uniform_neutralizing_plasma"
    ):
        msg = (
            "PME requires a neutral system unless background_policy="
            f"'uniform_neutralizing_plasma', net_charge={net_charge:g}"
        )
        raise ValueError(msg)

    frac = pos_orig @ inv_matrix
    wrapped_frac = frac - np.floor(frac)
    wrapped_pos = wrapped_frac @ cell_matrix
    real_cutoff = _resolve_real_cutoff(resolved_config, heights)
    alpha = float(resolved_config.alpha)
    cutoff2 = real_cutoff * real_cutoff
    two_alpha_over_sqrt_pi = 2.0 * alpha / np.sqrt(np.pi)

    # Direct-space energy, forces, and atomic 3x3 virial
    real_energy = 0.0
    real_forces = np.zeros((n_atoms, 3), dtype=np.float64)
    real_virial_atom = np.zeros((3, 3), dtype=np.float64)
    validated_pairs: tuple[np.ndarray, np.ndarray] | None = None
    if direct_space_pairs is not None:
        validated_pairs = _validate_fp64_direct_space_pairs(direct_space_pairs, n_atoms)
    if validated_pairs is not None and _minimum_image_pair_policy_supported(
        real_cutoff, heights
    ):
        pair_i, pair_j = validated_pairs
        if pair_i.size > 0:
            disp = _minimum_image_np_f64(
                wrapped_pos[pair_i] - wrapped_pos[pair_j],
                cell_matrix,
                inv_matrix,
            )
            r2 = np.sum(disp * disp, axis=-1)
            mask = (r2 > 0.0) & (r2 < cutoff2)
            if np.any(mask):
                disp_m = disp[mask]
                r2_m = r2[mask]
                dist_m = np.sqrt(r2_m)
                qij = q[pair_i[mask]] * q[pair_j[mask]]
                erfc_m = _scipy_erfc(alpha * dist_m)
                real_energy = float(np.sum(resolved_coulomb * qij * erfc_m / dist_m))
                scalar = resolved_coulomb * qij * (
                    erfc_m / (r2_m * dist_m)
                    + two_alpha_over_sqrt_pi * np.exp(-(alpha * alpha) * r2_m) / r2_m
                )
                pair_f = scalar[:, None] * disp_m
                np.add.at(real_forces, pair_i[mask], pair_f)
                np.add.at(real_forces, pair_j[mask], -pair_f)
                real_virial_atom = np.einsum("pa,pb->ab", disp_m, pair_f)
        direct_policy = "compact_pair"
    else:
        ranges = [
            range(-int(ceil(real_cutoff / float(h))) - 1, int(ceil(real_cutoff / float(h))) + 2)
            for h in heights
        ]
        atom_idx = np.arange(n_atoms)
        qij_all = q[:, None] * q[None, :]
        for nx_s in ranges[0]:
            for ny_s in ranges[1]:
                for nz_s in ranges[2]:
                    shift = np.array([nx_s, ny_s, nz_s], dtype=np.float64) @ cell_matrix
                    disp = wrapped_pos[:, None, :] - wrapped_pos[None, :, :] + shift
                    r2 = np.sum(disp * disp, axis=-1)
                    mask = (r2 > 0.0) & (r2 < cutoff2)
                    if nx_s == 0 and ny_s == 0 and nz_s == 0:
                        mask = mask & (atom_idx[:, None] != atom_idx[None, :])
                    if not np.any(mask):
                        continue
                    safe_r2 = np.where(mask, r2, 1.0)
                    dist = np.sqrt(safe_r2)
                    erfc_t = _scipy_erfc(alpha * dist)
                    pe = np.where(mask, resolved_coulomb * qij_all * erfc_t / dist, 0.0)
                    scalar = np.where(
                        mask,
                        resolved_coulomb
                        * qij_all
                        * (
                            erfc_t / (safe_r2 * dist)
                            + two_alpha_over_sqrt_pi
                            * np.exp(-(alpha * alpha) * safe_r2)
                            / safe_r2
                        ),
                        0.0,
                    )
                    pf = scalar[:, :, None] * disp
                    real_energy += 0.5 * float(np.sum(pe))
                    real_forces += np.sum(pf, axis=1)
                    real_virial_atom += 0.5 * np.einsum("ija,ijb->ab", disp, pf)
        direct_policy = "dense"

    # Reciprocal-space B-spline charge assignment, FFT, forces, and 3x3 virial
    mesh_shape = resolved_config.mesh_shape
    order = resolved_config.assignment_order
    nx, ny, nz = mesh_shape
    grid_size = float(nx * ny * nz)
    scaled = wrapped_frac * np.asarray(mesh_shape, dtype=np.float64)
    base = np.floor(scaled).astype(np.int64) - ((order - 1) // 2)
    fractions = [scaled[:, axis] - np.floor(scaled[:, axis]) for axis in range(3)]
    weights = [
        [_cardinal_bspline_np(float(off + 1) - fractions[axis], order) for off in range(order)]
        for axis in range(3)
    ]
    if order == 2:
        dweights = [
            [np.full((n_atoms,), -1.0 if off == 0 else 1.0, dtype=np.float64) for off in range(2)]
            for _ in range(3)
        ]
    else:
        dweights = [
            [
                _cardinal_bspline_np(float(off + 1) - fractions[axis] - 1.0, order - 1)
                - _cardinal_bspline_np(float(off + 1) - fractions[axis], order - 1)
                for off in range(order)
            ]
            for axis in range(3)
        ]
    charge_grid = np.zeros(mesh_shape, dtype=np.float64)
    for dx in range(order):
        ix = (base[:, 0] + dx) % nx
        wx = weights[0][dx]
        for dy in range(order):
            iy = (base[:, 1] + dy) % ny
            wx_wy = wx * weights[1][dy]
            for dz in range(order):
                iz = (base[:, 2] + dz) % nz
                np.add.at(charge_grid, (ix, iy, iz), q * wx_wy * weights[2][dz])

    influence, (kx, ky, kz), _ = _influence_function_np_f64(
        cell_matrix,
        mesh_shape,
        alpha=alpha,
        coulomb_constant=resolved_coulomb,
        deconvolve_assignment=resolved_config.deconvolve_assignment,
        assignment_order=order,
    )
    rho_hat = np.fft.fftn(charge_grid)
    phi_hat = influence * rho_hat
    potential_grid = np.real(np.fft.ifftn(phi_hat)) * grid_size

    phi_atoms = np.zeros((n_atoms,), dtype=np.float64)
    dphi_ds0 = np.zeros((n_atoms,), dtype=np.float64)
    dphi_ds1 = np.zeros((n_atoms,), dtype=np.float64)
    dphi_ds2 = np.zeros((n_atoms,), dtype=np.float64)
    for dx in range(order):
        ix = (base[:, 0] + dx) % nx
        wx, dwx = weights[0][dx], dweights[0][dx]
        for dy in range(order):
            iy = (base[:, 1] + dy) % ny
            wy, dwy = weights[1][dy], dweights[1][dy]
            wx_wy, dwx_wy, wx_dwy = wx * wy, dwx * wy, wx * dwy
            for dz in range(order):
                iz = (base[:, 2] + dz) % nz
                wz, dwz = weights[2][dz], dweights[2][dz]
                phi = potential_grid[ix, iy, iz]
                phi_atoms += (wx_wy * wz) * phi
                dphi_ds0 += (dwx_wy * wz) * phi
                dphi_ds1 += (wx_dwy * wz) * phi
                dphi_ds2 += (wx_wy * dwz) * phi

    reciprocal_energy = 0.5 * float(np.sum(q * phi_atoms))
    forces_frac = -q[:, None] * np.stack([dphi_ds0 * nx, dphi_ds1 * ny, dphi_ds2 * nz], axis=-1)
    reciprocal_forces = forces_frac @ inv_matrix.T

    mode_energy = 0.5 * influence * np.real(rho_hat * np.conj(rho_hat))
    k2 = kx * kx + ky * ky + kz * kz
    nonzero = k2 > 0.0
    safe_k2 = np.where(nonzero, k2, 1.0)
    factor = np.where(nonzero, 2.0 * (1.0 / safe_k2 + 1.0 / (4.0 * alpha * alpha)), 0.0)
    weighted = mode_energy * factor
    e_rec_k = float(np.sum(mode_energy))
    reciprocal_virial_atom = np.array(
        [
            [
                e_rec_k - float(np.sum(weighted * kx * kx)),
                -float(np.sum(weighted * kx * ky)),
                -float(np.sum(weighted * kx * kz)),
            ],
            [
                -float(np.sum(weighted * kx * ky)),
                e_rec_k - float(np.sum(weighted * ky * ky)),
                -float(np.sum(weighted * ky * kz)),
            ],
            [
                -float(np.sum(weighted * kx * kz)),
                -float(np.sum(weighted * ky * kz)),
                e_rec_k - float(np.sum(weighted * kz * kz)),
            ],
        ],
        dtype=np.float64,
    )

    self_energy = -resolved_coulomb * alpha / np.sqrt(np.pi) * float(np.sum(q * q))
    if resolved_config.background_policy == "uniform_neutralizing_plasma":
        background_energy = (
            -resolved_coulomb * np.pi / (2.0 * volume * alpha * alpha) * net_charge * net_charge
        )
    else:
        background_energy = 0.0
    background_virial = background_energy * np.eye(3, dtype=np.float64)

    ids = normalize_molecule_ids(molecule_ids, particle_count=n_atoms)
    if np.array_equal(ids, np.arange(n_atoms, dtype=np.int32)):
        real_virial = real_virial_atom
        reciprocal_virial = reciprocal_virial_atom
    else:
        counts = np.bincount(ids)
        mol_centers = np.zeros((counts.size, 3), dtype=np.float64)
        np.add.at(mol_centers, ids, pos_orig)
        mol_centers /= counts[:, None]
        delta = mol_centers[ids] - pos_orig
        real_virial = real_virial_atom + np.einsum("ia,ib->ab", delta, real_forces)
        reciprocal_virial = reciprocal_virial_atom + np.einsum(
            "ia,ib->ab", delta, reciprocal_forces
        )

    total_energy = real_energy + reciprocal_energy + self_energy + background_energy
    total_forces = real_forces + reciprocal_forces
    total_virial = real_virial + reciprocal_virial + background_virial
    components: dict[str, object] = {
        "coulomb_real": real_energy,
        "coulomb_reciprocal": reciprocal_energy,
        "coulomb_self": self_energy,
        "coulomb_background": background_energy,
        "virial_real": real_virial,
        "virial_reciprocal": reciprocal_virial,
        "virial_background": background_virial,
        "direct_space_policy": direct_policy,
    }
    return total_energy, total_forces, total_virial, components
