"""Analytical RI-RHF, RI-UHF, RI-MP2, and RI-UMP2 gradients and ForceTerm."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import numpy as np
import scipy.linalg
import scipy.sparse.linalg

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.qc._eri_metal import (
    apply_eri_3c_schwarz_mask,
    can_use_metal_eri_3c,
)
from mlx_atomistic.qc._grad_metal import (
    ClosedShellCPHFMetalOperator,
    GradBackend,
    OpenShellCPHFMetalOperator,
    compute_eri_3c_for_grad,
    resolve_grad_backend,
    ri_jk_response_metal,
    ri_uhf_jk_response_metal,
    validate_grad_backend,
)
from mlx_atomistic.qc._gto_grad_kernels import (
    _ERI3C_GRAD_SCRATCH_CAP_BYTES,
    contract_1e_gradients,
    contract_eri_2c_gradient,
    contract_eri_3c_gradient,
    nuclear_repulsion_gradient,
)
from mlx_atomistic.qc._gto_kernels import (
    compute_eri_2c_matrix,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
)
from mlx_atomistic.qc._response_exec import RICPUResponseExecutor, cpu_response_budget
from mlx_atomistic.qc._supplied_results import (
    validate_supplied_density,
    validate_supplied_fock,
    validate_supplied_occupied_orbitals,
)
from mlx_atomistic.qc._validation import (
    _SCFConvergenceError,
    compute_basis_fingerprint,
    compute_core_hamiltonian_fingerprint,
    compute_electronic_embedding_fingerprint,
    compute_geometry_basis_fingerprint,
    compute_geometry_fingerprint,
    validate_integrals_identity,
    validate_rhf_identity,
    validate_uhf_identity,
)
from mlx_atomistic.qc.basis import BasisSet, default_aux_basis, load_basis
from mlx_atomistic.qc.embedding import (
    PointChargeField,
    compute_point_charge_attraction,
    contract_point_charge_gradients,
    nuclear_mm_repulsion_energy,
    nuclear_mm_repulsion_gradients,
)
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _check_matrix_finite_and_symmetric,
    _symmetrize_matrix,
    _validate_basis_matches_system,
    _validate_nonneg_real,
    _validate_one_electron_and_scalars,
    compute_eri_3c,
)
from mlx_atomistic.qc.molecule import (
    _CHEMCORE_ORBITALS,
    BOHR_TO_ANGSTROM,
    MolecularSystem,
    _validate_real_numeric_positions,
)
from mlx_atomistic.qc.mp2 import RIMP2Config, _build_b_iap
from mlx_atomistic.qc.rhf import (
    _RHF_HOST_BUFFER_CAP_BYTES,
    RHFConfig,
    RHFResult,
    _build_exchange_half_from_density,
    _require_nonneg_int,
    _require_pos_float,
    run_rhf,
)
from mlx_atomistic.qc.scf_guess import SCFGuess, _PreviousSCF, _run_from_previous
from mlx_atomistic.qc.uhf import (
    UHFConfig,
    UHFResult,
    _build_spin_exchange_from_mo,
    run_uhf,
)
from mlx_atomistic.qc.ump2 import RIUMP2Config, _build_spin_b_iap

if TYPE_CHECKING:
    from mlx_atomistic.qc.mol_ks import UKSConfig

# CODATA 2018 / exact SI 2019 conversion constants matching mlx_atomistic.ase.
_HARTREE_TO_EV = 27.211386245988
_EV_TO_KJ_PER_MOL = 96.48533212331001
_HARTREE_TO_KJ_PER_MOL = _HARTREE_TO_EV * _EV_TO_KJ_PER_MOL

_GRAD_HOST_BUFFER_CAP_BYTES = 64 << 20
_DEFAULT_GRAD_RHF_CONFIG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)
_DEFAULT_GRAD_UHF_CONFIG = UHFConfig(
    max_iterations=200,
    energy_tol=1e-12,
    density_tol=1e-10,
    grad_tol=1e-10,
)
_FROZEN_ACTIVE_GAP_TOL = 1e-12
# Refine a Metal CPHF candidate only below this share of the right-hand side. The Metal
# solve targets 1e-5, so a larger float64 residual marks a biased or stalled candidate.
_CPHF_REFINE_RESIDUAL = 1e-3
_EIGH_GAP_TOL = 1e-14
_SEMICANON_OFFDIAG_TOL = 1e-12
_FROZEN_COUPLE_TOL = 1e-8
_FORCE_TERM_METHODS: dict[str, Literal["rhf", "rimp2", "uhf", "riump2"]] = {
    "rhf": "rhf",
    "ri-rhf": "rhf",
    "rimp2": "rimp2",
    "ri-mp2": "rimp2",
    "uhf": "uhf",
    "ri-uhf": "uhf",
    "riump2": "riump2",
    "ri-ump2": "riump2",
}
_DEFAULT_SCHWARZ_TOL: float = 1e-12

EriPrecision = Literal["fp64", "fp32"]
EriBackend = Literal["auto", "cpu", "metal"]


def _require_finite_real_scalar(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not np.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _freeze_grad_array(arr: np.ndarray, n_atoms: int, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if out.shape != (n_atoms, 3) or not np.all(np.isfinite(out)):
        msg = f"{name} must be a finite float64 array of shape {(n_atoms, 3)}, got {out.shape}"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


def _freeze_mm_grad_pair(
    mm_gradient: np.ndarray | None,
    mm_forces: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if (mm_gradient is None) != (mm_forces is None):
        msg = "mm_gradient and mm_forces must both be provided or both be None"
        raise ValueError(msg)
    if mm_gradient is None or mm_forces is None:
        return None, None
    g_mm = _as_real_f64_contiguous(mm_gradient, "mm_gradient", copy=True)
    f_mm = _as_real_f64_contiguous(mm_forces, "mm_forces", copy=True)
    if g_mm.ndim != 2 or g_mm.shape[1] != 3 or not np.all(np.isfinite(g_mm)):
        msg = f"mm_gradient must be a finite float64 array of shape (n_mm, 3), got {g_mm.shape}"
        raise ValueError(msg)
    if f_mm.shape != g_mm.shape or not np.all(np.isfinite(f_mm)):
        msg = f"mm_forces must be a finite float64 array of shape {g_mm.shape}, got {f_mm.shape}"
        raise ValueError(msg)
    g_mm.setflags(write=False)
    f_mm.setflags(write=False)
    return g_mm, f_mm


def _optional_arrays_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return bool(np.array_equal(a, b))


def _validate_point_charges_for_integrals(
    point_charges: PointChargeField | None,
    integrals: RIIntegrals | None,
) -> PointChargeField | None:
    if point_charges is not None and not isinstance(point_charges, PointChargeField):
        msg = (
            "point_charges must be a PointChargeField or None, "
            f"got {type(point_charges).__name__}"
        )
        raise ValueError(msg)
    if integrals is not None:
        if integrals.point_charges is None and point_charges is not None:
            msg = (
                "integrals was built without point_charges, pass matching integrals "
                "or omit integrals"
            )
            raise ValueError(msg)
        if integrals.point_charges is not None and point_charges is None:
            msg = (
                "integrals was built with point_charges, pass matching point_charges "
                "explicitly"
            )
            raise ValueError(msg)
        if (
            integrals.point_charges is not None
            and point_charges is not None
            and integrals.point_charges != point_charges
        ):
            msg = "point_charges does not match integrals.point_charges"
            raise ValueError(msg)
    return point_charges


def _merge_grad_backend_request(
    backend: object,
    config_backend: GradBackend | None,
) -> GradBackend:
    req = validate_grad_backend(backend)
    if config_backend is None:
        return req
    cfg = validate_grad_backend(config_backend)
    if req != "auto" and cfg != "auto" and req != cfg:
        msg = (
            f"backend={req!r} conflicts with grad_config.backend={cfg!r}, "
            "set only one or pass matching values"
        )
        raise ValueError(msg)
    return req if req != "auto" else cfg


def _validate_optional_eri_precision(
    value: object,
    name: str = "eri_precision",
) -> EriPrecision | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in ("fp64", "fp32"):
        msg = f"{name} must be 'fp64', 'fp32', or None, got {value!r}"
        raise ValueError(msg)
    return value


def _validate_optional_eri_backend(
    value: object,
    name: str = "eri_backend",
) -> EriBackend | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in ("auto", "cpu", "metal"):
        msg = f"{name} must be 'auto', 'cpu', 'metal', or None, got {value!r}"
        raise ValueError(msg)
    return value


def _validate_optional_nonneg_real(
    value: object,
    name: str,
) -> float | None:
    if value is None:
        return None
    return _validate_nonneg_real(value, name)


def _merge_schwarz_tol_with_explicit(
    schwarz_tol: object,
    config_schwarz_tol: float | None,
) -> tuple[float, bool]:
    req = _validate_optional_nonneg_real(schwarz_tol, "schwarz_tol")
    cfg = _validate_optional_nonneg_real(config_schwarz_tol, "grad_config.schwarz_tol")
    if req is not None and cfg is not None and req != cfg:
        msg = (
            f"schwarz_tol={req!r} conflicts with grad_config.schwarz_tol={cfg!r}, "
            "set only one or pass matching values"
        )
        raise ValueError(msg)
    if req is not None:
        return req, True
    if cfg is not None:
        return cfg, True
    return _DEFAULT_SCHWARZ_TOL, False


def _merge_schwarz_tol(
    schwarz_tol: object,
    config_schwarz_tol: float | None,
) -> float:
    val, _ = _merge_schwarz_tol_with_explicit(schwarz_tol, config_schwarz_tol)
    return val


def _merge_eri_precision_request(
    eri_precision: object,
    config_eri_precision: EriPrecision | None,
) -> EriPrecision | None:
    req = _validate_optional_eri_precision(eri_precision, "eri_precision")
    cfg = _validate_optional_eri_precision(config_eri_precision, "grad_config.eri_precision")
    if req is not None and cfg is not None and req != cfg:
        msg = (
            f"eri_precision={req!r} conflicts with grad_config.eri_precision={cfg!r}, "
            "set only one or pass matching values"
        )
        raise ValueError(msg)
    return req if req is not None else cfg


def _merge_eri_backend_request(
    eri_backend: object,
    config_eri_backend: EriBackend | None,
) -> EriBackend | None:
    req = _validate_optional_eri_backend(eri_backend, "eri_backend")
    cfg = _validate_optional_eri_backend(config_eri_backend, "grad_config.eri_backend")
    if req is not None and cfg is not None and req != cfg:
        msg = (
            f"eri_backend={req!r} conflicts with grad_config.eri_backend={cfg!r}, "
            "set only one or pass matching values"
        )
        raise ValueError(msg)
    return req if req is not None else cfg


def _resolve_grad_eri_options(
    resolved_backend: Literal["cpu", "metal"],
    *,
    eri_backend: EriBackend | None,
    eri_precision: EriPrecision | None,
    integrals_eri_precision: EriPrecision | None = None,
) -> tuple[Literal["cpu", "metal"], EriPrecision]:
    """Resolve effective ERI backend and precision from resolved gradient backend and overrides."""

    if integrals_eri_precision is not None:
        if eri_precision is not None and eri_precision != integrals_eri_precision:
            msg = (
                f"eri_precision={eri_precision!r} conflicts with prebuilt "
                f"integrals.eri_precision={integrals_eri_precision!r}"
            )
            raise ValueError(msg)
        eri_precision_eff: EriPrecision = integrals_eri_precision
        if eri_backend == "metal":
            if not mx.metal.is_available():
                msg = "Metal GPU three-center ERI backend requires Apple Silicon Metal GPU"
                raise RuntimeError(msg)
            eri_backend_eff: Literal["cpu", "metal"] = "metal"
        elif eri_backend == "cpu" or integrals_eri_precision == "fp64":
            eri_backend_eff = "cpu"
        else:
            eri_backend_eff = resolved_backend
        return eri_backend_eff, eri_precision_eff

    if eri_backend is None or eri_backend == "auto":
        eri_backend_eff = resolved_backend
    elif eri_backend == "metal":
        if not mx.metal.is_available():
            msg = "Metal GPU three-center ERI backend requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        eri_backend_eff = "metal"
    else:
        eri_backend_eff = "cpu"

    if eri_precision is None:
        eri_precision_eff = "fp32" if eri_backend_eff == "metal" else "fp64"
    else:
        eri_precision_eff = eri_precision
    return eri_backend_eff, eri_precision_eff


def _expected_nuclear_repulsion(
    system: MolecularSystem,
    point_charges: PointChargeField | None,
) -> float:
    e_nuc = system.nuclear_repulsion_energy
    if point_charges is not None:
        e_nuc = e_nuc + nuclear_mm_repulsion_energy(system, point_charges)
    return e_nuc


@dataclass(frozen=True)
class RHFGradientResult:
    """Analytical nuclear gradient result for closed-shell RI-RHF.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total analytical nuclear gradient ``dE/dR`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Analytical nuclear forces ``-dE/dR`` of shape ``(n_atoms, 3)``
            in Hartree/bohr.
        nuclear_gradient: Nuclear-nuclear (and optional nuclear-MM) repulsion
            gradient ``(n_atoms, 3)``.
        one_electron_gradient: Combined core-Hamiltonian (including optional
            point-charge embedding) and Pulay overlap gradient ``(n_atoms, 3)``.
        two_electron_gradient: Resolution-of-the-identity two-electron gradient
            ``(n_atoms, 3)``.
        total_energy: Total RI-RHF energy in Hartree.
        mm_gradient: Optional analytical gradient on MM point charges of shape
            ``(n_mm, 3)`` in Hartree/bohr when ``point_charges`` is provided,
            otherwise ``None``.
        mm_forces: Optional analytical forces ``-mm_gradient`` on MM point
            charges of shape ``(n_mm, 3)`` in Hartree/bohr when
            ``point_charges`` is provided, otherwise ``None``.
        scf_result: SCF state of this gradient if ``keep_scf_result=True``,
            otherwise ``None``. Not compared.
    """

    gradient: np.ndarray
    forces: np.ndarray
    nuclear_gradient: np.ndarray
    one_electron_gradient: np.ndarray
    two_electron_gradient: np.ndarray
    total_energy: float
    mm_gradient: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    scf_result: RHFResult | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        gradient = _freeze_grad_array(grad_raw, n_atoms, "gradient")
        forces = _freeze_grad_array(self.forces, n_atoms, "forces")
        nuc_grad = _freeze_grad_array(self.nuclear_gradient, n_atoms, "nuclear_gradient")
        one_grad = _freeze_grad_array(
            self.one_electron_gradient,
            n_atoms,
            "one_electron_gradient",
        )
        two_grad = _freeze_grad_array(
            self.two_electron_gradient,
            n_atoms,
            "two_electron_gradient",
        )
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")
        g_mm, f_mm = _freeze_mm_grad_pair(self.mm_gradient, self.mm_forces)

        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "nuclear_gradient", nuc_grad)
        object.__setattr__(self, "one_electron_gradient", one_grad)
        object.__setattr__(self, "two_electron_gradient", two_grad)
        object.__setattr__(self, "total_energy", e_tot)
        object.__setattr__(self, "mm_gradient", g_mm)
        object.__setattr__(self, "mm_forces", f_mm)

    def __eq__(self, other: object) -> bool:
        """Compare two `RHFGradientResult` instances by exact value equality."""

        if not isinstance(other, RHFGradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.nuclear_gradient, other.nuclear_gradient)
            and np.array_equal(self.one_electron_gradient, other.one_electron_gradient)
            and np.array_equal(self.two_electron_gradient, other.two_electron_gradient)
            and _optional_arrays_equal(self.mm_gradient, other.mm_gradient)
            and _optional_arrays_equal(self.mm_forces, other.mm_forces)
        )


@dataclass(frozen=True)
class UHFGradientResult:
    """Analytical nuclear gradient result for open-shell RI-UHF.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total analytical nuclear gradient ``dE/dR`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Analytical nuclear forces ``-dE/dR`` of shape ``(n_atoms, 3)``
            in Hartree/bohr.
        nuclear_gradient: Nuclear-nuclear (and optional nuclear-MM) repulsion
            gradient ``(n_atoms, 3)``.
        one_electron_gradient: Combined core-Hamiltonian (including optional
            point-charge embedding) and Pulay overlap gradient ``(n_atoms, 3)``.
        two_electron_gradient: Resolution-of-the-identity two-electron gradient
            ``(n_atoms, 3)``.
        total_energy: Total RI-UHF energy in Hartree.
        s_squared: Expectation value ``<S^2>`` of the UHF determinant.
        mm_gradient: Optional analytical gradient on MM point charges of shape
            ``(n_mm, 3)`` in Hartree/bohr when ``point_charges`` is provided,
            otherwise ``None``.
        mm_forces: Optional analytical forces ``-mm_gradient`` on MM point
            charges of shape ``(n_mm, 3)`` in Hartree/bohr when
            ``point_charges`` is provided, otherwise ``None``.
        scf_result: SCF state of this gradient if ``keep_scf_result=True``,
            otherwise ``None``. Not compared.
    """

    gradient: np.ndarray
    forces: np.ndarray
    nuclear_gradient: np.ndarray
    one_electron_gradient: np.ndarray
    two_electron_gradient: np.ndarray
    total_energy: float
    s_squared: float
    mm_gradient: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    scf_result: UHFResult | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        gradient = _freeze_grad_array(grad_raw, n_atoms, "gradient")
        forces = _freeze_grad_array(self.forces, n_atoms, "forces")
        nuc_grad = _freeze_grad_array(self.nuclear_gradient, n_atoms, "nuclear_gradient")
        one_grad = _freeze_grad_array(
            self.one_electron_gradient,
            n_atoms,
            "one_electron_gradient",
        )
        two_grad = _freeze_grad_array(
            self.two_electron_gradient,
            n_atoms,
            "two_electron_gradient",
        )
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")
        s2 = _require_finite_real_scalar(self.s_squared, "s_squared")
        if s2 < 0.0:
            msg = f"s_squared must be nonnegative, got {s2!r}"
            raise ValueError(msg)
        g_mm, f_mm = _freeze_mm_grad_pair(self.mm_gradient, self.mm_forces)

        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "nuclear_gradient", nuc_grad)
        object.__setattr__(self, "one_electron_gradient", one_grad)
        object.__setattr__(self, "two_electron_gradient", two_grad)
        object.__setattr__(self, "total_energy", e_tot)
        object.__setattr__(self, "s_squared", s2)
        object.__setattr__(self, "mm_gradient", g_mm)
        object.__setattr__(self, "mm_forces", f_mm)

    def __eq__(self, other: object) -> bool:
        """Compare two `UHFGradientResult` instances by exact value equality."""

        if not isinstance(other, UHFGradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.s_squared == other.s_squared
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.nuclear_gradient, other.nuclear_gradient)
            and np.array_equal(self.one_electron_gradient, other.one_electron_gradient)
            and np.array_equal(self.two_electron_gradient, other.two_electron_gradient)
            and _optional_arrays_equal(self.mm_gradient, other.mm_gradient)
            and _optional_arrays_equal(self.mm_forces, other.mm_forces)
        )


@dataclass(frozen=True)
class RHFGradientConfig:
    """Configuration for closed-shell RI-RHF analytical nuclear gradients.

    Attributes:
        backend: Execution backend selector, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, follows the resolved
            gradient backend.
    """

    backend: GradBackend = "auto"
    schwarz_tol: float | None = None
    eri_precision: EriPrecision | None = None
    eri_backend: EriBackend | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", validate_grad_backend(self.backend))
        object.__setattr__(
            self,
            "schwarz_tol",
            _validate_optional_nonneg_real(self.schwarz_tol, "schwarz_tol"),
        )
        object.__setattr__(
            self,
            "eri_precision",
            _validate_optional_eri_precision(self.eri_precision, "eri_precision"),
        )
        object.__setattr__(
            self,
            "eri_backend",
            _validate_optional_eri_backend(self.eri_backend, "eri_backend"),
        )


@dataclass(frozen=True)
class UHFGradientConfig:
    """Configuration for open-shell RI-UHF analytical nuclear gradients.

    Attributes:
        backend: Execution backend selector, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, follows the resolved
            gradient backend.
    """

    backend: GradBackend = "auto"
    schwarz_tol: float | None = None
    eri_precision: EriPrecision | None = None
    eri_backend: EriBackend | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", validate_grad_backend(self.backend))
        object.__setattr__(
            self,
            "schwarz_tol",
            _validate_optional_nonneg_real(self.schwarz_tol, "schwarz_tol"),
        )
        object.__setattr__(
            self,
            "eri_precision",
            _validate_optional_eri_precision(self.eri_precision, "eri_precision"),
        )
        object.__setattr__(
            self,
            "eri_backend",
            _validate_optional_eri_backend(self.eri_backend, "eri_backend"),
        )


@dataclass(frozen=True)
class RIMP2GradientConfig:
    """Configuration for the CPHF / Z-vector linear solver in RI-MP2 gradients.

    Attributes:
        cphf_tol: Convergence tolerance on the maximum absolute residual of the
            CPHF Z-vector equation. Defaults to ``1e-11``.
        cphf_max_iter: Maximum number of preconditioned conjugate gradient
            iterations. Defaults to ``100``.
        backend: Execution backend selector, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, follows the resolved
            gradient backend.
    """

    cphf_tol: float = 1e-11
    cphf_max_iter: int = 100
    backend: GradBackend = "auto"
    schwarz_tol: float | None = None
    eri_precision: EriPrecision | None = None
    eri_backend: EriBackend | None = None

    def __post_init__(self) -> None:
        tol = _require_pos_float(self.cphf_tol, "cphf_tol")
        max_iter = _require_nonneg_int(self.cphf_max_iter, "cphf_max_iter")
        if max_iter < 1:
            msg = f"cphf_max_iter must be at least 1, got {max_iter}"
            raise ValueError(msg)
        object.__setattr__(self, "cphf_tol", tol)
        object.__setattr__(self, "cphf_max_iter", max_iter)
        object.__setattr__(self, "backend", validate_grad_backend(self.backend))
        object.__setattr__(
            self,
            "schwarz_tol",
            _validate_optional_nonneg_real(self.schwarz_tol, "schwarz_tol"),
        )
        object.__setattr__(
            self,
            "eri_precision",
            _validate_optional_eri_precision(self.eri_precision, "eri_precision"),
        )
        object.__setattr__(
            self,
            "eri_backend",
            _validate_optional_eri_backend(self.eri_backend, "eri_backend"),
        )


@dataclass(frozen=True)
class RIUMP2GradientConfig:
    """Configuration for the coupled spin-separated CPHF solver in RI-UMP2 gradients.

    Attributes:
        cphf_tol: Convergence tolerance on the maximum absolute residual of the
            coupled alpha/beta CPHF Z-vector equation. Defaults to ``1e-11``.
        cphf_max_iter: Maximum number of linear solver iterations. Defaults to
            ``100``.
        backend: Execution backend selector, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, follows the resolved
            gradient backend.
    """

    cphf_tol: float = 1e-11
    cphf_max_iter: int = 100
    backend: GradBackend = "auto"
    schwarz_tol: float | None = None
    eri_precision: EriPrecision | None = None
    eri_backend: EriBackend | None = None

    def __post_init__(self) -> None:
        tol = _require_pos_float(self.cphf_tol, "cphf_tol")
        max_iter = _require_nonneg_int(self.cphf_max_iter, "cphf_max_iter")
        if max_iter < 1:
            msg = f"cphf_max_iter must be at least 1, got {max_iter}"
            raise ValueError(msg)
        object.__setattr__(self, "cphf_tol", tol)
        object.__setattr__(self, "cphf_max_iter", max_iter)
        object.__setattr__(self, "backend", validate_grad_backend(self.backend))
        object.__setattr__(
            self,
            "schwarz_tol",
            _validate_optional_nonneg_real(self.schwarz_tol, "schwarz_tol"),
        )
        object.__setattr__(
            self,
            "eri_precision",
            _validate_optional_eri_precision(self.eri_precision, "eri_precision"),
        )
        object.__setattr__(
            self,
            "eri_backend",
            _validate_optional_eri_backend(self.eri_backend, "eri_backend"),
        )


@dataclass(frozen=True)
class RIMP2GradientResult:
    """Analytical nuclear gradient result for closed-shell RI-MP2.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total analytical RI-MP2 nuclear gradient ``d(E_RHF + E_MP2)/dR``
            of shape ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Total analytical nuclear forces ``-gradient`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        rhf_gradient: RI-RHF component of the nuclear gradient ``(n_atoms, 3)``.
        mp2_correlation_gradient: RI-MP2 correlation contribution
            ``gradient - rhf_gradient`` of shape ``(n_atoms, 3)``.
        total_energy: Total RI-MP2 energy ``rhf_energy + correlation_energy`` in
            Hartree.
        rhf_energy: Underlying RI-RHF total energy in Hartree.
        correlation_energy: RI-MP2 correlation energy in Hartree.
        n_frozen: Number of frozen core spatial orbitals.
        cphf_converged: Whether the CPHF Z-vector solver met ``cphf_tol``.
        cphf_iterations: Number of preconditioned CG iterations performed.
        cphf_residual: Final maximum absolute CPHF residual norm.
        mm_gradient: Optional total analytical gradient on MM point charges of
            shape ``(n_mm, 3)`` in Hartree/bohr when ``point_charges`` is
            provided, otherwise ``None``.
        mm_forces: Optional total analytical forces ``-mm_gradient`` on MM
            point charges of shape ``(n_mm, 3)`` in Hartree/bohr when
            ``point_charges`` is provided, otherwise ``None``.
        scf_result: SCF state of this gradient if ``keep_scf_result=True``,
            otherwise ``None``. Not compared.
    """

    gradient: np.ndarray
    forces: np.ndarray
    rhf_gradient: np.ndarray
    mp2_correlation_gradient: np.ndarray
    total_energy: float
    rhf_energy: float
    correlation_energy: float
    n_frozen: int
    cphf_converged: bool
    cphf_iterations: int
    cphf_residual: float
    mm_gradient: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    scf_result: RHFResult | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        gradient = _freeze_grad_array(grad_raw, n_atoms, "gradient")
        forces = _freeze_grad_array(self.forces, n_atoms, "forces")
        rhf_grad = _freeze_grad_array(self.rhf_gradient, n_atoms, "rhf_gradient")
        mp2_grad = _freeze_grad_array(
            self.mp2_correlation_gradient,
            n_atoms,
            "mp2_correlation_gradient",
        )
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")
        e_rhf = _require_finite_real_scalar(self.rhf_energy, "rhf_energy")
        e_corr = _require_finite_real_scalar(self.correlation_energy, "correlation_energy")
        cphf_res = _require_finite_real_scalar(self.cphf_residual, "cphf_residual")
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        cphf_iter = _require_nonneg_int(self.cphf_iterations, "cphf_iterations")
        if not isinstance(self.cphf_converged, bool):
            msg = f"cphf_converged must be a bool, got {self.cphf_converged!r}"
            raise ValueError(msg)
        g_mm, f_mm = _freeze_mm_grad_pair(self.mm_gradient, self.mm_forces)

        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "rhf_gradient", rhf_grad)
        object.__setattr__(self, "mp2_correlation_gradient", mp2_grad)
        object.__setattr__(self, "total_energy", e_tot)
        object.__setattr__(self, "rhf_energy", e_rhf)
        object.__setattr__(self, "correlation_energy", e_corr)
        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "cphf_iterations", cphf_iter)
        object.__setattr__(self, "cphf_residual", cphf_res)
        object.__setattr__(self, "mm_gradient", g_mm)
        object.__setattr__(self, "mm_forces", f_mm)

    def __eq__(self, other: object) -> bool:
        """Compare two `RIMP2GradientResult` instances by exact value equality."""

        if not isinstance(other, RIMP2GradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.rhf_energy == other.rhf_energy
            and self.correlation_energy == other.correlation_energy
            and self.n_frozen == other.n_frozen
            and self.cphf_converged == other.cphf_converged
            and self.cphf_iterations == other.cphf_iterations
            and self.cphf_residual == other.cphf_residual
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.rhf_gradient, other.rhf_gradient)
            and np.array_equal(self.mp2_correlation_gradient, other.mp2_correlation_gradient)
            and _optional_arrays_equal(self.mm_gradient, other.mm_gradient)
            and _optional_arrays_equal(self.mm_forces, other.mm_forces)
        )


@dataclass(frozen=True)
class RIUMP2GradientResult:
    """Analytical nuclear gradient result for open-shell RI-UMP2.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total analytical RI-UMP2 nuclear gradient
            ``d(E_UHF + E_UMP2)/dR`` of shape ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Total analytical nuclear forces ``-gradient`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        uhf_gradient: RI-UHF component of the nuclear gradient ``(n_atoms, 3)``.
        mp2_correlation_gradient: RI-UMP2 correlation contribution
            ``gradient - uhf_gradient`` of shape ``(n_atoms, 3)``.
        total_energy: Total RI-UMP2 energy ``uhf_energy + correlation_energy``
            in Hartree.
        uhf_energy: Underlying RI-UHF total energy in Hartree.
        correlation_energy: RI-UMP2 correlation energy in Hartree.
        same_spin_energy: Same-spin correlation energy ``E_aa + E_bb`` in
            Hartree.
        opposite_spin_energy: Opposite-spin correlation energy ``E_ab`` in
            Hartree.
        n_frozen: Number of frozen core orbitals per spin channel.
        s_squared: Expectation value ``<S^2>`` of the UHF reference determinant.
        cphf_converged: Whether the coupled CPHF Z-vector solver met
            ``cphf_tol``.
        cphf_iterations: Number of linear solver iterations performed.
        cphf_residual: Final maximum absolute CPHF residual norm.
        mm_gradient: Optional total analytical gradient on MM point charges of
            shape ``(n_mm, 3)`` in Hartree/bohr when ``point_charges`` is
            provided, otherwise ``None``.
        mm_forces: Optional total analytical forces ``-mm_gradient`` on MM
            point charges of shape ``(n_mm, 3)`` in Hartree/bohr when
            ``point_charges`` is provided, otherwise ``None``.
        scf_result: SCF state of this gradient if ``keep_scf_result=True``,
            otherwise ``None``. Not compared.
    """

    gradient: np.ndarray
    forces: np.ndarray
    uhf_gradient: np.ndarray
    mp2_correlation_gradient: np.ndarray
    total_energy: float
    uhf_energy: float
    correlation_energy: float
    same_spin_energy: float
    opposite_spin_energy: float
    n_frozen: int
    s_squared: float
    cphf_converged: bool
    cphf_iterations: int
    cphf_residual: float
    mm_gradient: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    scf_result: UHFResult | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        gradient = _freeze_grad_array(grad_raw, n_atoms, "gradient")
        forces = _freeze_grad_array(self.forces, n_atoms, "forces")
        uhf_grad = _freeze_grad_array(self.uhf_gradient, n_atoms, "uhf_gradient")
        mp2_grad = _freeze_grad_array(
            self.mp2_correlation_gradient,
            n_atoms,
            "mp2_correlation_gradient",
        )
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")
        e_uhf = _require_finite_real_scalar(self.uhf_energy, "uhf_energy")
        e_corr = _require_finite_real_scalar(self.correlation_energy, "correlation_energy")
        e_ss = _require_finite_real_scalar(self.same_spin_energy, "same_spin_energy")
        e_os = _require_finite_real_scalar(self.opposite_spin_energy, "opposite_spin_energy")
        s2 = _require_finite_real_scalar(self.s_squared, "s_squared")
        if s2 < 0.0:
            msg = f"s_squared must be nonnegative, got {s2!r}"
            raise ValueError(msg)
        cphf_res = _require_finite_real_scalar(self.cphf_residual, "cphf_residual")
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        cphf_iter = _require_nonneg_int(self.cphf_iterations, "cphf_iterations")
        if not isinstance(self.cphf_converged, bool):
            msg = f"cphf_converged must be a bool, got {self.cphf_converged!r}"
            raise ValueError(msg)
        g_mm, f_mm = _freeze_mm_grad_pair(self.mm_gradient, self.mm_forces)

        object.__setattr__(self, "gradient", gradient)
        object.__setattr__(self, "forces", forces)
        object.__setattr__(self, "uhf_gradient", uhf_grad)
        object.__setattr__(self, "mp2_correlation_gradient", mp2_grad)
        object.__setattr__(self, "total_energy", e_tot)
        object.__setattr__(self, "uhf_energy", e_uhf)
        object.__setattr__(self, "correlation_energy", e_corr)
        object.__setattr__(self, "same_spin_energy", e_ss)
        object.__setattr__(self, "opposite_spin_energy", e_os)
        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "s_squared", s2)
        object.__setattr__(self, "cphf_iterations", cphf_iter)
        object.__setattr__(self, "cphf_residual", cphf_res)
        object.__setattr__(self, "mm_gradient", g_mm)
        object.__setattr__(self, "mm_forces", f_mm)

    def __eq__(self, other: object) -> bool:
        """Compare two `RIUMP2GradientResult` instances by exact value equality."""

        if not isinstance(other, RIUMP2GradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.uhf_energy == other.uhf_energy
            and self.correlation_energy == other.correlation_energy
            and self.same_spin_energy == other.same_spin_energy
            and self.opposite_spin_energy == other.opposite_spin_energy
            and self.n_frozen == other.n_frozen
            and self.s_squared == other.s_squared
            and self.cphf_converged == other.cphf_converged
            and self.cphf_iterations == other.cphf_iterations
            and self.cphf_residual == other.cphf_residual
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.uhf_gradient, other.uhf_gradient)
            and np.array_equal(self.mp2_correlation_gradient, other.mp2_correlation_gradient)
            and _optional_arrays_equal(self.mm_gradient, other.mm_gradient)
            and _optional_arrays_equal(self.mm_forces, other.mm_forces)
        )


@dataclass(frozen=True)
class _MetricFactor:
    """Factorization of two-center RI metric ``J`` matching `build_ri_b_tensor`."""

    mode: Literal["cholesky", "eigh"]
    n_aux: int
    n_eff: int
    chol: np.ndarray | None
    evals_keep: np.ndarray | None
    evecs_keep: np.ndarray | None
    evals_drop: np.ndarray | None
    evecs_drop: np.ndarray | None

    @property
    def has_dropped(self) -> bool:
        return self.evals_drop is not None and self.evals_drop.size > 0

    def apply_inv_sqrt(self, raw_2d: np.ndarray) -> np.ndarray:
        """Map raw ``(n_aux, m)`` integrals to RI factor ``B`` of shape ``(n_eff, m)``."""

        if self.mode == "cholesky":
            assert self.chol is not None
            return scipy.linalg.solve_triangular(
                self.chol,
                raw_2d,
                lower=True,
                check_finite=False,
            )
        assert self.evals_keep is not None and self.evecs_keep is not None
        inv_sqrt = 1.0 / np.sqrt(self.evals_keep)
        return (inv_sqrt[:, None] * self.evecs_keep.T) @ raw_2d

    def apply_inv_sqrt_t(self, b_2d: np.ndarray) -> np.ndarray:
        """Map ``B`` ``(n_eff, m)`` to inverse-metric coefficients ``J^+ raw`` ``(n_aux, m)``."""

        if self.mode == "cholesky":
            assert self.chol is not None
            return scipy.linalg.solve_triangular(
                self.chol,
                b_2d,
                lower=True,
                trans="T",
                check_finite=False,
            )
        assert self.evals_keep is not None and self.evecs_keep is not None
        inv_sqrt = 1.0 / np.sqrt(self.evals_keep)
        return self.evecs_keep @ (inv_sqrt[:, None] * b_2d)

    def dropped_2c_correction(
        self,
        v_raw: np.ndarray,
        w_raw: np.ndarray,
        *,
        coeff: float,
    ) -> np.ndarray:
        """Return exact projector-derivative correction to ``gamma_2c`` for dropped modes.

        For a bilinear energy contribution ``coeff * sum_r v_r^T J^+ w_r``,
        whose negative trace against ``dJ`` yields the metric derivative, this
        returns the symmetric correction matrix ``-coeff * (U_+ A U_0^T + U_0 A^T U_+^T)``.
        """

        if not self.has_dropped:
            return np.zeros((self.n_aux, self.n_aux), dtype=np.float64)
        assert (
            self.evals_keep is not None
            and self.evecs_keep is not None
            and self.evals_drop is not None
            and self.evecs_drop is not None
        )
        v2 = v_raw.reshape(self.n_aux, -1)
        w2 = w_raw.reshape(self.n_aux, -1)
        c_v = (self.evecs_keep.T @ v2) / self.evals_keep[:, None]
        q_w = self.evecs_drop.T @ w2
        if v_raw is w_raw:
            num = c_v @ q_w.T
        else:
            c_w = (self.evecs_keep.T @ w2) / self.evals_keep[:, None]
            q_v = self.evecs_drop.T @ v2
            num = 0.5 * (c_v @ q_w.T + c_w @ q_v.T)
        gap = self.evals_keep[:, None] - self.evals_drop[None, :]
        a_mat = np.where(gap > _EIGH_GAP_TOL, num / np.where(gap > _EIGH_GAP_TOL, gap, 1.0), 0.0)
        cross = self.evecs_keep @ a_mat @ self.evecs_drop.T
        return -coeff * (cross + cross.T)


def _factorize_metric_2c_eigh(j2c_sym: np.ndarray, *, lindep: float) -> _MetricFactor:
    """Factorize symmetric ``J_2c`` unconditionally via symmetric eigendecomposition."""

    n_aux = j2c_sym.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        evals, evecs = scipy.linalg.eigh(j2c_sym, check_finite=False)
    if not np.all(np.isfinite(evals)):
        msg = "metric_2c eigendecomposition produced non-finite eigenvalues"
        raise ValueError(msg)
    keep = evals > lindep
    if not np.any(keep):
        msg = f"all metric_2c eigenvalues fall at or below lindep={lindep:.3e}"
        raise ValueError(msg)
    return _MetricFactor(
        mode="eigh",
        n_aux=n_aux,
        n_eff=int(np.sum(keep)),
        chol=None,
        evals_keep=evals[keep],
        evecs_keep=evecs[:, keep],
        evals_drop=evals[~keep],
        evecs_drop=evecs[:, ~keep],
    )


def _factorize_metric_2c(metric_2c: np.ndarray, *, lindep: float) -> _MetricFactor:
    """Factorize symmetric ``J_2c`` matching the Cholesky / eigh policy of `build_ri_b_tensor`."""

    j2c = _as_real_f64_contiguous(metric_2c, "metric_2c")
    _check_matrix_finite_and_symmetric(j2c, "metric_2c")
    j2c_sym = _symmetrize_matrix(j2c)
    n_aux = j2c_sym.shape[0]

    with np.errstate(over="ignore", invalid="ignore"):
        anorm = float(np.max(np.sum(np.abs(j2c_sym), axis=0)))
    use_eigh = (
        not np.isfinite(anorm)
        or anorm <= 0.0
        or bool(np.any(np.diag(j2c_sym) <= 0.0))
    )
    if not use_eigh:
        try:
            chol = scipy.linalg.cholesky(j2c_sym, lower=True, check_finite=False)
        except scipy.linalg.LinAlgError:
            use_eigh = True
        else:
            rcond, info = scipy.linalg.lapack.dpocon(chol, anorm, uplo="L")
            diag_chol = np.diag(chol)
            if (
                info != 0
                or not np.isfinite(rcond)
                or rcond <= 1e-13
                or (
                    lindep > 0.0
                    and (
                        rcond * anorm <= 10.0 * lindep
                        or bool(np.any(diag_chol <= np.sqrt(lindep)))
                    )
                )
            ):
                use_eigh = True
            else:
                return _MetricFactor(
                    mode="cholesky",
                    n_aux=n_aux,
                    n_eff=n_aux,
                    chol=chol,
                    evals_keep=None,
                    evecs_keep=None,
                    evals_drop=None,
                    evecs_drop=None,
                )

    return _factorize_metric_2c_eigh(j2c_sym, lindep=lindep)


def _build_b_from_factor(
    j2c_sym: np.ndarray,
    factor: _MetricFactor,
    eri_3c: np.ndarray,
    *,
    lindep: float,
) -> tuple[_MetricFactor, np.ndarray]:
    """Build ``B`` from ``factor`` and fall back to ``eigh`` if Cholesky solve overflows."""

    n_aux, n_ao, _ = eri_3c.shape
    # The raw integrals are live. The solve and its contiguous copy overlap.
    blocks = 2 * min(n_aux, 64) * n_ao**2
    _admission.admit(additional_bytes=int(2 * eri_3c.nbytes + 8 * (blocks + 3 * n_aux**2)))
    eri_2d = eri_3c.reshape(n_aux, n_ao * n_ao)
    active_factor = factor
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        b_2d = active_factor.apply_inv_sqrt(eri_2d)
        if active_factor.mode == "cholesky" and not np.all(np.isfinite(b_2d)):
            active_factor = _factorize_metric_2c_eigh(j2c_sym, lindep=lindep)
            b_2d = active_factor.apply_inv_sqrt(eri_2d)
    b_tensor = np.ascontiguousarray(b_2d.reshape(-1, n_ao, n_ao), dtype=np.float64)
    if not np.all(np.isfinite(b_tensor)):
        msg = "RI metric factorization produced non-finite B tensor"
        raise ValueError(msg)
    for p0 in range(0, b_tensor.shape[0], 64):
        blk = b_tensor[p0 : p0 + 64]
        b_tensor[p0 : p0 + 64] = 0.5 * blk + 0.5 * blk.transpose(0, 2, 1)
    return active_factor, b_tensor


def _eri_3c_schwarz_active(
    orb_basis: BasisSet,
    aux_basis: BasisSet,
    *,
    schwarz_tol: float,
    eri_precision: EriPrecision,
    eri_backend: EriBackend,
    prebuilt: bool,
    recorded_schwarz_tol: float | None = None,
) -> bool:
    """Return whether three-center ERIs for ``(orb_basis, aux_basis)`` used Schwarz screening."""

    if prebuilt and recorded_schwarz_tol is not None:
        return float(recorded_schwarz_tol) > 0.0
    if schwarz_tol <= 0.0 or eri_precision != "fp32":
        return False
    if prebuilt:
        return True
    return eri_backend == "metal" and can_use_metal_eri_3c(
        orb_basis,
        aux_basis,
        require_default_gpu=False,
    )


def _resolve_scf_schwarz_state(
    orb_basis: BasisSet,
    scf_aux: BasisSet,
    *,
    schwarz_val: float,
    schwarz_explicit: bool,
    eri_precision: EriPrecision,
    eri_backend: EriBackend,
    integrals: RIIntegrals | None,
    scf_result: RHFResult | UHFResult | None,
) -> tuple[float, float | None, float | None]:
    """Return ``(applied_tol, expected_integrals_tol, expected_scf_tol)`` for SCF ERIs."""

    if integrals is not None:
        int_tol = getattr(integrals, "eri_schwarz_tol", None)
        if int_tol is not None:
            applied = float(int_tol)
            exp_int = (
                schwarz_val
                if (schwarz_explicit and (applied > 0.0 or integrals.eri_precision == "fp32"))
                else None
            )
            return applied, exp_int, applied
        applied = schwarz_val if integrals.eri_precision == "fp32" else 0.0
        return applied, None, None

    metal_screens = (
        eri_precision == "fp32"
        and eri_backend == "metal"
        and can_use_metal_eri_3c(orb_basis, scf_aux, require_default_gpu=False)
    )
    default_local_tol = schwarz_val if metal_screens else 0.0
    scf_tol = getattr(scf_result, "eri_schwarz_tol", None) if scf_result is not None else None
    if scf_tol is not None and scf_tol > 0.0:
        applied = float(scf_tol)
        exp_scf = schwarz_val if schwarz_explicit else applied
        return applied, None, exp_scf
    return default_local_tol, None, default_local_tol


def _resolve_mp2_schwarz_state(
    orb_basis: BasisSet,
    mp2_aux: BasisSet,
    *,
    split_aux: bool,
    schwarz_val: float,
    schwarz_explicit: bool,
    eri_precision: EriPrecision,
    eri_backend: EriBackend,
    integrals: RIIntegrals | None,
    scf_schwarz_tol: float,
) -> tuple[float, float | None]:
    """Return ``(applied_mp2_tol, expected_integrals_mp2_tol)`` for MP2 ERIs."""

    if integrals is not None and integrals.b_tensor_mp2 is not None:
        int_mp2_tol = getattr(integrals, "eri_schwarz_tol_mp2", None)
        if int_mp2_tol is not None:
            applied = float(int_mp2_tol)
            exp_mp2 = (
                schwarz_val
                if (schwarz_explicit and (applied > 0.0 or integrals.eri_precision == "fp32"))
                else None
            )
            return applied, exp_mp2
        applied = schwarz_val if integrals.eri_precision == "fp32" else 0.0
        return applied, None
    if not split_aux:
        return scf_schwarz_tol, None
    metal_screens = (
        eri_precision == "fp32"
        and eri_backend == "metal"
        and can_use_metal_eri_3c(orb_basis, mp2_aux, require_default_gpu=False)
    )
    return (schwarz_val if metal_screens else 0.0), None


def _contract_eri_3c_gradient_with_schwarz(
    basis: BasisSet,
    aux_basis: BasisSet,
    gamma_3c: np.ndarray,
    *,
    pair_screen_tol: float,
    schwarz_tol: float,
    apply_schwarz: bool,
    n_atoms: int,
    backend: GradBackend,
    in_place: bool = False,
) -> np.ndarray:
    """Contract 3c-ERI derivatives using the exact energy Schwarz screening mask."""

    g3 = (
        apply_eri_3c_schwarz_mask(
            gamma_3c,
            basis,
            aux_basis,
            schwarz_tol=schwarz_tol,
            in_place=in_place,
        )
        if (apply_schwarz and schwarz_tol > 0.0)
        else gamma_3c
    )
    return contract_eri_3c_gradient(
        basis,
        aux_basis,
        g3,
        pair_screen_tol=pair_screen_tol,
        n_atoms=n_atoms,
        backend=backend,
    )


def _verify_or_align_b_gauge(
    b_tensor: np.ndarray,
    orb_basis: BasisSet,
    aux_basis: BasisSet,
    j2c_sym: np.ndarray,
    factor: _MetricFactor,
    *,
    lindep: float,
    screen_tol: float,
    name: str,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    schwarz_tol: float = 0.0,
) -> _MetricFactor:
    """Verify caller-supplied ``B`` matches ``(orb_basis, aux_basis, factor)`` gauge."""

    if b_tensor.shape[0] != factor.n_eff:
        msg = (
            f"integrals.{name} auxiliary dimension ({b_tensor.shape[0]}) does not match "
            f"aux_basis effective dimension ({factor.n_eff})"
        )
        raise ValueError(msg)

    # Probe the first and last orbital shells (<= 2 shells) to verify exact auxiliary gauge.
    sh0 = orb_basis.shells[0]
    probe_shells = [sh0]
    idx_list = list(range(sh0.n_functions))
    if len(orb_basis.shells) > 1:
        sh_last = orb_basis.shells[-1]
        probe_shells.append(sh_last)
        idx_list.extend(range(orb_basis.n_ao - sh_last.n_functions, orb_basis.n_ao))
    probe_orb = BasisSet(
        name="gauge-probe",
        role="orbital",
        spherical=orb_basis.spherical,
        shells=tuple(probe_shells),
        n_ao=len(idx_list),
        max_l=max(sh.angular_momentum for sh in probe_shells),
    )
    e3_probe = compute_eri_3c(
        probe_orb,
        aux_basis,
        pair_screen_tol=screen_tol,
        precision="fp64",
        backend="cpu",
    )
    if schwarz_tol > 0.0:
        apply_eri_3c_schwarz_mask(
            e3_probe,
            probe_orb,
            aux_basis,
            schwarz_tol=schwarz_tol,
            in_place=True,
        )
    e3_probe_2d = e3_probe.reshape(aux_basis.n_ao, -1)
    idx_arr = np.asarray(idx_list, dtype=np.intp)
    b_in_probe = b_tensor[:, idx_arr][:, :, idx_arr].reshape(b_tensor.shape[0], -1)
    scale = max(1.0, float(np.max(np.abs(b_in_probe))))
    probe_scale = max(1.0, float(np.max(np.abs(e3_probe_2d))))

    def _matches_factor(cand: _MetricFactor) -> bool:
        if eri_precision == "fp32":
            # Compare in unamplified ERI space (J^{+1/2} B vs E3) so FP32 noise is
            # checked tightly without 1/sqrt(lambda_min) amplification.
            tol_eri = 1e-4 * probe_scale
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                if cand.mode == "cholesky":
                    assert cand.chol is not None
                    e3_rec = cand.chol @ b_in_probe
                    e3_target = e3_probe_2d
                else:
                    assert cand.evals_keep is not None and cand.evecs_keep is not None
                    e3_rec = cand.evecs_keep @ (
                        np.sqrt(cand.evals_keep)[:, None] * b_in_probe
                    )
                    e3_target = cand.evecs_keep @ (cand.evecs_keep.T @ e3_probe_2d)
            return bool(
                np.all(np.isfinite(e3_rec))
                and float(np.max(np.abs(e3_rec - e3_target))) <= tol_eri
            )
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            b_exp = cand.apply_inv_sqrt(e3_probe_2d)
        return bool(
            np.all(np.isfinite(b_exp))
            and float(np.max(np.abs(b_exp - b_in_probe))) <= 1e-7 * scale
        )

    if _matches_factor(factor):
        return factor

    if factor.mode == "cholesky":
        factor_eigh = _factorize_metric_2c_eigh(j2c_sym, lindep=lindep)
        if factor_eigh.n_eff == b_tensor.shape[0] and _matches_factor(factor_eigh):
            return factor_eigh

    msg = (
        f"integrals.{name} does not match the auxiliary basis, geometry, lindep, or "
        "Cholesky/eigh metric gauge expected by the analytical gradient solver"
    )
    raise ValueError(msg)


@dataclass(frozen=True)
class _DroppedAOSubspace:
    """Overlap eigenspace split for canonical-orthogonalization Pulay terms when ``n_mo < n_ao``."""

    u_drop: np.ndarray
    u_keep: np.ndarray
    safe_inv_gap: np.ndarray

    def rhf_delta_w(self, fock: np.ndarray, d_hf: np.ndarray) -> np.ndarray:
        proj = (self.u_drop.T @ (fock @ d_hf) @ self.u_keep) * self.safe_inv_gap
        cross = self.u_drop @ proj @ self.u_keep.T
        return -(cross + cross.T)

    def uhf_delta_w(
        self,
        fock_a: np.ndarray,
        d_a: np.ndarray,
        fock_b: np.ndarray,
        d_b: np.ndarray,
    ) -> np.ndarray:
        fd = fock_a @ d_a + fock_b @ d_b
        proj = (self.u_drop.T @ fd @ self.u_keep) * self.safe_inv_gap
        cross = self.u_drop @ proj @ self.u_keep.T
        return -(cross + cross.T)

    def mp2_delta_w(
        self,
        fock: np.ndarray,
        p_rel_ao: np.ndarray,
        g_p_rel_ao: np.ndarray,
        d_hf: np.ndarray,
        x_ao_act: np.ndarray,
        c_act: np.ndarray,
        y_ao_vir: np.ndarray,
        c_vir: np.ndarray,
    ) -> np.ndarray:
        m_mp2 = (
            2.0 * (fock @ p_rel_ao)
            + 2.0 * (g_p_rel_ao @ d_hf)
            + (x_ao_act @ c_act.T)
            + (y_ao_vir @ c_vir.T)
        )
        proj = (self.u_drop.T @ m_mp2 @ self.u_keep) * (0.5 * self.safe_inv_gap)
        cross = self.u_drop @ proj @ self.u_keep.T
        return -(cross + cross.T)

    def ump2_delta_w(
        self,
        fock_a: np.ndarray,
        fock_b: np.ndarray,
        p_rel_a_ao: np.ndarray,
        p_rel_b_ao: np.ndarray,
        g_p_rel_a_ao: np.ndarray,
        g_p_rel_b_ao: np.ndarray,
        d_a: np.ndarray,
        d_b: np.ndarray,
        x_ao_act_a: np.ndarray,
        c_act_a: np.ndarray,
        y_ao_vir_a: np.ndarray,
        c_vir_a: np.ndarray,
        x_ao_act_b: np.ndarray,
        c_act_b: np.ndarray,
        y_ao_vir_b: np.ndarray,
        c_vir_b: np.ndarray,
    ) -> np.ndarray:
        m_ump2 = (
            2.0 * (fock_a @ p_rel_a_ao + fock_b @ p_rel_b_ao)
            + 2.0 * (g_p_rel_a_ao @ d_a + g_p_rel_b_ao @ d_b)
            + (x_ao_act_a @ c_act_a.T)
            + (y_ao_vir_a @ c_vir_a.T)
            + (x_ao_act_b @ c_act_b.T)
            + (y_ao_vir_b @ c_vir_b.T)
        )
        proj = (self.u_drop.T @ m_ump2 @ self.u_keep) * (0.5 * self.safe_inv_gap)
        cross = self.u_drop @ proj @ self.u_keep.T
        return -(cross + cross.T)


def _build_dropped_ao_subspace(
    overlap: np.ndarray,
    c_mo: np.ndarray,
    c_mo_extra: np.ndarray | None = None,
) -> _DroppedAOSubspace | None:
    """Return dropped-AO overlap subspace when ``n_mo < n_ao``, or ``None`` if full rank."""

    n_ao, n_mo = c_mo.shape
    if n_mo >= n_ao:
        return None
    s_sym = _symmetrize_matrix(overlap)
    s_evals, s_evecs = scipy.linalg.eigh(s_sym, check_finite=False)
    n_drop = n_ao - n_mo
    s_drop = s_evals[:n_drop]
    u_drop = s_evecs[:, :n_drop]
    s_keep = s_evals[n_drop:]
    u_keep = s_evecs[:, n_drop:]
    proj_err = float(np.max(np.abs(u_drop.T @ c_mo)))
    if c_mo_extra is not None:
        proj_err = max(proj_err, float(np.max(np.abs(u_drop.T @ c_mo_extra))))
    if not np.isfinite(proj_err) or proj_err > 1e-7:
        msg = (
            "SCF mo_coefficients do not lie in the canonical orthogonalized "
            f"subspace of overlap (max |U_drop^T C| = {proj_err:.3e})"
        )
        raise ValueError(msg)
    gap = s_keep[None, :] - s_drop[:, None]
    safe_inv_gap = np.where(
        gap > _EIGH_GAP_TOL,
        1.0 / np.where(gap > _EIGH_GAP_TOL, gap, 1.0),
        0.0,
    )
    return _DroppedAOSubspace(u_drop=u_drop, u_keep=u_keep, safe_inv_gap=safe_inv_gap)


def _resolve_bases_for_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None,
    aux_basis_mp2: str | BasisSet | None,
    spherical: bool | None,
    allow_open_shell: bool = False,
) -> tuple[BasisSet, BasisSet, BasisSet | None]:
    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if not allow_open_shell and (system.spin != 0 or system.n_electrons % 2 != 0):
        msg = (
            "closed-shell analytical gradients require spin == 0 and an even electron count, "
            f"got spin={system.spin}, n_electrons={system.n_electrons}"
        )
        raise ValueError(msg)
    if spherical is not None and not isinstance(spherical, bool):
        msg = f"spherical must be a bool or None, got {spherical!r}"
        raise ValueError(msg)

    if isinstance(basis, str):
        orb_basis = load_basis(system, basis, spherical=spherical)
    elif isinstance(basis, BasisSet):
        if spherical is not None and basis.spherical != spherical:
            msg = (
                f"spherical={spherical} conflicts with pre-built basis.spherical="
                f"{basis.spherical}"
            )
            raise ValueError(msg)
        _validate_basis_matches_system(system, basis, "basis")
        orb_basis = basis
    else:
        msg = f"basis must be a basis name string or BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)

    if aux_basis is None:
        try:
            aux_name = default_aux_basis(orb_basis.name, role="jkfit")
        except ValueError as exc:
            msg = (
                f"cannot determine default auxiliary basis for {orb_basis.name!r}, "
                "pass aux_basis explicitly"
            )
            raise ValueError(msg) from exc
        scf_aux = load_basis(system, aux_name)
    elif isinstance(aux_basis, str):
        scf_aux = load_basis(system, aux_basis)
    elif isinstance(aux_basis, BasisSet):
        _validate_basis_matches_system(system, aux_basis, "aux_basis")
        scf_aux = aux_basis
    else:
        msg = (
            "aux_basis must be a basis name string, BasisSet, or None, "
            f"got {type(aux_basis).__name__}"
        )
        raise ValueError(msg)

    mp2_aux: BasisSet | None
    if aux_basis_mp2 is None:
        mp2_aux = None
    elif isinstance(aux_basis_mp2, str):
        mp2_aux = load_basis(system, aux_basis_mp2)
    elif isinstance(aux_basis_mp2, BasisSet):
        _validate_basis_matches_system(system, aux_basis_mp2, "aux_basis_mp2")
        mp2_aux = aux_basis_mp2
    else:
        msg = (
            "aux_basis_mp2 must be a basis name string, BasisSet, or None, "
            f"got {type(aux_basis_mp2).__name__}"
        )
        raise ValueError(msg)

    return orb_basis, scf_aux, mp2_aux


def _make_local_ri_integrals(
    system: MolecularSystem,
    orb_basis: BasisSet,
    scf_aux: BasisSet,
    *,
    overlap: np.ndarray,
    kinetic: np.ndarray,
    nuclear: np.ndarray,
    b_scf: np.ndarray,
    nuclear_repulsion_energy: float,
    point_charges: PointChargeField | None,
    eri_precision: EriPrecision,
    eri_schwarz_tol: float | None = None,
    eri_schwarz_tol_mp2: float | None = None,
) -> RIIntegrals:
    """Build a read-only local `RIIntegrals` with full canonical identity metadata."""

    ovlp, kin, nuc, e_nuc, n_elec = _validate_one_electron_and_scalars(
        overlap,
        kinetic,
        nuclear,
        nuclear_repulsion_energy,
        system.n_electrons,
    )
    if (
        isinstance(b_scf, np.ndarray)
        and b_scf.dtype == np.float64
        and b_scf.flags.c_contiguous
    ):
        b_ro = b_scf.view()
    else:
        b_ro = np.ascontiguousarray(b_scf, dtype=np.float64)
    b_ro.setflags(write=False)
    ints_local = object.__new__(RIIntegrals)
    object.__setattr__(ints_local, "overlap", ovlp)
    object.__setattr__(ints_local, "kinetic", kin)
    object.__setattr__(ints_local, "nuclear", nuc)
    object.__setattr__(ints_local, "b_tensor", b_ro)
    object.__setattr__(ints_local, "nuclear_repulsion_energy", e_nuc)
    object.__setattr__(ints_local, "n_electrons", n_elec)
    object.__setattr__(ints_local, "b_tensor_mp2", None)
    object.__setattr__(ints_local, "point_charges", point_charges)
    object.__setattr__(ints_local, "eri_precision", eri_precision)
    object.__setattr__(
        ints_local, "geometry_fingerprint", compute_geometry_fingerprint(system)
    )
    object.__setattr__(
        ints_local, "basis_fingerprint", compute_basis_fingerprint(orb_basis)
    )
    object.__setattr__(
        ints_local, "aux_basis_fingerprint", compute_basis_fingerprint(scf_aux)
    )
    object.__setattr__(ints_local, "aux_basis_mp2_fingerprint", None)
    object.__setattr__(
        ints_local,
        "geometry_basis_fingerprint",
        compute_geometry_basis_fingerprint(system, orb_basis),
    )
    object.__setattr__(
        ints_local,
        "electronic_embedding_fingerprint",
        compute_electronic_embedding_fingerprint(point_charges),
    )
    object.__setattr__(
        ints_local,
        "core_hamiltonian_fingerprint",
        compute_core_hamiltonian_fingerprint(ovlp, kin, nuc),
    )
    object.__setattr__(ints_local, "eri_schwarz_tol", eri_schwarz_tol)
    object.__setattr__(ints_local, "eri_schwarz_tol_mp2", eri_schwarz_tol_mp2)
    return ints_local


def _core_hamiltonian(
    system: MolecularSystem,
    orb_basis: BasisSet,
    integrals: RIIntegrals | None,
    pc_field: PointChargeField | None,
    backend: GradBackend,
) -> np.ndarray:
    """Return the core Hamiltonian from ``integrals``, or build it when they are omitted."""

    if integrals is not None:
        return integrals.kinetic + integrals.nuclear
    h_core = compute_kinetic_matrix(orb_basis) + compute_nuclear_matrix(
        system.atomic_numbers, system.positions_bohr, orb_basis
    )
    if pc_field is not None and pc_field.n_charges > 0:
        h_core = h_core + compute_point_charge_attraction(pc_field, orb_basis, backend=backend)
    return h_core


def _rebuild_hf_focks(
    h_core: np.ndarray,
    b_scf: np.ndarray,
    total_density: np.ndarray,
    *occupied: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Build the target HF operator once in float64 using the gradient's RI factors."""

    b_flat = b_scf.reshape(b_scf.shape[0], -1)
    h_j = h_core + ((b_flat @ total_density.ravel()) @ b_flat).reshape(total_density.shape)
    return tuple(_symmetrize_matrix(h_j - _build_spin_exchange_from_mo(b_scf, c)) for c in occupied)


def _validate_rhf_result_for_gradient(
    rhf_result: RHFResult,
    system: MolecularSystem,
    orb_basis: BasisSet,
    overlap_ref: np.ndarray,
    *,
    expected_e_nuc: float,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    integrals: RIIntegrals | None = None,
    expected_schwarz_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(rhf_result, RHFResult):
        msg = f"rhf_result must be an RHFResult, got {type(rhf_result).__name__}"
        raise ValueError(msg)
    if not isinstance(rhf_result.converged, bool) or not rhf_result.converged:
        msg = "analytical gradient requires a converged RHFResult"
        raise ValueError(msg)
    n_ao = orb_basis.n_ao
    n_occ = _require_nonneg_int(rhf_result.n_occ, "rhf_result.n_occ")
    n_mo = _require_nonneg_int(rhf_result.n_mo, "rhf_result.n_mo")
    if n_occ < 1 or n_occ > n_mo or n_mo > n_ao:
        msg = (
            f"invalid orbital counts in rhf_result: n_occ={n_occ}, n_mo={n_mo}, n_ao={n_ao}"
        )
        raise ValueError(msg)
    if 2 * n_occ != system.n_electrons:
        msg = (
            f"2 * rhf_result.n_occ ({2 * n_occ}) does not match "
            f"system.n_electrons ({system.n_electrons})"
        )
        raise ValueError(msg)

    _require_finite_real_scalar(rhf_result.total_energy, "rhf_result.total_energy")
    e_nuc_rhf = _require_finite_real_scalar(
        rhf_result.nuclear_repulsion_energy,
        "rhf_result.nuclear_repulsion_energy",
    )
    if abs(e_nuc_rhf - expected_e_nuc) > 1e-10:
        msg = (
            f"rhf_result.nuclear_repulsion_energy ({e_nuc_rhf:.12f}) does not match "
            f"expected nuclear repulsion energy ({expected_e_nuc:.12f})"
        )
        raise ValueError(msg)

    mo_coeff = _as_real_f64_contiguous(rhf_result.mo_coefficients, "rhf_result.mo_coefficients")
    eps_mo = _as_real_f64_contiguous(rhf_result.orbital_energies, "rhf_result.orbital_energies")
    ovlp_rhf = _as_real_f64_contiguous(rhf_result.overlap_matrix, "rhf_result.overlap_matrix")
    fock_rhf = _as_real_f64_contiguous(rhf_result.fock_matrix, "rhf_result.fock_matrix")

    if mo_coeff.shape != (n_ao, n_mo):
        msg = (
            f"rhf_result.mo_coefficients shape {mo_coeff.shape} "
            f"does not match (n_ao={n_ao}, n_mo={n_mo})"
        )
        raise ValueError(msg)
    if eps_mo.shape != (n_mo,):
        msg = (
            f"rhf_result.orbital_energies shape {eps_mo.shape} "
            f"does not match (n_mo={n_mo},)"
        )
        raise ValueError(msg)
    if ovlp_rhf.shape != (n_ao, n_ao) or fock_rhf.shape != (n_ao, n_ao):
        msg = (
            f"rhf_result overlap_matrix and fock_matrix must have shape {(n_ao, n_ao)}"
        )
        raise ValueError(msg)
    if not (np.all(np.isfinite(mo_coeff)) and np.all(np.isfinite(eps_mo))):
        msg = "rhf_result contains non-finite orbital values"
        raise ValueError(msg)
    _check_matrix_finite_and_symmetric(ovlp_rhf, "rhf_result.overlap_matrix")
    _check_matrix_finite_and_symmetric(fock_rhf, "rhf_result.fock_matrix")

    s_diff = float(np.max(np.abs(ovlp_rhf - overlap_ref)))
    if not np.isfinite(s_diff) or s_diff > 1e-10:
        msg = (
            f"rhf_result.overlap_matrix disagrees with system/basis overlap by {s_diff:.3e}"
        )
        raise ValueError(msg)
    ortho_err = float(np.max(np.abs(mo_coeff.T @ overlap_ref @ mo_coeff - np.eye(n_mo))))
    if not np.isfinite(ortho_err) or ortho_err > 1e-6:
        msg = f"rhf_result.mo_coefficients are not S-orthonormal (max error {ortho_err:.3e})"
        raise ValueError(msg)
    validate_rhf_identity(
        rhf_result,
        system=system,
        basis=orb_basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        check_embedding=True,
        integrals=integrals,
        check_aux_basis=aux_basis is not None,
        expected_schwarz_tol=expected_schwarz_tol,
    )
    return mo_coeff, eps_mo, _symmetrize_matrix(fock_rhf)


def _validate_uhf_result_for_gradient(
    uhf_result: UHFResult,
    system: MolecularSystem,
    orb_basis: BasisSet,
    overlap_ref: np.ndarray,
    *,
    expected_e_nuc: float,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    integrals: RIIntegrals | None = None,
    expected_schwarz_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(uhf_result, UHFResult):
        msg = f"uhf_result must be a UHFResult, got {type(uhf_result).__name__}"
        raise ValueError(msg)
    if not isinstance(uhf_result.converged, bool) or not uhf_result.converged:
        msg = "analytical gradient requires a converged UHFResult"
        raise ValueError(msg)
    n_ao = orb_basis.n_ao
    n_alpha = _require_nonneg_int(uhf_result.n_alpha, "uhf_result.n_alpha")
    n_beta = _require_nonneg_int(uhf_result.n_beta, "uhf_result.n_beta")
    n_mo = _require_nonneg_int(uhf_result.n_mo, "uhf_result.n_mo")
    if n_alpha < 1 or n_alpha > n_mo or n_beta > n_alpha or n_mo > n_ao:
        msg = (
            f"invalid orbital counts in uhf_result: n_alpha={n_alpha}, "
            f"n_beta={n_beta}, n_mo={n_mo}, n_ao={n_ao}"
        )
        raise ValueError(msg)
    if n_alpha + n_beta != system.n_electrons:
        msg = (
            f"uhf_result electron count ({n_alpha + n_beta}) does not match "
            f"system.n_electrons ({system.n_electrons})"
        )
        raise ValueError(msg)
    if uhf_result.spin != system.spin or n_alpha - n_beta != system.spin:
        msg = f"uhf_result.spin ({uhf_result.spin}) does not match system.spin ({system.spin})"
        raise ValueError(msg)

    _require_finite_real_scalar(uhf_result.total_energy, "uhf_result.total_energy")
    e_nuc_uhf = _require_finite_real_scalar(
        uhf_result.nuclear_repulsion_energy,
        "uhf_result.nuclear_repulsion_energy",
    )
    if abs(e_nuc_uhf - expected_e_nuc) > 1e-10:
        msg = (
            f"uhf_result.nuclear_repulsion_energy ({e_nuc_uhf:.12f}) does not match "
            f"expected nuclear repulsion energy ({expected_e_nuc:.12f})"
        )
        raise ValueError(msg)

    c_a = _as_real_f64_contiguous(uhf_result.mo_coefficients_alpha, "mo_coefficients_alpha")
    c_b = _as_real_f64_contiguous(uhf_result.mo_coefficients_beta, "mo_coefficients_beta")
    eps_a = _as_real_f64_contiguous(uhf_result.mo_energies_alpha, "mo_energies_alpha")
    eps_b = _as_real_f64_contiguous(uhf_result.mo_energies_beta, "mo_energies_beta")
    ovlp_uhf = _as_real_f64_contiguous(uhf_result.overlap_matrix, "uhf_result.overlap_matrix")
    fock_a = _as_real_f64_contiguous(uhf_result.fock_matrix_alpha, "uhf_result.fock_matrix_alpha")
    fock_b = _as_real_f64_contiguous(uhf_result.fock_matrix_beta, "uhf_result.fock_matrix_beta")

    if c_a.shape != (n_ao, n_mo) or c_b.shape != (n_ao, n_mo):
        msg = f"uhf_result MO coefficient matrices must have shape {(n_ao, n_mo)}"
        raise ValueError(msg)
    if eps_a.shape != (n_mo,) or eps_b.shape != (n_mo,):
        msg = f"uhf_result MO energy arrays must have shape {(n_mo,)}"
        raise ValueError(msg)
    if (
        ovlp_uhf.shape != (n_ao, n_ao)
        or fock_a.shape != (n_ao, n_ao)
        or fock_b.shape != (n_ao, n_ao)
    ):
        msg = f"uhf_result overlap and Fock matrices must have shape {(n_ao, n_ao)}"
        raise ValueError(msg)
    if not (
        np.all(np.isfinite(c_a))
        and np.all(np.isfinite(c_b))
        and np.all(np.isfinite(eps_a))
        and np.all(np.isfinite(eps_b))
    ):
        msg = "uhf_result contains non-finite orbital values"
        raise ValueError(msg)
    _check_matrix_finite_and_symmetric(ovlp_uhf, "uhf_result.overlap_matrix")
    _check_matrix_finite_and_symmetric(fock_a, "uhf_result.fock_matrix_alpha")
    _check_matrix_finite_and_symmetric(fock_b, "uhf_result.fock_matrix_beta")

    s_diff = float(np.max(np.abs(ovlp_uhf - overlap_ref)))
    if not np.isfinite(s_diff) or s_diff > 1e-10:
        msg = f"uhf_result.overlap_matrix disagrees with system/basis overlap by {s_diff:.3e}"
        raise ValueError(msg)
    eye_mo = np.eye(n_mo, dtype=np.float64)
    for c_mat, label in ((c_a, "mo_coefficients_alpha"), (c_b, "mo_coefficients_beta")):
        ortho_err = float(np.max(np.abs(c_mat.T @ overlap_ref @ c_mat - eye_mo)))
        if not np.isfinite(ortho_err) or ortho_err > 1e-6:
            msg = f"uhf_result.{label} are not S-orthonormal (max error {ortho_err:.3e})"
            raise ValueError(msg)
    validate_uhf_identity(
        uhf_result,
        system=system,
        basis=orb_basis,
        aux_basis=aux_basis,
        point_charges=point_charges,
        check_embedding=True,
        integrals=integrals,
        check_aux_basis=aux_basis is not None,
        expected_schwarz_tol=expected_schwarz_tol,
    )
    return c_a, c_b, eps_a, eps_b, _symmetrize_matrix(fock_a), _symmetrize_matrix(fock_b)


def _semicanonicalize_block(
    c_blk: np.ndarray,
    fock_ao: np.ndarray,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure a single orbital subspace block diagonalizes ``fock_ao``."""

    n_blk = c_blk.shape[1]
    if n_blk == 0:
        return c_blk, np.empty((0,), dtype=np.float64)
    f_blk = np.ascontiguousarray(c_blk.T @ fock_ao @ c_blk, dtype=np.float64)
    f_blk = 0.5 * f_blk + 0.5 * f_blk.T
    if not np.all(np.isfinite(f_blk)):
        msg = f"{label} MO Fock block contains non-finite values"
        raise ValueError(msg)
    off = float(np.max(np.abs(f_blk - np.diag(np.diag(f_blk)))))
    if off <= _SEMICANON_OFFDIAG_TOL:
        return np.ascontiguousarray(c_blk, dtype=np.float64), np.ascontiguousarray(
            np.diag(f_blk), dtype=np.float64
        )
    eps, u_mat = scipy.linalg.eigh(f_blk, check_finite=False)
    if not np.all(np.isfinite(eps)):
        msg = f"{label} semicanonical orbital energies must be finite"
        raise ValueError(msg)
    return np.ascontiguousarray(c_blk @ u_mat, dtype=np.float64), np.ascontiguousarray(
        eps, dtype=np.float64
    )


def _cphf_exchange_words(n_aux: int, n_ao: int) -> int:
    """Return the number of FP64 values reserved for one whole-row density slab."""
    rows = max(1, min(n_aux, _RHF_HOST_BUFFER_CAP_BYTES // (8 * n_ao**2)))
    return rows * n_ao**2


def _cphf_exchange_half(
    b_tensor: np.ndarray, response: np.ndarray, occupied: np.ndarray
) -> np.ndarray:
    """Contract half the exchange of M = U Cᵀ + C Uᵀ for a search direction.

    For each auxiliary row, Bᵀ M B = (Uᵀ B)ᵀ(Cᵀ B) plus its transpose.
    Two occupied-by-AO panels together fit the dense exchange scratch limit.
    """
    n_aux, n_ao, _ = b_tensor.shape
    # The forecast rounds down to *whole dense rows* before budgeting either
    # contraction. Do not spend the unused fraction of the nominal cap.
    width = _cphf_exchange_words(n_aux, n_ao) // (2 * n_ao * occupied.shape[1])
    exchange = np.zeros((n_ao, n_ao), dtype=np.float64)
    for start in range(0, n_aux, width):
        slab = b_tensor[start : start + width]
        left = (response.T @ slab).reshape(-1, n_ao)
        right = (occupied.T @ slab).reshape(-1, n_ao)
        exchange += left.T @ right
        del left, right
    return 0.5 * exchange + 0.5 * exchange.T


def _ri_jk_response(
    b_tensor: np.ndarray,
    matrix_ao: np.ndarray,
    *,
    backend: GradBackend = "cpu",
    metal_op: ClosedShellCPHFMetalOperator | None = None,
    exchange_factors: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute G(M) in AO space, optionally using the known CPU search factors of M."""

    backend_req = validate_grad_backend(backend)
    if metal_op is not None:
        return metal_op.response(matrix_ao)
    n_aux, n_ao, _ = b_tensor.shape
    resolved = resolve_grad_backend(backend_req, n_ao=n_ao, n_aux=n_aux)
    if resolved == "metal":
        return ri_jk_response_metal(b_tensor, matrix_ao)

    m_sym = np.ascontiguousarray(0.5 * matrix_ao + 0.5 * matrix_ao.T, dtype=np.float64)
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    v_aux = b_flat @ m_sym.ravel()
    j_ao = (v_aux @ b_flat).reshape(n_ao, n_ao)
    j_ao = 0.5 * j_ao + 0.5 * j_ao.T
    k_half = (
        _build_exchange_half_from_density(b_tensor, m_sym)
        if exchange_factors is None
        else _cphf_exchange_half(b_tensor, *exchange_factors)
    )
    g_ao = j_ao - k_half
    return 0.5 * g_ao + 0.5 * g_ao.T


def _open_spin_response_executor(b_scf: np.ndarray) -> RICPUResponseExecutor:
    """Open the float64 CPU executor for the spin pairs of open-shell CPHF."""

    budget = cpu_response_budget(b_scf.shape[1], _GRAD_HOST_BUFFER_CAP_BYTES, spin_pair=True)
    return RICPUResponseExecutor(b_scf, workspace_budget_bytes=budget, spin_pair=True)


def _ri_uhf_jk_response(
    b_tensor: np.ndarray,
    matrix_a: np.ndarray,
    matrix_b: np.ndarray,
    *,
    backend: GradBackend = "cpu",
    metal_op: OpenShellCPHFMetalOperator | None = None,
    cpu_op: RICPUResponseExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spin-separated ``(J(M_a + M_b) - K(M_a), J(M_a + M_b) - K(M_b))``.

    Pass an open ``cpu_op`` of ``b_tensor`` to reuse its workspace over several calls.
    """

    backend_req = validate_grad_backend(backend)
    if metal_op is not None:
        return metal_op.response(matrix_a, matrix_b)
    if cpu_op is not None:
        return cpu_op.apply_spin_pair(matrix_a, matrix_b)
    n_aux, n_ao, _ = b_tensor.shape
    resolved = resolve_grad_backend(backend_req, n_ao=n_ao, n_aux=n_aux)
    if resolved == "metal":
        return ri_uhf_jk_response_metal(b_tensor, matrix_a, matrix_b)
    with _open_spin_response_executor(b_tensor) as local_op:
        return local_op.apply_spin_pair(matrix_a, matrix_b)


class _CPHFCurvatureError(ValueError):
    """Report nonpositive or nonfinite curvature in the closed-shell CPU response solve."""


def _solve_cphf_zvector(
    b_scf: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    eps_occ: np.ndarray,
    eps_vir: np.ndarray,
    lagrangian_vo: np.ndarray,
    *,
    tol: float,
    max_iter: int,
    backend: GradBackend = "cpu",
    metal_op: ClosedShellCPHFMetalOperator | None = None,
    start: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, bool, int, float]:
    """Solve ``H_CPHF Z = -L`` via Jacobi-preconditioned conjugate gradient.

    ``start`` holds a finite iterate and its true float64 residual. The solve then opens
    with a fresh search direction instead of the Jacobi guess.
    """

    backend_req = validate_grad_backend(backend)
    resolved = (
        "metal"
        if metal_op is not None
        else resolve_grad_backend(backend_req, n_ao=b_scf.shape[1], n_aux=b_scf.shape[0])
    )
    eps_diff = eps_vir[:, None] - eps_occ[None, :]
    if float(np.min(eps_diff)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "CPHF Z-vector requires strictly positive virtual-occupied orbital energy gaps"
        raise ValueError(msg)
    rhs = -np.ascontiguousarray(lagrangian_vo, dtype=np.float64)
    rhs_norm = float(np.max(np.abs(rhs)))
    cert_tol = tol * max(1.0, rhs_norm) if resolved == "metal" else tol
    # Use the relaxed FP32 floor only for inner Metal candidate generation, never certification.
    inner_tol = max(cert_tol, 1e-5 * rhs_norm) if resolved == "metal" else cert_tol
    if rhs_norm <= cert_tol:
        return np.zeros_like(rhs), True, 0, rhs_norm

    inv_diag = 1.0 / eps_diff

    # Keep the full-density operator for every true residual, including
    # certification of a Metal candidate. Only CG directions are factored.
    use_factors = (
        0 < 2 * c_occ.shape[1] <= c_occ.shape[0]
        and b_scf.dtype == c_occ.dtype == c_vir.dtype == np.float64
    )

    def matvec_cpu(z_mat: np.ndarray, *, search: bool = False) -> np.ndarray:
        response = c_vir @ z_mat
        half_m = response @ c_occ.T
        m_ao = half_m + half_m.T
        factors = (response, c_occ) if search and use_factors else None
        g_ao = _ri_jk_response(b_scf, m_ao, backend="cpu", exchange_factors=factors)
        return eps_diff * z_mat + 2.0 * (c_vir.T @ g_ao @ c_occ)

    def _certify_metal_solution(
        x_cand: np.ndarray,
        iters_used: int,
        *,
        refine: bool = True,
    ) -> tuple[np.ndarray, bool, int, float]:
        solve_cpu = partial(
            _solve_cphf_zvector,
            b_scf,
            c_occ,
            c_vir,
            eps_occ,
            eps_vir,
            lagrangian_vo,
            tol=cert_tol,
            max_iter=max_iter,
            backend="cpu",
        )
        if np.all(np.isfinite(x_cand)):
            r_cpu = rhs - matvec_cpu(x_cand)
            res_cpu = float(np.max(np.abs(r_cpu)))
            if np.isfinite(res_cpu) and res_cpu <= cert_tol:
                return x_cand, True, iters_used, res_cpu
            if refine and res_cpu <= _CPHF_REFINE_RESIDUAL * rhs_norm:
                # A float32 candidate rarely certifies, but it is a good float64 start.
                # Bad curvature or no convergence falls through to the cold solve.
                with suppress(_CPHFCurvatureError):
                    refined = solve_cpu(start=(x_cand, r_cpu))
                    if refined[1]:
                        return refined
        return solve_cpu()

    with ExitStack() as stack:
        active_op = metal_op
        if active_op is None and resolved == "metal":
            active_op = stack.enter_context(ClosedShellCPHFMetalOperator(b_scf))

        def matvec(z_mat: np.ndarray) -> np.ndarray:
            if active_op is None:
                return matvec_cpu(z_mat)
            half_m = c_vir @ z_mat @ c_occ.T
            m_ao = half_m + half_m.T
            g_ao = active_op.response(m_ao)
            return eps_diff * z_mat + 2.0 * (c_vir.T @ g_ao @ c_occ)

        def _solve_gmres_fallback(x_init: np.ndarray) -> tuple[np.ndarray, bool, int, float]:
            n_v, n_o = rhs.shape
            n_total = n_v * n_o
            rhs_vec = rhs.ravel()
            inv_vec = inv_diag.ravel()
            gmres_iters = [0]
            # Nonpositive curvature brought us here, so only a cold solve may replace this one.
            solve_after_gmres = partial(_certify_metal_solution, refine=False)

            def mv_flat(vec: np.ndarray) -> np.ndarray:
                gmres_iters[0] += 1
                return matvec(vec.reshape(n_v, n_o)).ravel()

            lin_op = scipy.sparse.linalg.LinearOperator(
                (n_total, n_total),
                matvec=mv_flat,
                dtype=np.float64,
            )
            precond = scipy.sparse.linalg.LinearOperator(
                (n_total, n_total),
                matvec=lambda v: inv_vec * v,
                dtype=np.float64,
            )
            rhs_l2 = float(np.linalg.norm(rhs_vec))
            rtol_gmres = max(5e-6, inner_tol / max(1.0, rhs_l2))
            x0 = x_init.ravel() if np.all(np.isfinite(x_init)) else None
            sol, _ = scipy.sparse.linalg.gmres(
                lin_op,
                rhs_vec,
                x0=x0,
                M=precond,
                rtol=rtol_gmres,
                atol=inner_tol * 0.5,
                maxiter=max_iter,
            )
            if not np.all(np.isfinite(sol)):
                if resolved == "metal":
                    return solve_after_gmres(sol.reshape(n_v, n_o), gmres_iters[0])
                msg = "CPHF linear solver diverged to non-finite values"
                raise ValueError(msg)
            x_sol = sol.reshape(n_v, n_o)
            if resolved == "metal":
                return solve_after_gmres(x_sol, gmres_iters[0])
            res_g = float(np.max(np.abs(rhs - matvec(x_sol))))
            return x_sol, res_g <= cert_tol, gmres_iters[0], res_g

        if start is None:
            x = inv_diag * rhs
            r = rhs - matvec(x)
        else:
            x, r = start
        res_max = float(np.max(np.abs(r)))
        if res_max <= inner_tol:
            if resolved == "metal":
                return _certify_metal_solution(x, 1)
            return x, True, 1, res_max

        z_pre = inv_diag * r
        p = z_pre.copy()
        rz_old = float(np.sum(r * z_pre))
        if not np.isfinite(rz_old) or rz_old <= 0.0:
            if resolved == "metal":
                return _certify_metal_solution(x, 1)
            return x, res_max <= cert_tol, 1, res_max
        converged = False
        iters = 0
        res_true = res_max
        metal_restarts = 0

        for it in range(1, max_iter + 1):
            iters = it
            ap = matvec_cpu(p, search=True) if active_op is None else matvec(p)
            p_ap = float(np.sum(p * ap))
            if active_op is None and use_factors and (not np.isfinite(p_ap) or p_ap <= 0.0):
                # Confirm a possible curvature failure with the residual operator.
                ap = matvec_cpu(p)
                p_ap = float(np.sum(p * ap))
            if not np.isfinite(p_ap) or p_ap <= 0.0:
                if resolved == "metal" and np.isfinite(p_ap):
                    return _solve_gmres_fallback(x)
                if resolved == "metal":
                    return _certify_metal_solution(x, iters)
                msg = f"CPHF orbital Hessian is not positive definite (p^T H p = {p_ap:.3e})"
                raise _CPHFCurvatureError(msg)
            alpha = rz_old / p_ap
            x = x + alpha * p
            r = r - alpha * ap
            res_max = float(np.max(np.abs(r)))
            if res_max <= inner_tol:
                r_true = rhs - matvec(x)
                res_true = float(np.max(np.abs(r_true)))
                if res_true <= inner_tol:
                    converged = True
                    break
                if resolved == "metal":
                    metal_restarts += 1
                    if metal_restarts > 2:
                        break
                # Residual drifted below tolerance while true residual did not, reset and continue.
                r = r_true
                z_pre = inv_diag * r
                p = z_pre.copy()
                rz_old = float(np.sum(r * z_pre))
                if not np.isfinite(rz_old) or rz_old <= 0.0:
                    break
                continue
            z_pre = inv_diag * r
            rz_new = float(np.sum(r * z_pre))
            if not np.isfinite(rz_new) or rz_new <= 0.0:
                break
            p = z_pre + (rz_new / rz_old) * p
            rz_old = rz_new

        if resolved == "metal":
            return _certify_metal_solution(x, iters)
        if not converged:
            r_true = rhs - matvec(x)
            res_true = float(np.max(np.abs(r_true)))
            converged = res_true <= cert_tol
        return x, converged, iters, res_true


def _solve_uhf_cphf_zvector(
    b_scf: np.ndarray,
    c_occ_a: np.ndarray,
    c_vir_a: np.ndarray,
    eps_occ_a: np.ndarray,
    eps_vir_a: np.ndarray,
    c_occ_b: np.ndarray,
    c_vir_b: np.ndarray,
    eps_occ_b: np.ndarray,
    eps_vir_b: np.ndarray,
    lag_vo_a: np.ndarray,
    lag_vo_b: np.ndarray,
    *,
    tol: float,
    max_iter: int,
    backend: GradBackend = "cpu",
    metal_op: OpenShellCPHFMetalOperator | None = None,
    cpu_op: RICPUResponseExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, int, float]:
    """Solve coupled spin-separated ``H_UHF_CPHF [Z_a, Z_b] = -[L_a, L_b]``."""

    backend_req = validate_grad_backend(backend)
    n_ao = b_scf.shape[1]
    resolved = (
        "metal"
        if metal_op is not None
        else resolve_grad_backend(backend_req, n_ao=n_ao, n_aux=b_scf.shape[0])
    )
    n_va, n_oa = lag_vo_a.shape
    n_vb, n_ob = lag_vo_b.shape
    size_a = n_va * n_oa
    size_b = n_vb * n_ob

    if size_a == 0 and size_b == 0:
        return (
            np.zeros((n_va, n_oa), dtype=np.float64),
            np.zeros((n_vb, n_ob), dtype=np.float64),
            True,
            0,
            0.0,
        )

    eps_diff_a = (
        eps_vir_a[:, None] - eps_occ_a[None, :]
        if size_a > 0
        else np.empty((n_va, n_oa), dtype=np.float64)
    )
    eps_diff_b = (
        eps_vir_b[:, None] - eps_occ_b[None, :]
        if size_b > 0
        else np.empty((n_vb, n_ob), dtype=np.float64)
    )
    if size_a > 0 and float(np.min(eps_diff_a)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "UHF CPHF requires strictly positive alpha virtual-occupied orbital energy gaps"
        raise ValueError(msg)
    if size_b > 0 and float(np.min(eps_diff_b)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "UHF CPHF requires strictly positive beta virtual-occupied orbital energy gaps"
        raise ValueError(msg)

    rhs_a = -np.ascontiguousarray(lag_vo_a, dtype=np.float64)
    rhs_b = -np.ascontiguousarray(lag_vo_b, dtype=np.float64)

    def max_abs_pair(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
        m_a = float(np.max(np.abs(arr_a))) if arr_a.size > 0 else 0.0
        m_b = float(np.max(np.abs(arr_b))) if arr_b.size > 0 else 0.0
        return max(m_a, m_b)

    rhs_norm = max_abs_pair(rhs_a, rhs_b)
    cert_tol = tol * max(1.0, rhs_norm) if resolved == "metal" else tol
    # Use the relaxed FP32 floor only for inner Metal candidate generation, never certification.
    inner_tol = max(cert_tol, 1e-5 * rhs_norm) if resolved == "metal" else cert_tol
    if rhs_norm <= cert_tol:
        return np.zeros_like(rhs_a), np.zeros_like(rhs_b), True, 0, rhs_norm

    inv_diag_a = (1.0 / eps_diff_a) if size_a > 0 else np.empty((n_va, n_oa), dtype=np.float64)
    inv_diag_b = (1.0 / eps_diff_b) if size_b > 0 else np.empty((n_vb, n_ob), dtype=np.float64)
    zeros_ao = np.zeros((n_ao, n_ao), dtype=np.float64)

    def matvec_pair_cpu(
        za: np.ndarray, zb: np.ndarray, spin_op: RICPUResponseExecutor
    ) -> tuple[np.ndarray, np.ndarray]:
        if size_a > 0:
            half_a = c_vir_a @ za @ c_occ_a.T
            m_a = 0.5 * (half_a + half_a.T)
        else:
            m_a = zeros_ao
        if size_b > 0:
            half_b = c_vir_b @ zb @ c_occ_b.T
            m_b = 0.5 * (half_b + half_b.T)
        else:
            m_b = zeros_ao
        g_a, g_b = spin_op.apply_spin_pair(m_a, m_b)
        out_a = (
            eps_diff_a * za + 2.0 * (c_vir_a.T @ g_a @ c_occ_a)
            if size_a > 0
            else np.empty((n_va, n_oa), dtype=np.float64)
        )
        out_b = (
            eps_diff_b * zb + 2.0 * (c_vir_b.T @ g_b @ c_occ_b)
            if size_b > 0
            else np.empty((n_vb, n_ob), dtype=np.float64)
        )
        return out_a, out_b

    def _certify_metal_pair(
        xa_cand: np.ndarray,
        xb_cand: np.ndarray,
        iters_used: int,
    ) -> tuple[np.ndarray, np.ndarray, bool, int, float]:
        # The Metal route needs the CPU workspace only here, for the check and a CPU solve after it.
        with _open_spin_response_executor(b_scf) as check_op:
            if np.all(np.isfinite(xa_cand)) and np.all(np.isfinite(xb_cand)):
                oa_cpu, ob_cpu = matvec_pair_cpu(xa_cand, xb_cand, check_op)
                res_cpu = max_abs_pair(rhs_a - oa_cpu, rhs_b - ob_cpu)
                if np.isfinite(res_cpu) and res_cpu <= cert_tol:
                    return xa_cand, xb_cand, True, iters_used, res_cpu
            return _solve_uhf_cphf_zvector(
                b_scf,
                c_occ_a,
                c_vir_a,
                eps_occ_a,
                eps_vir_a,
                c_occ_b,
                c_vir_b,
                eps_occ_b,
                eps_vir_b,
                lag_vo_a,
                lag_vo_b,
                tol=cert_tol,
                max_iter=max_iter,
                backend="cpu",
                metal_op=None,
                cpu_op=check_op,
            )

    with ExitStack() as stack:
        active_op = metal_op
        if active_op is None and resolved == "metal":
            active_op = stack.enter_context(OpenShellCPHFMetalOperator(b_scf))
        spin_op = cpu_op
        if active_op is None and spin_op is None:
            spin_op = stack.enter_context(_open_spin_response_executor(b_scf))

        def matvec_pair(za: np.ndarray, zb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if active_op is None:
                assert spin_op is not None
                return matvec_pair_cpu(za, zb, spin_op)
            if size_a > 0:
                half_a = c_vir_a @ za @ c_occ_a.T
                m_a = 0.5 * (half_a + half_a.T)
            else:
                m_a = zeros_ao
            if size_b > 0:
                half_b = c_vir_b @ zb @ c_occ_b.T
                m_b = 0.5 * (half_b + half_b.T)
            else:
                m_b = zeros_ao
            g_a, g_b = active_op.response(m_a, m_b)
            out_a = (
                eps_diff_a * za + 2.0 * (c_vir_a.T @ g_a @ c_occ_a)
                if size_a > 0
                else np.empty((n_va, n_oa), dtype=np.float64)
            )
            out_b = (
                eps_diff_b * zb + 2.0 * (c_vir_b.T @ g_b @ c_occ_b)
                if size_b > 0
                else np.empty((n_vb, n_ob), dtype=np.float64)
            )
            return out_a, out_b

        def _solve_gmres_fallback() -> tuple[np.ndarray, np.ndarray, bool, int, float]:
            n_total = size_a + size_b
            rhs_vec = np.concatenate([rhs_a.ravel(), rhs_b.ravel()])
            inv_vec = np.concatenate([inv_diag_a.ravel(), inv_diag_b.ravel()])
            gmres_iters = [0]

            def mv_flat(vec: np.ndarray) -> np.ndarray:
                gmres_iters[0] += 1
                va = vec[:size_a].reshape(n_va, n_oa)
                vb = vec[size_a:].reshape(n_vb, n_ob)
                oa, ob = matvec_pair(va, vb)
                return np.concatenate([oa.ravel(), ob.ravel()])

            lin_op = scipy.sparse.linalg.LinearOperator(
                (n_total, n_total),
                matvec=mv_flat,
                dtype=np.float64,
            )
            precond = scipy.sparse.linalg.LinearOperator(
                (n_total, n_total),
                matvec=lambda v: inv_vec * v,
                dtype=np.float64,
            )
            rhs_l2 = float(np.linalg.norm(rhs_vec))
            if resolved == "metal":
                rtol_gmres = max(5e-6, inner_tol / max(1.0, rhs_l2))
                atol_gmres = inner_tol * 0.5
            else:
                rtol_gmres = min(1e-13, cert_tol / max(1.0, rhs_l2))
                atol_gmres = cert_tol * 0.1
            sol, _ = scipy.sparse.linalg.gmres(
                lin_op,
                rhs_vec,
                M=precond,
                rtol=rtol_gmres,
                atol=atol_gmres,
                maxiter=max_iter,
            )
            if not np.all(np.isfinite(sol)):
                if resolved == "metal":
                    return _certify_metal_pair(
                        sol[:size_a].reshape(n_va, n_oa),
                        sol[size_a:].reshape(n_vb, n_ob),
                        gmres_iters[0],
                    )
                msg = "UHF CPHF linear solver diverged to non-finite values"
                raise ValueError(msg)
            xa_sol = sol[:size_a].reshape(n_va, n_oa)
            xb_sol = sol[size_a:].reshape(n_vb, n_ob)
            if resolved == "metal":
                return _certify_metal_pair(xa_sol, xb_sol, gmres_iters[0])
            oa_sol, ob_sol = matvec_pair(xa_sol, xb_sol)
            res_g = max_abs_pair(rhs_a - oa_sol, rhs_b - ob_sol)
            return xa_sol, xb_sol, res_g <= cert_tol, gmres_iters[0], res_g

        xa = inv_diag_a * rhs_a
        xb = inv_diag_b * rhs_b
        axa, axb = matvec_pair(xa, xb)
        ra = rhs_a - axa
        rb = rhs_b - axb
        res_max = max_abs_pair(ra, rb)
        if res_max <= inner_tol:
            if resolved == "metal":
                return _certify_metal_pair(xa, xb, 1)
            return xa, xb, True, 1, res_max

        za = inv_diag_a * ra
        zb = inv_diag_b * rb
        pa = za.copy()
        pb = zb.copy()
        rz_old = float(np.sum(ra * za)) + float(np.sum(rb * zb))
        if not np.isfinite(rz_old) or rz_old <= 0.0:
            if resolved == "metal":
                return _certify_metal_pair(xa, xb, 1)
            return xa, xb, res_max <= cert_tol, 1, res_max

        converged = False
        iters = 0
        res_true = res_max
        metal_restarts = 0

        for it in range(1, max_iter + 1):
            iters = it
            apa, apb = matvec_pair(pa, pb)
            p_ap = float(np.sum(pa * apa)) + float(np.sum(pb * apb))
            if not np.isfinite(p_ap) or p_ap <= 0.0:
                if resolved == "metal" and not np.isfinite(p_ap):
                    return _certify_metal_pair(xa, xb, iters)
                return _solve_gmres_fallback()
            alpha = rz_old / p_ap
            xa = xa + alpha * pa
            xb = xb + alpha * pb
            ra = ra - alpha * apa
            rb = rb - alpha * apb
            res_max = max_abs_pair(ra, rb)
            if res_max <= inner_tol:
                axa_t, axb_t = matvec_pair(xa, xb)
                ra_t = rhs_a - axa_t
                rb_t = rhs_b - axb_t
                res_true = max_abs_pair(ra_t, rb_t)
                if res_true <= inner_tol:
                    converged = True
                    break
                if resolved == "metal":
                    metal_restarts += 1
                    if metal_restarts > 2:
                        break
                ra, rb = ra_t, rb_t
                za = inv_diag_a * ra
                zb = inv_diag_b * rb
                pa = za.copy()
                pb = zb.copy()
                rz_old = float(np.sum(ra * za)) + float(np.sum(rb * zb))
                if not np.isfinite(rz_old) or rz_old <= 0.0:
                    break
                continue
            za = inv_diag_a * ra
            zb = inv_diag_b * rb
            rz_new = float(np.sum(ra * za)) + float(np.sum(rb * zb))
            if not np.isfinite(rz_new) or rz_new <= 0.0:
                break
            beta = rz_new / rz_old
            pa = za + beta * pa
            pb = zb + beta * pb
            rz_old = rz_new

        if resolved == "metal":
            return _certify_metal_pair(xa, xb, iters)
        if not converged:
            axa_t, axb_t = matvec_pair(xa, xb)
            res_true = max_abs_pair(rhs_a - axa_t, rhs_b - axb_t)
            converged = res_true <= cert_tol
        return xa, xb, converged, iters, res_true


def _grad_block_rows(n_rows: int, row_words: int) -> int:
    """Return the rows of one streamed float64 block under the host buffer cap."""

    return max(1, min(n_rows, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * row_words)))


def _scf_density_bytes(n_ao: int, factor: _MetricFactor, *occupied: int) -> int:
    """Count ``gamma_3c``, held occupied pairs and one streamed exchange block.

    Spins run in sequence, so only the largest channel counts. Pass no
    channels when the build has no exact exchange. The derivative contraction
    follows and holds ``gamma_3c`` with one block of its own.
    """

    n_aux = factor.n_aux
    n_occ = max(occupied, default=0)
    words = 0
    if n_occ > 0:
        held = 6 if factor.has_dropped else 4
        rows = _grad_block_rows(n_aux, n_ao * n_occ)
        words = held * n_aux * n_occ**2 + rows * (2 * n_ao**2 + 2 * n_ao * n_occ)
    build = 8 * (words + 5 * n_aux**2)
    return int(8 * n_aux * n_ao**2 + max(build, _ERI3C_GRAD_SCRATCH_CAP_BYTES))


def _relaxed_density_bytes(n_ao: int, factor: _MetricFactor, *occupied: int) -> int:
    """Count ``gamma_3c`` and AO-occupied factors for a relaxed difference density.

    ``gamma_3c`` starts as a sum of two dense products. With two spins, the
    factors of the first spin overlap those of the second.
    """

    n_aux = factor.n_aux
    n_occ = max(occupied)
    dense = n_aux * n_ao**2
    half = n_aux * n_ao * n_occ
    held = 8 if factor.has_dropped else (3 if len(occupied) == 1 else 5)
    rows = _grad_block_rows(n_aux, n_ao * n_occ)
    streamed = rows * (2 * n_ao**2 + n_ao * n_occ)
    build = 8 * (max(dense + 3 * half, held * half + streamed) + 5 * n_aux**2)
    return int(8 * dense + max(build, _ERI3C_GRAD_SCRATCH_CAP_BYTES))


def _transition_density_bytes(
    n_ao: int, factor: _MetricFactor, n_occ_act: int, n_virt: int
) -> int:
    """Count held pair factors and streamed blocks of an excited-state exchange density.

    The caller counts ``gamma_3c``, because CIS and TDA hold a different number of them.
    """

    n_aux = factor.n_aux
    pairs = (9 if factor.has_dropped else 6) * n_aux * n_occ_act * n_virt
    rows = _grad_block_rows(n_aux, n_ao * max(n_occ_act, n_virt))
    aux_rows = _grad_block_rows(n_aux, n_ao**2)
    streamed = 2 * rows * n_ao * n_virt + aux_rows * (
        3 * n_ao**2 + n_ao * (n_occ_act + n_virt) + n_occ_act**2 + n_virt**2
    )
    return int(8 * (pairs + streamed + 5 * n_aux**2))


def _mp2_amplitude_bytes(
    b_scf: np.ndarray, n_mo: int, factor: _MetricFactor, *channels: tuple[int, int]
) -> int:
    """Count retained ``(i, a, P)`` factors and the amplitudes of one occupied orbital.

    The last Lagrangian block stays bound while the closed-shell CPU response streams
    its own. The open-shell response has an executor that admits its workspace.
    """

    n_aux_scf, n_ao, _ = b_scf.shape
    n_pairs = sum(occ * virt for occ, virt in channels)
    # The transformed integrals and both orders of their density are held together.
    words = 3 * n_pairs * factor.n_eff
    if factor.has_dropped:
        assert factor.evals_drop is not None
        words += n_pairs * (factor.n_aux + 2 * factor.evals_drop.size)
    # Each step names its slices, so those of the previous step are still live.
    copies = 10 if len(channels) == 1 else 12
    words += copies * max(occ for occ, _ in channels) * max(virt for _, virt in channels) ** 2
    rows = _grad_block_rows(factor.n_eff, n_ao * n_mo)
    words += rows * n_ao * sum(2 * occ + virt for occ, virt in channels)
    # The Lagrangian and relaxation keep about sixteen dense matrices per spin.
    words += 16 * len(channels) * n_ao**2
    if len(channels) == 1:
        words += _cphf_exchange_words(n_aux_scf, n_ao)
    return int(8 * words)


def _mp2_density_bytes(
    n_ao: int,
    factor_mp2: _MetricFactor,
    factor_scf: _MetricFactor,
    occupied: tuple[int, ...],
    *channels: tuple[int, int],
) -> int:
    """Count the MP2 pair density, which stays live through the separable build."""

    n_aux = factor_mp2.n_aux
    n_occ = max(occ for occ, _ in channels)
    pairs = sorted(n_aux * occ * virt for occ, virt in channels)
    held = (5 if factor_mp2.has_dropped else 4) * pairs[-1] + sum(pairs[:-1])
    rows = _grad_block_rows(n_aux, n_ao * n_occ)
    words = n_aux * n_ao**2 + held + 5 * n_aux**2 + rows * (2 * n_ao**2 + n_ao * n_occ)
    return int(8 * words) + _relaxed_density_bytes(n_ao, factor_scf, *occupied)


def _build_rhf_2e_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_occ: np.ndarray,
    d_hf: np.ndarray,
    *,
    eri_3c_scf_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build RHF 3-center and 2-center auxiliary densities ``(gamma_3c, gamma_2c)``."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux
    n_occ = c_occ.shape[1]

    # Coulomb auxiliary vector: c_P = J^+ (P | D_hf).
    b_d = b_scf.reshape(n_eff, n_ao * n_ao) @ d_hf.ravel()
    c_hf = factor_scf.apply_inv_sqrt_t(b_d[:, None]).ravel()  # (n_aux,)

    # Occupied-occupied B_{Q, ij} and inverse-metric tilde_c_{P, ij} = J^+ (P | ij).
    b_pij = np.empty((n_eff, n_occ, n_occ), dtype=np.float64)
    p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ)))
    for p0 in range(0, n_eff, p_blk):
        p1 = min(n_eff, p0 + p_blk)
        bp = p1 - p0
        tmp = (b_scf[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
        np.matmul(c_occ.T, tmp, out=b_pij[p0:p1])
        del tmp
    tilde_c_2d = factor_scf.apply_inv_sqrt_t(b_pij.reshape(n_eff, n_occ * n_occ))
    tilde_c = tilde_c_2d.reshape(n_aux, n_occ, n_occ)

    # 3-center: gamma_3c[P, u, v] = c_hf[P] * D[u, v] - 2 * C_occ @ tilde_c[P] @ C_occ.T.
    gamma_3c = c_hf[:, None, None] * d_hf[None, :, :]
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        tc_c = (tilde_c[p0:p1].reshape(bp * n_occ, n_occ) @ c_occ.T).reshape(bp, n_occ, n_ao)
        exch_blk = np.matmul(c_occ, tc_c)
        gamma_3c[p0:p1] -= exch_blk + exch_blk.transpose(0, 2, 1)
        del tc_c, exch_blk

    # 2-center: gamma_2c[P, Q] = 0.5 * c_hf[P] * c_hf[Q] - sum_{ij} tilde_c[P,ij] tilde_c[Q,ij].
    gamma_2c = 0.5 * np.outer(c_hf, c_hf) - (tilde_c_2d @ tilde_c_2d.T)

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        e_d_raw = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao) @ d_hf.ravel()
        gamma_2c += factor_scf.dropped_2c_correction(e_d_raw, e_d_raw, coeff=0.5)
        e_ij_raw = np.empty((n_aux, n_occ, n_occ), dtype=np.float64)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            tmp = (eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(
                bp, n_ao, n_occ
            )
            np.matmul(c_occ.T, tmp, out=e_ij_raw[p0:p1])
            del tmp
        gamma_2c += factor_scf.dropped_2c_correction(e_ij_raw, e_ij_raw, coeff=-1.0)

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_mp2_separable_scf_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_occ: np.ndarray,
    d_hf: np.ndarray,
    p_rel_ao: np.ndarray,
    *,
    eri_3c_scf_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build separable RI-JK response densities on ``scf_aux`` for ``Tr(P_rel G^{(R)}(D_hf))``."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux
    n_occ = c_occ.shape[1]

    b_flat = b_scf.reshape(n_eff, n_ao * n_ao)
    c_hf = factor_scf.apply_inv_sqrt_t((b_flat @ d_hf.ravel())[:, None]).ravel()
    c_p2 = factor_scf.apply_inv_sqrt_t((b_flat @ p_rel_ao.ravel())[:, None]).ravel()

    # Half-transformed b_pum = B_p @ C_occ -> tilde_e_pum = J^+ (P | mu m).
    b_pum = np.empty((n_eff, n_ao, n_occ), dtype=np.float64)
    p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ)))
    for p0 in range(0, n_eff, p_blk):
        p1 = min(n_eff, p0 + p_blk)
        bp = p1 - p0
        b_pum[p0:p1] = (b_scf[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
    tilde_e = factor_scf.apply_inv_sqrt_t(b_pum.reshape(n_eff, n_ao * n_occ)).reshape(
        n_aux, n_ao, n_occ
    )

    # m_pum = P_rel @ tilde_e_p, shape (n_aux, n_ao, n_occ).
    m_pum = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        m_pum[p0:p1] = np.matmul(p_rel_ao, tilde_e[p0:p1])

    # 3-center: c_hf * P_rel + c_p2 * D_hf - (C_occ @ M_P^T + M_P @ C_occ^T).
    gamma_3c = c_hf[:, None, None] * p_rel_ao[None, :, :] + c_p2[:, None, None] * d_hf[None, :, :]
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        exch_blk = np.matmul(c_occ, m_pum[p0:p1].swapaxes(1, 2))
        gamma_3c[p0:p1] -= exch_blk + exch_blk.transpose(0, 2, 1)
        del exch_blk

    # 2-center: 0.5 * (c_hf c_p2^T + c_p2 c_hf^T) - sum_{u,m} tilde_e[P,u,m] m_pum[Q,u,m].
    te_2d = tilde_e.reshape(n_aux, n_ao * n_occ)
    m_2d = m_pum.reshape(n_aux, n_ao * n_occ)
    exch_2c = te_2d @ m_2d.T
    gamma_2c = 0.5 * (np.outer(c_hf, c_p2) + np.outer(c_p2, c_hf)) - 0.5 * (
        exch_2c + exch_2c.T
    )

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        e_raw_flat = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao)
        e_d_raw = e_raw_flat @ d_hf.ravel()
        e_p_raw = e_raw_flat @ p_rel_ao.ravel()
        gamma_2c += factor_scf.dropped_2c_correction(e_d_raw, e_p_raw, coeff=1.0)
        e_pum_raw = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
        pe_pum_raw = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            e_pum_raw[p0:p1] = (
                eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ
            ).reshape(bp, n_ao, n_occ)
            pe_pum_raw[p0:p1] = np.matmul(p_rel_ao, e_pum_raw[p0:p1])
        gamma_2c += factor_scf.dropped_2c_correction(e_pum_raw, pe_pum_raw, coeff=-1.0)

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_uhf_2e_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_occ_a: np.ndarray,
    c_occ_b: np.ndarray,
    d_tot: np.ndarray,
    *,
    eri_3c_scf_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build spin-separated UHF 3-center and 2-center auxiliary densities."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux

    b_d = b_scf.reshape(n_eff, n_ao * n_ao) @ d_tot.ravel()
    c_tot = factor_scf.apply_inv_sqrt_t(b_d[:, None]).ravel()

    gamma_3c = c_tot[:, None, None] * d_tot[None, :, :]
    gamma_2c = 0.5 * np.outer(c_tot, c_tot)

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        e_d_raw = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao) @ d_tot.ravel()
        gamma_2c += factor_scf.dropped_2c_correction(e_d_raw, e_d_raw, coeff=0.5)

    for c_occ_s in (c_occ_a, c_occ_b):
        n_occ_s = c_occ_s.shape[1]
        if n_occ_s == 0:
            continue
        p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ_s)))
        b_pij = np.empty((n_eff, n_occ_s, n_occ_s), dtype=np.float64)
        for p0 in range(0, n_eff, p_blk):
            p1 = min(n_eff, p0 + p_blk)
            bp = p1 - p0
            tmp = (b_scf[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ_s).reshape(bp, n_ao, n_occ_s)
            b_pij[p0:p1] = np.einsum("ui,puj->pij", c_occ_s, tmp)
        tilde_c_2d = factor_scf.apply_inv_sqrt_t(b_pij.reshape(n_eff, n_occ_s * n_occ_s))
        tilde_c = tilde_c_2d.reshape(n_aux, n_occ_s, n_occ_s)

        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            tc_c = (tilde_c[p0:p1].reshape(bp * n_occ_s, n_occ_s) @ c_occ_s.T).reshape(
                bp, n_occ_s, n_ao
            )
            exch_blk = np.einsum("ui,piv->puv", c_occ_s, tc_c)
            gamma_3c[p0:p1] -= 0.5 * (exch_blk + exch_blk.transpose(0, 2, 1))

        gamma_2c -= 0.5 * (tilde_c_2d @ tilde_c_2d.T)

        if factor_scf.has_dropped:
            assert eri_3c_scf_raw is not None
            e_ij_raw = np.empty((n_aux, n_occ_s, n_occ_s), dtype=np.float64)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                tmp = (eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ_s).reshape(
                    bp, n_ao, n_occ_s
                )
                e_ij_raw[p0:p1] = np.einsum("ui,puj->pij", c_occ_s, tmp)
            gamma_2c += factor_scf.dropped_2c_correction(e_ij_raw, e_ij_raw, coeff=-0.5)

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_ump2_separable_scf_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_occ_a: np.ndarray,
    c_occ_b: np.ndarray,
    d_tot: np.ndarray,
    p_rel_a_ao: np.ndarray,
    p_rel_b_ao: np.ndarray,
    *,
    eri_3c_scf_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build separable RI-JK response densities on ``scf_aux`` for RI-UMP2."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux
    p_rel_tot = p_rel_a_ao + p_rel_b_ao

    b_flat = b_scf.reshape(n_eff, n_ao * n_ao)
    c_hf = factor_scf.apply_inv_sqrt_t((b_flat @ d_tot.ravel())[:, None]).ravel()
    c_p2 = factor_scf.apply_inv_sqrt_t((b_flat @ p_rel_tot.ravel())[:, None]).ravel()

    gamma_3c = (
        c_hf[:, None, None] * p_rel_tot[None, :, :] + c_p2[:, None, None] * d_tot[None, :, :]
    )
    gamma_2c = 0.5 * (np.outer(c_hf, c_p2) + np.outer(c_p2, c_hf))

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        e_raw_flat = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao)
        e_d_raw = e_raw_flat @ d_tot.ravel()
        e_p_raw = e_raw_flat @ p_rel_tot.ravel()
        gamma_2c += factor_scf.dropped_2c_correction(e_d_raw, e_p_raw, coeff=1.0)

    for c_occ_s, p_rel_s in ((c_occ_a, p_rel_a_ao), (c_occ_b, p_rel_b_ao)):
        n_occ_s = c_occ_s.shape[1]
        if n_occ_s == 0 or not np.any(p_rel_s):
            continue
        p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ_s)))
        b_pum = np.empty((n_eff, n_ao, n_occ_s), dtype=np.float64)
        for p0 in range(0, n_eff, p_blk):
            p1 = min(n_eff, p0 + p_blk)
            bp = p1 - p0
            b_pum[p0:p1] = (b_scf[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ_s).reshape(
                bp, n_ao, n_occ_s
            )
        tilde_e = factor_scf.apply_inv_sqrt_t(b_pum.reshape(n_eff, n_ao * n_occ_s)).reshape(
            n_aux, n_ao, n_occ_s
        )
        m_pum = np.empty((n_aux, n_ao, n_occ_s), dtype=np.float64)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            m_pum[p0:p1] = np.matmul(p_rel_s, tilde_e[p0:p1])

        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            exch_blk = np.einsum("ui,pvi->puv", c_occ_s, m_pum[p0:p1])
            gamma_3c[p0:p1] -= exch_blk + exch_blk.transpose(0, 2, 1)

        te_2d = tilde_e.reshape(n_aux, n_ao * n_occ_s)
        m_2d = m_pum.reshape(n_aux, n_ao * n_occ_s)
        exch_2c = te_2d @ m_2d.T
        gamma_2c -= 0.5 * (exch_2c + exch_2c.T)

        if factor_scf.has_dropped:
            assert eri_3c_scf_raw is not None
            e_pum_raw = np.empty((n_aux, n_ao, n_occ_s), dtype=np.float64)
            pe_pum_raw = np.empty((n_aux, n_ao, n_occ_s), dtype=np.float64)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                e_pum_raw[p0:p1] = (
                    eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ_s
                ).reshape(bp, n_ao, n_occ_s)
                pe_pum_raw[p0:p1] = np.matmul(p_rel_s, e_pum_raw[p0:p1])
            gamma_2c += factor_scf.dropped_2c_correction(e_pum_raw, pe_pum_raw, coeff=-1.0)

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _solve_rhf(
    integrals: RIIntegrals, *, config: RHFConfig | None, guess: SCFGuess | None
) -> RHFResult:
    """Run the SCF of a gradient, tightly unless the caller chose the limits."""

    cfg = _DEFAULT_GRAD_RHF_CONFIG if config is None else config
    rhf = run_rhf(integrals, config=cfg, initial_guess=guess)
    if not rhf.converged:
        msg = (
            f"RI-RHF failed to converge in {rhf.iterations} iterations "
            f"(max_diis_error={rhf.max_diis_error:.3e})"
        )
        raise _SCFConvergenceError(msg)
    return rhf


def _solve_uhf(
    integrals: RIIntegrals, *, spin: int, config: UHFConfig | None, guess: SCFGuess | None
) -> UHFResult:
    """Run the SCF of a gradient, tightly unless the caller chose the limits."""

    cfg = _DEFAULT_GRAD_UHF_CONFIG if config is None else config
    uhf = run_uhf(integrals, spin=spin, config=cfg, initial_guess=guess)
    if not uhf.converged:
        msg = (
            f"RI-UHF failed to converge in {uhf.iterations} iterations "
            f"(max_diis_error={uhf.max_diis_error:.3e})"
        )
        raise _SCFConvergenceError(msg)
    return uhf


def _refuse_guess_with_result(guess: SCFGuess | None, result: object, name: str) -> None:
    if guess is not None and result is not None:
        msg = f"pass either {name} or initial_guess, not both. A supplied result runs no SCF"
        raise ValueError(msg)


def run_rhf_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    rhf_result: RHFResult | None = None,
    integrals: RIIntegrals | None = None,
    rhf_config: RHFConfig | None = None,
    initial_guess: SCFGuess | None = None,
    keep_scf_result: bool = False,
    grad_config: RHFGradientConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
) -> RHFGradientResult:
    """Compute the analytical nuclear gradient for closed-shell RI-RHF.

    Uses exact float64 evaluation on CPU and Metal FP32/double-float kernels
    for three-center ERIs, three-center ERI derivatives, and QM/MM point-charge
    embedding when running on Metal, accumulating and returning float64
    gradients.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis.name, role="jkfit")`` when omitted.
        rhf_result: Optional converged `RHFResult` computed with the matching
            basis and auxiliary basis. Runs RI-RHF tightly when omitted.
        integrals: Optional `RIIntegrals` matching ``system``, ``basis``, and
            ``aux_basis``. Built autonomously when omitted.
        rhf_config: Optional `RHFConfig` used when ``rhf_result`` is omitted.
            Defaults to tight convergence (``energy_tol=1e-12``,
            ``density_tol=1e-10``, ``grad_tol=1e-10``) so Pulay stationarity
            holds cleanly.
        initial_guess: Optional start for the SCF from `project_scf_guess` or
            `minao_scf_guess`. Cannot be combined with ``rhf_result``.
        keep_scf_result: Whether ``scf_result`` of the returned gradient holds the
            SCF state. It is off by default, because the state holds several AO
            matrices. Defaults to ``False``.
        grad_config: Optional `RHFGradientConfig` selecting the execution
            backend and three-center ERI options.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding. When provided, returns both QM nuclear and
            MM point-charge gradients.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, follows ``integrals.eri_precision``
            if ``integrals`` is supplied, or derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU otherwise.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, defaults to ``"cpu"`` for
            prebuilt ``fp64`` integrals and follows the resolved gradient
            backend otherwise.
        backend: Execution backend selector, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.

    Returns:
        Frozen `RHFGradientResult` with total gradient, forces, energy,
        nuclear/1e/2e decomposition, and optional MM gradients in atomic units
        (Hartree/bohr).

    Raises:
        ValueError: If inputs are invalid, ``system`` is open-shell,
            ``point_charges`` conflicts with ``integrals``, direct ERI or
            backend options conflict with ``grad_config``, ``rhf_result`` is
            unconverged or mismatched, or SCF fails to converge.
        RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
            requested without an available Apple Silicon Metal GPU.
    """

    _refuse_guess_with_result(initial_guess, rhf_result, "rhf_result")
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    if rhf_config is not None and not isinstance(rhf_config, RHFConfig):
        msg = f"rhf_config must be an RHFConfig or None, got {type(rhf_config).__name__}"
        raise ValueError(msg)
    if grad_config is not None and not isinstance(grad_config, RHFGradientConfig):
        msg = f"grad_config must be an RHFGradientConfig or None, got {type(grad_config).__name__}"
        raise ValueError(msg)
    if integrals is not None and not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
        raise ValueError(msg)
    backend_req = _merge_grad_backend_request(
        backend,
        None if grad_config is None else grad_config.backend,
    )
    schwarz_val, schwarz_explicit = _merge_schwarz_tol_with_explicit(
        schwarz_tol,
        None if grad_config is None else grad_config.schwarz_tol,
    )
    eri_precision_req = _merge_eri_precision_request(
        eri_precision,
        None if grad_config is None else grad_config.eri_precision,
    )
    eri_backend_req = _merge_eri_backend_request(
        eri_backend,
        None if grad_config is None else grad_config.eri_backend,
    )
    pc_field = _validate_point_charges_for_integrals(point_charges, integrals)

    orb_basis, scf_aux, _ = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=None,
        spherical=spherical,
    )
    resolved_backend = resolve_grad_backend(
        backend_req,
        n_ao=orb_basis.n_ao,
        n_aux=scf_aux.n_ao,
    )
    eri_backend_eff, eri_precision_eff = _resolve_grad_eri_options(
        resolved_backend,
        eri_backend=eri_backend_req,
        eri_precision=eri_precision_req,
        integrals_eri_precision=None if integrals is None else integrals.eri_precision,
    )
    actual_eri_precision: EriPrecision = (
        "fp32" if (eri_backend_eff == "metal" and eri_precision_eff == "fp32") else "fp64"
    )
    scf_schwarz_tol, exp_int_schwarz_tol, exp_scf_schwarz_tol = _resolve_scf_schwarz_state(
        orb_basis,
        scf_aux,
        schwarz_val=schwarz_val,
        schwarz_explicit=schwarz_explicit,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_result=rhf_result,
    )
    scf_schwarz_active = scf_schwarz_tol > 0.0
    expected_e_nuc = _expected_nuclear_repulsion(system, pc_field)
    overlap_exact = compute_overlap_matrix(orb_basis)
    if integrals is not None:
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - expected_e_nuc) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)

    j2c_scf = compute_eri_2c_matrix(scf_aux)
    j2c_scf_sym = _symmetrize_matrix(j2c_scf)
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_for_grad(
            orb_basis,
            scf_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val if rhf_result is None else scf_schwarz_tol,
            precision=eri_precision_eff,
            backend=eri_backend_eff,
        )
        if scf_schwarz_active:
            apply_eri_3c_schwarz_mask(
                eri_3c_scf_raw,
                orb_basis,
                scf_aux,
                schwarz_tol=scf_schwarz_tol,
                in_place=True,
            )
        factor_scf, b_scf = _build_b_from_factor(
            j2c_scf_sym,
            factor_scf,
            eri_3c_scf_raw,
            lindep=lindep_val,
        )
        if rhf_result is None:
            kinetic = compute_kinetic_matrix(orb_basis)
            nuclear = compute_nuclear_matrix(
                system.atomic_numbers, system.positions_bohr, orb_basis
            )
            if pc_field is not None and pc_field.n_charges > 0:
                nuclear = nuclear + compute_point_charge_attraction(
                    pc_field,
                    orb_basis,
                    backend=backend_req,
                )
            ints_local = _make_local_ri_integrals(
                system,
                orb_basis,
                scf_aux,
                overlap=overlap_exact,
                kinetic=kinetic,
                nuclear=nuclear,
                b_scf=b_scf,
                nuclear_repulsion_energy=expected_e_nuc,
                point_charges=pc_field,
                eri_precision=actual_eri_precision,
                eri_schwarz_tol=scf_schwarz_tol,
            )
            rhf = _solve_rhf(ints_local, config=rhf_config, guess=initial_guess)
        else:
            rhf = rhf_result
    else:
        factor_scf = _verify_or_align_b_gauge(
            integrals.b_tensor,
            orb_basis,
            scf_aux,
            j2c_scf_sym,
            factor_scf,
            lindep=lindep_val,
            screen_tol=screen_tol,
            name="b_tensor",
            eri_precision=integrals.eri_precision,
            schwarz_tol=scf_schwarz_tol,
        )
        validate_integrals_identity(
            integrals,
            system=system,
            basis=orb_basis,
            aux_basis=scf_aux,
            point_charges=pc_field,
            expected_schwarz_tol=exp_int_schwarz_tol,
        )
        b_scf = integrals.b_tensor
        if factor_scf.has_dropped:
            eri_3c_scf_raw = compute_eri_3c_for_grad(
                orb_basis,
                scf_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                precision=eri_precision_eff,
                backend=eri_backend_eff,
            )
            if scf_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c_scf_raw,
                    orb_basis,
                    scf_aux,
                    schwarz_tol=scf_schwarz_tol,
                    in_place=True,
                )
        if rhf_result is None:
            rhf = _solve_rhf(integrals, config=rhf_config, guess=initial_guess)
        else:
            rhf = rhf_result

    c_mo, eps_mo, fock_ao = _validate_rhf_result_for_gradient(
        rhf,
        system,
        orb_basis,
        overlap_exact,
        expected_e_nuc=expected_e_nuc,
        aux_basis=scf_aux,
        point_charges=pc_field,
        integrals=integrals,
        expected_schwarz_tol=exp_scf_schwarz_tol,
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_mo)

    n_occ = rhf.n_occ
    c_occ = np.ascontiguousarray(c_mo[:, :n_occ], dtype=np.float64)
    eps_occ = eps_mo[:n_occ]
    d_hf = 2.0 * (c_occ @ c_occ.T)
    d_hf = 0.5 * d_hf + 0.5 * d_hf.T
    if rhf_result is not None:
        validate_supplied_occupied_orbitals(
            (c_mo,),
            (eps_mo,),
            (n_occ,),
            _rebuild_hf_focks(
                _core_hamiltonian(system, orb_basis, integrals, pc_field, "cpu"),
                b_scf, d_hf, c_occ,
            ),
            None if dropped_ao is None else (fock_ao,),
            "rhf_result",
            is_fp32=rhf.backend_used == "mlx_fp32" or actual_eri_precision == "fp32",
        )
    w_hf = 2.0 * ((c_occ * eps_occ[None, :]) @ c_occ.T)
    w_hf = 0.5 * w_hf + 0.5 * w_hf.T
    if dropped_ao is not None:
        w_hf = w_hf + dropped_ao.rhf_delta_w(fock_ao, d_hf)
        w_hf = 0.5 * w_hf + 0.5 * w_hf.T

    _admission.admit(additional_bytes=_scf_density_bytes(orb_basis.n_ao, factor_scf, n_occ))
    gamma_3c, gamma_2c = _build_rhf_2e_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_hf,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )

    g_nuc = nuclear_repulsion_gradient(system)
    g_1e = contract_1e_gradients(system, orb_basis, d_hf, w_hf)
    mm_grad: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    if pc_field is not None:
        g_nuc_mm_qm, g_nuc_mm_mm = nuclear_mm_repulsion_gradients(system, pc_field)
        g_el_mm_qm, g_el_mm_mm = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            d_hf,
            backend=backend_req,
        )
        g_nuc = g_nuc + g_nuc_mm_qm
        g_1e = g_1e + g_el_mm_qm
        mm_grad = g_nuc_mm_mm + g_el_mm_mm
        mm_forces = -mm_grad

    g_2e = _contract_eri_3c_gradient_with_schwarz(
        orb_basis,
        scf_aux,
        gamma_3c,
        pair_screen_tol=screen_tol,
        schwarz_tol=scf_schwarz_tol,
        apply_schwarz=scf_schwarz_active,
        n_atoms=system.n_atoms,
        backend=resolved_backend,
        in_place=True,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c, n_atoms=system.n_atoms)
    total_grad = g_nuc + g_1e + g_2e

    return RHFGradientResult(
        gradient=total_grad,
        forces=-total_grad,
        nuclear_gradient=g_nuc,
        one_electron_gradient=g_1e,
        two_electron_gradient=g_2e,
        total_energy=float(rhf.total_energy),
        mm_gradient=mm_grad,
        mm_forces=mm_forces,
        scf_result=rhf if keep_scf_result else None,
    )


def run_rimp2_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    aux_basis_mp2: str | BasisSet | None = None,
    rhf_result: RHFResult | None = None,
    integrals: RIIntegrals | None = None,
    rhf_config: RHFConfig | None = None,
    initial_guess: SCFGuess | None = None,
    keep_scf_result: bool = False,
    mp2_config: RIMP2Config | None = None,
    grad_config: RIMP2GradientConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
) -> RIMP2GradientResult:
    """Compute the analytical nuclear gradient for closed-shell RI-MP2.

    Supports all-electron and frozen-core correlations, single-auxiliary and
    split-auxiliary (``jkfit`` for SCF plus ``ri`` for MP2) basis pairs,
    spherical and Cartesian shells, and optional QM/MM point-charge embedding.
    Uses exact float64 evaluation on CPU and Metal FP32/double-float kernels
    for three-center ERIs, three-center derivatives, CPHF responses, and
    point-charge embedding when running on Metal, accumulating and returning
    float64 gradients.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis.name, role="jkfit")`` when omitted.
        aux_basis_mp2: Optional MP2 auxiliary basis name or `BasisSet`. Reuses
            ``aux_basis`` when omitted or identical to ``aux_basis``.
        rhf_result: Optional converged `RHFResult`. Runs tight RI-RHF when
            omitted.
        integrals: Optional `RIIntegrals` matching the requested bases. Built
            autonomously when omitted.
        rhf_config: Optional `RHFConfig` used when ``rhf_result`` is omitted.
        initial_guess: Optional start for the SCF from `project_scf_guess` or
            `minao_scf_guess`. Cannot be combined with ``rhf_result``.
        keep_scf_result: Whether ``scf_result`` of the returned gradient holds the
            SCF state. It is off by default, because the state holds several AO
            matrices. Defaults to ``False``.
        mp2_config: Optional `RIMP2Config` supplying ``frozen_core`` or
            ``n_frozen``.
        grad_config: Optional `RIMP2GradientConfig` controlling the CPHF
            Z-vector tolerance, iteration limit, execution backend, and
            three-center ERI options.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, follows ``integrals.eri_precision``
            if ``integrals`` is supplied, or derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU otherwise.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, defaults to ``"cpu"`` for
            prebuilt ``fp64`` integrals and follows the resolved gradient
            backend otherwise.
        backend: Execution backend selector, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.

    Returns:
        Frozen `RIMP2GradientResult` with total gradient, forces, RHF and MP2
        correlation gradient components, energies, CPHF diagnostics, and
        optional MM gradients.

    Raises:
        ValueError: If inputs are invalid, ``system`` is open-shell,
            ``point_charges`` conflicts with ``integrals``, direct ERI or
            backend options conflict with ``grad_config``, frozen-core
            configuration is invalid, orbitals are degenerate across the
            frozen/active or HOMO/LUMO gap, or SCF fails to converge.
        RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
            requested without an available Apple Silicon Metal GPU.
    """

    _refuse_guess_with_result(initial_guess, rhf_result, "rhf_result")
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    if rhf_config is not None and not isinstance(rhf_config, RHFConfig):
        msg = f"rhf_config must be an RHFConfig or None, got {type(rhf_config).__name__}"
        raise ValueError(msg)
    if mp2_config is not None and not isinstance(mp2_config, RIMP2Config):
        msg = f"mp2_config must be an RIMP2Config or None, got {type(mp2_config).__name__}"
        raise ValueError(msg)
    if grad_config is not None and not isinstance(grad_config, RIMP2GradientConfig):
        msg = (
            "grad_config must be an RIMP2GradientConfig or None, "
            f"got {type(grad_config).__name__}"
        )
        raise ValueError(msg)
    if integrals is not None and not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
        raise ValueError(msg)
    pc_field = _validate_point_charges_for_integrals(point_charges, integrals)

    m_cfg = RIMP2Config() if mp2_config is None else mp2_config
    g_cfg = RIMP2GradientConfig() if grad_config is None else grad_config
    backend_req = _merge_grad_backend_request(backend, g_cfg.backend)
    schwarz_val, schwarz_explicit = _merge_schwarz_tol_with_explicit(
        schwarz_tol,
        g_cfg.schwarz_tol,
    )
    eri_precision_req = _merge_eri_precision_request(eri_precision, g_cfg.eri_precision)
    eri_backend_req = _merge_eri_backend_request(eri_backend, g_cfg.eri_backend)

    orb_basis, scf_aux, mp2_aux_opt = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=aux_basis_mp2,
        spherical=spherical,
    )
    if integrals is not None and integrals.b_tensor_mp2 is not None and aux_basis_mp2 is None:
        msg = (
            "integrals contains a separate b_tensor_mp2 for split-aux MP2, "
            "pass matching aux_basis_mp2 explicitly"
        )
        raise ValueError(msg)
    split_aux = mp2_aux_opt is not None and mp2_aux_opt.shells != scf_aux.shells
    mp2_aux = mp2_aux_opt if split_aux and mp2_aux_opt is not None else scf_aux
    resolved_backend = resolve_grad_backend(
        backend_req,
        n_ao=orb_basis.n_ao,
        n_aux=max(scf_aux.n_ao, mp2_aux.n_ao),
    )
    eri_backend_eff, eri_precision_eff = _resolve_grad_eri_options(
        resolved_backend,
        eri_backend=eri_backend_req,
        eri_precision=eri_precision_req,
        integrals_eri_precision=None if integrals is None else integrals.eri_precision,
    )
    actual_eri_precision: EriPrecision = (
        "fp32" if (eri_backend_eff == "metal" and eri_precision_eff == "fp32") else "fp64"
    )
    scf_schwarz_tol, exp_int_schwarz_tol, exp_scf_schwarz_tol = _resolve_scf_schwarz_state(
        orb_basis,
        scf_aux,
        schwarz_val=schwarz_val,
        schwarz_explicit=schwarz_explicit,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_result=rhf_result,
    )
    scf_schwarz_active = scf_schwarz_tol > 0.0

    expected_e_nuc = _expected_nuclear_repulsion(system, pc_field)
    overlap_exact = compute_overlap_matrix(orb_basis)
    if integrals is not None:
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - expected_e_nuc) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)

    # Factorize SCF aux metric and build B_scf.
    j2c_scf = compute_eri_2c_matrix(scf_aux)
    j2c_scf_sym = _symmetrize_matrix(j2c_scf)
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_for_grad(
            orb_basis,
            scf_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val if rhf_result is None else scf_schwarz_tol,
            precision=eri_precision_eff,
            backend=eri_backend_eff,
        )
        if scf_schwarz_active:
            apply_eri_3c_schwarz_mask(
                eri_3c_scf_raw,
                orb_basis,
                scf_aux,
                schwarz_tol=scf_schwarz_tol,
                in_place=True,
            )
        factor_scf, b_scf = _build_b_from_factor(
            j2c_scf_sym,
            factor_scf,
            eri_3c_scf_raw,
            lindep=lindep_val,
        )
        if rhf_result is None:
            kinetic = compute_kinetic_matrix(orb_basis)
            nuclear = compute_nuclear_matrix(
                system.atomic_numbers, system.positions_bohr, orb_basis
            )
            if pc_field is not None and pc_field.n_charges > 0:
                nuclear = nuclear + compute_point_charge_attraction(
                    pc_field,
                    orb_basis,
                    backend=backend_req,
                )
            ints_local = _make_local_ri_integrals(
                system,
                orb_basis,
                scf_aux,
                overlap=overlap_exact,
                kinetic=kinetic,
                nuclear=nuclear,
                b_scf=b_scf,
                nuclear_repulsion_energy=expected_e_nuc,
                point_charges=pc_field,
                eri_precision=actual_eri_precision,
                eri_schwarz_tol=scf_schwarz_tol,
            )
            rhf = _solve_rhf(ints_local, config=rhf_config, guess=initial_guess)
        else:
            rhf = rhf_result
    else:
        factor_scf = _verify_or_align_b_gauge(
            integrals.b_tensor,
            orb_basis,
            scf_aux,
            j2c_scf_sym,
            factor_scf,
            lindep=lindep_val,
            screen_tol=screen_tol,
            name="b_tensor",
            eri_precision=integrals.eri_precision,
            schwarz_tol=scf_schwarz_tol,
        )
        validate_integrals_identity(
            integrals,
            system=system,
            basis=orb_basis,
            aux_basis=scf_aux,
            point_charges=pc_field,
            expected_schwarz_tol=exp_int_schwarz_tol,
        )
        b_scf = integrals.b_tensor
        if factor_scf.has_dropped:
            eri_3c_scf_raw = compute_eri_3c_for_grad(
                orb_basis,
                scf_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                precision=eri_precision_eff,
                backend=eri_backend_eff,
            )
            if scf_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c_scf_raw,
                    orb_basis,
                    scf_aux,
                    schwarz_tol=scf_schwarz_tol,
                    in_place=True,
                )
        if rhf_result is None:
            rhf = _solve_rhf(integrals, config=rhf_config, guess=initial_guess)
        else:
            rhf = rhf_result

    c_mo, eps_mo, fock_ao = _validate_rhf_result_for_gradient(
        rhf,
        system,
        orb_basis,
        overlap_exact,
        expected_e_nuc=expected_e_nuc,
        aux_basis=scf_aux,
        point_charges=pc_field,
        integrals=integrals,
        expected_schwarz_tol=exp_scf_schwarz_tol,
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_mo)

    # Resolve frozen core orbital count.
    n_occ = rhf.n_occ
    n_mo = rhf.n_mo
    n_ao = orb_basis.n_ao
    if m_cfg.frozen_core:
        n_frozen = sum(_CHEMCORE_ORBITALS[z] for z in system.atomic_numbers)
    else:
        n_frozen = m_cfg.n_frozen
    if n_frozen < 0 or n_frozen > n_occ:
        msg = f"n_frozen ({n_frozen}) must lie in [0, rhf.n_occ ({n_occ})]"
        raise ValueError(msg)
    n_occ_act = n_occ - n_frozen
    n_virt = n_mo - n_occ

    # Build RHF gradient component first.
    c_occ = c_mo[:, :n_occ]
    eps_occ = eps_mo[:n_occ]
    d_hf = 2.0 * (c_occ @ c_occ.T)
    d_hf = 0.5 * d_hf + 0.5 * d_hf.T
    if rhf_result is not None:
        validate_supplied_density(d_hf, rhf.density_matrix, "rhf_result")
        (rebuilt,) = _rebuild_hf_focks(
            _core_hamiltonian(system, orb_basis, integrals, pc_field, "cpu"),
            b_scf, d_hf, c_occ,
        )
        validate_supplied_fock(
            c_mo, eps_mo, rebuilt, fock_ao, "rhf_result",
            is_fp32=rhf.backend_used == "mlx_fp32" or actual_eri_precision == "fp32",
        )
        del rebuilt
    w_hf = 2.0 * ((c_occ * eps_occ[None, :]) @ c_occ.T)
    w_hf = 0.5 * w_hf + 0.5 * w_hf.T
    if dropped_ao is not None:
        w_hf = w_hf + dropped_ao.rhf_delta_w(fock_ao, d_hf)
        w_hf = 0.5 * w_hf + 0.5 * w_hf.T

    _admission.admit(additional_bytes=_scf_density_bytes(orb_basis.n_ao, factor_scf, n_occ))
    gamma_3c_rhf, gamma_2c_rhf = _build_rhf_2e_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_hf,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )
    g_nuc = nuclear_repulsion_gradient(system)
    g_1e_rhf = contract_1e_gradients(system, orb_basis, d_hf, w_hf)
    mm_grad_scf: np.ndarray | None = None
    if pc_field is not None:
        g_nuc_mm_qm, g_nuc_mm_mm = nuclear_mm_repulsion_gradients(system, pc_field)
        g_el_mm_qm, g_el_mm_mm = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            d_hf,
            backend=backend_req,
        )
        g_nuc = g_nuc + g_nuc_mm_qm
        g_1e_rhf = g_1e_rhf + g_el_mm_qm
        mm_grad_scf = g_nuc_mm_mm + g_el_mm_mm

    g_2e_rhf = _contract_eri_3c_gradient_with_schwarz(
        orb_basis,
        scf_aux,
        gamma_3c_rhf,
        pair_screen_tol=screen_tol,
        schwarz_tol=scf_schwarz_tol,
        apply_schwarz=scf_schwarz_active,
        n_atoms=system.n_atoms,
        backend=resolved_backend,
        in_place=True,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c_rhf, n_atoms=system.n_atoms)
    del gamma_3c_rhf, gamma_2c_rhf
    rhf_grad = g_nuc + g_1e_rhf + g_2e_rhf

    if n_occ_act == 0 or n_virt == 0:
        zero_corr = np.zeros((system.n_atoms, 3), dtype=np.float64)
        return RIMP2GradientResult(
            gradient=rhf_grad,
            forces=-rhf_grad,
            rhf_gradient=rhf_grad,
            mp2_correlation_gradient=zero_corr,
            total_energy=float(rhf.total_energy),
            rhf_energy=float(rhf.total_energy),
            correlation_energy=0.0,
            n_frozen=n_frozen,
            cphf_converged=True,
            cphf_iterations=0,
            cphf_residual=0.0,
            mm_gradient=mm_grad_scf,
            mm_forces=None if mm_grad_scf is None else -mm_grad_scf,
            scf_result=rhf if keep_scf_result else None,
        )

    eps_frz = eps_mo[:n_frozen]
    eps_act = eps_mo[n_frozen:n_occ]
    eps_vir = eps_mo[n_occ:n_mo]
    if float(np.min(eps_vir)) - float(np.max(eps_occ)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "RI-MP2 gradient requires strictly positive virtual-occupied energy denominators"
        raise ValueError(msg)
    if n_frozen > 0:
        min_fa_gap = float(np.min(np.abs(eps_act[None, :] - eps_frz[:, None])))
        if min_fa_gap < _FROZEN_ACTIVE_GAP_TOL:
            msg = (
                "frozen and active occupied orbitals are nearly degenerate "
                f"(min |eps_act - eps_frz| = {min_fa_gap:.3e} Ha)"
            )
            raise ValueError(msg)

    # Factorize MP2 auxiliary metric and obtain B_mp2.
    mp2_schwarz_tol, exp_int_mp2_schwarz_tol = _resolve_mp2_schwarz_state(
        orb_basis,
        mp2_aux,
        split_aux=split_aux,
        schwarz_val=schwarz_val,
        schwarz_explicit=schwarz_explicit,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_schwarz_tol=scf_schwarz_tol,
    )
    mp2_schwarz_active = mp2_schwarz_tol > 0.0
    if split_aux:
        j2c_mp2 = compute_eri_2c_matrix(mp2_aux)
        j2c_mp2_sym = _symmetrize_matrix(j2c_mp2)
        factor_mp2 = _factorize_metric_2c(j2c_mp2_sym, lindep=lindep_val)
        eri_3c_mp2_raw: np.ndarray | None = None
        if integrals is not None and integrals.b_tensor_mp2 is not None:
            factor_mp2 = _verify_or_align_b_gauge(
                integrals.b_tensor_mp2,
                orb_basis,
                mp2_aux,
                j2c_mp2_sym,
                factor_mp2,
                lindep=lindep_val,
                screen_tol=screen_tol,
                name="b_tensor_mp2",
                eri_precision=integrals.eri_precision,
                schwarz_tol=mp2_schwarz_tol,
            )
            validate_integrals_identity(
                integrals,
                aux_basis_mp2=mp2_aux,
                check_embedding=False,
                expected_schwarz_tol_mp2=exp_int_mp2_schwarz_tol,
            )
            b_mp2 = integrals.b_tensor_mp2
            if factor_mp2.has_dropped:
                eri_3c_mp2_raw = compute_eri_3c_for_grad(
                    orb_basis,
                    mp2_aux,
                    pair_screen_tol=screen_tol,
                    schwarz_tol=mp2_schwarz_tol,
                    precision=eri_precision_eff,
                    backend=eri_backend_eff,
                )
                if mp2_schwarz_active:
                    apply_eri_3c_schwarz_mask(
                        eri_3c_mp2_raw,
                        orb_basis,
                        mp2_aux,
                        schwarz_tol=mp2_schwarz_tol,
                        in_place=True,
                    )
        else:
            eri_3c_mp2_raw = compute_eri_3c_for_grad(
                orb_basis,
                mp2_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=(
                    schwarz_val
                    if (integrals is None and rhf_result is None)
                    else mp2_schwarz_tol
                ),
                precision=eri_precision_eff,
                backend=eri_backend_eff,
            )
            if mp2_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c_mp2_raw,
                    orb_basis,
                    mp2_aux,
                    schwarz_tol=mp2_schwarz_tol,
                    in_place=True,
                )
            factor_mp2, b_mp2 = _build_b_from_factor(
                j2c_mp2_sym,
                factor_mp2,
                eri_3c_mp2_raw,
                lindep=lindep_val,
            )
    else:
        if integrals is not None and integrals.b_tensor_mp2 is not None:
            factor_mp2 = _verify_or_align_b_gauge(
                integrals.b_tensor_mp2,
                orb_basis,
                mp2_aux,
                j2c_scf_sym,
                factor_scf,
                lindep=lindep_val,
                screen_tol=screen_tol,
                name="b_tensor_mp2",
                eri_precision=integrals.eri_precision,
                schwarz_tol=mp2_schwarz_tol,
            )
            validate_integrals_identity(
                integrals,
                aux_basis_mp2=mp2_aux,
                check_embedding=False,
                expected_schwarz_tol_mp2=exp_int_mp2_schwarz_tol,
            )
            b_mp2 = integrals.b_tensor_mp2
            eri_3c_mp2_raw = (
                eri_3c_scf_raw
                if eri_3c_scf_raw is not None
                else (
                    compute_eri_3c_for_grad(
                        orb_basis,
                        mp2_aux,
                        pair_screen_tol=screen_tol,
                        schwarz_tol=mp2_schwarz_tol,
                        precision=eri_precision_eff,
                        backend=eri_backend_eff,
                    )
                    if factor_mp2.has_dropped
                    else None
                )
            )
            if (
                eri_3c_mp2_raw is not None
                and eri_3c_mp2_raw is not eri_3c_scf_raw
                and mp2_schwarz_active
            ):
                apply_eri_3c_schwarz_mask(
                    eri_3c_mp2_raw,
                    orb_basis,
                    mp2_aux,
                    schwarz_tol=mp2_schwarz_tol,
                    in_place=True,
                )
        else:
            factor_mp2 = factor_scf
            b_mp2 = b_scf
            eri_3c_mp2_raw = eri_3c_scf_raw

    c_act = np.ascontiguousarray(c_mo[:, n_frozen:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(c_mo[:, n_occ:n_mo], dtype=np.float64)
    n_eff_mp2 = factor_mp2.n_eff
    n_aux_mp2 = factor_mp2.n_aux

    _admission.admit(
        additional_bytes=_mp2_amplitude_bytes(b_scf, n_mo, factor_mp2, (n_occ_act, n_virt))
    )
    # Build b_iap (n_occ_act, n_virt, n_eff_mp2) and accumulate P^(2)_act, P^(2)_vir, Gamma_{ia,P}.
    b_iap = _build_b_iap(b_mp2, c_act, c_vir)
    b_iap_2d = b_iap.reshape(n_occ_act * n_virt, n_eff_mp2)

    p2_act = np.zeros((n_occ_act, n_occ_act), dtype=np.float64)
    p2_vir = np.zeros((n_virt, n_virt), dtype=np.float64)
    gamma_iap = np.zeros((n_occ_act, n_virt, n_eff_mp2), dtype=np.float64)
    e_os = 0.0
    e_ss = 0.0

    q_v_drop: np.ndarray | None = None
    q_w_drop: np.ndarray | None = None
    if factor_mp2.has_dropped:
        assert eri_3c_mp2_raw is not None and factor_mp2.evecs_drop is not None
        # Project raw (P | i a) onto dropped modes for exact eigh-truncated derivative.
        n_drop = factor_mp2.evecs_drop.shape[1]
        e_iap_raw = _build_b_iap(eri_3c_mp2_raw, c_act, c_vir)  # (n_occ_act, n_virt, n_aux_mp2)
        q_v_drop = (e_iap_raw.reshape(-1, n_aux_mp2) @ factor_mp2.evecs_drop).reshape(
            n_occ_act * n_virt, n_drop
        )
        q_w_drop = np.zeros((n_occ_act, n_virt, n_drop), dtype=np.float64)

    for i in range(n_occ_act):
        # i_slice[j, a, b] = (i a | j b)_mp2
        i_flat = b_iap[i] @ b_iap_2d.T  # (n_virt, n_occ_act * n_virt)
        i_slice = i_flat.reshape(n_virt, n_occ_act, n_virt).transpose(1, 0, 2)
        denom = (
            eps_act[i]
            + eps_act[:, None, None]
            - eps_vir[None, :, None]
            - eps_vir[None, None, :]
        )
        t_i = i_slice / denom
        tt_i = 2.0 * t_i - t_i.transpose(0, 2, 1)

        e_os += float(np.sum(i_slice * t_i))
        e_ss += float(np.sum((i_slice - i_slice.transpose(0, 2, 1)) * t_i))

        tt_act_2d = tt_i.reshape(n_occ_act, n_virt * n_virt)
        t_act_2d = t_i.reshape(n_occ_act, n_virt * n_virt)
        p2_act -= 2.0 * (tt_act_2d @ t_act_2d.T)

        tt_vir_2d = tt_i.transpose(1, 0, 2).reshape(n_virt, n_occ_act * n_virt)
        t_vir_2d = t_i.transpose(1, 0, 2).reshape(n_virt, n_occ_act * n_virt)
        p2_vir += 2.0 * (tt_vir_2d @ t_vir_2d.T)

        gamma_iap[i] = 2.0 * (tt_vir_2d @ b_iap_2d)
        if q_v_drop is not None and q_w_drop is not None:
            q_w_drop[i] = 2.0 * (tt_vir_2d @ q_v_drop)

    p2_act = 0.5 * p2_act + 0.5 * p2_act.T
    p2_vir = 0.5 * p2_vir + 0.5 * p2_vir.T
    e_corr = e_os + e_ss

    # Build MP2 AO-MO Lagrangian intermediates X_{u, i} and Y_{u, a} in bounded P-chunks.
    gamma_pia = np.ascontiguousarray(gamma_iap.transpose(2, 0, 1))  # (n_eff_mp2, n_occ_act, n_virt)
    x_ao_act = np.zeros((n_ao, n_occ_act), dtype=np.float64)
    y_ao_vir = np.zeros((n_ao, n_virt), dtype=np.float64)
    p_blk = max(1, min(n_eff_mp2, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_mo)))
    for p0 in range(0, n_eff_mp2, p_blk):
        p1 = min(n_eff_mp2, p0 + p_blk)
        bp = p1 - p0
        b_blk_2d = b_mp2[p0:p1].reshape(bp * n_ao, n_ao)
        g_blk = gamma_pia[p0:p1]
        b_pua = (b_blk_2d @ c_vir).reshape(bp, n_ao, n_virt)
        b_pui = (b_blk_2d @ c_act).reshape(bp, n_ao, n_occ_act)
        x_ao_act += 2.0 * np.einsum("pua,pia->ui", b_pua, g_blk)
        y_ao_vir += 2.0 * np.einsum("pui,pia->ua", b_pui, g_blk)

    x_mo_act = c_mo.T @ x_ao_act
    y_mo_vir = c_mo.T @ y_ao_vir

    # Assemble unrelaxed MO 1-RDM P^(2)_unrel (act-act, vir-vir, and frz-act when n_frozen > 0).
    p2_mo = np.zeros((n_mo, n_mo), dtype=np.float64)
    p2_mo[n_frozen:n_occ, n_frozen:n_occ] = p2_act
    p2_mo[n_occ:n_mo, n_occ:n_mo] = p2_vir
    if n_frozen > 0:
        x_frz_act = x_mo_act[:n_frozen, :]  # (n_frozen, n_occ_act)
        p2_frz_act = x_frz_act / (2.0 * (eps_act[None, :] - eps_frz[:, None]))
        p2_mo[:n_frozen, n_frozen:n_occ] = p2_frz_act
        p2_mo[n_frozen:n_occ, :n_frozen] = p2_frz_act.T

    p2_unrel_ao = c_mo @ p2_mo @ c_mo.T
    p2_unrel_ao = 0.5 * p2_unrel_ao + 0.5 * p2_unrel_ao.T

    # Build virtual-occupied Lagrangian L_{a, m}, solve CPHF Z-vector, and build W^(2).
    with ExitStack() as cphf_stack:
        cphf_op = (
            cphf_stack.enter_context(ClosedShellCPHFMetalOperator(b_scf))
            if resolved_backend == "metal"
            else None
        )
        g_p2_unrel_ao = _ri_jk_response(
            b_scf,
            p2_unrel_ao,
            backend=resolved_backend,
            metal_op=cphf_op,
        )
        lag_vo = 4.0 * (c_vir.T @ g_p2_unrel_ao @ c_occ) - y_mo_vir[:n_occ, :].T
        lag_vo[:, n_frozen:n_occ] += x_mo_act[n_occ:n_mo, :]

        z_vo, cphf_converged, cphf_iters, cphf_res = _solve_cphf_zvector(
            b_scf,
            c_occ,
            c_vir,
            eps_occ,
            eps_vir,
            lag_vo,
            tol=g_cfg.cphf_tol,
            max_iter=g_cfg.cphf_max_iter,
            backend=resolved_backend,
            metal_op=cphf_op,
        )

        # Complete relaxed MO 1-RDM P^(2, rel): add P_{a, m} = P_{m, a} = +0.5 * Z_{a, m}.
        p2_mo[n_occ:n_mo, :n_occ] = 0.5 * z_vo
        p2_mo[:n_occ, n_occ:n_mo] = 0.5 * z_vo.T
        p_rel_ao = c_mo @ p2_mo @ c_mo.T
        p_rel_ao = 0.5 * p_rel_ao + 0.5 * p_rel_ao.T

        g_p_rel_ao = _ri_jk_response(
            b_scf,
            p_rel_ao,
            backend=resolved_backend,
            metal_op=cphf_op,
        )

    # Build MP2 energy-weighted density matrix W^(2) in MO basis.
    w2_mo = np.zeros((n_mo, n_mo), dtype=np.float64)
    # 1. act-act block: P_{ij} * eps_i + 0.5 * X_{ij} (symmetrized).
    w_act = p2_act * eps_act[:, None] + 0.5 * x_mo_act[n_frozen:n_occ, :]
    w2_mo[n_frozen:n_occ, n_frozen:n_occ] = 0.5 * w_act + 0.5 * w_act.T
    # 2. frz-act block: P_{ci} * eps_i (active eigenvalue).
    if n_frozen > 0:
        w_fa = p2_mo[:n_frozen, n_frozen:n_occ] * eps_act[None, :]
        w2_mo[:n_frozen, n_frozen:n_occ] = w_fa
        w2_mo[n_frozen:n_occ, :n_frozen] = w_fa.T
    # 3. vir-vir block: P_{ab} * eps_a + 0.5 * Y_{ab} (symmetrized).
    w_vir = p2_vir * eps_vir[:, None] + 0.5 * y_mo_vir[n_occ:n_mo, :]
    w2_mo[n_occ:n_mo, n_occ:n_mo] = 0.5 * w_vir + 0.5 * w_vir.T
    # 4. vir-occ block: 0.5 * (Z_{am} * eps_m + Y_{ma}).
    w_vo = 0.5 * (z_vo * eps_occ[None, :] + y_mo_vir[:n_occ, :].T)
    w2_mo[n_occ:n_mo, :n_occ] = w_vo
    w2_mo[:n_occ, n_occ:n_mo] = w_vo.T
    # 5. Full occ-occ (including frz-frz, frz-act, act-act) Fock-response term.
    w_oo_resp = 2.0 * (c_occ.T @ g_p_rel_ao @ c_occ)
    w2_mo[:n_occ, :n_occ] += 0.5 * w_oo_resp + 0.5 * w_oo_resp.T

    w2_ao = c_mo @ w2_mo @ c_mo.T
    if dropped_ao is not None:
        w2_ao = w2_ao + dropped_ao.mp2_delta_w(
            fock_ao,
            p_rel_ao,
            g_p_rel_ao,
            d_hf,
            x_ao_act,
            c_act,
            y_ao_vir,
            c_vir,
        )
    w2_ao = 0.5 * w2_ao + 0.5 * w2_ao.T

    # Non-separable MP2 3-center and 2-center auxiliary densities on mp2_aux.
    _admission.admit(
        additional_bytes=_mp2_density_bytes(
            n_ao, factor_mp2, factor_scf, (n_occ,), (n_occ_act, n_virt)
        )
    )
    tilde_gamma_2d = factor_mp2.apply_inv_sqrt_t(gamma_pia.reshape(n_eff_mp2, n_occ_act * n_virt))
    tilde_gamma = tilde_gamma_2d.reshape(n_aux_mp2, n_occ_act, n_virt)
    b_pia_2d = np.ascontiguousarray(b_iap.transpose(2, 0, 1)).reshape(
        n_eff_mp2, n_occ_act * n_virt
    )
    tilde_b_2d = factor_mp2.apply_inv_sqrt_t(b_pia_2d)

    gamma_3c_mp2 = np.empty((n_aux_mp2, n_ao, n_ao), dtype=np.float64)
    p_blk_mp2 = max(1, min(n_aux_mp2, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ_act)))
    for p0 in range(0, n_aux_mp2, p_blk_mp2):
        p1 = min(n_aux_mp2, p0 + p_blk_mp2)
        bp = p1 - p0
        tg_v = (tilde_gamma[p0:p1].reshape(bp * n_occ_act, n_virt) @ c_vir.T).reshape(
            bp, n_occ_act, n_ao
        )
        blk_uv = np.einsum("ui,piv->puv", c_act, tg_v)
        gamma_3c_mp2[p0:p1] = blk_uv + blk_uv.transpose(0, 2, 1)

    gb_2c = tilde_gamma_2d @ tilde_b_2d.T
    gamma_2c_mp2 = 0.5 * gb_2c + 0.5 * gb_2c.T
    if factor_mp2.has_dropped:
        assert (
            factor_mp2.evals_keep is not None
            and factor_mp2.evecs_keep is not None
            and factor_mp2.evals_drop is not None
            and factor_mp2.evecs_drop is not None
            and q_v_drop is not None
            and q_w_drop is not None
        )
        c_v_keep = b_pia_2d / np.sqrt(factor_mp2.evals_keep)[:, None]
        c_w_keep = gamma_pia.reshape(n_eff_mp2, -1) / np.sqrt(factor_mp2.evals_keep)[:, None]
        qw_2d = q_w_drop.reshape(n_occ_act * n_virt, -1)
        num = 0.5 * (c_v_keep @ qw_2d + c_w_keep @ q_v_drop)
        gap = factor_mp2.evals_keep[:, None] - factor_mp2.evals_drop[None, :]
        a_mat = np.where(
            gap > _EIGH_GAP_TOL,
            num / np.where(gap > _EIGH_GAP_TOL, gap, 1.0),
            0.0,
        )
        cross = factor_mp2.evecs_keep @ a_mat @ factor_mp2.evecs_drop.T
        gamma_2c_mp2 -= cross + cross.T
        gamma_2c_mp2 = 0.5 * gamma_2c_mp2 + 0.5 * gamma_2c_mp2.T

    # Separable RI-JK response densities on scf_aux for P_rel_ao.
    gamma_3c_scf_mp2, gamma_2c_scf_mp2 = _build_mp2_separable_scf_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_hf,
        p_rel_ao,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )

    # Contract MP2 correlation gradient components.
    g_1e_mp2 = contract_1e_gradients(system, orb_basis, p_rel_ao, w2_ao)
    mm_grad: np.ndarray | None = mm_grad_scf
    if pc_field is not None:
        g_el_mm_qm_mp2, g_el_mm_mm_mp2 = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            p_rel_ao,
            backend=backend_req,
        )
        g_1e_mp2 = g_1e_mp2 + g_el_mm_qm_mp2
        assert mm_grad is not None
        mm_grad = mm_grad + g_el_mm_mm_mp2

    if split_aux:
        g_2e_mp2 = (
            _contract_eri_3c_gradient_with_schwarz(
                orb_basis,
                scf_aux,
                gamma_3c_scf_mp2,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                apply_schwarz=scf_schwarz_active,
                n_atoms=system.n_atoms,
                backend=resolved_backend,
                in_place=True,
            )
            - contract_eri_2c_gradient(scf_aux, gamma_2c_scf_mp2, n_atoms=system.n_atoms)
            + _contract_eri_3c_gradient_with_schwarz(
                orb_basis,
                mp2_aux,
                gamma_3c_mp2,
                pair_screen_tol=screen_tol,
                schwarz_tol=mp2_schwarz_tol,
                apply_schwarz=mp2_schwarz_active,
                n_atoms=system.n_atoms,
                backend=resolved_backend,
                in_place=True,
            )
            - contract_eri_2c_gradient(mp2_aux, gamma_2c_mp2, n_atoms=system.n_atoms)
        )
    else:
        gamma_3c_scf_mp2 += gamma_3c_mp2
        gamma_2c_scf_mp2 += gamma_2c_mp2
        del gamma_3c_mp2, gamma_2c_mp2
        g_2e_mp2 = _contract_eri_3c_gradient_with_schwarz(
            orb_basis,
            scf_aux,
            gamma_3c_scf_mp2,
            pair_screen_tol=screen_tol,
            schwarz_tol=scf_schwarz_tol,
            apply_schwarz=scf_schwarz_active,
            n_atoms=system.n_atoms,
            backend=resolved_backend,
            in_place=True,
        ) - contract_eri_2c_gradient(
            scf_aux,
            gamma_2c_scf_mp2,
            n_atoms=system.n_atoms,
        )

    mp2_corr_grad = g_1e_mp2 + g_2e_mp2
    total_grad = rhf_grad + mp2_corr_grad

    return RIMP2GradientResult(
        gradient=total_grad,
        forces=-total_grad,
        rhf_gradient=rhf_grad,
        mp2_correlation_gradient=mp2_corr_grad,
        total_energy=float(rhf.total_energy) + e_corr,
        rhf_energy=float(rhf.total_energy),
        correlation_energy=e_corr,
        n_frozen=n_frozen,
        cphf_converged=cphf_converged,
        cphf_iterations=cphf_iters,
        cphf_residual=cphf_res,
        mm_gradient=mm_grad,
        mm_forces=None if mm_grad is None else -mm_grad,
        scf_result=rhf if keep_scf_result else None,
    )


def run_uhf_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    uhf_result: UHFResult | None = None,
    integrals: RIIntegrals | None = None,
    uhf_config: UHFConfig | None = None,
    initial_guess: SCFGuess | None = None,
    keep_scf_result: bool = False,
    grad_config: UHFGradientConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
) -> UHFGradientResult:
    """Compute the analytical nuclear gradient for open-shell RI-UHF.

    Supports any valid closed-shell or open-shell `MolecularSystem` with
    ``spin >= 0``, including fully polarized ``n_beta == 0`` systems, dropped
    AO and auxiliary modes, spherical and Cartesian shells, and optional QM/MM
    point-charge embedding. Uses exact float64 evaluation on CPU and Metal
    FP32/double-float kernels for three-center ERIs, three-center derivatives,
    and point-charge embedding when running on Metal, accumulating and
    returning float64 gradients.

    Args:
        system: Target `MolecularSystem` in Bohr with ``spin >= 0``.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis.name, role="jkfit")`` when omitted.
        uhf_result: Optional converged `UHFResult` computed with the matching
            basis and auxiliary basis. Runs tight RI-UHF when omitted.
        integrals: Optional `RIIntegrals` matching ``system``, ``basis``, and
            ``aux_basis``. Built autonomously when omitted.
        uhf_config: Optional `UHFConfig` used when ``uhf_result`` is omitted.
            Defaults to tight convergence (``energy_tol=1e-12``,
            ``density_tol=1e-10``, ``grad_tol=1e-10``).
        initial_guess: Optional start for the SCF from `project_scf_guess` or
            `minao_scf_guess`. Cannot be combined with ``uhf_result``.
        keep_scf_result: Whether ``scf_result`` of the returned gradient holds the
            SCF state. It is off by default, because the state holds several AO
            matrices. Defaults to ``False``.
        grad_config: Optional `UHFGradientConfig` selecting the execution
            backend and three-center ERI options.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, follows ``integrals.eri_precision``
            if ``integrals`` is supplied, or derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU otherwise.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, defaults to ``"cpu"`` for
            prebuilt ``fp64`` integrals and follows the resolved gradient
            backend otherwise.
        backend: Execution backend selector, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.

    Returns:
        Frozen `UHFGradientResult` with total gradient, forces, energy,
        ``<S^2>``, nuclear/1e/2e decomposition, and optional MM gradients in
        atomic units (Hartree/bohr).

    Raises:
        ValueError: If inputs are invalid, ``point_charges`` conflicts with
            ``integrals``, direct ERI or backend options conflict with
            ``grad_config``, ``uhf_result`` is unconverged or mismatched, or
            SCF fails to converge.
        RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
            requested without an available Apple Silicon Metal GPU.
    """

    _refuse_guess_with_result(initial_guess, uhf_result, "uhf_result")
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    if uhf_config is not None and not isinstance(uhf_config, UHFConfig):
        msg = f"uhf_config must be a UHFConfig or None, got {type(uhf_config).__name__}"
        raise ValueError(msg)
    if grad_config is not None and not isinstance(grad_config, UHFGradientConfig):
        msg = f"grad_config must be a UHFGradientConfig or None, got {type(grad_config).__name__}"
        raise ValueError(msg)
    if integrals is not None and not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
        raise ValueError(msg)
    backend_req = _merge_grad_backend_request(
        backend,
        None if grad_config is None else grad_config.backend,
    )
    schwarz_val, schwarz_explicit = _merge_schwarz_tol_with_explicit(
        schwarz_tol,
        None if grad_config is None else grad_config.schwarz_tol,
    )
    eri_precision_req = _merge_eri_precision_request(
        eri_precision,
        None if grad_config is None else grad_config.eri_precision,
    )
    eri_backend_req = _merge_eri_backend_request(
        eri_backend,
        None if grad_config is None else grad_config.eri_backend,
    )
    pc_field = _validate_point_charges_for_integrals(point_charges, integrals)

    orb_basis, scf_aux, _ = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=None,
        spherical=spherical,
        allow_open_shell=True,
    )
    resolved_backend = resolve_grad_backend(
        backend_req,
        n_ao=orb_basis.n_ao,
        n_aux=scf_aux.n_ao,
    )
    eri_backend_eff, eri_precision_eff = _resolve_grad_eri_options(
        resolved_backend,
        eri_backend=eri_backend_req,
        eri_precision=eri_precision_req,
        integrals_eri_precision=None if integrals is None else integrals.eri_precision,
    )
    actual_eri_precision: EriPrecision = (
        "fp32" if (eri_backend_eff == "metal" and eri_precision_eff == "fp32") else "fp64"
    )
    scf_schwarz_tol, exp_int_schwarz_tol, exp_scf_schwarz_tol = _resolve_scf_schwarz_state(
        orb_basis,
        scf_aux,
        schwarz_val=schwarz_val,
        schwarz_explicit=schwarz_explicit,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_result=uhf_result,
    )
    scf_schwarz_active = scf_schwarz_tol > 0.0
    expected_e_nuc = _expected_nuclear_repulsion(system, pc_field)
    overlap_exact = compute_overlap_matrix(orb_basis)
    if integrals is not None:
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - expected_e_nuc) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)

    j2c_scf = compute_eri_2c_matrix(scf_aux)
    j2c_scf_sym = _symmetrize_matrix(j2c_scf)
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_for_grad(
            orb_basis,
            scf_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val if uhf_result is None else scf_schwarz_tol,
            precision=eri_precision_eff,
            backend=eri_backend_eff,
        )
        if scf_schwarz_active:
            apply_eri_3c_schwarz_mask(
                eri_3c_scf_raw,
                orb_basis,
                scf_aux,
                schwarz_tol=scf_schwarz_tol,
                in_place=True,
            )
        factor_scf, b_scf = _build_b_from_factor(
            j2c_scf_sym,
            factor_scf,
            eri_3c_scf_raw,
            lindep=lindep_val,
        )
        if uhf_result is None:
            kinetic = compute_kinetic_matrix(orb_basis)
            nuclear = compute_nuclear_matrix(
                system.atomic_numbers, system.positions_bohr, orb_basis
            )
            if pc_field is not None and pc_field.n_charges > 0:
                nuclear = nuclear + compute_point_charge_attraction(
                    pc_field,
                    orb_basis,
                    backend=backend_req,
                )
            ints_local = _make_local_ri_integrals(
                system,
                orb_basis,
                scf_aux,
                overlap=overlap_exact,
                kinetic=kinetic,
                nuclear=nuclear,
                b_scf=b_scf,
                nuclear_repulsion_energy=expected_e_nuc,
                point_charges=pc_field,
                eri_precision=actual_eri_precision,
                eri_schwarz_tol=scf_schwarz_tol,
            )
            uhf = _solve_uhf(ints_local, spin=system.spin, config=uhf_config, guess=initial_guess)
        else:
            uhf = uhf_result
    else:
        factor_scf = _verify_or_align_b_gauge(
            integrals.b_tensor,
            orb_basis,
            scf_aux,
            j2c_scf_sym,
            factor_scf,
            lindep=lindep_val,
            screen_tol=screen_tol,
            name="b_tensor",
            eri_precision=integrals.eri_precision,
            schwarz_tol=scf_schwarz_tol,
        )
        validate_integrals_identity(
            integrals,
            system=system,
            basis=orb_basis,
            aux_basis=scf_aux,
            point_charges=pc_field,
            expected_schwarz_tol=exp_int_schwarz_tol,
        )
        b_scf = integrals.b_tensor
        if factor_scf.has_dropped:
            eri_3c_scf_raw = compute_eri_3c_for_grad(
                orb_basis,
                scf_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                precision=eri_precision_eff,
                backend=eri_backend_eff,
            )
            if scf_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c_scf_raw,
                    orb_basis,
                    scf_aux,
                    schwarz_tol=scf_schwarz_tol,
                    in_place=True,
                )
        if uhf_result is None:
            uhf = _solve_uhf(integrals, spin=system.spin, config=uhf_config, guess=initial_guess)
        else:
            uhf = uhf_result

    c_a, c_b, eps_a, eps_b, fock_a, fock_b = _validate_uhf_result_for_gradient(
        uhf,
        system,
        orb_basis,
        overlap_exact,
        expected_e_nuc=expected_e_nuc,
        aux_basis=scf_aux,
        point_charges=pc_field,
        integrals=integrals,
        expected_schwarz_tol=exp_scf_schwarz_tol,
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_a, c_b)

    n_ao = orb_basis.n_ao
    n_alpha = uhf.n_alpha
    n_beta = uhf.n_beta
    c_occ_a = np.ascontiguousarray(c_a[:, :n_alpha], dtype=np.float64)
    c_occ_b = np.ascontiguousarray(c_b[:, :n_beta], dtype=np.float64)
    eps_occ_a = eps_a[:n_alpha]
    eps_occ_b = eps_b[:n_beta]

    d_a = c_occ_a @ c_occ_a.T
    d_a = 0.5 * d_a + 0.5 * d_a.T
    w_a = (c_occ_a * eps_occ_a[None, :]) @ c_occ_a.T
    if n_beta > 0:
        d_b = c_occ_b @ c_occ_b.T
        d_b = 0.5 * d_b + 0.5 * d_b.T
        w_b = (c_occ_b * eps_occ_b[None, :]) @ c_occ_b.T
    else:
        d_b = np.zeros((n_ao, n_ao), dtype=np.float64)
        w_b = np.zeros((n_ao, n_ao), dtype=np.float64)

    d_tot = 0.5 * (d_a + d_b) + 0.5 * (d_a + d_b).T
    if uhf_result is not None:
        validate_supplied_occupied_orbitals(
            (c_a, c_b),
            (eps_a, eps_b),
            (n_alpha, n_beta),
            _rebuild_hf_focks(
                _core_hamiltonian(system, orb_basis, integrals, pc_field, "cpu"),
                b_scf, d_tot, c_occ_a, c_occ_b,
            ),
            None if dropped_ao is None else (fock_a, fock_b),
            "uhf_result",
            is_fp32=uhf.backend_used == "mlx_fp32" or actual_eri_precision == "fp32",
        )
    w_uhf = w_a + w_b
    w_uhf = 0.5 * w_uhf + 0.5 * w_uhf.T
    if dropped_ao is not None:
        w_uhf = w_uhf + dropped_ao.uhf_delta_w(fock_a, d_a, fock_b, d_b)
        w_uhf = 0.5 * w_uhf + 0.5 * w_uhf.T

    _admission.admit(
        additional_bytes=_scf_density_bytes(orb_basis.n_ao, factor_scf, n_alpha, n_beta)
    )
    gamma_3c, gamma_2c = _build_uhf_2e_densities(
        b_scf,
        factor_scf,
        c_occ_a,
        c_occ_b,
        d_tot,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )

    g_nuc = nuclear_repulsion_gradient(system)
    g_1e = contract_1e_gradients(system, orb_basis, d_tot, w_uhf)
    mm_grad: np.ndarray | None = None
    mm_forces: np.ndarray | None = None
    if pc_field is not None:
        g_nuc_mm_qm, g_nuc_mm_mm = nuclear_mm_repulsion_gradients(system, pc_field)
        g_el_mm_qm, g_el_mm_mm = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            d_tot,
            backend=backend_req,
        )
        g_nuc = g_nuc + g_nuc_mm_qm
        g_1e = g_1e + g_el_mm_qm
        mm_grad = g_nuc_mm_mm + g_el_mm_mm
        mm_forces = -mm_grad

    g_2e = _contract_eri_3c_gradient_with_schwarz(
        orb_basis,
        scf_aux,
        gamma_3c,
        pair_screen_tol=screen_tol,
        schwarz_tol=scf_schwarz_tol,
        apply_schwarz=scf_schwarz_active,
        n_atoms=system.n_atoms,
        backend=resolved_backend,
        in_place=True,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c, n_atoms=system.n_atoms)
    total_grad = g_nuc + g_1e + g_2e

    return UHFGradientResult(
        gradient=total_grad,
        forces=-total_grad,
        nuclear_gradient=g_nuc,
        one_electron_gradient=g_1e,
        two_electron_gradient=g_2e,
        total_energy=float(uhf.total_energy),
        s_squared=float(uhf.s_squared),
        mm_gradient=mm_grad,
        mm_forces=mm_forces,
        scf_result=uhf if keep_scf_result else None,
    )


def run_riump2_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    aux_basis_mp2: str | BasisSet | None = None,
    uhf_result: UHFResult | None = None,
    integrals: RIIntegrals | None = None,
    uhf_config: UHFConfig | None = None,
    initial_guess: SCFGuess | None = None,
    keep_scf_result: bool = False,
    ump2_config: RIUMP2Config | None = None,
    grad_config: RIUMP2GradientConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
) -> RIUMP2GradientResult:
    """Compute the analytical nuclear gradient for open-shell RI-UMP2.

    Supports all-electron and frozen-core correlations, single-auxiliary and
    split-auxiliary (``jkfit`` for SCF plus ``ri`` for MP2) basis pairs,
    spherical and Cartesian shells, fully polarized ``n_beta == 0`` regimes,
    dropped AO and auxiliary modes, and optional QM/MM point-charge embedding.
    Uses exact float64 evaluation on CPU and Metal FP32/double-float kernels
    for three-center ERIs, three-center derivatives, coupled UHF CPHF
    responses, and point-charge embedding when running on Metal, accumulating
    and returning float64 gradients.

    Args:
        system: Target `MolecularSystem` in Bohr with ``spin >= 0``.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis.name, role="jkfit")`` when omitted.
        aux_basis_mp2: Optional MP2 auxiliary basis name or `BasisSet`. Reuses
            ``aux_basis`` when omitted or identical to ``aux_basis``.
        uhf_result: Optional converged `UHFResult`. Runs tight RI-UHF when
            omitted.
        integrals: Optional `RIIntegrals` matching the requested bases. Built
            autonomously when omitted.
        uhf_config: Optional `UHFConfig` used when ``uhf_result`` is omitted.
        initial_guess: Optional start for the SCF from `project_scf_guess` or
            `minao_scf_guess`. Cannot be combined with ``uhf_result``.
        keep_scf_result: Whether ``scf_result`` of the returned gradient holds the
            SCF state. It is off by default, because the state holds several AO
            matrices. Defaults to ``False``.
        ump2_config: Optional `RIUMP2Config` supplying ``frozen_core`` or
            ``n_frozen``.
        grad_config: Optional `RIUMP2GradientConfig` controlling the coupled
            spin-separated CPHF Z-vector tolerance, iteration limit, execution
            backend, and three-center ERI options.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs. When ``None``, defaults to
            ``1e-12``.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``. When ``None``, follows ``integrals.eri_precision``
            if ``integrals`` is supplied, or derives ``"fp32"`` on Metal and
            ``"fp64"`` on CPU otherwise.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``. When ``None``, defaults to ``"cpu"`` for
            prebuilt ``fp64`` integrals and follows the resolved gradient
            backend otherwise.
        backend: Execution backend selector, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.

    Returns:
        Frozen `RIUMP2GradientResult` with total gradient, forces, UHF and MP2
        correlation gradient components, energies, CPHF diagnostics, and
        optional MM gradients.

    Raises:
        ValueError: If inputs are invalid, ``point_charges`` conflicts with
            ``integrals``, direct ERI or backend options conflict with
            ``grad_config``, frozen-core configuration is invalid, orbitals are
            degenerate across frozen/active or HOMO/LUMO gaps, or SCF fails to
            converge.
        RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
            requested without an available Apple Silicon Metal GPU.
    """

    _refuse_guess_with_result(initial_guess, uhf_result, "uhf_result")
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    if uhf_config is not None and not isinstance(uhf_config, UHFConfig):
        msg = f"uhf_config must be a UHFConfig or None, got {type(uhf_config).__name__}"
        raise ValueError(msg)
    if ump2_config is not None and not isinstance(ump2_config, RIUMP2Config):
        msg = f"ump2_config must be an RIUMP2Config or None, got {type(ump2_config).__name__}"
        raise ValueError(msg)
    if grad_config is not None and not isinstance(grad_config, RIUMP2GradientConfig):
        msg = (
            "grad_config must be an RIUMP2GradientConfig or None, "
            f"got {type(grad_config).__name__}"
        )
        raise ValueError(msg)
    if integrals is not None and not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
        raise ValueError(msg)
    pc_field = _validate_point_charges_for_integrals(point_charges, integrals)

    m_cfg = RIUMP2Config() if ump2_config is None else ump2_config
    g_cfg = RIUMP2GradientConfig() if grad_config is None else grad_config
    backend_req = _merge_grad_backend_request(backend, g_cfg.backend)
    schwarz_val, schwarz_explicit = _merge_schwarz_tol_with_explicit(
        schwarz_tol,
        g_cfg.schwarz_tol,
    )
    eri_precision_req = _merge_eri_precision_request(eri_precision, g_cfg.eri_precision)
    eri_backend_req = _merge_eri_backend_request(eri_backend, g_cfg.eri_backend)

    orb_basis, scf_aux, mp2_aux_opt = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=aux_basis_mp2,
        spherical=spherical,
        allow_open_shell=True,
    )
    if integrals is not None and integrals.b_tensor_mp2 is not None and aux_basis_mp2 is None:
        msg = (
            "integrals contains a separate b_tensor_mp2 for split-aux MP2, "
            "pass matching aux_basis_mp2 explicitly"
        )
        raise ValueError(msg)
    split_aux = mp2_aux_opt is not None and mp2_aux_opt.shells != scf_aux.shells
    mp2_aux = mp2_aux_opt if split_aux and mp2_aux_opt is not None else scf_aux
    resolved_backend = resolve_grad_backend(
        backend_req,
        n_ao=orb_basis.n_ao,
        n_aux=max(scf_aux.n_ao, mp2_aux.n_ao),
    )
    eri_backend_eff, eri_precision_eff = _resolve_grad_eri_options(
        resolved_backend,
        eri_backend=eri_backend_req,
        eri_precision=eri_precision_req,
        integrals_eri_precision=None if integrals is None else integrals.eri_precision,
    )
    actual_eri_precision: EriPrecision = (
        "fp32" if (eri_backend_eff == "metal" and eri_precision_eff == "fp32") else "fp64"
    )
    scf_schwarz_tol, exp_int_schwarz_tol, exp_scf_schwarz_tol = _resolve_scf_schwarz_state(
        orb_basis,
        scf_aux,
        schwarz_val=schwarz_val,
        schwarz_explicit=schwarz_explicit,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_result=uhf_result,
    )
    scf_schwarz_active = scf_schwarz_tol > 0.0

    expected_e_nuc = _expected_nuclear_repulsion(system, pc_field)
    overlap_exact = compute_overlap_matrix(orb_basis)
    if integrals is not None:
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - expected_e_nuc) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)

    j2c_scf = compute_eri_2c_matrix(scf_aux)
    j2c_scf_sym = _symmetrize_matrix(j2c_scf)
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_for_grad(
            orb_basis,
            scf_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val if uhf_result is None else scf_schwarz_tol,
            precision=eri_precision_eff,
            backend=eri_backend_eff,
        )
        if scf_schwarz_active:
            apply_eri_3c_schwarz_mask(
                eri_3c_scf_raw,
                orb_basis,
                scf_aux,
                schwarz_tol=scf_schwarz_tol,
                in_place=True,
            )
        factor_scf, b_scf = _build_b_from_factor(
            j2c_scf_sym,
            factor_scf,
            eri_3c_scf_raw,
            lindep=lindep_val,
        )
        if uhf_result is None:
            kinetic = compute_kinetic_matrix(orb_basis)
            nuclear = compute_nuclear_matrix(
                system.atomic_numbers, system.positions_bohr, orb_basis
            )
            if pc_field is not None and pc_field.n_charges > 0:
                nuclear = nuclear + compute_point_charge_attraction(
                    pc_field,
                    orb_basis,
                    backend=backend_req,
                )
            ints_local = _make_local_ri_integrals(
                system,
                orb_basis,
                scf_aux,
                overlap=overlap_exact,
                kinetic=kinetic,
                nuclear=nuclear,
                b_scf=b_scf,
                nuclear_repulsion_energy=expected_e_nuc,
                point_charges=pc_field,
                eri_precision=actual_eri_precision,
                eri_schwarz_tol=scf_schwarz_tol,
            )
            uhf = _solve_uhf(ints_local, spin=system.spin, config=uhf_config, guess=initial_guess)
        else:
            uhf = uhf_result
    else:
        factor_scf = _verify_or_align_b_gauge(
            integrals.b_tensor,
            orb_basis,
            scf_aux,
            j2c_scf_sym,
            factor_scf,
            lindep=lindep_val,
            screen_tol=screen_tol,
            name="b_tensor",
            eri_precision=integrals.eri_precision,
            schwarz_tol=scf_schwarz_tol,
        )
        validate_integrals_identity(
            integrals,
            system=system,
            basis=orb_basis,
            aux_basis=scf_aux,
            point_charges=pc_field,
            expected_schwarz_tol=exp_int_schwarz_tol,
        )
        b_scf = integrals.b_tensor
        if factor_scf.has_dropped:
            eri_3c_scf_raw = compute_eri_3c_for_grad(
                orb_basis,
                scf_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                precision=eri_precision_eff,
                backend=eri_backend_eff,
            )
            if scf_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c_scf_raw,
                    orb_basis,
                    scf_aux,
                    schwarz_tol=scf_schwarz_tol,
                    in_place=True,
                )
        if uhf_result is None:
            uhf = _solve_uhf(integrals, spin=system.spin, config=uhf_config, guess=initial_guess)
        else:
            uhf = uhf_result

    c_a_raw, c_b_raw, eps_a, eps_b, fock_a, fock_b = _validate_uhf_result_for_gradient(
        uhf,
        system,
        orb_basis,
        overlap_exact,
        expected_e_nuc=expected_e_nuc,
        aux_basis=scf_aux,
        point_charges=pc_field,
        integrals=integrals,
        expected_schwarz_tol=exp_scf_schwarz_tol,
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_a_raw, c_b_raw)

    n_ao = orb_basis.n_ao
    n_mo = uhf.n_mo
    n_alpha = uhf.n_alpha
    n_beta = uhf.n_beta

    if m_cfg.frozen_core:
        n_frozen = sum(_CHEMCORE_ORBITALS[z] for z in system.atomic_numbers)
    else:
        n_frozen = m_cfg.n_frozen
    if n_frozen < 0 or n_frozen > n_beta:
        msg = f"n_frozen ({n_frozen}) must lie in [0, uhf.n_beta ({n_beta})]"
        raise ValueError(msg)

    n_oa = n_alpha - n_frozen
    n_ob = n_beta - n_frozen
    n_va = n_mo - n_alpha
    n_vb = n_mo - n_beta

    # Semicanonicalize frozen, active-occupied, and virtual blocks per spin channel.
    c_frz_a, eps_frz_a = _semicanonicalize_block(c_a_raw[:, :n_frozen], fock_a, "alpha frozen")
    c_act_a, eps_act_a = _semicanonicalize_block(
        c_a_raw[:, n_frozen:n_alpha], fock_a, "alpha active"
    )
    c_vir_a, eps_vir_a = _semicanonicalize_block(
        c_a_raw[:, n_alpha:n_mo], fock_a, "alpha virtual"
    )
    c_frz_b, eps_frz_b = _semicanonicalize_block(c_b_raw[:, :n_frozen], fock_b, "beta frozen")
    c_act_b, eps_act_b = _semicanonicalize_block(
        c_b_raw[:, n_frozen:n_beta], fock_b, "beta active"
    )
    c_vir_b, eps_vir_b = _semicanonicalize_block(
        c_b_raw[:, n_beta:n_mo], fock_b, "beta virtual"
    )

    if n_frozen > 0:
        if n_oa > 0:
            fa_couple_a = float(np.max(np.abs(c_frz_a.T @ fock_a @ c_act_a)))
            if not np.isfinite(fa_couple_a) or fa_couple_a > _FROZEN_COUPLE_TOL:
                msg = (
                    "alpha frozen and active occupied orbitals must decouple in Fock matrix "
                    f"(max |F_fa| = {fa_couple_a:.3e})"
                )
                raise ValueError(msg)
        if n_ob > 0:
            fa_couple_b = float(np.max(np.abs(c_frz_b.T @ fock_b @ c_act_b)))
            if not np.isfinite(fa_couple_b) or fa_couple_b > _FROZEN_COUPLE_TOL:
                msg = (
                    "beta frozen and active occupied orbitals must decouple in Fock matrix "
                    f"(max |F_fa| = {fa_couple_b:.3e})"
                )
                raise ValueError(msg)

    c_a = np.concatenate([c_frz_a, c_act_a, c_vir_a], axis=1)
    c_b = np.concatenate([c_frz_b, c_act_b, c_vir_b], axis=1)
    c_occ_a = np.ascontiguousarray(c_a[:, :n_alpha], dtype=np.float64)
    c_occ_b = np.ascontiguousarray(c_b[:, :n_beta], dtype=np.float64)
    eps_occ_a = np.concatenate([eps_frz_a, eps_act_a])
    eps_occ_b = np.concatenate([eps_frz_b, eps_act_b])

    # Build RI-UHF gradient component first.
    d_a = c_occ_a @ c_occ_a.T
    d_a = 0.5 * d_a + 0.5 * d_a.T
    w_a = (c_occ_a * eps_occ_a[None, :]) @ c_occ_a.T
    if n_beta > 0:
        d_b = c_occ_b @ c_occ_b.T
        d_b = 0.5 * d_b + 0.5 * d_b.T
        w_b = (c_occ_b * eps_occ_b[None, :]) @ c_occ_b.T
    else:
        d_b = np.zeros((n_ao, n_ao), dtype=np.float64)
        w_b = np.zeros((n_ao, n_ao), dtype=np.float64)
    d_tot = 0.5 * (d_a + d_b) + 0.5 * (d_a + d_b).T
    if uhf_result is not None:
        validate_supplied_density(d_a, uhf.density_matrix_alpha, "uhf_result.alpha")
        validate_supplied_density(d_b, uhf.density_matrix_beta, "uhf_result.beta")
        rebuilt_a, rebuilt_b = _rebuild_hf_focks(
            _core_hamiltonian(system, orb_basis, integrals, pc_field, "cpu"),
            b_scf, d_tot, c_occ_a, c_occ_b,
        )
        for spin, coeff, energies, rebuilt, stored, count in (
            ("alpha", c_a, eps_a, rebuilt_a, fock_a, n_alpha),
            ("beta", c_b, eps_b, rebuilt_b, fock_b, n_beta),
        ):
            validate_supplied_fock(
                coeff, energies, rebuilt, stored, f"uhf_result.{spin}",
                is_fp32=uhf.backend_used == "mlx_fp32" or actual_eri_precision == "fp32",
                semicanonical_blocks=(n_frozen, count),
            )
        del rebuilt_a, rebuilt_b, rebuilt
    w_uhf = w_a + w_b
    w_uhf = 0.5 * w_uhf + 0.5 * w_uhf.T
    if dropped_ao is not None:
        w_uhf = w_uhf + dropped_ao.uhf_delta_w(fock_a, d_a, fock_b, d_b)
        w_uhf = 0.5 * w_uhf + 0.5 * w_uhf.T

    _admission.admit(
        additional_bytes=_scf_density_bytes(orb_basis.n_ao, factor_scf, n_alpha, n_beta)
    )
    gamma_3c_uhf, gamma_2c_uhf = _build_uhf_2e_densities(
        b_scf,
        factor_scf,
        c_occ_a,
        c_occ_b,
        d_tot,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )
    g_nuc = nuclear_repulsion_gradient(system)
    g_1e_uhf = contract_1e_gradients(system, orb_basis, d_tot, w_uhf)
    mm_grad_scf: np.ndarray | None = None
    if pc_field is not None:
        g_nuc_mm_qm, g_nuc_mm_mm = nuclear_mm_repulsion_gradients(system, pc_field)
        g_el_mm_qm, g_el_mm_mm = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            d_tot,
            backend=backend_req,
        )
        g_nuc = g_nuc + g_nuc_mm_qm
        g_1e_uhf = g_1e_uhf + g_el_mm_qm
        mm_grad_scf = g_nuc_mm_mm + g_el_mm_mm

    g_2e_uhf = _contract_eri_3c_gradient_with_schwarz(
        orb_basis,
        scf_aux,
        gamma_3c_uhf,
        pair_screen_tol=screen_tol,
        schwarz_tol=scf_schwarz_tol,
        apply_schwarz=scf_schwarz_active,
        n_atoms=system.n_atoms,
        backend=resolved_backend,
        in_place=True,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c_uhf, n_atoms=system.n_atoms)
    del gamma_3c_uhf, gamma_2c_uhf
    uhf_grad = g_nuc + g_1e_uhf + g_2e_uhf

    has_aa = n_oa >= 2 and n_va >= 2
    has_bb = n_ob >= 2 and n_vb >= 2
    has_ab = n_oa >= 1 and n_ob >= 1 and n_va >= 1 and n_vb >= 1

    if not (has_aa or has_bb or has_ab):
        zero_corr = np.zeros((system.n_atoms, 3), dtype=np.float64)
        return RIUMP2GradientResult(
            gradient=uhf_grad,
            forces=-uhf_grad,
            uhf_gradient=uhf_grad,
            mp2_correlation_gradient=zero_corr,
            total_energy=float(uhf.total_energy),
            uhf_energy=float(uhf.total_energy),
            correlation_energy=0.0,
            same_spin_energy=0.0,
            opposite_spin_energy=0.0,
            n_frozen=n_frozen,
            s_squared=float(uhf.s_squared),
            cphf_converged=True,
            cphf_iterations=0,
            cphf_residual=0.0,
            mm_gradient=mm_grad_scf,
            mm_forces=None if mm_grad_scf is None else -mm_grad_scf,
            scf_result=uhf if keep_scf_result else None,
        )

    # Validate non-degenerate energy gaps across HOMO/LUMO and frozen/active blocks.
    if (
        n_alpha > 0
        and n_va > 0
        and float(np.min(eps_vir_a)) - float(np.max(eps_occ_a)) <= _FROZEN_ACTIVE_GAP_TOL
    ):
        msg = (
            "RI-UMP2 gradient requires strictly positive alpha virtual-occupied "
            "energy denominators"
        )
        raise ValueError(msg)
    if (
        n_beta > 0
        and n_vb > 0
        and float(np.min(eps_vir_b)) - float(np.max(eps_occ_b)) <= _FROZEN_ACTIVE_GAP_TOL
    ):
        msg = (
            "RI-UMP2 gradient requires strictly positive beta virtual-occupied "
            "energy denominators"
        )
        raise ValueError(msg)
    if n_frozen > 0:
        if n_oa > 0:
            gap_a = float(np.min(np.abs(eps_act_a[None, :] - eps_frz_a[:, None])))
            if gap_a < _FROZEN_ACTIVE_GAP_TOL:
                msg = (
                    "alpha frozen and active occupied orbitals are nearly degenerate "
                    f"(min |eps_act - eps_frz| = {gap_a:.3e} Ha)"
                )
                raise ValueError(msg)
        if n_ob > 0:
            gap_b = float(np.min(np.abs(eps_act_b[None, :] - eps_frz_b[:, None])))
            if gap_b < _FROZEN_ACTIVE_GAP_TOL:
                msg = (
                    "beta frozen and active occupied orbitals are nearly degenerate "
                    f"(min |eps_act - eps_frz| = {gap_b:.3e} Ha)"
                )
                raise ValueError(msg)

    # Factorize MP2 auxiliary metric and obtain B_mp2.
    mp2_schwarz_tol, exp_int_mp2_schwarz_tol = _resolve_mp2_schwarz_state(
        orb_basis,
        mp2_aux,
        split_aux=split_aux,
        schwarz_val=schwarz_val,
        schwarz_explicit=schwarz_explicit,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_schwarz_tol=scf_schwarz_tol,
    )
    mp2_schwarz_active = mp2_schwarz_tol > 0.0
    if split_aux:
        j2c_mp2 = compute_eri_2c_matrix(mp2_aux)
        j2c_mp2_sym = _symmetrize_matrix(j2c_mp2)
        factor_mp2 = _factorize_metric_2c(j2c_mp2_sym, lindep=lindep_val)
        eri_3c_mp2_raw: np.ndarray | None = None
        if integrals is not None and integrals.b_tensor_mp2 is not None:
            factor_mp2 = _verify_or_align_b_gauge(
                integrals.b_tensor_mp2,
                orb_basis,
                mp2_aux,
                j2c_mp2_sym,
                factor_mp2,
                lindep=lindep_val,
                screen_tol=screen_tol,
                name="b_tensor_mp2",
                eri_precision=integrals.eri_precision,
                schwarz_tol=mp2_schwarz_tol,
            )
            validate_integrals_identity(
                integrals,
                aux_basis_mp2=mp2_aux,
                check_embedding=False,
                expected_schwarz_tol_mp2=exp_int_mp2_schwarz_tol,
            )
            b_mp2 = integrals.b_tensor_mp2
            if factor_mp2.has_dropped:
                eri_3c_mp2_raw = compute_eri_3c_for_grad(
                    orb_basis,
                    mp2_aux,
                    pair_screen_tol=screen_tol,
                    schwarz_tol=mp2_schwarz_tol,
                    precision=eri_precision_eff,
                    backend=eri_backend_eff,
                )
                if mp2_schwarz_active:
                    apply_eri_3c_schwarz_mask(
                        eri_3c_mp2_raw,
                        orb_basis,
                        mp2_aux,
                        schwarz_tol=mp2_schwarz_tol,
                        in_place=True,
                    )
        else:
            eri_3c_mp2_raw = compute_eri_3c_for_grad(
                orb_basis,
                mp2_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=(
                    schwarz_val
                    if (integrals is None and uhf_result is None)
                    else mp2_schwarz_tol
                ),
                precision=eri_precision_eff,
                backend=eri_backend_eff,
            )
            if mp2_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c_mp2_raw,
                    orb_basis,
                    mp2_aux,
                    schwarz_tol=mp2_schwarz_tol,
                    in_place=True,
                )
            factor_mp2, b_mp2 = _build_b_from_factor(
                j2c_mp2_sym,
                factor_mp2,
                eri_3c_mp2_raw,
                lindep=lindep_val,
            )
    else:
        if integrals is not None and integrals.b_tensor_mp2 is not None:
            factor_mp2 = _verify_or_align_b_gauge(
                integrals.b_tensor_mp2,
                orb_basis,
                mp2_aux,
                j2c_scf_sym,
                factor_scf,
                lindep=lindep_val,
                screen_tol=screen_tol,
                name="b_tensor_mp2",
                eri_precision=integrals.eri_precision,
                schwarz_tol=mp2_schwarz_tol,
            )
            validate_integrals_identity(
                integrals,
                aux_basis_mp2=mp2_aux,
                check_embedding=False,
                expected_schwarz_tol_mp2=exp_int_mp2_schwarz_tol,
            )
            b_mp2 = integrals.b_tensor_mp2
            eri_3c_mp2_raw = (
                eri_3c_scf_raw
                if eri_3c_scf_raw is not None
                else (
                    compute_eri_3c_for_grad(
                        orb_basis,
                        mp2_aux,
                        pair_screen_tol=screen_tol,
                        schwarz_tol=mp2_schwarz_tol,
                        precision=eri_precision_eff,
                        backend=eri_backend_eff,
                    )
                    if factor_mp2.has_dropped
                    else None
                )
            )
            if (
                eri_3c_mp2_raw is not None
                and eri_3c_mp2_raw is not eri_3c_scf_raw
                and mp2_schwarz_active
            ):
                apply_eri_3c_schwarz_mask(
                    eri_3c_mp2_raw,
                    orb_basis,
                    mp2_aux,
                    schwarz_tol=mp2_schwarz_tol,
                    in_place=True,
                )
        else:
            factor_mp2 = factor_scf
            b_mp2 = b_scf
            eri_3c_mp2_raw = eri_3c_scf_raw

    n_eff_mp2 = factor_mp2.n_eff
    n_aux_mp2 = factor_mp2.n_aux
    need_a = has_aa or has_ab
    need_b = has_bb or has_ab
    _admission.admit(
        additional_bytes=_mp2_amplitude_bytes(b_scf, n_mo, factor_mp2, (n_oa, n_va), (n_ob, n_vb))
    )

    b_iap_a = (
        _build_spin_b_iap(b_mp2, c_act_a, c_vir_a)
        if need_a
        else np.zeros((n_oa, n_va, n_eff_mp2), dtype=np.float64)
    )
    b_iap_b = (
        _build_spin_b_iap(b_mp2, c_act_b, c_vir_b)
        if need_b
        else np.zeros((n_ob, n_vb, n_eff_mp2), dtype=np.float64)
    )
    b_iap_a_2d = b_iap_a.reshape(n_oa * n_va, n_eff_mp2)
    b_iap_b_2d = b_iap_b.reshape(n_ob * n_vb, n_eff_mp2)

    p2_act_a = np.zeros((n_oa, n_oa), dtype=np.float64)
    p2_vir_a = np.zeros((n_va, n_va), dtype=np.float64)
    p2_act_b = np.zeros((n_ob, n_ob), dtype=np.float64)
    p2_vir_b = np.zeros((n_vb, n_vb), dtype=np.float64)
    gamma_iap_a = np.zeros((n_oa, n_va, n_eff_mp2), dtype=np.float64)
    gamma_iap_b = np.zeros((n_ob, n_vb, n_eff_mp2), dtype=np.float64)

    q_v_drop_a: np.ndarray | None = None
    q_w_drop_a: np.ndarray | None = None
    q_v_drop_b: np.ndarray | None = None
    q_w_drop_b: np.ndarray | None = None
    if factor_mp2.has_dropped:
        assert eri_3c_mp2_raw is not None and factor_mp2.evecs_drop is not None
        n_drop = factor_mp2.evecs_drop.shape[1]
        if need_a:
            e_iap_a_raw = _build_spin_b_iap(eri_3c_mp2_raw, c_act_a, c_vir_a)
            q_v_drop_a = (e_iap_a_raw.reshape(-1, n_aux_mp2) @ factor_mp2.evecs_drop).reshape(
                n_oa * n_va, n_drop
            )
            q_w_drop_a = np.zeros((n_oa, n_va, n_drop), dtype=np.float64)
        if need_b:
            e_iap_b_raw = _build_spin_b_iap(eri_3c_mp2_raw, c_act_b, c_vir_b)
            q_v_drop_b = (e_iap_b_raw.reshape(-1, n_aux_mp2) @ factor_mp2.evecs_drop).reshape(
                n_ob * n_vb, n_drop
            )
            q_w_drop_b = np.zeros((n_ob, n_vb, n_drop), dtype=np.float64)

    e_aa = 0.0
    if has_aa:
        for i in range(n_oa):
            i_flat = b_iap_a[i] @ b_iap_a_2d.T
            i_slice = i_flat.reshape(n_va, n_oa, n_va).transpose(1, 0, 2)
            asym = i_slice - i_slice.transpose(0, 2, 1)
            denom = (
                eps_act_a[i]
                + eps_act_a[:, None, None]
                - eps_vir_a[None, :, None]
                - eps_vir_a[None, None, :]
            )
            t_aa_i = asym / denom
            e_aa += 0.25 * float(np.sum(asym * t_aa_i))

            t_act_2d = t_aa_i.reshape(n_oa, n_va * n_va)
            p2_act_a -= 0.5 * (t_act_2d @ t_act_2d.T)
            t_vir_2d = t_aa_i.transpose(1, 0, 2).reshape(n_va, n_oa * n_va)
            p2_vir_a += 0.5 * (t_vir_2d @ t_vir_2d.T)
            gamma_iap_a[i] += t_vir_2d @ b_iap_a_2d
            if q_v_drop_a is not None and q_w_drop_a is not None:
                q_w_drop_a[i] += t_vir_2d @ q_v_drop_a

    e_bb = 0.0
    if has_bb:
        for j in range(n_ob):
            j_flat = b_iap_b[j] @ b_iap_b_2d.T
            j_slice = j_flat.reshape(n_vb, n_ob, n_vb).transpose(1, 0, 2)
            asym = j_slice - j_slice.transpose(0, 2, 1)
            denom = (
                eps_act_b[j]
                + eps_act_b[:, None, None]
                - eps_vir_b[None, :, None]
                - eps_vir_b[None, None, :]
            )
            t_bb_j = asym / denom
            e_bb += 0.25 * float(np.sum(asym * t_bb_j))

            t_act_2d = t_bb_j.reshape(n_ob, n_vb * n_vb)
            p2_act_b -= 0.5 * (t_act_2d @ t_act_2d.T)
            t_vir_2d = t_bb_j.transpose(1, 0, 2).reshape(n_vb, n_ob * n_vb)
            p2_vir_b += 0.5 * (t_vir_2d @ t_vir_2d.T)
            gamma_iap_b[j] += t_vir_2d @ b_iap_b_2d
            if q_v_drop_b is not None and q_w_drop_b is not None:
                q_w_drop_b[j] += t_vir_2d @ q_v_drop_b

    e_os = 0.0
    if has_ab:
        # First pass over alpha occupied index i: E_os, P2_act_b, P2_vir_a, P2_vir_b, Gamma_a.
        for i in range(n_oa):
            i_flat = b_iap_a[i] @ b_iap_b_2d.T
            i_slice = i_flat.reshape(n_va, n_ob, n_vb).transpose(1, 0, 2)
            denom = (
                eps_act_a[i]
                + eps_act_b[:, None, None]
                - eps_vir_a[None, :, None]
                - eps_vir_b[None, None, :]
            )
            t_ab_i = i_slice / denom
            e_os += float(np.sum(i_slice * t_ab_i))

            t_ob_2d = t_ab_i.reshape(n_ob, n_va * n_vb)
            p2_act_b -= t_ob_2d @ t_ob_2d.T
            t_va_2d = t_ab_i.transpose(1, 0, 2).reshape(n_va, n_ob * n_vb)
            p2_vir_a += t_va_2d @ t_va_2d.T
            t_vb_2d = t_ab_i.transpose(2, 0, 1).reshape(n_vb, n_ob * n_va)
            p2_vir_b += t_vb_2d @ t_vb_2d.T
            gamma_iap_a[i] += t_va_2d @ b_iap_b_2d
            if q_v_drop_b is not None and q_w_drop_a is not None:
                q_w_drop_a[i] += t_va_2d @ q_v_drop_b

        # Second pass over beta occupied index j: P2_act_a and Gamma_b.
        for j in range(n_ob):
            j_flat = b_iap_b[j] @ b_iap_a_2d.T
            j_slice = j_flat.reshape(n_vb, n_oa, n_va).transpose(1, 2, 0)
            denom = (
                eps_act_a[:, None, None]
                + eps_act_b[j]
                - eps_vir_a[None, :, None]
                - eps_vir_b[None, None, :]
            )
            t_ab_j = j_slice / denom
            t_oa_2d = t_ab_j.reshape(n_oa, n_va * n_vb)
            p2_act_a -= t_oa_2d @ t_oa_2d.T
            t_vb_oa_2d = t_ab_j.transpose(2, 0, 1).reshape(n_vb, n_oa * n_va)
            gamma_iap_b[j] += t_vb_oa_2d @ b_iap_a_2d
            if q_v_drop_a is not None and q_w_drop_b is not None:
                q_w_drop_b[j] += t_vb_oa_2d @ q_v_drop_a

    p2_act_a = 0.5 * p2_act_a + 0.5 * p2_act_a.T
    p2_vir_a = 0.5 * p2_vir_a + 0.5 * p2_vir_a.T
    p2_act_b = 0.5 * p2_act_b + 0.5 * p2_act_b.T
    p2_vir_b = 0.5 * p2_vir_b + 0.5 * p2_vir_b.T
    e_ss = e_aa + e_bb
    e_corr = e_ss + e_os
    e_gamma = 0.5 * (
        float(np.sum(gamma_iap_a * b_iap_a)) + float(np.sum(gamma_iap_b * b_iap_b))
    )
    if not np.isfinite(e_gamma) or abs(e_gamma - e_corr) > 1e-10 * max(1.0, abs(e_corr)):
        msg = (
            "RI-UMP2 non-separable density energy invariant failed "
            f"(0.5 * sum(Gamma * B) = {e_gamma:.12f}, E_corr = {e_corr:.12f})"
        )
        raise ValueError(msg)

    # Build spin-separated AO-MO intermediates X_a, Y_a, X_b, Y_b in bounded P-chunks.
    gamma_pia_a = np.ascontiguousarray(gamma_iap_a.transpose(2, 0, 1))
    gamma_pia_b = np.ascontiguousarray(gamma_iap_b.transpose(2, 0, 1))
    x_ao_act_a = np.zeros((n_ao, n_oa), dtype=np.float64)
    y_ao_vir_a = np.zeros((n_ao, n_va), dtype=np.float64)
    x_ao_act_b = np.zeros((n_ao, n_ob), dtype=np.float64)
    y_ao_vir_b = np.zeros((n_ao, n_vb), dtype=np.float64)
    p_blk = max(1, min(n_eff_mp2, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_mo)))
    for p0 in range(0, n_eff_mp2, p_blk):
        p1 = min(n_eff_mp2, p0 + p_blk)
        bp = p1 - p0
        b_blk_2d = b_mp2[p0:p1].reshape(bp * n_ao, n_ao)
        if need_a:
            ga_blk = gamma_pia_a[p0:p1]
            b_pua_a = (b_blk_2d @ c_vir_a).reshape(bp, n_ao, n_va)
            b_pui_a = (b_blk_2d @ c_act_a).reshape(bp, n_ao, n_oa)
            x_ao_act_a += 2.0 * np.einsum("pua,pia->ui", b_pua_a, ga_blk)
            y_ao_vir_a += 2.0 * np.einsum("pui,pia->ua", b_pui_a, ga_blk)
        if need_b:
            gb_blk = gamma_pia_b[p0:p1]
            b_pua_b = (b_blk_2d @ c_vir_b).reshape(bp, n_ao, n_vb)
            b_pui_b = (b_blk_2d @ c_act_b).reshape(bp, n_ao, n_ob)
            x_ao_act_b += 2.0 * np.einsum("pua,pia->ui", b_pua_b, gb_blk)
            y_ao_vir_b += 2.0 * np.einsum("pui,pia->ua", b_pui_b, gb_blk)

    x_mo_act_a = c_a.T @ x_ao_act_a
    y_mo_vir_a = c_a.T @ y_ao_vir_a
    x_mo_act_b = c_b.T @ x_ao_act_b
    y_mo_vir_b = c_b.T @ y_ao_vir_b

    # Assemble unrelaxed spin-separated MO 1-RDMs P^(2)_a and P^(2)_b.
    p2_mo_a = np.zeros((n_mo, n_mo), dtype=np.float64)
    p2_mo_b = np.zeros((n_mo, n_mo), dtype=np.float64)
    if n_oa > 0:
        p2_mo_a[n_frozen:n_alpha, n_frozen:n_alpha] = p2_act_a
    if n_va > 0:
        p2_mo_a[n_alpha:n_mo, n_alpha:n_mo] = p2_vir_a
    if n_ob > 0:
        p2_mo_b[n_frozen:n_beta, n_frozen:n_beta] = p2_act_b
    if n_vb > 0:
        p2_mo_b[n_beta:n_mo, n_beta:n_mo] = p2_vir_b
    if n_frozen > 0:
        if n_oa > 0:
            p2_fa_a = x_mo_act_a[:n_frozen, :] / (2.0 * (eps_act_a[None, :] - eps_frz_a[:, None]))
            p2_mo_a[:n_frozen, n_frozen:n_alpha] = p2_fa_a
            p2_mo_a[n_frozen:n_alpha, :n_frozen] = p2_fa_a.T
        if n_ob > 0:
            p2_fa_b = x_mo_act_b[:n_frozen, :] / (2.0 * (eps_act_b[None, :] - eps_frz_b[:, None]))
            p2_mo_b[:n_frozen, n_frozen:n_beta] = p2_fa_b
            p2_mo_b[n_frozen:n_beta, :n_frozen] = p2_fa_b.T

    p2_unrel_a_ao = c_a @ p2_mo_a @ c_a.T
    p2_unrel_a_ao = 0.5 * p2_unrel_a_ao + 0.5 * p2_unrel_a_ao.T
    p2_unrel_b_ao = c_b @ p2_mo_b @ c_b.T
    p2_unrel_b_ao = 0.5 * p2_unrel_b_ao + 0.5 * p2_unrel_b_ao.T

    # Build spin-separated virtual-occupied Lagrangians, solve CPHF, and compute response.
    with ExitStack() as cphf_stack:
        cphf_op = (
            cphf_stack.enter_context(OpenShellCPHFMetalOperator(b_scf))
            if resolved_backend == "metal"
            else None
        )
        spin_op = (
            None
            if cphf_op is not None
            else cphf_stack.enter_context(_open_spin_response_executor(b_scf))
        )
        g_unrel_a, g_unrel_b = _ri_uhf_jk_response(
            b_scf,
            p2_unrel_a_ao,
            p2_unrel_b_ao,
            backend=resolved_backend,
            metal_op=cphf_op,
            cpu_op=spin_op,
        )
        lag_vo_a = np.zeros((n_va, n_alpha), dtype=np.float64)
        if n_va > 0 and n_alpha > 0:
            lag_vo_a = 2.0 * (c_vir_a.T @ g_unrel_a @ c_occ_a) - y_mo_vir_a[:n_alpha, :].T
            if n_oa > 0:
                lag_vo_a[:, n_frozen:n_alpha] += x_mo_act_a[n_alpha:n_mo, :]
        lag_vo_b = np.zeros((n_vb, n_beta), dtype=np.float64)
        if n_vb > 0 and n_beta > 0:
            lag_vo_b = 2.0 * (c_vir_b.T @ g_unrel_b @ c_occ_b) - y_mo_vir_b[:n_beta, :].T
            if n_ob > 0:
                lag_vo_b[:, n_frozen:n_beta] += x_mo_act_b[n_beta:n_mo, :]

        z_vo_a, z_vo_b, cphf_converged, cphf_iters, cphf_res = _solve_uhf_cphf_zvector(
            b_scf,
            c_occ_a,
            c_vir_a,
            eps_occ_a,
            eps_vir_a,
            c_occ_b,
            c_vir_b,
            eps_occ_b,
            eps_vir_b,
            lag_vo_a,
            lag_vo_b,
            tol=g_cfg.cphf_tol,
            max_iter=g_cfg.cphf_max_iter,
            backend=resolved_backend,
            metal_op=cphf_op,
            cpu_op=spin_op,
        )

        # Complete relaxed spin-separated 1-RDMs P_rel_a and P_rel_b.
        if n_va > 0 and n_alpha > 0:
            p2_mo_a[n_alpha:n_mo, :n_alpha] = 0.5 * z_vo_a
            p2_mo_a[:n_alpha, n_alpha:n_mo] = 0.5 * z_vo_a.T
        if n_vb > 0 and n_beta > 0:
            p2_mo_b[n_beta:n_mo, :n_beta] = 0.5 * z_vo_b
            p2_mo_b[:n_beta, n_beta:n_mo] = 0.5 * z_vo_b.T
        p_rel_a_ao = c_a @ p2_mo_a @ c_a.T
        p_rel_a_ao = 0.5 * p_rel_a_ao + 0.5 * p_rel_a_ao.T
        p_rel_b_ao = c_b @ p2_mo_b @ c_b.T
        p_rel_b_ao = 0.5 * p_rel_b_ao + 0.5 * p_rel_b_ao.T
        p_rel_tot_ao = 0.5 * (p_rel_a_ao + p_rel_b_ao) + 0.5 * (p_rel_a_ao + p_rel_b_ao).T

        # Build spin-separated MP2 energy-weighted density matrices W^(2)_a and W^(2)_b.
        g_p_rel_a_ao, g_p_rel_b_ao = _ri_uhf_jk_response(
            b_scf,
            p_rel_a_ao,
            p_rel_b_ao,
            backend=resolved_backend,
            metal_op=cphf_op,
            cpu_op=spin_op,
        )

    w2_mo_a = np.zeros((n_mo, n_mo), dtype=np.float64)
    if n_oa > 0:
        w_act_a = p2_act_a * eps_act_a[:, None] + 0.5 * x_mo_act_a[n_frozen:n_alpha, :]
        w2_mo_a[n_frozen:n_alpha, n_frozen:n_alpha] = 0.5 * w_act_a + 0.5 * w_act_a.T
    if n_frozen > 0 and n_oa > 0:
        w_fa_a = p2_mo_a[:n_frozen, n_frozen:n_alpha] * eps_act_a[None, :]
        w2_mo_a[:n_frozen, n_frozen:n_alpha] = w_fa_a
        w2_mo_a[n_frozen:n_alpha, :n_frozen] = w_fa_a.T
    if n_va > 0:
        w_vir_a = p2_vir_a * eps_vir_a[:, None] + 0.5 * y_mo_vir_a[n_alpha:n_mo, :]
        w2_mo_a[n_alpha:n_mo, n_alpha:n_mo] = 0.5 * w_vir_a + 0.5 * w_vir_a.T
    if n_va > 0 and n_alpha > 0:
        w_vo_a = 0.5 * (z_vo_a * eps_occ_a[None, :] + y_mo_vir_a[:n_alpha, :].T)
        w2_mo_a[n_alpha:n_mo, :n_alpha] = w_vo_a
        w2_mo_a[:n_alpha, n_alpha:n_mo] = w_vo_a.T
    if n_alpha > 0:
        w_oo_resp_a = c_occ_a.T @ g_p_rel_a_ao @ c_occ_a
        w2_mo_a[:n_alpha, :n_alpha] += 0.5 * w_oo_resp_a + 0.5 * w_oo_resp_a.T

    w2_mo_b = np.zeros((n_mo, n_mo), dtype=np.float64)
    if n_ob > 0:
        w_act_b = p2_act_b * eps_act_b[:, None] + 0.5 * x_mo_act_b[n_frozen:n_beta, :]
        w2_mo_b[n_frozen:n_beta, n_frozen:n_beta] = 0.5 * w_act_b + 0.5 * w_act_b.T
    if n_frozen > 0 and n_ob > 0:
        w_fa_b = p2_mo_b[:n_frozen, n_frozen:n_beta] * eps_act_b[None, :]
        w2_mo_b[:n_frozen, n_frozen:n_beta] = w_fa_b
        w2_mo_b[n_frozen:n_beta, :n_frozen] = w_fa_b.T
    if n_vb > 0:
        w_vir_b = p2_vir_b * eps_vir_b[:, None] + 0.5 * y_mo_vir_b[n_beta:n_mo, :]
        w2_mo_b[n_beta:n_mo, n_beta:n_mo] = 0.5 * w_vir_b + 0.5 * w_vir_b.T
    if n_vb > 0 and n_beta > 0:
        w_vo_b = 0.5 * (z_vo_b * eps_occ_b[None, :] + y_mo_vir_b[:n_beta, :].T)
        w2_mo_b[n_beta:n_mo, :n_beta] = w_vo_b
        w2_mo_b[:n_beta, n_beta:n_mo] = w_vo_b.T
    if n_beta > 0:
        w_oo_resp_b = c_occ_b.T @ g_p_rel_b_ao @ c_occ_b
        w2_mo_b[:n_beta, :n_beta] += 0.5 * w_oo_resp_b + 0.5 * w_oo_resp_b.T

    w2_ao = (c_a @ w2_mo_a @ c_a.T) + (c_b @ w2_mo_b @ c_b.T)
    if dropped_ao is not None:
        w2_ao = w2_ao + dropped_ao.ump2_delta_w(
            fock_a,
            fock_b,
            p_rel_a_ao,
            p_rel_b_ao,
            g_p_rel_a_ao,
            g_p_rel_b_ao,
            d_a,
            d_b,
            x_ao_act_a,
            c_act_a,
            y_ao_vir_a,
            c_vir_a,
            x_ao_act_b,
            c_act_b,
            y_ao_vir_b,
            c_vir_b,
        )
    w2_ao = 0.5 * w2_ao + 0.5 * w2_ao.T

    # Non-separable MP2 3-center and 2-center auxiliary densities on mp2_aux.
    _admission.admit(
        additional_bytes=_mp2_density_bytes(
            n_ao, factor_mp2, factor_scf, (n_alpha, n_beta), (n_oa, n_va), (n_ob, n_vb)
        )
    )
    gamma_3c_mp2 = np.zeros((n_aux_mp2, n_ao, n_ao), dtype=np.float64)
    gamma_2c_mp2 = np.zeros((n_aux_mp2, n_aux_mp2), dtype=np.float64)
    drop_num = (
        np.zeros((n_eff_mp2, factor_mp2.evecs_drop.shape[1]), dtype=np.float64)
        if factor_mp2.has_dropped and factor_mp2.evecs_drop is not None
        else None
    )

    for need_s, n_os, n_vs, c_act_s, c_vir_s, b_iap_s, gamma_pia_s, qv_s, qw_s in (
        (need_a, n_oa, n_va, c_act_a, c_vir_a, b_iap_a, gamma_pia_a, q_v_drop_a, q_w_drop_a),
        (need_b, n_ob, n_vb, c_act_b, c_vir_b, b_iap_b, gamma_pia_b, q_v_drop_b, q_w_drop_b),
    ):
        if not need_s:
            continue
        tilde_gamma_2d = factor_mp2.apply_inv_sqrt_t(gamma_pia_s.reshape(n_eff_mp2, n_os * n_vs))
        tilde_gamma = tilde_gamma_2d.reshape(n_aux_mp2, n_os, n_vs)
        b_pia_2d = np.ascontiguousarray(b_iap_s.transpose(2, 0, 1)).reshape(
            n_eff_mp2, n_os * n_vs
        )
        tilde_b_2d = factor_mp2.apply_inv_sqrt_t(b_pia_2d)

        p_blk_mp2 = max(1, min(n_aux_mp2, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_os)))
        for p0 in range(0, n_aux_mp2, p_blk_mp2):
            p1 = min(n_aux_mp2, p0 + p_blk_mp2)
            bp = p1 - p0
            tg_v = (tilde_gamma[p0:p1].reshape(bp * n_os, n_vs) @ c_vir_s.T).reshape(
                bp, n_os, n_ao
            )
            blk_uv = np.einsum("ui,piv->puv", c_act_s, tg_v)
            gamma_3c_mp2[p0:p1] += blk_uv + blk_uv.transpose(0, 2, 1)

        gb_2c = tilde_gamma_2d @ tilde_b_2d.T
        gamma_2c_mp2 += 0.5 * gb_2c + 0.5 * gb_2c.T

        if drop_num is not None:
            assert (
                factor_mp2.evals_keep is not None
                and qv_s is not None
                and qw_s is not None
            )
            inv_sqrt_k = 1.0 / np.sqrt(factor_mp2.evals_keep)
            c_v_keep = b_pia_2d * inv_sqrt_k[:, None]
            c_w_keep = gamma_pia_s.reshape(n_eff_mp2, -1) * inv_sqrt_k[:, None]
            qw_2d = qw_s.reshape(n_os * n_vs, -1)
            drop_num += 0.5 * (c_v_keep @ qw_2d + c_w_keep @ qv_s)

    if drop_num is not None:
        assert (
            factor_mp2.evals_keep is not None
            and factor_mp2.evecs_keep is not None
            and factor_mp2.evals_drop is not None
            and factor_mp2.evecs_drop is not None
        )
        gap = factor_mp2.evals_keep[:, None] - factor_mp2.evals_drop[None, :]
        a_mat = np.where(
            gap > _EIGH_GAP_TOL,
            drop_num / np.where(gap > _EIGH_GAP_TOL, gap, 1.0),
            0.0,
        )
        cross = factor_mp2.evecs_keep @ a_mat @ factor_mp2.evecs_drop.T
        gamma_2c_mp2 -= cross + cross.T
        gamma_2c_mp2 = 0.5 * gamma_2c_mp2 + 0.5 * gamma_2c_mp2.T

    # Separable RI-JK response densities on scf_aux for (P_rel_a_ao, P_rel_b_ao).
    gamma_3c_scf_mp2, gamma_2c_scf_mp2 = _build_ump2_separable_scf_densities(
        b_scf,
        factor_scf,
        c_occ_a,
        c_occ_b,
        d_tot,
        p_rel_a_ao,
        p_rel_b_ao,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )

    # Contract MP2 correlation gradient components.
    g_1e_mp2 = contract_1e_gradients(system, orb_basis, p_rel_tot_ao, w2_ao)
    mm_grad: np.ndarray | None = mm_grad_scf
    if pc_field is not None:
        g_el_mm_qm_mp2, g_el_mm_mm_mp2 = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            p_rel_tot_ao,
            backend=backend_req,
        )
        g_1e_mp2 = g_1e_mp2 + g_el_mm_qm_mp2
        assert mm_grad is not None
        mm_grad = mm_grad + g_el_mm_mm_mp2

    if split_aux:
        g_2e_mp2 = (
            _contract_eri_3c_gradient_with_schwarz(
                orb_basis,
                scf_aux,
                gamma_3c_scf_mp2,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                apply_schwarz=scf_schwarz_active,
                n_atoms=system.n_atoms,
                backend=resolved_backend,
                in_place=True,
            )
            - contract_eri_2c_gradient(scf_aux, gamma_2c_scf_mp2, n_atoms=system.n_atoms)
            + _contract_eri_3c_gradient_with_schwarz(
                orb_basis,
                mp2_aux,
                gamma_3c_mp2,
                pair_screen_tol=screen_tol,
                schwarz_tol=mp2_schwarz_tol,
                apply_schwarz=mp2_schwarz_active,
                n_atoms=system.n_atoms,
                backend=resolved_backend,
                in_place=True,
            )
            - contract_eri_2c_gradient(mp2_aux, gamma_2c_mp2, n_atoms=system.n_atoms)
        )
    else:
        gamma_3c_scf_mp2 += gamma_3c_mp2
        gamma_2c_scf_mp2 += gamma_2c_mp2
        del gamma_3c_mp2, gamma_2c_mp2
        g_2e_mp2 = _contract_eri_3c_gradient_with_schwarz(
            orb_basis,
            scf_aux,
            gamma_3c_scf_mp2,
            pair_screen_tol=screen_tol,
            schwarz_tol=scf_schwarz_tol,
            apply_schwarz=scf_schwarz_active,
            n_atoms=system.n_atoms,
            backend=resolved_backend,
            in_place=True,
        ) - contract_eri_2c_gradient(
            scf_aux,
            gamma_2c_scf_mp2,
            n_atoms=system.n_atoms,
        )

    mp2_corr_grad = g_1e_mp2 + g_2e_mp2
    total_grad = uhf_grad + mp2_corr_grad

    return RIUMP2GradientResult(
        gradient=total_grad,
        forces=-total_grad,
        uhf_gradient=uhf_grad,
        mp2_correlation_gradient=mp2_corr_grad,
        total_energy=float(uhf.total_energy) + e_corr,
        uhf_energy=float(uhf.total_energy),
        correlation_energy=e_corr,
        same_spin_energy=e_ss,
        opposite_spin_energy=e_os,
        n_frozen=n_frozen,
        s_squared=float(uhf.s_squared),
        cphf_converged=cphf_converged,
        cphf_iterations=cphf_iters,
        cphf_residual=cphf_res,
        mm_gradient=mm_grad,
        mm_forces=None if mm_grad is None else -mm_grad,
        scf_result=uhf if keep_scf_result else None,
    )


ri_rhf_gradient = run_rhf_gradient
ri_mp2_gradient = run_rimp2_gradient
ri_uhf_gradient = run_uhf_gradient
ri_ump2_gradient = run_riump2_gradient


def _validate_reuse_previous_scf(
    reuse: object, open_shell_config: UHFConfig | UKSConfig | None
) -> None:
    if not isinstance(reuse, bool):
        msg = f"reuse_previous_scf must be a bool, got {reuse!r}"
        raise ValueError(msg)
    if reuse and open_shell_config is not None and open_shell_config.mix_homo_lumo:
        msg = (
            "reuse_previous_scf cannot be combined with mix_homo_lumo=True, "
            "which changes only the default start"
        )
        raise ValueError(msg)


def _energy_scale_from_hartree(energy_unit: str) -> tuple[str, float]:
    if not isinstance(energy_unit, str):
        msg = f"energy_unit must be 'kJ/mol', 'hartree', or 'eV', got {energy_unit!r}"
        raise ValueError(msg)
    key = energy_unit.strip().lower().replace(" ", "")
    if key in ("kj/mol", "kilojoule_per_mole", "kilojoules_per_mole"):
        return "kJ/mol", _HARTREE_TO_KJ_PER_MOL
    if key in ("hartree", "ha", "eh"):
        return "hartree", 1.0
    if key == "ev":
        return "eV", _HARTREE_TO_EV
    msg = f"unsupported energy_unit {energy_unit!r}, expected 'kJ/mol', 'hartree', or 'eV'"
    raise ValueError(msg)


type _HFGradientResult = (
    RHFGradientResult | UHFGradientResult | RIMP2GradientResult | RIUMP2GradientResult
)


class QCForceTerm:
    """`ForceTerm` adapter exposing RI-RHF, RI-UHF, RI-MP2, and RI-UMP2 forces.

    Evaluates analytical closed-shell or open-shell energies and forces for an
    isolated (non-periodic) molecule with optional QM/MM point-charge embedding
    and returns MLX arrays in the selected length and energy unit convention.
    Defaults to ``unit="angstrom"`` and ``energy_unit="kJ/mol"`` matching
    `mlx_atomistic` production MD units.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False
    supports_compile = False

    def __init__(
        self,
        symbols_or_numbers: Sequence[str | int | np.integer],
        basis: str,
        *,
        method: Literal[
            "rhf",
            "ri-rhf",
            "rimp2",
            "ri-mp2",
            "uhf",
            "ri-uhf",
            "riump2",
            "ri-ump2",
        ] = "rhf",
        aux_basis: str | None = None,
        aux_basis_mp2: str | None = None,
        charge: int = 0,
        spin: int = 0,
        spherical: bool | None = None,
        unit: Literal["angstrom", "bohr"] = "angstrom",
        energy_unit: Literal["kJ/mol", "hartree", "eV"] = "kJ/mol",
        rhf_config: RHFConfig | None = None,
        mp2_config: RIMP2Config | None = None,
        uhf_config: UHFConfig | None = None,
        ump2_config: RIUMP2Config | None = None,
        grad_config: (
            RHFGradientConfig
            | RIMP2GradientConfig
            | UHFGradientConfig
            | RIUMP2GradientConfig
            | None
        ) = None,
        point_charges: PointChargeField | None = None,
        lindep: float = 1e-12,
        pair_screen_tol: float = 1e-15,
        schwarz_tol: float | None = None,
        eri_precision: EriPrecision | None = None,
        eri_backend: EriBackend | None = None,
        backend: GradBackend = "auto",
        reuse_previous_scf: bool = False,
        name: str = "qc",
    ) -> None:
        """Configure a quantum chemistry `ForceTerm` for isolated molecules.

        Args:
            symbols_or_numbers: Sequence of element symbols or atomic numbers.
            basis: Bundled orbital basis set name (for example ``"sto-3g"`` or
                ``"def2-svp"``).
            method: Electronic structure method: ``"rhf"``/``"ri-rhf"``,
                ``"rimp2"``/``"ri-mp2"``, ``"uhf"``/``"ri-uhf"``, or
                ``"riump2"``/``"ri-ump2"``. Defaults to ``"rhf"``.
            aux_basis: Optional SCF auxiliary basis name. Uses the bundled
                default ``jkfit`` basis when omitted.
            aux_basis_mp2: Optional MP2 auxiliary basis name (only used for
                MP2 or UMP2 methods).
            charge: Net molecular charge. Defaults to ``0``.
            spin: Spin excess ``N_alpha - N_beta``. Must be ``0`` for
                closed-shell RHF/MP2 methods and nonnegative for open-shell
                UHF/UMP2 methods.
            spherical: Optional spherical/Cartesian override for the orbital
                basis.
            unit: Coordinate unit of input ``positions``, ``"angstrom"`` or
                ``"bohr"``. Defaults to ``"angstrom"``.
            energy_unit: Output energy unit, ``"kJ/mol"``, ``"hartree"``, or
                ``"eV"``. Defaults to ``"kJ/mol"``.
            rhf_config: Optional `RHFConfig` overriding closed-shell defaults.
            mp2_config: Optional `RIMP2Config` (for closed-shell frozen core).
            uhf_config: Optional `UHFConfig` overriding open-shell defaults.
            ump2_config: Optional `RIUMP2Config` (for open-shell frozen core).
            grad_config: Optional gradient configuration matching ``method``
                (`RHFGradientConfig`, `UHFGradientConfig`,
                `RIMP2GradientConfig`, or `RIUMP2GradientConfig`).
            point_charges: Optional default `PointChargeField` for QM/MM
                electrostatic embedding.
            lindep: Auxiliary metric eigenvalue threshold. Defaults to ``1e-12``.
            pair_screen_tol: Three-center pair screening threshold. Defaults to
                ``1e-15``.
            schwarz_tol: Optional Cauchy-Schwarz shell-triple screening
                threshold for Metal FP32 three-center ERIs. When ``None``,
                defaults to ``1e-12``.
            eri_precision: Optional three-center ERI precision override,
                ``"fp64"`` or ``"fp32"``. When ``None``, derives ``"fp32"`` on
                Metal and ``"fp64"`` on CPU.
            eri_backend: Optional three-center ERI backend override, ``"auto"``,
                ``"cpu"``, or ``"metal"``. When ``None``, follows the resolved
                gradient backend.
            backend: Execution backend selector, one of ``"auto"``, ``"cpu"``,
                or ``"metal"``. Defaults to ``"auto"``.
            reuse_previous_scf: Whether each SCF starts from the state of the last
                successful evaluation, projected onto the new geometry. This
                usually saves a few SCF iterations in MD, minimization and scans.
                Results then depend on the history within the SCF limits. This can
                add energy drift in NVE, and a restarted run does not repeat the
                same numbers. The calculation also follows the electronic state of
                the previous geometry, which a fresh start need not find. A state
                that cannot be used is ignored without a message. Cannot be
                combined with ``mix_homo_lumo=True``. Use one term for each image
                or replica. Defaults to ``False``.
            name: Force-term label for diagnostics. Defaults to ``"qc"``.

        Raises:
            ValueError: If any chemical, basis, unit, embedding, or solver
                parameter is invalid, or if direct ERI or backend options
                conflict with ``grad_config``.
            RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without an available Apple Silicon Metal GPU.
        """

        if not isinstance(basis, str):
            msg = f"basis must be a bundled basis name string, got {type(basis).__name__}"
            raise ValueError(msg)
        if aux_basis is not None and not isinstance(aux_basis, str):
            msg = f"aux_basis must be a basis name string or None, got {type(aux_basis).__name__}"
            raise ValueError(msg)
        if aux_basis_mp2 is not None and not isinstance(aux_basis_mp2, str):
            msg = (
                "aux_basis_mp2 must be a basis name string or None, "
                f"got {type(aux_basis_mp2).__name__}"
            )
            raise ValueError(msg)
        if not isinstance(method, str) or method.strip().lower() not in _FORCE_TERM_METHODS:
            msg = (
                "method must be one of 'rhf', 'ri-rhf', 'rimp2', 'ri-mp2', "
                f"'uhf', 'ri-uhf', 'riump2', or 'ri-ump2', got {method!r}"
            )
            raise ValueError(msg)
        if not isinstance(unit, str) or unit.strip().lower() not in ("angstrom", "bohr"):
            msg = f"unit must be 'angstrom' or 'bohr', got {unit!r}"
            raise ValueError(msg)
        if spherical is not None and not isinstance(spherical, bool):
            msg = f"spherical must be a bool or None, got {spherical!r}"
            raise ValueError(msg)
        if rhf_config is not None and not isinstance(rhf_config, RHFConfig):
            msg = f"rhf_config must be an RHFConfig or None, got {type(rhf_config).__name__}"
            raise ValueError(msg)
        if mp2_config is not None and not isinstance(mp2_config, RIMP2Config):
            msg = f"mp2_config must be an RIMP2Config or None, got {type(mp2_config).__name__}"
            raise ValueError(msg)
        if uhf_config is not None and not isinstance(uhf_config, UHFConfig):
            msg = f"uhf_config must be a UHFConfig or None, got {type(uhf_config).__name__}"
            raise ValueError(msg)
        if ump2_config is not None and not isinstance(ump2_config, RIUMP2Config):
            msg = f"ump2_config must be an RIUMP2Config or None, got {type(ump2_config).__name__}"
            raise ValueError(msg)
        if grad_config is not None and not isinstance(
            grad_config,
            (RHFGradientConfig, RIMP2GradientConfig, UHFGradientConfig, RIUMP2GradientConfig),
        ):
            msg = (
                "grad_config must be a gradient config dataclass or None, "
                f"got {type(grad_config).__name__}"
            )
            raise ValueError(msg)
        if point_charges is not None and not isinstance(point_charges, PointChargeField):
            msg = (
                "point_charges must be a PointChargeField or None, "
                f"got {type(point_charges).__name__}"
            )
            raise ValueError(msg)
        if not isinstance(name, str) or not name.strip():
            msg = f"name must be a nonempty string, got {name!r}"
            raise ValueError(msg)

        lindep_val = _validate_nonneg_real(lindep, "lindep")
        screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
        energy_unit_norm, energy_scale = _energy_scale_from_hartree(energy_unit)
        unit_norm = unit.strip().lower()
        method_norm = _FORCE_TERM_METHODS[method.strip().lower()]
        is_open_shell = method_norm in ("uhf", "riump2")
        is_mp2 = method_norm in ("rimp2", "riump2")

        if not is_mp2 and aux_basis_mp2 is not None:
            msg = f"aux_basis_mp2 cannot be specified when method={method!r}"
            raise ValueError(msg)
        if not is_mp2 and mp2_config is not None:
            msg = f"mp2_config cannot be specified when method={method!r}"
            raise ValueError(msg)
        if not is_mp2 and ump2_config is not None:
            msg = f"ump2_config cannot be specified when method={method!r}"
            raise ValueError(msg)
        if method_norm == "rhf" and grad_config is not None and not isinstance(
            grad_config, RHFGradientConfig
        ):
            msg = f"grad_config must be RHFGradientConfig or None when method={method!r}"
            raise ValueError(msg)
        if method_norm == "uhf" and grad_config is not None and not isinstance(
            grad_config, UHFGradientConfig
        ):
            msg = f"grad_config must be UHFGradientConfig or None when method={method!r}"
            raise ValueError(msg)
        if is_mp2 and grad_config is not None and not isinstance(
            grad_config, (RIMP2GradientConfig, RIUMP2GradientConfig)
        ):
            msg = (
                "grad_config must be RIMP2GradientConfig, RIUMP2GradientConfig, "
                f"or None when method={method!r}"
            )
            raise ValueError(msg)
        if is_open_shell and rhf_config is not None:
            msg = "rhf_config cannot be used with open-shell methods, pass uhf_config"
            raise ValueError(msg)
        if not is_open_shell and uhf_config is not None:
            msg = "uhf_config cannot be used with closed-shell methods, pass rhf_config"
            raise ValueError(msg)
        if is_open_shell and mp2_config is not None:
            msg = "mp2_config cannot be used with open-shell methods, pass ump2_config"
            raise ValueError(msg)
        if not is_open_shell and ump2_config is not None:
            msg = "ump2_config cannot be used with closed-shell methods, pass mp2_config"
            raise ValueError(msg)

        _validate_reuse_previous_scf(reuse_previous_scf, uhf_config)

        backend_req = _merge_grad_backend_request(
            backend,
            None if grad_config is None else grad_config.backend,
        )
        schwarz_val = _merge_schwarz_tol(
            schwarz_tol,
            None if grad_config is None else grad_config.schwarz_tol,
        )
        eri_precision_req = _merge_eri_precision_request(
            eri_precision,
            None if grad_config is None else grad_config.eri_precision,
        )
        eri_backend_req = _merge_eri_backend_request(
            eri_backend,
            None if grad_config is None else grad_config.eri_backend,
        )
        if backend_req == "metal" and not mx.metal.is_available():
            msg = "Metal GPU gradient backend requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        if eri_backend_req == "metal" and not mx.metal.is_available():
            msg = "Metal GPU three-center ERI backend requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)

        # Validate elements, charge, spin, and basis coverage upfront on a dummy line geometry.
        if isinstance(symbols_or_numbers, (str, bytes)):
            msg = "symbols_or_numbers must be a sequence of element identifiers, not str or bytes"
            raise ValueError(msg)
        raw_items = list(symbols_or_numbers)
        if not raw_items:
            msg = "QCForceTerm requires at least one atom"
            raise ValueError(msg)
        dummy_coords = np.zeros((len(raw_items), 3), dtype=np.float64)
        dummy_coords[:, 0] = np.arange(len(raw_items), dtype=np.float64) * 2.0
        probe_sys = MolecularSystem.from_positions(
            raw_items,
            dummy_coords,
            charge=charge,
            spin=spin,
            unit="bohr",
        )
        if not is_open_shell and (probe_sys.spin != 0 or probe_sys.n_electrons % 2 != 0):
            msg = (
                "QCForceTerm requires a closed-shell molecule (spin == 0, even electrons) "
                f"for method={method!r}, got spin={probe_sys.spin}, "
                f"n_electrons={probe_sys.n_electrons}"
            )
            raise ValueError(msg)
        # Validate basis and auxiliary names against the element composition immediately.
        _resolve_bases_for_gradient(
            probe_sys,
            basis,
            aux_basis=aux_basis,
            aux_basis_mp2=aux_basis_mp2 if is_mp2 else None,
            spherical=spherical,
            allow_open_shell=is_open_shell,
        )

        self.name = name.strip()
        self.symbols = probe_sys.symbols
        self.atomic_numbers = probe_sys.atomic_numbers
        self.n_atoms = probe_sys.n_atoms
        self.basis = basis
        self.method: Literal["rhf", "rimp2", "uhf", "riump2"] = method_norm
        self.aux_basis = aux_basis
        self.aux_basis_mp2 = aux_basis_mp2
        self.charge = probe_sys.charge
        self.spin = probe_sys.spin
        self.spherical = spherical
        self.unit: Literal["angstrom", "bohr"] = "bohr" if unit_norm == "bohr" else "angstrom"
        self.energy_unit = energy_unit_norm
        self.rhf_config = rhf_config
        self.mp2_config = mp2_config
        self.uhf_config = uhf_config
        self.ump2_config = ump2_config
        self.grad_config = grad_config
        self.point_charges = point_charges
        self.lindep = lindep_val
        self.pair_screen_tol = screen_tol
        self.schwarz_tol = schwarz_val
        self.eri_precision: EriPrecision | None = eri_precision_req
        self.eri_backend: EriBackend | None = eri_backend_req
        self.backend: GradBackend = backend_req
        self._energy_scale = energy_scale
        self._force_scale = energy_scale * (1.0 if unit_norm == "bohr" else 1.0 / BOHR_TO_ANGSTROM)
        # Private, so that a checkpoint without the option keeps its identity.
        self._reuse_previous_scf = reuse_previous_scf
        # Replaced as a whole after energy and forces succeeded. It is never changed in place.
        self._previous_scf: _PreviousSCF | None = None

    @property
    def reuse_previous_scf(self) -> bool:
        """Whether each SCF starts from the state of the previous geometry."""

        return self._reuse_previous_scf

    def reset_history(self) -> None:
        """Forget the previous SCF state, so that the next SCF uses the default start.

        Call it after a large change of the point charges, which alone do not drop the state.
        Without ``reuse_previous_scf=True`` there is no such state, and this does nothing.
        """

        self._previous_scf = None

    def energy_forces_with_mm(
        self,
        positions: mx.array,
        point_charges: PointChargeField | None = None,
        *,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Compute energy, QM nuclear forces, and optional MM point-charge forces.

        Args:
            positions: Nuclear coordinates of shape ``(n_atoms, 3)`` in
                ``self.unit``.
            point_charges: Optional `PointChargeField` overriding
                ``self.point_charges`` for this evaluation.
            cell: Must be ``None``. Periodic boundary conditions are not
                supported for molecular GTO quantum chemistry.

        Returns:
            Tuple ``(energy, qm_forces, mm_forces)`` in ``self.energy_unit``
            and ``self.energy_unit / self.unit``. ``mm_forces`` is ``None``
            when neither ``point_charges`` nor ``self.point_charges`` is set.

        Raises:
            ValueError: If ``cell is not None``, ``positions`` or
                ``point_charges`` are invalid, or SCF fails to converge.
            RuntimeError: If RI-MP2 or RI-UMP2 CPHF fails to converge, or if
                ``backend="metal"`` or ``eri_backend="metal"`` is requested
                without a Metal GPU.
        """

        if cell is not None:
            msg = "QCForceTerm only supports isolated non-periodic molecules (cell must be None)"
            raise ValueError(msg)
        if point_charges is not None and not isinstance(point_charges, PointChargeField):
            msg = (
                "point_charges must be a PointChargeField or None, "
                f"got {type(point_charges).__name__}"
            )
            raise ValueError(msg)
        active_pc = self.point_charges if point_charges is None else point_charges

        raw_pos = _validate_real_numeric_positions(positions, "positions")
        pos_np = np.asarray(raw_pos, dtype=np.float64)
        if pos_np.shape != (self.n_atoms, 3) or not np.all(np.isfinite(pos_np)):
            msg = f"positions must be finite with shape {(self.n_atoms, 3)}, got {pos_np.shape}"
            raise ValueError(msg)

        system = MolecularSystem.from_positions(
            self.symbols,
            pos_np,
            charge=self.charge,
            spin=self.spin,
            unit=self.unit,
        )
        result: _HFGradientResult
        state: _PreviousSCF | None = None
        if self._reuse_previous_scf:
            result, state = self._run_from_previous_scf(system, active_pc)
        else:
            result = self._run_gradient(system, active_pc, None)
        energy_out = result.total_energy * self._energy_scale
        forces_out = result.forces * self._force_scale
        mm_forces_raw = result.mm_forces

        # Preserve full float64 precision on CPU so L-BFGS line searches never stall
        # on total-energy float32 ULP quantization, while staying Metal-safe on GPU.
        out_dtype = mx.float64 if mx.default_device() == mx.cpu else mx.float32
        mm_forces_mx = (
            None
            if mm_forces_raw is None
            else as_mx_array(mm_forces_raw * self._force_scale, dtype=out_dtype)
        )
        outputs = (
            as_mx_array(np.asarray(energy_out, dtype=np.float64), dtype=out_dtype),
            as_mx_array(forces_out, dtype=out_dtype),
            mm_forces_mx,
        )
        if state is not None:
            self._previous_scf = state
        return outputs

    def _run_gradient(
        self,
        system: MolecularSystem,
        point_charges: PointChargeField | None,
        initial_guess: SCFGuess | None,
    ) -> _HFGradientResult:
        """Run the gradient of ``self.method`` and refuse an unconverged Z-vector."""

        if self.method == "rhf":
            return run_rhf_gradient(
                system,
                self.basis,
                aux_basis=self.aux_basis,
                rhf_config=self.rhf_config,
                grad_config=RHFGradientConfig(
                    backend=self.backend,
                    schwarz_tol=self.schwarz_tol,
                    eri_precision=self.eri_precision,
                    eri_backend=self.eri_backend,
                ),
                point_charges=point_charges,
                spherical=self.spherical,
                lindep=self.lindep,
                pair_screen_tol=self.pair_screen_tol,
                schwarz_tol=self.schwarz_tol,
                eri_precision=self.eri_precision,
                eri_backend=self.eri_backend,
                backend=self.backend,
                initial_guess=initial_guess,
                keep_scf_result=self._reuse_previous_scf,
            )
        elif self.method == "rimp2":
            if self.grad_config is None:
                r_gcfg = RIMP2GradientConfig(
                    backend=self.backend,
                    schwarz_tol=self.schwarz_tol,
                    eri_precision=self.eri_precision,
                    eri_backend=self.eri_backend,
                )
            else:
                assert isinstance(
                    self.grad_config, (RIMP2GradientConfig, RIUMP2GradientConfig)
                )
                r_gcfg = RIMP2GradientConfig(
                    cphf_tol=self.grad_config.cphf_tol,
                    cphf_max_iter=self.grad_config.cphf_max_iter,
                    backend=self.backend,
                    schwarz_tol=self.schwarz_tol,
                    eri_precision=self.eri_precision,
                    eri_backend=self.eri_backend,
                )
            res_mp2 = run_rimp2_gradient(
                system,
                self.basis,
                aux_basis=self.aux_basis,
                aux_basis_mp2=self.aux_basis_mp2,
                rhf_config=self.rhf_config,
                mp2_config=self.mp2_config,
                grad_config=r_gcfg,
                point_charges=point_charges,
                spherical=self.spherical,
                lindep=self.lindep,
                pair_screen_tol=self.pair_screen_tol,
                schwarz_tol=self.schwarz_tol,
                eri_precision=self.eri_precision,
                eri_backend=self.eri_backend,
                backend=self.backend,
                initial_guess=initial_guess,
                keep_scf_result=self._reuse_previous_scf,
            )
            if not res_mp2.cphf_converged:
                msg = (
                    f"RI-MP2 CPHF Z-vector did not converge in {res_mp2.cphf_iterations} "
                    f"iterations (residual={res_mp2.cphf_residual:.3e})"
                )
                raise RuntimeError(msg)
            return res_mp2
        elif self.method == "uhf":
            return run_uhf_gradient(
                system,
                self.basis,
                aux_basis=self.aux_basis,
                uhf_config=self.uhf_config,
                grad_config=UHFGradientConfig(
                    backend=self.backend,
                    schwarz_tol=self.schwarz_tol,
                    eri_precision=self.eri_precision,
                    eri_backend=self.eri_backend,
                ),
                point_charges=point_charges,
                spherical=self.spherical,
                lindep=self.lindep,
                pair_screen_tol=self.pair_screen_tol,
                schwarz_tol=self.schwarz_tol,
                eri_precision=self.eri_precision,
                eri_backend=self.eri_backend,
                backend=self.backend,
                initial_guess=initial_guess,
                keep_scf_result=self._reuse_previous_scf,
            )
        else:
            if self.grad_config is None:
                u_gcfg = RIUMP2GradientConfig(
                    backend=self.backend,
                    schwarz_tol=self.schwarz_tol,
                    eri_precision=self.eri_precision,
                    eri_backend=self.eri_backend,
                )
            else:
                assert isinstance(
                    self.grad_config, (RIMP2GradientConfig, RIUMP2GradientConfig)
                )
                u_gcfg = RIUMP2GradientConfig(
                    cphf_tol=self.grad_config.cphf_tol,
                    cphf_max_iter=self.grad_config.cphf_max_iter,
                    backend=self.backend,
                    schwarz_tol=self.schwarz_tol,
                    eri_precision=self.eri_precision,
                    eri_backend=self.eri_backend,
                )
            res_ump2 = run_riump2_gradient(
                system,
                self.basis,
                aux_basis=self.aux_basis,
                aux_basis_mp2=self.aux_basis_mp2,
                uhf_config=self.uhf_config,
                ump2_config=self.ump2_config,
                grad_config=u_gcfg,
                point_charges=point_charges,
                spherical=self.spherical,
                lindep=self.lindep,
                pair_screen_tol=self.pair_screen_tol,
                schwarz_tol=self.schwarz_tol,
                eri_precision=self.eri_precision,
                eri_backend=self.eri_backend,
                backend=self.backend,
                initial_guess=initial_guess,
                keep_scf_result=self._reuse_previous_scf,
            )
            if not res_ump2.cphf_converged:
                msg = (
                    f"RI-UMP2 CPHF Z-vector did not converge in {res_ump2.cphf_iterations} "
                    f"iterations (residual={res_ump2.cphf_residual:.3e})"
                )
                raise RuntimeError(msg)
            return res_ump2

    def _run_from_previous_scf(
        self, system: MolecularSystem, point_charges: PointChargeField | None
    ) -> tuple[_HFGradientResult, _PreviousSCF]:
        """Run a gradient from the previous state and return the state to keep."""

        # Public attributes can be assigned. Elements, charge, spin and basis are checked by the
        # projection, and the other settings of the SCF here. Point charges keep the state.
        config: RHFConfig | UHFConfig
        if self.method in ("uhf", "riump2"):
            config = _DEFAULT_GRAD_UHF_CONFIG if self.uhf_config is None else self.uhf_config
        else:
            config = _DEFAULT_GRAD_RHF_CONFIG if self.rhf_config is None else self.rhf_config
        return _run_from_previous(
            self._previous_scf,
            partial(self._run_gradient, system, point_charges),
            system=system,
            basis=load_basis(system, self.basis, spherical=self.spherical),
            lindep_ao=config.lindep_ao,
            settings=(
                config,
                self.aux_basis,
                self.lindep,
                self.pair_screen_tol,
                self.schwarz_tol,
                self.eri_precision,
                self.eri_backend,
                self.backend,
            ),
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Compute potential energy and analytical QM forces for ``positions``.

        Includes electrostatic embedding from ``self.point_charges`` when set.

        Args:
            positions: Nuclear coordinates of shape ``(n_atoms, 3)`` in
                ``self.unit``.
            cell: Must be ``None``. Periodic boundary conditions are not
                supported for molecular GTO quantum chemistry.
            pairs: Ignored (``uses_neighbor_list = False``).

        Returns:
            Tuple ``(energy, forces)`` as MLX arrays in ``self.energy_unit``
            and ``self.energy_unit / self.unit``.

        Raises:
            ValueError: If ``cell is not None``, ``positions`` shape or values
                are invalid, or SCF fails to converge.
            RuntimeError: If RI-MP2 or RI-UMP2 CPHF fails to converge, or if
                ``backend="metal"`` or ``eri_backend="metal"`` is requested
                without a Metal GPU.
        """

        _ = pairs
        energy, forces, _ = self.energy_forces_with_mm(
            positions,
            point_charges=self.point_charges,
            cell=cell,
        )
        return energy, forces
