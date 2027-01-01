"""Restricted open-shell RI-ROHF self-consistent field solver in float64 and Metal FP32."""

from __future__ import annotations

import os
import warnings
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from mlx_atomistic.qc.scf_guess import SCFGuess

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._backend import (
    _half_transform_info,
    bounded_qc_allocator,
    ensure_ozaki_available,
    ozaki_effective_budget,
    qc_gemm,
)
from mlx_atomistic.qc._diis import PulayDIIS
from mlx_atomistic.qc._dispatch import _half_transform_block, plan_exchange
from mlx_atomistic.qc._rohf_newton import (
    CurvatureScreen,
    ROHFPoint,
    minimize_rohf_energy,
    rotation_matrix,
    rotation_pairs,
    screen_curvature,
    second_order_bytes,
)
from mlx_atomistic.qc._validation import (
    _require_optional_eri_precision,
    _scf_overlap_mask,
    _validate_optional_fingerprint,
    _validate_optional_schwarz_tol,
    _validate_scf_guess,
    compute_core_hamiltonian_fingerprint,
    compute_electronic_embedding_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _check_matrix_finite_and_symmetric,
    _scf_eri_precision,
    build_ri_integrals,
)
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.uhf import _MetalFP32UHFFockBuilder

ROHFBackend = Literal["auto", "cpu", "ozaki", "mlx_fp32"]
ROHFResolvedBackend = Literal["cpu", "ozaki", "mlx_fp32"]
ROHFStability = Literal["not_checked", "unstable", "marginal", "no_instability_found"]

__all__ = [
    "ROHFBackend",
    "ROHFConfig",
    "ROHFResolvedBackend",
    "ROHFResult",
    "ROHFStability",
    "run_ri_rohf",
    "run_rohf",
]

_ROHF_HOST_BUFFER_CAP_BYTES = 128 << 20
_SYMMETRY_TOL = 1e-10
_ORTHO_CHECK_TOL = 1e-8
_ADAPTIVE_RISE_TOL = 1e-8
_ADAPTIVE_RESET_TOL = 1e-3
_ADAPTIVE_DAMPING = 0.35
_ADAPTIVE_LEVEL_SHIFT = 0.25
# After 30 builds DIIS can still be far from any solution. The minimizer then went downhill
# into a higher state for 13 of 798 metal complexes, among them Cu + CO, and for none at 60.
_MAX_DIIS_ITERATIONS = 60
_ORDER_TOL_HA = 1e-6
_LOWER_STATE_TOL_HA = 1e-8
_FOLLOW_STEP = 0.3
_MAX_STABILITY_MOVES = 3
# Two displaced starts and one step of the minimizer.
_MIN_FOLLOW_BUILDS = 3
_DEFAULT_ENERGY_TOL = 1e-10
_DEFAULT_DENSITY_TOL = 1e-8


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        msg = f"{name} must be a bool, got {value!r}"
        raise ValueError(msg)
    return value


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def _require_finite_real_scalar(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    try:
        out = float(value)
    except OverflowError as exc:
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg) from exc
    if not np.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


def _require_pos_float(value: object, name: str) -> float:
    out = _require_finite_real_scalar(value, name)
    if out <= 0.0:
        msg = f"{name} must be positive and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_nonneg_float(value: object, name: str) -> float:
    out = _require_finite_real_scalar(value, name)
    if out < 0.0:
        msg = f"{name} must be finite and nonnegative, got {out!r}"
        raise ValueError(msg)
    return out


def _require_stability(value: object, name: str) -> None:
    if value not in get_args(ROHFStability):
        msg = f"{name} must be one of {get_args(ROHFStability)}, got {value!r}"
        raise ValueError(msg)


def _freeze_array(arr: np.ndarray, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if out.shape != expected_shape or not np.all(np.isfinite(out)):
        msg = f"{name} must be a finite float64 array of shape {expected_shape}, got {out.shape}"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class ROHFConfig:
    """Configuration for density-fitted restricted open-shell Hartree-Fock SCF.

    Attributes:
        max_iterations: Maximum number of Fock builds, 150 by default. At most 60 DIIS
            iterations come first, and ``diis_space``, ``damping`` and
            ``level_shift`` apply only there. The rest are second-order steps
            and float64 checks of ``"mlx_fp32"`` states. The Hessian products
            inside a step are not counted, so this number does not bound their
            cost.
        energy_tol: Deprecated and ignored. Convergence depends on ``grad_tol``
            alone.
        density_tol: Deprecated and ignored, like ``energy_tol``.
        grad_tol: Maximum absolute orthonormalized orbital-gradient commutator
            threshold. This is the only convergence criterion.
        diis_space: Maximum number of effective Fock vectors retained by Pulay
            DIIS. Set to ``0`` to disable DIIS.
        diis_start: First 1-indexed iteration at which DIIS extrapolation is
            applied. Values ``0`` and ``1`` both start on the first iteration.
        damping: Linear effective-Fock damping factor in ``[0.0, 1.0)``.
        level_shift: Nonnegative open-shell and virtual level shift in Hartree
            applied during SCF diagonalization to stabilize small-gap systems.
        lindep_ao: Overlap eigenvalue threshold for canonical orthogonalization.
        stability: What to do about saddle points after convergence. ``"check"``
            searches briefly for a rotation that lowers the energy, and warns
            if it finds one. It never changes the state. ``"follow"`` also
            moves along that rotation and minimizes the energy again, up to
            three times. The new state can have lower symmetry. If
            ``max_iterations`` runs out first, the saddle point is returned with
            a warning. ``"off"`` skips the search. The search runs on the CPU in
            float64.
        backend: Execution backend for Coulomb and exchange builds. ``"auto"``
            chooses ``"cpu"`` or ``"ozaki"`` via `plan_exchange`. ``"cpu"``
            uses float64 BLAS. ``"ozaki"`` uses Apple10 Ozaki-II FP64 exchange.
            Explicit ``"mlx_fp32"`` evaluates Coulomb and spin exchange on
            Metal GPU in exact IEEE-754 float32 with host float64 accumulation.
        ozaki_workspace_bytes: Metal workspace cap in bytes for Ozaki-II GEMMs.
        ozaki_target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        ozaki_min_dim: Minimum matrix dimension for Ozaki-II dispatch.
        ozaki_min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II dispatch.
    """

    max_iterations: int = 150
    energy_tol: float = _DEFAULT_ENERGY_TOL
    density_tol: float = _DEFAULT_DENSITY_TOL
    grad_tol: float = 1e-8
    diis_space: int = 8
    diis_start: int = 1
    damping: float = 0.0
    level_shift: float = 0.0
    lindep_ao: float = 1e-10
    stability: Literal["off", "check", "follow"] = "check"
    backend: ROHFBackend = "auto"
    ozaki_workspace_bytes: int = MAX_WORKSPACE
    ozaki_target_prefix: Literal[16, 18] = 18
    ozaki_min_dim: int = 256
    ozaki_min_ops: int = 2**31

    def __post_init__(self) -> None:
        max_iter = _require_nonneg_int(self.max_iterations, "max_iterations")
        if max_iter < 1:
            msg = f"max_iterations must be at least 1, got {max_iter}"
            raise ValueError(msg)
        energy_tol = _require_pos_float(self.energy_tol, "energy_tol")
        density_tol = _require_pos_float(self.density_tol, "density_tol")
        if energy_tol != _DEFAULT_ENERGY_TOL or density_tol != _DEFAULT_DENSITY_TOL:
            warnings.warn(
                "ROHFConfig.energy_tol and density_tol are deprecated and ignored. "
                "Instead, use grad_tol",
                DeprecationWarning,
                stacklevel=3,
            )
        grad_tol = _require_pos_float(self.grad_tol, "grad_tol")
        diis_space = _require_nonneg_int(self.diis_space, "diis_space")
        diis_start = _require_nonneg_int(self.diis_start, "diis_start")
        damping = _require_nonneg_float(self.damping, "damping")
        if damping >= 1.0:
            msg = f"damping must lie in [0.0, 1.0), got {damping!r}"
            raise ValueError(msg)
        level_shift = _require_nonneg_float(self.level_shift, "level_shift")
        lindep_ao = _require_nonneg_float(self.lindep_ao, "lindep_ao")
        if not isinstance(self.stability, str) or self.stability not in (
            "off",
            "check",
            "follow",
        ):
            msg = f"stability must be 'off', 'check', or 'follow', got {self.stability!r}"
            raise ValueError(msg)
        if not isinstance(self.backend, str) or self.backend not in (
            "auto",
            "cpu",
            "ozaki",
            "mlx_fp32",
        ):
            msg = (
                "backend must be 'auto', 'cpu', 'ozaki', or 'mlx_fp32', "
                f"got {self.backend!r}"
            )
            raise ValueError(msg)
        if (
            isinstance(self.ozaki_target_prefix, bool)
            or not isinstance(self.ozaki_target_prefix, (int, np.integer))
            or int(self.ozaki_target_prefix) not in (16, 18)
        ):
            msg = f"ozaki_target_prefix must be 16 or 18, got {self.ozaki_target_prefix!r}"
            raise ValueError(msg)
        target_prefix: Literal[16, 18] = 16 if int(self.ozaki_target_prefix) == 16 else 18
        workspace = _require_nonneg_int(self.ozaki_workspace_bytes, "ozaki_workspace_bytes")
        min_dim = _require_nonneg_int(self.ozaki_min_dim, "ozaki_min_dim")
        min_ops = _require_nonneg_int(self.ozaki_min_ops, "ozaki_min_ops")

        object.__setattr__(self, "max_iterations", max_iter)
        object.__setattr__(self, "energy_tol", energy_tol)
        object.__setattr__(self, "density_tol", density_tol)
        object.__setattr__(self, "grad_tol", grad_tol)
        object.__setattr__(self, "diis_space", diis_space)
        object.__setattr__(self, "diis_start", diis_start)
        object.__setattr__(self, "damping", damping)
        object.__setattr__(self, "level_shift", level_shift)
        object.__setattr__(self, "lindep_ao", lindep_ao)
        object.__setattr__(self, "ozaki_workspace_bytes", workspace)
        object.__setattr__(self, "ozaki_target_prefix", target_prefix)
        object.__setattr__(self, "ozaki_min_dim", min_dim)
        object.__setattr__(self, "ozaki_min_ops", min_ops)


@dataclass(frozen=True)
class ROHFResult:
    """Result container for a restricted open-shell RI-ROHF SCF calculation.

    All array attributes are defensively copied, C-contiguous, and read-only
    float64 arrays.

    Attributes:
        total_energy: Total ROHF energy including nuclear repulsion in Hartree.
        electronic_energy: Electronic ROHF energy in Hartree.
        nuclear_repulsion_energy: Nuclear repulsion energy in Hartree.
        mo_coefficients: Canonical spatial MO coefficients ``(n_ao, n_mo)``
            ordered as closed, open, then virtual orbitals.
        orbital_energies: Eigenvalues ``(n_mo,)`` of the closed, open and
            virtual blocks of the Guest-Saunders effective Fock matrix. They
            ascend within each block, but not always across blocks.
        fock_alpha: Final unextrapolated alpha AO Fock matrix ``(n_ao, n_ao)``.
        fock_beta: Final unextrapolated beta AO Fock matrix ``(n_ao, n_ao)``.
        effective_fock: Final unextrapolated Roothaan/Guest-Saunders AO
            effective Fock matrix ``(n_ao, n_ao)``.
        density_alpha: Alpha spin density matrix ``(n_ao, n_ao)`` with
            ``Tr(D_alpha S) == n_alpha``.
        density_beta: Beta spin density matrix ``(n_ao, n_ao)`` with
            ``Tr(D_beta S) == n_beta``.
        overlap_matrix: AO overlap matrix ``(n_ao, n_ao)``.
        n_alpha: Number of alpha electrons (``n_closed + n_open``).
        n_beta: Number of beta electrons (``n_closed``).
        n_closed: Number of doubly occupied spatial orbitals.
        n_open: Number of singly occupied high-spin spatial orbitals.
        n_mo: Number of linearly independent spatial molecular orbitals.
        s_squared: Exact spin-squared expectation value
            ``0.5 * n_open * (0.5 * n_open + 1.0)``.
        multiplicity: Exact spin multiplicity ``n_open + 1``.
        converged: Whether ``max_diis_error`` is within ``ROHFConfig.grad_tol``.
            The state is then stationary, but not always a minimum. See
            ``stability``.
        iterations: Number of Fock builds, including second-order steps and
            float64 checks of ``"mlx_fp32"`` states.
        max_diis_error: Final maximum absolute orthonormalized orbital-gradient
            commutator entry.
        backend_used: Execution backend of the DIIS iterations (``"cpu"``,
            ``"ozaki"``, or ``"mlx_fp32"``). Second-order steps, the first
            build at supplied orbitals and the final build of a converged
            ``"mlx_fp32"`` run always use the CPU in float64.
        gemm_info: Recorded GEMM routes from Fock builds, including BLAS
            fallbacks for exchange half-transforms on the Ozaki path.
        geometry_fingerprint: Optional SHA-256 fingerprint of the molecular
            geometry used for SCF.
        basis_fingerprint: Optional SHA-256 fingerprint of the orbital basis
            used for SCF.
        aux_basis_fingerprint: Optional SHA-256 fingerprint of the SCF
            auxiliary basis.
        geometry_basis_fingerprint: Optional SHA-256 fingerprint binding
            molecular geometry and orbital basis.
        core_hamiltonian_fingerprint: Optional SHA-256 fingerprint binding the
            one-electron overlap, kinetic, and nuclear attraction matrices.
        electronic_embedding_fingerprint: Optional SHA-256 fingerprint
            capturing the electronic point-charge field independent of
            ``include_nuc_mm``.
        eri_precision: Effective three-center SCF integral precision, independent
            of the Fock backend. ``None`` means the precision is unknown.
        eri_schwarz_tol: Optional applied Cauchy-Schwarz screening threshold
            propagated from the SCF `RIIntegrals` container.
        stability: Result of the curvature search. ``"unstable"`` proves a
            saddle point if ``grad_tol`` is 1e-5 or smaller. With a larger value
            it can also appear close to a minimum. ``"marginal"`` means that the
            lowest curvature found is within 1e-4 Hartree of zero, as for a
            rotation of an open p shell. ``"no_instability_found"`` does not
            prove a minimum. ``"not_checked"`` means that the search was off or
            that the result is unconverged.
        lowest_curvature: Lowest energy curvature found, in Hartree. This is an
            upper bound on the lowest eigenvalue of the orbital Hessian. It is
            ``None`` without a search or without any orbital rotation.
        stability_moves: Number of saddle points that ``stability="follow"``
            left behind.
    """

    total_energy: float
    electronic_energy: float
    nuclear_repulsion_energy: float
    mo_coefficients: np.ndarray
    orbital_energies: np.ndarray
    fock_alpha: np.ndarray
    fock_beta: np.ndarray
    effective_fock: np.ndarray
    density_alpha: np.ndarray
    density_beta: np.ndarray
    overlap_matrix: np.ndarray
    n_alpha: int
    n_beta: int
    n_closed: int
    n_open: int
    n_mo: int
    s_squared: float
    multiplicity: int
    converged: bool
    iterations: int
    max_diis_error: float
    backend_used: ROHFResolvedBackend = "cpu"
    gemm_info: tuple[GemmInfo, ...] = ()
    geometry_fingerprint: str | None = None
    basis_fingerprint: str | None = None
    aux_basis_fingerprint: str | None = None
    geometry_basis_fingerprint: str | None = None
    core_hamiltonian_fingerprint: str | None = None
    electronic_embedding_fingerprint: str | None = None
    eri_precision: Literal["fp64", "fp32"] | None = None
    eri_schwarz_tol: float | None = None
    stability: ROHFStability = "not_checked"
    lowest_curvature: float | None = None
    stability_moves: int = 0

    def __post_init__(self) -> None:
        total_energy = _require_finite_real_scalar(self.total_energy, "total_energy")
        electronic_energy = _require_finite_real_scalar(
            self.electronic_energy,
            "electronic_energy",
        )
        nuclear_repulsion_energy = _require_finite_real_scalar(
            self.nuclear_repulsion_energy,
            "nuclear_repulsion_energy",
        )
        n_alpha = _require_nonneg_int(self.n_alpha, "n_alpha")
        n_beta = _require_nonneg_int(self.n_beta, "n_beta")
        n_closed = _require_nonneg_int(self.n_closed, "n_closed")
        n_open = _require_nonneg_int(self.n_open, "n_open")
        n_mo = _require_nonneg_int(self.n_mo, "n_mo")
        if n_alpha < 1:
            msg = f"n_alpha must be at least 1, got {n_alpha}"
            raise ValueError(msg)
        if n_closed != n_beta:
            msg = f"n_closed ({n_closed}) must equal n_beta ({n_beta})"
            raise ValueError(msg)
        if n_open != n_alpha - n_beta:
            msg = f"n_open ({n_open}) must equal n_alpha - n_beta ({n_alpha - n_beta})"
            raise ValueError(msg)
        if n_mo < n_alpha:
            msg = f"n_mo ({n_mo}) must be at least n_alpha ({n_alpha})"
            raise ValueError(msg)

        expected_s2 = 0.5 * float(n_open) * (0.5 * float(n_open) + 1.0)
        s_squared = _require_nonneg_float(self.s_squared, "s_squared")
        if abs(s_squared - expected_s2) > 1e-12:
            msg = (
                f"ROHF s_squared ({s_squared:.12f}) must equal exact "
                f"S(S + 1) = {expected_s2:.12f} for n_open = {n_open}"
            )
            raise ValueError(msg)
        multiplicity = _require_nonneg_int(self.multiplicity, "multiplicity")
        if multiplicity != n_open + 1:
            msg = f"multiplicity ({multiplicity}) must equal n_open + 1 ({n_open + 1})"
            raise ValueError(msg)

        converged = _require_bool(self.converged, "converged")
        iterations = _require_nonneg_int(self.iterations, "iterations")
        max_diis_error = _require_nonneg_float(self.max_diis_error, "max_diis_error")
        if not isinstance(self.backend_used, str) or self.backend_used not in (
            "cpu",
            "ozaki",
            "mlx_fp32",
        ):
            msg = (
                "backend_used must be 'cpu', 'ozaki', or 'mlx_fp32', "
                f"got {self.backend_used!r}"
            )
            raise ValueError(msg)
        if not isinstance(self.gemm_info, tuple) or not all(
            isinstance(item, GemmInfo) for item in self.gemm_info
        ):
            msg = "gemm_info must be a tuple of GemmInfo instances"
            raise ValueError(msg)
        _require_optional_eri_precision(self.eri_precision)

        _require_stability(self.stability, "stability")
        lowest_curvature = self.lowest_curvature
        if lowest_curvature is not None:
            lowest_curvature = _require_finite_real_scalar(lowest_curvature, "lowest_curvature")
        stability_moves = _require_nonneg_int(self.stability_moves, "stability_moves")

        c_raw = _as_real_f64_contiguous(self.mo_coefficients, "mo_coefficients")
        if c_raw.ndim != 2 or c_raw.shape[0] < n_mo or c_raw.shape[1] != n_mo:
            msg = (
                f"mo_coefficients must have shape (n_ao, {n_mo}) with n_ao >= {n_mo}, "
                f"got {c_raw.shape}"
            )
            raise ValueError(msg)
        n_ao = int(c_raw.shape[0])

        mo_coefficients = _freeze_array(c_raw, (n_ao, n_mo), "mo_coefficients")
        orbital_energies = _freeze_array(self.orbital_energies, (n_mo,), "orbital_energies")
        fock_alpha = _freeze_array(self.fock_alpha, (n_ao, n_ao), "fock_alpha")
        fock_beta = _freeze_array(self.fock_beta, (n_ao, n_ao), "fock_beta")
        effective_fock = _freeze_array(self.effective_fock, (n_ao, n_ao), "effective_fock")
        density_alpha = _freeze_array(self.density_alpha, (n_ao, n_ao), "density_alpha")
        density_beta = _freeze_array(self.density_beta, (n_ao, n_ao), "density_beta")
        overlap_matrix = _freeze_array(self.overlap_matrix, (n_ao, n_ao), "overlap_matrix")

        for mat, label in (
            (fock_alpha, "fock_alpha"),
            (fock_beta, "fock_beta"),
            (effective_fock, "effective_fock"),
            (density_alpha, "density_alpha"),
            (density_beta, "density_beta"),
            (overlap_matrix, "overlap_matrix"),
        ):
            _check_matrix_finite_and_symmetric(mat, label, tol=_SYMMETRY_TOL)

        geom_fp = _validate_optional_fingerprint(
            self.geometry_fingerprint, "geometry_fingerprint"
        )
        basis_fp = _validate_optional_fingerprint(
            self.basis_fingerprint, "basis_fingerprint"
        )
        aux_fp = _validate_optional_fingerprint(
            self.aux_basis_fingerprint, "aux_basis_fingerprint"
        )
        geom_basis_fp = _validate_optional_fingerprint(
            self.geometry_basis_fingerprint, "geometry_basis_fingerprint"
        )
        hcore_fp = _validate_optional_fingerprint(
            self.core_hamiltonian_fingerprint, "core_hamiltonian_fingerprint"
        )
        emb_fp = _validate_optional_fingerprint(
            self.electronic_embedding_fingerprint, "electronic_embedding_fingerprint"
        )
        eri_s_tol = _validate_optional_schwarz_tol(self.eri_schwarz_tol, "eri_schwarz_tol")

        object.__setattr__(self, "total_energy", total_energy)
        object.__setattr__(self, "electronic_energy", electronic_energy)
        object.__setattr__(self, "nuclear_repulsion_energy", nuclear_repulsion_energy)
        object.__setattr__(self, "mo_coefficients", mo_coefficients)
        object.__setattr__(self, "orbital_energies", orbital_energies)
        object.__setattr__(self, "fock_alpha", fock_alpha)
        object.__setattr__(self, "fock_beta", fock_beta)
        object.__setattr__(self, "effective_fock", effective_fock)
        object.__setattr__(self, "density_alpha", density_alpha)
        object.__setattr__(self, "density_beta", density_beta)
        object.__setattr__(self, "overlap_matrix", overlap_matrix)
        object.__setattr__(self, "n_alpha", n_alpha)
        object.__setattr__(self, "n_beta", n_beta)
        object.__setattr__(self, "n_closed", n_closed)
        object.__setattr__(self, "n_open", n_open)
        object.__setattr__(self, "n_mo", n_mo)
        object.__setattr__(self, "s_squared", s_squared)
        object.__setattr__(self, "multiplicity", multiplicity)
        object.__setattr__(self, "converged", converged)
        object.__setattr__(self, "iterations", iterations)
        object.__setattr__(self, "max_diis_error", max_diis_error)
        object.__setattr__(self, "backend_used", self.backend_used)
        object.__setattr__(self, "gemm_info", self.gemm_info)
        object.__setattr__(self, "geometry_fingerprint", geom_fp)
        object.__setattr__(self, "basis_fingerprint", basis_fp)
        object.__setattr__(self, "aux_basis_fingerprint", aux_fp)
        object.__setattr__(self, "geometry_basis_fingerprint", geom_basis_fp)
        object.__setattr__(self, "core_hamiltonian_fingerprint", hcore_fp)
        object.__setattr__(self, "electronic_embedding_fingerprint", emb_fp)
        object.__setattr__(self, "eri_precision", self.eri_precision)
        object.__setattr__(self, "eri_schwarz_tol", eri_s_tol)
        object.__setattr__(self, "lowest_curvature", lowest_curvature)
        object.__setattr__(self, "stability_moves", stability_moves)

    @property
    def spin(self) -> int:
        """Return the spin excess ``n_alpha - n_beta``."""

        return self.n_open

    def __eq__(self, other: object) -> bool:
        """Compare two `ROHFResult` instances by exact value equality."""

        if not isinstance(other, ROHFResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.electronic_energy == other.electronic_energy
            and self.nuclear_repulsion_energy == other.nuclear_repulsion_energy
            and self.n_alpha == other.n_alpha
            and self.n_beta == other.n_beta
            and self.n_closed == other.n_closed
            and self.n_open == other.n_open
            and self.n_mo == other.n_mo
            and self.s_squared == other.s_squared
            and self.multiplicity == other.multiplicity
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.max_diis_error == other.max_diis_error
            and self.backend_used == other.backend_used
            and self.gemm_info == other.gemm_info
            and self.geometry_fingerprint == other.geometry_fingerprint
            and self.basis_fingerprint == other.basis_fingerprint
            and self.aux_basis_fingerprint == other.aux_basis_fingerprint
            and self.geometry_basis_fingerprint == other.geometry_basis_fingerprint
            and self.core_hamiltonian_fingerprint == other.core_hamiltonian_fingerprint
            and self.electronic_embedding_fingerprint == other.electronic_embedding_fingerprint
            and self.eri_precision == other.eri_precision
            and self.eri_schwarz_tol == other.eri_schwarz_tol
            and self.stability == other.stability
            and self.lowest_curvature == other.lowest_curvature
            and self.stability_moves == other.stability_moves
            and np.array_equal(self.mo_coefficients, other.mo_coefficients)
            and np.array_equal(self.orbital_energies, other.orbital_energies)
            and np.array_equal(self.fock_alpha, other.fock_alpha)
            and np.array_equal(self.fock_beta, other.fock_beta)
            and np.array_equal(self.effective_fock, other.effective_fock)
            and np.array_equal(self.density_alpha, other.density_alpha)
            and np.array_equal(self.density_beta, other.density_beta)
            and np.array_equal(self.overlap_matrix, other.overlap_matrix)
        )


def _build_spin_exchange_cpu(b_tensor: np.ndarray, c_occ: np.ndarray) -> np.ndarray:
    n_aux, n_ao, _ = b_tensor.shape
    n_occ = c_occ.shape[1]
    if n_occ == 0:
        return np.zeros((n_ao, n_ao), dtype=np.float64)
    bytes_per_p = max(1, 8 * n_ao * n_occ)
    p_blk = max(1, min(n_aux, _ROHF_HOST_BUFFER_CAP_BYTES // bytes_per_p))
    k_mat = np.zeros((n_ao, n_ao), dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        l_pui = (b_tensor[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
        l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
        k_mat += l_2d @ l_2d.T
        del l_pui, l_2d
    return np.ascontiguousarray(0.5 * k_mat + 0.5 * k_mat.T, dtype=np.float64)


def _build_spin_exchange_ozaki(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    *,
    p_blk: int,
    config: ROHFConfig,
) -> tuple[np.ndarray, list[GemmInfo]]:
    n_aux, n_ao, _ = b_tensor.shape
    n_occ = c_occ.shape[1]
    if n_occ == 0:
        return np.zeros((n_ao, n_ao), dtype=np.float64), []
    k_mat = np.zeros((n_ao, n_ao), dtype=np.float64)
    infos: list[GemmInfo] = []
    c_occ_c = np.ascontiguousarray(c_occ, dtype=np.float64)
    host = ensure_ozaki_available(workspace=config.ozaki_workspace_bytes)
    eff_budget = ozaki_effective_budget(
        config.ozaki_workspace_bytes,
        host.recommended_bytes,
    )
    ht_cap = max(
        1,
        _half_transform_block(
            n_ao,
            n_occ,
            n_aux,
            budget=eff_budget,
            prefix=config.ozaki_target_prefix,
            host_cap_bytes=_ROHF_HOST_BUFFER_CAP_BYTES,
        ),
    )
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        if bp <= ht_cap:
            l_flat, info_ht = qc_gemm(
                b_tensor[p0:p1].reshape(bp * n_ao, n_ao),
                c_occ_c,
                op_a="N",
                op_b="N",
                backend="ozaki",
                workspace=config.ozaki_workspace_bytes,
                target_prefix=config.ozaki_target_prefix,
                min_dim=config.ozaki_min_dim,
                min_ops=config.ozaki_min_ops,
            )
            infos.append(_half_transform_info(info_ht, "occupied"))
            l_pui = l_flat.reshape(bp, n_ao, n_occ)
            l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
            del l_flat, l_pui
        else:
            l_pui = np.empty((bp, n_ao, n_occ), dtype=np.float64)
            for q0 in range(0, bp, ht_cap):
                q1 = min(bp, q0 + ht_cap)
                bq = q1 - q0
                l_sub, info_ht = qc_gemm(
                    b_tensor[p0 + q0 : p0 + q1].reshape(bq * n_ao, n_ao),
                    c_occ_c,
                    op_a="N",
                    op_b="N",
                    backend="ozaki",
                    workspace=config.ozaki_workspace_bytes,
                    target_prefix=config.ozaki_target_prefix,
                    min_dim=config.ozaki_min_dim,
                    min_ops=config.ozaki_min_ops,
                )
                infos.append(_half_transform_info(info_ht, "occupied"))
                l_pui[q0:q1] = l_sub.reshape(bq, n_ao, n_occ)
                del l_sub
            l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
            del l_pui
        k_blk, info = qc_gemm(
            l_2d,
            l_2d,
            op_a="N",
            op_b="T",
            backend="ozaki",
            workspace=config.ozaki_workspace_bytes,
            target_prefix=config.ozaki_target_prefix,
            min_dim=config.ozaki_min_dim,
            min_ops=config.ozaki_min_ops,
        )
        k_mat += k_blk
        del l_2d, k_blk
        infos.append(info)
    return np.ascontiguousarray(0.5 * k_mat + 0.5 * k_mat.T, dtype=np.float64), infos


def _build_spin_focks_and_energy_cpu(
    h_core: np.ndarray,
    b_tensor: np.ndarray,
    b_flat: np.ndarray,
    d_alpha: np.ndarray,
    d_beta: np.ndarray,
    c_alpha: np.ndarray,
    c_beta: np.ndarray,
    e_nuc: float,
    *,
    is_closed_shell: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    n_ao = h_core.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        d_tot = d_alpha + d_beta
        v_aux = b_flat @ d_tot.ravel()
        coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
        coulomb = 0.5 * coulomb + 0.5 * coulomb.T

        k_alpha = _build_spin_exchange_cpu(b_tensor, c_alpha)
        k_beta = k_alpha if is_closed_shell else _build_spin_exchange_cpu(b_tensor, c_beta)

        f_alpha = np.ascontiguousarray(h_core + coulomb - k_alpha, dtype=np.float64)
        f_alpha = 0.5 * f_alpha + 0.5 * f_alpha.T
        f_beta = (
            f_alpha.copy()
            if is_closed_shell
            else np.ascontiguousarray(h_core + coulomb - k_beta, dtype=np.float64)
        )
        if not is_closed_shell:
            f_beta = 0.5 * f_beta + 0.5 * f_beta.T

        e_elec = 0.5 * (
            float(np.sum(d_alpha * (h_core + f_alpha)))
            + float(np.sum(d_beta * (h_core + f_beta)))
        )
        e_tot = e_elec + e_nuc
    return f_alpha, f_beta, e_elec, e_tot


def _build_spin_focks_and_energy_ozaki(
    h_core: np.ndarray,
    b_tensor: np.ndarray,
    b_flat: np.ndarray,
    d_alpha: np.ndarray,
    d_beta: np.ndarray,
    c_alpha: np.ndarray,
    c_beta: np.ndarray,
    e_nuc: float,
    *,
    p_blk_a: int,
    p_blk_b: int,
    config: ROHFConfig,
    is_closed_shell: bool,
) -> tuple[np.ndarray, np.ndarray, float, float, list[GemmInfo]]:
    n_ao = h_core.shape[0]
    infos: list[GemmInfo] = []
    with np.errstate(over="ignore", invalid="ignore"):
        d_tot = d_alpha + d_beta
        v_aux = b_flat @ d_tot.ravel()
        coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
        coulomb = 0.5 * coulomb + 0.5 * coulomb.T

        k_alpha, infos_a = _build_spin_exchange_ozaki(
            b_tensor,
            c_alpha,
            p_blk=p_blk_a,
            config=config,
        )
        infos.extend(infos_a)
        if is_closed_shell:
            k_beta = k_alpha
        else:
            k_beta, infos_b = _build_spin_exchange_ozaki(
                b_tensor,
                c_beta,
                p_blk=p_blk_b,
                config=config,
            )
            infos.extend(infos_b)

        f_alpha = np.ascontiguousarray(h_core + coulomb - k_alpha, dtype=np.float64)
        f_alpha = 0.5 * f_alpha + 0.5 * f_alpha.T
        f_beta = (
            f_alpha.copy()
            if is_closed_shell
            else np.ascontiguousarray(h_core + coulomb - k_beta, dtype=np.float64)
        )
        if not is_closed_shell:
            f_beta = 0.5 * f_beta + 0.5 * f_beta.T

        e_elec = 0.5 * (
            float(np.sum(d_alpha * (h_core + f_alpha)))
            + float(np.sum(d_beta * (h_core + f_beta)))
        )
        e_tot = e_elec + e_nuc
    return f_alpha, f_beta, e_elec, e_tot, infos


def _build_roothaan_effective_fock(
    f_alpha: np.ndarray,
    f_beta: np.ndarray,
    mo_coeff: np.ndarray,
    u_orth: np.ndarray,
    overlap: np.ndarray,
    n_closed: int,
    n_alpha: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build Guest-Saunders effective Fock matrix and exact orthonormal gradient.

    Constructs the unified MO effective Fock matrix with closed-open off-diagonal
    block from ``f_beta``, closed-virtual block from ``f_closed``, open-virtual
    block from ``f_alpha``, and canonical diagonal blocks from ``f_closed``.
    Returns ``(f_eff_ao, f_eff_mo, grad_orth)`` where ``grad_orth`` equals
    ``X.T @ (F_alpha D_alpha S + F_beta D_beta S - h.c.) @ X`` identically.
    """

    n_mo = mo_coeff.shape[1]
    fa_mo = mo_coeff.T @ f_alpha @ mo_coeff
    fa_mo = 0.5 * fa_mo + 0.5 * fa_mo.T
    fb_mo = mo_coeff.T @ f_beta @ mo_coeff
    fb_mo = 0.5 * fb_mo + 0.5 * fb_mo.T
    fc_mo = 0.5 * (fa_mo + fb_mo)

    f_eff_mo = fc_mo.copy()
    if n_closed > 0 and n_alpha > n_closed:
        f_eff_mo[:n_closed, n_closed:n_alpha] = fb_mo[:n_closed, n_closed:n_alpha]
        f_eff_mo[n_closed:n_alpha, :n_closed] = fb_mo[n_closed:n_alpha, :n_closed]
    if n_alpha > n_closed and n_mo > n_alpha:
        f_eff_mo[n_closed:n_alpha, n_alpha:] = fa_mo[n_closed:n_alpha, n_alpha:]
        f_eff_mo[n_alpha:, n_closed:n_alpha] = fa_mo[n_alpha:, n_closed:n_alpha]
    f_eff_mo = np.ascontiguousarray(0.5 * f_eff_mo + 0.5 * f_eff_mo.T, dtype=np.float64)

    sc = overlap @ mo_coeff
    f_eff_ao = sc @ f_eff_mo @ sc.T
    f_eff_ao = np.ascontiguousarray(0.5 * f_eff_ao + 0.5 * f_eff_ao.T, dtype=np.float64)

    # In the MO basis, [F_eff_mo, diag(2 I_c, 1 I_o, 0 I_v)] equals the exact
    # variational gradient [F_alpha_mo, P_alpha] + [F_beta_mo, P_beta].
    occ = np.zeros(n_mo, dtype=np.float64)
    occ[:n_closed] = 2.0
    occ[n_closed:n_alpha] = 1.0
    grad_mo = f_eff_mo * occ[None, :] - occ[:, None] * f_eff_mo
    grad_orth = u_orth @ grad_mo @ u_orth.T
    grad_orth = np.ascontiguousarray(0.5 * grad_orth - 0.5 * grad_orth.T, dtype=np.float64)
    return f_eff_ao, f_eff_mo, grad_orth


def _diagonalize_effective_fock(
    f_eff_ao: np.ndarray,
    ortho: np.ndarray,
    n_closed: int,
    n_alpha: int,
    *,
    level_shift: float = 0.0,
    prev_u_orth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Diagonalize the effective Fock matrix with optional subspace level shift."""

    n_mo = ortho.shape[1]
    f_orth = ortho.T @ f_eff_ao @ ortho
    f_orth = 0.5 * f_orth + 0.5 * f_orth.T
    if level_shift > 0.0 and prev_u_orth is not None:
        u_open = prev_u_orth[:, n_closed:n_alpha]
        u_virt = prev_u_orth[:, n_alpha:]
        shift_mat = np.zeros((n_mo, n_mo), dtype=np.float64)
        if u_open.shape[1] > 0 and n_closed > 0 and u_virt.shape[1] > 0:
            shift_mat += 0.5 * level_shift * (u_open @ u_open.T)
            shift_mat += level_shift * (u_virt @ u_virt.T)
        elif u_virt.shape[1] > 0:
            shift_mat += level_shift * (u_virt @ u_virt.T)
        elif u_open.shape[1] > 0 and n_closed > 0:
            shift_mat += level_shift * (u_open @ u_open.T)
        f_orth_diag = f_orth + shift_mat
        f_orth_diag = 0.5 * f_orth_diag + 0.5 * f_orth_diag.T
    else:
        f_orth_diag = f_orth

    eps, u_orth = scipy.linalg.eigh(f_orth_diag, check_finite=False)
    mo_coeff = np.ascontiguousarray(ortho @ u_orth, dtype=np.float64)
    c_alpha, c_beta, d_alpha, d_beta = _spin_densities(mo_coeff, n_closed, n_alpha)
    return eps, mo_coeff, u_orth, c_alpha, c_beta, d_alpha, d_beta


def _canonicalize_occupation_blocks(
    f_eff_ao: np.ndarray, mo_coeff: np.ndarray, n_closed: int, n_alpha: int
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonalize the closed, open and virtual blocks separately.

    Sorting all eigenvalues together could move an orbital to another block, which would
    change the state.
    """

    n_mo = mo_coeff.shape[1]
    f_mo = mo_coeff.T @ f_eff_ao @ mo_coeff
    eps = np.empty(n_mo, dtype=np.float64)
    canonical = np.empty_like(mo_coeff)
    for start, stop in ((0, n_closed), (n_closed, n_alpha), (n_alpha, n_mo)):
        if stop > start:
            block = f_mo[start:stop, start:stop]
            eps[start:stop], vecs = scipy.linalg.eigh(0.5 * (block + block.T), check_finite=False)
            canonical[:, start:stop] = mo_coeff[:, start:stop] @ vecs
    return eps, canonical


def _is_order_ascending(eps: np.ndarray, n_closed: int, n_alpha: int) -> bool:
    """Return whether closed, open and virtual levels follow each other without overlap."""

    return all(
        float(np.max(eps[:cut])) <= float(np.min(eps[cut:])) + _ORDER_TOL_HA
        for cut in (n_closed, n_alpha)
        if 0 < cut < eps.size
    )


def _is_clearly_lower(point: ROHFPoint, other: ROHFPoint) -> bool:
    """Return whether ``point`` lies below ``other`` by more than the error of their energies."""

    margin = _LOWER_STATE_TOL_HA + point.energy_error + other.energy_error
    return point.e_tot < other.e_tot - margin


def _spin_densities(
    mo_coeff: np.ndarray, n_closed: int, n_alpha: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the occupied alpha and beta orbitals and their densities."""

    c_alpha = np.ascontiguousarray(mo_coeff[:, :n_alpha], dtype=np.float64)
    c_beta = np.ascontiguousarray(mo_coeff[:, :n_closed], dtype=np.float64)
    d_alpha = c_alpha @ c_alpha.T
    d_beta = c_beta @ c_beta.T
    return c_alpha, c_beta, 0.5 * d_alpha + 0.5 * d_alpha.T, 0.5 * d_beta + 0.5 * d_beta.T


def _validate_initial_mo_coefficients(
    initial_mo_coefficients: np.ndarray,
    overlap: np.ndarray,
    ortho: np.ndarray,
    n_ao: int,
    n_mo: int,
) -> tuple[np.ndarray, np.ndarray]:
    c_init = _as_real_f64_contiguous(initial_mo_coefficients, "initial_mo_coefficients", copy=True)
    if c_init.shape != (n_ao, n_mo) or not np.all(np.isfinite(c_init)):
        msg = (
            f"initial_mo_coefficients must be a finite float64 array of shape {(n_ao, n_mo)}, "
            f"got {c_init.shape}"
        )
        raise ValueError(msg)
    gram = c_init.T @ overlap @ c_init
    ortho_err = float(np.max(np.abs(gram - np.eye(n_mo, dtype=np.float64))))
    if not np.isfinite(ortho_err) or ortho_err > _ORTHO_CHECK_TOL:
        msg = (
            "initial_mo_coefficients must be S-orthonormal within "
            f"{_ORTHO_CHECK_TOL:.1e}, got max error {ortho_err:.3e}"
        )
        raise ValueError(msg)
    u_orth = np.ascontiguousarray(ortho.T @ overlap @ c_init, dtype=np.float64)
    proj_gram = u_orth.T @ u_orth
    proj_err = float(np.max(np.abs(proj_gram - np.eye(n_mo, dtype=np.float64))))
    if not np.isfinite(proj_err) or proj_err > _ORTHO_CHECK_TOL:
        msg = (
            "initial_mo_coefficients has support in a dropped AO linear-dependence "
            f"subspace (projected orthonormality error {proj_err:.3e} > {_ORTHO_CHECK_TOL:.1e})"
        )
        raise ValueError(msg)
    # Remove the orthonormality error that the checks allow. A stationary start is returned
    # without another diagonalization.
    left, _, right = scipy.linalg.svd(u_orth, check_finite=False)
    u_orth = np.ascontiguousarray(left @ right, dtype=np.float64)
    c_proj = np.ascontiguousarray(ortho @ u_orth, dtype=np.float64)
    return c_proj, u_orth


def run_rohf(
    integrals: RIIntegrals,
    *,
    spin: int | None = None,
    config: ROHFConfig | None = None,
    initial_mo_coefficients: np.ndarray | None = None,
    initial_guess: SCFGuess | None = None,
) -> ROHFResult:
    """Run density-fitted Restricted Open-Shell Hartree-Fock on CPU or Metal GPU.

    Constructs the Guest-Saunders/Roothaan unified effective Fock matrix at
    each SCF iteration, accelerates convergence with `PulayDIIS` on the exact
    orthonormalized orbital-gradient commutator, and applies adaptive damping
    and subspace level-shifting if the variational energy rises during SCF.
    After 60 iterations without convergence, a second-order trust-region
    minimizer continues from the lowest-energy orbitals seen. It also takes
    over when these iterations reach a stationary state above orbitals already
    seen. The minimizer runs on the CPU in float64 for every backend.

    With ``backend="mlx_fp32"``, rounding can hide a gradient above
    ``grad_tol``. A state that passes in FP32 is therefore built again in
    float64, and the minimizer removes what is left.

    If the DIIS iterations reach a stationary state whose levels overlap, the
    solver retries once. A state found by the second-order minimizer is not
    retried. For the retry, the solver saves the state and continues from the
    orbitals sorted by level. It returns the saved state unless it has seen lower
    orbitals, before or during the retry. There is no retry when
    ``initial_mo_coefficients`` are already stationary.

    A converged result is a stationary point of the energy, with or without a
    retry. By default a short curvature search follows and warns about a saddle
    point. See ``ROHFConfig.stability``. The search cannot tell whether a
    minimum is the lowest one.

    Args:
        integrals: Validated `RIIntegrals` container.
        spin: Spin excess ``n_alpha - n_beta >= 0``. Defaults to
            ``integrals.n_electrons % 2`` when omitted.
        config: Optional `ROHFConfig`. Uses automatic dispatch when omitted.
        initial_guess: Orbitals from `project_scf_guess` for these integrals.
            Mutually exclusive with `initial_mo_coefficients`.
        initial_mo_coefficients: Optional ``(n_ao, n_mo)`` S-orthonormal
            initial spatial orbital matrix. Uses the core Hamiltonian guess
            when omitted. A state that is stationary in float64 is returned as
            supplied, apart from rotations within the closed, open and virtual
            blocks, even with ``stability="follow"``.

    Returns:
        Frozen `ROHFResult` with total and electronic energies, canonical
        spatial orbitals, exact spin expectation value ``<S^2> = S(S + 1)``,
        and read-only alpha, beta, and effective Fock and density matrices.

    Raises:
        ValueError: If ``integrals``, ``spin``, ``config``, overlap PSD check,
            orbital count, or ``initial_mo_coefficients`` are invalid, or if
            Fock matrices or energies become non-finite during SCF.
        RuntimeError: If ``config.backend="ozaki"`` or
            ``config.backend="mlx_fp32"`` is requested on an unsupported host.
    """

    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    cfg = ROHFConfig() if config is None else config
    if not isinstance(cfg, ROHFConfig):
        msg = f"config must be an ROHFConfig instance, got {type(cfg).__name__}"
        raise ValueError(msg)

    n_elec = integrals.n_electrons
    resolved_spin = n_elec % 2 if spin is None else _require_nonneg_int(spin, "spin")
    if resolved_spin > n_elec:
        msg = f"spin ({resolved_spin}) cannot exceed n_electrons ({n_elec})"
        raise ValueError(msg)
    if (n_elec - resolved_spin) % 2 != 0:
        msg = f"n_electrons ({n_elec}) and spin ({resolved_spin}) have inconsistent parity"
        raise ValueError(msg)
    n_alpha = (n_elec + resolved_spin) // 2
    n_beta = (n_elec - resolved_spin) // 2
    n_closed = n_beta
    n_open = n_alpha - n_beta
    is_closed_shell = n_open == 0
    n_ao = integrals.n_ao
    n_aux = integrals.n_aux
    _memory.admit_scf(
        integrals, channels=2, history=min(cfg.diis_space, cfg.max_iterations),
        exchange_columns=n_alpha,
        # The minimizer also finishes runs that DIIS leaves unconverged.
        after_bytes=second_order_bytes(
            n_ao, n_alpha * (n_ao - n_alpha) + n_open * n_closed,
            searches=cfg.stability != "off", moves=True,
        ),
    )

    overlap = np.ascontiguousarray(0.5 * integrals.overlap + 0.5 * integrals.overlap.T)
    s_evals, s_evecs = scipy.linalg.eigh(overlap, check_finite=False)
    if (
        not np.all(np.isfinite(s_evals))
        or float(s_evals[0]) < -_SYMMETRY_TOL
        or float(s_evals[-1]) <= 0.0
    ):
        msg = (
            "overlap must be positive semidefinite with positive maximum eigenvalue, "
            f"got eigenvalue range [{float(s_evals[0]):.3e}, {float(s_evals[-1]):.3e}]"
        )
        raise ValueError(msg)
    keep = _scf_overlap_mask(s_evals, cfg.lindep_ao)
    n_mo = int(np.sum(keep))
    if n_mo < n_alpha:
        msg = f"linearly independent orbital count ({n_mo}) is smaller than n_alpha ({n_alpha})"
        raise ValueError(msg)

    # Automatic dispatch must not depend on the two ignored thresholds.
    backend, (p_blk_a, p_blk_b) = plan_exchange(
        replace(  # type: ignore[arg-type]
            cfg, energy_tol=_DEFAULT_ENERGY_TOL, density_tol=_DEFAULT_DENSITY_TOL
        ),
        n_ao,
        n_aux,
        (n_alpha, n_beta),
        extra_factors=integrals.b_tensor_mp2,
        has_initial_density=False,
    )
    automatic = cfg.backend == "auto"

    ortho = np.ascontiguousarray(
        s_evecs[:, keep] * (1.0 / np.sqrt(s_evals[keep]))[None, :],
        dtype=np.float64,
    )
    h_raw = integrals.kinetic + integrals.nuclear
    h_core = np.ascontiguousarray(0.5 * h_raw + 0.5 * h_raw.T, dtype=np.float64)
    b_tensor = integrals.b_tensor
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    e_nuc = integrals.nuclear_repulsion_energy

    if initial_guess is not None:
        _validate_scf_guess(
            initial_guess, integrals, spin=resolved_spin, lindep_ao=cfg.lindep_ao,
            channels=0, other_start=initial_mo_coefficients,
        )
        initial_mo_coefficients = initial_guess.initial_mo_coefficients
    if initial_mo_coefficients is None:
        _, mo_coeff, u_orth, c_alpha, c_beta, d_alpha, d_beta = _diagonalize_effective_fock(
            h_core,
            ortho,
            n_closed,
            n_alpha,
        )
    else:
        mo_coeff, u_orth = _validate_initial_mo_coefficients(
            initial_mo_coefficients,
            overlap,
            ortho,
            n_ao,
            n_mo,
        )
        c_alpha, c_beta, d_alpha, d_beta = _spin_densities(mo_coeff, n_closed, n_alpha)

    def make_point(
        u_step: np.ndarray,
        mo_step: np.ndarray,
        build: tuple[np.ndarray, np.ndarray, float, float],
        *,
        is_fp32: bool = False,
    ) -> ROHFPoint:
        fa, fb, e_el, e_all = build
        with np.errstate(over="ignore", invalid="ignore"):
            f_eff, f_eff_mo, grad_orth = _build_roothaan_effective_fock(
                fa, fb, mo_step, u_step, overlap, n_closed, n_alpha
            )
        error = float(np.max(np.abs(grad_orth), initial=0.0))
        if not all(np.all(np.isfinite(x)) for x in (fa, fb, e_el, e_all, error)):
            msg = f"RI-ROHF SCF diverged to non-finite values at iteration {iterations}"
            raise ValueError(msg)
        occ = np.zeros(n_mo, dtype=np.float64)
        occ[:n_closed] = 2.0
        occ[n_closed:n_alpha] = 1.0
        return ROHFPoint(
            u_orth=u_step,
            mo_coeff=mo_step,
            f_alpha=fa,
            f_beta=fb,
            f_eff_ao=f_eff,
            gradient=2.0 * f_eff_mo * (occ[None, :] - occ[:, None]),
            max_err=error,
            e_elec=e_el,
            e_tot=e_all,
            energy_error=float(np.finfo(np.float32).eps) * abs(e_el) if is_fp32 else 0.0,
        )

    def evaluate(u_step: np.ndarray) -> ROHFPoint:
        """Build everything at ``u_step`` in float64 on the CPU."""

        mo_step = np.ascontiguousarray(ortho @ u_step, dtype=np.float64)
        ca, cb, da, db = _spin_densities(mo_step, n_closed, n_alpha)
        build = _build_spin_focks_and_energy_cpu(
            h_core, b_tensor, b_flat, da, db, ca, cb, e_nuc, is_closed_shell=is_closed_shell
        )
        return make_point(u_step, mo_step, build)

    diis = PulayDIIS(max_space=cfg.diis_space) if cfg.diis_space > 0 else None
    gemm_infos: list[GemmInfo] = []
    prev_e_tot: float | None = None
    prev_f_eff: np.ndarray | None = None
    adaptive_shift = 0.0

    iterations = 0
    n_diis = min(cfg.max_iterations, _MAX_DIIS_ITERATIONS)
    point: ROHFPoint | None = None
    lowest: ROHFPoint | None = None
    saved: ROHFPoint | None = None
    is_callers_state = False
    if initial_mo_coefficients is not None:
        # Judge the caller's orbitals in float64 on every backend. A stationary state is kept,
        # even a saddle point and even with stability="follow".
        iterations = 1
        point = lowest = evaluate(u_orth)
        # Explicit orbitals can pin a chosen stationary state. A projected
        # starting guess still allows the requested saddle escape.
        is_callers_state = initial_guess is None and point.max_err <= cfg.grad_tol
        if is_callers_state:
            n_diis = 0

    allocator_ctx = bounded_qc_allocator() if backend != "cpu" else nullcontext()
    stream_ctx = mx.stream(mx.gpu) if backend == "mlx_fp32" else nullcontext()
    with allocator_ctx, stream_ctx:
        fp32_builder = (
            _MetalFP32UHFFockBuilder(b_tensor, overlap) if backend == "mlx_fp32" else None
        )
        try:
            for it in range(1, n_diis + 1):
                if it > 1 or point is None:
                    iterations += 1
                    # The last build that max_iterations allows is in float64 already, because
                    # no other build could confirm it.
                    is_fp32 = backend == "mlx_fp32" and iterations < cfg.max_iterations
                    if is_fp32:
                        assert fp32_builder is not None
                        *build, step_infos = fp32_builder.build(
                            h_core, d_alpha, d_beta, c_alpha, c_beta, e_nuc
                        )
                        gemm_infos.extend(step_infos)
                    elif backend == "ozaki":
                        *build, step_infos = _build_spin_focks_and_energy_ozaki(
                            h_core,
                            b_tensor,
                            b_flat,
                            d_alpha,
                            d_beta,
                            c_alpha,
                            c_beta,
                            e_nuc,
                            p_blk_a=p_blk_a,
                            p_blk_b=p_blk_b,
                            config=cfg,
                            is_closed_shell=is_closed_shell,
                        )
                        gemm_infos.extend(step_infos)
                    else:
                        build = _build_spin_focks_and_energy_cpu(
                            h_core,
                            b_tensor,
                            b_flat,
                            d_alpha,
                            d_beta,
                            c_alpha,
                            c_beta,
                            e_nuc,
                            is_closed_shell=is_closed_shell,
                        )
                    point = make_point(u_orth, mo_coeff, tuple(build), is_fp32=is_fp32)

                # The gradient alone decides. The energy error is second order in it.
                is_stationary = point.max_err <= cfg.grad_tol
                if is_stationary and point.energy_error > 0.0:
                    # FP32 rounding can hide a gradient above grad_tol. Go on with the float64
                    # values, and let the minimizer remove what is left.
                    iterations += 1
                    point = evaluate(u_orth)
                if (
                    lowest is None
                    or point.e_tot + point.energy_error < lowest.e_tot + lowest.energy_error
                ):
                    lowest = point
                resort = False
                if is_stationary:
                    # Overlapping levels do not rule out a minimum, but they are common at saddle
                    # points. Save the state and continue once from the sorted levels.
                    eps, _ = _canonicalize_occupation_blocks(
                        point.f_eff_ao, mo_coeff, n_closed, n_alpha
                    )
                    if saved is not None or _is_order_ascending(eps, n_closed, n_alpha):
                        break
                    saved = point
                    resort = True
                    if diis is not None:
                        diis = PulayDIIS(max_space=cfg.diis_space)
                if iterations >= cfg.max_iterations:
                    break
                f_eff_ao, e_tot = point.f_eff_ao, point.e_tot

                # Guard against variational energy rises with safe damping and level shift.
                step_damping = cfg.damping
                if it >= 3 and prev_e_tot is not None and e_tot > prev_e_tot + _ADAPTIVE_RISE_TOL:
                    energy_jump = e_tot - prev_e_tot
                    step_damping = max(cfg.damping, _ADAPTIVE_DAMPING)
                    adaptive_shift = min(1.0, max(adaptive_shift, _ADAPTIVE_LEVEL_SHIFT))
                    if energy_jump > _ADAPTIVE_RESET_TOL and diis is not None:
                        diis = PulayDIIS(max_space=cfg.diis_space)
                elif it >= 3 and prev_e_tot is not None and e_tot <= prev_e_tot:
                    adaptive_shift = 0.5 * adaptive_shift if adaptive_shift > 1e-3 else 0.0

                step_shift = max(cfg.level_shift, adaptive_shift)

                if diis is not None and it >= cfg.diis_start and not resort:
                    grad_orth = 0.5 * (u_orth @ point.gradient @ u_orth.T)
                    f_step = diis.update(f_eff_ao, grad_orth)
                else:
                    f_step = f_eff_ao

                if step_damping > 0.0 and prev_f_eff is not None and not resort:
                    f_step = (1.0 - step_damping) * f_step + step_damping * prev_f_eff
                    f_step = 0.5 * f_step + 0.5 * f_step.T

                (
                    _,
                    mo_next,
                    u_next,
                    ca_next,
                    cb_next,
                    da_next,
                    db_next,
                ) = _diagonalize_effective_fock(
                    f_step,
                    ortho,
                    n_closed,
                    n_alpha,
                    level_shift=0.0 if resort else step_shift,
                    prev_u_orth=u_orth,
                )

                prev_f_eff = f_eff_ao
                prev_e_tot = e_tot
                mo_coeff = mo_next
                u_orth = u_next
                c_alpha = ca_next
                c_beta = cb_next
                d_alpha = da_next
                d_beta = db_next
        finally:
            if fp32_builder is not None:
                fp32_builder.close()

    assert point is not None and lowest is not None
    # Keep the saved state unless something lower was seen. Never keep a state that lies above
    # orbitals already seen.
    if saved is not None and not _is_clearly_lower(lowest, saved):
        point = saved
    elif _is_clearly_lower(lowest, point):
        point = lowest
    # Release what the iterations leave behind.
    lowest = saved = diis = prev_f_eff = None
    if point.max_err > cfg.grad_tol and iterations < cfg.max_iterations:
        if point.energy_error > 0.0:
            iterations += 1
            point = evaluate(point.u_orth)
        point, n_evaluations = minimize_rohf_energy(
            evaluate,
            point,
            b_tensor,
            n_closed,
            n_alpha,
            grad_tol=cfg.grad_tol,
            max_evaluations=cfg.max_iterations - iterations,
        )
        iterations += n_evaluations

    screen: CurvatureScreen | None = None
    stability_moves = 0
    if point.max_err <= cfg.grad_tol and cfg.stability != "off":
        may_move = cfg.stability == "follow" and not is_callers_state
        while True:
            screen = screen_curvature(point, b_tensor, n_closed, n_alpha, refine_mode=may_move)
            budget = cfg.max_iterations - iterations
            if (
                screen.mode is None
                or not may_move
                or stability_moves == _MAX_STABILITY_MOVES
                or budget < _MIN_FOLLOW_BUILDS
            ):
                break
            generator = rotation_matrix(
                _FOLLOW_STEP * screen.mode, rotation_pairs(n_mo, n_closed, n_alpha), n_mo
            )
            start = evaluate(point.u_orth @ scipy.linalg.expm(generator))
            other = evaluate(point.u_orth @ scipy.linalg.expm(-generator))
            if other.e_tot < start.e_tot:
                start = other
            del other
            lower, n_evaluations = minimize_rohf_energy(
                evaluate,
                start,
                b_tensor,
                n_closed,
                n_alpha,
                grad_tol=cfg.grad_tol,
                max_evaluations=budget - 2,
            )
            del start
            iterations += 2 + n_evaluations
            if lower.max_err > cfg.grad_tol or not _is_clearly_lower(lower, point):
                break
            point = lower
            stability_moves += 1
        if screen.status == "unstable":
            msg = (
                "RI-ROHF converged to a saddle point. The energy falls along an orbital rotation "
                f"(curvature {screen.curvature:.1e} Ha or lower)"
            )
            if cfg.stability == "check":
                msg += ". Set ROHFConfig(stability='follow') to look for a lower state"
            elif may_move and cfg.max_iterations - iterations < _MIN_FOLLOW_BUILDS:
                msg += ". Following stopped early, and a larger max_iterations may help"
            # Name the line outside this package, also for calls through run_ri_rohf.
            package = (os.path.dirname(__file__),)
            warnings.warn(msg, RuntimeWarning, skip_file_prefixes=package)

    eps_final, mo_final = _canonicalize_occupation_blocks(
        point.f_eff_ao, point.mo_coeff, n_closed, n_alpha
    )
    _, _, da_final, db_final = _spin_densities(mo_final, n_closed, n_alpha)
    s_squared = 0.5 * float(n_open) * (0.5 * float(n_open) + 1.0)
    multiplicity = n_open + 1

    geom_fp = getattr(integrals, "geometry_fingerprint", None)
    basis_fp = getattr(integrals, "basis_fingerprint", None)
    aux_fp = getattr(integrals, "aux_basis_fingerprint", None)
    geom_basis_fp = getattr(integrals, "geometry_basis_fingerprint", None)
    emb_fp = getattr(integrals, "electronic_embedding_fingerprint", None)
    if emb_fp is None:
        emb_fp = compute_electronic_embedding_fingerprint(
            getattr(integrals, "point_charges", None)
        )
    hcore_fp = getattr(integrals, "core_hamiltonian_fingerprint", None)
    if hcore_fp is None:
        hcore_fp = compute_core_hamiltonian_fingerprint(
            integrals.overlap,
            integrals.kinetic,
            integrals.nuclear,
        )
    eri_s_tol = getattr(integrals, "eri_schwarz_tol", None)

    return ROHFResult(
        total_energy=point.e_tot,
        electronic_energy=point.e_elec,
        nuclear_repulsion_energy=e_nuc,
        mo_coefficients=mo_final,
        orbital_energies=eps_final,
        fock_alpha=point.f_alpha,
        fock_beta=point.f_beta,
        effective_fock=point.f_eff_ao,
        density_alpha=da_final,
        density_beta=db_final,
        overlap_matrix=overlap,
        n_alpha=n_alpha,
        n_beta=n_beta,
        n_closed=n_closed,
        n_open=n_open,
        n_mo=n_mo,
        s_squared=s_squared,
        multiplicity=multiplicity,
        converged=point.max_err <= cfg.grad_tol,
        iterations=iterations,
        max_diis_error=point.max_err,
        backend_used="cpu" if automatic and not gemm_infos else backend,
        gemm_info=tuple(gemm_infos),
        geometry_fingerprint=geom_fp,
        basis_fingerprint=basis_fp,
        aux_basis_fingerprint=aux_fp,
        geometry_basis_fingerprint=geom_basis_fp,
        core_hamiltonian_fingerprint=hcore_fp,
        electronic_embedding_fingerprint=emb_fp,
        eri_precision=_scf_eri_precision(integrals),
        eri_schwarz_tol=eri_s_tol,
        stability="not_checked" if screen is None else screen.status,
        lowest_curvature=(
            None if screen is None or screen.n_products == 0 else screen.curvature
        ),
        stability_moves=stability_moves,
    )


def run_ri_rohf(
    system: MolecularSystem,
    basis: str | BasisSet = "def2-svp",
    *,
    aux_basis: str | BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    config: ROHFConfig | None = None,
    spin: int | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
    initial_mo_coefficients: np.ndarray | None = None,
) -> ROHFResult:
    """Build RI integrals and run restricted open-shell RI-ROHF with optional MM embedding.

    Args:
        system: Target `MolecularSystem` in Bohr with any valid ``spin >= 0``.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
            Defaults to ``"def2-svp"``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            the bundled ``jkfit`` pairing for ``basis`` when omitted.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
        config: Optional `ROHFConfig`. Uses automatic dispatch when omitted.
        spin: Optional spin excess ``n_alpha - n_beta``. Must match
            ``system.spin`` when provided.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals. Defaults to ``1e-15``.
        schwarz_tol: Cauchy-Schwarz shell-triple screening threshold forwarded
            to `build_ri_integrals`. Defaults to ``1e-12``.
        eri_precision: Three-center ERI evaluation precision, ``"fp64"`` or
            ``"fp32"``. Defaults to ``"fp64"``.
        eri_backend: Execution backend for three-center ERIs and point-charge
            embedding integrals, ``"auto"``, ``"cpu"``, or ``"metal"``.
            Defaults to ``"auto"``.
        initial_mo_coefficients: Optional ``(n_ao, n_mo)`` S-orthonormal
            initial spatial orbital matrix.

    Returns:
        Frozen `ROHFResult` with total and electronic energies, canonical
        orbitals, exact spin expectation value, and provenance fingerprints.

    Raises:
        ValueError: If ``system``, ``spin``, basis, embedding, or SCF inputs
            are invalid.
        RuntimeError: If a GPU backend is requested on an unsupported host.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if spin is not None:
        spin_arg = _require_nonneg_int(spin, "spin")
        if spin_arg != system.spin:
            msg = f"spin ({spin_arg}) conflicts with system.spin ({system.spin})"
            raise ValueError(msg)
    integrals = build_ri_integrals(
        system,
        basis,
        aux_basis=aux_basis,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        point_charges=point_charges,
    )
    return run_rohf(
        integrals,
        spin=system.spin,
        config=config,
        initial_mo_coefficients=initial_mo_coefficients,
    )
