"""Open-shell RI-UHF self-consistent field solver in float64 and Metal FP32."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from mlx_atomistic.qc.scf_guess import SCFGuess

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, blas_provider
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._backend import (
    _half_transform_info,
    bounded_qc_allocator,
    ensure_ozaki_available,
    ozaki_effective_budget,
    qc_gemm,
)
from mlx_atomistic.qc._dispatch import (
    _density_exchange_block,
    _half_transform_block,
    plan_exchange,
)
from mlx_atomistic.qc._rohf_newton import CurvatureScreen, second_order_bytes
from mlx_atomistic.qc._uhf_newton import (
    UHFPoint,
    minimize_uhf_energy,
    rotate_orbitals,
    screen_uhf_curvature,
    uhf_orbital_blocks,
)
from mlx_atomistic.qc._ump2_metal import (
    _gpu_coulomb_df,
    _gpu_gemm_fp32_nn,
    _gpu_gemm_fp32_nt,
    _gpu_syrk_df,
)
from mlx_atomistic.qc._validation import (
    _atomic_columns,
    _require_optional_eri_precision,
    _scf_overlap_mask,
    _SCFConvergenceError,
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
from mlx_atomistic.qc.rhf import (
    _MOVED_ELECTRONS,
    _stationary_start_moved,
    _warn_if_start_was_left,
)

UHFBackend = Literal["cpu", "ozaki", "mlx_fp32"]
UHFStability = Literal["not_checked", "unstable", "marginal", "no_instability_found"]

__all__ = [
    "UHFBackend",
    "UHFConfig",
    "UHFResult",
    "run_ri_uhf",
    "run_uhf",
]

_UHF_HOST_BUFFER_CAP_BYTES = 128 << 20
_UHF_GPU_FP32_SLAB_CAP_BYTES = 256 << 20
_UHF_GPU_FP32_RESIDENT_CAP_BYTES = 512 << 20
_SYMMETRY_TOL = 1e-10
_DIIS_MAX_COEFF_NORM = 1e4
_DIIS_RCOND_TOL = 1e-12
_DIIS_COLLINEAR_TOL = 1e-12
# The same limits as in `run_rohf`.
_LOWER_STATE_TOL_HA = 1e-8
_FOLLOW_STEP = 0.3
_MAX_STABILITY_MOVES = 3
_MIN_FOLLOW_BUILDS = 3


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


def _freeze_array(arr: np.ndarray, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if out.shape != expected_shape or not np.all(np.isfinite(out)):
        msg = f"{name} must be a finite float64 array of shape {expected_shape}, got {out.shape}"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class UHFConfig:
    """Configuration for open-shell RI-UHF SCF convergence and symmetry breaking.

    Attributes:
        max_iterations: Maximum number of SCF iterations.
        energy_tol: Total-energy convergence threshold in Hartree.
        density_tol: Maximum spin-channel RMS density-change threshold.
        grad_tol: Maximum absolute orthonormalized commutator threshold across
            alpha and beta spin channels.
        diis_space: Maximum number of joint alpha/beta Fock and error vectors
            retained by CDIIS. Set to ``0`` to disable DIIS.
        diis_start: First 1-indexed iteration at which DIIS extrapolation is
            applied. Values ``0`` and ``1`` both start on the first iteration.
        damping: Linear Fock damping factor in ``[0.0, 1.0)`` blending the new
            Fock matrices with the previous iterate.
        level_shift: Nonnegative virtual-orbital level shift in Hartree applied
            during SCF diagonalization to aid convergence on small-gap systems.
        lindep_ao: Overlap eigenvalue threshold for canonical orthogonalization.
        stability: What to do about saddle points after convergence. ``"check"``
            searches briefly for a rotation that lowers the energy, and warns
            if it finds one. It never changes the state. ``"follow"`` also
            moves along that rotation and minimizes the energy again, up to
            three times. The new state can have lower symmetry and more spin
            contamination. If ``max_iterations`` runs out first, the saddle
            point is returned with a warning. ``"off"`` skips the search. The
            search and the minimization run on the CPU in float64 for every
            backend. After ``"mlx_fp32"`` iterations, the first move needs one
            more Fock build there.
        mix_homo_lumo: If ``True``, break alpha/beta spin symmetry on the
            default initial guess by mixing HOMO and LUMO orbitals in opposite
            directions for alpha and beta spins.
        backend: The default ``"auto"`` chooses CPU or Ozaki-II exchange for
            both spins using tolerance, block size and available Metal memory.
            ``"cpu"`` uses float64 BLAS. ``"ozaki"`` can pre-round input rows
            before the binary64 dot products. Explicit ``"mlx_fp32"`` evaluates
            Coulomb and spin exchange on Metal GPU in exact IEEE-754 float32
            with host float64 accumulation.
        ozaki_workspace_bytes: Metal workspace cap in bytes for Ozaki-II GEMMs.
        ozaki_target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        ozaki_min_dim: Minimum matrix dimension for Ozaki-II dispatch.
        ozaki_min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II dispatch.
    """

    max_iterations: int = 100
    energy_tol: float = 1e-10
    density_tol: float = 1e-8
    grad_tol: float = 1e-8
    diis_space: int = 8
    diis_start: int = 1
    damping: float = 0.0
    level_shift: float = 0.0
    lindep_ao: float = 1e-10
    mix_homo_lumo: bool = False
    backend: Literal["auto", UHFBackend] = "auto"
    ozaki_workspace_bytes: int = MAX_WORKSPACE
    ozaki_target_prefix: Literal[16, 18] = 18
    ozaki_min_dim: int = 256
    ozaki_min_ops: int = 2**31
    stability: Literal["off", "check", "follow"] = "check"

    def __post_init__(self) -> None:
        if not isinstance(self.stability, str) or self.stability not in ("off", "check", "follow"):
            msg = f"stability must be 'off', 'check', or 'follow', got {self.stability!r}"
            raise ValueError(msg)
        max_iter = _require_nonneg_int(self.max_iterations, "max_iterations")
        if max_iter < 1:
            msg = f"max_iterations must be at least 1, got {max_iter}"
            raise ValueError(msg)
        energy_tol = _require_pos_float(self.energy_tol, "energy_tol")
        density_tol = _require_pos_float(self.density_tol, "density_tol")
        grad_tol = _require_pos_float(self.grad_tol, "grad_tol")
        diis_space = _require_nonneg_int(self.diis_space, "diis_space")
        diis_start = _require_nonneg_int(self.diis_start, "diis_start")
        damping = _require_nonneg_float(self.damping, "damping")
        if damping >= 1.0:
            msg = f"damping must lie in [0.0, 1.0), got {damping!r}"
            raise ValueError(msg)
        level_shift = _require_nonneg_float(self.level_shift, "level_shift")
        lindep_ao = _require_nonneg_float(self.lindep_ao, "lindep_ao")
        mix_homo_lumo = _require_bool(self.mix_homo_lumo, "mix_homo_lumo")
        if not isinstance(self.backend, str) or self.backend not in (
            "auto", "cpu", "ozaki", "mlx_fp32"
        ):
            msg = f"backend must be 'auto', 'cpu', 'ozaki', or 'mlx_fp32', got {self.backend!r}"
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
        object.__setattr__(self, "mix_homo_lumo", mix_homo_lumo)
        object.__setattr__(self, "ozaki_workspace_bytes", workspace)
        object.__setattr__(self, "ozaki_target_prefix", target_prefix)
        object.__setattr__(self, "ozaki_min_dim", min_dim)
        object.__setattr__(self, "ozaki_min_ops", min_ops)


@dataclass(frozen=True)
class UHFResult:
    """Result container for an open-shell RI-UHF SCF calculation.

    All array attributes are defensively copied, C-contiguous, and read-only
    float64 arrays.

    Attributes:
        converged: Whether all SCF convergence criteria were satisfied. The
            occupied orbitals are then the lowest ones of the stored Fock
            matrices, which carry no level shift. A converged state can be a
            saddle point. See ``stability``.
        iterations: Number of SCF iterations executed.
        total_energy: Total UHF energy including nuclear repulsion in Hartree.
        electronic_energy: Electronic UHF energy in Hartree.
        nuclear_repulsion_energy: Nuclear repulsion energy in Hartree.
        mo_energies_alpha: Canonical alpha MO eigenvalues ``(n_mo,)``.
        mo_energies_beta: Canonical beta MO eigenvalues ``(n_mo,)``.
        mo_coefficients_alpha: Canonical alpha MO coefficients ``(n_ao, n_mo)``.
        mo_coefficients_beta: Canonical beta MO coefficients ``(n_ao, n_mo)``.
        density_matrix_alpha: Alpha spin density matrix ``(n_ao, n_ao)`` with
            ``Tr(P_alpha S) == n_alpha``.
        density_matrix_beta: Beta spin density matrix ``(n_ao, n_ao)`` with
            ``Tr(P_beta S) == n_beta``.
        overlap_matrix: AO overlap matrix ``(n_ao, n_ao)``.
        fock_matrix_alpha: Final unextrapolated alpha AO Fock matrix ``(n_ao, n_ao)``.
        fock_matrix_beta: Final unextrapolated beta AO Fock matrix ``(n_ao, n_ao)``.
        n_alpha: Number of occupied alpha spin orbitals.
        n_beta: Number of occupied beta spin orbitals.
        n_mo: Number of linearly independent molecular orbitals.
        spin: Spin excess ``n_alpha - n_beta``.
        s_squared: Expectation value ``<S^2>`` of the UHF determinant.
        spin_contamination: Difference ``<S^2> - Sz * (Sz + 1)``.
        multiplicity: Effective spin multiplicity ``sqrt(1 + 4 * <S^2>)``.
        max_diis_error: Final maximum absolute orthonormal commutator entry.
        backend_used: Resolved execution backend (``"cpu"``, ``"ozaki"``, or
            ``"mlx_fp32"``).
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
        electronic_embedding_fingerprint: Optional SHA-256 fingerprint
            capturing the electronic point-charge field independent of
            ``include_nuc_mm``.
        core_hamiltonian_fingerprint: Optional SHA-256 fingerprint binding the
            one-electron overlap, kinetic, and nuclear attraction matrices.
        eri_schwarz_tol: Optional applied Cauchy-Schwarz screening threshold
            propagated from the SCF `RIIntegrals` container.
        eri_precision: Effective three-center SCF integral precision, independent
            of the Fock backend. ``None`` means the precision is unknown.
        stability: Result of the short curvature search. ``"unstable"`` proves a
            saddle point if ``grad_tol`` is 1e-5 or smaller. ``"marginal"`` means
            that the lowest curvature found is within 1e-4 Hartree of zero, as
            for a rotation of an open p shell. ``"no_instability_found"`` does
            not prove a minimum. `analyze_uhf_stability` converges the lowest
            eigenvalues instead. ``"not_checked"`` means that the search was off
            or that the result is unconverged.
        lowest_curvature: Lowest energy curvature ``d^2 E / dt^2`` found, in
            Hartree. This is an upper bound on the lowest eigenvalue of the
            orbital Hessian and twice the value that `analyze_uhf_stability`
            uses. It is ``None`` without a search or any orbital rotation.
        stability_moves: Number of saddle points that ``stability="follow"``
            left behind.
    """

    converged: bool
    iterations: int
    total_energy: float
    electronic_energy: float
    nuclear_repulsion_energy: float
    mo_energies_alpha: np.ndarray
    mo_energies_beta: np.ndarray
    mo_coefficients_alpha: np.ndarray
    mo_coefficients_beta: np.ndarray
    density_matrix_alpha: np.ndarray
    density_matrix_beta: np.ndarray
    overlap_matrix: np.ndarray
    fock_matrix_alpha: np.ndarray
    fock_matrix_beta: np.ndarray
    n_alpha: int
    n_beta: int
    n_mo: int
    spin: int
    s_squared: float
    spin_contamination: float
    multiplicity: float
    max_diis_error: float
    backend_used: UHFBackend = "cpu"
    gemm_info: tuple[GemmInfo, ...] = ()
    geometry_fingerprint: str | None = None
    basis_fingerprint: str | None = None
    aux_basis_fingerprint: str | None = None
    geometry_basis_fingerprint: str | None = None
    electronic_embedding_fingerprint: str | None = None
    core_hamiltonian_fingerprint: str | None = None
    eri_schwarz_tol: float | None = None
    eri_precision: Literal["fp64", "fp32"] | None = None
    stability: UHFStability = "not_checked"
    lowest_curvature: float | None = None
    stability_moves: int = 0

    def __post_init__(self) -> None:
        _require_optional_eri_precision(self.eri_precision)
        if self.stability not in get_args(UHFStability):
            raise ValueError(f"stability must be one of {get_args(UHFStability)}")
        if self.lowest_curvature is not None:
            _require_finite_real_scalar(self.lowest_curvature, "lowest_curvature")
        _require_nonneg_int(self.stability_moves, "stability_moves")
        converged = _require_bool(self.converged, "converged")
        iterations = _require_nonneg_int(self.iterations, "iterations")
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
        n_mo = _require_nonneg_int(self.n_mo, "n_mo")
        spin = _require_nonneg_int(self.spin, "spin")
        if n_alpha < 1:
            msg = f"n_alpha must be at least 1, got {n_alpha}"
            raise ValueError(msg)
        if n_alpha - n_beta != spin:
            msg = f"spin ({spin}) must equal n_alpha - n_beta ({n_alpha - n_beta})"
            raise ValueError(msg)
        if n_mo < n_alpha:
            msg = f"n_mo ({n_mo}) must be at least n_alpha ({n_alpha})"
            raise ValueError(msg)

        s_squared = _require_nonneg_float(self.s_squared, "s_squared")
        spin_contamination = _require_finite_real_scalar(
            self.spin_contamination,
            "spin_contamination",
        )
        multiplicity = _require_pos_float(self.multiplicity, "multiplicity")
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

        c_a_raw = _as_real_f64_contiguous(self.mo_coefficients_alpha, "mo_coefficients_alpha")
        if c_a_raw.ndim != 2 or c_a_raw.shape[0] < n_mo or c_a_raw.shape[1] != n_mo:
            msg = (
                f"mo_coefficients_alpha must have shape (n_ao, {n_mo}) with n_ao >= {n_mo}, "
                f"got {c_a_raw.shape}"
            )
            raise ValueError(msg)
        n_ao = int(c_a_raw.shape[0])

        mo_energies_alpha = _freeze_array(self.mo_energies_alpha, (n_mo,), "mo_energies_alpha")
        mo_energies_beta = _freeze_array(self.mo_energies_beta, (n_mo,), "mo_energies_beta")
        mo_coefficients_alpha = _freeze_array(c_a_raw, (n_ao, n_mo), "mo_coefficients_alpha")
        mo_coefficients_beta = _freeze_array(
            self.mo_coefficients_beta,
            (n_ao, n_mo),
            "mo_coefficients_beta",
        )
        density_matrix_alpha = _freeze_array(
            self.density_matrix_alpha,
            (n_ao, n_ao),
            "density_matrix_alpha",
        )
        density_matrix_beta = _freeze_array(
            self.density_matrix_beta,
            (n_ao, n_ao),
            "density_matrix_beta",
        )
        overlap_matrix = _freeze_array(self.overlap_matrix, (n_ao, n_ao), "overlap_matrix")
        fock_matrix_alpha = _freeze_array(
            self.fock_matrix_alpha,
            (n_ao, n_ao),
            "fock_matrix_alpha",
        )
        fock_matrix_beta = _freeze_array(
            self.fock_matrix_beta,
            (n_ao, n_ao),
            "fock_matrix_beta",
        )
        _check_matrix_finite_and_symmetric(
            density_matrix_alpha,
            "density_matrix_alpha",
            tol=_SYMMETRY_TOL,
        )
        _check_matrix_finite_and_symmetric(
            density_matrix_beta,
            "density_matrix_beta",
            tol=_SYMMETRY_TOL,
        )
        _check_matrix_finite_and_symmetric(
            overlap_matrix,
            "overlap_matrix",
            tol=_SYMMETRY_TOL,
        )
        _check_matrix_finite_and_symmetric(
            fock_matrix_alpha,
            "fock_matrix_alpha",
            tol=_SYMMETRY_TOL,
        )
        _check_matrix_finite_and_symmetric(
            fock_matrix_beta,
            "fock_matrix_beta",
            tol=_SYMMETRY_TOL,
        )

        object.__setattr__(self, "converged", converged)
        object.__setattr__(self, "iterations", iterations)
        object.__setattr__(self, "total_energy", total_energy)
        object.__setattr__(self, "electronic_energy", electronic_energy)
        object.__setattr__(self, "nuclear_repulsion_energy", nuclear_repulsion_energy)
        object.__setattr__(self, "mo_energies_alpha", mo_energies_alpha)
        object.__setattr__(self, "mo_energies_beta", mo_energies_beta)
        object.__setattr__(self, "mo_coefficients_alpha", mo_coefficients_alpha)
        object.__setattr__(self, "mo_coefficients_beta", mo_coefficients_beta)
        object.__setattr__(self, "density_matrix_alpha", density_matrix_alpha)
        object.__setattr__(self, "density_matrix_beta", density_matrix_beta)
        object.__setattr__(self, "overlap_matrix", overlap_matrix)
        object.__setattr__(self, "fock_matrix_alpha", fock_matrix_alpha)
        object.__setattr__(self, "fock_matrix_beta", fock_matrix_beta)
        object.__setattr__(self, "n_alpha", n_alpha)
        object.__setattr__(self, "n_beta", n_beta)
        object.__setattr__(self, "n_mo", n_mo)
        object.__setattr__(self, "spin", spin)
        object.__setattr__(self, "s_squared", s_squared)
        object.__setattr__(self, "spin_contamination", spin_contamination)
        object.__setattr__(self, "multiplicity", multiplicity)
        object.__setattr__(self, "max_diis_error", max_diis_error)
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
        emb_fp = _validate_optional_fingerprint(
            self.electronic_embedding_fingerprint, "electronic_embedding_fingerprint"
        )
        hcore_fp = _validate_optional_fingerprint(
            self.core_hamiltonian_fingerprint, "core_hamiltonian_fingerprint"
        )
        eri_s_tol = _validate_optional_schwarz_tol(
            self.eri_schwarz_tol, "eri_schwarz_tol"
        )

        object.__setattr__(self, "backend_used", self.backend_used)
        object.__setattr__(self, "gemm_info", self.gemm_info)
        object.__setattr__(self, "geometry_fingerprint", geom_fp)
        object.__setattr__(self, "basis_fingerprint", basis_fp)
        object.__setattr__(self, "aux_basis_fingerprint", aux_fp)
        object.__setattr__(self, "geometry_basis_fingerprint", geom_basis_fp)
        object.__setattr__(self, "electronic_embedding_fingerprint", emb_fp)
        object.__setattr__(self, "core_hamiltonian_fingerprint", hcore_fp)
        object.__setattr__(self, "eri_schwarz_tol", eri_s_tol)

    def __eq__(self, other: object) -> bool:
        """Compare two `UHFResult` instances by exact value equality."""

        if not isinstance(other, UHFResult):
            return NotImplemented
        return (
            self.converged == other.converged
            and self.iterations == other.iterations
            and self.total_energy == other.total_energy
            and self.electronic_energy == other.electronic_energy
            and self.nuclear_repulsion_energy == other.nuclear_repulsion_energy
            and self.n_alpha == other.n_alpha
            and self.n_beta == other.n_beta
            and self.n_mo == other.n_mo
            and self.spin == other.spin
            and self.s_squared == other.s_squared
            and self.spin_contamination == other.spin_contamination
            and self.multiplicity == other.multiplicity
            and self.max_diis_error == other.max_diis_error
            and self.backend_used == other.backend_used
            and self.gemm_info == other.gemm_info
            and self.geometry_fingerprint == other.geometry_fingerprint
            and self.basis_fingerprint == other.basis_fingerprint
            and self.aux_basis_fingerprint == other.aux_basis_fingerprint
            and self.geometry_basis_fingerprint == other.geometry_basis_fingerprint
            and self.electronic_embedding_fingerprint == other.electronic_embedding_fingerprint
            and self.core_hamiltonian_fingerprint == other.core_hamiltonian_fingerprint
            and self.eri_schwarz_tol == other.eri_schwarz_tol
            and self.eri_precision == other.eri_precision
            and self.stability == other.stability
            and self.lowest_curvature == other.lowest_curvature
            and self.stability_moves == other.stability_moves
            and np.array_equal(self.mo_energies_alpha, other.mo_energies_alpha)
            and np.array_equal(self.mo_energies_beta, other.mo_energies_beta)
            and np.array_equal(self.mo_coefficients_alpha, other.mo_coefficients_alpha)
            and np.array_equal(self.mo_coefficients_beta, other.mo_coefficients_beta)
            and np.array_equal(self.density_matrix_alpha, other.density_matrix_alpha)
            and np.array_equal(self.density_matrix_beta, other.density_matrix_beta)
            and np.array_equal(self.overlap_matrix, other.overlap_matrix)
            and np.array_equal(self.fock_matrix_alpha, other.fock_matrix_alpha)
            and np.array_equal(self.fock_matrix_beta, other.fock_matrix_beta)
        )


class _JointUHFDIIS:
    """Joint alpha/beta CDIIS using one shared coefficient vector on stacked errors."""

    def __init__(self, max_space: int) -> None:
        self.max_space = max_space
        self._focks_a: list[np.ndarray] = []
        self._focks_b: list[np.ndarray] = []
        self._errors: list[np.ndarray] = []

    def _solve_subset(
        self,
        indices: list[int],
        last_err_norm: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        m = len(indices)
        if m < 2:
            return None
        focks_a = [self._focks_a[idx] for idx in indices]
        focks_b = [self._focks_b[idx] for idx in indices]
        errors = [self._errors[idx] for idx in indices]

        norms = np.empty(m, dtype=np.float64)
        units: list[np.ndarray] = []
        for i, ei in enumerate(errors):
            norm_i = float(np.linalg.norm(ei))
            if not np.isfinite(norm_i) or norm_i <= 0.0:
                return None
            norms[i] = norm_i
            units.append(ei / norm_i)

        c_mat = np.eye(m, dtype=np.float64)
        for i in range(m):
            ui = units[i]
            for j in range(i + 1, m):
                val = float(np.dot(ui, units[j]))
                c_mat[i, j] = val
                c_mat[j, i] = val
        if not np.all(np.isfinite(c_mat)):
            return None

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            d_inv = 1.0 / norms
        if not np.all(np.isfinite(d_inv)):
            return None
        alpha = float(np.linalg.norm(d_inv))
        if not np.isfinite(alpha) or alpha <= 0.0:
            return None
        u_vec = d_inv / alpha

        system = np.empty((m + 1, m + 1), dtype=np.float64)
        system[:m, :m] = c_mat
        system[:m, m] = -u_vec
        system[m, :m] = -u_vec
        system[m, m] = 0.0
        rhs = np.zeros(m + 1, dtype=np.float64)
        rhs[m] = -1.0 / alpha

        try:
            svals = np.linalg.svd(system, compute_uv=False)
            if svals[0] <= 0.0 or svals[-1] <= _DIIS_RCOND_TOL * svals[0]:
                return None
            sol = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            return None

        coeffs = d_inv * sol[:m]
        if (
            not np.all(np.isfinite(coeffs))
            or abs(float(np.sum(coeffs)) - 1.0) > 1e-6
            or float(np.sum(np.abs(coeffs))) > _DIIS_MAX_COEFF_NORM
        ):
            return None

        err_extrap = np.zeros_like(errors[-1], dtype=np.float64)
        for coeff, err in zip(coeffs, errors, strict=True):
            err_extrap += float(coeff) * err
        extrap_norm = float(np.linalg.norm(err_extrap))
        if not np.isfinite(extrap_norm) or extrap_norm > (1.0 + 1e-6) * last_err_norm:
            return None

        fa_extrap = np.zeros_like(focks_a[-1], dtype=np.float64)
        fb_extrap = np.zeros_like(focks_b[-1], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            for coeff, fa, fb in zip(coeffs, focks_a, focks_b, strict=True):
                c_val = float(coeff)
                fa_extrap += c_val * fa
                fb_extrap += c_val * fb
        if not (np.all(np.isfinite(fa_extrap)) and np.all(np.isfinite(fb_extrap))):
            return None
        fa_sym = np.ascontiguousarray(0.5 * fa_extrap + 0.5 * fa_extrap.T, dtype=np.float64)
        fb_sym = np.ascontiguousarray(0.5 * fb_extrap + 0.5 * fb_extrap.T, dtype=np.float64)
        return fa_sym, fb_sym

    def _deduplicate_indices(self, indices: list[int]) -> list[int]:
        kept_rev: list[int] = []
        kept_norms: list[float] = []
        kept_units: list[np.ndarray] = []
        for idx in reversed(indices):
            ei = self._errors[idx]
            norm_i = float(np.linalg.norm(ei))
            if not np.isfinite(norm_i) or norm_i <= 0.0:
                continue
            ui = ei / norm_i
            redundant = False
            for kj, norm_j, uj in zip(kept_rev, kept_norms, kept_units, strict=True):
                ej = self._errors[kj]
                diff_norm = float(np.linalg.norm(ei - ej))
                if not np.isfinite(diff_norm) or diff_norm <= _DIIS_COLLINEAR_TOL * max(
                    norm_i, norm_j
                ):
                    redundant = True
                    break
                cos_val = abs(float(np.dot(ui, uj)))
                if not np.isfinite(cos_val) or 1.0 - cos_val <= _DIIS_COLLINEAR_TOL:
                    redundant = True
                    break
            if not redundant:
                kept_rev.append(idx)
                kept_norms.append(norm_i)
                kept_units.append(ui)
        kept_rev.reverse()
        return kept_rev

    def update(
        self,
        fock_a: np.ndarray,
        fock_b: np.ndarray,
        err_a: np.ndarray,
        err_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        fa_sym = np.ascontiguousarray(0.5 * fock_a + 0.5 * fock_a.T, dtype=np.float64)
        fb_sym = np.ascontiguousarray(0.5 * fock_b + 0.5 * fock_b.T, dtype=np.float64)
        err_joint = np.concatenate([err_a.ravel(), err_b.ravel()])
        if not (
            np.all(np.isfinite(fa_sym))
            and np.all(np.isfinite(fb_sym))
            and np.all(np.isfinite(err_joint))
        ):
            msg = "UHF DIIS received non-finite Fock or commutator arrays"
            raise ValueError(msg)

        self._focks_a.append(fa_sym)
        self._focks_b.append(fb_sym)
        self._errors.append(err_joint)
        if len(self._errors) > self.max_space:
            self._focks_a.pop(0)
            self._focks_b.pop(0)
            self._errors.pop(0)

        n_hist = len(self._errors)
        if n_hist < 2:
            return fa_sym.copy(), fb_sym.copy()

        last_err_norm = float(np.linalg.norm(err_joint))
        if not np.isfinite(last_err_norm) or last_err_norm <= 0.0:
            return fa_sym.copy(), fb_sym.copy()

        for start in range(n_hist - 1):
            window = list(range(start, n_hist))
            solved = self._solve_subset(window, last_err_norm)
            if solved is not None:
                return solved
            if len(window) >= 3:
                dedup = self._deduplicate_indices(window)
                if len(dedup) < len(window) and len(dedup) >= 2:
                    solved = self._solve_subset(dedup, last_err_norm)
                    if solved is not None:
                        return solved

        return fa_sym.copy(), fb_sym.copy()


def _validate_initial_density_pair(
    initial_density: object,
    n_ao: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(initial_density, (tuple, list)) or len(initial_density) != 2:
        msg = "initial_density must be a 2-tuple (density_alpha, density_beta)"
        raise ValueError(msg)
    out: list[np.ndarray] = []
    for raw, name in zip(initial_density, ("density_alpha", "density_beta"), strict=True):
        arr = _as_real_f64_contiguous(raw, name, copy=True)
        if arr.shape != (n_ao, n_ao):
            msg = f"{name} must have shape {(n_ao, n_ao)}, got {arr.shape}"
            raise ValueError(msg)
        _check_matrix_finite_and_symmetric(arr, name, tol=_SYMMETRY_TOL)
        out.append(np.ascontiguousarray(0.5 * arr + 0.5 * arr.T, dtype=np.float64))
    return out[0], out[1]


def _build_spin_exchange_from_mo(b_tensor: np.ndarray, c_occ: np.ndarray) -> np.ndarray:
    n_aux, n_ao, _ = b_tensor.shape
    n_occ = c_occ.shape[1]
    if n_occ == 0:
        return np.zeros((n_ao, n_ao), dtype=np.float64)
    bytes_per_p = max(1, 8 * n_ao * n_occ)
    p_blk = max(1, min(n_aux, _UHF_HOST_BUFFER_CAP_BYTES // bytes_per_p))
    k_mat = np.zeros((n_ao, n_ao), dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        l_pui = (b_tensor[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
        l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
        k_mat += l_2d @ l_2d.T
        del l_pui, l_2d
    return np.ascontiguousarray(0.5 * k_mat + 0.5 * k_mat.T, dtype=np.float64)


def _build_spin_exchange_from_density(b_tensor: np.ndarray, density: np.ndarray) -> np.ndarray:
    n_aux, n_ao, _ = b_tensor.shape
    if not np.any(density):
        return np.zeros((n_ao, n_ao), dtype=np.float64)
    p_blk = max(1, min(n_aux, _UHF_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_ao)))
    k_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_blk = b_tensor[p0:p1]
        t_blk = np.matmul(density, b_blk)
        k_acc += b_blk.reshape(bp * n_ao, n_ao).T @ t_blk.reshape(bp * n_ao, n_ao)
    return np.ascontiguousarray(0.5 * k_acc + 0.5 * k_acc.T, dtype=np.float64)


def _diagonalize_spin_fock(
    fock: np.ndarray,
    ortho: np.ndarray,
    n_occ: int,
    *,
    level_shift: float = 0.0,
    prev_p_orth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f_orth = ortho.T @ fock @ ortho
    f_orth = 0.5 * f_orth + 0.5 * f_orth.T
    if level_shift > 0.0 and prev_p_orth is not None and n_occ > 0:
        n_mo = f_orth.shape[0]
        q_orth = np.eye(n_mo, dtype=np.float64) - prev_p_orth
        f_orth_diag = f_orth + level_shift * q_orth
        f_orth_diag = 0.5 * f_orth_diag + 0.5 * f_orth_diag.T
    else:
        f_orth_diag = f_orth

    eps, c_orth = scipy.linalg.eigh(f_orth_diag, check_finite=False)
    mo_coeff = np.ascontiguousarray(ortho @ c_orth, dtype=np.float64)
    c_occ = np.ascontiguousarray(mo_coeff[:, :n_occ], dtype=np.float64)
    c_orth_occ = np.ascontiguousarray(c_orth[:, :n_occ], dtype=np.float64)
    if n_occ > 0:
        density = c_occ @ c_occ.T
        density = np.ascontiguousarray(0.5 * density + 0.5 * density.T, dtype=np.float64)
        p_orth = c_orth_occ @ c_orth_occ.T
        p_orth = 0.5 * p_orth + 0.5 * p_orth.T
    else:
        n_ao = ortho.shape[0]
        n_mo = ortho.shape[1]
        density = np.zeros((n_ao, n_ao), dtype=np.float64)
        p_orth = np.zeros((n_mo, n_mo), dtype=np.float64)
    return eps, mo_coeff, c_occ, density, p_orth, c_orth_occ


def _build_spin_exchange_from_mo_ozaki(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    *,
    p_blk: int,
    config: UHFConfig,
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
            host_cap_bytes=_UHF_HOST_BUFFER_CAP_BYTES,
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
        del l_2d, k_blk  # Release any exported MLX result before the next block.
        infos.append(info)
    return np.ascontiguousarray(0.5 * k_mat + 0.5 * k_mat.T, dtype=np.float64), infos


def _build_spin_exchange_from_density_ozaki(
    b_tensor: np.ndarray,
    density: np.ndarray,
    *,
    config: UHFConfig,
) -> tuple[np.ndarray, list[GemmInfo]]:
    n_aux, n_ao, _ = b_tensor.shape
    if not np.any(density):
        return np.zeros((n_ao, n_ao), dtype=np.float64), []
    host = ensure_ozaki_available(workspace=config.ozaki_workspace_bytes)
    eff_budget = ozaki_effective_budget(
        config.ozaki_workspace_bytes,
        host.recommended_bytes,
    )
    p_blk = _density_exchange_block(
        n_ao,
        n_aux,
        budget=eff_budget,
        prefix=config.ozaki_target_prefix,
        host_cap_bytes=_UHF_HOST_BUFFER_CAP_BYTES,
    )
    if p_blk < 1:
        return (
            _build_spin_exchange_from_density(b_tensor, density),
            [GemmInfo("blas", "exceeds ozaki workspace", blas=blas_provider())],
        )
    k_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
    d_c = np.ascontiguousarray(density, dtype=np.float64)
    infos: list[GemmInfo] = []
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_2d = b_tensor[p0:p1].reshape(bp * n_ao, n_ao)
        t_2d, info1 = qc_gemm(
            b_2d,
            d_c,
            op_a="N",
            op_b="N",
            backend="ozaki",
            workspace=config.ozaki_workspace_bytes,
            target_prefix=config.ozaki_target_prefix,
            min_dim=config.ozaki_min_dim,
            min_ops=config.ozaki_min_ops,
        )
        infos.append(_half_transform_info(info1, "density"))
        w_2d = np.ascontiguousarray(
            t_2d.reshape(bp, n_ao, n_ao).transpose(0, 2, 1),
            dtype=np.float64,
        ).reshape(bp * n_ao, n_ao)
        del t_2d
        k_blk, info2 = qc_gemm(
            w_2d,
            b_2d,
            op_a="T",
            op_b="N",
            backend="ozaki",
            workspace=config.ozaki_workspace_bytes,
            target_prefix=config.ozaki_target_prefix,
            min_dim=config.ozaki_min_dim,
            min_ops=config.ozaki_min_ops,
        )
        infos.append(info2)
        k_acc += k_blk
        del w_2d, k_blk
    return np.ascontiguousarray(0.5 * k_acc + 0.5 * k_acc.T, dtype=np.float64), infos


def _align_occupied_orbitals(
    c_new: np.ndarray,
    c_ref: np.ndarray,
    overlap: np.ndarray,
) -> np.ndarray:
    if c_new.shape[1] == 0:
        return c_new
    u_mat, _, vt_mat = scipy.linalg.svd(
        c_ref.T @ overlap @ c_new,
        full_matrices=False,
    )
    return np.ascontiguousarray(c_new @ (vt_mat.T @ u_mat.T), dtype=np.float64)


class _MetalFP32UHFFockBuilder:
    """Chunked exact-FP32 Metal Coulomb and exchange builder with host FP64 accumulation."""

    def __init__(self, b_tensor: np.ndarray, overlap: np.ndarray) -> None:
        self._b_tensor = b_tensor
        self._overlap = overlap
        self._n_aux, self._n_ao, _ = b_tensor.shape
        self._p_blk, resident = _memory.admit_fp32_fock(
            self._n_aux, self._n_ao,
            slab_cap=_UHF_GPU_FP32_SLAB_CAP_BYTES,
            resident_cap=_UHF_GPU_FP32_RESIDENT_CAP_BYTES,
        )
        self._b_gpu_full: mx.array | None = None
        self._b_full_bytes = 0
        self._b_full_reported = False
        if resident:
            with np.errstate(over="ignore", invalid="ignore"):
                arr = np.ascontiguousarray(b_tensor, dtype=np.float32)
            self._b_gpu_full = mx.array(arr, dtype=mx.float32)
            mx.eval(self._b_gpu_full)
            self._b_full_bytes = int(arr.nbytes)
        self._prev_p_a: np.ndarray | None = None
        self._prev_p_b: np.ndarray | None = None
        self._anchor: dict[str, np.ndarray] | None = None
        self._anchor_stage = 0

    def close(self) -> None:
        self._b_gpu_full = None

    def _iter_slabs(self) -> Iterator[tuple[int, mx.array, int, bool]]:
        if self._b_gpu_full is not None:
            copy_bytes = 0 if self._b_full_reported else self._b_full_bytes
            self._b_full_reported = True
            if self._p_blk >= self._n_aux:
                yield self._n_aux, self._b_gpu_full, copy_bytes, False
                return
            for p0 in range(0, self._n_aux, self._p_blk):
                p1 = min(self._n_aux, p0 + self._p_blk)
                slab_copy = copy_bytes if p0 == 0 else 0
                yield p1 - p0, self._b_gpu_full[p0:p1], slab_copy, False
            return
        for p0 in range(0, self._n_aux, self._p_blk):
            p1 = min(self._n_aux, p0 + self._p_blk)
            bp = p1 - p0
            with np.errstate(over="ignore", invalid="ignore"):
                arr = np.ascontiguousarray(self._b_tensor[p0:p1], dtype=np.float32)
            yield bp, mx.array(arr, dtype=mx.float32), int(arr.nbytes), True

    @staticmethod
    def _upload_f32(arr: np.ndarray) -> tuple[mx.array, int]:
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.ascontiguousarray(arr, dtype=np.float32)
        return mx.array(raw, dtype=mx.float32), int(raw.nbytes)

    @staticmethod
    def _upload_df(arr: np.ndarray) -> tuple[mx.array, int]:
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.ascontiguousarray(arr, dtype=np.float64).ravel()
            hi = raw.astype(np.float32)
            lo = (raw - hi.astype(np.float64)).astype(np.float32)
            packed = np.ascontiguousarray(
                np.stack([hi, lo], axis=-1).reshape(-1),
                dtype=np.float32,
            )
        return mx.array(packed, dtype=mx.float32), int(packed.nbytes)

    def _build_j_k_full_gpu(
        self,
        p_tot: np.ndarray,
        p_a: np.ndarray,
        p_b: np.ndarray,
        c_occ_a: np.ndarray | None,
        c_occ_b: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[GemmInfo]]:
        n_ao = self._n_ao
        coulomb = np.zeros((n_ao, n_ao), dtype=np.float64)
        k_a = np.zeros((n_ao, n_ao), dtype=np.float64)
        k_b = np.zeros((n_ao, n_ao), dtype=np.float64)
        infos: list[GemmInfo] = []

        p_tot_df, copy_in = self._upload_df(p_tot)
        c_a_gpu: mx.array | None = None
        c_b_gpu: mx.array | None = None
        p_a_gpu: mx.array | None = None
        p_b_gpu: mx.array | None = None
        has_a_dens = c_occ_a is None and bool(np.any(p_a))
        has_b_dens = c_occ_b is None and bool(np.any(p_b))
        n_oa = 0 if c_occ_a is None else int(c_occ_a.shape[1])
        n_ob = 0 if c_occ_b is None else int(c_occ_b.shape[1])

        if c_occ_a is not None and n_oa > 0:
            c_a_gpu, c_bytes = self._upload_f32(c_occ_a)
            copy_in += c_bytes
        elif has_a_dens:
            p_a_gpu, p_bytes = self._upload_f32(p_a)
            copy_in += p_bytes

        if c_occ_b is not None and n_ob > 0:
            c_b_gpu, c_bytes = self._upload_f32(c_occ_b)
            copy_in += c_bytes
        elif has_b_dens:
            p_b_gpu, p_bytes = self._upload_f32(p_b)
            copy_in += p_bytes

        first_slab = True
        for bp, b_blk_gpu, slab_copy_bytes, owns_slab in self._iter_slabs():
            b_flat_gpu = mx.reshape(b_blk_gpu, (bp, n_ao * n_ao))
            j_blk, j_peak, j_out = _gpu_coulomb_df(b_flat_gpu, p_tot_df, n_ao)
            coulomb += j_blk
            slab_peak = j_peak
            slab_copy = slab_copy_bytes + (copy_in if first_slab else 0) + j_out
            first_slab = False
            del b_flat_gpu

            b_2d = mx.reshape(b_blk_gpu, (bp * n_ao, n_ao))
            b_mat_dens: mx.array | None = None

            if c_a_gpu is not None:
                l_pui = mx.reshape(_gpu_gemm_fp32_nn(b_2d, c_a_gpu), (bp, n_ao, n_oa))
                l_2d = mx.reshape(mx.transpose(l_pui, (1, 0, 2)), (n_ao, bp * n_oa))
                k_a_blk, k_peak, k_out = _gpu_syrk_df(l_2d)
                k_a += k_a_blk
                slab_peak = max(
                    slab_peak,
                    int(b_blk_gpu.nbytes + l_pui.nbytes) + k_peak,
                )
                slab_copy += k_out
                del l_pui, l_2d
            elif p_a_gpu is not None:
                b_mat_dens = mx.reshape(mx.transpose(b_blk_gpu, (1, 0, 2)), (n_ao, bp * n_ao))
                w_3d = mx.reshape(_gpu_gemm_fp32_nt(b_2d, p_a_gpu), (bp, n_ao, n_ao))
                w_mat = mx.reshape(mx.transpose(w_3d, (1, 0, 2)), (n_ao, bp * n_ao))
                k_a_blk = _gpu_gemm_fp32_nt(w_mat, b_mat_dens)
                mx.eval(k_a_blk)
                k_a += np.asarray(k_a_blk, dtype=np.float64)
                slab_peak = max(
                    slab_peak,
                    int(
                        b_blk_gpu.nbytes
                        + b_mat_dens.nbytes
                        + w_3d.nbytes
                        + w_mat.nbytes
                        + k_a_blk.nbytes
                    ),
                )
                slab_copy += int(k_a_blk.nbytes)
                del w_3d, w_mat, k_a_blk

            if c_b_gpu is not None:
                l_pui = mx.reshape(_gpu_gemm_fp32_nn(b_2d, c_b_gpu), (bp, n_ao, n_ob))
                l_2d = mx.reshape(mx.transpose(l_pui, (1, 0, 2)), (n_ao, bp * n_ob))
                k_b_blk, k_peak, k_out = _gpu_syrk_df(l_2d)
                k_b += k_b_blk
                slab_peak = max(
                    slab_peak,
                    int(b_blk_gpu.nbytes + l_pui.nbytes) + k_peak,
                )
                slab_copy += k_out
                del l_pui, l_2d
            elif p_b_gpu is not None:
                if b_mat_dens is None:
                    b_mat_dens = mx.reshape(
                        mx.transpose(b_blk_gpu, (1, 0, 2)),
                        (n_ao, bp * n_ao),
                    )
                w_3d = mx.reshape(_gpu_gemm_fp32_nt(b_2d, p_b_gpu), (bp, n_ao, n_ao))
                w_mat = mx.reshape(mx.transpose(w_3d, (1, 0, 2)), (n_ao, bp * n_ao))
                k_b_blk = _gpu_gemm_fp32_nt(w_mat, b_mat_dens)
                mx.eval(k_b_blk)
                k_b += np.asarray(k_b_blk, dtype=np.float64)
                slab_peak = max(
                    slab_peak,
                    int(
                        b_blk_gpu.nbytes
                        + b_mat_dens.nbytes
                        + w_3d.nbytes
                        + w_mat.nbytes
                        + k_b_blk.nbytes
                    ),
                )
                slab_copy += int(k_b_blk.nbytes)
                del w_3d, w_mat, k_b_blk

            if b_mat_dens is not None:
                del b_mat_dens
            del b_2d
            if owns_slab:
                del b_blk_gpu
            infos.append(
                GemmInfo(
                    "gpu_fp32",
                    "mlx_fp32 metal",
                    tiles=1,
                    peak_bytes=slab_peak,
                    copy_bytes=slab_copy,
                )
            )

        del p_tot_df, c_a_gpu, c_b_gpu, p_a_gpu, p_b_gpu
        return (
            0.5 * coulomb + 0.5 * coulomb.T,
            0.5 * k_a + 0.5 * k_a.T,
            0.5 * k_b + 0.5 * k_b.T,
            infos,
        )

    def _build_j_k_delta_gpu(
        self,
        dp: np.ndarray,
        c_ref_a: np.ndarray,
        dc_a: np.ndarray,
        c_ref_b: np.ndarray,
        dc_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[GemmInfo]]:
        n_ao = self._n_ao
        dj = np.zeros((n_ao, n_ao), dtype=np.float64)
        dk_a = np.zeros((n_ao, n_ao), dtype=np.float64)
        dk_b = np.zeros((n_ao, n_ao), dtype=np.float64)
        infos: list[GemmInfo] = []

        dp_df, copy_in = self._upload_df(dp)
        n_oa = int(c_ref_a.shape[1])
        n_ob = int(c_ref_b.shape[1])
        cr_a_gpu: mx.array | None = None
        dc_a_gpu: mx.array | None = None
        cr_b_gpu: mx.array | None = None
        dc_b_gpu: mx.array | None = None

        if n_oa > 0:
            cr_a_gpu, b1 = self._upload_f32(c_ref_a)
            dc_a_gpu, b2 = self._upload_f32(dc_a)
            copy_in += b1 + b2
        if n_ob > 0:
            cr_b_gpu, b1 = self._upload_f32(c_ref_b)
            dc_b_gpu, b2 = self._upload_f32(dc_b)
            copy_in += b1 + b2

        first_slab = True
        for bp, b_blk_gpu, slab_copy_bytes, owns_slab in self._iter_slabs():
            b_flat_gpu = mx.reshape(b_blk_gpu, (bp, n_ao * n_ao))
            dj_blk, j_peak, j_out = _gpu_coulomb_df(b_flat_gpu, dp_df, n_ao)
            dj += dj_blk
            slab_peak = j_peak
            slab_copy = slab_copy_bytes + (copy_in if first_slab else 0) + j_out
            first_slab = False
            del b_flat_gpu

            b_2d = mx.reshape(b_blk_gpu, (bp * n_ao, n_ao))
            if cr_a_gpu is not None and dc_a_gpu is not None:
                l_ref = mx.reshape(_gpu_gemm_fp32_nn(b_2d, cr_a_gpu), (bp, n_ao, n_oa))
                l_dc = mx.reshape(_gpu_gemm_fp32_nn(b_2d, dc_a_gpu), (bp, n_ao, n_oa))
                lr_2d = mx.reshape(mx.transpose(l_ref, (1, 0, 2)), (n_ao, bp * n_oa))
                ld_2d = mx.reshape(mx.transpose(l_dc, (1, 0, 2)), (n_ao, bp * n_oa))
                cross = _gpu_gemm_fp32_nt(lr_2d, ld_2d)
                quad = _gpu_gemm_fp32_nt(ld_2d, ld_2d)
                dk_a_blk = cross + mx.swapaxes(cross, 0, 1) + quad
                mx.eval(dk_a_blk)
                dk_a += np.asarray(dk_a_blk, dtype=np.float64)
                slab_peak = max(
                    slab_peak,
                    int(
                        b_blk_gpu.nbytes
                        + l_ref.nbytes
                        + l_dc.nbytes
                        + lr_2d.nbytes
                        + ld_2d.nbytes
                        + dk_a_blk.nbytes
                    ),
                )
                slab_copy += int(dk_a_blk.nbytes)
                del l_ref, l_dc, lr_2d, ld_2d, cross, quad, dk_a_blk

            if cr_b_gpu is not None and dc_b_gpu is not None:
                l_ref = mx.reshape(_gpu_gemm_fp32_nn(b_2d, cr_b_gpu), (bp, n_ao, n_ob))
                l_dc = mx.reshape(_gpu_gemm_fp32_nn(b_2d, dc_b_gpu), (bp, n_ao, n_ob))
                lr_2d = mx.reshape(mx.transpose(l_ref, (1, 0, 2)), (n_ao, bp * n_ob))
                ld_2d = mx.reshape(mx.transpose(l_dc, (1, 0, 2)), (n_ao, bp * n_ob))
                cross = _gpu_gemm_fp32_nt(lr_2d, ld_2d)
                quad = _gpu_gemm_fp32_nt(ld_2d, ld_2d)
                dk_b_blk = cross + mx.swapaxes(cross, 0, 1) + quad
                mx.eval(dk_b_blk)
                dk_b += np.asarray(dk_b_blk, dtype=np.float64)
                slab_peak = max(
                    slab_peak,
                    int(
                        b_blk_gpu.nbytes
                        + l_ref.nbytes
                        + l_dc.nbytes
                        + lr_2d.nbytes
                        + ld_2d.nbytes
                        + dk_b_blk.nbytes
                    ),
                )
                slab_copy += int(dk_b_blk.nbytes)
                del l_ref, l_dc, lr_2d, ld_2d, cross, quad, dk_b_blk

            del b_2d
            if owns_slab:
                del b_blk_gpu
            infos.append(
                GemmInfo(
                    "gpu_fp32",
                    "mlx_fp32 metal",
                    tiles=1,
                    peak_bytes=slab_peak,
                    copy_bytes=slab_copy,
                )
            )

        del dp_df, cr_a_gpu, dc_a_gpu, cr_b_gpu, dc_b_gpu
        return (
            0.5 * dj + 0.5 * dj.T,
            0.5 * dk_a + 0.5 * dk_a.T,
            0.5 * dk_b + 0.5 * dk_b.T,
            infos,
        )

    def build(
        self,
        h_core: np.ndarray,
        p_a: np.ndarray,
        p_b: np.ndarray,
        c_occ_a: np.ndarray | None,
        c_occ_b: np.ndarray | None,
        e_nuc: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float, list[GemmInfo]]:
        n_ao = self._n_ao
        with np.errstate(over="ignore", invalid="ignore"):
            p_tot = p_a + p_b
            step_prev = (
                max(
                    float(np.linalg.norm(p_a - self._prev_p_a)),
                    float(np.linalg.norm(p_b - self._prev_p_b)),
                )
                / max(1, n_ao)
                if (self._prev_p_a is not None and self._prev_p_b is not None)
                else float("inf")
            )

            # Anchor the FP32 Fock build once SCF nears convergence so float32
            # rounding noise scales with the density step instead of stalling DIIS.
            use_anchor = False
            ca_al = c_occ_a
            cb_al = c_occ_b
            dp = p_tot
            dca = c_occ_a
            dcb = c_occ_b
            if (
                self._anchor is not None
                and c_occ_a is not None
                and c_occ_b is not None
                and np.all(np.isfinite(p_tot))
                and np.all(np.isfinite(c_occ_a))
                and np.all(np.isfinite(c_occ_b))
            ):
                ca_al = _align_occupied_orbitals(c_occ_a, self._anchor["ca"], self._overlap)
                cb_al = _align_occupied_orbitals(c_occ_b, self._anchor["cb"], self._overlap)
                dca = ca_al - self._anchor["ca"]
                dcb = cb_al - self._anchor["cb"]
                dp = p_tot - self._anchor["p_tot"]
                dist = max(
                    float(np.linalg.norm(dca)) / max(1, n_ao),
                    float(np.linalg.norm(dcb)) / max(1, n_ao),
                    float(np.linalg.norm(dp)) / max(1, n_ao),
                )
                if np.isfinite(dist) and dist <= 0.05:
                    use_anchor = True
                else:
                    self._anchor = None
                    self._anchor_stage = 0

            if use_anchor:
                assert self._anchor is not None
                assert dca is not None and dcb is not None
                assert ca_al is not None and cb_al is not None
                dj, dk_a, dk_b, infos = self._build_j_k_delta_gpu(
                    dp,
                    self._anchor["ca"],
                    dca,
                    self._anchor["cb"],
                    dcb,
                )
                coulomb = self._anchor["j"] + dj
                k_a = self._anchor["ka"] + dk_a
                k_b = self._anchor["kb"] + dk_b
                if (
                    self._anchor_stage == 1
                    and np.isfinite(step_prev)
                    and step_prev <= 1e-6
                    and np.all(np.isfinite(coulomb))
                    and np.all(np.isfinite(k_a))
                    and np.all(np.isfinite(k_b))
                ):
                    self._anchor = {
                        "p_tot": p_tot.copy(),
                        "j": coulomb.copy(),
                        "ca": ca_al.copy(),
                        "ka": k_a.copy(),
                        "cb": cb_al.copy(),
                        "kb": k_b.copy(),
                    }
                    self._anchor_stage = 2
            else:
                coulomb, k_a, k_b, infos = self._build_j_k_full_gpu(
                    p_tot,
                    p_a,
                    p_b,
                    c_occ_a,
                    c_occ_b,
                )
                if (
                    c_occ_a is not None
                    and c_occ_b is not None
                    and np.isfinite(step_prev)
                    and step_prev <= 1e-3
                    and np.all(np.isfinite(coulomb))
                    and np.all(np.isfinite(k_a))
                    and np.all(np.isfinite(k_b))
                ):
                    self._anchor = {
                        "p_tot": p_tot.copy(),
                        "j": coulomb.copy(),
                        "ca": c_occ_a.copy(),
                        "ka": k_a.copy(),
                        "cb": c_occ_b.copy(),
                        "kb": k_b.copy(),
                    }
                    self._anchor_stage = 1

            self._prev_p_a = p_a.copy()
            self._prev_p_b = p_b.copy()

            f_a = np.ascontiguousarray(h_core + coulomb - k_a, dtype=np.float64)
            f_a = 0.5 * f_a + 0.5 * f_a.T
            f_b = np.ascontiguousarray(h_core + coulomb - k_b, dtype=np.float64)
            f_b = 0.5 * f_b + 0.5 * f_b.T
            e_elec = 0.5 * (
                float(np.sum(p_a * (h_core + f_a))) + float(np.sum(p_b * (h_core + f_b)))
            )
            e_tot = e_elec + e_nuc
        return f_a, f_b, e_elec, e_tot, infos


def _build_fock_and_energy(
    h_core: np.ndarray,
    b_tensor: np.ndarray,
    b_flat: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    c_occ_a: np.ndarray | None,
    c_occ_b: np.ndarray | None,
    e_nuc: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    n_ao = h_core.shape[0]
    with np.errstate(over="ignore", invalid="ignore"):
        p_tot = p_a + p_b
        v_aux = b_flat @ p_tot.ravel()
        coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
        coulomb = 0.5 * coulomb + 0.5 * coulomb.T

        k_a = (
            _build_spin_exchange_from_mo(b_tensor, c_occ_a)
            if c_occ_a is not None
            else _build_spin_exchange_from_density(b_tensor, p_a)
        )
        k_b = (
            _build_spin_exchange_from_mo(b_tensor, c_occ_b)
            if c_occ_b is not None
            else _build_spin_exchange_from_density(b_tensor, p_b)
        )

        f_a = np.ascontiguousarray(h_core + coulomb - k_a, dtype=np.float64)
        f_a = 0.5 * f_a + 0.5 * f_a.T
        f_b = np.ascontiguousarray(h_core + coulomb - k_b, dtype=np.float64)
        f_b = 0.5 * f_b + 0.5 * f_b.T

        e_elec = 0.5 * (
            float(np.sum(p_a * (h_core + f_a))) + float(np.sum(p_b * (h_core + f_b)))
        )
        e_tot = e_elec + e_nuc
    return f_a, f_b, e_elec, e_tot


def _build_fock_and_energy_ozaki(
    h_core: np.ndarray,
    b_tensor: np.ndarray,
    b_flat: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    c_occ_a: np.ndarray | None,
    c_occ_b: np.ndarray | None,
    e_nuc: float,
    *,
    p_blk_a: int,
    p_blk_b: int,
    config: UHFConfig,
) -> tuple[np.ndarray, np.ndarray, float, float, list[GemmInfo]]:
    n_ao = h_core.shape[0]
    infos: list[GemmInfo] = []
    with np.errstate(over="ignore", invalid="ignore"):
        p_tot = p_a + p_b
        v_aux = b_flat @ p_tot.ravel()
        coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
        coulomb = 0.5 * coulomb + 0.5 * coulomb.T

        if c_occ_a is not None:
            k_a, infos_a = _build_spin_exchange_from_mo_ozaki(
                b_tensor,
                c_occ_a,
                p_blk=p_blk_a,
                config=config,
            )
            infos.extend(infos_a)
        else:
            k_a, infos_a = _build_spin_exchange_from_density_ozaki(
                b_tensor,
                p_a,
                config=config,
            )
            infos.extend(infos_a)

        if c_occ_b is not None:
            k_b, infos_b = _build_spin_exchange_from_mo_ozaki(
                b_tensor,
                c_occ_b,
                p_blk=p_blk_b,
                config=config,
            )
            infos.extend(infos_b)
        else:
            k_b, infos_b = _build_spin_exchange_from_density_ozaki(
                b_tensor,
                p_b,
                config=config,
            )
            infos.extend(infos_b)

        f_a = np.ascontiguousarray(h_core + coulomb - k_a, dtype=np.float64)
        f_a = 0.5 * f_a + 0.5 * f_a.T
        f_b = np.ascontiguousarray(h_core + coulomb - k_b, dtype=np.float64)
        f_b = 0.5 * f_b + 0.5 * f_b.T

        e_elec = 0.5 * (
            float(np.sum(p_a * (h_core + f_a))) + float(np.sum(p_b * (h_core + f_b)))
        )
        e_tot = e_elec + e_nuc
    return f_a, f_b, e_elec, e_tot, infos


def _compute_spin_diagnostics(
    c_orth_occ_a: np.ndarray,
    c_orth_occ_b: np.ndarray,
    n_alpha: int,
    n_beta: int,
) -> tuple[float, float, float]:
    """Compute exact UHF spin diagnostics in the orthonormal MO basis."""

    sz = 0.5 * (n_alpha - n_beta)
    s_exact = sz * (sz + 1.0)
    if n_beta == 0:
        overlap_trace = 0.0
    else:
        # Compute S_ab directly from orthonormal eigenvectors to avoid cond(S)
        # roundoff amplification in C_a^T S C_b on near-linearly-dependent bases.
        s_ab = c_orth_occ_a.T @ c_orth_occ_b
        overlap_trace = float(np.sum(s_ab * s_ab))
    raw_s2 = s_exact + float(n_beta) - overlap_trace
    # Clamp only tiny negative floating-point noise on exact singlet determinants.
    if raw_s2 < 0.0 and raw_s2 > -1e-11:
        s_squared = 0.0
    elif raw_s2 < 0.0:
        msg = f"computed <S^2> is significantly negative ({raw_s2:.3e})"
        raise ValueError(msg)
    else:
        s_squared = raw_s2
    spin_contamination = s_squared - s_exact
    multiplicity = float(np.sqrt(1.0 + 4.0 * s_squared))
    return s_squared, spin_contamination, multiplicity


def _initial_guess(
    h_core: np.ndarray,
    overlap: np.ndarray,
    ortho: np.ndarray,
    n_alpha: int,
    n_beta: int,
    *,
    mix_homo_lumo: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build initial alpha/beta guess densities using core (1e) or GWH (>1e)."""

    n_ao = ortho.shape[0]
    n_mo = ortho.shape[1]
    if n_alpha + n_beta == 1:
        f_guess = h_core
    else:
        s_diag = np.diag(overlap)
        h_diag = np.diag(h_core)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            raw_eps = h_diag / s_diag
        eps_ao = np.where((s_diag > 0.0) & np.isfinite(raw_eps), raw_eps, 0.0)
        f_guess = 0.5 * 1.75 * overlap * (eps_ao[:, None] + eps_ao[None, :])
        np.fill_diagonal(f_guess, h_diag)
        f_guess = 0.5 * f_guess + 0.5 * f_guess.T

    f_orth_guess = ortho.T @ f_guess @ ortho
    f_orth_guess = 0.5 * f_orth_guess + 0.5 * f_orth_guess.T
    _, c_orth_guess = scipy.linalg.eigh(f_orth_guess, check_finite=False)

    c_orth_a = c_orth_guess.copy()
    c_orth_b = c_orth_guess.copy()
    if mix_homo_lumo and n_beta >= 1 and n_mo > n_alpha:
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        ha, la = n_alpha - 1, n_alpha
        hb, lb = n_beta - 1, n_beta
        va_h = c_orth_guess[:, ha]
        va_l = c_orth_guess[:, la]
        vb_h = c_orth_guess[:, hb]
        vb_l = c_orth_guess[:, lb]
        c_orth_a[:, ha] = inv_sqrt2 * (va_h + va_l)
        c_orth_a[:, la] = inv_sqrt2 * (-va_h + va_l)
        c_orth_b[:, hb] = inv_sqrt2 * (vb_h - vb_l)
        c_orth_b[:, lb] = inv_sqrt2 * (vb_h + vb_l)

    c_occ_a = np.ascontiguousarray(ortho @ c_orth_a[:, :n_alpha], dtype=np.float64)
    p_a = c_occ_a @ c_occ_a.T
    p_a = np.ascontiguousarray(0.5 * p_a + 0.5 * p_a.T, dtype=np.float64)
    p_orth_a = c_orth_a[:, :n_alpha] @ c_orth_a[:, :n_alpha].T
    p_orth_a = 0.5 * p_orth_a + 0.5 * p_orth_a.T

    if n_beta > 0:
        c_occ_b = np.ascontiguousarray(ortho @ c_orth_b[:, :n_beta], dtype=np.float64)
        p_b = c_occ_b @ c_occ_b.T
        p_b = np.ascontiguousarray(0.5 * p_b + 0.5 * p_b.T, dtype=np.float64)
        p_orth_b = c_orth_b[:, :n_beta] @ c_orth_b[:, :n_beta].T
        p_orth_b = 0.5 * p_orth_b + 0.5 * p_orth_b.T
    else:
        c_occ_b = np.zeros((n_ao, 0), dtype=np.float64)
        p_b = np.zeros((n_ao, n_ao), dtype=np.float64)
        p_orth_b = np.zeros((n_mo, n_mo), dtype=np.float64)

    return c_occ_a, c_occ_b, p_a, p_b, p_orth_a, p_orth_b


def _check_saddle_point(
    cfg: UHFConfig,
    point: UHFPoint,
    evaluate: Callable[[tuple[np.ndarray, np.ndarray]], UHFPoint],
    b_tensor: np.ndarray,
    ortho: np.ndarray,
    n_occ: tuple[int, int],
    *,
    iterations: int,
    is_callers_state: bool,
) -> tuple[UHFPoint, CurvatureScreen, int, int]:
    """Search a converged state for a way down, and take it for ``stability="follow"``.

    Returns the final state, its last search, the number of saddle points left behind and the
    number of Fock builds so far. Without a move, the caller keeps the state it has.
    """

    may_move = cfg.stability == "follow" and not is_callers_state
    needs_rebuild = cfg.backend == "mlx_fp32"
    moves = 0
    while True:
        screen = screen_uhf_curvature(point, b_tensor, n_occ, refine_mode=may_move)
        budget = cfg.max_iterations - iterations - needs_rebuild
        if (
            screen.mode is None
            or not may_move
            or moves == _MAX_STABILITY_MOVES
            or budget < _MIN_FOLLOW_BUILDS
        ):
            break
        if needs_rebuild:
            # Compare energies in float64 from here on.
            point = evaluate(point.u_orth)
            iterations += 1
            needs_rebuild = False
        step = _FOLLOW_STEP * screen.mode
        start = evaluate(rotate_orbitals(point.u_orth, step, n_occ))
        other = evaluate(rotate_orbitals(point.u_orth, -step, n_occ))
        if other.e_tot < start.e_tot:
            start = other
        del other
        lower, n_evaluations = minimize_uhf_energy(
            evaluate, start, b_tensor, n_occ, grad_tol=cfg.grad_tol, max_evaluations=budget - 2
        )
        del start
        iterations += 2 + n_evaluations
        if lower.max_err > cfg.grad_tol or lower.e_tot >= point.e_tot - _LOWER_STATE_TOL_HA:
            break
        # The result holds the lowest orbitals of its Fock matrices, as after the SCF.
        moved = 0.0
        for fock, u, n in zip(lower.focks, lower.u_orth, n_occ, strict=True):
            p_orth = _diagonalize_spin_fock(fock, ortho, n)[4]
            moved = max(moved, 0.5 * float(np.sum((p_orth - u[:, :n] @ u[:, :n].T) ** 2)))
        if moved > cfg.density_tol:
            break
        point = lower
        moves += 1
    if screen.status == "unstable":
        msg = (
            "RI-UHF converged to a saddle point. The energy falls along an orbital rotation "
            f"(curvature {screen.curvature:.1e} Ha or lower)"
        )
        if cfg.stability == "check":
            msg += ". Set UHFConfig(stability='follow') to look for a lower state"
        elif may_move and cfg.max_iterations - iterations - needs_rebuild < _MIN_FOLLOW_BUILDS:
            msg += ". Following stopped early, and a larger max_iterations may help"
        # Name the line outside this package, also for calls through other drivers.
        warnings.warn(msg, RuntimeWarning, skip_file_prefixes=(os.path.dirname(__file__),))
    return point, screen, moves, iterations


def run_uhf(
    system_or_integrals: MolecularSystem | RIIntegrals,
    basis: str | BasisSet | None = None,
    *,
    aux_basis: str | BasisSet | None = None,
    aux_basis_mp2: str | BasisSet | None = None,
    spin: int | None = None,
    spherical: bool | None = None,
    lindep: float | None = None,
    pair_screen_tol: float | None = None,
    schwarz_tol: float | None = None,
    eri_precision: Literal["fp64", "fp32"] | None = None,
    eri_backend: Literal["auto", "cpu", "metal"] | None = None,
    config: UHFConfig | None = None,
    initial_density: tuple[np.ndarray, np.ndarray] | None = None,
    initial_guess: SCFGuess | None = None,
    point_charges: PointChargeField | None = None,
) -> UHFResult:
    """Run open-shell resolution-of-the-identity UHF on CPU or Metal GPU.

    Supports exact CPU float64, Apple10 Ozaki-II FP64, and Metal FP32 backends
    via ``UHFConfig.backend``. Accepts either a prebuilt `RIIntegrals` container
    (mirroring `run_rhf`) or a `MolecularSystem` together with an orbital
    ``basis`` (autonomous integral construction via `build_ri_integrals`). When
    SCF does not converge within ``config.max_iterations``, ``total_energy``,
    ``electronic_energy``, ``fock_matrix_*``, and ``max_diis_error`` reflect
    the final SCF density while ``mo_energies_*``, ``mo_coefficients_*``,
    ``density_matrix_*``, and ``s_squared`` come from one canonical
    diagonalization of those final Fock matrices (matching `run_rhf`).

    Convergence means that the energy is stationary, not that it is a minimum.
    The default start can end at a saddle point far above another UHF state. By
    default a short curvature search follows and warns about a saddle point.
    ``config.stability="follow"`` also looks for the lower state. The search is
    brief, so `analyze_uhf_stability`, or `summarize_scf` with its
    ``check_stability_with`` argument, gives a stricter answer. None of these
    checks proves the lowest energy, so compare several starts when the state
    matters. See ``initial_density`` for the states that following keeps.

    Args:
        system_or_integrals: Either a `MolecularSystem` or a validated
            `RIIntegrals` container.
        basis: Orbital basis name or `BasisSet`, required when
            ``system_or_integrals`` is a `MolecularSystem` and forbidden when
            it is `RIIntegrals`.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet` for
            autonomous builds.
        aux_basis_mp2: Optional MP2 auxiliary basis name or `BasisSet` for
            autonomous builds.
        spin: Spin excess ``n_alpha - n_beta >= 0``. Defaults to
            ``system.spin`` for `MolecularSystem` or ``n_electrons % 2`` for
            `RIIntegrals`.
        spherical: Optional spherical/Cartesian override for autonomous builds.
        lindep: Optional auxiliary metric cutoff passed to
            `build_ri_integrals` (defaults to ``1e-12`` for autonomous builds
            and is forbidden with prebuilt `RIIntegrals`).
        pair_screen_tol: Optional shell-pair screening tolerance passed to
            `build_ri_integrals` (defaults to ``1e-12`` for autonomous builds
            and is forbidden with prebuilt `RIIntegrals`).
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            passed to `build_ri_integrals` (defaults to ``1e-12`` for
            autonomous builds and is forbidden with prebuilt `RIIntegrals`).
        eri_precision: Optional three-center ERI evaluation precision,
            ``"fp64"`` or ``"fp32"``, passed to `build_ri_integrals` (defaults
            to ``"fp64"`` for autonomous builds and is forbidden with prebuilt
            `RIIntegrals`).
        eri_backend: Optional three-center ERI and point-charge embedding
            execution backend, ``"auto"``, ``"cpu"``, or ``"metal"``, passed to
            `build_ri_integrals` (defaults to ``"auto"`` for autonomous builds
            and is forbidden with prebuilt `RIIntegrals`). When
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.
        config: Optional `UHFConfig`. Uses defaults when omitted.
        initial_guess: Guess from `project_scf_guess` or `minao_scf_guess` for
            these integrals. Mutually exclusive with `initial_density`.
        initial_density: Optional ``(P_alpha, P_beta)`` symmetric AO density
            matrices. Cannot be combined with ``config.mix_homo_lumo=True``.
            A state that is stationary within ``config.grad_tol`` is kept,
            also with ``stability="follow"``. The exception is a state with an
            occupied orbital above an empty one. The run replaces it with a
            ``RuntimeWarning``, and ``"follow"`` can continue from there.
        point_charges: Optional classical `PointChargeField` for autonomous
            `MolecularSystem` builds. Forbidden when ``system_or_integrals`` is
            a prebuilt `RIIntegrals`.

    Returns:
        Frozen `UHFResult` with converged energies, spin diagnostics, and
        read-only alpha and beta orbitals, densities, and Fock matrices.

    Raises:
        ValueError: If spin parity, orbital counts, overlap PSD check,
            autonomous build arguments, or ``initial_density`` are invalid, or
            if Fock matrices or energies become non-finite during SCF.
        RuntimeError: If ``config.backend="ozaki"`` or
            ``config.backend="mlx_fp32"`` is requested on an unsupported host.
    """

    cfg = UHFConfig() if config is None else config
    if not isinstance(cfg, UHFConfig):
        msg = f"config must be a UHFConfig instance, got {type(cfg).__name__}"
        raise ValueError(msg)

    if isinstance(system_or_integrals, RIIntegrals):
        if (
            basis is not None
            or aux_basis is not None
            or aux_basis_mp2 is not None
            or spherical is not None
            or lindep is not None
            or pair_screen_tol is not None
            or schwarz_tol is not None
            or eri_precision is not None
            or eri_backend is not None
            or point_charges is not None
        ):
            msg = (
                "basis, aux_basis, aux_basis_mp2, spherical, lindep, "
                "pair_screen_tol, schwarz_tol, eri_precision, eri_backend, "
                "and point_charges cannot be passed when calling run_uhf "
                "with prebuilt RIIntegrals"
            )
            raise ValueError(msg)
        integrals = system_or_integrals
        resolved_spin = (
            integrals.n_electrons % 2
            if spin is None
            else _require_nonneg_int(spin, "spin")
        )
    elif isinstance(system_or_integrals, MolecularSystem):
        if basis is None:
            msg = "basis must be provided when calling run_uhf with a MolecularSystem"
            raise ValueError(msg)
        system = system_or_integrals
        if spin is not None:
            spin_arg = _require_nonneg_int(spin, "spin")
            if spin_arg != system.spin:
                msg = f"spin ({spin_arg}) conflicts with system.spin ({system.spin})"
                raise ValueError(msg)
        resolved_spin = system.spin
        integrals = build_ri_integrals(
            system,
            basis,
            aux_basis=aux_basis,
            aux_basis_mp2=aux_basis_mp2,
            spherical=spherical,
            lindep=1e-12 if lindep is None else lindep,
            pair_screen_tol=1e-12 if pair_screen_tol is None else pair_screen_tol,
            schwarz_tol=1e-12 if schwarz_tol is None else schwarz_tol,
            eri_precision="fp64" if eri_precision is None else eri_precision,
            eri_backend="auto" if eri_backend is None else eri_backend,
            point_charges=point_charges,
        )
    else:
        msg = (
            "system_or_integrals must be a MolecularSystem or RIIntegrals, "
            f"got {type(system_or_integrals).__name__}"
        )
        raise ValueError(msg)

    is_density_given = initial_density is not None
    if (is_density_given or initial_guess is not None) and cfg.mix_homo_lumo:
        msg = "mix_homo_lumo=True cannot be combined with explicit initial_density"
        raise ValueError(msg)

    n_elec = integrals.n_electrons
    if resolved_spin > n_elec:
        msg = f"spin ({resolved_spin}) cannot exceed n_electrons ({n_elec})"
        raise ValueError(msg)
    if (n_elec - resolved_spin) % 2 != 0:
        msg = f"n_electrons ({n_elec}) and spin ({resolved_spin}) have inconsistent parity"
        raise ValueError(msg)
    n_alpha = (n_elec + resolved_spin) // 2
    n_beta = (n_elec - resolved_spin) // 2
    n_ao = integrals.n_ao
    n_aux = integrals.n_aux
    atomic_cols = _atomic_columns(initial_guess)
    n_rotations = n_alpha * (n_ao - n_alpha) + n_beta * (n_ao - n_beta)
    after = second_order_bytes(n_ao, n_rotations, searches=True, moves=cfg.stability == "follow")
    _memory.admit_scf(
        integrals, channels=2, history=min(cfg.diis_space, cfg.max_iterations),
        exchange_columns=max((n_alpha, *atomic_cols)) if initial_density is None else n_ao,
        after_bytes=0 if cfg.stability == "off" else after,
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
    backend, (p_blk_a, p_blk_b, *atomic_blks) = plan_exchange(
        cfg,
        n_ao,
        n_aux,
        (n_alpha, n_beta, *atomic_cols),
        extra_factors=integrals.b_tensor_mp2,
        has_initial_density=initial_density is not None,
    )
    automatic = cfg.backend == "auto"
    if automatic:
        cfg = replace(cfg, backend=backend)

    ortho = np.ascontiguousarray(
        s_evecs[:, keep] * (1.0 / np.sqrt(s_evals[keep]))[None, :],
        dtype=np.float64,
    )
    h_raw = integrals.kinetic + integrals.nuclear
    h_core = np.ascontiguousarray(0.5 * h_raw + 0.5 * h_raw.T, dtype=np.float64)
    b_tensor = integrals.b_tensor
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    e_nuc = integrals.nuclear_repulsion_energy

    c_occ_a: np.ndarray | None
    c_occ_b: np.ndarray | None
    init_pair: tuple[np.ndarray, np.ndarray] | None = None
    callers_state: tuple[np.ndarray, np.ndarray] | None = None  # Stationary as it was given.
    if initial_guess is not None:
        _validate_scf_guess(
            initial_guess, integrals, spin=resolved_spin, lindep_ao=cfg.lindep_ao,
            channels=2, other_start=initial_density,
        )
        (p_a, p_b), (c_occ_a, c_occ_b) = initial_guess._start(2)
        if not atomic_cols:
            initial_density = init_pair = (p_a, p_b)
        # A sum of atomic densities is no state that the caller chose, so it
        # follows the rules of the default start below.
    elif initial_density is None:
        c_occ_a, c_occ_b, p_a, p_b, p_orth_a, p_orth_b = _initial_guess(
            h_core,
            overlap,
            ortho,
            n_alpha,
            n_beta,
            mix_homo_lumo=cfg.mix_homo_lumo,
        )
    else:
        init_pair = p_a, p_b = _validate_initial_density_pair(initial_density, n_ao)
        c_occ_a = c_occ_b = None
    if initial_guess is not None or initial_density is not None:
        s_x = overlap @ ortho
        p_orth_a = s_x.T @ p_a @ s_x
        p_orth_a = 0.5 * p_orth_a + 0.5 * p_orth_a.T
        p_orth_b = s_x.T @ p_b @ s_x
        p_orth_b = 0.5 * p_orth_b + 0.5 * p_orth_b.T

    diis = _JointUHFDIIS(max_space=cfg.diis_space) if cfg.diis_space > 0 else None
    gemm_infos: list[GemmInfo] = []
    prev_e_tot: float | None = None
    prev_p_a: np.ndarray | None = None
    prev_p_b: np.ndarray | None = None
    prev_f_a: np.ndarray | None = None
    prev_f_b: np.ndarray | None = None
    # A stationary initial_density of the caller that the SCF leaves. A guess may be left silently.
    start: tuple[np.ndarray, np.ndarray] | None = None
    dual_escape_seen = cfg.level_shift == 0.0
    final_orbitals: (
        tuple[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ]
        | None
    ) = None

    converged = False
    iterations = 0
    max_err = float("inf")
    f_a = h_core
    f_b = h_core
    e_elec = 0.0
    e_tot = e_nuc

    allocator_ctx = bounded_qc_allocator() if cfg.backend != "cpu" else nullcontext()
    stream_ctx = mx.stream(mx.gpu) if cfg.backend == "mlx_fp32" else nullcontext()
    with allocator_ctx, stream_ctx:
        fp32_builder = (
            _MetalFP32UHFFockBuilder(b_tensor, overlap) if cfg.backend == "mlx_fp32" else None
        )
        try:
            for it in range(1, cfg.max_iterations + 1):
                iterations = it
                if cfg.backend == "cpu":
                    f_a, f_b, e_elec, e_tot = _build_fock_and_energy(
                        h_core,
                        b_tensor,
                        b_flat,
                        p_a,
                        p_b,
                        c_occ_a,
                        c_occ_b,
                        e_nuc,
                    )
                elif cfg.backend == "ozaki":
                    f_a, f_b, e_elec, e_tot, step_infos = _build_fock_and_energy_ozaki(
                        h_core,
                        b_tensor,
                        b_flat,
                        p_a,
                        p_b,
                        c_occ_a,
                        c_occ_b,
                        e_nuc,
                        # The factor of an atomic start has its own width.
                        p_blk_a=atomic_blks[0] if it == 1 and atomic_blks else p_blk_a,
                        p_blk_b=atomic_blks[0] if it == 1 and atomic_blks else p_blk_b,
                        config=cfg,
                    )
                    gemm_infos.extend(step_infos)
                else:
                    assert fp32_builder is not None
                    f_a, f_b, e_elec, e_tot, step_infos = fp32_builder.build(
                        h_core,
                        p_a,
                        p_b,
                        c_occ_a,
                        c_occ_b,
                        e_nuc,
                    )
                    gemm_infos.extend(step_infos)
                if not (
                    np.all(np.isfinite(f_a))
                    and np.all(np.isfinite(f_b))
                    and np.isfinite(e_elec)
                    and np.isfinite(e_tot)
                ):
                    msg = (
                        f"RI-UHF Fock matrix or energy diverged to non-finite values "
                        f"at iteration {it}"
                    )
                    raise _SCFConvergenceError(msg)

                if c_occ_a is not None:
                    f_orth_a = ortho.T @ f_a @ ortho
                    f_orth_a = 0.5 * f_orth_a + 0.5 * f_orth_a.T
                    err_a = f_orth_a @ p_orth_a - p_orth_a @ f_orth_a
                else:
                    comm_a = f_a @ p_a @ overlap - overlap @ p_a @ f_a
                    err_a = ortho.T @ comm_a @ ortho
                if c_occ_b is not None:
                    f_orth_b = ortho.T @ f_b @ ortho
                    f_orth_b = 0.5 * f_orth_b + 0.5 * f_orth_b.T
                    err_b = f_orth_b @ p_orth_b - p_orth_b @ f_orth_b
                else:
                    comm_b = f_b @ p_b @ overlap - overlap @ p_b @ f_b
                    err_b = ortho.T @ comm_b @ ortho
                max_err = max(float(np.max(np.abs(err_a))), float(np.max(np.abs(err_b))))
                if not np.isfinite(max_err):
                    msg = f"RI-UHF orbital gradient diverged to non-finite values at iteration {it}"
                    raise _SCFConvergenceError(msg)
                if it == 1 and is_density_given and max_err <= cfg.grad_tol:
                    callers_state = (p_a, p_b)

                if (
                    it >= 2
                    and prev_e_tot is not None
                    and prev_p_a is not None
                    and prev_p_b is not None
                ):
                    delta_e = abs(e_tot - prev_e_tot)
                    rms_d = max(
                        float(np.linalg.norm(p_a - prev_p_a)) / n_ao,
                        float(np.linalg.norm(p_b - prev_p_b)) / n_ao,
                    )
                    if (
                        delta_e <= cfg.energy_tol
                        and rms_d <= cfg.density_tol
                        and max_err <= cfg.grad_tol
                    ):
                        # The result holds the lowest orbitals of these unshifted Fock matrices.
                        # Certify only if they reproduce the accepted densities. A stationary
                        # density with an occupied orbital above an empty one does not pass.
                        unsh_a = _diagonalize_spin_fock(f_a, ortho, n_alpha)
                        unsh_b = _diagonalize_spin_fock(f_b, ortho, n_beta)
                        _, _, c_a_u, p_a_u, p_orth_a_u, _ = unsh_a
                        _, _, c_b_u, p_b_u, p_orth_b_u, _ = unsh_b
                        moved_a = 0.5 * float(np.sum((p_orth_a_u - p_orth_a) ** 2))
                        moved_b = 0.5 * float(np.sum((p_orth_b_u - p_orth_b) ** 2))
                        if cfg.level_shift > 0.0:
                            rms_unsh = max(
                                float(np.linalg.norm(p_a_u - p_a)) / n_ao,
                                float(np.linalg.norm(p_b_u - p_b)) / n_ao,
                            )
                            is_same_state = rms_unsh <= cfg.density_tol
                        else:
                            # Electrons that change orbital. The residual that grad_tol allows
                            # enters only in second order.
                            is_same_state = max(moved_a, moved_b) <= cfg.density_tol
                        if is_same_state:
                            final_orbitals = (unsh_a, unsh_b)
                            converged = True
                            break
                        del unsh_a, unsh_b
                        if it == cfg.max_iterations:
                            break
                        if is_density_given and init_pair is not None and start is None:
                            moved_init = _stationary_start_moved(init_pair, (p_a, p_b), overlap)
                            if moved_init is not None and moved_init <= _MOVED_ELECTRONS:
                                start = (p_a, p_b)
                        if min(moved_a, moved_b) > cfg.density_tol:
                            if dual_escape_seen:
                                # Moving both spins at once can swap two states forever.
                                # Move alpha first and test beta in the new field.
                                c_b_u, p_b_u, p_orth_b_u = c_occ_b, p_b, p_orth_b
                            dual_escape_seen = True
                        if diis is not None:
                            diis = _JointUHFDIIS(max_space=cfg.diis_space)
                        prev_p_a = p_a
                        prev_p_b = p_b
                        prev_f_a = f_a
                        prev_f_b = f_b
                        prev_e_tot = e_tot
                        p_a = p_a_u
                        p_b = p_b_u
                        c_occ_a = c_a_u
                        c_occ_b = c_b_u
                        p_orth_a = p_orth_a_u
                        p_orth_b = p_orth_b_u
                        continue

                if it == cfg.max_iterations and it > 1:
                    break

                if diis is not None and it >= cfg.diis_start:
                    f_step_a, f_step_b = diis.update(f_a, f_b, err_a, err_b)
                else:
                    f_step_a, f_step_b = f_a, f_b

                if cfg.damping > 0.0 and prev_f_a is not None and prev_f_b is not None:
                    f_step_a = (1.0 - cfg.damping) * f_step_a + cfg.damping * prev_f_a
                    f_step_b = (1.0 - cfg.damping) * f_step_b + cfg.damping * prev_f_b
                    f_step_a = 0.5 * f_step_a + 0.5 * f_step_a.T
                    f_step_b = 0.5 * f_step_b + 0.5 * f_step_b.T

                _, _, c_occ_a_next, p_a_next, p_orth_a_next, _ = _diagonalize_spin_fock(
                    f_step_a,
                    ortho,
                    n_alpha,
                    level_shift=cfg.level_shift,
                    prev_p_orth=p_orth_a,
                )
                _, _, c_occ_b_next, p_b_next, p_orth_b_next, _ = _diagonalize_spin_fock(
                    f_step_b,
                    ortho,
                    n_beta,
                    level_shift=cfg.level_shift,
                    prev_p_orth=p_orth_b,
                )

                # Handle already-stationary 1-step guesses (1e H/H2+ or exact initial_density)
                # using unshifted aufbau orbitals plus energy and electron-count checks.
                if it == 1 and max_err <= cfg.grad_tol:
                    unsh_1 = (
                        (
                            _diagonalize_spin_fock(f_a, ortho, n_alpha),
                            _diagonalize_spin_fock(f_b, ortho, n_beta),
                        )
                        if cfg.level_shift > 0.0
                        else None
                    )
                    if unsh_1 is not None:
                        _, _, c_a_u, p_a_u, p_orth_a_u, _ = unsh_1[0]
                        _, _, c_b_u, p_b_u, p_orth_b_u, _ = unsh_1[1]
                    else:
                        c_a_u, p_a_u, p_orth_a_u = c_occ_a_next, p_a_next, p_orth_a_next
                        c_b_u, p_b_u, p_orth_b_u = c_occ_b_next, p_b_next, p_orth_b_next

                    rms_d1 = max(
                        float(np.linalg.norm(p_a_u - p_a)) / n_ao,
                        float(np.linalg.norm(p_b_u - p_b)) / n_ao,
                    )
                    de1 = abs(
                        float(np.sum((p_a_u - p_a) * f_a)) + float(np.sum((p_b_u - p_b) * f_b))
                    )
                    tr_err = max(
                        abs(float(np.sum(p_a * overlap)) - float(n_alpha)),
                        abs(float(np.sum(p_b * overlap)) - float(n_beta)),
                    )
                    if (
                        rms_d1 <= cfg.density_tol
                        and de1 <= cfg.energy_tol
                        and tr_err <= cfg.density_tol
                    ):
                        final_orbitals = unsh_1
                        converged = True
                        break
                    del unsh_1
                    if is_density_given:
                        start = (p_a, p_b)
                    if cfg.level_shift > 0.0 and rms_d1 > cfg.density_tol:
                        # Escape non-aufbau initial_density instead of letting level_shift lock it.
                        moved_1a = 0.5 * float(np.sum((p_orth_a_u - p_orth_a) ** 2))
                        moved_1b = 0.5 * float(np.sum((p_orth_b_u - p_orth_b) ** 2))
                        if min(moved_1a, moved_1b) > cfg.density_tol:
                            dual_escape_seen = True
                        c_occ_a_next, p_a_next, p_orth_a_next = c_a_u, p_a_u, p_orth_a_u
                        c_occ_b_next, p_b_next, p_orth_b_next = c_b_u, p_b_u, p_orth_b_u
                        if diis is not None:
                            diis = _JointUHFDIIS(max_space=cfg.diis_space)

                if it == cfg.max_iterations:
                    break

                prev_p_a = p_a
                prev_p_b = p_b
                prev_f_a = f_a
                prev_f_b = f_b
                prev_e_tot = e_tot
                p_a = p_a_next
                p_b = p_b_next
                c_occ_a = c_occ_a_next
                c_occ_b = c_occ_b_next
                p_orth_a = p_orth_a_next
                p_orth_b = p_orth_b_next
        finally:
            if fp32_builder is not None:
                fp32_builder.close()

    # Diagonalize the final unextrapolated, unshifted Fock matrices for canonical MOs.
    if final_orbitals is not None:
        unsh_a, unsh_b = final_orbitals
    else:
        unsh_a = _diagonalize_spin_fock(f_a, ortho, n_alpha)
        unsh_b = _diagonalize_spin_fock(f_b, ortho, n_beta)
    if converged and start is not None:
        _warn_if_start_was_left("RI-UHF", start, (unsh_a[3], unsh_b[3]), overlap)
    screen: CurvatureScreen | None = None
    stability_moves = 0
    if converged and cfg.stability != "off":
        # Release what the iterations leave behind.
        diis = prev_p_a = prev_p_b = prev_f_a = prev_f_b = None
        n_occ = (n_alpha, n_beta)

        def make_point(
            u_orth: tuple[np.ndarray, np.ndarray],
            mo_coeff: tuple[np.ndarray, np.ndarray],
            build: tuple[np.ndarray, np.ndarray, float, float],
        ) -> UHFPoint:
            focks = (build[0], build[1])
            error = 0.0
            for fock, u, n in zip(focks, u_orth, n_occ, strict=True):
                f_orth, p_orth = ortho.T @ fock @ ortho, u[:, :n] @ u[:, :n].T
                error = max(error, float(np.max(np.abs(f_orth @ p_orth - p_orth @ f_orth))))
            if not np.all(np.isfinite((error, *build[2:]))):
                msg = "RI-UHF diverged to non-finite values after a saddle point"
                raise _SCFConvergenceError(msg)
            _, gradient, _ = uhf_orbital_blocks(mo_coeff, focks, n_occ)
            return UHFPoint(u_orth, mo_coeff, focks, gradient, error, build[2], build[3])

        def evaluate(u_orth: tuple[np.ndarray, np.ndarray]) -> UHFPoint:
            """Build everything at ``u_orth`` in float64 on the CPU."""

            mo_coeff = (ortho @ u_orth[0], ortho @ u_orth[1])
            occ_a = np.ascontiguousarray(mo_coeff[0][:, :n_alpha])
            occ_b = np.ascontiguousarray(mo_coeff[1][:, :n_beta])
            p_a, p_b = occ_a @ occ_a.T, occ_b @ occ_b.T
            p_a, p_b = 0.5 * (p_a + p_a.T), 0.5 * (p_b + p_b.T)
            build = _build_fock_and_energy(
                h_core, b_tensor, b_flat, p_a, p_b, occ_a, occ_b, e_nuc
            )
            return make_point(u_orth, mo_coeff, build)

        u_orth = (ortho.T @ (overlap @ unsh_a[1]), ortho.T @ (overlap @ unsh_b[1]))
        found = make_point(u_orth, (unsh_a[1], unsh_b[1]), (f_a, f_b, e_elec, e_tot))
        # Tight limits can take more than one iteration to confirm the state that was given.
        is_callers_state = False
        if callers_state is not None:
            moved = _stationary_start_moved(callers_state, (unsh_a[3], unsh_b[3]), overlap)
            is_callers_state = moved is not None and moved <= _MOVED_ELECTRONS
        final, screen, stability_moves, iterations = _check_saddle_point(
            cfg, found, evaluate, b_tensor, ortho, n_occ,
            iterations=iterations, is_callers_state=is_callers_state,
        )
        if stability_moves:
            f_a, f_b = final.focks
            e_elec, e_tot, max_err = final.e_elec, final.e_tot, final.max_err
            unsh_a = _diagonalize_spin_fock(f_a, ortho, n_alpha)
            unsh_b = _diagonalize_spin_fock(f_b, ortho, n_beta)
    eps_a, c_a, _, p_a_f, _, c_orth_occ_a_f = unsh_a
    eps_b, c_b, _, p_b_f, _, c_orth_occ_b_f = unsh_b
    s_squared, spin_contamination, multiplicity = _compute_spin_diagnostics(
        c_orth_occ_a_f,
        c_orth_occ_b_f,
        n_alpha,
        n_beta,
    )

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

    return UHFResult(
        converged=converged,
        iterations=iterations,
        total_energy=e_tot,
        electronic_energy=e_elec,
        nuclear_repulsion_energy=e_nuc,
        mo_energies_alpha=eps_a,
        mo_energies_beta=eps_b,
        mo_coefficients_alpha=c_a,
        mo_coefficients_beta=c_b,
        density_matrix_alpha=p_a_f,
        density_matrix_beta=p_b_f,
        overlap_matrix=overlap,
        fock_matrix_alpha=f_a,
        fock_matrix_beta=f_b,
        n_alpha=n_alpha,
        n_beta=n_beta,
        n_mo=n_mo,
        spin=resolved_spin,
        s_squared=s_squared,
        spin_contamination=spin_contamination,
        multiplicity=multiplicity,
        max_diis_error=max_err,
        backend_used="cpu" if automatic and not gemm_infos else cfg.backend,
        gemm_info=tuple(gemm_infos),
        geometry_fingerprint=geom_fp,
        basis_fingerprint=basis_fp,
        aux_basis_fingerprint=aux_fp,
        geometry_basis_fingerprint=geom_basis_fp,
        electronic_embedding_fingerprint=emb_fp,
        core_hamiltonian_fingerprint=hcore_fp,
        eri_schwarz_tol=eri_s_tol,
        eri_precision=_scf_eri_precision(integrals),
        stability="not_checked" if screen is None else screen.status,
        lowest_curvature=(
            None if screen is None or math.isinf(screen.curvature) else screen.curvature
        ),
        stability_moves=stability_moves,
    )


def run_ri_uhf(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    config: UHFConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
    initial_density_alpha: np.ndarray | None = None,
    initial_density_beta: np.ndarray | None = None,
) -> UHFResult:
    """Build RI integrals and run open-shell RI-UHF with optional MM embedding.

    Args:
        system: Target `MolecularSystem` in Bohr with any valid ``spin >= 0``.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            the bundled ``jkfit`` pairing for ``basis`` when omitted.
        config: Optional `UHFConfig`. Uses defaults when omitted.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding.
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
            Defaults to ``"auto"``. Follows `build_ri_integrals`: when
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.
        initial_density_alpha: Optional symmetric ``(n_ao, n_ao)`` initial
            alpha density matrix. Must be paired with ``initial_density_beta``.
        initial_density_beta: Optional symmetric ``(n_ao, n_ao)`` initial beta
            density matrix. Must be paired with ``initial_density_alpha``.

    Returns:
        Frozen `UHFResult` with converged energies, spin diagnostics, and
        read-only alpha and beta orbitals, densities, and Fock matrices.

    Raises:
        ValueError: If only one of ``initial_density_alpha`` and
            ``initial_density_beta`` is provided, or if any system, basis,
            embedding, or SCF validation fails.
        RuntimeError: If a GPU backend is requested on an unsupported host.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if (initial_density_alpha is None) != (initial_density_beta is None):
        msg = "initial_density_alpha and initial_density_beta must both be provided or both be None"
        raise ValueError(msg)
    init_pair = (
        None
        if initial_density_alpha is None or initial_density_beta is None
        else (initial_density_alpha, initial_density_beta)
    )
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
    return run_uhf(
        integrals,
        spin=system.spin,
        config=config,
        initial_density=init_pair,
    )
