"""Closed-shell RI-CCSD and RI-CCSD(T) correlation energy solver in float64."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._ccsd_triples import (
    _SEMICANON_OFFDIAG_TOL,
    _triples_workspace_bytes,
    compute_triples_from_mo,
)
from mlx_atomistic.qc._validation import validate_scf_identity, validate_scf_integrals_pair
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _check_matrix_finite_and_symmetric,
    _correlation_factor,
)
from mlx_atomistic.qc.molecule import _CHEMCORE_ORBITALS, MolecularSystem
from mlx_atomistic.qc.rhf import RHFResult

if TYPE_CHECKING:
    from mlx_atomistic.qc.ladder_thc import _CorrectedLadder

__all__ = [
    "RICCSDConfig",
    "RICCSDResult",
    "RICCSDTriplesAdmissionError",
    "compute_riccsd_triples",
    "run_riccsd",
]

_CCSD_HALF_TRANSFORM_CAP_BYTES = 64 << 20
_CCSD_VVVV_SCRATCH_CAP_BYTES = 64 << 20
_DIIS_MAX_COEFF_NORM = 1e4
_DIIS_RCOND_TOL = 1e-12
_DIIS_COLLINEAR_TOL = 1e-12
_ORTHO_TOL = 1e-8
_OVERLAP_MATCH_TOL = 1e-10
_T2_SYMMETRY_TOL = 1e-10
# Added to the residual that a supplied CCSD result records, in Hartree. Repeated SCF runs
# differ by far less, and a changed orbital sign gives about 1e-2.
_SUPPLIED_AMPLITUDE_RESIDUAL_TOL = 1e-6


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


def _require_damping(value: object) -> float:
    out = _require_finite_real_scalar(value, "damping")
    if out < 0.0 or out >= 1.0:
        msg = f"damping must lie in [0.0, 1.0), got {out!r}"
        raise ValueError(msg)
    return out


@dataclass(frozen=True)
class RICCSDConfig:
    """Configuration for closed-shell RI-CCSD and RI-CCSD(T) calculations.

    Attributes:
        n_frozen: Explicit number of lowest occupied orbitals to freeze.
        frozen_core: If ``True``, freeze core orbitals using ``system`` atomic
            numbers matching PySCF ``chemcore``. Cannot be combined with
            ``n_frozen > 0``.
        include_triples: If ``True``, also evaluate the perturbative triples
            correction ``E_(T)`` after CCSD convergence.
        max_iterations: Maximum number of CCSD amplitude iterations.
        energy_tol: Correlation-energy convergence threshold in Hartree.
        amplitude_tol: Convergence threshold on the maximum absolute CCSD
            amplitude residual ``max(||r1||_inf, ||r2||_inf)``.
        diis_space: Maximum number of amplitude and residual vectors retained
            by Pulay DIIS. Set to ``0`` to disable DIIS.
        diis_start: First 1-indexed iteration at which DIIS extrapolation is
            applied. Values ``0`` and ``1`` both start on the first iteration.
        damping: Optional linear mixing factor in ``[0.0, 1.0)`` blending the
            new amplitudes with the previous iterate.
    """

    n_frozen: int = 0
    frozen_core: bool = False
    include_triples: bool = False
    max_iterations: int = 80
    energy_tol: float = 1e-10
    amplitude_tol: float = 1e-8
    diis_space: int = 8
    diis_start: int = 1
    damping: float = 0.0

    def __post_init__(self) -> None:
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        frozen_core = _require_bool(self.frozen_core, "frozen_core")
        include_triples = _require_bool(self.include_triples, "include_triples")
        if frozen_core and n_frozen > 0:
            msg = "frozen_core=True cannot be combined with n_frozen > 0"
            raise ValueError(msg)
        max_iterations = _require_nonneg_int(self.max_iterations, "max_iterations")
        if max_iterations < 1:
            msg = f"max_iterations must be at least 1, got {max_iterations}"
            raise ValueError(msg)
        energy_tol = _require_pos_float(self.energy_tol, "energy_tol")
        amplitude_tol = _require_pos_float(self.amplitude_tol, "amplitude_tol")
        diis_space = _require_nonneg_int(self.diis_space, "diis_space")
        diis_start = _require_nonneg_int(self.diis_start, "diis_start")
        damping = _require_damping(self.damping)

        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "frozen_core", frozen_core)
        object.__setattr__(self, "include_triples", include_triples)
        object.__setattr__(self, "max_iterations", max_iterations)
        object.__setattr__(self, "energy_tol", energy_tol)
        object.__setattr__(self, "amplitude_tol", amplitude_tol)
        object.__setattr__(self, "diis_space", diis_space)
        object.__setattr__(self, "diis_start", diis_start)
        object.__setattr__(self, "damping", damping)


@dataclass(frozen=True)
class RICCSDResult:
    """Result container for closed-shell RI-CCSD and RI-CCSD(T) calculations.

    All amplitude arrays are read-only C-contiguous float64 arrays.

    Attributes:
        converged: Whether the CCSD amplitude and energy criteria were met.
        iterations: Number of CCSD iterations executed.
        rhf_energy: Reference total RHF energy in Hartree.
        correlation_energy: Converged CCSD correlation energy in Hartree.
        triples_energy: Perturbative triples correction ``E_(T)`` in Hartree
            when ``include_triples=True`` and CCSD converged, otherwise ``None``.
        total_energy: Total energy ``rhf_energy + correlation_energy +
            (triples_energy or 0.0)`` in Hartree.
        mp2_energy: Iteration-0 RI-MP2 correlation energy from initial doubles.
        t1: Singles amplitudes of shape ``(n_occ_active, n_virt)``.
        t2: Doubles amplitudes of shape
            ``(n_occ_active, n_occ_active, n_virt, n_virt)``.
        t1_diagnostic: Lee-Taylor T1 diagnostic ``||t1||_F / sqrt(2 * n_occ_active)``.
        max_residual: Final maximum absolute amplitude residual.
        n_frozen: Number of frozen core occupied orbitals.
        n_occ_active: Number of correlated occupied orbitals.
        n_virt: Number of virtual orbitals.
    """

    converged: bool
    iterations: int
    rhf_energy: float
    correlation_energy: float
    triples_energy: float | None
    total_energy: float
    mp2_energy: float
    t1: np.ndarray
    t2: np.ndarray
    t1_diagnostic: float
    max_residual: float
    n_frozen: int
    n_occ_active: int
    n_virt: int

    def __post_init__(self) -> None:
        converged = _require_bool(self.converged, "converged")
        iterations = _require_nonneg_int(self.iterations, "iterations")
        rhf_energy = _require_finite_real_scalar(self.rhf_energy, "rhf_energy")
        correlation_energy = _require_finite_real_scalar(
            self.correlation_energy,
            "correlation_energy",
        )
        triples_energy: float | None = None
        if self.triples_energy is not None:
            triples_energy = _require_finite_real_scalar(
                self.triples_energy,
                "triples_energy",
            )
        total_energy = _require_finite_real_scalar(self.total_energy, "total_energy")
        mp2_energy = _require_finite_real_scalar(self.mp2_energy, "mp2_energy")
        t1_diagnostic = _require_finite_real_scalar(self.t1_diagnostic, "t1_diagnostic")
        if t1_diagnostic < 0.0:
            msg = f"t1_diagnostic must be nonnegative, got {t1_diagnostic!r}"
            raise ValueError(msg)
        max_residual = _require_finite_real_scalar(self.max_residual, "max_residual")
        if max_residual < 0.0:
            msg = f"max_residual must be nonnegative, got {max_residual!r}"
            raise ValueError(msg)
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        n_occ_active = _require_nonneg_int(self.n_occ_active, "n_occ_active")
        n_virt = _require_nonneg_int(self.n_virt, "n_virt")

        t1_arr = _as_real_f64_contiguous(self.t1, "t1", copy=True)
        if t1_arr.shape != (n_occ_active, n_virt) or not np.all(np.isfinite(t1_arr)):
            msg = (
                f"t1 must be a finite float64 array of shape {(n_occ_active, n_virt)}, "
                f"got {t1_arr.shape}"
            )
            raise ValueError(msg)
        t1_arr.setflags(write=False)

        t2_arr = _as_real_f64_contiguous(self.t2, "t2", copy=True)
        expected_t2 = (n_occ_active, n_occ_active, n_virt, n_virt)
        if t2_arr.shape != expected_t2 or not np.all(np.isfinite(t2_arr)):
            msg = f"t2 must be a finite float64 array of shape {expected_t2}, got {t2_arr.shape}"
            raise ValueError(msg)
        t2_arr.setflags(write=False)

        object.__setattr__(self, "converged", converged)
        object.__setattr__(self, "iterations", iterations)
        object.__setattr__(self, "rhf_energy", rhf_energy)
        object.__setattr__(self, "correlation_energy", correlation_energy)
        object.__setattr__(self, "triples_energy", triples_energy)
        object.__setattr__(self, "total_energy", total_energy)
        object.__setattr__(self, "mp2_energy", mp2_energy)
        object.__setattr__(self, "t1", t1_arr)
        object.__setattr__(self, "t2", t2_arr)
        object.__setattr__(self, "t1_diagnostic", t1_diagnostic)
        object.__setattr__(self, "max_residual", max_residual)
        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "n_occ_active", n_occ_active)
        object.__setattr__(self, "n_virt", n_virt)

    def __eq__(self, other: object) -> bool:
        """Compare two `RICCSDResult` instances by exact value equality."""

        if not isinstance(other, RICCSDResult):
            return NotImplemented
        return (
            self.converged == other.converged
            and self.iterations == other.iterations
            and self.rhf_energy == other.rhf_energy
            and self.correlation_energy == other.correlation_energy
            and self.triples_energy == other.triples_energy
            and self.total_energy == other.total_energy
            and self.mp2_energy == other.mp2_energy
            and self.t1_diagnostic == other.t1_diagnostic
            and self.max_residual == other.max_residual
            and self.n_frozen == other.n_frozen
            and self.n_occ_active == other.n_occ_active
            and self.n_virt == other.n_virt
            and np.array_equal(self.t1, other.t1)
            and np.array_equal(self.t2, other.t2)
        )


class RICCSDTriplesAdmissionError(MemoryError):
    """A resource check stopped triples after CCSD had converged.

    Attributes:
        ccsd_result: Completed CCSD result with no triples correction. Pass
            it to `compute_riccsd_triples` with the same reference and factors
            when resources permit.
    """

    ccsd_result: RICCSDResult


class _VectorDIIS:
    """Pulay DIIS extrapolator for flattened CCSD amplitude and residual vectors."""

    def __init__(self, max_space: int) -> None:
        self.max_space = max_space
        self._vectors: list[np.ndarray] = []
        self._errors: list[np.ndarray] = []

    def _solve_subset(self, indices: list[int], last_err_norm: float) -> np.ndarray | None:
        m = len(indices)
        if m < 2:
            return None
        vectors = [self._vectors[idx] for idx in indices]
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

        v_extrap = np.zeros_like(vectors[-1], dtype=np.float64)
        for coeff, vec in zip(coeffs, vectors, strict=True):
            v_extrap += float(coeff) * vec
        if not np.all(np.isfinite(v_extrap)):
            return None
        return v_extrap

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

    def update(self, vec: np.ndarray, err: np.ndarray, *, copy: bool = True) -> np.ndarray:
        copy_mode = True if copy else None
        v_copy = np.array(vec, dtype=np.float64, copy=copy_mode, order="C")
        e_copy = np.array(err, dtype=np.float64, copy=copy_mode, order="C")
        if not (np.all(np.isfinite(v_copy)) and np.all(np.isfinite(e_copy))):
            msg = "DIIS received non-finite CCSD amplitudes or residuals"
            raise ValueError(msg)
        self._vectors.append(v_copy)
        self._errors.append(e_copy)
        if len(self._vectors) > self.max_space:
            self._vectors.pop(0)
            self._errors.pop(0)

        n_hist = len(self._vectors)
        if n_hist < 2:
            return v_copy.copy()

        last_err_norm = float(np.linalg.norm(e_copy))
        if not np.isfinite(last_err_norm) or last_err_norm <= 0.0:
            return v_copy.copy()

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

        return v_copy.copy()


def _validate_rhf_and_resolve_b(
    rhf: RHFResult,
    integrals: RIIntegrals | None,
    b_tensor: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, int, int, np.ndarray, bool]:
    if not isinstance(rhf, RHFResult):
        msg = f"rhf must be an RHFResult instance, got {type(rhf).__name__}"
        raise ValueError(msg)
    if not isinstance(rhf.converged, bool) or not rhf.converged:
        msg = "RI-CCSD requires a converged RHFResult"
        raise ValueError(msg)

    rhf_energy = _require_finite_real_scalar(rhf.total_energy, "rhf.total_energy")
    rhf_e_nuc = _require_finite_real_scalar(
        rhf.nuclear_repulsion_energy,
        "rhf.nuclear_repulsion_energy",
    )
    n_mo = _require_nonneg_int(rhf.n_mo, "rhf.n_mo")
    n_occ = _require_nonneg_int(rhf.n_occ, "rhf.n_occ")

    mo_coeff = _as_real_f64_contiguous(rhf.mo_coefficients, "rhf.mo_coefficients")
    eps_all = _as_real_f64_contiguous(rhf.orbital_energies, "rhf.orbital_energies")
    fock_ao = _as_real_f64_contiguous(rhf.fock_matrix, "rhf.fock_matrix")
    overlap_ao = _as_real_f64_contiguous(rhf.overlap_matrix, "rhf.overlap_matrix")

    if mo_coeff.ndim != 2 or mo_coeff.shape[0] < 1:
        msg = f"rhf.mo_coefficients must have shape (n_ao, n_mo), got {mo_coeff.shape}"
        raise ValueError(msg)
    n_ao = int(mo_coeff.shape[0])
    if n_mo < 1 or n_mo > n_ao or n_occ > n_mo:
        msg = f"invalid orbital counts: n_ao={n_ao}, n_mo={n_mo}, n_occ={n_occ}"
        raise ValueError(msg)
    if mo_coeff.shape != (n_ao, n_mo) or eps_all.shape != (n_mo,):
        msg = "rhf orbital arrays have inconsistent shapes"
        raise ValueError(msg)
    if fock_ao.shape != (n_ao, n_ao) or overlap_ao.shape != (n_ao, n_ao):
        msg = "rhf AO matrices must have shape (n_ao, n_ao)"
        raise ValueError(msg)
    if not (np.all(np.isfinite(mo_coeff)) and np.all(np.isfinite(eps_all))):
        msg = "rhf orbital arrays must contain only finite values"
        raise ValueError(msg)
    _check_matrix_finite_and_symmetric(fock_ao, "rhf.fock_matrix")
    _check_matrix_finite_and_symmetric(overlap_ao, "rhf.overlap_matrix")
    fock_sym = 0.5 * fock_ao + 0.5 * fock_ao.T
    overlap_sym = 0.5 * overlap_ao + 0.5 * overlap_ao.T

    # Check MO orthonormality C^T S C == I.
    metric_mo = mo_coeff.T @ overlap_sym @ mo_coeff
    ortho_err = float(np.max(np.abs(metric_mo - np.eye(n_mo, dtype=np.float64))))
    if not np.isfinite(ortho_err) or ortho_err > _ORTHO_TOL:
        msg = (
            "rhf.mo_coefficients must be orthonormal under rhf.overlap_matrix "
            f"(max error {ortho_err:.3e} > {_ORTHO_TOL:.1e})"
        )
        raise ValueError(msg)

    if integrals is not None:
        if not isinstance(integrals, RIIntegrals):
            msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
            raise ValueError(msg)
        if integrals.n_ao != n_ao:
            msg = f"integrals.n_ao ({integrals.n_ao}) does not match rhf AO count ({n_ao})"
            raise ValueError(msg)
        if integrals.n_electrons != 2 * n_occ:
            msg = (
                f"integrals.n_electrons ({integrals.n_electrons}) does not match "
                f"2 * rhf.n_occ ({2 * n_occ})"
            )
            raise ValueError(msg)
        ov_diff = float(np.max(np.abs(integrals.overlap - overlap_sym)))
        if ov_diff > _OVERLAP_MATCH_TOL:
            msg = (
                "integrals.overlap does not match rhf.overlap_matrix "
                f"(max diff {ov_diff:.3e} > {_OVERLAP_MATCH_TOL:.1e})"
            )
            raise ValueError(msg)
        nuc_diff = abs(float(integrals.nuclear_repulsion_energy) - rhf_e_nuc)
        if nuc_diff > _OVERLAP_MATCH_TOL:
            msg = (
                "integrals.nuclear_repulsion_energy does not match rhf.nuclear_repulsion_energy "
                f"(diff {nuc_diff:.3e} > {_OVERLAP_MATCH_TOL:.1e})"
            )
            raise ValueError(msg)

    if b_tensor is not None:
        resolved_b, symmetrize = _correlation_factor(b_tensor, n_ao)
        return (
            mo_coeff,
            fock_sym,
            overlap_sym,
            rhf_energy,
            n_ao,
            n_mo,
            n_occ,
            resolved_b,
            symmetrize,
        )

    if integrals is None:
        msg = "either integrals or b_tensor must be provided"
        raise ValueError(msg)

    selected = integrals.b_tensor_mp2 if integrals.b_tensor_mp2 is not None else integrals.b_tensor
    return (
        mo_coeff,
        fock_sym,
        overlap_sym,
        rhf_energy,
        n_ao,
        n_mo,
        n_occ,
        selected,
        False,
    )


def _require_same_reference(
    rhf: RHFResult, integrals: RIIntegrals | None, system: MolecularSystem | None
) -> None:
    """Require the RHF state, integrals and system to describe one molecule, as in RI-MP2."""

    if integrals is not None:
        validate_scf_integrals_pair(
            rhf,
            integrals,
            system=system,
            check_embedding=False,
            check_aux_basis=False,
            context="rhf",
        )
    elif system is not None:
        validate_scf_identity(rhf, system=system, check_embedding=False, context="rhf")


def _require_solved_amplitudes(residual: float, recorded: float) -> None:
    """Require supplied amplitudes to solve the CCSD equations of the current orbitals.

    Amplitudes refer to the signs, order and mixing of the orbitals they were solved with.
    The correlation energy does not show every mismatch. It stays the same when all
    occupied orbitals change sign, but ``E_(T)`` does not.
    """

    limit = recorded + _SUPPLIED_AMPLITUDE_RESIDUAL_TOL
    if not residual <= limit:
        msg = (
            f"ccsd_result does not solve the CCSD equations for rhf_result and these integrals "
            f"(residual {residual:.3e} Ha > {limit:.3e} Ha). The orbitals of its RHF result can "
            "have other signs or another order. Run run_riccsd again with this rhf_result, or "
            "set include_triples=True there"
        )
        raise ValueError(msg)


def _half_transform_block_size(n_aux: int, n_ao: int, n_act: int) -> int:
    bytes_per_p = max(1, 8 * (n_ao * n_act + n_act**2))
    return max(1, min(n_aux, _CCSD_HALF_TRANSFORM_CAP_BYTES // bytes_per_p))


def _mo_transform_workspace_bytes(
    n_aux: int, n_ao: int, n_o: int, n_v: int, *, symmetrize: bool
) -> int:
    """Scratch for one AO-to-MO block, apart from the three retained outputs."""
    n_act = n_o + n_v
    width = _half_transform_block_size(n_aux, n_ao, n_act)
    half = n_ao * n_act
    block = max(2 * half, half + n_act**2, n_act**2 + 3 * max(n_o**2, n_v**2))
    if symmetrize:
        block = max(block, 3 * n_ao**2)
    return 8 * (half + width * block)


def _vvvv_block_size(n_o: int, n_v: int) -> int:
    bytes_per_b = max(1, 24 * n_v**2 + 16 * n_o**2)
    return max(1, _CCSD_VVVV_SCRATCH_CAP_BYTES // bytes_per_b)


def _vvvv_workspace_values(n_aux: int, n_o: int, n_v: int) -> int:
    """Count ladder result, packed amplitude pairs, transpose and one actual tile."""
    pos_o, neg_o = n_o * (n_o + 1) // 2, n_o * (n_o - 1) // 2
    pos_v, neg_v = n_v * (n_v + 1) // 2, n_v * (n_v - 1) // 2
    plus, minus = pos_o * pos_v, neg_o * neg_v
    doubles = (n_o * n_v) ** 2
    # Packing holds one symmetrized amplitude array, a row gather and triangular copies.
    packing = doubles + max(pos_o * n_v**2 + 2 * plus, plus + neg_o * n_v**2 + 2 * minus)
    width = min(n_v, _vvvv_block_size(n_o, n_v))
    tile = width * (n_v**2 + 3 * pos_v + n_o**2 + 2 * pos_o)
    contraction = plus + minus + n_aux * n_v**2 + tile
    return doubles + 4 * (n_o**2 + n_v**2) + max(packing, contraction)


def _ccsd_workspace_bytes(
    n_aux: int, n_ao: int, n_o: int, n_v: int, history: int, *, symmetrize: bool
) -> int:
    """Project the initial transform or the larger of amplitude update and residual work."""
    singles = n_o * n_v
    doubles = singles**2
    # Denominators, two ovov layouts, current and candidate amplitudes.
    outer = 5 * (doubles + singles)
    # DIIS keeps amplitude/error pairs and normalizes the error subspace in scratch.
    update = outer + (8 + 3 * history) * (doubles + singles) + 8 * (history + 1) ** 2
    # Dressed factors, their contraction scratch and the ring/exchange permutations.
    fock = 10 * (n_o**2 + n_v**2 + singles) + n_aux
    dressed = n_aux * (3 * n_o**2 + 6 * singles + 2 * n_v**2)
    rings = 8 * doubles + 2 * n_o**4 + dressed
    # Dead ring, exchange and hole-hole buffers are dropped before the ladder call.
    ladder = 2 * doubles + n_aux * n_v**2 + _vvvv_workspace_values(n_aux, n_o, n_v)
    residual = outer + 2 * history * (doubles + singles) + fock + max(rings, ladder)
    transform = 8 * (doubles + singles) + _mo_transform_workspace_bytes(
        n_aux, n_ao, n_o, n_v, symmetrize=symmetrize
    )
    return max(transform, 8 * max(update, residual))


def _transform_b_to_mo_blocks(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    *,
    symmetrize_chunks: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform AO three-center RI tensor into active ``(oo, ov, vv)`` MO blocks."""

    n_aux, n_ao, _ = b_tensor.shape
    n_o = c_occ.shape[1]
    n_v = c_vir.shape[1]
    n_act = n_o + n_v

    c_act = np.ascontiguousarray(np.hstack([c_occ, c_vir]), dtype=np.float64)
    b_oo = np.empty((n_aux, n_o, n_o), dtype=np.float64, order="C")
    b_ov = np.empty((n_aux, n_o, n_v), dtype=np.float64, order="C")
    b_vv = np.empty((n_aux, n_v, n_v), dtype=np.float64, order="C")

    p_blk = _half_transform_block_size(n_aux, n_ao, n_act)

    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_blk = b_tensor[p0:p1]
        if symmetrize_chunks:
            b_blk = 0.5 * b_blk + 0.5 * b_blk.transpose(0, 2, 1)
        half = (b_blk.reshape(bp * n_ao, n_ao) @ c_act).reshape(bp, n_ao, n_act)
        del b_blk
        half_t = np.ascontiguousarray(half.transpose(0, 2, 1)).reshape(bp * n_act, n_ao)
        del half
        b_act = (half_t @ c_act).reshape(bp, n_act, n_act)
        del half_t
        oo_blk = b_act[:, :n_o, :n_o]
        vv_blk = b_act[:, n_o:, n_o:]
        b_oo[p0:p1] = 0.5 * oo_blk + 0.5 * oo_blk.transpose(0, 2, 1)
        b_ov[p0:p1] = b_act[:, :n_o, n_o:]
        b_vv[p0:p1] = 0.5 * vv_blk + 0.5 * vv_blk.transpose(0, 2, 1)
        del b_act, oo_blk, vv_blk

    return b_oo, b_ov, b_vv


def _build_fock_preconditioner(
    f_oo: np.ndarray,
    f_vv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute diagonal or semicanonical Fock preconditioner for amplitude updates."""

    f_oo_sym = 0.5 * f_oo + 0.5 * f_oo.T
    f_vv_sym = 0.5 * f_vv + 0.5 * f_vv.T
    off_oo = float(np.max(np.abs(f_oo_sym - np.diag(np.diag(f_oo_sym)))))
    off_vv = float(np.max(np.abs(f_vv_sym - np.diag(np.diag(f_vv_sym)))))

    if off_oo <= _SEMICANON_OFFDIAG_TOL and off_vv <= _SEMICANON_OFFDIAG_TOL:
        eps_o = np.ascontiguousarray(np.diag(f_oo_sym), dtype=np.float64)
        eps_v = np.ascontiguousarray(np.diag(f_vv_sym), dtype=np.float64)
        u_o: np.ndarray | None = None
        u_v: np.ndarray | None = None
    else:
        eps_o, u_o = scipy.linalg.eigh(f_oo_sym, check_finite=False)
        eps_v, u_v = scipy.linalg.eigh(f_vv_sym, check_finite=False)

    if not (np.all(np.isfinite(eps_o)) and np.all(np.isfinite(eps_v))):
        msg = "MO Fock eigenvalues must be finite"
        raise ValueError(msg)
    if float(np.max(eps_o)) >= float(np.min(eps_v)):
        msg = "RI-CCSD requires strictly positive active virtual-occupied energy gaps"
        raise ValueError(msg)
    return eps_o, eps_v, u_o, u_v


def _apply_fock_preconditioner(
    r1: np.ndarray,
    r2: np.ndarray,
    denom_1: np.ndarray,
    denom_2: np.ndarray,
    u_o: np.ndarray | None,
    u_v: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``(F_vv dt - dt F_oo) = -R`` exactly in the canonical or rotated basis."""

    if u_o is None or u_v is None:
        dt1 = r1 / denom_1
        dt2 = r2 / denom_2
        return dt1, 0.5 * dt2 + 0.5 * dt2.transpose(1, 0, 3, 2)

    dt1_sc = (u_o.T @ r1 @ u_v) / denom_1
    dt1 = u_o @ dt1_sc @ u_v.T

    # Transform r2 into semicanonical basis, divide by exact 4-index denominators,
    # and transform back to the caller MO basis.
    r2_sc = np.einsum("ip,jq,ar,bs,ijab->pqrs", u_o, u_o, u_v, u_v, r2, optimize=True)
    dt2_sc = r2_sc / denom_2
    dt2 = np.einsum("ip,jq,ar,bs,pqrs->ijab", u_o, u_o, u_v, u_v, dt2_sc, optimize=True)
    return dt1, 0.5 * dt2 + 0.5 * dt2.transpose(1, 0, 3, 2)


def _contract_vvvv_ladder(bb_vv: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Evaluate ``sum_{c,d} (ac|bd)_bar t2[i, j, c, d]`` without a ``(v,v,v,v)`` tensor.

    Decomposes ``t2`` into symmetric and antisymmetric pair components and
    batches ``(a <= b)`` virtual pairs so peak scratch stays bounded at 64 MiB.
    """

    n_aux, n_v, _ = bb_vv.shape
    n_o = t2.shape[0]
    out = np.empty((n_o, n_o, n_v, n_v), dtype=np.float64)

    # Pair index tables for upper triangular (i <= j), strictly upper (i < j),
    # and virtual triangles (c <= d), (c < d).
    occ_p_i, occ_p_j = np.triu_indices(n_o)
    occ_m_i, occ_m_j = np.triu_indices(n_o, k=1)
    vir_p_c, vir_p_d = np.triu_indices(n_v)
    vir_m_c, vir_m_d = np.triu_indices(n_v, k=1)

    t_sym = 0.5 * (t2 + t2.transpose(1, 0, 2, 3))
    t_plus = t_sym[occ_p_i, occ_p_j][:, vir_p_c, vir_p_d].copy()
    del t_sym
    off_diag_v = vir_p_c != vir_p_d
    t_plus[:, off_diag_v] *= 2.0
    t_plus = np.ascontiguousarray(t_plus, dtype=np.float64)

    has_minus = occ_m_i.size > 0 and vir_m_c.size > 0
    if has_minus:
        t_asym = 0.5 * (t2 - t2.transpose(1, 0, 2, 3))
        t_minus = np.ascontiguousarray(
            2.0 * t_asym[occ_m_i, occ_m_j][:, vir_m_c, vir_m_d],
            dtype=np.float64,
        )
        del t_asym
    else:
        t_minus = np.empty((0, 0), dtype=np.float64)

    # Transpose bb_vv to (n_v, n_v, n_aux) = (a, c, P) so slicing a and b0:b1
    # produces contiguous views for BLAS DGEMM. Budget 24*n_v^2 + 16*n_o^2 bytes
    # per b column to cover v_blk, packed symmetrization temporaries, and r_ab.
    bb_v_c_p = np.ascontiguousarray(bb_vv.transpose(1, 2, 0), dtype=np.float64)
    b_blk = _vvvv_block_size(n_o, n_v)

    for a in range(n_v):
        bb_a = bb_v_c_p[a]
        for b0 in range(a, n_v, b_blk):
            b1 = min(n_v, b0 + b_blk)
            nb = b1 - b0
            bb_b = bb_v_c_p[b0:b1].reshape(nb * n_v, n_aux)
            # v_blk[b_rel, d, c] = sum_P Bb_vv[P, b, d] * Bb_vv[P, a, c] = (ac|bd)_bar
            v_blk = (bb_b @ bb_a.T).reshape(nb, n_v, n_v)

            v_plus = np.ascontiguousarray(
                0.5 * (v_blk[:, vir_p_c, vir_p_d] + v_blk[:, vir_p_d, vir_p_c]),
                dtype=np.float64,
            )
            r_plus = t_plus @ v_plus.T

            r_ab = np.empty((n_o, n_o, nb), dtype=np.float64)
            r_ab[occ_p_i, occ_p_j, :] = r_plus
            r_ab[occ_p_j, occ_p_i, :] = r_plus
            del v_plus, r_plus

            if has_minus:
                # V_{cd} = v_blk[:, d, c], so 0.5*(V_{cd}-V_{dc}) uses (d, c) - (c, d).
                v_minus = np.ascontiguousarray(
                    0.5 * (v_blk[:, vir_m_d, vir_m_c] - v_blk[:, vir_m_c, vir_m_d]),
                    dtype=np.float64,
                )
                r_minus = t_minus @ v_minus.T
                r_ab[occ_m_i, occ_m_j, :] += r_minus
                r_ab[occ_m_j, occ_m_i, :] -= r_minus
                del v_minus, r_minus

            out[:, :, a, b0:b1] = r_ab
            if b1 > a + 1:
                start = 1 if b0 == a else 0
                out[:, :, b0 + start : b1, a] = r_ab[:, :, start:].transpose(1, 0, 2)
            del v_blk, r_ab

    return out


def _ccsd_energy(
    f_ov: np.ndarray,
    ovov_spin: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
) -> float:
    """Compute closed-shell CCSD correlation energy from ``t1`` and ``t2``."""

    tau = t2 + t1[:, None, :, None] * t1[None, :, None, :]
    e_singles = 2.0 * float(np.sum(f_ov * t1))
    e_doubles = float(np.tensordot(ovov_spin, tau, axes=([0, 2, 1, 3], [0, 1, 2, 3])))
    return e_singles + e_doubles


def _compute_t1_dressed_residuals(
    t1: np.ndarray,
    t2: np.ndarray,
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    f_oo: np.ndarray,
    f_vv: np.ndarray,
    f_ov: np.ndarray,
    ovov: np.ndarray,
    *,
    ladder: _CorrectedLadder | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact closed-shell T1-dressed RI-CCSD residuals ``(R1, R2)``.

    Uses similarity-transformed three-center RI tensors ``Bb = e^{-T1} B e^{T1}``
    and Fock blocks ``fb`` so all linear through quartic ``T1`` couplings and
    non-canonical Fock terms are included exactly without allocating ``(v,v,v,v)``.
    A supplied ``ladder`` replaces only the four-virtual contraction.
    """

    n_aux, n_o, n_v = b_ov.shape
    u2 = 2.0 * t2 - t2.transpose(0, 1, 3, 2)

    # 1. T1-dressed three-center RI tensors.
    # Bb_oo[P, i, j] = B_oo[P, i, j] + sum_c B_ov[P, i, c] t1[j, c]
    bb_oo = b_oo + (b_ov.reshape(n_aux * n_o, n_v) @ t1.T).reshape(n_aux, n_o, n_o)
    # Bb_vv[P, a, b] = B_vv[P, a, b] - sum_k t1[k, a] B_ov[P, k, b]
    bb_vv = b_vv - np.matmul(t1.T, b_ov)
    # Bb_vo[P, a, i] = B_ov[P, i, a] + sum_b B_vv[P, a, b] t1[i, b] - sum_j t1[j, a] Bb_oo[P, j, i]
    bb_vo = (
        b_ov.transpose(0, 2, 1)
        + (b_vv.reshape(n_aux * n_v, n_v) @ t1.T).reshape(n_aux, n_v, n_o)
        - np.matmul(t1.T, bb_oo)
    )

    # 2. T1-dressed MO Fock blocks.
    f_oo_0 = f_oo + f_ov @ t1.T
    f_vv_0 = f_vv - t1.T @ f_ov
    f_vo_0 = f_ov.T + f_vv @ t1.T - t1.T @ f_oo_0

    x_p = np.tensordot(b_ov, t1, axes=([1, 2], [0, 1]))
    # Shared intermediate M_ov_t[P, i, k] = sum_c B_ov[P, i, c] t1[k, c]
    m_oik = (b_ov.reshape(n_aux * n_o, n_v) @ t1.T).reshape(n_aux, n_o, n_o)
    # Shared intermediate M_vv_t[P, a, k] = sum_c Bb_vv[P, a, c] t1[k, c]
    m_vak = (bb_vv.reshape(n_aux * n_v, n_v) @ t1.T).reshape(n_aux, n_v, n_o)

    fb_oo = (
        f_oo_0
        + 2.0 * np.tensordot(x_p, bb_oo, axes=([0], [0]))
        - np.einsum("pik,pkj->ij", m_oik, bb_oo, optimize=True)
    )
    fb_ov = (
        f_ov
        + 2.0 * np.tensordot(x_p, b_ov, axes=([0], [0]))
        - np.einsum("pik,pka->ia", m_oik, b_ov, optimize=True)
    )
    fb_vv = (
        f_vv_0
        + 2.0 * np.tensordot(x_p, bb_vv, axes=([0], [0]))
        - np.einsum("pak,pkb->ab", m_vak, b_ov, optimize=True)
    )
    fb_vo = (
        f_vo_0
        + 2.0 * np.tensordot(x_p, bb_vo, axes=([0], [0]))
        - np.einsum("pak,pki->ai", m_vak, bb_oo, optimize=True)
    )
    del x_p, m_oik, m_vak, f_oo_0, f_vv_0, f_vo_0

    # 3. Shared three-index contraction Y[P, i, c] = sum_{k,d} B_ov[P, k, d] u2[i, k, c, d].
    b_ov_2d = np.ascontiguousarray(b_ov.reshape(n_aux, n_o * n_v))
    u2_kd_ic = np.ascontiguousarray(u2.transpose(1, 3, 0, 2)).reshape(n_o * n_v, n_o * n_v)
    y_pic = (b_ov_2d @ u2_kd_ic).reshape(n_aux, n_o, n_v)
    del u2_kd_ic

    # 4. Singles residual R1[i, a].
    r1 = (
        fb_vo.T
        + np.einsum("kc,ikac->ia", fb_ov, u2, optimize=True)
        + np.einsum("pac,pic->ia", bb_vv, y_pic, optimize=True)
        - np.einsum("pki,pka->ia", bb_oo, y_pic, optimize=True)
    )

    # 5. Effective 1-body intermediates for R2 (reusing Y[P, i, c]).
    f_vv_eff = fb_vv - np.einsum("pkc,pka->ac", b_ov, y_pic, optimize=True)
    f_oo_eff = fb_oo + np.einsum("pkc,pic->ki", b_ov, y_pic, optimize=True)
    del fb_oo, fb_vv, fb_ov, fb_vo

    # 6. Hole-hole ladder W_oooo[k, i, l, j].
    bb_oo_2d = np.ascontiguousarray(bb_oo.reshape(n_aux, n_o * n_o))
    w_oooo = (bb_oo_2d.T @ bb_oo_2d).reshape(n_o, n_o, n_o, n_o)
    ovov_kl_cd = np.ascontiguousarray(ovov.transpose(0, 2, 1, 3)).reshape(n_o * n_o, n_v * n_v)
    t2_ij_cd = np.ascontiguousarray(t2.reshape(n_o * n_o, n_v * n_v))
    w_oooo += (ovov_kl_cd @ t2_ij_cd.T).reshape(n_o, n_o, n_o, n_o).transpose(0, 2, 1, 3)
    del ovov_kl_cd

    # 7. Particle-hole ring (J) and exchange (K) intermediates via BLAS DGEMM.
    # J[k, c, b, j] = sum_P B_ov[P, k, c] (Bb_vo[P, b, j] + 0.5 * Y[P, j, b])
    #                 - 0.5 * sum_{n,f} (kf|nc) t2[n, j, f, b]
    rhs_j = np.ascontiguousarray(bb_vo + 0.5 * y_pic.transpose(0, 2, 1)).reshape(n_aux, n_v * n_o)
    j_kcbj = (b_ov_2d.T @ rhs_j).reshape(n_o, n_v, n_v, n_o)
    del rhs_j, y_pic

    # (kf|nc) = ovov[k, f, n, c] -> reshape ((k, c), (n, f))
    ovov_kc_nf = np.ascontiguousarray(ovov.transpose(0, 3, 2, 1)).reshape(n_o * n_v, n_o * n_v)
    t2_nf_bj = np.ascontiguousarray(t2.transpose(0, 2, 3, 1)).reshape(n_o * n_v, n_v * n_o)
    j_kcbj -= 0.5 * (ovov_kc_nf @ t2_nf_bj).reshape(n_o, n_v, n_v, n_o)
    del t2_nf_bj

    # K[k, c, b, j] = sum_P Bb_oo[P, k, j] Bb_vv[P, b, c]
    #                 - 0.5 * sum_{n,f} (kf|nc) t2[n, j, b, f]
    bb_vv_2d = np.ascontiguousarray(bb_vv.reshape(n_aux, n_v * n_v))
    k_kcbj = (bb_oo_2d.T @ bb_vv_2d).reshape(n_o, n_o, n_v, n_v).transpose(0, 3, 2, 1).copy()
    t2_nf_bj_ex = np.ascontiguousarray(t2.transpose(0, 3, 2, 1)).reshape(n_o * n_v, n_v * n_o)
    k_kcbj -= 0.5 * (ovov_kc_nf @ t2_nf_bj_ex).reshape(n_o, n_v, n_v, n_o)
    del t2_nf_bj_ex, ovov_kc_nf, bb_oo_2d, bb_oo, bb_vv_2d

    # 8. Combine pair-symmetrized R2 terms via BLAS DGEMM.
    # R2_pair[i, j, a, b] = sum_c F_vv_eff[a, c] t2[i, j, c, b]
    #                       - sum_k F_oo_eff[k, i] t2[k, j, a, b]
    #                       + sum_{k,c} J[k, c, b, j] u2[i, k, a, c]
    #                       - sum_{k,c} K[k, c, b, j] t2[i, k, a, c]
    #                       - sum_{k,c} K[k, c, b, i] t2[k, j, a, c]
    r2_pair = np.einsum("ac,ijcb->ijab", f_vv_eff, t2, optimize=True)
    r2_pair -= np.einsum("ki,kjab->ijab", f_oo_eff, t2, optimize=True)
    del f_vv_eff, f_oo_eff

    u2_ia_kc = np.ascontiguousarray(u2.transpose(0, 2, 1, 3)).reshape(n_o * n_v, n_o * n_v)
    del u2
    j_kc_jb = np.ascontiguousarray(j_kcbj.transpose(0, 1, 3, 2)).reshape(n_o * n_v, n_o * n_v)
    del j_kcbj
    r2_pair += (u2_ia_kc @ j_kc_jb).reshape(n_o, n_v, n_o, n_v).transpose(0, 2, 1, 3)
    del u2_ia_kc, j_kc_jb

    t2_ia_kc = np.ascontiguousarray(t2.transpose(0, 2, 1, 3)).reshape(n_o * n_v, n_o * n_v)
    k_kc_jb = np.ascontiguousarray(k_kcbj.transpose(0, 1, 3, 2)).reshape(n_o * n_v, n_o * n_v)
    del k_kcbj
    r2_pair -= (t2_ia_kc @ k_kc_jb).reshape(n_o, n_v, n_o, n_v).transpose(0, 2, 1, 3)
    del t2_ia_kc

    t2_ja_kc = np.ascontiguousarray(t2.transpose(1, 2, 0, 3)).reshape(n_o * n_v, n_o * n_v)
    r2_pair -= (t2_ja_kc @ k_kc_jb).reshape(n_o, n_v, n_o, n_v).transpose(2, 0, 1, 3)
    del t2_ja_kc, k_kc_jb

    # 9. Symmetric R2 terms: (ai|bj)_bar + W_oooo @ t2 + VVVV ladder + P(ij,ab) R2_pair.
    bb_vo_2d = np.ascontiguousarray(bb_vo.reshape(n_aux, n_v * n_o))
    r2 = (bb_vo_2d.T @ bb_vo_2d).reshape(n_v, n_o, n_v, n_o).transpose(1, 3, 0, 2).copy()
    del bb_vo_2d, bb_vo
    w_ij_kl = np.ascontiguousarray(w_oooo.transpose(1, 3, 0, 2)).reshape(n_o * n_o, n_o * n_o)
    del w_oooo
    r2 += (w_ij_kl @ t2_ij_cd).reshape(n_o, n_o, n_v, n_v)
    del w_ij_kl, t2_ij_cd
    r2 += _contract_vvvv_ladder(bb_vv, t2) if ladder is None else ladder(t1, t2)
    r2 += r2_pair
    r2 += r2_pair.transpose(1, 0, 3, 2)
    del bb_vv, r2_pair
    r2 = 0.5 * r2 + 0.5 * r2.transpose(1, 0, 3, 2)
    return r1, r2


def run_riccsd(
    rhf: RHFResult,
    integrals: RIIntegrals | None = None,
    *,
    b_tensor: np.ndarray | None = None,
    system: MolecularSystem | None = None,
    config: RICCSDConfig | None = None,
) -> RICCSDResult:
    """Run closed-shell resolution-of-the-identity CCSD or CCSD(T) in float64.

    Uses the ``T1``-dressed RI formulation with full active MO Fock blocks so
    both canonical and non-canonical or split-auxiliary references are handled
    exactly without ever allocating a four-index ``(vv|vv)`` tensor.

    The ``rhf`` of a `PolarizableRHFResult` is accepted. Its induced dipoles then
    stay as the RHF density made them, so their response to correlation is left out.

    With ``include_triples=True``, the initial workspace check includes
    the larger of the CCSD and triples peaks. To keep a CCSD result when
    only that stage fits, request CCSD alone and call `compute_riccsd_triples`
    separately on the converged result.

    Args:
        rhf: Converged closed-shell `RHFResult`.
        integrals: Optional `RIIntegrals` supplying ``b_tensor_mp2`` (preferred)
            or ``b_tensor``. They must belong to the same molecule, basis, and point
            charges as ``rhf``.
        b_tensor: Optional explicit three-center factor ``(n_aux, n_ao, n_ao)``
            overriding ``integrals``.
        system: Optional `MolecularSystem` required when
            ``config.frozen_core=True``. It must be the molecule of ``rhf``.
        config: Optional `RICCSDConfig`. Uses default tolerances and
            ``include_triples=False`` when omitted.

    Returns:
        A frozen `RICCSDResult` with converged energies, read-only amplitudes,
        T1 diagnostic, and optional perturbative triples correction.

    Raises:
        RICCSDTriplesAdmissionError: If the resource check at the start
            of triples refuses to continue. The exception's ``ccsd_result``
            preserves the converged amplitudes.
        MemoryError: If the initial workspace estimate exceeds the budget.
        ValueError: If RHF is unconverged or does not match ``integrals`` or
            ``system``, orbital counts or matrices are invalid, frozen-core settings
            are inconsistent, HOMO-LUMO gaps are non-positive, or amplitudes diverge
            to non-finite values.
    """

    return _solve_riccsd(rhf, integrals, b_tensor=b_tensor, system=system, config=config)


def _solve_riccsd(
    rhf: RHFResult,
    integrals: RIIntegrals | None = None,
    *,
    b_tensor: np.ndarray | None = None,
    system: MolecularSystem | None = None,
    config: RICCSDConfig | None = None,
    ladder: _CorrectedLadder | None = None,
) -> RICCSDResult:
    """Solve for `run_riccsd`, optionally with an approximate ladder that corrects itself.

    Convergence always requires a residual with the exact ladder.
    """

    cfg = RICCSDConfig() if config is None else config
    if not isinstance(cfg, RICCSDConfig):
        msg = f"config must be an RICCSDConfig instance, got {type(cfg).__name__}"
        raise ValueError(msg)

    (
        mo_coeff,
        fock_ao,
        _,
        rhf_energy,
        _,
        n_mo,
        n_occ,
        resolved_b,
        symmetrize_chunks,
    ) = _validate_rhf_and_resolve_b(rhf, integrals, b_tensor)

    if system is not None:
        if not isinstance(system, MolecularSystem):
            msg = f"system must be a MolecularSystem instance, got {type(system).__name__}"
            raise ValueError(msg)
        if system.spin != 0:
            msg = f"closed-shell RI-CCSD requires system.spin == 0, got {system.spin}"
            raise ValueError(msg)
        if system.n_electrons != 2 * n_occ:
            msg = (
                f"system.n_electrons ({system.n_electrons}) does not match "
                f"2 * rhf.n_occ ({2 * n_occ})"
            )
            raise ValueError(msg)
    _require_same_reference(rhf, integrals, system)

    if cfg.frozen_core:
        if system is None:
            msg = "system must be provided when frozen_core=True"
            raise ValueError(msg)
        n_frozen = sum(_CHEMCORE_ORBITALS[z] for z in system.atomic_numbers)
    else:
        n_frozen = cfg.n_frozen

    if n_frozen < 0 or n_frozen > n_occ:
        msg = f"n_frozen ({n_frozen}) must lie in [0, rhf.n_occ ({n_occ})]"
        raise ValueError(msg)

    n_occ_active = n_occ - n_frozen
    n_virt = n_mo - n_occ

    if n_occ_active == 0 or n_virt == 0:
        triples_zero = 0.0 if cfg.include_triples else None
        return RICCSDResult(
            converged=True,
            iterations=0,
            rhf_energy=rhf_energy,
            correlation_energy=0.0,
            triples_energy=triples_zero,
            total_energy=rhf_energy,
            mp2_energy=0.0,
            t1=np.zeros((n_occ_active, n_virt), dtype=np.float64),
            t2=np.zeros((n_occ_active, n_occ_active, n_virt, n_virt), dtype=np.float64),
            t1_diagnostic=0.0,
            max_residual=0.0,
            n_frozen=n_frozen,
            n_occ_active=n_occ_active,
            n_virt=n_virt,
        )

    c_occ = np.ascontiguousarray(mo_coeff[:, n_frozen:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(mo_coeff[:, n_occ:n_mo], dtype=np.float64)

    f_oo = np.ascontiguousarray(c_occ.T @ fock_ao @ c_occ, dtype=np.float64)
    f_oo = 0.5 * f_oo + 0.5 * f_oo.T
    f_vv = np.ascontiguousarray(c_vir.T @ fock_ao @ c_vir, dtype=np.float64)
    f_vv = 0.5 * f_vv + 0.5 * f_vv.T
    f_ov = np.ascontiguousarray(c_occ.T @ fock_ao @ c_vir, dtype=np.float64)
    del mo_coeff, fock_ao

    eps_o, eps_v, u_o, u_v = _build_fock_preconditioner(f_oo, f_vv)
    n_aux, n_ao, _ = resolved_b.shape
    history = min(cfg.diis_space, max(0, cfg.max_iterations - max(1, cfg.diis_start) + 1))
    work_bytes = _ccsd_workspace_bytes(
        n_aux, n_ao, n_occ_active, n_virt, history, symmetrize=symmetrize_chunks
    )
    if ladder is not None:
        # The fit runs before any amplitude exists, beside the two denominators.
        fit, held = ladder.workspace_bytes(n_aux, n_occ_active, n_virt)
        singles = n_occ_active * n_virt
        work_bytes = max(work_bytes + held, 8 * (singles + singles**2) + fit)
    if cfg.include_triples and n_occ_active > 1 and n_virt > 1:
        # At the handoff only t1, t2 and ovov survive above the existing
        # Fock blocks and the MO factors charged below. The two stages run
        # sequentially, so a large DIIS history can cover all triples scratch.
        singles = n_occ_active * n_virt
        live = 8 * (singles + 2 * singles**2)
        triples = _triples_workspace_bytes(
            n_aux, n_occ_active, n_virt, has_ovov=True, rotate=u_o is not None
        )
        work_bytes = max(work_bytes, live + triples)
    _memory.admit_mo_blocks(
        ((n_occ_active, n_virt),),
        exchange_aux=n_aux,
        transition_aux=n_aux,
        extra_bytes=work_bytes,
    )
    denom_1 = eps_o[:, None] - eps_v[None, :]
    denom_2 = (
        eps_o[:, None, None, None]
        + eps_o[None, :, None, None]
        - eps_v[None, None, :, None]
        - eps_v[None, None, None, :]
    )

    b_oo, b_ov, b_vv = _transform_b_to_mo_blocks(
        resolved_b,
        c_occ,
        c_vir,
        symmetrize_chunks=symmetrize_chunks,
    )
    if ladder is not None:
        ladder.prepare(c_occ, c_vir, b_ov, b_vv)
    del resolved_b, c_occ, c_vir
    b_ov_2d = np.ascontiguousarray(b_ov.reshape(n_aux, n_occ_active * n_virt))
    ovov = (b_ov_2d.T @ b_ov_2d).reshape(n_occ_active, n_virt, n_occ_active, n_virt)
    del b_ov_2d
    ovov_spin = np.ascontiguousarray(2.0 * ovov - ovov.transpose(0, 3, 2, 1), dtype=np.float64)

    # Iteration-0 MP2 guess: t1 = 0, t2 solves (F_vv t2 + t2 F_vv - F_oo t2 - t2 F_oo) = -(ia|jb).
    t1 = np.zeros((n_occ_active, n_virt), dtype=np.float64)
    r2_init = np.ascontiguousarray(ovov.transpose(0, 2, 1, 3), dtype=np.float64)
    _, t2 = _apply_fock_preconditioner(t1, r2_init, denom_1, denom_2, u_o, u_v)
    del _, r2_init
    mp2_energy = _ccsd_energy(f_ov, ovov_spin, t1, t2)
    e_curr = mp2_energy

    # Evaluate initial residuals once so every iteration checks convergence on
    # the actual updated (damped/DIIS) iterate without unchecked post-steps.
    r1, r2 = _compute_t1_dressed_residuals(
        t1,
        t2,
        b_oo,
        b_ov,
        b_vv,
        f_oo,
        f_vv,
        f_ov,
        ovov,
        ladder=ladder,
    )
    if ladder is not None:
        ladder.settle(r1, r2, t1, t2, b_ov, b_vv, tolerance=cfg.amplitude_tol)
    if not (np.all(np.isfinite(r1)) and np.all(np.isfinite(r2))):
        msg = "RI-CCSD initial residuals contain non-finite values"
        raise ValueError(msg)

    diis = _VectorDIIS(cfg.diis_space) if cfg.diis_space > 0 else None
    n1 = t1.size
    converged = False
    iterations = 0
    max_residual = max(float(np.max(np.abs(r1))), float(np.max(np.abs(r2))))

    for it in range(1, cfg.max_iterations + 1):
        iterations = it
        dt1, dt2 = _apply_fock_preconditioner(r1, r2, denom_1, denom_2, u_o, u_v)
        del r1, r2
        t1_new = t1 + dt1
        t2_new = 0.5 * (t2 + dt2) + 0.5 * (t2 + dt2).transpose(1, 0, 3, 2)
        del dt1, dt2
        if not (np.all(np.isfinite(t1_new)) and np.all(np.isfinite(t2_new))):
            msg = f"RI-CCSD amplitudes diverged to non-finite values at iteration {it}"
            raise ValueError(msg)

        if cfg.damping > 0.0:
            t1_cand = (1.0 - cfg.damping) * t1_new + cfg.damping * t1
            t2_cand = (1.0 - cfg.damping) * t2_new + cfg.damping * t2
        else:
            t1_cand = t1_new
            t2_cand = t2_new
        del t1_new, t2_new

        if diis is not None and it >= cfg.diis_start:
            vec_in = np.concatenate([t1_cand.ravel(), t2_cand.ravel()])
            err_in = np.concatenate([(t1_cand - t1).ravel(), (t2_cand - t2).ravel()])
            vec_out = diis.update(vec_in, err_in, copy=False)
            # Keep the singles without retaining the entire flattened DIIS vector.
            t1_next = vec_out[:n1].reshape(n_occ_active, n_virt).copy()
            t2_raw = vec_out[n1:].reshape(n_occ_active, n_occ_active, n_virt, n_virt)
            t2_next = 0.5 * t2_raw + 0.5 * t2_raw.transpose(1, 0, 3, 2)
            del vec_in, err_in, vec_out, t2_raw
        else:
            t1_next = t1_cand
            t2_next = 0.5 * t2_cand + 0.5 * t2_cand.transpose(1, 0, 3, 2)
        del t1_cand, t2_cand

        e_next = _ccsd_energy(f_ov, ovov_spin, t1_next, t2_next)
        if not np.isfinite(e_next):
            msg = f"RI-CCSD correlation energy diverged to non-finite value at iteration {it}"
            raise ValueError(msg)

        r1_next, r2_next = _compute_t1_dressed_residuals(
            t1_next,
            t2_next,
            b_oo,
            b_ov,
            b_vv,
            f_oo,
            f_vv,
            f_ov,
            ovov,
            ladder=ladder,
        )
        exact = ladder is None or ladder.settle(
            r1_next,
            r2_next,
            t1_next,
            t2_next,
            b_ov,
            b_vv,
            tolerance=cfg.amplitude_tol,
            energy_settled=abs(e_next - e_curr) <= cfg.energy_tol,
            final=it == cfg.max_iterations,
        )
        if not (np.all(np.isfinite(r1_next)) and np.all(np.isfinite(r2_next))):
            msg = f"RI-CCSD residuals diverged to non-finite values at iteration {it}"
            raise ValueError(msg)

        de = abs(e_next - e_curr)
        res_next = max(float(np.max(np.abs(r1_next))), float(np.max(np.abs(r2_next))))
        t1 = t1_next
        t2 = t2_next
        e_curr = e_next
        r1 = r1_next
        r2 = r2_next
        del t1_next, t2_next, r1_next, r2_next
        max_residual = res_next

        if exact and de <= cfg.energy_tol and max_residual <= cfg.amplitude_tol:
            converged = True
            break

    if ladder is not None:
        ladder.release()
    e_corr = e_curr
    t1_diag = float(np.linalg.norm(t1) / np.sqrt(2.0 * n_occ_active))
    triples_energy: float | None = None
    stopped: MemoryError | None = None
    if cfg.include_triples and converged:
        del denom_1, denom_2, ovov_spin, r1, r2, diis, u_o, u_v
        if n_occ_active > 1 and n_virt > 1:
            # The workspace is paid. Pressure can still change during CCSD.
            try:
                _admission.admit(additional_bytes=0, refresh=True)
            except MemoryError as exc:
                stopped = exc
        if stopped is None:
            triples_energy = compute_triples_from_mo(
                t1, t2, b_oo, b_ov, b_vv, f_oo, f_vv, f_ov, ovov=ovov
            )
        del b_oo, b_ov, b_vv, ovov

    total_energy = rhf_energy + e_corr + (0.0 if triples_energy is None else triples_energy)
    result = RICCSDResult(
        converged=converged,
        iterations=iterations,
        rhf_energy=rhf_energy,
        correlation_energy=e_corr,
        triples_energy=triples_energy,
        total_energy=total_energy,
        mp2_energy=mp2_energy,
        t1=t1,
        t2=t2,
        t1_diagnostic=t1_diag,
        max_residual=max_residual,
        n_frozen=n_frozen,
        n_occ_active=n_occ_active,
        n_virt=n_virt,
    )
    if stopped is not None:
        del t1, t2
        error = RICCSDTriplesAdmissionError(f"CCSD converged, triples stopped. {stopped}")
        error.ccsd_result = result
        raise error from stopped
    return result


def compute_riccsd_triples(
    ccsd_result: RICCSDResult,
    rhf_result: RHFResult,
    integrals: RIIntegrals | None = None,
    *,
    b_tensor: np.ndarray | None = None,
    system: MolecularSystem | None = None,
    allow_unconverged: bool = False,
) -> float:
    """Compute the closed-shell RI-CCSD(T) perturbative triples energy ``E_(T)``.

    Args:
        ccsd_result: Converged `RICCSDResult` supplying ``t1``, ``t2``, and
            orbital partition counts. It must come from ``rhf_result`` and the same
            integrals. Amplitudes that do not solve the CCSD equations for these are
            refused, for example after another SCF run with other orbital signs.
        rhf_result: Converged closed-shell `RHFResult` matching ``ccsd_result``.
        integrals: Optional `RIIntegrals` supplying ``b_tensor_mp2`` (preferred)
            or ``b_tensor``.
        b_tensor: Optional explicit three-center factor ``(n_aux, n_ao, n_ao)``
            overriding ``integrals``.
        system: Optional `MolecularSystem` that must be the closed-shell molecule
            of ``rhf_result``.
        allow_unconverged: If ``True``, permit evaluating ``E_(T)`` on an
            unconverged `RICCSDResult` for diagnostics. Its amplitudes must still
            reproduce the recorded ``max_residual``. Defaults to ``False``.

    Returns:
        Perturbative triples correction ``E_(T)`` in Hartree.

    Raises:
        ValueError: If ``integrals``, ``system`` or the amplitudes do not match
            ``rhf_result``, or if inputs have mismatched orbital dimensions,
            unconverged RHF or CCSD (unless ``allow_unconverged=True``), open-shell
            ``system.spin != 0``, asymmetric ``t2``, or non-positive orbital gaps.
    """

    if not isinstance(ccsd_result, RICCSDResult):
        msg = f"ccsd_result must be an RICCSDResult instance, got {type(ccsd_result).__name__}"
        raise ValueError(msg)
    allow_unconv = _require_bool(allow_unconverged, "allow_unconverged")
    if not ccsd_result.converged and not allow_unconv:
        msg = "RI-CCSD(T) requires a converged RICCSDResult"
        raise ValueError(msg)

    (
        mo_coeff,
        fock_ao,
        _,
        _,
        _,
        n_mo,
        n_occ,
        resolved_b,
        symmetrize_chunks,
    ) = _validate_rhf_and_resolve_b(rhf_result, integrals, b_tensor)

    if system is not None:
        if not isinstance(system, MolecularSystem):
            msg = f"system must be a MolecularSystem instance, got {type(system).__name__}"
            raise ValueError(msg)
        if system.spin != 0:
            msg = f"closed-shell RI-CCSD(T) requires system.spin == 0, got {system.spin}"
            raise ValueError(msg)
        if system.n_electrons != 2 * n_occ:
            msg = (
                f"system.n_electrons ({system.n_electrons}) does not match "
                f"2 * rhf_result.n_occ ({2 * n_occ})"
            )
            raise ValueError(msg)
    _require_same_reference(rhf_result, integrals, system)

    n_frozen = ccsd_result.n_frozen
    n_occ_active = ccsd_result.n_occ_active
    n_virt = ccsd_result.n_virt
    if n_frozen + n_occ_active != n_occ:
        msg = (
            f"ccsd_result orbital partition (n_frozen={n_frozen}, n_occ_active={n_occ_active}) "
            f"does not match rhf_result.n_occ ({n_occ})"
        )
        raise ValueError(msg)
    if n_virt != n_mo - n_occ:
        msg = (
            f"ccsd_result.n_virt ({n_virt}) does not match "
            f"rhf_result virtual count ({n_mo - n_occ})"
        )
        raise ValueError(msg)

    n_aux, n_ao, _ = resolved_b.shape
    doubles_bytes = ccsd_result.t2.nbytes
    if n_occ_active > 1 and n_virt > 1:
        # The standalone calculation also creates a symmetrized doubles copy
        # and transforms new MO factors. These stay live through the (T) kernel.
        # The check of the amplitudes needs the work of one CCSD iteration without DIIS.
        residual_bytes = _ccsd_workspace_bytes(
            n_aux, n_ao, n_occ_active, n_virt, 0, symmetrize=symmetrize_chunks
        )
        triples = doubles_bytes + _triples_workspace_bytes(
            n_aux, n_occ_active, n_virt, has_ovov=True, rotate=True
        )
        fock = 8 * (2 * n_ao * (n_occ_active + n_virt) + (n_occ_active + n_virt)**2)
        _memory.admit_mo_blocks(
            ((n_occ_active, n_virt),),
            exchange_aux=n_aux,
            transition_aux=n_aux,
            extra_bytes=max(
                3 * doubles_bytes, doubles_bytes + fock + max(residual_bytes, triples)
            ),
        )
    elif doubles_bytes:
        # Even for a Pauli-forbidden correction the supplied doubles are validated.
        _admission.admit(additional_bytes=3 * doubles_bytes)

    t1 = np.ascontiguousarray(ccsd_result.t1, dtype=np.float64)
    t2 = np.ascontiguousarray(ccsd_result.t2, dtype=np.float64)
    if t2.size > 0:
        t2_asym = float(np.max(np.abs(t2 - t2.transpose(1, 0, 3, 2))))
        if t2_asym > _T2_SYMMETRY_TOL:
            msg = (
                f"ccsd_result.t2 must satisfy pair symmetry t2[i,j,a,b] == t2[j,i,b,a] "
                f"within {_T2_SYMMETRY_TOL:.1e}, got {t2_asym:.3e}"
            )
            raise ValueError(msg)
        t2 = 0.5 * t2 + 0.5 * t2.transpose(1, 0, 3, 2)

    if n_occ_active == 0 or n_virt == 0:
        return 0.0

    c_occ = np.ascontiguousarray(mo_coeff[:, n_frozen:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(mo_coeff[:, n_occ:n_mo], dtype=np.float64)

    f_oo = np.ascontiguousarray(c_occ.T @ fock_ao @ c_occ, dtype=np.float64)
    f_oo = 0.5 * f_oo + 0.5 * f_oo.T
    f_vv = np.ascontiguousarray(c_vir.T @ fock_ao @ c_vir, dtype=np.float64)
    f_vv = 0.5 * f_vv + 0.5 * f_vv.T
    f_ov = np.ascontiguousarray(c_occ.T @ fock_ao @ c_vir, dtype=np.float64)
    del mo_coeff, fock_ao

    # Validate active orbital energy gaps even for Pauli-forbidden (n_o == 1 or n_v == 1)
    # cases so compute_riccsd_triples stays consistent with run_riccsd.
    _build_fock_preconditioner(f_oo, f_vv)
    if n_occ_active <= 1 or n_virt <= 1:
        return 0.0

    b_oo, b_ov, b_vv = _transform_b_to_mo_blocks(
        resolved_b,
        c_occ,
        c_vir,
        symmetrize_chunks=symmetrize_chunks,
    )
    del resolved_b, c_occ, c_vir
    b_ov_2d = b_ov.reshape(n_aux, n_occ_active * n_virt)
    ovov = (b_ov_2d.T @ b_ov_2d).reshape(n_occ_active, n_virt, n_occ_active, n_virt)
    r1, r2 = _compute_t1_dressed_residuals(
        t1, t2, b_oo, b_ov, b_vv, f_oo, f_vv, f_ov, ovov
    )
    residual = max(float(np.max(np.abs(r1))), float(np.max(np.abs(r2))))
    del r1, r2
    _require_solved_amplitudes(residual, ccsd_result.max_residual)
    return compute_triples_from_mo(t1, t2, b_oo, b_ov, b_vv, f_oo, f_vv, f_ov, ovov=ovov)
