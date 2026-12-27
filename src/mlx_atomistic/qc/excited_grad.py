"""Analytical closed-shell RI-CIS nuclear gradients and CISForceTerm adapter."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.qc._eri_metal import apply_eri_3c_schwarz_mask
from mlx_atomistic.qc._grad_metal import (
    ClosedShellCPHFMetalOperator,
    GradBackend,
    compute_eri_3c_for_grad,
    resolve_grad_backend,
)
from mlx_atomistic.qc._gto_grad_kernels import (
    contract_1e_gradients,
    contract_eri_2c_gradient,
    nuclear_repulsion_gradient,
)
from mlx_atomistic.qc._gto_kernels import (
    compute_eri_2c_matrix,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
)
from mlx_atomistic.qc._reference_stability import require_stable_reference
from mlx_atomistic.qc._response_exec import RICPUResponseExecutor, cpu_response_budget
from mlx_atomistic.qc._supplied_results import (
    _SUPPLIED_ROOT_ENERGY_TOL,
    validate_nondegenerate_root,
    validate_reference_result,
    validate_supplied_root,
    validate_supplied_scf,
)
from mlx_atomistic.qc._validation import (
    compute_basis_fingerprint,
    compute_geometry_fingerprint,
    validate_integrals_identity,
    validate_rhf_identity,
)
from mlx_atomistic.qc.basis import BasisSet, load_basis
from mlx_atomistic.qc.embedding import (
    PointChargeField,
    compute_point_charge_attraction,
    contract_point_charge_gradients,
    nuclear_mm_repulsion_energy,
    nuclear_mm_repulsion_gradients,
)
from mlx_atomistic.qc.excited import (
    _HARTREE_TO_EV,
    _HC_EV_NM,
    CISResult,
    _coerce_point_charge_field,
    _opt_array_equal,
    _require_bool,
    _require_nonneg_int,
    _require_pos_float,
    _require_pos_int,
    _require_spin_state,
    compute_dipole_integrals,
    run_ri_cis,
)
from mlx_atomistic.qc.grad import (
    _DEFAULT_GRAD_RHF_CONFIG,
    _FROZEN_ACTIVE_GAP_TOL,
    _GRAD_HOST_BUFFER_CAP_BYTES,
    EriBackend,
    EriPrecision,
    RIMP2GradientConfig,
    _build_b_from_factor,
    _build_dropped_ao_subspace,
    _build_mp2_separable_scf_densities,
    _build_rhf_2e_densities,
    _contract_eri_3c_gradient_with_schwarz,
    _energy_scale_from_hartree,
    _factorize_metric_2c,
    _freeze_grad_array,
    _make_local_ri_integrals,
    _merge_eri_backend_request,
    _merge_eri_precision_request,
    _merge_grad_backend_request,
    _merge_schwarz_tol,
    _merge_schwarz_tol_with_explicit,
    _MetricFactor,
    _relaxed_density_bytes,
    _require_finite_real_scalar,
    _resolve_bases_for_gradient,
    _resolve_grad_eri_options,
    _resolve_scf_schwarz_state,
    _ri_jk_response,
    _scf_density_bytes,
    _solve_cphf_zvector,
    _transition_density_bytes,
    _validate_point_charges_for_integrals,
    _verify_or_align_b_gauge,
)
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _check_matrix_finite_and_symmetric,
    _symmetrize_matrix,
    _validate_basis_matches_system,
    _validate_nonneg_real,
)
from mlx_atomistic.qc.molecule import (
    BOHR_TO_ANGSTROM,
    MolecularSystem,
    _validate_real_numeric_positions,
)
from mlx_atomistic.qc.rhf import RHFConfig, RHFResult, run_rhf
from mlx_atomistic.qc.state_tracking import (
    StateTrackingError,
    StateTrackingResult,
    compute_cross_ao_overlap,
    match_excited_states,
    project_cis_amplitudes_across_geometries,
    resolve_tracked_root,
)

__all__ = [
    "CISForceTerm",
    "RICISGradientResult",
    "ri_cis_gradient",
    "run_ri_cis_gradient",
]

_EXCITED_STATE_DEGENERACY_TOL: float = 1e-6
_FP32_CLOSEROOT_REFINEMENT_GAP_HA: float = 1e-3
# Limit in Hartree for a supplied RHF result and for the Fock matrix of supplied integrals.
# Float64 integrals and default SCF thresholds stay below 1e-8. FP32 integrals cause about
# 1e-6, whatever their labels say.
_CLOSEROOT_FOCK_RESIDUAL_TOL: float = 1e-7
_MATCHED_ROOT_MIN_OVERLAP: float = 0.99


def _min_root_gap(
    energies: np.ndarray,
    root0: int,
    *,
    omega_ref: float | None = None,
) -> float:
    """Return the minimum energy gap in Hartree from ``root0`` to any other root."""

    if energies.shape[0] <= 1:
        return math.inf
    self_idx = root0 if omega_ref is None else int(np.argmin(np.abs(energies - omega_ref)))
    omega = float(energies[self_idx])
    gaps = np.abs(energies - omega)
    gaps[self_idx] = np.inf
    return float(np.min(gaps))


def _min_adjacent_gap(energies: np.ndarray) -> float:
    """Return the smallest energy gap in Hartree between any two distinct roots."""

    if energies.shape[0] <= 1:
        return math.inf
    return float(np.min(np.diff(np.sort(energies))))


def _require_energy_order(energies: np.ndarray, name: str) -> None:
    """Require nondecreasing energies of a supplied result whose root is chosen by its index."""

    if np.any(np.diff(energies) < 0.0):
        msg = (
            f"{name}.excitation_energies must not decrease, because state_index counts the states "
            "by energy. Pass the result as returned by the solver, or select the state with "
            "reference_amplitudes"
        )
        raise ValueError(msg)


def _sort_roots(energies: np.ndarray, root0: int) -> tuple[np.ndarray, int]:
    """Return ascending energies and the place of ``root0`` among them.

    State tracking may select from a result in any order, so the position of a root in the
    arrays does not say which roots lie above it. Solver output is ascending already.
    """

    order = np.argsort(energies, kind="stable")
    return energies[order], int(np.flatnonzero(order == root0)[0])


def _require_supplied_neighbors(
    amplitudes: np.ndarray,
    energies: np.ndarray,
    root0: int,
    apply_operator: Callable[[np.ndarray], np.ndarray],
    eps_diff: np.ndarray,
    name: str,
    *,
    energy_tol: float,
) -> None:
    """Require the neighbors of a supplied root to be present and to have the reported energies.

    The other roots matter only by their energies, not by their position in the arrays. A close
    root must lie on the reported side of the selected one, or the two may be exchanged or
    degenerate. The amplitudes give its energy through the float64 operator.
    """

    vecs = amplitudes.reshape(amplitudes.shape[0], -1)

    def energy_of(vec: np.ndarray) -> float:
        return float(vec @ apply_operator(vec.reshape(eps_diff.shape)).ravel())

    omega = float(energies[root0])
    reported = energies - omega
    close = np.abs(reported) <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA
    close[root0] = False
    if np.any(close):
        selected = energy_of(vecs[root0])
        for other in np.flatnonzero(close):
            gap = energy_of(vecs[other]) - selected
            if not np.sign(reported[other]) * gap > _EXCITED_STATE_DEGENERACY_TOL:
                msg = (
                    f"supplied {name} roots {root0 + 1} and {other + 1} are degenerate or their "
                    f"energies do not belong to their amplitudes (reported {reported[other]:+.1e} "
                    f"Ha apart, actual {gap:+.1e} Ha)"
                )
                raise ValueError(msg)

    # A trial vector orthogonal to every supplied root bounds the lowest missing root from above.
    # One below the next supplied root could be a close neighbor that nobody has seen.
    above = energies[energies > omega]
    uncovered = np.where(np.sum(vecs * vecs, axis=0) < 0.5, eps_diff.ravel(), np.inf)
    seed = int(np.argmin(uncovered))
    if above.size == 0 or not np.isfinite(uncovered[seed]):
        return
    trial = -vecs.T @ vecs[:, seed]
    trial[seed] += 1.0
    trial /= float(np.linalg.norm(trial))
    bound = energy_of(trial)
    if bound < float(np.min(above)) - energy_tol:
        msg = (
            f"supplied {name} is missing a root above root {root0 + 1} (found an energy at or "
            f"below {bound:.6f} Ha, next supplied {float(np.min(above)):.6f} Ha). Supply every "
            f"root up to the one above the selected root, or omit {name}"
        )
        raise ValueError(msg)


def _freeze_mm_grad_array(arr: np.ndarray, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if out.ndim != 2 or out.shape[1] != 3 or not np.all(np.isfinite(out)):
        msg = f"{name} must be a finite float64 array of shape (n_mm, 3), got {out.shape}"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


def _freeze_vec3(arr: np.ndarray, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if out.shape != (3,) or not np.all(np.isfinite(out)):
        msg = f"{name} must be a finite float64 vector of shape (3,), got {out.shape}"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class RICISGradientResult:
    """Analytical nuclear gradient result for closed-shell RI-CIS excited states.

    All gradient and force arrays are read-only float64 arrays in atomic units
    (Hartree/bohr).

    Attributes:
        gradient: Total excited-state QM nuclear gradient
            ``d(E_RHF + omega)/dR`` of shape ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Total excited-state QM nuclear forces ``-gradient`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        rhf_gradient: Ground-state RI-RHF component of the QM nuclear gradient.
        cis_excitation_gradient: Excited-state CIS contribution
            ``gradient - rhf_gradient`` of shape ``(n_atoms, 3)``.
        mm_gradient: Optional MM point-charge gradient of shape ``(n_mm, 3)``
            in Hartree/bohr, or ``None`` when ``point_charges`` is omitted.
        mm_forces: Optional MM point-charge forces ``-mm_gradient`` of shape
            ``(n_mm, 3)``, or ``None`` when ``point_charges`` is omitted.
        total_energy: Total excited-state energy ``rhf_energy + excitation_energy``
            in Hartree.
        rhf_energy: Ground-state RI-RHF total energy in Hartree.
        excitation_energy: Vertical RI-CIS excitation energy in Hartree.
        excitation_energy_ev: Vertical RI-CIS excitation energy in eV.
        wavelength_nm: Vertical transition wavelength in nanometers.
        transition_dipole: Electric transition dipole vector ``(3,)`` in a.u.
        oscillator_strength: Length-gauge oscillator strength for the target
            state.
        state_index: One-based excited-state index (for example ``1`` for S1 or
            T1).
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
        n_frozen: Number of frozen occupied spatial orbitals.
        cphf_converged: Whether the CPHF Z-vector solver met ``cphf_tol``.
        cphf_iterations: Number of preconditioned CG iterations executed.
        cphf_residual: Final maximum absolute CPHF residual entry.
        state_amplitudes: Optional read-only float64 array of shape
            ``(n_occ_active, n_virt)`` holding the phase-aligned CIS singles
            amplitudes of the differentiated state.
        tracking_result: Optional `StateTrackingResult` when
            ``reference_amplitudes`` was used to select the target root.
    """

    gradient: np.ndarray
    forces: np.ndarray
    rhf_gradient: np.ndarray
    cis_excitation_gradient: np.ndarray
    mm_gradient: np.ndarray | None
    mm_forces: np.ndarray | None
    total_energy: float
    rhf_energy: float
    excitation_energy: float
    excitation_energy_ev: float
    wavelength_nm: float
    transition_dipole: np.ndarray
    oscillator_strength: float
    state_index: int
    spin_state: Literal["singlet", "triplet"]
    n_frozen: int
    cphf_converged: bool
    cphf_iterations: int
    cphf_residual: float
    state_amplitudes: np.ndarray | None = None
    tracking_result: StateTrackingResult | None = None

    def __post_init__(self) -> None:
        grad_raw = _as_real_f64_contiguous(self.gradient, "gradient", copy=True)
        if grad_raw.ndim != 2 or grad_raw.shape[1] != 3 or grad_raw.shape[0] < 1:
            msg = f"gradient must have shape (n_atoms, 3), got {grad_raw.shape}"
            raise ValueError(msg)
        n_atoms = grad_raw.shape[0]
        object.__setattr__(self, "gradient", _freeze_grad_array(grad_raw, n_atoms, "gradient"))
        object.__setattr__(self, "forces", _freeze_grad_array(self.forces, n_atoms, "forces"))
        object.__setattr__(
            self, "rhf_gradient", _freeze_grad_array(self.rhf_gradient, n_atoms, "rhf_gradient")
        )
        object.__setattr__(
            self,
            "cis_excitation_gradient",
            _freeze_grad_array(self.cis_excitation_gradient, n_atoms, "cis_excitation_gradient"),
        )
        if (self.mm_gradient is None) != (self.mm_forces is None):
            msg = "mm_gradient and mm_forces must both be provided or both be None"
            raise ValueError(msg)
        if self.mm_gradient is not None and self.mm_forces is not None:
            mm_g = _freeze_mm_grad_array(self.mm_gradient, "mm_gradient")
            mm_f = _freeze_mm_grad_array(self.mm_forces, "mm_forces")
            if mm_g.shape != mm_f.shape:
                msg = f"mm_gradient shape {mm_g.shape} != mm_forces shape {mm_f.shape}"
                raise ValueError(msg)
            object.__setattr__(self, "mm_gradient", mm_g)
            object.__setattr__(self, "mm_forces", mm_f)

        object.__setattr__(
            self, "total_energy", _require_finite_real_scalar(self.total_energy, "total_energy")
        )
        object.__setattr__(
            self, "rhf_energy", _require_finite_real_scalar(self.rhf_energy, "rhf_energy")
        )
        object.__setattr__(
            self,
            "excitation_energy",
            _require_finite_real_scalar(self.excitation_energy, "excitation_energy"),
        )
        object.__setattr__(
            self,
            "excitation_energy_ev",
            _require_finite_real_scalar(self.excitation_energy_ev, "excitation_energy_ev"),
        )
        if isinstance(self.wavelength_nm, bool) or not isinstance(
            self.wavelength_nm, (int, float, np.number)
        ):
            msg = f"wavelength_nm must be a real scalar, got {self.wavelength_nm!r}"
            raise ValueError(msg)
        wl_val = float(self.wavelength_nm)
        if math.isnan(wl_val) or wl_val < 0.0:
            msg = f"wavelength_nm must be nonnegative and non-NaN, got {wl_val!r}"
            raise ValueError(msg)
        object.__setattr__(self, "wavelength_nm", wl_val)
        object.__setattr__(
            self, "transition_dipole", _freeze_vec3(self.transition_dipole, "transition_dipole")
        )
        object.__setattr__(
            self,
            "oscillator_strength",
            _require_finite_real_scalar(self.oscillator_strength, "oscillator_strength"),
        )
        object.__setattr__(self, "state_index", _require_pos_int(self.state_index, "state_index"))
        object.__setattr__(self, "spin_state", _require_spin_state(self.spin_state))
        object.__setattr__(self, "n_frozen", _require_nonneg_int(self.n_frozen, "n_frozen"))
        object.__setattr__(
            self, "cphf_converged", _require_bool(self.cphf_converged, "cphf_converged")
        )
        object.__setattr__(
            self, "cphf_iterations", _require_nonneg_int(self.cphf_iterations, "cphf_iterations")
        )
        object.__setattr__(
            self, "cphf_residual", _require_finite_real_scalar(self.cphf_residual, "cphf_residual")
        )
        if self.state_amplitudes is not None:
            sa = _as_real_f64_contiguous(self.state_amplitudes, "state_amplitudes", copy=True)
            if sa.ndim != 2 or not np.all(np.isfinite(sa)):
                msg = (
                    "state_amplitudes must be a finite 2D float64 array, "
                    f"got shape {sa.shape}"
                )
                raise ValueError(msg)
            sa.setflags(write=False)
            object.__setattr__(self, "state_amplitudes", sa)
        if self.tracking_result is not None and not isinstance(
            self.tracking_result, StateTrackingResult
        ):
            msg = (
                "tracking_result must be a StateTrackingResult or None, "
                f"got {type(self.tracking_result).__name__}"
            )
            raise ValueError(msg)

    def __eq__(self, other: object) -> bool:
        """Compare two `RICISGradientResult` instances by exact value equality."""

        if not isinstance(other, RICISGradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.rhf_energy == other.rhf_energy
            and self.excitation_energy == other.excitation_energy
            and self.excitation_energy_ev == other.excitation_energy_ev
            and self.wavelength_nm == other.wavelength_nm
            and self.oscillator_strength == other.oscillator_strength
            and self.state_index == other.state_index
            and self.spin_state == other.spin_state
            and self.n_frozen == other.n_frozen
            and self.cphf_converged == other.cphf_converged
            and self.cphf_iterations == other.cphf_iterations
            and self.cphf_residual == other.cphf_residual
            and self.tracking_result == other.tracking_result
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.rhf_gradient, other.rhf_gradient)
            and np.array_equal(self.cis_excitation_gradient, other.cis_excitation_gradient)
            and np.array_equal(self.transition_dipole, other.transition_dipole)
            and _opt_array_equal(self.mm_gradient, other.mm_gradient)
            and _opt_array_equal(self.mm_forces, other.mm_forces)
            and _opt_array_equal(self.state_amplitudes, other.state_amplitudes)
        )


def _validate_rhf_for_cis_grad(
    rhf_result: RHFResult,
    system: MolecularSystem,
    orb_basis: BasisSet,
    overlap_ref: np.ndarray,
    expected_e_nuc: float,
    *,
    aux_basis: BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    integrals: RIIntegrals | None = None,
    expected_schwarz_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(rhf_result, RHFResult):
        msg = f"rhf_result must be an RHFResult, got {type(rhf_result).__name__}"
        raise ValueError(msg)
    if not isinstance(rhf_result.converged, bool) or not rhf_result.converged:
        msg = "RI-CIS analytical gradient requires a converged RHFResult"
        raise ValueError(msg)
    n_ao = orb_basis.n_ao
    n_occ = _require_nonneg_int(rhf_result.n_occ, "rhf_result.n_occ")
    n_mo = _require_nonneg_int(rhf_result.n_mo, "rhf_result.n_mo")
    if n_occ < 1 or n_occ > n_mo or n_mo > n_ao:
        msg = f"invalid orbital counts in rhf_result: n_occ={n_occ}, n_mo={n_mo}, n_ao={n_ao}"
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
            f"expected nuclear energy ({expected_e_nuc:.12f})"
        )
        raise ValueError(msg)

    mo_coeff = _as_real_f64_contiguous(rhf_result.mo_coefficients, "rhf_result.mo_coefficients")
    eps_mo = _as_real_f64_contiguous(rhf_result.orbital_energies, "rhf_result.orbital_energies")
    ovlp_rhf = _as_real_f64_contiguous(rhf_result.overlap_matrix, "rhf_result.overlap_matrix")
    fock_rhf = _as_real_f64_contiguous(rhf_result.fock_matrix, "rhf_result.fock_matrix")
    if mo_coeff.shape != (n_ao, n_mo) or eps_mo.shape != (n_mo,):
        msg = "rhf_result orbital shapes do not match basis"
        raise ValueError(msg)
    if ovlp_rhf.shape != (n_ao, n_ao) or fock_rhf.shape != (n_ao, n_ao):
        msg = f"rhf_result overlap_matrix and fock_matrix must have shape {(n_ao, n_ao)}"
        raise ValueError(msg)
    if not (np.all(np.isfinite(mo_coeff)) and np.all(np.isfinite(eps_mo))):
        msg = "rhf_result contains non-finite orbital values"
        raise ValueError(msg)
    _check_matrix_finite_and_symmetric(ovlp_rhf, "rhf_result.overlap_matrix")
    _check_matrix_finite_and_symmetric(fock_rhf, "rhf_result.fock_matrix")
    s_diff = float(np.max(np.abs(ovlp_rhf - overlap_ref)))
    if not np.isfinite(s_diff) or s_diff > 1e-10:
        msg = f"rhf_result.overlap_matrix disagrees with system/basis overlap by {s_diff:.3e}"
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


def _open_cis_response_executor(b_scf: np.ndarray) -> RICPUResponseExecutor:
    """Open the float64 CPU response executor of a CIS gradient."""

    return RICPUResponseExecutor(
        b_scf,
        workspace_budget_bytes=cpu_response_budget(b_scf.shape[1], _GRAD_HOST_BUFFER_CAP_BYTES),
    )


def _build_cis_r_response_ao(
    b_scf: np.ndarray,
    r_ao: np.ndarray,
    *,
    delta_s: float,
    cpu_ri_exec: RICPUResponseExecutor | None = None,
) -> np.ndarray:
    """Compute ``H_R = 2 * delta_s * J(R) - K(R)`` for non-symmetric ``R = C_act X C_vir^T``.

    Pass ``cpu_ri_exec`` to reuse one open executor of ``b_scf`` over several calls.
    """

    if cpu_ri_exec is None:
        with _open_cis_response_executor(b_scf) as local_exec:
            return local_exec.apply(r_ao, symmetric=False, c_j=2.0 * delta_s, c_k=-1.0)
    return cpu_ri_exec.apply(r_ao, symmetric=False, c_j=2.0 * delta_s, c_k=-1.0)


def _cis_density_bytes(
    n_ao: int, factor: _MetricFactor, n_occ: int, n_occ_act: int, n_virt: int
) -> int:
    """Count the separable build, then the transition exchange added to its ``gamma_3c``."""

    dense = 8 * factor.n_aux * n_ao**2
    return max(
        _relaxed_density_bytes(n_ao, factor, n_occ),
        dense + _transition_density_bytes(n_ao, factor, n_occ_act, n_virt),
    )


def _build_cis_r_2e_densities(
    b_scf: np.ndarray,
    factor_scf: _MetricFactor,
    c_act: np.ndarray,
    c_vir: np.ndarray,
    x_amp: np.ndarray,
    r_sym: np.ndarray,
    *,
    delta_s: float,
    eri_3c_scf_raw: np.ndarray | None,
    gamma_3c_out: np.ndarray | None = None,
    gamma_2c_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build or accumulate 3-center and 2-center auxiliary densities for CIS 2e energy."""

    n_eff, n_ao, _ = b_scf.shape
    n_aux = factor_scf.n_aux
    n_occ_act = c_act.shape[1]
    n_virt = c_vir.shape[1]

    gamma_3c = (
        np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
        if gamma_3c_out is None
        else gamma_3c_out
    )
    gamma_2c = (
        np.zeros((n_aux, n_aux), dtype=np.float64)
        if gamma_2c_out is None
        else gamma_2c_out
    )
    p_blk_aux = max(1, min(n_aux, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_ao)))

    if delta_s != 0.0:
        b_flat = b_scf.reshape(n_eff, n_ao * n_ao)
        c_r = factor_scf.apply_inv_sqrt_t((b_flat @ r_sym.ravel())[:, None]).ravel()
        for p0 in range(0, n_aux, p_blk_aux):
            p1 = min(n_aux, p0 + p_blk_aux)
            gamma_3c[p0:p1] += ((4.0 * delta_s) * c_r[p0:p1])[:, None, None] * r_sym[None, :, :]
        gamma_2c += (2.0 * delta_s) * np.outer(c_r, c_r)
        if factor_scf.has_dropped:
            assert eri_3c_scf_raw is not None
            v_r_raw = eri_3c_scf_raw.reshape(n_aux, n_ao * n_ao) @ r_sym.ravel()
            gamma_2c += factor_scf.dropped_2c_correction(v_r_raw, v_r_raw, coeff=2.0 * delta_s)

    # Exchange term: -sum_{i,b} u_Q[i,b] * w_Q[i,b] with u = B_oo X, w = X B_vv.
    u_q = np.empty((n_eff, n_occ_act, n_virt), dtype=np.float64)
    w_q = np.empty((n_eff, n_occ_act, n_virt), dtype=np.float64)
    p_blk = max(
        1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * max(n_occ_act, n_virt)))
    )
    c_act_x = c_act @ x_amp  # (n_ao, n_virt)
    c_vir_xt = c_vir @ x_amp.T  # (n_ao, n_occ_act)
    for p0 in range(0, n_eff, p_blk):
        p1 = min(n_eff, p0 + p_blk)
        bp = p1 - p0
        b_2d = b_scf[p0:p1].reshape(bp * n_ao, n_ao)
        tmp_u = (b_2d @ c_act_x).reshape(bp, n_ao, n_virt)
        u_q[p0:p1] = np.matmul(c_act.T, tmp_u)
        tmp_w = (b_2d @ c_vir).reshape(bp, n_ao, n_virt)
        w_q[p0:p1] = np.matmul(c_vir_xt.T, tmp_w)

    tu_2d = factor_scf.apply_inv_sqrt_t(u_q.reshape(n_eff, n_occ_act * n_virt))
    tw_2d = factor_scf.apply_inv_sqrt_t(w_q.reshape(n_eff, n_occ_act * n_virt))
    tu = tu_2d.reshape(n_aux, n_occ_act, n_virt)
    tw = tw_2d.reshape(n_aux, n_occ_act, n_virt)

    # 3-center exchange contraction in bounded P-chunks.
    for p0 in range(0, n_aux, p_blk_aux):
        p1 = min(n_aux, p0 + p_blk_aux)
        bp = p1 - p0
        tw_xt = (tw[p0:p1].reshape(bp * n_occ_act, n_virt) @ x_amp.T).reshape(
            bp, n_occ_act, n_occ_act
        )
        oo_tmp = (tw_xt.reshape(bp * n_occ_act, n_occ_act) @ c_act.T).reshape(bp, n_occ_act, n_ao)
        blk_oo = np.matmul(c_act, oo_tmp)

        xt_tu = np.matmul(x_amp.T, tu[p0:p1])
        vv_tmp = (xt_tu.reshape(bp * n_virt, n_virt) @ c_vir.T).reshape(bp, n_virt, n_ao)
        blk_vv = np.matmul(c_vir, vv_tmp)

        gamma_3c[p0:p1] -= 0.5 * (blk_oo + blk_oo.transpose(0, 2, 1))
        gamma_3c[p0:p1] -= 0.5 * (blk_vv + blk_vv.transpose(0, 2, 1))

    exch_2c = tu_2d @ tw_2d.T
    gamma_2c -= 0.5 * (exch_2c + exch_2c.T)

    if factor_scf.has_dropped:
        assert eri_3c_scf_raw is not None
        u_raw = np.empty((n_aux, n_occ_act, n_virt), dtype=np.float64)
        w_raw = np.empty((n_aux, n_occ_act, n_virt), dtype=np.float64)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            e_2d = eri_3c_scf_raw[p0:p1].reshape(bp * n_ao, n_ao)
            tmp_u = (e_2d @ c_act_x).reshape(bp, n_ao, n_virt)
            u_raw[p0:p1] = np.matmul(c_act.T, tmp_u)
            tmp_w = (e_2d @ c_vir).reshape(bp, n_ao, n_virt)
            w_raw[p0:p1] = np.matmul(c_vir_xt.T, tmp_w)
        gamma_2c += factor_scf.dropped_2c_correction(u_raw, w_raw, coeff=-1.0)

    gamma_2c[:] = 0.5 * (gamma_2c + gamma_2c.T)
    return gamma_3c, gamma_2c


_ReferenceOrbitalFrame = tuple[BasisSet, np.ndarray, np.ndarray]


def _reference_orbital_frame(
    scf: Any,
    name: str,
    scf_type: type,
    system: MolecularSystem,
    geometry_name: str,
    basis: str | BasisSet,
    *,
    spherical: bool | None,
    n_frozen: int,
) -> _ReferenceOrbitalFrame:
    """Return the basis and the active occupied and virtual orbitals of a reference SCF.

    The result must be converged and belong to ``system`` and ``basis``. A `BasisSet` may be
    centered on another geometry of the same atoms.
    """

    if not isinstance(scf, scf_type):
        msg = f"{name} must be an {scf_type.__name__}, got {type(scf).__name__}"
        raise ValueError(msg)
    if not isinstance(scf.converged, bool) or not scf.converged:
        msg = f"{name} must be a converged {scf_type.__name__}"
        raise ValueError(msg)
    if isinstance(basis, BasisSet):
        shells = tuple(
            replace(shell, center_bohr=system.positions_bohr[shell.atom_index])
            for shell in basis.shells
        )
        orb_basis = replace(basis, shells=shells)
    else:
        orb_basis = load_basis(system, basis, spherical=spherical)

    n_occ = _require_nonneg_int(scf.n_occ, f"{name}.n_occ")
    n_mo = _require_nonneg_int(scf.n_mo, f"{name}.n_mo")
    if 2 * n_occ != system.n_electrons:
        msg = f"2 * {name}.n_occ ({2 * n_occ}) does not match n_electrons ({system.n_electrons})"
        raise ValueError(msg)
    if n_frozen >= n_occ or n_mo <= n_occ or n_mo > orb_basis.n_ao:
        msg = (
            f"{name} orbital counts are incompatible with n_frozen={n_frozen} and basis "
            f"n_ao={orb_basis.n_ao}"
        )
        raise ValueError(msg)
    c_mo = _as_real_f64_contiguous(scf.mo_coefficients, f"{name}.mo_coefficients")
    if c_mo.shape != (orb_basis.n_ao, n_mo) or not np.all(np.isfinite(c_mo)):
        msg = (
            f"{name}.mo_coefficients must be finite with shape {(orb_basis.n_ao, n_mo)}, "
            f"got {c_mo.shape}"
        )
        raise ValueError(msg)
    expected = compute_overlap_matrix(orb_basis)
    overlap = _as_real_f64_contiguous(scf.overlap_matrix, f"{name}.overlap_matrix")
    if overlap.shape != expected.shape:
        msg = f"{name}.overlap_matrix shape {overlap.shape} does not match basis {expected.shape}"
        raise ValueError(msg)
    error = float(np.max(np.abs(overlap - expected)))
    if not error <= 1e-10:
        msg = (
            f"{name}.overlap_matrix disagrees with {geometry_name} and basis by {error:.3e}. "
            "Pass the geometry and the basis of that SCF"
        )
        raise ValueError(msg)
    ortho_err = float(np.max(np.abs(c_mo.T @ expected @ c_mo - np.eye(n_mo))))
    if not ortho_err <= 1e-6:
        msg = f"{name}.mo_coefficients are not S-orthonormal (max error {ortho_err:.3e})"
        raise ValueError(msg)
    actual_geom = getattr(scf, "geometry_fingerprint", None)
    if actual_geom is not None and actual_geom != compute_geometry_fingerprint(system):
        msg = (
            f"{name} was solved at another geometry than {geometry_name}. "
            "Pass the geometry of that SCF"
        )
        raise ValueError(msg)
    actual_basis = getattr(scf, "basis_fingerprint", None)
    if actual_basis is not None and actual_basis != compute_basis_fingerprint(orb_basis):
        msg = (
            f"{name} orbital basis does not match basis at {geometry_name}. "
            "Pass the geometry and the basis of that SCF"
        )
        raise ValueError(msg)

    c_act = np.array(c_mo[:, n_frozen:n_occ], dtype=np.float64, copy=True)
    c_vir = np.array(c_mo[:, n_occ:n_mo], dtype=np.float64, copy=True)
    c_act.setflags(write=False)
    c_vir.setflags(write=False)
    return orb_basis, c_act, c_vir


def _supplied_reference_frame(
    scf: Any,
    name: str,
    scf_type: type,
    reference_amplitudes: Any,
    *,
    reference_system: MolecularSystem | None,
    system: MolecularSystem,
    basis: str | BasisSet,
    spherical: bool | None,
    n_frozen: int,
) -> _ReferenceOrbitalFrame | None:
    """Return the orbitals of reference amplitudes that were passed to a gradient function."""

    if scf is None:
        if reference_system is not None:
            msg = f"reference_system requires {name}"
            raise ValueError(msg)
        return None
    if reference_amplitudes is None:
        msg = f"{name} requires reference_amplitudes"
        raise ValueError(msg)
    geometry_name = "system" if reference_system is None else "reference_system"
    ref_system = system if reference_system is None else reference_system
    for value, label in ((system, "system"), (ref_system, geometry_name)):
        if not isinstance(value, MolecularSystem):
            msg = f"{label} must be a MolecularSystem, got {type(value).__name__}"
            raise ValueError(msg)
    if (
        not np.array_equal(ref_system.atomic_numbers, system.atomic_numbers)
        or ref_system.charge != system.charge
        or ref_system.spin != system.spin
    ):
        msg = "reference_system must have the atoms, charge and spin of system"
        raise ValueError(msg)
    if isinstance(basis, BasisSet):
        _validate_basis_matches_system(system, basis, "basis")
    frame = _reference_orbital_frame(
        scf,
        name,
        scf_type,
        ref_system,
        geometry_name,
        basis,
        spherical=spherical,
        n_frozen=_require_nonneg_int(n_frozen, "n_frozen"),
    )
    validate_reference_result(
        reference_amplitudes,
        "reference_amplitudes",
        scf_energy=float(scf.total_energy),
        scf_name=name,
    )
    return frame


def _warn_reference_orbitals(name: str, *, stacklevel: int = 5) -> None:
    """Warn that reference amplitudes may belong to another orbital gauge."""

    warnings.warn(
        "reference_amplitudes may belong to other orbitals than those of this gradient. Another "
        "SCF can return other signs or another order, and a wrong state can then be selected. "
        f"Pass the SCF result behind the amplitudes as {name}",
        RuntimeWarning,
        stacklevel=stacklevel,
    )


def _warn_if_reference_orbitals_are_unknown(
    reference_amplitudes: Any,
    scf_result: Any,
    name: str,
) -> bool:
    """Warn unless the caller passed the SCF that the reference amplitudes can belong to.

    Returns ``True`` when bare amplitudes are trusted next to ``scf_result`` or a warning
    was emitted, and ``False`` when the match must still verify that the reference fits the
    solved roots. Called from a single-pass driver.
    """

    ground_energy = getattr(reference_amplitudes, "ground_energy", None)
    if scf_result is not None:
        if ground_energy is None:
            return True
        ref_scf_model = getattr(reference_amplitudes, "scf_model", None)
        cur_ks_model = getattr(scf_result, "ks_model", None)
        models_differ = (
            ref_scf_model is not None
            and cur_ks_model is not None
            and bool(ref_scf_model.differences_from(cur_ks_model))
        )
        if not models_differ and float(ground_energy) == float(scf_result.total_energy):
            return False
    _warn_reference_orbitals(name, stacklevel=6)
    return True


def _reference_disagrees_with_solved_roots(
    reference_amplitudes: Any,
    tracking_res: StateTrackingResult,
    ref_root0: int,
    target_energies_ha: np.ndarray,
    *,
    is_fp32: bool,
) -> bool:
    """Return whether a reference result disagrees with the roots solved on this SCF."""

    matched_j = int(tracking_res.reference_to_target[ref_root0])
    if matched_j < 0:
        return True
    if not float(tracking_res.assigned_overlaps[ref_root0]) >= 1.0 - 1e-3:
        return True
    ref_energies = getattr(reference_amplitudes, "excitation_energies", None)
    if ref_energies is not None:
        ref_energies_arr = np.asarray(ref_energies, dtype=np.float64)
        if ref_energies_arr.ndim == 1 and ref_root0 < ref_energies_arr.shape[0]:
            tol = 1e-4 if is_fp32 else 1e-6
            diff = abs(float(ref_energies_arr[ref_root0]) - float(target_energies_ha[matched_j]))
            if not diff <= tol:
                return True
    return False


def _prepare_reference_amplitudes(
    reference_amplitudes: Any,
    *,
    state_idx: int,
    n_occ_act: int,
    n_virt: int,
    spin_state: Literal["singlet", "triplet"],
) -> tuple[np.ndarray, int]:
    """Validate and normalize reference CIS amplitudes and return ``(ref_3d, ref_root0)``."""

    if hasattr(reference_amplitudes, "spin_state"):
        ref_spin = _require_spin_state(reference_amplitudes.spin_state)
        if ref_spin != spin_state:
            msg = (
                f"reference_amplitudes.spin_state ({ref_spin!r}) does not match "
                f"spin_state ({spin_state!r})"
            )
            raise ValueError(msg)

    if isinstance(reference_amplitudes, CISResult) or (
        hasattr(reference_amplitudes, "amplitudes")
        and hasattr(reference_amplitudes, "n_occ_active")
        and hasattr(reference_amplitudes, "n_virt")
    ):
        if reference_amplitudes.n_occ_active != n_occ_act or reference_amplitudes.n_virt != n_virt:
            msg = (
                "reference_amplitudes orbital dimensions "
                f"({reference_amplitudes.n_occ_active}, {reference_amplitudes.n_virt}) "
                f"do not match ({n_occ_act}, {n_virt})"
            )
            raise ValueError(msg)
        ref_3d = _as_real_f64_contiguous(reference_amplitudes.amplitudes, "reference_amplitudes")
        if state_idx > ref_3d.shape[0]:
            msg = (
                f"state_index ({state_idx}) exceeds reference_amplitudes root count "
                f"({ref_3d.shape[0]})"
            )
            raise ValueError(msg)
        return ref_3d, state_idx - 1

    arr = _as_real_f64_contiguous(reference_amplitudes, "reference_amplitudes")
    if not np.all(np.isfinite(arr)):
        msg = "reference_amplitudes must contain only finite values"
        raise ValueError(msg)
    if arr.ndim == 3:
        if arr.shape[0] < 1 or arr.shape[1:] != (n_occ_act, n_virt):
            msg = (
                "3D reference_amplitudes must have shape "
                f"(n_ref, {n_occ_act}, {n_virt}), got {arr.shape}"
            )
            raise ValueError(msg)
        if state_idx > arr.shape[0]:
            msg = (
                f"state_index ({state_idx}) exceeds reference_amplitudes root count "
                f"({arr.shape[0]})"
            )
            raise ValueError(msg)
        return arr, state_idx - 1
    if arr.ndim == 2:
        if arr.shape == (n_occ_act, n_virt):
            return np.ascontiguousarray(arr[None, :, :], dtype=np.float64), 0
        if arr.shape[0] >= 1 and arr.shape[1] == n_occ_act * n_virt:
            if state_idx > arr.shape[0]:
                msg = (
                    f"state_index ({state_idx}) exceeds reference_amplitudes root count "
                    f"({arr.shape[0]})"
                )
                raise ValueError(msg)
            return (
                np.ascontiguousarray(
                    arr.reshape(arr.shape[0], n_occ_act, n_virt), dtype=np.float64
                ),
                state_idx - 1,
            )
    msg = (
        "reference_amplitudes must have shape (n_ref, n_occ_active, n_virt), "
        "(n_occ_active, n_virt), or (n_ref, n_occ_active * n_virt) matching "
        f"({n_occ_act}, {n_virt}), got {arr.shape}"
    )
    raise ValueError(msg)


def _next_reference_amplitudes(
    previous: np.ndarray | None,
    previous_frame: _ReferenceOrbitalFrame | None,
    amplitudes: np.ndarray,
    selected: np.ndarray | None,
    projected: np.ndarray | None,
    tracking: StateTrackingResult | None,
) -> np.ndarray:
    """Advance a single state or a bank of reference rows into the current orbital frame."""

    if previous is None:
        updated = np.array(amplitudes, dtype=np.float64, copy=True)
    elif (
        previous.ndim == 2
        and previous_frame is not None
        and previous.shape == (previous_frame[1].shape[1], previous_frame[2].shape[1])
    ):
        # The virtual count may change. Only the previous frame identifies a 2D single
        # state unambiguously. The gradient result already aligned and froze its phase.
        assert selected is not None
        return selected
    else:
        assert tracking is not None and projected is not None
        updated = np.array(projected, dtype=np.float64, copy=True)
        for row, target in enumerate(tracking.reference_to_target):
            if target >= 0:
                updated[row] = tracking.phase_signs[target] * amplitudes[target]
            else:
                norm = float(np.linalg.norm(updated[row]))
                if not math.isfinite(norm) or norm <= 0.0:
                    raise StateTrackingError(f"invalid projection of unmatched reference {row}")
                updated[row] /= norm
    updated.setflags(write=False)
    return updated


class _NeedsFloat64Rerun(Exception):
    """Internal signal that a close root needs a second pass in float64.

    Attributes:
        n_roots: Number of roots that the second pass has to solve.
        orbital_frame: Orbital basis, active occupied and virtual orbitals of the first pass.
        has_fp32_inputs: Whether the integrals or the RHF solver were FP32.
        rhf: Float64 RHF result for the second pass, or ``None`` to solve it again.
        supplied_root: Amplitudes of the selected root of ``cis_result``, which the second
            pass has to find again, or ``None`` if the first pass solved the roots.
    """

    def __init__(
        self,
        n_roots: int,
        orbital_frame: _ReferenceOrbitalFrame,
        *,
        has_fp32_inputs: bool,
        rhf: RHFResult | None = None,
        supplied_root: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.n_roots = n_roots
        self.orbital_frame = orbital_frame
        self.has_fp32_inputs = has_fp32_inputs
        self.rhf = rhf
        self.supplied_root = supplied_root


def _resolve_rhf_in_float64(rhf: RHFResult, integrals: RIIntegrals) -> RHFResult:
    """Converge a supplied RHF result on float64 integrals and keep its orbital signs."""

    solved = run_rhf(
        integrals,
        config=replace(_DEFAULT_GRAD_RHF_CONFIG, backend="cpu"),
        initial_density=rhf.density_matrix,
    )
    shift = float(np.max(np.abs(solved.density_matrix - rhf.density_matrix)))
    if not solved.converged or shift > 1e-3 or solved.n_mo != rhf.n_mo:
        msg = (
            "RI-CIS roots within 1e-3 Ha need a more accurate rhf_result, and solving it again "
            "did not lead back to the same state. Solve it with float64 integrals and tight "
            "thresholds, or omit rhf_result"
        )
        raise ValueError(msg)
    overlaps = np.sum(
        rhf.mo_coefficients * (integrals.overlap @ solved.mo_coefficients), axis=0
    )
    return replace(
        solved, mo_coefficients=solved.mo_coefficients * np.where(overlaps < 0.0, -1.0, 1.0)
    )


def _run_ri_cis_gradient_core(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    state_index: int = 1,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_roots: int | None = None,
    n_frozen: int = 0,
    aux_basis: str | BasisSet | None = None,
    point_charges: Any | None = None,
    rhf_result: RHFResult | None = None,
    cis_result: CISResult | None = None,
    integrals: RIIntegrals | None = None,
    rhf_config: RHFConfig | None = None,
    grad_config: RIMP2GradientConfig | None = None,
    cis_tol: float = 1e-10,
    cis_max_iter: int = 200,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
    reference_amplitudes: np.ndarray | CISResult | None = None,
    reference_orbital_frame: _ReferenceOrbitalFrame | None = None,
    track_min_overlap: float = 0.5,
    allow_ambiguous_state_match: bool = False,
    allow_unstable_reference: bool = False,
) -> tuple[
    RICISGradientResult,
    np.ndarray,
    RHFResult,
    BasisSet,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Internal driver returning gradient result, amplitudes, and current MO frame."""

    kwargs: dict[str, Any] = {
        "state_index": state_index,
        "spin_state": spin_state,
        "n_roots": n_roots,
        "n_frozen": n_frozen,
        "aux_basis": aux_basis,
        "point_charges": point_charges,
        "rhf_result": rhf_result,
        "cis_result": cis_result,
        "integrals": integrals,
        "rhf_config": rhf_config,
        "grad_config": grad_config,
        "cis_tol": cis_tol,
        "cis_max_iter": cis_max_iter,
        "spherical": spherical,
        "lindep": lindep,
        "pair_screen_tol": pair_screen_tol,
        "schwarz_tol": schwarz_tol,
        "eri_precision": eri_precision,
        "eri_backend": eri_backend,
        "backend": backend,
        "reference_amplitudes": reference_amplitudes,
        "reference_orbital_frame": reference_orbital_frame,
        "track_min_overlap": track_min_overlap,
        "allow_ambiguous_state_match": allow_ambiguous_state_match,
        "allow_unstable_reference": allow_unstable_reference,
    }
    try:
        return _run_ri_cis_gradient_once(system, basis, **kwargs)
    except _NeedsFloat64Rerun as exc:
        if exc.has_fp32_inputs and (
            integrals is not None
            or rhf_result is not None
            or eri_precision == "fp32"
            or (grad_config is not None and grad_config.eri_precision == "fp32")
            or (rhf_config is not None and rhf_config.backend == "mlx_fp32")
        ):
            msg = (
                "RI-CIS roots within 1e-3 Ha need float64 integrals and reference "
                "orbitals. Pass eri_precision='fp64', do not supply FP32 integrals or "
                "an FP32 rhf_result, and do not set RHFConfig(backend='mlx_fp32')"
            )
            raise ValueError(msg) from None
        rerun: dict[str, Any] = {
            "cis_result": None,
            "_force_cpu_cis": True,
            "_min_cis_roots": exc.n_roots,
        }
        if exc.has_fp32_inputs:
            rerun["eri_precision"] = "fp64"
            if grad_config is not None and grad_config.eri_precision is None:
                rerun["grad_config"] = replace(grad_config, eri_precision="fp64")
        else:
            rerun["rhf_result"] = exc.rhf
        if reference_amplitudes is not None and reference_orbital_frame is None:
            rerun["reference_orbital_frame"] = exc.orbital_frame
        if exc.supplied_root is not None:
            rerun["_supplied_root"] = (*exc.orbital_frame[1:], exc.supplied_root)
    # The traceback of the signal holds the integrals of the first pass. Leaving the handler
    # frees them before the second pass builds its own.
    return _run_ri_cis_gradient_once(system, basis, **{**kwargs, **rerun})


def _run_ri_cis_gradient_once(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    state_index: int = 1,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_roots: int | None = None,
    n_frozen: int = 0,
    aux_basis: str | BasisSet | None = None,
    point_charges: Any | None = None,
    rhf_result: RHFResult | None = None,
    cis_result: CISResult | None = None,
    integrals: RIIntegrals | None = None,
    rhf_config: RHFConfig | None = None,
    grad_config: RIMP2GradientConfig | None = None,
    cis_tol: float = 1e-10,
    cis_max_iter: int = 200,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
    reference_amplitudes: np.ndarray | CISResult | None = None,
    reference_orbital_frame: _ReferenceOrbitalFrame | None = None,
    track_min_overlap: float = 0.5,
    allow_ambiguous_state_match: bool = False,
    allow_unstable_reference: bool = False,
    _force_cpu_cis: bool = False,
    _min_cis_roots: int = 0,
    _supplied_root: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[
    RICISGradientResult,
    np.ndarray,
    RHFResult,
    BasisSet,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Single-pass internal gradient driver supporting optional forced CPU CIS.

    ``_supplied_root`` holds active occupied orbitals, virtual orbitals and amplitudes of the
    root that a rerun must select again.
    """

    state_idx = _require_pos_int(state_index, "state_index")
    spin_norm = _require_spin_state(spin_state)
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    cis_tol_val = _require_pos_float(cis_tol, "cis_tol")
    cis_max_it = _require_pos_int(cis_max_iter, "cis_max_iter")
    track_min_ovlp = _require_finite_real_scalar(track_min_overlap, "track_min_overlap")
    if track_min_ovlp < 0.0 or track_min_ovlp > 1.0:
        msg = f"track_min_overlap must lie in [0.0, 1.0], got {track_min_ovlp!r}"
        raise ValueError(msg)
    allow_ambig_match = _require_bool(
        allow_ambiguous_state_match, "allow_ambiguous_state_match"
    )
    allow_unstable = _require_bool(allow_unstable_reference, "allow_unstable_reference")
    if n_roots is not None:
        n_roots_val = _require_pos_int(n_roots, "n_roots")
        if n_roots_val < state_idx:
            msg = f"n_roots ({n_roots_val}) must be at least state_index ({state_idx})"
            raise ValueError(msg)
    else:
        n_roots_val = None
    if rhf_config is not None and not isinstance(rhf_config, RHFConfig):
        msg = f"rhf_config must be an RHFConfig or None, got {type(rhf_config).__name__}"
        raise ValueError(msg)
    if grad_config is not None and not isinstance(grad_config, RIMP2GradientConfig):
        msg = (
            f"grad_config must be an RIMP2GradientConfig or None, got {type(grad_config).__name__}"
        )
        raise ValueError(msg)
    g_cfg = RIMP2GradientConfig() if grad_config is None else grad_config
    backend_req = _merge_grad_backend_request(backend, g_cfg.backend)
    schwarz_val, schwarz_explicit = _merge_schwarz_tol_with_explicit(
        schwarz_tol, g_cfg.schwarz_tol
    )
    eri_precision_req = _merge_eri_precision_request(eri_precision, g_cfg.eri_precision)
    eri_backend_req = _merge_eri_backend_request(eri_backend, g_cfg.eri_backend)

    if integrals is not None and not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
        raise ValueError(msg)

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

    pc_field = _coerce_point_charge_field(point_charges)
    pc_field = _validate_point_charges_for_integrals(pc_field, integrals)
    e_nuc_mm = (
        nuclear_mm_repulsion_energy(system, pc_field)
        if pc_field is not None and pc_field.include_nuc_mm
        else 0.0
    )
    expected_e_nuc = system.nuclear_repulsion_energy + e_nuc_mm

    overlap_exact = compute_overlap_matrix(orb_basis)
    j2c_scf_sym = _symmetrize_matrix(compute_eri_2c_matrix(scf_aux))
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
        if not factor_scf.has_dropped:
            eri_3c_scf_raw = None
        kinetic = compute_kinetic_matrix(orb_basis)
        nuclear = compute_nuclear_matrix(
            system.atomic_numbers, system.positions_bohr, orb_basis
        )
        if pc_field is not None and pc_field.n_charges > 0:
            nuclear = nuclear + compute_point_charge_attraction(
                pc_field,
                orb_basis,
                backend="cpu" if actual_eri_precision == "fp64" else backend_req,
            )
        ints_work = _make_local_ri_integrals(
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
    else:
        if integrals.n_ao != orb_basis.n_ao or integrals.n_electrons != system.n_electrons:
            msg = "integrals dimensions do not match system and basis"
            raise ValueError(msg)
        if abs(integrals.nuclear_repulsion_energy - expected_e_nuc) > 1e-10:
            msg = "integrals.nuclear_repulsion_energy does not match system and point_charges"
            raise ValueError(msg)
        ovlp_diff = float(np.max(np.abs(integrals.overlap - overlap_exact)))
        if not np.isfinite(ovlp_diff) or ovlp_diff > 1e-10:
            msg = f"integrals.overlap disagrees with system/basis overlap by {ovlp_diff:.3e}"
            raise ValueError(msg)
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
        ints_work = integrals

    if rhf_result is None:
        cfg = _DEFAULT_GRAD_RHF_CONFIG if rhf_config is None else rhf_config
        rhf = run_rhf(ints_work, config=cfg)
        if not rhf.converged:
            msg = (
                f"RI-RHF failed to converge in {rhf.iterations} iterations "
                f"(max_diis_error={rhf.max_diis_error:.3e})"
            )
            raise ValueError(msg)
    else:
        rhf = rhf_result

    c_mo, eps_mo, fock_ao = _validate_rhf_for_cis_grad(
        rhf,
        system,
        orb_basis,
        overlap_exact,
        expected_e_nuc,
        aux_basis=scf_aux,
        point_charges=pc_field,
        integrals=integrals,
        expected_schwarz_tol=exp_scf_schwarz_tol,
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_mo)

    n_occ = rhf.n_occ
    n_mo = rhf.n_mo
    if n_frz < 0 or n_frz >= n_occ:
        msg = f"n_frozen ({n_frz}) must lie in [0, rhf.n_occ - 1 ({n_occ - 1})]"
        raise ValueError(msg)
    n_occ_act = n_occ - n_frz
    n_virt = n_mo - n_occ
    n_cis_dim = n_occ_act * n_virt
    if n_virt < 1:
        msg = "RI-CIS gradient requires at least one virtual orbital"
        raise ValueError(msg)
    if state_idx > n_cis_dim:
        msg = f"state_index ({state_idx}) exceeds CIS dimension ({n_cis_dim})"
        raise ValueError(msg)

    eps_frz = eps_mo[:n_frz]
    eps_occ = eps_mo[:n_occ]
    eps_act = eps_mo[n_frz:n_occ]
    eps_vir = eps_mo[n_occ:n_mo]
    if float(np.min(eps_vir)) - float(np.max(eps_occ)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "RI-CIS gradient requires strictly positive virtual-occupied energy gaps"
        raise ValueError(msg)
    if n_frz > 0:
        min_fa_gap = float(np.min(np.abs(eps_act[None, :] - eps_frz[:, None])))
        if min_fa_gap < _FROZEN_ACTIVE_GAP_TOL:
            msg = (
                "frozen and active occupied orbitals are nearly degenerate "
                f"(min |eps_act - eps_frz| = {min_fa_gap:.3e} Ha)"
            )
            raise ValueError(msg)
    if rhf_result is not None:
        h_core = ints_work.kinetic + ints_work.nuclear
        validate_supplied_scf(
            rhf,
            lambda density: h_core + _ri_jk_response(b_scf, density, backend="cpu"),
            "rhf_result",
            is_fp32=rhf.backend_used == "mlx_fp32",
        )

    ref_amps_3d: np.ndarray | None = None
    ref_root0 = state_idx - 1
    warned_ref_orbitals = True
    if reference_amplitudes is not None:
        validate_reference_result(reference_amplitudes, "reference_amplitudes")
        if reference_orbital_frame is not None:
            ref_n_occ_act = int(reference_orbital_frame[1].shape[1])
            ref_n_virt = int(reference_orbital_frame[2].shape[1])
        else:
            warned_ref_orbitals = _warn_if_reference_orbitals_are_unknown(
                reference_amplitudes, rhf_result, "reference_rhf"
            )
            ref_n_occ_act = n_occ_act
            ref_n_virt = n_virt
        ref_amps_3d, ref_root0 = _prepare_reference_amplitudes(
            reference_amplitudes,
            state_idx=state_idx,
            n_occ_act=ref_n_occ_act,
            n_virt=ref_n_virt,
            spin_state=spin_norm,
        )

    c_occ = np.ascontiguousarray(c_mo[:, :n_occ], dtype=np.float64)
    c_act = np.ascontiguousarray(c_mo[:, n_frz:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(c_mo[:, n_occ:n_mo], dtype=np.float64)
    has_fp32_inputs = ints_work.eri_precision == "fp32" or rhf.backend_used == "mlx_fp32"

    def _is_rhf_too_loose() -> bool:
        # A label cannot tell that orbitals came from FP32 integrals, but their residual can.
        if rhf_result is None:
            return False
        fock = (
            ints_work.kinetic
            + ints_work.nuclear
            + _ri_jk_response(b_scf, rhf.density_matrix, backend="cpu")
        )
        residual = c_mo.T @ fock @ c_mo - np.diag(eps_mo)
        return float(np.max(np.abs(residual))) > _CLOSEROOT_FOCK_RESIDUAL_TOL

    def _require_accurate_integrals() -> None:
        # Rounding stays in integrals after a cast to float64, and an RHF result that was solved
        # on them agrees with them. Only integrals built here can show it.
        if integrals is None or has_fp32_inputs:
            return
        raw = eri_3c_scf_raw if actual_eri_precision == "fp64" else None
        if raw is None:
            raw = compute_eri_3c_for_grad(
                orb_basis,
                scf_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                precision="fp64",
                backend="cpu",
            )
            if scf_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    raw, orb_basis, scf_aux, schwarz_tol=scf_schwarz_tol, in_place=True
                )
        exact = compute_kinetic_matrix(orb_basis) + compute_nuclear_matrix(
            system.atomic_numbers, system.positions_bohr, orb_basis
        )
        if pc_field is not None and pc_field.n_charges > 0:
            exact = exact + compute_point_charge_attraction(pc_field, orb_basis, backend="cpu")
        # Contract the raw integrals directly. A second full RI tensor is not needed.
        n_ao = orb_basis.n_ao
        _admission.admit(additional_bytes=int(3 * 8 * raw.shape[0] * n_ao * n_occ))
        raw_flat = raw.reshape(raw.shape[0], n_ao * n_ao)
        density = 2.0 * (c_occ @ c_occ.T)
        fitted = factor_scf.apply_inv_sqrt((raw_flat @ density.ravel())[:, None])
        exact = exact + (factor_scf.apply_inv_sqrt_t(fitted).ravel() @ raw_flat).reshape(n_ao, n_ao)
        half = factor_scf.apply_inv_sqrt((raw @ c_occ).reshape(raw.shape[0], n_ao * n_occ))
        half = half.reshape(-1, n_ao, n_occ).transpose(1, 0, 2).reshape(n_ao, -1)
        exact = exact - half @ half.T
        supplied = (
            ints_work.kinetic
            + ints_work.nuclear
            + _ri_jk_response(b_scf, density, backend="cpu")
        )
        error = float(np.max(np.abs(c_mo.T @ (supplied - exact) @ c_mo)))
        if not error <= _CLOSEROOT_FOCK_RESIDUAL_TOL:
            msg = (
                "RI-CIS roots within 1e-3 Ha need accurate float64 integrals, but the supplied "
                f"integrals change the Fock matrix by {error:.1e} Ha (limit "
                f"{_CLOSEROOT_FOCK_RESIDUAL_TOL:.0e} Ha). Build them with eri_precision='fp64' "
                "and solve the RHF and CIS results on them again, or omit all three"
            )
            raise ValueError(msg)

    def _float64_rerun(
        n_requested: int, *, supplied_root: np.ndarray | None = None
    ) -> _NeedsFloat64Rerun:
        new_rhf = rhf_result
        if not has_fp32_inputs and _is_rhf_too_loose():
            new_rhf = _resolve_rhf_in_float64(rhf, ints_work)
        return _NeedsFloat64Rerun(
            n_requested,
            (orb_basis, c_act, c_vir),
            has_fp32_inputs=has_fp32_inputs,
            rhf=new_rhf,
            supplied_root=supplied_root,
        )

    def _refine_roots(n_requested: int) -> CISResult:
        """Solve on the CPU in float64, or ask for a rerun if the inputs are not accurate."""

        if has_fp32_inputs or _is_rhf_too_loose():
            raise _float64_rerun(n_requested)
        return _solve_roots(n_requested, solve_backend="cpu")

    # Solve or validate CIS state, ensuring at least one upper neighbor root
    # when available so excited-state degeneracies fail closed cleanly.
    def _solve_roots(
        n_requested: int,
        *,
        solve_backend: Literal["cpu", "metal"] = resolved_backend,
    ) -> CISResult:
        solved = run_ri_cis(
            rhf,
            ints_work,
            n_roots=n_requested,
            spin_state=spin_norm,
            n_frozen=n_frz,
            basis=orb_basis,
            tol=max(cis_tol_val, 1e-6) if solve_backend == "metal" else cis_tol_val,
            max_iter=cis_max_it,
            backend=solve_backend,
            allow_unstable_reference=allow_unstable,
        )
        if not solved.converged:
            msg = (
                f"RI-CIS failed to converge in {solved.iterations} iterations "
                f"for {n_requested} root(s)"
            )
            raise ValueError(msg)
        return solved

    if cis_result is None:
        n_min_check = min(n_cis_dim, state_idx + 1)
        ref_floor = (ref_amps_3d.shape[0] + 1) if ref_amps_3d is not None else 0
        n_solve = (
            min(n_cis_dim, max(state_idx + 2, ref_floor, 4))
            if n_roots_val is None
            else min(n_cis_dim, max(n_roots_val, n_min_check))
        )
        if _force_cpu_cis:
            n_solve = min(n_cis_dim, max(n_solve, _min_cis_roots))
            cis = _solve_roots(n_solve, solve_backend="cpu")
        else:
            cis = _solve_roots(n_solve)
    else:
        if not isinstance(cis_result, CISResult):
            msg = f"cis_result must be a CISResult or None, got {type(cis_result).__name__}"
            raise ValueError(msg)
        if not cis_result.converged:
            msg = "RI-CIS analytical gradient requires a converged CISResult"
            raise ValueError(msg)
        if abs(float(cis_result.ground_energy) - float(rhf.total_energy)) > 1e-10:
            msg = (
                "cis_result.ground_energy does not match rhf.total_energy "
                f"({cis_result.ground_energy:.12f} vs {rhf.total_energy:.12f})"
            )
            raise ValueError(msg)
        if cis_result.spin_state != spin_norm:
            msg = f"cis_result.spin_state ({cis_result.spin_state!r}) != {spin_norm!r}"
            raise ValueError(msg)
        if cis_result.n_frozen != n_frz:
            msg = f"cis_result.n_frozen ({cis_result.n_frozen}) != n_frozen ({n_frz})"
            raise ValueError(msg)
        if cis_result.n_occ_active != n_occ_act or cis_result.n_virt != n_virt:
            msg = "cis_result orbital dimensions do not match rhf"
            raise ValueError(msg)
        n_min_check = (
            min(n_cis_dim, 2) if ref_amps_3d is not None else min(n_cis_dim, state_idx + 1)
        )
        if cis_result.excitation_energies.shape[0] < n_min_check:
            msg = (
                f"cis_result has only {cis_result.excitation_energies.shape[0]} root(s), "
                f"need at least {n_min_check} to verify non-degeneracy for "
                f"state_index={state_idx}"
            )
            raise ValueError(msg)
        if not allow_unstable:
            require_stable_reference(cis_result.excitation_energies, "RI-CIS gradient", "RHF")
        cis = cis_result

    tracking_res: StateTrackingResult | None = None
    ref_amps_match: np.ndarray | None = None
    phase_sign = 1.0
    refined_on_cpu = _force_cpu_cis
    probe_energies: np.ndarray | None = None

    def _match_target(
        cis_cur: CISResult,
    ) -> tuple[StateTrackingResult, int, float]:
        assert ref_amps_match is not None
        tr = match_excited_states(
            ref_amps_match,
            cis_cur,
            min_overlap=track_min_ovlp,
        )
        matched_root0, matched_sign = resolve_tracked_root(
            ref_root0,
            tr,
            min_overlap=track_min_ovlp,
            allow_ambiguous=allow_ambig_match,
        )
        return tr, matched_root0, matched_sign

    if ref_amps_3d is not None:
        if reference_orbital_frame is not None:
            ref_basis, ref_c_act, ref_c_vir = reference_orbital_frame
            s_ao_cross = compute_cross_ao_overlap(ref_basis, orb_basis)
            ref_amps_match = project_cis_amplitudes_across_geometries(
                ref_amps_3d,
                c_occ_ref=ref_c_act,
                c_vir_ref=ref_c_vir,
                c_occ_target=c_act,
                c_vir_target=c_vir,
                ao_overlap_ref_target=s_ao_cross,
            )
        else:
            ref_amps_match = ref_amps_3d
        tracking_res = match_excited_states(
            ref_amps_match,
            cis,
            min_overlap=track_min_ovlp,
        )
        if reference_orbital_frame is None and not warned_ref_orbitals:
            is_fp32_match = (
                has_fp32_inputs
                or cis.backend_used != "cpu"
                or cis.eri_precision == "fp32"
                or getattr(reference_amplitudes, "backend_used", None) not in (None, "cpu")
                or getattr(reference_amplitudes, "eri_precision", None) == "fp32"
            )
            if _reference_disagrees_with_solved_roots(
                reference_amplitudes,
                tracking_res,
                ref_root0,
                cis.excitation_energies,
                is_fp32=is_fp32_match,
            ):
                _warn_reference_orbitals("reference_rhf", stacklevel=5)
                warned_ref_orbitals = True
        try:
            root0, phase_sign = resolve_tracked_root(
                ref_root0,
                tracking_res,
                min_overlap=track_min_ovlp,
                allow_ambiguous=allow_ambig_match,
            )
        except StateTrackingError as exc:
            if (
                cis_result is None
                and not refined_on_cpu
                and (cis.backend_used == "metal" or has_fp32_inputs)
            ):
                cand = int(tracking_res.reference_to_target[ref_root0])
                n_needed_cand = min(n_cis_dim, cand + 2) if cand >= 0 else 0
                should_refine = (
                    _min_adjacent_gap(cis.excitation_energies)
                    <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA
                )
                if not should_refine and cis.excitation_energies.shape[0] < n_needed_cand:
                    try:
                        cis_probe = _solve_roots(n_needed_cand)
                    except Exception:
                        raise exc from None
                    should_refine = (
                        _min_adjacent_gap(cis_probe.excitation_energies)
                        <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA
                    )
                if should_refine:
                    _require_accurate_integrals()
                    n_refine = max(
                        cis.excitation_energies.shape[0],
                        min(n_cis_dim, state_idx + 1),
                        n_needed_cand,
                    )
                    cis = _refine_roots(n_refine)
                    refined_on_cpu = True
                    tracking_res, root0, phase_sign = _match_target(cis)
                else:
                    raise
            else:
                raise
        selected_state_idx = root0 + 1
    else:
        root0 = state_idx - 1
        selected_state_idx = state_idx

    # Refine fresh solves in float64 when the target root sits within
    # _FP32_CLOSEROOT_REFINEMENT_GAP_HA of another root, so FP32 noise in the
    # operator, integrals or orbitals cannot mix the close pair by r / gap.
    if (
        cis_result is None
        and not refined_on_cpu
        and (
            cis.backend_used == "metal"
            or has_fp32_inputs
            or rhf_result is not None
            or integrals is not None
        )
    ):
        n_needed = min(n_cis_dim, root0 + 2)
        min_gap = _min_root_gap(cis.excitation_energies, root0)
        if (
            min_gap > _FP32_CLOSEROOT_REFINEMENT_GAP_HA
            and cis.excitation_energies.shape[0] < n_needed
        ):
            cis_probe = _solve_roots(n_needed)
            probe_energies = cis_probe.excitation_energies
            min_gap = min(
                min_gap,
                _min_root_gap(
                    probe_energies,
                    root0,
                    omega_ref=float(cis.excitation_energies[root0]),
                ),
            )
        if min_gap <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA:
            _require_accurate_integrals()
            if cis.backend_used == "metal" or has_fp32_inputs or _is_rhf_too_loose():
                n_refine = max(cis.excitation_energies.shape[0], n_needed)
                cis = _refine_roots(n_refine)
                refined_on_cpu = True
                probe_energies = None
                if ref_amps_match is not None:
                    tracking_res, root0, phase_sign = _match_target(cis)
                    selected_state_idx = root0 + 1

    omega = float(cis.excitation_energies[root0])

    def _solve_check_energies(n_req: int) -> np.ndarray:
        if probe_energies is not None and probe_energies.shape[0] >= n_req:
            return probe_energies
        check_backend: Literal["cpu", "metal"] = "cpu" if refined_on_cpu else resolved_backend
        return _solve_roots(n_req, solve_backend=check_backend).excitation_energies

    if cis_result is not None and ref_amps_match is None:
        _require_energy_order(cis.excitation_energies, "cis_result")
    validate_nondegenerate_root(
        *_sort_roots(cis.excitation_energies, root0),
        n_cis_dim,
        "RI-CIS",
        "cis_result",
        tol=_EXCITED_STATE_DEGENERACY_TOL,
        solve_energies=_solve_check_energies if cis_result is None else None,
    )

    delta_s = 1.0 if spin_norm == "singlet" else 0.0

    def _validate_supplied_cis_roots(response_exec: RICPUResponseExecutor) -> None:
        eps_diff = eps_vir[None, :] - eps_act[:, None]

        def _apply_cis(x_mat: np.ndarray) -> np.ndarray:
            response = _build_cis_r_response_ao(
                b_scf,
                c_act @ x_mat @ c_vir.T,
                delta_s=delta_s,
                cpu_ri_exec=response_exec,
            )
            return eps_diff * x_mat + c_act.T @ response @ c_vir

        is_fp32_result = cis.backend_used != "cpu" or cis.eri_precision == "fp32"
        validate_supplied_root(
            cis.amplitudes,
            cis.excitation_energies,
            root0,
            _apply_cis,
            eps_diff,
            "cis_result",
            is_fp32=is_fp32_result,
        )

        # The FP32 limits above are too wide next to a close root. There the result has to
        # meet the float64 limits on accurate inputs, or the roots are solved again.
        def _meets_float64_limits() -> bool:
            try:
                validate_supplied_root(
                    cis.amplitudes,
                    cis.excitation_energies,
                    root0,
                    _apply_cis,
                    eps_diff,
                    "cis_result",
                    is_fp32=False,
                )
            except ValueError:
                return False
            return True

        if _min_root_gap(cis.excitation_energies, root0) <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA:
            response_exec.release_scratch()  # The check may build all integrals again.
            _require_accurate_integrals()
            if has_fp32_inputs or _is_rhf_too_loose() or not _meets_float64_limits():
                raise _float64_rerun(
                    max(cis.excitation_energies.shape[0], min(n_cis_dim, root0 + 2)),
                    supplied_root=phase_sign * cis.amplitudes[root0],
                )
        _require_supplied_neighbors(
            cis.amplitudes,
            cis.excitation_energies,
            root0,
            _apply_cis,
            eps_diff,
            "cis_result",
            energy_tol=_SUPPLIED_ROOT_ENERGY_TOL[is_fp32_result],
        )

    if _supplied_root is not None:
        root_in_frame = project_cis_amplitudes_across_geometries(
            _supplied_root[2],
            c_occ_ref=_supplied_root[0],
            c_vir_ref=_supplied_root[1],
            c_occ_target=c_act,
            c_vir_target=c_vir,
            ao_overlap_ref_target=overlap_exact,
        )
        overlap = float(np.sum(root_in_frame * cis.amplitudes[root0]))
        if abs(overlap) < _MATCHED_ROOT_MIN_OVERLAP:
            msg = (
                f"the selected root of cis_result is not root {root0 + 1} of the float64 solution "
                f"(overlap {abs(overlap):.3f}). Another root lies within 1e-3 Ha, so a root is "
                "missing or their order changed. Omit cis_result, or solve it on the CPU with "
                "float64 integrals"
            )
            raise ValueError(msg)
        if ref_amps_match is None and overlap < 0.0:
            phase_sign = -1.0

    # The response is built here, so that its workspace is free before the gradient tensors exist.
    with _open_cis_response_executor(b_scf) as response_exec:
        if cis_result is not None:
            _validate_supplied_cis_roots(response_exec)
        x_amp = np.ascontiguousarray(phase_sign * cis.amplitudes[root0], dtype=np.float64)
        r_ao = np.ascontiguousarray(c_act @ x_amp @ c_vir.T, dtype=np.float64)
        h_r = _build_cis_r_response_ao(b_scf, r_ao, delta_s=delta_s, cpu_ri_exec=response_exec)

    # Transition dipole and oscillator strength for the target state.
    # Computed here because dipoles in a supplied result are not otherwise verified.
    if spin_norm == "triplet":
        tdip = np.zeros(3, dtype=np.float64)
    else:
        dip_ao = compute_dipole_integrals(orb_basis)
        tdip = math.sqrt(2.0) * (dip_ao.reshape(3, -1) @ r_ao.ravel())
    osc = (2.0 / 3.0) * omega * float(np.dot(tdip, tdip))

    # 1. Ground-state RI-RHF gradient component.
    d_hf = 2.0 * (c_occ @ c_occ.T)
    d_hf = 0.5 * d_hf + 0.5 * d_hf.T
    w_hf = 2.0 * ((c_occ * eps_occ[None, :]) @ c_occ.T)
    w_hf = 0.5 * w_hf + 0.5 * w_hf.T
    if dropped_ao is not None:
        w_hf = w_hf + dropped_ao.rhf_delta_w(fock_ao, d_hf)
        w_hf = 0.5 * w_hf + 0.5 * w_hf.T

    n_ao = orb_basis.n_ao
    _admission.admit(additional_bytes=_scf_density_bytes(n_ao, factor_scf, n_occ))
    gamma_3c_rhf, gamma_2c_rhf = _build_rhf_2e_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_hf,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )
    g_nuc = nuclear_repulsion_gradient(system)
    g_1e_rhf = contract_1e_gradients(system, orb_basis, d_hf, w_hf)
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

    mm_grad_rhf: np.ndarray | None = None
    if pc_field is not None:
        g_nuc_mm_qm, g_nuc_mm_mm = nuclear_mm_repulsion_gradients(system, pc_field)
        g_el_mm_qm_rhf, g_el_mm_mm_rhf = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            d_hf,
            backend=backend_req,
        )
        rhf_grad = rhf_grad + g_nuc_mm_qm + g_el_mm_qm_rhf
        mm_grad_rhf = g_nuc_mm_mm + g_el_mm_mm_rhf

    # 2. Excited-state CIS densities, Z-vector Lagrangian, and energy-weighted density.
    r_sym = np.ascontiguousarray(0.5 * (r_ao + r_ao.T), dtype=np.float64)

    x_ao_act = 2.0 * (h_r @ c_vir @ x_amp.T)
    y_ao_vir = 2.0 * (h_r.T @ c_act @ x_amp)

    p_mo = np.zeros((n_mo, n_mo), dtype=np.float64)
    p_oo_act = -(x_amp @ x_amp.T)
    p_vv = x_amp.T @ x_amp
    p_mo[n_frz:n_occ, n_frz:n_occ] = 0.5 * (p_oo_act + p_oo_act.T)
    p_mo[n_occ:n_mo, n_occ:n_mo] = 0.5 * (p_vv + p_vv.T)
    if n_frz > 0:
        c_frz = c_mo[:, :n_frz]
        x_frz_act = c_frz.T @ x_ao_act
        p_frz_act = x_frz_act / (2.0 * (eps_act[None, :] - eps_frz[:, None]))
        p_mo[:n_frz, n_frz:n_occ] = p_frz_act
        p_mo[n_frz:n_occ, :n_frz] = p_frz_act.T

    p_unrel_ao = c_mo @ p_mo @ c_mo.T
    p_unrel_ao = 0.5 * p_unrel_ao + 0.5 * p_unrel_ao.T

    with ExitStack() as cphf_stack:
        cphf_op = (
            cphf_stack.enter_context(ClosedShellCPHFMetalOperator(b_scf))
            if resolved_backend == "metal"
            else None
        )
        g_p_unrel = _ri_jk_response(
            b_scf,
            p_unrel_ao,
            backend=resolved_backend,
            metal_op=cphf_op,
        )
        lag_vo = 4.0 * (c_vir.T @ g_p_unrel @ c_occ) - (c_occ.T @ y_ao_vir).T
        lag_vo[:, n_frz:n_occ] += c_vir.T @ x_ao_act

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

        p_mo[n_occ:n_mo, :n_occ] = 0.5 * z_vo
        p_mo[:n_occ, n_occ:n_mo] = 0.5 * z_vo.T
        p_rel_ao = c_mo @ p_mo @ c_mo.T
        p_rel_ao = 0.5 * p_rel_ao + 0.5 * p_rel_ao.T

        # Build exact CIS energy-weighted density W_CIS = 0.5 * C A_tot C^T (+ dropped-AO term).
        g_p_rel = _ri_jk_response(
            b_scf,
            p_rel_ao,
            backend=resolved_backend,
            metal_op=cphf_op,
        )
    a_tot = 2.0 * (eps_mo[:, None] * p_mo)
    a_tot[:, :n_occ] += 4.0 * (c_mo.T @ g_p_rel @ c_occ)
    a_tot[:, n_frz:n_occ] += c_mo.T @ x_ao_act
    a_tot[:, n_occ:n_mo] += c_mo.T @ y_ao_vir
    w_cis_mo = 0.25 * (a_tot + a_tot.T)
    w_cis_ao = c_mo @ w_cis_mo @ c_mo.T
    if dropped_ao is not None:
        w_cis_ao = w_cis_ao + dropped_ao.mp2_delta_w(
            fock_ao,
            p_rel_ao,
            g_p_rel,
            d_hf,
            x_ao_act,
            c_act,
            y_ao_vir,
            c_vir,
        )
    w_cis_ao = 0.5 * w_cis_ao + 0.5 * w_cis_ao.T

    # 3. Separable (P_rel * D_hf) and non-separable (R * R) 2e auxiliary densities.
    _admission.admit(
        additional_bytes=_cis_density_bytes(n_ao, factor_scf, n_occ, n_occ_act, n_virt)
    )
    gamma_3c_cis, gamma_2c_cis = _build_mp2_separable_scf_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_hf,
        p_rel_ao,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )
    _build_cis_r_2e_densities(
        b_scf,
        factor_scf,
        c_act,
        c_vir,
        x_amp,
        r_sym,
        delta_s=delta_s,
        eri_3c_scf_raw=eri_3c_scf_raw,
        gamma_3c_out=gamma_3c_cis,
        gamma_2c_out=gamma_2c_cis,
    )

    g_1e_cis = contract_1e_gradients(system, orb_basis, p_rel_ao, w_cis_ao)
    g_2e_cis = _contract_eri_3c_gradient_with_schwarz(
        orb_basis,
        scf_aux,
        gamma_3c_cis,
        pair_screen_tol=screen_tol,
        schwarz_tol=scf_schwarz_tol,
        apply_schwarz=scf_schwarz_active,
        n_atoms=system.n_atoms,
        backend=resolved_backend,
        in_place=True,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c_cis, n_atoms=system.n_atoms)
    cis_grad = g_1e_cis + g_2e_cis

    mm_grad_tot: np.ndarray | None = None
    mm_forces_tot: np.ndarray | None = None
    if pc_field is not None:
        assert mm_grad_rhf is not None
        g_qm_mm_cis, mm_grad_cis = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            p_rel_ao,
            backend=backend_req,
        )
        cis_grad = cis_grad + g_qm_mm_cis
        mm_grad_tot = mm_grad_rhf + mm_grad_cis
        mm_forces_tot = -mm_grad_tot

    total_grad = rhf_grad + cis_grad
    omega_ev = omega * _HARTREE_TO_EV
    wl_nm = _HC_EV_NM / omega_ev if omega_ev > 0.0 else math.inf
    e_rhf = float(rhf.total_energy)

    res = RICISGradientResult(
        gradient=total_grad,
        forces=-total_grad,
        rhf_gradient=rhf_grad,
        cis_excitation_gradient=cis_grad,
        mm_gradient=mm_grad_tot,
        mm_forces=mm_forces_tot,
        total_energy=e_rhf + omega,
        rhf_energy=e_rhf,
        excitation_energy=omega,
        excitation_energy_ev=omega_ev,
        wavelength_nm=wl_nm,
        transition_dipole=tdip,
        oscillator_strength=osc,
        state_index=selected_state_idx,
        spin_state=spin_norm,
        n_frozen=n_frz,
        cphf_converged=cphf_converged,
        cphf_iterations=cphf_iters,
        cphf_residual=cphf_res,
        state_amplitudes=x_amp,
        tracking_result=tracking_res,
    )
    return (
        res,
        np.ascontiguousarray(cis.amplitudes, dtype=np.float64),
        rhf,
        orb_basis,
        c_act,
        c_vir,
        ref_amps_match,
    )


def run_ri_cis_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    state_index: int = 1,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_roots: int | None = None,
    n_frozen: int = 0,
    aux_basis: str | BasisSet | None = None,
    point_charges: Any | None = None,
    rhf_result: RHFResult | None = None,
    cis_result: CISResult | None = None,
    integrals: RIIntegrals | None = None,
    rhf_config: RHFConfig | None = None,
    grad_config: RIMP2GradientConfig | None = None,
    cis_tol: float = 1e-10,
    cis_max_iter: int = 200,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: GradBackend = "auto",
    reference_amplitudes: np.ndarray | CISResult | None = None,
    reference_rhf: RHFResult | None = None,
    reference_system: MolecularSystem | None = None,
    track_min_overlap: float = 0.5,
    allow_ambiguous_state_match: bool = False,
    allow_unstable_reference: bool = False,
) -> RICISGradientResult:
    """Compute the analytical nuclear gradient for closed-shell RI-CIS.

    Evaluates Maurice-Head-Gordon (1996) RI-CIS nuclear gradients for any
    singlet or triplet excited state ``state_index`` (1-indexed, for example
    ``1`` for S1 or T1), including optional electrostatic QM/MM embedding with
    both QM nuclear gradients and MM point-charge gradients. When
    ``reference_amplitudes`` is supplied, selects the physical target root via
    one-to-one overlap matching (`match_excited_states` and
    `resolve_tracked_root`) rather than positional indexing.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        state_index: One-based index of the excited state to differentiate
            (``1`` selects S1 or T1). Defaults to ``1``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        n_roots: Optional number of CIS roots solved during Davidson diagonalization.
            Defaults to ``max(state_index + 2, 4)`` clamped to the CIS space.
        n_frozen: Number of lowest occupied orbitals to freeze. Defaults to ``0``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`.
        point_charges: Optional duck-typed MM point-charge field exposing
            ``.coords_bohr``, ``.charges``, and optional ``.include_nuc_mm``.
        rhf_result: Optional converged `RHFResult` matching ``system``,
            ``basis``, ``aux_basis``, and ``point_charges``. Its orbitals and
            orbital energies must satisfy the Fock matrix rebuilt from them.
        cis_result: Optional converged `CISResult` matching ``spin_state`` and
            ``n_frozen``, with orthonormal amplitudes, every root below the
            selected one, and the next root above it unless none exists. A
            root that mixes with a neighbor or is otherwise inaccurate is
            rejected. Loosely solved supplied CPU results (with ``tol`` of
            ``1e-5`` or looser) can be rejected by the residual consistency
            check, and solving with a tighter ``tol`` resolves it. A missing
            lower root, or one between the selected and the next supplied root, is
            rejected when one trial vector reveals it, which does not catch every
            case. If another root lies within ``1e-3`` Hartree and the result is
            only accurate to FP32, the roots are solved again in float64 and the
            selected one must be found again. Without
            ``reference_amplitudes`` the energies must not decrease, because
            ``state_index`` counts the states by energy. With them the roots may come
            in any order.
        integrals: Optional `RIIntegrals` matching the requested bases and
            embedding. If another root lies within ``1e-3`` Hartree of the target,
            the Fock matrix that they give is compared with one from integrals
            rebuilt in float64, and a difference above ``1e-7`` Hartree raises
            ``ValueError``.
        rhf_config: Optional `RHFConfig` used when ``rhf_result`` is omitted.
        grad_config: Optional `RIMP2GradientConfig` controlling the CPHF
            Z-vector tolerance, iteration limit, execution backend, and
            three-center ERI options.
        cis_tol: Davidson convergence tolerance when solving CIS internally.
            Defaults to ``1e-10``.
        cis_max_iter: Maximum Davidson iterations when solving CIS internally.
            Defaults to ``200``.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue cutoff for two-center RI metric factorization.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives.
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
            ``"metal"``. Defaults to ``"auto"``. When the target has another root
            within ``1e-3`` Hartree and the CIS solve, integrals, or reference
            orbitals are only accurate to FP32, all of them are refined on the
            CPU in float64. This also covers a CPU solve on FP32 integrals.
            Integrals, solvers, or options that the caller explicitly set to
            FP32 raise ``ValueError`` instead.
        reference_amplitudes: Optional reference CIS amplitudes (3D array
            ``(n_ref, n_occ_active, n_virt)``, single-state 2D array
            ``(n_occ_active, n_virt)``, flattened 2D array, or `CISResult`)
            enabling one-to-one overlap-based state tracking. Without
            ``reference_rhf`` they are read in the orbitals of this gradient,
            which is only correct for amplitudes of ``rhf_result``. A
            `RuntimeWarning` is emitted when no ``rhf_result`` is supplied or
            when a reference result comes from another SCF or disagrees with
            the orbitals of ``rhf_result``. Bare arrays passed next to
            ``rhf_result`` are trusted. Defaults to ``None``.
        reference_rhf: Optional converged `RHFResult` that ``reference_amplitudes``
            were solved on. The amplitudes are then transformed to the orbitals of
            this gradient, so other orbital signs, another order or another
            geometry cannot select a wrong state unnoticed. Defaults to ``None``.
        reference_system: Optional geometry of ``reference_rhf`` in Bohr with the
            atoms, charge and spin of ``system``. Defaults to ``system``.
        track_min_overlap: Minimum required overlap in ``[0.0, 1.0]`` when
            ``reference_amplitudes`` is supplied. Defaults to ``0.5``.
        allow_ambiguous_state_match: If ``False``, fail closed with
            `StateTrackingError` when the tracked root is flagged ambiguous.
            Defaults to ``False``.
        allow_unstable_reference: If ``False``, raise `ValueError` when a CIS
            root lies at or below the RHF reference, within ``1e-6`` Hartree.
            Defaults to ``False``.

    Returns:
        Frozen `RICISGradientResult` with total excited-state gradient, forces,
        RHF and CIS gradient decomposition, optional MM point-charge gradient,
        energies, transition dipole, oscillator strength, phase-aligned state
        amplitudes, optional tracking diagnostics, and CPHF diagnostics.

    Raises:
        ValueError: If inputs are invalid, ``system`` is open-shell,
            ``state_index`` exceeds the CIS space, direct ERI or backend
            options conflict with ``grad_config``, SCF or CIS fails to
            converge, precomputed results are inconsistent, the target
            excited state is degenerate with an adjacent root (within ``1e-6``
            Hartree), or a CIS root is not above the RHF reference and
            ``allow_unstable_reference`` is ``False``.
        StateTrackingError: If ``reference_amplitudes`` is supplied and state
            tracking fails overlap or ambiguity checks.
        RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
            requested without an available Apple Silicon Metal GPU.
    """

    reference_orbital_frame = _supplied_reference_frame(
        reference_rhf,
        "reference_rhf",
        RHFResult,
        reference_amplitudes,
        reference_system=reference_system,
        system=system,
        basis=basis,
        spherical=spherical,
        n_frozen=n_frozen,
    )
    res, *_ = _run_ri_cis_gradient_core(
        system,
        basis,
        state_index=state_index,
        spin_state=spin_state,
        n_roots=n_roots,
        n_frozen=n_frozen,
        aux_basis=aux_basis,
        point_charges=point_charges,
        rhf_result=rhf_result,
        cis_result=cis_result,
        integrals=integrals,
        rhf_config=rhf_config,
        grad_config=grad_config,
        cis_tol=cis_tol,
        cis_max_iter=cis_max_iter,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        backend=backend,
        reference_amplitudes=reference_amplitudes,
        reference_orbital_frame=reference_orbital_frame,
        track_min_overlap=track_min_overlap,
        allow_ambiguous_state_match=allow_ambiguous_state_match,
        allow_unstable_reference=allow_unstable_reference,
    )
    return res


ri_cis_gradient = run_ri_cis_gradient


class CISForceTerm:
    """`ForceTerm` adapter exposing closed-shell RI-CIS excited-state energies and forces.

    Wraps `run_ri_cis_gradient` for MLX geometry optimizers such as
    `minimize_energy`, enabling direct S1 or T1 excited-state geometry
    optimization, vertical emission wavelengths, and Stokes shift calculations
    in gas phase or in an external MM point-charge environment, with optional
    one-to-one overlap-based excited-state tracking across steps.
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
        state_index: int = 1,
        spin_state: Literal["singlet", "triplet"] = "singlet",
        n_roots: int | None = None,
        n_frozen: int = 0,
        aux_basis: str | None = None,
        point_charges: Any | None = None,
        charge: int = 0,
        spin: int = 0,
        spherical: bool | None = None,
        unit: Literal["angstrom", "bohr"] = "angstrom",
        energy_unit: Literal["kJ/mol", "hartree", "eV"] = "kJ/mol",
        rhf_config: RHFConfig | None = None,
        grad_config: RIMP2GradientConfig | None = None,
        cis_tol: float = 1e-10,
        cis_max_iter: int = 200,
        lindep: float = 1e-12,
        pair_screen_tol: float = 1e-15,
        schwarz_tol: float | None = None,
        eri_precision: EriPrecision | None = None,
        eri_backend: EriBackend | None = None,
        backend: GradBackend = "auto",
        track_state: bool = False,
        initial_reference_amplitudes: np.ndarray | CISResult | None = None,
        initial_reference_rhf: RHFResult | None = None,
        initial_reference_positions: Any | None = None,
        require_reference_on_track: bool = False,
        track_min_overlap: float = 0.5,
        allow_ambiguous_state_match: bool = False,
        allow_unstable_reference: bool = False,
        name: str = "cis",
    ) -> None:
        """Configure a closed-shell RI-CIS excited-state `ForceTerm`.

        Args:
            symbols_or_numbers: Sequence of element symbols or atomic numbers.
            basis: Bundled orbital basis name (for example ``"def2-svp"``).
            state_index: One-based target excited state (``1`` for S1 or T1).
                Defaults to ``1``.
            spin_state: Spin multiplicity channel, ``"singlet"`` or
                ``"triplet"``. Defaults to ``"singlet"``.
            n_roots: Optional number of CIS roots solved at each step.
            n_frozen: Number of frozen core occupied orbitals. Defaults to ``0``.
            aux_basis: Optional SCF auxiliary basis name.
            point_charges: Optional duck-typed MM point-charge field held fixed
                during QM geometry optimization.
            charge: Net molecular charge. Defaults to ``0``.
            spin: Spin excess ``N_alpha - N_beta`` (must be ``0``).
            spherical: Optional spherical/Cartesian override for the orbital
                basis.
            unit: Coordinate unit of input ``positions``, ``"angstrom"`` or
                ``"bohr"``. Defaults to ``"angstrom"``.
            energy_unit: Output energy unit, ``"kJ/mol"``, ``"hartree"``, or
                ``"eV"``. Defaults to ``"kJ/mol"``.
            rhf_config: Optional `RHFConfig` overriding tight gradient defaults.
            grad_config: Optional `RIMP2GradientConfig` for the CPHF solver.
            cis_tol: Davidson residual tolerance. Defaults to ``1e-10``.
            cis_max_iter: Maximum Davidson iterations. Defaults to ``200``.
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
                or ``"metal"``. Defaults to ``"auto"``. When close roots within
                ``1e-3`` Hartree are encountered on Metal, integrals, reference
                orbitals, and CIS roots are refined on the CPU in float64 (or
                require ``eri_precision="fp64"`` when explicit FP32 options are
                supplied).
            track_state: If ``True``, track the target excited state across
                steps using orbital-frame-transported one-to-one amplitude
                overlap matching. Defaults to ``False``.
            initial_reference_amplitudes: Optional initial reference CIS
                amplitudes (2D/3D array or `CISResult`) used when
                ``track_state`` is ``True``. Requires both
                ``initial_reference_rhf`` and ``initial_reference_positions``
                so amplitudes are transported across SCF orbital gauges and
                geometries. Defaults to ``None``.
            initial_reference_rhf: Optional converged `RHFResult` defining the
                MO basis of ``initial_reference_amplitudes``. Required when
                ``track_state`` is ``True`` and
                ``initial_reference_amplitudes`` is provided. Defaults to
                ``None``.
            initial_reference_positions: Optional nuclear coordinates of shape
                ``(n_atoms, 3)`` in ``unit`` corresponding to
                ``initial_reference_rhf``. Required when ``track_state`` is
                ``True`` and ``initial_reference_amplitudes`` is provided.
                Defaults to ``None``.
            require_reference_on_track: If ``True`` and ``track_state`` is
                ``True``, fail closed with `StateTrackingError` when
                ``initial_reference_amplitudes`` is omitted so restarts never
                silently fall back to positional indexing. Defaults to
                ``False``.
            track_min_overlap: Minimum required overlap in ``[0.0, 1.0]`` when
                ``track_state`` is ``True``. Defaults to ``0.5``.
            allow_ambiguous_state_match: If ``False``, fail closed with
                `StateTrackingError` on ambiguous state matches. Defaults to
                ``False``.
            allow_unstable_reference: If ``False``, raise `ValueError` when a CIS
                root lies at or below the RHF reference, within ``1e-6`` Hartree. A
                long trial step of an optimizer can reach such a geometry and end the
                run. ``minimize_energy(..., method="l-bfgs-two-loop")`` limits its
                steps. Defaults to ``False``.
            name: Force-term label for diagnostics. Defaults to ``"cis"``.

        Raises:
            ValueError: If any chemical, basis, state, spin, unit, reference
                orbital frame, or solver parameter is invalid, or if direct ERI
                or backend options conflict with ``grad_config``.
            StateTrackingError: If ``track_state=True`` and
                ``require_reference_on_track=True`` without
                ``initial_reference_amplitudes``, or if ``track_state=True``
                with ``initial_reference_amplitudes`` omits either
                ``initial_reference_rhf`` or ``initial_reference_positions``.
            RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without an available Apple Silicon Metal GPU.
        """

        if not isinstance(basis, str):
            msg = f"basis must be a bundled basis name string, got {type(basis).__name__}"
            raise ValueError(msg)
        if aux_basis is not None and not isinstance(aux_basis, str):
            msg = f"aux_basis must be a basis name string or None, got {type(aux_basis).__name__}"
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
        if grad_config is not None and not isinstance(grad_config, RIMP2GradientConfig):
            msg = (
                "grad_config must be an RIMP2GradientConfig or None, "
                f"got {type(grad_config).__name__}"
            )
            raise ValueError(msg)
        if not isinstance(name, str) or not name.strip():
            msg = f"name must be a nonempty string, got {name!r}"
            raise ValueError(msg)

        state_idx = _require_pos_int(state_index, "state_index")
        spin_norm = _require_spin_state(spin_state)
        n_frz = _require_nonneg_int(n_frozen, "n_frozen")
        track_state_val = _require_bool(track_state, "track_state")
        req_ref_val = _require_bool(require_reference_on_track, "require_reference_on_track")
        track_ovlp_val = _require_finite_real_scalar(track_min_overlap, "track_min_overlap")
        if track_ovlp_val < 0.0 or track_ovlp_val > 1.0:
            msg = f"track_min_overlap must lie in [0.0, 1.0], got {track_ovlp_val!r}"
            raise ValueError(msg)
        allow_ambig_val = _require_bool(
            allow_ambiguous_state_match, "allow_ambiguous_state_match"
        )
        allow_unstable_val = _require_bool(allow_unstable_reference, "allow_unstable_reference")

        init_ref_arr: np.ndarray | None = None
        if initial_reference_amplitudes is not None:
            if hasattr(initial_reference_amplitudes, "spin_state"):
                ref_spin = _require_spin_state(initial_reference_amplitudes.spin_state)
                if ref_spin != spin_norm:
                    msg = (
                        f"initial_reference_amplitudes.spin_state ({ref_spin!r}) "
                        f"does not match spin_state ({spin_norm!r})"
                    )
                    raise ValueError(msg)
            raw_ref = (
                initial_reference_amplitudes.amplitudes
                if hasattr(initial_reference_amplitudes, "amplitudes")
                else initial_reference_amplitudes
            )
            init_ref_arr = _as_real_f64_contiguous(
                raw_ref, "initial_reference_amplitudes", copy=True
            )
            if init_ref_arr.ndim not in (2, 3) or not np.all(np.isfinite(init_ref_arr)):
                msg = (
                    "initial_reference_amplitudes must be a finite 2D or 3D float64 "
                    f"array, got shape {init_ref_arr.shape}"
                )
                raise ValueError(msg)
            init_ref_arr.setflags(write=False)

        if track_state_val and req_ref_val and init_ref_arr is None:
            msg = (
                "CISForceTerm with track_state=True and require_reference_on_track=True "
                "requires initial_reference_amplitudes"
            )
            raise StateTrackingError(msg)

        if track_state_val and init_ref_arr is not None and (
            initial_reference_rhf is None or initial_reference_positions is None
        ):
            msg = (
                "CISForceTerm with track_state=True and initial_reference_amplitudes "
                "requires both initial_reference_rhf and initial_reference_positions "
                "for cross-step orbital-frame transport"
            )
            raise StateTrackingError(msg)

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

        if n_roots is not None:
            n_roots_val = _require_pos_int(n_roots, "n_roots")
            if n_roots_val < state_idx:
                msg = f"n_roots ({n_roots_val}) must be at least state_index ({state_idx})"
                raise ValueError(msg)
        else:
            n_roots_val = None
        cis_tol_val = _require_pos_float(cis_tol, "cis_tol")
        cis_max_it = _require_pos_int(cis_max_iter, "cis_max_iter")
        lindep_val = _validate_nonneg_real(lindep, "lindep")
        screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
        energy_unit_norm, energy_scale = _energy_scale_from_hartree(energy_unit)
        unit_norm = unit.strip().lower()
        unit_lit: Literal["angstrom", "bohr"] = "bohr" if unit_norm == "bohr" else "angstrom"
        pc_field = _coerce_point_charge_field(point_charges)

        if isinstance(symbols_or_numbers, (str, bytes)):
            msg = "symbols_or_numbers must be a sequence of element identifiers, not str or bytes"
            raise ValueError(msg)
        raw_items = list(symbols_or_numbers)
        if not raw_items:
            msg = "CISForceTerm requires at least one atom"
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
        if probe_sys.spin != 0 or probe_sys.n_electrons % 2 != 0:
            msg = (
                "CISForceTerm requires a closed-shell molecule (spin == 0, even electrons), "
                f"got spin={probe_sys.spin}, n_electrons={probe_sys.n_electrons}"
            )
            raise ValueError(msg)
        _resolve_bases_for_gradient(
            probe_sys,
            basis,
            aux_basis=aux_basis,
            aux_basis_mp2=None,
            spherical=spherical,
        )

        init_ref_frame: _ReferenceOrbitalFrame | None = None
        init_ref_rhf_val: RHFResult | None = None
        init_ref_pos_ro: np.ndarray | None = None
        if track_state_val and init_ref_arr is not None:
            assert initial_reference_rhf is not None and initial_reference_positions is not None
            raw_ref_pos = _validate_real_numeric_positions(
                initial_reference_positions, "initial_reference_positions"
            )
            ref_pos_np = np.ascontiguousarray(raw_ref_pos, dtype=np.float64)
            if ref_pos_np.shape != (probe_sys.n_atoms, 3) or not np.all(np.isfinite(ref_pos_np)):
                msg = (
                    "initial_reference_positions must be finite with shape "
                    f"{(probe_sys.n_atoms, 3)}, got {ref_pos_np.shape}"
                )
                raise ValueError(msg)
            ref_sys = MolecularSystem.from_positions(
                probe_sys.symbols,
                ref_pos_np,
                charge=probe_sys.charge,
                spin=probe_sys.spin,
                unit=unit_lit,
            )
            init_ref_frame = _reference_orbital_frame(
                initial_reference_rhf,
                "initial_reference_rhf",
                RHFResult,
                ref_sys,
                "initial_reference_positions",
                basis,
                spherical=spherical,
                n_frozen=n_frz,
            )
            validate_reference_result(
                initial_reference_amplitudes,
                "initial_reference_amplitudes",
                scf_energy=float(initial_reference_rhf.total_energy),
                scf_name="initial_reference_rhf",
            )
            _prepare_reference_amplitudes(
                init_ref_arr,
                state_idx=state_idx,
                n_occ_act=init_ref_frame[1].shape[1],
                n_virt=init_ref_frame[2].shape[1],
                spin_state=spin_norm,
            )
            init_ref_rhf_val = initial_reference_rhf
            init_ref_pos_ro = np.array(ref_pos_np, dtype=np.float64, copy=True)
            init_ref_pos_ro.setflags(write=False)

        self.name = name.strip()
        self.symbols = probe_sys.symbols
        self.atomic_numbers = probe_sys.atomic_numbers
        self.n_atoms = probe_sys.n_atoms
        self.basis = basis
        self.state_index = state_idx
        self.spin_state = spin_norm
        self.n_roots = n_roots_val
        self.n_frozen = n_frz
        self.aux_basis = aux_basis
        self.point_charges = pc_field
        self.charge = probe_sys.charge
        self.spin = probe_sys.spin
        self.spherical = spherical
        self.unit: Literal["angstrom", "bohr"] = unit_lit
        self.energy_unit = energy_unit_norm
        self.rhf_config = rhf_config
        self.grad_config = grad_config
        self.cis_tol = cis_tol_val
        self.cis_max_iter = cis_max_it
        self.lindep = lindep_val
        self.pair_screen_tol = screen_tol
        self.schwarz_tol = schwarz_val
        self.eri_precision: EriPrecision | None = eri_precision_req
        self.eri_backend: EriBackend | None = eri_backend_req
        self.backend: GradBackend = backend_req
        self.track_state = track_state_val
        self.require_reference_on_track = req_ref_val
        self.track_min_overlap = track_ovlp_val
        self.allow_ambiguous_state_match = allow_ambig_val
        self.allow_unstable_reference = allow_unstable_val
        self.reference_amplitudes: np.ndarray | None = init_ref_arr
        self.reference_rhf: RHFResult | None = init_ref_rhf_val
        self.reference_positions: np.ndarray | None = init_ref_pos_ro
        self._reference_orbital_frame: _ReferenceOrbitalFrame | None = init_ref_frame
        self._energy_scale = energy_scale
        self._force_scale = energy_scale * (1.0 if unit_norm == "bohr" else 1.0 / BOHR_TO_ANGSTROM)
        self.last_result: RICISGradientResult | None = None
        self.last_tracking: StateTrackingResult | None = None

    def energy_forces_with_mm(
        self,
        positions: mx.array,
        point_charges: Any | None = None,
        *,
        cell: Cell | None = None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Compute excited-state energy, QM forces, and optional MM point-charge forces.

        Args:
            positions: Nuclear coordinates of shape ``(n_atoms, 3)`` in
                ``self.unit``.
            point_charges: Optional point-charge field overriding
                ``self.point_charges`` for this evaluation.
            cell: Must be ``None``. Periodic boundary conditions are not
                supported for molecular GTO quantum chemistry.

        Returns:
            Tuple ``(energy, qm_forces, mm_forces)`` as MLX arrays in
            ``self.energy_unit`` and ``self.energy_unit / self.unit``.
            ``mm_forces`` is ``None`` when no point-charge field is active.

        Raises:
            ValueError: If ``cell is not None``, ``positions`` or
                ``point_charges`` are invalid, SCF/CIS fails to converge, the
                target excited state is degenerate with an adjacent root, or a
                CIS root is not above the RHF reference and
                ``allow_unstable_reference`` is ``False``.
            StateTrackingError: If ``track_state`` is enabled and the required
                reference or orbital frame is missing, or state matching fails
                overlap or ambiguity checks.
            RuntimeError: If the CPHF Z-vector linear solver fails to converge,
                or if ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without a Metal GPU.
        """

        if cell is not None:
            msg = "CISForceTerm only supports isolated non-periodic molecules (cell must be None)"
            raise ValueError(msg)
        if (
            self.track_state
            and self.require_reference_on_track
            and self.reference_amplitudes is None
        ):
            msg = (
                "CISForceTerm requires reference_amplitudes when track_state=True and "
                "require_reference_on_track=True"
            )
            raise StateTrackingError(msg)
        if (
            self.track_state
            and self.reference_amplitudes is not None
            and self._reference_orbital_frame is None
        ):
            msg = (
                "CISForceTerm requires a stored reference orbital frame when tracking "
                "with reference_amplitudes"
            )
            raise StateTrackingError(msg)

        active_pc = (
            self.point_charges
            if point_charges is None
            else _coerce_point_charge_field(point_charges)
        )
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
        g_cfg = (
            RIMP2GradientConfig(
                backend=self.backend,
                schwarz_tol=self.schwarz_tol,
                eri_precision=self.eri_precision,
                eri_backend=self.eri_backend,
            )
            if self.grad_config is None
            else RIMP2GradientConfig(
                cphf_tol=self.grad_config.cphf_tol,
                cphf_max_iter=self.grad_config.cphf_max_iter,
                backend=self.backend,
                schwarz_tol=self.schwarz_tol,
                eri_precision=self.eri_precision,
                eri_backend=self.eri_backend,
            )
        )
        ref_arg = self.reference_amplitudes if self.track_state else None
        ref_frame = self._reference_orbital_frame if self.track_state else None
        (
            res,
            cis_amps,
            rhf_cur,
            orb_basis_cur,
            c_act_cur,
            c_vir_cur,
            ref_amps_proj,
        ) = _run_ri_cis_gradient_core(
            system,
            self.basis,
            state_index=self.state_index,
            spin_state=self.spin_state,
            n_roots=self.n_roots,
            n_frozen=self.n_frozen,
            aux_basis=self.aux_basis,
            point_charges=active_pc,
            rhf_config=self.rhf_config,
            grad_config=g_cfg,
            cis_tol=self.cis_tol,
            cis_max_iter=self.cis_max_iter,
            spherical=self.spherical,
            lindep=self.lindep,
            pair_screen_tol=self.pair_screen_tol,
            schwarz_tol=self.schwarz_tol,
            eri_precision=self.eri_precision,
            eri_backend=self.eri_backend,
            backend=self.backend,
            reference_amplitudes=ref_arg,
            reference_orbital_frame=ref_frame,
            track_min_overlap=self.track_min_overlap,
            allow_ambiguous_state_match=self.allow_ambiguous_state_match,
            allow_unstable_reference=self.allow_unstable_reference,
        )
        if not res.cphf_converged:
            msg = (
                f"RI-CIS CPHF Z-vector did not converge in {res.cphf_iterations} "
                f"iterations (residual={res.cphf_residual:.3e})"
            )
            raise RuntimeError(msg)
        if self.track_state:
            next_ref = _next_reference_amplitudes(
                ref_arg,
                ref_frame,
                cis_amps,
                selected=res.state_amplitudes,
                projected=ref_amps_proj,
                tracking=res.tracking_result,
            )

            c_act_ro = np.array(c_act_cur, dtype=np.float64, copy=True)
            c_vir_ro = np.array(c_vir_cur, dtype=np.float64, copy=True)
            pos_ro = np.array(pos_np, dtype=np.float64, copy=True)
            c_act_ro.setflags(write=False)
            c_vir_ro.setflags(write=False)
            pos_ro.setflags(write=False)
            self.reference_amplitudes = next_ref
            self._reference_orbital_frame = (orb_basis_cur, c_act_ro, c_vir_ro)
            self.reference_rhf = rhf_cur
            self.reference_positions = pos_ro

        self.last_result = res
        self.last_tracking = res.tracking_result
        energy_out = res.total_energy * self._energy_scale
        forces_out = res.forces * self._force_scale

        out_dtype = mx.float64 if mx.default_device() == mx.cpu else mx.float32
        mm_forces_mx = (
            None
            if res.mm_forces is None
            else as_mx_array(res.mm_forces * self._force_scale, dtype=out_dtype)
        )
        return (
            as_mx_array(np.asarray(energy_out, dtype=np.float64), dtype=out_dtype),
            as_mx_array(forces_out, dtype=out_dtype),
            mm_forces_mx,
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Compute excited-state potential energy and analytical QM forces for ``positions``.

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
                are invalid, SCF/CIS fails to converge, the target excited
                state is degenerate with an adjacent root, or a CIS root is not
                above the RHF reference and ``allow_unstable_reference`` is
                ``False``.
            StateTrackingError: If ``track_state`` is enabled and the required
                reference or orbital frame is missing, or state matching fails
                overlap or ambiguity checks.
            RuntimeError: If the CPHF Z-vector linear solver fails to converge,
                or if ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without a Metal GPU.
        """

        _ = pairs
        energy, forces, _ = self.energy_forces_with_mm(
            positions,
            point_charges=self.point_charges,
            cell=cell,
        )
        return energy, forces
