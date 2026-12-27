"""Spin-pure restricted open-shell RI-ROCIS response and triplet NIR diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np
from scipy.optimize import linear_sum_assignment

from mlx_atomistic import _admission
from mlx_atomistic.qc._backend import bounded_qc_allocator
from mlx_atomistic.qc._excited_metal import (
    _metal_mo_transform_workspace_bytes,
    _transform_dipole_ao_ov,
)
from mlx_atomistic.qc._reference_stability import (
    is_reference_stable,
    require_stable_reference,
)
from mlx_atomistic.qc._ump2_metal import _gpu_gemm_fp32_nn, _gpu_gemm_fp32_nt
from mlx_atomistic.qc._validation import validate_scf_integrals_pair
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.excited import (
    UCISResult,
    compute_dipole_integrals,
    davidson_eigensolver,
)
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _check_chunked_finite_and_symmetric,
)
from mlx_atomistic.qc.photophysics import (
    ProtocolSpectrumSummary,
    evaluate_spectrum_at_protocol,
)
from mlx_atomistic.qc.rohf import ROHFResult, ROHFStability, _require_stability
from mlx_atomistic.qc.stability import (
    SpinPurityGateResult,
    evaluate_spin_contamination_gate,
)
from mlx_atomistic.qc.uhf import UHFResult

ROCISBackend = Literal["cpu", "mlx_fp32"]

SUBSPACE_WEIGHT_LABELS: tuple[str, str, str, str] = (
    "co",
    "ov",
    "cv_singlet",
    "cv_triplet",
)

__all__ = [
    "ROCISBackend",
    "ROCISResult",
    "SUBSPACE_WEIGHT_LABELS",
    "TripletNIRDiagnostic",
    "TripletReferenceComparison",
    "compare_triplet_references",
    "evaluate_triplet_nir_response",
    "run_ri_rocis",
]

# Exact SI 2019 / CODATA 2018 unit conversion constants matching qc/excited.py.
_HARTREE_TO_EV: float = 27.211386245988
_HC_EV_NM: float = 1239.8419843320026

_ROCIS_HOST_CHUNK_CAP_BYTES = 64 << 20
_ROCIS_METAL_RESIDENT_CAP_BYTES = 128 << 20
_METAL_FP32_DAVIDSON_TOL_FLOOR = 1e-6
_METAL_FP32_ANTISYMMETRY_TOL = 1e-4
_S2_EXACT_TOL = 1e-12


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


def _require_pos_int(value: object, name: str) -> int:
    out = _require_nonneg_int(value, name)
    if out < 1:
        msg = f"{name} must be at least 1, got {out}"
        raise ValueError(msg)
    return out


def _require_finite_real_scalar(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out):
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


def _freeze_array(arr: np.ndarray, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if not np.all(np.isfinite(out)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


def _freeze_wavelengths(arr: np.ndarray, name: str) -> np.ndarray:
    out = _as_real_f64_contiguous(arr, name, copy=True)
    if np.any(np.isnan(out)) or np.any(out < 0.0):
        msg = f"{name} must contain nonnegative non-NaN values"
        raise ValueError(msg)
    out.setflags(write=False)
    return out


def _opt_array_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is b
    return bool(np.array_equal(a, b))


def _energies_to_ev_and_nm(energies_ha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    energies_ev = energies_ha * _HARTREE_TO_EV
    with np.errstate(divide="ignore", invalid="ignore"):
        wavelengths_nm = np.where(energies_ev > 0.0, _HC_EV_NM / energies_ev, np.inf)
    return energies_ev, wavelengths_nm


def _validate_rocis_backend(backend: object) -> ROCISBackend:
    if not isinstance(backend, str) or backend not in ("cpu", "mlx_fp32"):
        msg = f"backend must be 'cpu' or 'mlx_fp32', got {backend!r}"
        raise ValueError(msg)
    return backend


def _resolve_rocis_backend(backend: ROCISBackend) -> ROCISBackend:
    if backend == "cpu":
        return "cpu"
    if mx.metal.is_available():
        return "mlx_fp32"
    return "cpu"


def _resolve_dipole_ao(
    n_ao: int,
    basis: BasisSet | None,
    dipole_ao: np.ndarray | None,
) -> np.ndarray | None:
    if dipole_ao is not None:
        arr = _as_real_f64_contiguous(dipole_ao, "dipole_ao")
        if arr.shape != (3, n_ao, n_ao):
            msg = f"dipole_ao must have shape (3, {n_ao}, {n_ao}), got {arr.shape}"
            raise ValueError(msg)
        _check_chunked_finite_and_symmetric(arr, "dipole_ao")
        return np.ascontiguousarray(0.5 * arr + 0.5 * arr.transpose(0, 2, 1), dtype=np.float64)
    if basis is not None:
        if basis.n_ao != n_ao:
            msg = f"basis.n_ao ({basis.n_ao}) does not match orbital count ({n_ao})"
            raise ValueError(msg)
        return compute_dipole_integrals(basis)
    return None


@dataclass(frozen=True)
class ROCISResult:
    """Result container for spin-pure restricted open-shell RI-ROCIS states.

    All array fields are defensively copied, C-contiguous, and read-only
    float64 arrays. Every eigenstate lives strictly in the spin-adapted
    ``M_S = +S``, total-spin ``S = n_open / 2`` single-excitation space
    ordered as ``(co, ov, cv_singlet, cv_triplet)`` so ``<S^2> == S(S + 1)``
    holds identically for every root.

    Attributes:
        ground_energy: Ground-state RI-ROHF total energy in Hartree.
        excitation_energies: Vertical excitation energies in Hartree of shape
            ``(n_roots,)`` in ascending order.
        excitation_energies_ev: Vertical excitation energies in eV of shape
            ``(n_roots,)``.
        total_energies: Excited-state total energies
            ``ground_energy + excitation_energies`` in Hartree of shape
            ``(n_roots,)``.
        wavelengths_nm: Transition wavelengths in nanometers of shape
            ``(n_roots,)``.
        amplitudes: Spin-adapted ROCIS eigenvectors of shape
            ``(n_roots, n_det_adapted)`` with unit-norm rows ordered across
            ``(co, ov, cv_singlet, cv_triplet)`` blocks.
        subspace_weights: Read-only float64 array of shape ``(n_roots, 4)``
            giving per-root norm-squared weights across the four spin-adapted
            channels ``("co", "ov", "cv_singlet", "cv_triplet")``.
        transition_dipoles: Electric transition dipole vectors of shape
            ``(n_roots, 3)`` in atomic units, or ``None`` when neither
            ``basis`` nor ``dipole_ao`` was provided.
        oscillator_strengths: Length-gauge oscillator strengths
            ``(2 / 3) * omega_k * |mu_0k|^2`` of shape ``(n_roots,)``, or
            ``None`` when ``transition_dipoles`` is ``None``.
        s_squared: Exact spin-squared expectation values of shape
            ``(n_roots,)``, all identically equal to ``S(S + 1)``.
        spin: Spin excess ``n_alpha - n_beta == n_open == 2 * S``.
        multiplicity: Exact spin multiplicity ``n_open + 1``.
        n_closed_active: Number of active doubly occupied spatial orbitals.
        n_open: Number of singly occupied open-shell spatial orbitals.
        n_virt: Number of unoccupied virtual spatial orbitals.
        n_frozen: Number of frozen core doubly occupied spatial orbitals.
        converged: Whether the eigensolver converged for all requested roots.
        iterations: Number of eigensolver iterations performed.
        max_residual: Maximum Euclidean eigenpair residual norm across all
            returned roots.
        backend_used: Concrete execution backend used (``"cpu"`` or
            ``"mlx_fp32"``).
        reference_stability: ``ROHFResult.stability`` of the reference. States
            built on an ``"unstable"`` reference belong to a saddle point. Any
            other value does not prove that the reference is the lowest state.
    """

    ground_energy: float
    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    total_energies: np.ndarray
    wavelengths_nm: np.ndarray
    amplitudes: np.ndarray
    subspace_weights: np.ndarray
    transition_dipoles: np.ndarray | None
    oscillator_strengths: np.ndarray | None
    s_squared: np.ndarray
    spin: int
    multiplicity: int
    n_closed_active: int
    n_open: int
    n_virt: int
    n_frozen: int
    converged: bool
    iterations: int
    max_residual: float
    backend_used: ROCISBackend = "cpu"
    reference_stability: ROHFStability = "not_checked"

    def __post_init__(self) -> None:
        e0 = _require_finite_real_scalar(self.ground_energy, "ground_energy")
        e_ha = _freeze_array(self.excitation_energies, "excitation_energies")
        e_ev = _freeze_array(self.excitation_energies_ev, "excitation_energies_ev")
        e_tot = _freeze_array(self.total_energies, "total_energies")
        wl = _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        amps = _freeze_array(self.amplitudes, "amplitudes")
        weights = _freeze_array(self.subspace_weights, "subspace_weights")
        s2_arr = _freeze_array(self.s_squared, "s_squared")
        tdip = (
            None
            if self.transition_dipoles is None
            else _freeze_array(self.transition_dipoles, "transition_dipoles")
        )
        osc = (
            None
            if self.oscillator_strengths is None
            else _freeze_array(self.oscillator_strengths, "oscillator_strengths")
        )

        if e_ha.ndim != 1 or e_ha.shape[0] < 1:
            msg = f"excitation_energies must be a non-empty 1D array, got shape {e_ha.shape}"
            raise ValueError(msg)
        n_roots = int(e_ha.shape[0])
        if e_ev.shape != (n_roots,):
            msg = f"excitation_energies_ev must have shape ({n_roots},), got {e_ev.shape}"
            raise ValueError(msg)
        if e_tot.shape != (n_roots,):
            msg = f"total_energies must have shape ({n_roots},), got {e_tot.shape}"
            raise ValueError(msg)
        if wl.shape != (n_roots,):
            msg = f"wavelengths_nm must have shape ({n_roots},), got {wl.shape}"
            raise ValueError(msg)
        if amps.ndim != 2 or amps.shape[0] != n_roots or amps.shape[1] < 1:
            msg = f"amplitudes must have shape ({n_roots}, n_dim) with n_dim >= 1, got {amps.shape}"
            raise ValueError(msg)
        if weights.shape != (n_roots, 4) or bool(np.any(weights < 0.0)):
            msg = (
                f"subspace_weights must be a nonnegative array of shape ({n_roots}, 4), "
                f"got {weights.shape}"
            )
            raise ValueError(msg)
        if s2_arr.shape != (n_roots,):
            msg = f"s_squared must have shape ({n_roots},), got {s2_arr.shape}"
            raise ValueError(msg)

        if (tdip is None) != (osc is None):
            msg = "transition_dipoles and oscillator_strengths must either both be set or both None"
            raise ValueError(msg)
        if tdip is not None and tdip.shape != (n_roots, 3):
            msg = f"transition_dipoles must have shape ({n_roots}, 3), got {tdip.shape}"
            raise ValueError(msg)
        if osc is not None and osc.shape != (n_roots,):
            msg = f"oscillator_strengths must have shape ({n_roots},), got {osc.shape}"
            raise ValueError(msg)

        spin = _require_nonneg_int(self.spin, "spin")
        multiplicity = _require_pos_int(self.multiplicity, "multiplicity")
        n_closed_active = _require_nonneg_int(self.n_closed_active, "n_closed_active")
        n_open = _require_nonneg_int(self.n_open, "n_open")
        n_virt = _require_nonneg_int(self.n_virt, "n_virt")
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        if spin != n_open:
            msg = f"spin ({spin}) must equal n_open ({n_open})"
            raise ValueError(msg)
        if multiplicity != n_open + 1:
            msg = f"multiplicity ({multiplicity}) must equal n_open + 1 ({n_open + 1})"
            raise ValueError(msg)
        expected_s2 = 0.25 * float(spin) * float(spin + 2)
        if float(np.max(np.abs(s2_arr - expected_s2))) > _S2_EXACT_TOL:
            msg = (
                f"ROCIS s_squared entries must equal exact S(S + 1) = {expected_s2:.12f} "
                f"for spin = {spin}"
            )
            raise ValueError(msg)

        converged = _require_bool(self.converged, "converged")
        iterations = _require_nonneg_int(self.iterations, "iterations")
        max_residual = _require_nonneg_float(self.max_residual, "max_residual")
        backend_used = _validate_rocis_backend(self.backend_used)
        _require_stability(self.reference_stability, "reference_stability")

        object.__setattr__(self, "ground_energy", e0)
        object.__setattr__(self, "excitation_energies", e_ha)
        object.__setattr__(self, "excitation_energies_ev", e_ev)
        object.__setattr__(self, "total_energies", e_tot)
        object.__setattr__(self, "wavelengths_nm", wl)
        object.__setattr__(self, "amplitudes", amps)
        object.__setattr__(self, "subspace_weights", weights)
        object.__setattr__(self, "transition_dipoles", tdip)
        object.__setattr__(self, "oscillator_strengths", osc)
        object.__setattr__(self, "s_squared", s2_arr)
        object.__setattr__(self, "spin", spin)
        object.__setattr__(self, "multiplicity", multiplicity)
        object.__setattr__(self, "n_closed_active", n_closed_active)
        object.__setattr__(self, "n_open", n_open)
        object.__setattr__(self, "n_virt", n_virt)
        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "converged", converged)
        object.__setattr__(self, "iterations", iterations)
        object.__setattr__(self, "max_residual", max_residual)
        object.__setattr__(self, "backend_used", backend_used)

    @property
    def subspace_weight_labels(self) -> tuple[str, str, str, str]:
        """Return the column labels for ``subspace_weights``."""

        return SUBSPACE_WEIGHT_LABELS

    @property
    def reference_stable_in_subspace(self) -> bool:
        """Return whether every solved root lies above the ROHF reference.

        ``False`` means that a state of single excitations lies at or below the
        reference, within ``1e-6`` Hartree. ``True`` covers only the solved roots
        of the reference spin. Use `analyze_rohf_stability` for a full test.
        """

        return is_reference_stable(self.excitation_energies)

    def __eq__(self, other: object) -> bool:
        """Compare two `ROCISResult` instances by exact value equality."""

        if not isinstance(other, ROCISResult):
            return NotImplemented
        return (
            self.ground_energy == other.ground_energy
            and self.spin == other.spin
            and self.multiplicity == other.multiplicity
            and self.n_closed_active == other.n_closed_active
            and self.n_open == other.n_open
            and self.n_virt == other.n_virt
            and self.n_frozen == other.n_frozen
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.max_residual == other.max_residual
            and self.backend_used == other.backend_used
            and self.reference_stability == other.reference_stability
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.total_energies, other.total_energies)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.amplitudes, other.amplitudes)
            and np.array_equal(self.subspace_weights, other.subspace_weights)
            and np.array_equal(self.s_squared, other.s_squared)
            and _opt_array_equal(self.transition_dipoles, other.transition_dipoles)
            and _opt_array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


@dataclass(frozen=True)
class TripletNIRDiagnostic:
    """Diagnostic summary separating NIR bright-root detection from fixed-probe response.

    Attributes:
        nir_cutoff_nm: Wavelength lower bound in nanometers for near-infrared
            root detection (strictly greater than this threshold).
        bright_oscillator_floor: Oscillator-strength floor above which a root
            counts as optically bright.
        probe_wavelength_nm: Fixed experimental probe wavelength in nanometers.
        fwhm_ev: Broadening full width at half maximum in eV.
        refractive_index: Medium refractive index used for broadened cross
            sections.
        has_bright_nir_root: ``True`` if at least one root has finite
            wavelength strictly above ``nir_cutoff_nm`` and oscillator strength
            strictly above ``bright_oscillator_floor``.
        brightest_nir_root_index: Zero-based index of the brightest qualifying
            near-infrared root, or ``None`` when ``has_bright_nir_root`` is
            ``False``.
        brightest_nir_wavelength_nm: Transition wavelength in nanometers of the
            brightest qualifying near-infrared root, or ``None``.
        brightest_nir_oscillator_strength: Oscillator strength of the brightest
            qualifying near-infrared root, or ``None``.
        n_nir_roots: Number of finite-wavelength roots strictly above
            ``nir_cutoff_nm`` regardless of oscillator strength.
        n_bright_nir_roots: Number of roots strictly above ``nir_cutoff_nm``
            with oscillator strength strictly above ``bright_oscillator_floor``.
        probe_cross_section_cm2: Broadened absorption cross section evaluated
            directly at ``probe_wavelength_nm`` in ``cm^2``.
        probe_molar_extinction: Broadened molar extinction coefficient
            evaluated directly at ``probe_wavelength_nm`` in ``M^-1 cm^-1``.
        broadened_peak_wavelength_nm: Wavelength of maximum broadened cross
            section across the evaluated spectrum in nanometers.
        broadened_peak_cross_section_cm2: Maximum broadened cross section in
            ``cm^2``.
        protocol_summary: Full frozen `ProtocolSpectrumSummary` returned by
            `evaluate_spectrum_at_protocol`.
    """

    nir_cutoff_nm: float
    bright_oscillator_floor: float
    probe_wavelength_nm: float
    fwhm_ev: float
    refractive_index: float
    has_bright_nir_root: bool
    brightest_nir_root_index: int | None
    brightest_nir_wavelength_nm: float | None
    brightest_nir_oscillator_strength: float | None
    n_nir_roots: int
    n_bright_nir_roots: int
    probe_cross_section_cm2: float
    probe_molar_extinction: float
    broadened_peak_wavelength_nm: float
    broadened_peak_cross_section_cm2: float
    protocol_summary: ProtocolSpectrumSummary

    def __post_init__(self) -> None:
        cutoff = _require_pos_float(self.nir_cutoff_nm, "nir_cutoff_nm")
        floor = _require_nonneg_float(self.bright_oscillator_floor, "bright_oscillator_floor")
        probe_wl = _require_pos_float(self.probe_wavelength_nm, "probe_wavelength_nm")
        fwhm = _require_pos_float(self.fwhm_ev, "fwhm_ev")
        n_ref = _require_pos_float(self.refractive_index, "refractive_index")
        has_bright = _require_bool(self.has_bright_nir_root, "has_bright_nir_root")
        n_nir = _require_nonneg_int(self.n_nir_roots, "n_nir_roots")
        n_bright = _require_nonneg_int(self.n_bright_nir_roots, "n_bright_nir_roots")
        if n_bright > n_nir:
            msg = f"n_bright_nir_roots ({n_bright}) cannot exceed n_nir_roots ({n_nir})"
            raise ValueError(msg)

        if has_bright:
            if (
                self.brightest_nir_root_index is None
                or self.brightest_nir_wavelength_nm is None
                or self.brightest_nir_oscillator_strength is None
            ):
                msg = "brightest NIR fields must be set when has_bright_nir_root is True"
                raise ValueError(msg)
            b_idx: int | None = _require_nonneg_int(
                self.brightest_nir_root_index, "brightest_nir_root_index"
            )
            b_wl: float | None = _require_pos_float(
                self.brightest_nir_wavelength_nm, "brightest_nir_wavelength_nm"
            )
            b_osc: float | None = _require_nonneg_float(
                self.brightest_nir_oscillator_strength, "brightest_nir_oscillator_strength"
            )
        else:
            if (
                self.brightest_nir_root_index is not None
                or self.brightest_nir_wavelength_nm is not None
                or self.brightest_nir_oscillator_strength is not None
            ):
                msg = "brightest NIR fields must be None when has_bright_nir_root is False"
                raise ValueError(msg)
            b_idx = None
            b_wl = None
            b_osc = None

        probe_cs = _require_nonneg_float(self.probe_cross_section_cm2, "probe_cross_section_cm2")
        probe_eps = _require_nonneg_float(self.probe_molar_extinction, "probe_molar_extinction")
        peak_wl = _require_pos_float(
            self.broadened_peak_wavelength_nm, "broadened_peak_wavelength_nm"
        )
        peak_cs = _require_nonneg_float(
            self.broadened_peak_cross_section_cm2, "broadened_peak_cross_section_cm2"
        )
        if not isinstance(self.protocol_summary, ProtocolSpectrumSummary):
            msg = (
                "protocol_summary must be a ProtocolSpectrumSummary, "
                f"got {type(self.protocol_summary).__name__}"
            )
            raise ValueError(msg)

        object.__setattr__(self, "nir_cutoff_nm", cutoff)
        object.__setattr__(self, "bright_oscillator_floor", floor)
        object.__setattr__(self, "probe_wavelength_nm", probe_wl)
        object.__setattr__(self, "fwhm_ev", fwhm)
        object.__setattr__(self, "refractive_index", n_ref)
        object.__setattr__(self, "has_bright_nir_root", has_bright)
        object.__setattr__(self, "brightest_nir_root_index", b_idx)
        object.__setattr__(self, "brightest_nir_wavelength_nm", b_wl)
        object.__setattr__(self, "brightest_nir_oscillator_strength", b_osc)
        object.__setattr__(self, "n_nir_roots", n_nir)
        object.__setattr__(self, "n_bright_nir_roots", n_bright)
        object.__setattr__(self, "probe_cross_section_cm2", probe_cs)
        object.__setattr__(self, "probe_molar_extinction", probe_eps)
        object.__setattr__(self, "broadened_peak_wavelength_nm", peak_wl)
        object.__setattr__(self, "broadened_peak_cross_section_cm2", peak_cs)


@dataclass(frozen=True)
class TripletReferenceComparison:
    """Spin-purity and excitation comparison between ROHF and UHF triplet references.

    All array fields are defensively copied, C-contiguous, and read-only
    float64 arrays.

    Attributes:
        rohf_gate: `SpinPurityGateResult` evaluated on the ROHF reference.
        uhf_gate: `SpinPurityGateResult` evaluated on the UHF reference.
        rohf_passed: Whether the ROHF reference passed the spin-purity gate.
        uhf_passed: Whether the UHF reference passed the spin-purity gate.
        energy_gap_uhf_minus_rohf_ha: Total ground-state energy difference
            ``E_UHF - E_ROHF`` in Hartree.
        energy_gap_uhf_minus_rohf_ev: Total ground-state energy difference
            ``E_UHF - E_ROHF`` in eV.
        max_s2_deviation: Allowed spin-squared deviation threshold applied to
            both references and optional UCIS excited states.
        ucis_max_s2_deviation: Maximum ``|<S^2>_k - S(S + 1)|`` across UCIS
            roots, or ``None`` if ``ucis_result`` was not supplied.
        ucis_contaminated_root_indices: Tuple of zero-based UCIS root indices
            whose ``<S^2>`` deviates from ``S(S + 1)`` by more than
            ``max_s2_deviation``.
        ucis_has_spin_contaminated_roots: ``True`` if any UCIS root exceeds
            ``max_s2_deviation``.
        matched_rocis_indices: Zero-based ROCIS root indices in the optimal
            one-to-one singles transition-density assignment.
        matched_ucis_indices: Zero-based UCIS root indices paired with
            ``matched_rocis_indices``.
        matched_overlaps: Read-only 1D float64 array of absolute singles
            transition-density overlaps for each matched pair, or ``None``.
        matched_excitation_diffs_ha: Read-only 1D float64 array of excitation
            energy differences ``omega_UCIS - omega_ROCIS`` in Hartree for each
            matched pair, or ``None``.
        matched_excitation_diffs_ev: Read-only 1D float64 array of excitation
            energy differences ``omega_UCIS - omega_ROCIS`` in eV for each
            matched pair, or ``None``.
        max_abs_excitation_diff_ha: Maximum absolute matched excitation energy
            difference in Hartree, or ``None`` when no excited pairs were
            matched.
    """

    rohf_gate: SpinPurityGateResult
    uhf_gate: SpinPurityGateResult
    rohf_passed: bool
    uhf_passed: bool
    energy_gap_uhf_minus_rohf_ha: float
    energy_gap_uhf_minus_rohf_ev: float
    max_s2_deviation: float
    ucis_max_s2_deviation: float | None
    ucis_contaminated_root_indices: tuple[int, ...]
    ucis_has_spin_contaminated_roots: bool
    matched_rocis_indices: tuple[int, ...]
    matched_ucis_indices: tuple[int, ...]
    matched_overlaps: np.ndarray | None
    matched_excitation_diffs_ha: np.ndarray | None
    matched_excitation_diffs_ev: np.ndarray | None
    max_abs_excitation_diff_ha: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.rohf_gate, SpinPurityGateResult):
            msg = f"rohf_gate must be SpinPurityGateResult, got {type(self.rohf_gate).__name__}"
            raise ValueError(msg)
        if not isinstance(self.uhf_gate, SpinPurityGateResult):
            msg = f"uhf_gate must be SpinPurityGateResult, got {type(self.uhf_gate).__name__}"
            raise ValueError(msg)
        rohf_passed = _require_bool(self.rohf_passed, "rohf_passed")
        uhf_passed = _require_bool(self.uhf_passed, "uhf_passed")
        gap_ha = _require_finite_real_scalar(
            self.energy_gap_uhf_minus_rohf_ha, "energy_gap_uhf_minus_rohf_ha"
        )
        gap_ev = _require_finite_real_scalar(
            self.energy_gap_uhf_minus_rohf_ev, "energy_gap_uhf_minus_rohf_ev"
        )
        max_dev = _require_nonneg_float(self.max_s2_deviation, "max_s2_deviation")
        ucis_max_dev = (
            None
            if self.ucis_max_s2_deviation is None
            else _require_nonneg_float(self.ucis_max_s2_deviation, "ucis_max_s2_deviation")
        )
        contam_idx = tuple(
            _require_nonneg_int(idx, "ucis_contaminated_root_indices")
            for idx in self.ucis_contaminated_root_indices
        )
        has_contam = _require_bool(
            self.ucis_has_spin_contaminated_roots, "ucis_has_spin_contaminated_roots"
        )
        m_rocis = tuple(
            _require_nonneg_int(idx, "matched_rocis_indices")
            for idx in self.matched_rocis_indices
        )
        m_ucis = tuple(
            _require_nonneg_int(idx, "matched_ucis_indices") for idx in self.matched_ucis_indices
        )
        if len(m_rocis) != len(m_ucis):
            msg = (
                "matched_rocis_indices and matched_ucis_indices must have equal length, "
                f"got {len(m_rocis)} and {len(m_ucis)}"
            )
            raise ValueError(msg)
        overlaps = (
            None
            if self.matched_overlaps is None
            else _freeze_array(self.matched_overlaps, "matched_overlaps")
        )
        diffs_ha = (
            None
            if self.matched_excitation_diffs_ha is None
            else _freeze_array(self.matched_excitation_diffs_ha, "matched_excitation_diffs_ha")
        )
        diffs_ev = (
            None
            if self.matched_excitation_diffs_ev is None
            else _freeze_array(self.matched_excitation_diffs_ev, "matched_excitation_diffs_ev")
        )
        max_abs_diff = (
            None
            if self.max_abs_excitation_diff_ha is None
            else _require_nonneg_float(
                self.max_abs_excitation_diff_ha, "max_abs_excitation_diff_ha"
            )
        )

        object.__setattr__(self, "rohf_passed", rohf_passed)
        object.__setattr__(self, "uhf_passed", uhf_passed)
        object.__setattr__(self, "energy_gap_uhf_minus_rohf_ha", gap_ha)
        object.__setattr__(self, "energy_gap_uhf_minus_rohf_ev", gap_ev)
        object.__setattr__(self, "max_s2_deviation", max_dev)
        object.__setattr__(self, "ucis_max_s2_deviation", ucis_max_dev)
        object.__setattr__(self, "ucis_contaminated_root_indices", contam_idx)
        object.__setattr__(self, "ucis_has_spin_contaminated_roots", has_contam)
        object.__setattr__(self, "matched_rocis_indices", m_rocis)
        object.__setattr__(self, "matched_ucis_indices", m_ucis)
        object.__setattr__(self, "matched_overlaps", overlaps)
        object.__setattr__(self, "matched_excitation_diffs_ha", diffs_ha)
        object.__setattr__(self, "matched_excitation_diffs_ev", diffs_ev)
        object.__setattr__(self, "max_abs_excitation_diff_ha", max_abs_diff)

    def __eq__(self, other: object) -> bool:
        """Compare two `TripletReferenceComparison` instances by exact value equality."""

        if not isinstance(other, TripletReferenceComparison):
            return NotImplemented
        return (
            self.rohf_gate == other.rohf_gate
            and self.uhf_gate == other.uhf_gate
            and self.rohf_passed == other.rohf_passed
            and self.uhf_passed == other.uhf_passed
            and self.energy_gap_uhf_minus_rohf_ha == other.energy_gap_uhf_minus_rohf_ha
            and self.energy_gap_uhf_minus_rohf_ev == other.energy_gap_uhf_minus_rohf_ev
            and self.max_s2_deviation == other.max_s2_deviation
            and self.ucis_max_s2_deviation == other.ucis_max_s2_deviation
            and self.ucis_contaminated_root_indices == other.ucis_contaminated_root_indices
            and self.ucis_has_spin_contaminated_roots == other.ucis_has_spin_contaminated_roots
            and self.matched_rocis_indices == other.matched_rocis_indices
            and self.matched_ucis_indices == other.matched_ucis_indices
            and self.max_abs_excitation_diff_ha == other.max_abs_excitation_diff_ha
            and _opt_array_equal(self.matched_overlaps, other.matched_overlaps)
            and _opt_array_equal(
                self.matched_excitation_diffs_ha, other.matched_excitation_diffs_ha
            )
            and _opt_array_equal(
                self.matched_excitation_diffs_ev, other.matched_excitation_diffs_ev
            )
        )


def _symmetrize(mat: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(0.5 * mat + 0.5 * mat.T, dtype=np.float64)


def _transform_b_mo_block_cpu(
    b_tensor: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
    *,
    chunk_cap_bytes: int = _ROCIS_HOST_CHUNK_CAP_BYTES,
) -> np.ndarray:
    """Transform AO RI factor ``(n_aux, n_ao, n_ao)`` to ``(n_aux, n_l, n_r)`` in chunks."""

    n_aux, n_ao, _ = b_tensor.shape
    n_l = int(c_left.shape[1])
    n_r = int(c_right.shape[1])
    out = np.empty((n_aux, n_l, n_r), dtype=np.float64)
    if n_aux == 0 or n_l == 0 or n_r == 0:
        return out

    left_first = n_l < n_r
    bytes_per_p = max(1, 8 * (n_ao * min(n_l, n_r) + n_l * n_r))
    p_blk = max(1, min(n_aux, chunk_cap_bytes // bytes_per_p))
    same_side = c_left is c_right

    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_blk = b_tensor[p0:p1]
        if left_first:
            tmp = (b_blk.reshape(bp * n_ao, n_ao) @ c_left).reshape(bp, n_ao, n_l)
            tmp_plu = np.ascontiguousarray(np.swapaxes(tmp, 1, 2)).reshape(bp * n_l, n_ao)
            res = (tmp_plu @ c_right).reshape(bp, n_l, n_r)
        else:
            tmp = (b_blk.reshape(bp * n_ao, n_ao) @ c_right).reshape(bp, n_ao, n_r)
            res = np.matmul(c_left.T, tmp)
        if same_side:
            res = 0.5 * res + 0.5 * res.transpose(0, 2, 1)
        out[p0:p1] = res
    return out


def _transform_b_mo_block_metal(
    b_tensor: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
    *,
    chunk_cap_bytes: int = _ROCIS_HOST_CHUNK_CAP_BYTES,
) -> np.ndarray:
    """Transform AO RI factor ``(n_aux, n_ao, n_ao)`` to MO basis in FP32 on Metal."""

    n_aux, n_ao, _ = b_tensor.shape
    n_l = int(c_left.shape[1])
    n_r = int(c_right.shape[1])
    if n_aux == 0 or n_l == 0 or n_r == 0:
        return np.empty((n_aux, n_l, n_r), dtype=np.float32)
    if n_ao == 0:
        return np.zeros((n_aux, n_l, n_r), dtype=np.float32)

    out = np.empty((n_aux, n_l, n_r), dtype=np.float32)
    bytes_per_p = max(1, 4 * (n_ao * n_ao + n_ao * min(n_l, n_r) + n_l * n_r))
    p_blk = max(1, min(n_aux, chunk_cap_bytes // bytes_per_p))
    left_first = n_l < n_r
    same_side = c_left is c_right

    with bounded_qc_allocator(), mx.stream(mx.gpu):
        c_left_t = mx.array(np.ascontiguousarray(c_left.T, dtype=np.float32), dtype=mx.float32)
        c_right_t = mx.array(np.ascontiguousarray(c_right.T, dtype=np.float32), dtype=mx.float32)
        mx.eval(c_left_t, c_right_t)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            bp = p1 - p0
            b_blk = mx.array(
                np.ascontiguousarray(b_tensor[p0:p1], dtype=np.float32),
                dtype=mx.float32,
            )
            if left_first:
                b_pvu = mx.contiguous(mx.swapaxes(b_blk, 1, 2).reshape(bp * n_ao, n_ao))
                tmp = _gpu_gemm_fp32_nt(b_pvu, c_left_t).reshape(bp, n_ao, n_l)
                tmp_plv = mx.contiguous(mx.swapaxes(tmp, 1, 2).reshape(bp * n_l, n_ao))
                res = _gpu_gemm_fp32_nt(tmp_plv, c_right_t).reshape(bp, n_l, n_r)
                del b_pvu, tmp, tmp_plv
            else:
                b_puv = b_blk.reshape(bp * n_ao, n_ao)
                tmp = _gpu_gemm_fp32_nt(b_puv, c_right_t).reshape(bp, n_ao, n_r)
                tmp_pru = mx.contiguous(mx.swapaxes(tmp, 1, 2).reshape(bp * n_r, n_ao))
                res = mx.swapaxes(
                    _gpu_gemm_fp32_nt(tmp_pru, c_left_t).reshape(bp, n_r, n_l),
                    1,
                    2,
                )
                del b_puv, tmp, tmp_pru
            if same_side:
                res = 0.5 * (res + mx.swapaxes(res, 1, 2))
            mx.eval(res)
            out[p0:p1] = np.asarray(res, dtype=np.float32)
            del b_blk, res
        del c_left_t, c_right_t
    return out


def _transform_b_mo_block(
    b_tensor: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
    *,
    backend: ROCISBackend,
    chunk_cap_bytes: int = _ROCIS_HOST_CHUNK_CAP_BYTES,
) -> np.ndarray:
    if backend == "mlx_fp32":
        return _transform_b_mo_block_metal(
            b_tensor,
            c_left,
            c_right,
            chunk_cap_bytes=chunk_cap_bytes,
        )
    return _transform_b_mo_block_cpu(
        b_tensor,
        c_left,
        c_right,
        chunk_cap_bytes=chunk_cap_bytes,
    )


@dataclass(frozen=True)
class _ROCISBlocks:
    n_c: int
    n_o: int
    n_v: int
    n_aux: int
    has_cvt: bool
    c_c: np.ndarray
    c_o: np.ndarray
    c_v: np.ndarray
    fa_cc: np.ndarray
    fa_co: np.ndarray
    fa_oo: np.ndarray
    fa_vv: np.ndarray
    fb_cc: np.ndarray
    fb_oo: np.ndarray
    fb_ov: np.ndarray
    fb_vv: np.ndarray
    fc_cc: np.ndarray
    fc_vv: np.ndarray
    ko_cc: np.ndarray
    ko_vv: np.ndarray
    b_cc: np.ndarray
    b_co: np.ndarray
    b_cv: np.ndarray
    b_oo: np.ndarray
    b_ov: np.ndarray
    b_vv: np.ndarray


def _build_rocis_blocks(
    rohf_result: ROHFResult,
    b_tensor: np.ndarray,
    *,
    n_frozen: int,
    include_cv_triplet: bool,
    backend: ROCISBackend,
    chunk_cap_bytes: int = _ROCIS_HOST_CHUNK_CAP_BYTES,
) -> _ROCISBlocks:
    n_closed_tot = rohf_result.n_closed
    n_o = rohf_result.n_open
    n_mo = rohf_result.n_mo
    n_c = n_closed_tot - n_frozen
    n_v = n_mo - n_closed_tot - n_o
    has_cvt = bool(include_cv_triplet and n_o >= 1 and n_c > 0 and n_v > 0)

    n_aux, n_ao, _ = b_tensor.shape
    width = max(n_c, n_o, n_v)
    pair_width = n_c * n_o + n_c * n_v + n_o * n_v
    diagonal_width = n_c**2 + n_o**2 + n_v**2
    if backend == "mlx_fp32":
        scratch = _metal_mo_transform_workspace_bytes(
            n_aux, n_ao, width, chunk_cap_bytes=chunk_cap_bytes
        )
        itemsize = 4
    else:
        row_bytes = 8 * (n_ao * width + width**2)
        scratch = 2 * min(n_aux * row_bytes, max(row_bytes, chunk_cap_bytes))
        itemsize = 8
    one_body = 8 * (n_ao * (n_c + n_o + n_v + width) + 4 * diagonal_width + pair_width)
    workspace = one_body + itemsize * n_aux * (diagonal_width + pair_width) + scratch
    _admission.admit(additional_bytes=workspace)

    c_mat = rohf_result.mo_coefficients
    c_c = np.ascontiguousarray(c_mat[:, n_frozen:n_closed_tot], dtype=np.float64)
    c_o = np.ascontiguousarray(c_mat[:, n_closed_tot : n_closed_tot + n_o], dtype=np.float64)
    c_v = np.ascontiguousarray(c_mat[:, n_closed_tot + n_o : n_mo], dtype=np.float64)

    fa_ao = rohf_result.fock_alpha
    fb_ao = rohf_result.fock_beta

    fa_cc = _symmetrize(c_c.T @ fa_ao @ c_c) if n_c > 0 else np.empty((0, 0), dtype=np.float64)
    fa_oo = _symmetrize(c_o.T @ fa_ao @ c_o) if n_o > 0 else np.empty((0, 0), dtype=np.float64)
    fa_vv = _symmetrize(c_v.T @ fa_ao @ c_v) if n_v > 0 else np.empty((0, 0), dtype=np.float64)
    fa_co = (
        np.ascontiguousarray((c_c.T @ fa_ao) @ c_o, dtype=np.float64)
        if (n_c > 0 and n_o > 0)
        else np.empty((n_c, n_o), dtype=np.float64)
    )

    fb_cc = _symmetrize(c_c.T @ fb_ao @ c_c) if n_c > 0 else np.empty((0, 0), dtype=np.float64)
    fb_oo = _symmetrize(c_o.T @ fb_ao @ c_o) if n_o > 0 else np.empty((0, 0), dtype=np.float64)
    fb_vv = _symmetrize(c_v.T @ fb_ao @ c_v) if n_v > 0 else np.empty((0, 0), dtype=np.float64)
    fb_ov = (
        np.ascontiguousarray((c_o.T @ fb_ao) @ c_v, dtype=np.float64)
        if (n_o > 0 and n_v > 0)
        else np.empty((n_o, n_v), dtype=np.float64)
    )

    fc_cc = _symmetrize(0.5 * (fa_cc + fb_cc)) if n_c > 0 else np.empty((0, 0), dtype=np.float64)
    fc_vv = _symmetrize(0.5 * (fa_vv + fb_vv)) if n_v > 0 else np.empty((0, 0), dtype=np.float64)
    ko_cc = _symmetrize(fb_cc - fa_cc) if n_c > 0 else np.empty((0, 0), dtype=np.float64)
    ko_vv = _symmetrize(fb_vv - fa_vv) if n_v > 0 else np.empty((0, 0), dtype=np.float64)

    b_dtype = np.float32 if backend == "mlx_fp32" else np.float64

    need_cc = n_c > 0 and (n_o > 0 or n_v > 0)
    need_oo = n_o > 0 and (n_c > 0 or n_v > 0)
    need_vv = n_v > 0 and (n_c > 0 or n_o > 0)

    b_cc = (
        _transform_b_mo_block(
            b_tensor, c_c, c_c, backend=backend, chunk_cap_bytes=chunk_cap_bytes
        )
        if need_cc
        else np.empty((n_aux, n_c, n_c), dtype=b_dtype)
    )
    b_co = (
        _transform_b_mo_block(
            b_tensor, c_c, c_o, backend=backend, chunk_cap_bytes=chunk_cap_bytes
        )
        if (n_c > 0 and n_o > 0)
        else np.empty((n_aux, n_c, n_o), dtype=b_dtype)
    )
    b_cv = (
        _transform_b_mo_block(
            b_tensor, c_c, c_v, backend=backend, chunk_cap_bytes=chunk_cap_bytes
        )
        if (n_c > 0 and n_v > 0)
        else np.empty((n_aux, n_c, n_v), dtype=b_dtype)
    )
    b_oo = (
        _transform_b_mo_block(
            b_tensor, c_o, c_o, backend=backend, chunk_cap_bytes=chunk_cap_bytes
        )
        if need_oo
        else np.empty((n_aux, n_o, n_o), dtype=b_dtype)
    )
    b_ov = (
        _transform_b_mo_block(
            b_tensor, c_o, c_v, backend=backend, chunk_cap_bytes=chunk_cap_bytes
        )
        if (n_o > 0 and n_v > 0)
        else np.empty((n_aux, n_o, n_v), dtype=b_dtype)
    )
    b_vv = (
        _transform_b_mo_block(
            b_tensor, c_v, c_v, backend=backend, chunk_cap_bytes=chunk_cap_bytes
        )
        if need_vv
        else np.empty((n_aux, n_v, n_v), dtype=b_dtype)
    )

    return _ROCISBlocks(
        n_c=n_c,
        n_o=n_o,
        n_v=n_v,
        n_aux=n_aux,
        has_cvt=has_cvt,
        c_c=c_c,
        c_o=c_o,
        c_v=c_v,
        fa_cc=fa_cc,
        fa_co=fa_co,
        fa_oo=fa_oo,
        fa_vv=fa_vv,
        fb_cc=fb_cc,
        fb_oo=fb_oo,
        fb_ov=fb_ov,
        fb_vv=fb_vv,
        fc_cc=fc_cc,
        fc_vv=fc_vv,
        ko_cc=ko_cc,
        ko_vv=ko_vv,
        b_cc=b_cc,
        b_co=b_co,
        b_cv=b_cv,
        b_oo=b_oo,
        b_ov=b_ov,
        b_vv=b_vv,
    )


def _rocis_spin_couplings(n_o: int) -> tuple[float, float, float]:
    """Return ``(gamma, eta, inv_2s)`` spin-coupling scalars for ``n_open >= 1``."""

    if n_o < 1:
        return 0.0, 0.0, 0.0
    s_val = 0.5 * float(n_o)
    gamma = math.sqrt((s_val + 1.0) / (2.0 * s_val))
    eta = 0.5 * math.sqrt((s_val + 1.0) / s_val)
    inv_2s = 1.0 / (2.0 * s_val)
    return gamma, eta, inv_2s


def _rocis_diag_from_blocks(blocks: _ROCISBlocks) -> np.ndarray:
    """Compute exact float64 diagonal of the spin-adapted RI-ROCIS Hamiltonian."""

    n_c, n_o, n_v = blocks.n_c, blocks.n_o, blocks.n_v
    _, _, inv_2s = _rocis_spin_couplings(n_o)
    parts: list[np.ndarray] = []

    b_cc_d = (
        np.diagonal(blocks.b_cc, axis1=1, axis2=2).astype(np.float64, copy=False)
        if (n_c > 0 and (n_o > 0 or n_v > 0))
        else np.empty((blocks.n_aux, 0), dtype=np.float64)
    )
    b_oo_d = (
        np.diagonal(blocks.b_oo, axis1=1, axis2=2).astype(np.float64, copy=False)
        if (n_o > 0 and (n_c > 0 or n_v > 0))
        else np.empty((blocks.n_aux, 0), dtype=np.float64)
    )
    b_vv_d = (
        np.diagonal(blocks.b_vv, axis1=1, axis2=2).astype(np.float64, copy=False)
        if (n_v > 0 and (n_c > 0 or n_o > 0))
        else np.empty((blocks.n_aux, 0), dtype=np.float64)
    )

    if n_c > 0 and n_o > 0:
        d_co = np.diag(blocks.fb_oo)[None, :] - np.diag(blocks.fb_cc)[:, None]
        d_co = d_co + np.einsum("pit,pit->it", blocks.b_co, blocks.b_co, dtype=np.float64)
        d_co = d_co - (b_cc_d.T @ b_oo_d)
        parts.append(d_co.ravel())

    if n_o > 0 and n_v > 0:
        d_ov = np.diag(blocks.fa_vv)[None, :] - np.diag(blocks.fa_oo)[:, None]
        d_ov = d_ov + np.einsum("pta,pta->ta", blocks.b_ov, blocks.b_ov, dtype=np.float64)
        d_ov = d_ov - (b_oo_d.T @ b_vv_d)
        parts.append(d_ov.ravel())

    if n_c > 0 and n_v > 0:
        k_cv_diag = b_cc_d.T @ b_vv_d
        d_s = np.diag(blocks.fc_vv)[None, :] - np.diag(blocks.fc_cc)[:, None]
        d_s = d_s + 2.0 * np.einsum("pia,pia->ia", blocks.b_cv, blocks.b_cv, dtype=np.float64)
        d_s = d_s - k_cv_diag
        parts.append(d_s.ravel())

        if blocks.has_cvt:
            f_v_t = np.diag(blocks.fc_vv) + inv_2s * np.diag(blocks.ko_vv)
            f_c_t = np.diag(blocks.fc_cc) - inv_2s * np.diag(blocks.ko_cc)
            d_t = f_v_t[None, :] - f_c_t[:, None] - k_cv_diag
            parts.append(d_t.ravel())

    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)


def _unpack_rocis_vector(
    vec: np.ndarray,
    blocks: _ROCISBlocks,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_c, n_o, n_v = blocks.n_c, blocks.n_o, blocks.n_v
    n_co = n_c * n_o
    n_ov = n_o * n_v
    n_cv = n_c * n_v
    o1 = n_co
    o2 = o1 + n_ov
    o3 = o2 + n_cv
    x_co = vec[:o1].reshape(n_c, n_o)
    x_ov = vec[o1:o2].reshape(n_o, n_v)
    x_s = vec[o2:o3].reshape(n_c, n_v)
    x_t = vec[o3:].reshape(n_c, n_v) if blocks.has_cvt else np.empty((0, 0), dtype=np.float64)
    return x_co, x_ov, x_s, x_t


def _pack_rocis_vector(
    sig_co: np.ndarray,
    sig_ov: np.ndarray,
    sig_s: np.ndarray,
    sig_t: np.ndarray,
    blocks: _ROCISBlocks,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    if blocks.n_c > 0 and blocks.n_o > 0:
        parts.append(sig_co.ravel())
    if blocks.n_o > 0 and blocks.n_v > 0:
        parts.append(sig_ov.ravel())
    if blocks.n_c > 0 and blocks.n_v > 0:
        parts.append(sig_s.ravel())
        if blocks.has_cvt:
            parts.append(sig_t.ravel())
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)


def _rocis_fock_matvec(
    blocks: _ROCISBlocks,
    x_co: np.ndarray,
    x_ov: np.ndarray,
    x_s: np.ndarray,
    x_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact float64 one-body Fock contributions across all ROCIS blocks."""

    n_c, n_o, n_v = blocks.n_c, blocks.n_o, blocks.n_v
    s2 = 1.0 / math.sqrt(2.0)
    gamma, eta, inv_2s = _rocis_spin_couplings(n_o)

    sig_co = np.zeros((n_c, n_o), dtype=np.float64)
    sig_ov = np.zeros((n_o, n_v), dtype=np.float64)
    sig_s = np.zeros((n_c, n_v), dtype=np.float64)
    sig_t = np.zeros((n_c, n_v), dtype=np.float64) if blocks.has_cvt else np.empty((0, 0))

    if n_c > 0 and n_o > 0:
        sig_co += (x_co @ blocks.fb_oo) - (blocks.fb_cc @ x_co)
        if n_v > 0:
            y1 = s2 * x_s + gamma * x_t if blocks.has_cvt else s2 * x_s
            sig_co += y1 @ blocks.fb_ov.T

    if n_o > 0 and n_v > 0:
        sig_ov += (x_ov @ blocks.fa_vv) - (blocks.fa_oo @ x_ov)
        if n_c > 0:
            y2 = (-s2 * x_s + gamma * x_t) if blocks.has_cvt else (-s2 * x_s)
            sig_ov += blocks.fa_co.T @ y2

    if n_c > 0 and n_v > 0:
        sig_s += (x_s @ blocks.fc_vv) - (blocks.fc_cc @ x_s)
        if n_o > 0:
            sig_s += s2 * (x_co @ blocks.fb_ov)
            sig_s -= s2 * (blocks.fa_co @ x_ov)
        if blocks.has_cvt:
            sig_s += eta * ((x_t @ blocks.ko_vv) - (blocks.ko_cc @ x_t))
            f_v_t = blocks.fc_vv + inv_2s * blocks.ko_vv
            f_c_t = blocks.fc_cc - inv_2s * blocks.ko_cc
            sig_t += (x_t @ f_v_t) - (f_c_t @ x_t)
            sig_t += gamma * (x_co @ blocks.fb_ov)
            sig_t += gamma * (blocks.fa_co @ x_ov)
            sig_t += eta * ((x_s @ blocks.ko_vv) - (blocks.ko_cc @ x_s))

    return sig_co, sig_ov, sig_s, sig_t


class _ROCISCPUOperator:
    """Matrix-free float64 CPU operator for spin-adapted RI-ROCIS."""

    def __init__(
        self,
        blocks: _ROCISBlocks,
        *,
        chunk_cap_bytes: int = _ROCIS_HOST_CHUNK_CAP_BYTES,
    ) -> None:
        self.blocks = blocks
        n_c, n_o, n_v, n_aux = blocks.n_c, blocks.n_o, blocks.n_v, blocks.n_aux
        bytes_per_p = max(1, 8 * (2 * n_c * n_o + 2 * n_o * n_v + 3 * n_c * n_v))
        self.p_blk = max(1, min(n_aux, chunk_cap_bytes // bytes_per_p))
        # Exchange also keeps the transposed open-open factor for this slab.
        scratch = min(n_aux, self.p_blk) * (2 * bytes_per_p + 8 * n_o**2)
        _admission.admit(additional_bytes=scratch)

    def diag(self) -> np.ndarray:
        return _rocis_diag_from_blocks(self.blocks)

    def matvec(self, vec: np.ndarray) -> np.ndarray:
        blk = self.blocks
        n_c, n_o, n_v, n_aux = blk.n_c, blk.n_o, blk.n_v, blk.n_aux
        n_co = n_c * n_o
        n_ov = n_o * n_v
        n_cv = n_c * n_v
        sqrt2 = math.sqrt(2.0)
        s2 = 1.0 / sqrt2
        gamma, _, _ = _rocis_spin_couplings(n_o)

        x_co, x_ov, x_s, x_t = _unpack_rocis_vector(vec, blk)
        sig_co, sig_ov, sig_s, sig_t = _rocis_fock_matvec(blk, x_co, x_ov, x_s, x_t)

        # Coulomb contraction through one shared auxiliary vector v_q.
        v_q = np.zeros(n_aux, dtype=np.float64)
        if n_co > 0:
            v_q += blk.b_co.reshape(n_aux, n_co) @ x_co.ravel()
        if n_ov > 0:
            v_q += blk.b_ov.reshape(n_aux, n_ov) @ x_ov.ravel()
        if n_cv > 0:
            v_q += sqrt2 * (blk.b_cv.reshape(n_aux, n_cv) @ x_s.ravel())

        if n_co > 0:
            sig_co += (v_q @ blk.b_co.reshape(n_aux, n_co)).reshape(n_c, n_o)
        if n_ov > 0:
            sig_ov += (v_q @ blk.b_ov.reshape(n_aux, n_ov)).reshape(n_o, n_v)
        if n_cv > 0:
            sig_s += (sqrt2 * (v_q @ blk.b_cv.reshape(n_aux, n_cv))).reshape(n_c, n_v)

        y2 = (
            (-s2 * x_s + gamma * x_t)
            if blk.has_cvt
            else (-s2 * x_s if (n_cv > 0 and n_o > 0) else np.empty((0, 0), dtype=np.float64))
        )

        # Exchange contractions slabbed along auxiliary index P within host memory cap.
        for p0 in range(0, n_aux, self.p_blk):
            p1 = min(n_aux, p0 + self.p_blk)
            bp = p1 - p0

            if n_co > 0:
                bcc_s = blk.b_cc[p0:p1]
                m_co = (bcc_s.reshape(bp * n_c, n_c) @ x_co).reshape(bp, n_c, n_o)
                m_co_i_pu = np.ascontiguousarray(np.swapaxes(m_co, 0, 1)).reshape(n_c, bp * n_o)
                sig_co -= m_co_i_pu @ blk.b_oo[p0:p1].reshape(bp * n_o, n_o)
                if n_cv > 0:
                    g_co = m_co_i_pu @ blk.b_ov[p0:p1].reshape(bp * n_o, n_v)
                    sig_s -= s2 * g_co
                    if blk.has_cvt:
                        sig_t -= gamma * g_co

            if n_ov > 0:
                bvv_s = blk.b_vv[p0:p1]
                bvv_xov_t = (bvv_s.reshape(bp * n_v, n_v) @ x_ov.T).reshape(bp, n_v, n_o)
                r_ov = np.ascontiguousarray(np.swapaxes(bvv_xov_t, 1, 2)).reshape(bp * n_o, n_v)
                boo_t_pu = np.ascontiguousarray(np.swapaxes(blk.b_oo[p0:p1], 0, 1)).reshape(
                    n_o, bp * n_o
                )
                sig_ov -= boo_t_pu @ r_ov
                if n_cv > 0:
                    bco_i_pu = np.ascontiguousarray(np.swapaxes(blk.b_co[p0:p1], 0, 1)).reshape(
                        n_c, bp * n_o
                    )
                    g_ov = bco_i_pu @ r_ov
                    sig_s -= s2 * g_ov
                    if blk.has_cvt:
                        sig_t += gamma * g_ov

            if n_cv > 0:
                bcc_s = blk.b_cc[p0:p1]
                bvv_2d = blk.b_vv[p0:p1].reshape(bp * n_v, n_v)
                m_s = (bcc_s.reshape(bp * n_c, n_c) @ x_s).reshape(bp, n_c, n_v)
                m_s_i_pb = np.ascontiguousarray(np.swapaxes(m_s, 0, 1)).reshape(n_c, bp * n_v)
                sig_s -= m_s_i_pb @ bvv_2d

                if blk.has_cvt:
                    m_t = (bcc_s.reshape(bp * n_c, n_c) @ x_t).reshape(bp, n_c, n_v)
                    m_t_i_pb = np.ascontiguousarray(np.swapaxes(m_t, 0, 1)).reshape(n_c, bp * n_v)
                    sig_t -= m_t_i_pb @ bvv_2d
                else:
                    m_t_i_pb = None

                if n_o > 0:
                    m_y1 = (
                        s2 * m_s_i_pb + gamma * m_t_i_pb
                        if m_t_i_pb is not None
                        else s2 * m_s_i_pb
                    )
                    bov_t_pb = np.ascontiguousarray(np.swapaxes(blk.b_ov[p0:p1], 0, 1)).reshape(
                        n_o, bp * n_v
                    )
                    sig_co -= m_y1 @ bov_t_pb.T

                    bco_pt_j = np.ascontiguousarray(np.swapaxes(blk.b_co[p0:p1], 1, 2)).reshape(
                        bp * n_o, n_c
                    )
                    n2 = (bco_pt_j @ y2).reshape(bp, n_o, n_v)
                    n2_t_pb = np.ascontiguousarray(np.swapaxes(n2, 0, 1)).reshape(n_o, bp * n_v)
                    sig_ov += n2_t_pb @ bvv_2d

        return _pack_rocis_vector(sig_co, sig_ov, sig_s, sig_t, blk)


class _ROCISMetalOperator:
    """Metal FP32 matrix-free RI-ROCIS operator with float64 host accumulation."""

    def __init__(
        self,
        blocks: _ROCISBlocks,
        *,
        chunk_cap_bytes: int = _ROCIS_HOST_CHUNK_CAP_BYTES,
    ) -> None:
        self.blocks = blocks
        n_c, n_o, n_v, n_aux = blocks.n_c, blocks.n_o, blocks.n_v, blocks.n_aux
        total_b_bytes = 4 * n_aux * (
            n_c * n_c + n_c * n_o + n_c * n_v + n_o * n_o + n_o * n_v + n_v * n_v
        )
        self._resident = total_b_bytes <= _ROCIS_METAL_RESIDENT_CAP_BYTES
        bytes_per_p = max(
            1,
            4
            * (
                n_c * n_c
                + n_o * n_o
                + n_v * n_v
                + 3 * n_c * n_o
                + 3 * n_o * n_v
                + 4 * n_c * n_v
            ),
        )
        self.p_blk = max(1, min(n_aux, chunk_cap_bytes // bytes_per_p))

        # Resident buffers are shared by the contractions. The serial slab
        # also holds reordered intermediates even when input factors are resident.
        scratch = 4 * min(n_aux, self.p_blk) * (
            n_c**2 + n_o**2 + n_v**2 + 3 * n_c * n_o + 3 * n_o * n_v + 4 * n_c * n_v
        )
        _admission.admit(additional_bytes=(total_b_bytes if self._resident else 0) + scratch)

        self._b_cc_gpu: mx.array | None = None
        self._b_co_gpu: mx.array | None = None
        self._b_cv_gpu: mx.array | None = None
        self._b_oo_gpu: mx.array | None = None
        self._b_ov_gpu: mx.array | None = None
        self._b_vv_gpu: mx.array | None = None

        if self._resident and n_aux > 0:
            with bounded_qc_allocator(), mx.stream(mx.gpu):
                to_eval: list[mx.array] = []
                if blocks.b_cc.size > 0:
                    self._b_cc_gpu = mx.array(
                        np.ascontiguousarray(blocks.b_cc, dtype=np.float32), dtype=mx.float32
                    )
                    to_eval.append(self._b_cc_gpu)
                if blocks.b_co.size > 0:
                    self._b_co_gpu = mx.array(
                        np.ascontiguousarray(blocks.b_co, dtype=np.float32), dtype=mx.float32
                    )
                    to_eval.append(self._b_co_gpu)
                if blocks.b_cv.size > 0:
                    self._b_cv_gpu = mx.array(
                        np.ascontiguousarray(blocks.b_cv, dtype=np.float32), dtype=mx.float32
                    )
                    to_eval.append(self._b_cv_gpu)
                if blocks.b_oo.size > 0:
                    self._b_oo_gpu = mx.array(
                        np.ascontiguousarray(blocks.b_oo, dtype=np.float32), dtype=mx.float32
                    )
                    to_eval.append(self._b_oo_gpu)
                if blocks.b_ov.size > 0:
                    self._b_ov_gpu = mx.array(
                        np.ascontiguousarray(blocks.b_ov, dtype=np.float32), dtype=mx.float32
                    )
                    to_eval.append(self._b_ov_gpu)
                if blocks.b_vv.size > 0:
                    self._b_vv_gpu = mx.array(
                        np.ascontiguousarray(blocks.b_vv, dtype=np.float32), dtype=mx.float32
                    )
                    to_eval.append(self._b_vv_gpu)
                if to_eval:
                    mx.eval(*to_eval)

    def close(self) -> None:
        self._b_cc_gpu = None
        self._b_co_gpu = None
        self._b_cv_gpu = None
        self._b_oo_gpu = None
        self._b_ov_gpu = None
        self._b_vv_gpu = None

    def __enter__(self) -> _ROCISMetalOperator:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()

    def diag(self) -> np.ndarray:
        return _rocis_diag_from_blocks(self.blocks)

    def _get_slab(
        self,
        gpu_arr: mx.array | None,
        host_arr: np.ndarray,
        p0: int,
        p1: int,
    ) -> mx.array:
        if gpu_arr is not None:
            return gpu_arr[p0:p1]
        return mx.array(np.ascontiguousarray(host_arr[p0:p1], dtype=np.float32), dtype=mx.float32)

    def matvec(self, vec: np.ndarray) -> np.ndarray:
        blk = self.blocks
        n_c, n_o, n_v, n_aux = blk.n_c, blk.n_o, blk.n_v, blk.n_aux
        n_co = n_c * n_o
        n_ov = n_o * n_v
        n_cv = n_c * n_v
        sqrt2 = math.sqrt(2.0)
        s2 = 1.0 / sqrt2
        gamma, _, _ = _rocis_spin_couplings(n_o)

        x_co, x_ov, x_s, x_t = _unpack_rocis_vector(vec, blk)
        sig_co, sig_ov, sig_s, sig_t = _rocis_fock_matvec(blk, x_co, x_ov, x_s, x_t)
        y2 = (
            (-s2 * x_s + gamma * x_t)
            if blk.has_cvt
            else (-s2 * x_s if (n_cv > 0 and n_o > 0) else np.empty((0, 0), dtype=np.float64))
        )

        with bounded_qc_allocator(), mx.stream(mx.gpu):
            x_co_g = (
                mx.array(np.ascontiguousarray(x_co, dtype=np.float32), dtype=mx.float32)
                if n_co > 0
                else None
            )
            x_ov_g = (
                mx.array(np.ascontiguousarray(x_ov, dtype=np.float32), dtype=mx.float32)
                if n_ov > 0
                else None
            )
            x_s_g = (
                mx.array(np.ascontiguousarray(x_s, dtype=np.float32), dtype=mx.float32)
                if n_cv > 0
                else None
            )
            x_t_g = (
                mx.array(np.ascontiguousarray(x_t, dtype=np.float32), dtype=mx.float32)
                if blk.has_cvt
                else None
            )
            y2_g = (
                mx.array(np.ascontiguousarray(y2, dtype=np.float32), dtype=mx.float32)
                if (n_cv > 0 and n_o > 0)
                else None
            )

            for p0 in range(0, n_aux, self.p_blk):
                p1 = min(n_aux, p0 + self.p_blk)
                bp = p1 - p0

                # Slabbed Coulomb contribution on Metal GPU with float64 host accumulation.
                v_s = mx.zeros((bp, 1), dtype=mx.float32)
                bco_s = self._get_slab(self._b_co_gpu, blk.b_co, p0, p1) if n_co > 0 else None
                bov_s = self._get_slab(self._b_ov_gpu, blk.b_ov, p0, p1) if n_ov > 0 else None
                bcv_s = self._get_slab(self._b_cv_gpu, blk.b_cv, p0, p1) if n_cv > 0 else None

                if bco_s is not None and x_co_g is not None:
                    v_s = v_s + _gpu_gemm_fp32_nn(bco_s.reshape(bp, n_co), x_co_g.reshape(n_co, 1))
                if bov_s is not None and x_ov_g is not None:
                    v_s = v_s + _gpu_gemm_fp32_nn(bov_s.reshape(bp, n_ov), x_ov_g.reshape(n_ov, 1))
                if bcv_s is not None and x_s_g is not None:
                    v_s = v_s + (
                        sqrt2 * _gpu_gemm_fp32_nn(bcv_s.reshape(bp, n_cv), x_s_g.reshape(n_cv, 1))
                    )

                v_row = mx.contiguous(mx.swapaxes(v_s, 0, 1))
                if bco_s is not None:
                    j_co = _gpu_gemm_fp32_nn(v_row, bco_s.reshape(bp, n_co)).reshape(n_c, n_o)
                    mx.eval(j_co)
                    sig_co += np.asarray(j_co, dtype=np.float64)
                    del j_co
                if bov_s is not None:
                    j_ov = _gpu_gemm_fp32_nn(v_row, bov_s.reshape(bp, n_ov)).reshape(n_o, n_v)
                    mx.eval(j_ov)
                    sig_ov += np.asarray(j_ov, dtype=np.float64)
                    del j_ov
                if bcv_s is not None:
                    j_s = _gpu_gemm_fp32_nn(v_row, bcv_s.reshape(bp, n_cv)).reshape(n_c, n_v)
                    mx.eval(j_s)
                    sig_s += sqrt2 * np.asarray(j_s, dtype=np.float64)
                    del j_s
                del v_s, v_row, bcv_s

                # Slabbed exchange contractions on Metal GPU with float64 host accumulation.
                bcc_s = (
                    self._get_slab(self._b_cc_gpu, blk.b_cc, p0, p1)
                    if (n_c > 0 and (n_o > 0 or n_v > 0))
                    else None
                )
                boo_s = (
                    self._get_slab(self._b_oo_gpu, blk.b_oo, p0, p1)
                    if (n_o > 0 and (n_c > 0 or n_v > 0))
                    else None
                )
                bvv_s = (
                    self._get_slab(self._b_vv_gpu, blk.b_vv, p0, p1)
                    if (n_v > 0 and (n_c > 0 or n_o > 0))
                    else None
                )

                if n_co > 0 and bcc_s is not None and boo_s is not None and x_co_g is not None:
                    m_co_2d = _gpu_gemm_fp32_nn(bcc_s.reshape(bp * n_c, n_c), x_co_g)
                    m_co_i_pu = mx.contiguous(
                        mx.swapaxes(m_co_2d.reshape(bp, n_c, n_o), 0, 1).reshape(n_c, bp * n_o)
                    )
                    k_co_co = _gpu_gemm_fp32_nn(m_co_i_pu, boo_s.reshape(bp * n_o, n_o))
                    mx.eval(k_co_co)
                    sig_co -= np.asarray(k_co_co, dtype=np.float64)
                    del k_co_co
                    if n_cv > 0 and bov_s is not None:
                        g_co = _gpu_gemm_fp32_nn(m_co_i_pu, bov_s.reshape(bp * n_o, n_v))
                        mx.eval(g_co)
                        g_co_h = np.asarray(g_co, dtype=np.float64)
                        sig_s -= s2 * g_co_h
                        if blk.has_cvt:
                            sig_t -= gamma * g_co_h
                        del g_co
                    del m_co_2d, m_co_i_pu

                if n_ov > 0 and boo_s is not None and bvv_s is not None and x_ov_g is not None:
                    bvv_xov_t = _gpu_gemm_fp32_nt(bvv_s.reshape(bp * n_v, n_v), x_ov_g)
                    r_ov_pu_a = mx.contiguous(
                        mx.swapaxes(bvv_xov_t.reshape(bp, n_v, n_o), 1, 2).reshape(bp * n_o, n_v)
                    )
                    boo_t_pu = mx.contiguous(mx.swapaxes(boo_s, 0, 1).reshape(n_o, bp * n_o))
                    k_ov_ov = _gpu_gemm_fp32_nn(boo_t_pu, r_ov_pu_a)
                    mx.eval(k_ov_ov)
                    sig_ov -= np.asarray(k_ov_ov, dtype=np.float64)
                    del k_ov_ov, boo_t_pu
                    if n_cv > 0 and bco_s is not None:
                        bco_i_pu = mx.contiguous(mx.swapaxes(bco_s, 0, 1).reshape(n_c, bp * n_o))
                        g_ov = _gpu_gemm_fp32_nn(bco_i_pu, r_ov_pu_a)
                        mx.eval(g_ov)
                        g_ov_h = np.asarray(g_ov, dtype=np.float64)
                        sig_s -= s2 * g_ov_h
                        if blk.has_cvt:
                            sig_t += gamma * g_ov_h
                        del g_ov, bco_i_pu
                    del bvv_xov_t, r_ov_pu_a

                if n_cv > 0 and bcc_s is not None and bvv_s is not None and x_s_g is not None:
                    bvv_2d = bvv_s.reshape(bp * n_v, n_v)
                    m_s_2d = _gpu_gemm_fp32_nn(bcc_s.reshape(bp * n_c, n_c), x_s_g)
                    m_s_i_pb = mx.contiguous(
                        mx.swapaxes(m_s_2d.reshape(bp, n_c, n_v), 0, 1).reshape(n_c, bp * n_v)
                    )
                    k_s = _gpu_gemm_fp32_nn(m_s_i_pb, bvv_2d)
                    mx.eval(k_s)
                    sig_s -= np.asarray(k_s, dtype=np.float64)
                    del m_s_2d, k_s

                    m_t_i_pb: mx.array | None = None
                    if blk.has_cvt and x_t_g is not None:
                        m_t_2d = _gpu_gemm_fp32_nn(bcc_s.reshape(bp * n_c, n_c), x_t_g)
                        m_t_i_pb = mx.contiguous(
                            mx.swapaxes(m_t_2d.reshape(bp, n_c, n_v), 0, 1).reshape(n_c, bp * n_v)
                        )
                        k_t = _gpu_gemm_fp32_nn(m_t_i_pb, bvv_2d)
                        mx.eval(k_t)
                        sig_t -= np.asarray(k_t, dtype=np.float64)
                        del m_t_2d, k_t

                    if n_o > 0 and bov_s is not None and bco_s is not None and y2_g is not None:
                        m_y1 = mx.contiguous(
                            s2 * m_s_i_pb + gamma * m_t_i_pb
                            if m_t_i_pb is not None
                            else s2 * m_s_i_pb
                        )
                        bov_t_pb = mx.contiguous(mx.swapaxes(bov_s, 0, 1).reshape(n_o, bp * n_v))
                        k_co_cv = _gpu_gemm_fp32_nt(m_y1, bov_t_pb)
                        mx.eval(k_co_cv)
                        sig_co -= np.asarray(k_co_cv, dtype=np.float64)
                        del m_y1, bov_t_pb, k_co_cv

                        bco_pt_j = mx.contiguous(mx.swapaxes(bco_s, 1, 2).reshape(bp * n_o, n_c))
                        n2_2d = _gpu_gemm_fp32_nn(bco_pt_j, y2_g)
                        n2_t_pb = mx.contiguous(
                            mx.swapaxes(n2_2d.reshape(bp, n_o, n_v), 0, 1).reshape(n_o, bp * n_v)
                        )
                        k_ov_cv = _gpu_gemm_fp32_nn(n2_t_pb, bvv_2d)
                        mx.eval(k_ov_cv)
                        sig_ov += np.asarray(k_ov_cv, dtype=np.float64)
                        del bco_pt_j, n2_2d, n2_t_pb, k_ov_cv

                    del m_s_i_pb, m_t_i_pb, bvv_2d

                del bco_s, bov_s, bcc_s, boo_s, bvv_s

            del x_co_g, x_ov_g, x_s_g, x_t_g, y2_g

        return _pack_rocis_vector(sig_co, sig_ov, sig_s, sig_t, blk)


def _compute_rocis_transition_dipoles(
    amplitudes: np.ndarray,
    energies_ha: np.ndarray,
    blocks: _ROCISBlocks,
    dipole_ao: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute electric transition dipoles ``<0 | r | Psi_k>`` and oscillator strengths."""

    if dipole_ao is None:
        return None, None
    n_roots = int(amplitudes.shape[0])
    n_c, n_o, n_v = blocks.n_c, blocks.n_o, blocks.n_v
    n_co = n_c * n_o
    n_ov = n_o * n_v
    n_cv = n_c * n_v
    o1 = n_co
    o2 = o1 + n_ov
    o3 = o2 + n_cv

    tdips = np.zeros((n_roots, 3), dtype=np.float64)
    if n_co > 0:
        r_co = _transform_dipole_ao_ov(dipole_ao, blocks.c_c, blocks.c_o)
        amps_co = amplitudes[:, :o1].reshape(n_roots, n_c, n_o)
        tdips += np.einsum("nit,xit->nx", amps_co, r_co)
    if n_ov > 0:
        r_ov = _transform_dipole_ao_ov(dipole_ao, blocks.c_o, blocks.c_v)
        amps_ov = amplitudes[:, o1:o2].reshape(n_roots, n_o, n_v)
        tdips += np.einsum("nta,xta->nx", amps_ov, r_ov)
    if n_cv > 0:
        r_cv = _transform_dipole_ao_ov(dipole_ao, blocks.c_c, blocks.c_v)
        amps_s = amplitudes[:, o2:o3].reshape(n_roots, n_c, n_v)
        tdips += math.sqrt(2.0) * np.einsum("nia,xia->nx", amps_s, r_cv)
    # The triplet-coupled C -> V channel carries zero electric dipole moment from |0>.

    osc = (2.0 / 3.0) * energies_ha * np.sum(tdips * tdips, axis=1)
    return tdips, osc


def _canonicalize_eigenvectors(evecs: np.ndarray) -> np.ndarray:
    """Normalize eigenvector columns and fix the largest-magnitude entry positive."""

    out = np.array(evecs, dtype=np.float64, copy=True, order="C")
    for k in range(out.shape[1]):
        col = out[:, k]
        nrm = float(np.linalg.norm(col))
        if nrm > 0.0:
            col /= nrm
        if col.size > 0:
            idx = int(np.argmax(np.abs(col)))
            if col[idx] < 0.0:
                col *= -1.0
        out[:, k] = col
    return out


def _compute_subspace_weights(amplitudes: np.ndarray, blocks: _ROCISBlocks) -> np.ndarray:
    n_roots = int(amplitudes.shape[0])
    n_co = blocks.n_c * blocks.n_o
    n_ov = blocks.n_o * blocks.n_v
    n_cv = blocks.n_c * blocks.n_v
    o1 = n_co
    o2 = o1 + n_ov
    o3 = o2 + n_cv

    weights = np.zeros((n_roots, 4), dtype=np.float64)
    if n_co > 0:
        a_co = amplitudes[:, :o1]
        weights[:, 0] = np.sum(a_co * a_co, axis=1)
    if n_ov > 0:
        a_ov = amplitudes[:, o1:o2]
        weights[:, 1] = np.sum(a_ov * a_ov, axis=1)
    if n_cv > 0:
        a_s = amplitudes[:, o2:o3]
        weights[:, 2] = np.sum(a_s * a_s, axis=1)
        if blocks.has_cvt:
            a_t = amplitudes[:, o3:]
            weights[:, 3] = np.sum(a_t * a_t, axis=1)
    return weights


def run_ri_rocis(
    rohf_result: ROHFResult,
    integrals: RIIntegrals,
    *,
    basis: BasisSet | None = None,
    dipole_ao: np.ndarray | None = None,
    n_roots: int = 4,
    n_frozen: int = 0,
    include_cv_triplet: bool = True,
    tol: float = 1e-8,
    max_iter: int = 200,
    backend: ROCISBackend = "cpu",
    allow_unstable_reference: bool = False,
) -> ROCISResult:
    """Compute spin-pure restricted open-shell RI-ROCIS excited states.

    Constructs the exact orthonormal spin-adapted ``M_S = +S``, total-spin
    ``S = n_open / 2`` excitation basis across the ``CO``, ``OV``, singlet
    ``CV_S``, and (when ``n_open >= 1`` and ``include_cv_triplet`` is ``True``)
    triplet-coupled ``CV_T`` channels. Matrix-vector contractions retain full
    non-diagonal MO alpha and beta Fock blocks and evaluate density-fitted RI
    two-electron contractions in memory-bounded ``P``-slabs without forming
    four-index integral tensors.

    Args:
        rohf_result: Converged `ROHFResult` reference wavefunction.
        integrals: Matching `RIIntegrals` container for ``rohf_result``.
        basis: Optional orbital `BasisSet` used to evaluate AO electric dipole
            integrals for transition dipoles and oscillator strengths.
        dipole_ao: Optional precomputed symmetric AO electric dipole tensor of
            shape ``(3, n_ao, n_ao)`` in atomic units. Overrides ``basis`` for
            dipole evaluation when both are given.
        n_roots: Number of lowest spin-pure excited states to solve. Defaults
            to ``4``.
        n_frozen: Number of lowest doubly occupied core orbitals to freeze
            (``0 <= n_frozen <= rohf_result.n_closed``). Defaults to ``0``.
        include_cv_triplet: Whether to include the spin-conserving triplet
            ``C -> V`` channel (with open-shell spin-flip coupling) when
            ``rohf_result.n_open >= 1``. Defaults to ``True``.
        tol: Davidson Euclidean residual norm tolerance. Defaults to ``1e-8``.
            Floored at ``1e-6`` when executing on Metal FP32.
        max_iter: Maximum number of Davidson iterations. Defaults to ``200``.
        backend: Execution backend for RI contractions, ``"cpu"`` (default
            float64 reference) or ``"mlx_fp32"`` (Metal FP32 contractions with
            float64 host accumulation and clean CPU fallback if Metal is
            unavailable).
        allow_unstable_reference: Whether to return roots that lie at or below the
            ROHF reference instead of raising. The result then reports
            ``reference_stable_in_subspace=False``. Defaults to ``False``.

    Returns:
        Frozen `ROCISResult` with exact ``<S^2> == S(S + 1)`` for every root,
        excitation energies, normalized spin-adapted amplitudes, per-channel
        subspace weights, and optional electric transition dipoles and
        oscillator strengths.

    Raises:
        ValueError: If ``rohf_result`` is unconverged or inconsistent with
            ``integrals``, if ``n_frozen``, ``n_roots``, ``tol``, ``max_iter``,
            ``include_cv_triplet``, ``basis``, ``dipole_ao``, or ``backend``
            are invalid, or if the active spin-adapted excitation space is
            empty.
            A lowest root at or below ``1e-6`` Hartree also raises unless
            ``allow_unstable_reference`` is ``True``.
    """

    if not isinstance(rohf_result, ROHFResult):
        msg = f"rohf_result must be an ROHFResult, got {type(rohf_result).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals, got {type(integrals).__name__}"
        raise ValueError(msg)
    if not rohf_result.converged:
        msg = "RI-ROCIS requires a converged ROHFResult"
        raise ValueError(msg)
    if basis is not None and not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet or None, got {type(basis).__name__}"
        raise ValueError(msg)

    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    n_req = _require_pos_int(n_roots, "n_roots")
    inc_cvt = _require_bool(include_cv_triplet, "include_cv_triplet")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    backend_req = _validate_rocis_backend(backend)
    allow_unstable = _require_bool(allow_unstable_reference, "allow_unstable_reference")

    n_ao = int(rohf_result.mo_coefficients.shape[0])
    if integrals.n_ao != n_ao:
        msg = f"integrals.n_ao ({integrals.n_ao}) does not match rohf_result AO count ({n_ao})"
        raise ValueError(msg)
    if integrals.n_electrons != rohf_result.n_alpha + rohf_result.n_beta:
        msg = (
            f"integrals.n_electrons ({integrals.n_electrons}) does not match "
            f"rohf_result electron count ({rohf_result.n_alpha + rohf_result.n_beta})"
        )
        raise ValueError(msg)

    validate_scf_integrals_pair(
        rohf_result,
        integrals,
        basis=basis,
        check_aux_basis=True,
        context="rohf_result",
    )

    if n_frz > rohf_result.n_closed:
        msg = f"n_frozen ({n_frz}) must lie in [0, rohf_result.n_closed ({rohf_result.n_closed})]"
        raise ValueError(msg)

    n_c = rohf_result.n_closed - n_frz
    n_o = rohf_result.n_open
    n_v = rohf_result.n_mo - rohf_result.n_closed - n_o
    has_cvt = bool(inc_cvt and n_o >= 1 and n_c > 0 and n_v > 0)
    n_dim = n_c * n_o + n_o * n_v + n_c * n_v + (n_c * n_v if has_cvt else 0)
    if n_dim < 1:
        msg = (
            "active ROCIS excitation space is empty "
            f"(n_closed_active={n_c}, n_open={n_o}, n_virt={n_v})"
        )
        raise ValueError(msg)
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds ROCIS dimension ({n_dim})"
        raise ValueError(msg)

    resolved_backend = _resolve_rocis_backend(backend_req)
    blocks = _build_rocis_blocks(
        rohf_result,
        integrals.b_tensor,
        n_frozen=n_frz,
        include_cv_triplet=inc_cvt,
        backend=resolved_backend,
    )

    if resolved_backend == "mlx_fp32":
        metal_tol = max(tol_val, _METAL_FP32_DAVIDSON_TOL_FLOOR)
        with _ROCISMetalOperator(blocks) as metal_op:
            diag = metal_op.diag()
            evals, evecs, converged, iters = davidson_eigensolver(
                metal_op.matvec,
                diag,
                n_req,
                tol=metal_tol,
                max_iter=max_it,
                antisymmetry_tol=_METAL_FP32_ANTISYMMETRY_TOL,
            )
            evecs = _canonicalize_eigenvectors(evecs)
            max_res = 0.0
            for k in range(n_req):
                vec_k = evecs[:, k]
                res_norm = float(np.linalg.norm(metal_op.matvec(vec_k) - float(evals[k]) * vec_k))
                if res_norm > max_res:
                    max_res = res_norm
    else:
        cpu_op = _ROCISCPUOperator(blocks)
        diag = cpu_op.diag()
        evals, evecs, converged, iters = davidson_eigensolver(
            cpu_op.matvec,
            diag,
            n_req,
            tol=tol_val,
            max_iter=max_it,
        )
        evecs = _canonicalize_eigenvectors(evecs)
        max_res = 0.0
        for k in range(n_req):
            vec_k = evecs[:, k]
            res_norm = float(np.linalg.norm(cpu_op.matvec(vec_k) - float(evals[k]) * vec_k))
            if res_norm > max_res:
                max_res = res_norm

    if not allow_unstable:
        require_stable_reference(evals, "RI-ROCIS", "ROHF")

    amplitudes = np.ascontiguousarray(evecs.T, dtype=np.float64)
    weights = _compute_subspace_weights(amplitudes, blocks)
    e_ev, wl_nm = _energies_to_ev_and_nm(evals)
    dip_ao = _resolve_dipole_ao(n_ao, basis, dipole_ao)
    tdips, osc = _compute_rocis_transition_dipoles(amplitudes, evals, blocks, dip_ao)

    e0 = float(rohf_result.total_energy)
    exact_s2 = 0.25 * float(n_o) * float(n_o + 2)
    s2_arr = np.full((n_req,), exact_s2, dtype=np.float64)

    return ROCISResult(
        ground_energy=e0,
        excitation_energies=evals,
        excitation_energies_ev=e_ev,
        total_energies=e0 + evals,
        wavelengths_nm=wl_nm,
        amplitudes=amplitudes,
        subspace_weights=weights,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        s_squared=s2_arr,
        spin=n_o,
        multiplicity=n_o + 1,
        n_closed_active=n_c,
        n_open=n_o,
        n_virt=n_v,
        n_frozen=n_frz,
        converged=converged,
        iterations=iters,
        max_residual=max_res,
        backend_used=resolved_backend,
        reference_stability=rohf_result.stability,
    )


def evaluate_triplet_nir_response(
    rocis_result: ROCISResult,
    *,
    nir_cutoff_nm: float = 700.0,
    bright_oscillator_floor: float = 1e-4,
    probe_wavelength_nm: float = 830.0,
    fwhm_ev: float = 0.25,
    refractive_index: float = 1.333,
    lineshape: Literal["gaussian", "lorentzian"] = "gaussian",
    local_field: Literal["strickler_berg", "none", "lorentz"] = "strickler_berg",
) -> TripletNIRDiagnostic:
    """Evaluate triplet ``T1 -> Tn`` near-infrared bright roots and fixed-probe absorption.

    Keeps bright near-infrared root detection strictly above ``nir_cutoff_nm``
    separate from the broadened fixed-wavelength absorption cross section at
    ``probe_wavelength_nm`` evaluated through `evaluate_spectrum_at_protocol`.

    Args:
        rocis_result: Triplet `ROCISResult` (``multiplicity == 3``) with
            computed ``oscillator_strengths`` and strictly positive excitation
            energies.
        nir_cutoff_nm: Wavelength cutoff in nanometers for near-infrared root
            detection (strictly greater than this cutoff). Defaults to
            ``700.0``.
        bright_oscillator_floor: Oscillator-strength threshold strictly above
            which a near-infrared root counts as bright. Defaults to ``1e-4``.
        probe_wavelength_nm: Fixed experimental laser wavelength in nanometers.
            Defaults to ``830.0``.
        fwhm_ev: Broadening full width at half maximum in eV. Defaults to
            ``0.25``.
        refractive_index: Medium refractive index ``n > 0``. Defaults to
            ``1.333``.
        lineshape: Broadening lineshape, ``"gaussian"`` or ``"lorentzian"``.
            Defaults to ``"gaussian"``.
        local_field: Dielectric local-field convention passed to
            `evaluate_spectrum_at_protocol`. Defaults to ``"strickler_berg"``.

    Returns:
        Frozen `TripletNIRDiagnostic` reporting separate near-infrared
        bright-root detection and fixed-probe broadened cross section.

    Raises:
        ValueError: If ``rocis_result`` is not a triplet `ROCISResult`, lacks
            ``oscillator_strengths``, contains non-positive excitation energies
            or negative oscillator strengths, or if any protocol parameter is
            invalid.
    """

    if not isinstance(rocis_result, ROCISResult):
        msg = f"rocis_result must be a ROCISResult, got {type(rocis_result).__name__}"
        raise ValueError(msg)
    if rocis_result.multiplicity != 3:
        msg = (
            "evaluate_triplet_nir_response requires a triplet ROCISResult "
            f"(multiplicity == 3), got multiplicity={rocis_result.multiplicity}"
        )
        raise ValueError(msg)
    if rocis_result.oscillator_strengths is None:
        msg = (
            "rocis_result must include oscillator_strengths "
            "(pass basis or dipole_ao to run_ri_rocis)"
        )
        raise ValueError(msg)

    cutoff = _require_pos_float(nir_cutoff_nm, "nir_cutoff_nm")
    floor = _require_nonneg_float(bright_oscillator_floor, "bright_oscillator_floor")
    probe_wl = _require_pos_float(probe_wavelength_nm, "probe_wavelength_nm")
    fwhm = _require_pos_float(fwhm_ev, "fwhm_ev")
    n_ref = _require_pos_float(refractive_index, "refractive_index")

    e_ev = rocis_result.excitation_energies_ev
    wl_nm = rocis_result.wavelengths_nm
    osc = rocis_result.oscillator_strengths
    if bool(np.any(e_ev <= 0.0)):
        msg = "evaluate_triplet_nir_response requires strictly positive excitation energies"
        raise ValueError(msg)
    if bool(np.any(osc < 0.0)):
        msg = "evaluate_triplet_nir_response requires nonnegative oscillator strengths"
        raise ValueError(msg)

    summary = evaluate_spectrum_at_protocol(
        e_ev,
        osc,
        probe_wavelength_nm=probe_wl,
        fwhm_ev=fwhm,
        lineshape=lineshape,
        refractive_index=n_ref,
        local_field=local_field,
    )

    nir_mask = np.isfinite(wl_nm) & (wl_nm > cutoff)
    bright_nir_mask = nir_mask & (osc > floor)
    n_nir = int(np.count_nonzero(nir_mask))
    n_bright_nir = int(np.count_nonzero(bright_nir_mask))

    if n_bright_nir > 0:
        bright_indices = np.flatnonzero(bright_nir_mask)
        best_local = int(np.argmax(osc[bright_indices]))
        best_idx = int(bright_indices[best_local])
        has_bright = True
        best_wl: float | None = float(wl_nm[best_idx])
        best_osc: float | None = float(osc[best_idx])
    else:
        has_bright = False
        best_idx = None
        best_wl = None
        best_osc = None

    return TripletNIRDiagnostic(
        nir_cutoff_nm=cutoff,
        bright_oscillator_floor=floor,
        probe_wavelength_nm=probe_wl,
        fwhm_ev=fwhm,
        refractive_index=n_ref,
        has_bright_nir_root=has_bright,
        brightest_nir_root_index=best_idx,
        brightest_nir_wavelength_nm=best_wl,
        brightest_nir_oscillator_strength=best_osc,
        n_nir_roots=n_nir,
        n_bright_nir_roots=n_bright_nir,
        probe_cross_section_cm2=summary.probe_cross_section_cm2,
        probe_molar_extinction=summary.probe_molar_extinction,
        broadened_peak_wavelength_nm=summary.broadened_peak_wavelength_nm,
        broadened_peak_cross_section_cm2=summary.broadened_peak_cross_section_cm2,
        protocol_summary=summary,
    )


def _match_rocis_ucis_roots(
    rohf_result: ROHFResult,
    uhf_result: UHFResult,
    rocis_result: ROCISResult,
    ucis_result: UCISResult,
) -> tuple[tuple[int, ...], tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Match ROCIS and UCIS roots one-to-one by AO singles transition-density overlap."""

    n_c = rocis_result.n_closed_active
    n_o = rocis_result.n_open
    n_v = rocis_result.n_virt
    r_frz = rocis_result.n_frozen
    u_frz = ucis_result.n_frozen

    if r_frz + n_c != rohf_result.n_closed or n_o != rohf_result.n_open:
        msg = "rocis_result orbital counts do not match rohf_result"
        raise ValueError(msg)
    if rohf_result.n_closed + n_o + n_v != rohf_result.n_mo:
        msg = "rocis_result virtual orbital count does not match rohf_result"
        raise ValueError(msg)
    if (
        u_frz + ucis_result.n_alpha_active != uhf_result.n_alpha
        or u_frz + ucis_result.n_beta_active != uhf_result.n_beta
        or uhf_result.n_alpha + ucis_result.n_virt_alpha != uhf_result.n_mo
        or uhf_result.n_beta + ucis_result.n_virt_beta != uhf_result.n_mo
    ):
        msg = "ucis_result orbital counts do not match uhf_result"
        raise ValueError(msg)

    n_co = n_c * n_o
    n_ov = n_o * n_v
    n_cv = n_c * n_v
    expected_without_t = n_co + n_ov + n_cv
    expected_with_t = expected_without_t + n_cv
    n_dim_r = int(rocis_result.amplitudes.shape[1])
    if n_dim_r == expected_with_t and n_o >= 1 and n_cv > 0:
        has_cvt = True
    elif n_dim_r == expected_without_t:
        has_cvt = False
    else:
        msg = (
            f"rocis_result amplitude dimension ({n_dim_r}) is inconsistent with "
            f"active orbital counts (n_c={n_c}, n_o={n_o}, n_v={n_v})"
        )
        raise ValueError(msg)

    n_r = int(rocis_result.excitation_energies.shape[0])
    n_u = int(ucis_result.excitation_energies.shape[0])
    s_val = 0.5 * float(n_o)
    alpha_s = math.sqrt(s_val / (2.0 * (s_val + 1.0))) if n_o >= 1 else 0.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    c_rohf = rohf_result.mo_coefficients
    c_oa_r = c_rohf[:, r_frz : rohf_result.n_closed + n_o]
    c_va_r = c_rohf[:, rohf_result.n_closed + n_o : rohf_result.n_mo]
    c_ob_r = c_rohf[:, r_frz : rohf_result.n_closed]
    c_vb_r = c_rohf[:, rohf_result.n_closed : rohf_result.n_mo]

    c_oa_u = uhf_result.mo_coefficients_alpha[:, u_frz : uhf_result.n_alpha]
    c_va_u = uhf_result.mo_coefficients_alpha[:, uhf_result.n_alpha : uhf_result.n_mo]
    c_ob_u = uhf_result.mo_coefficients_beta[:, u_frz : uhf_result.n_beta]
    c_vb_u = uhf_result.mo_coefficients_beta[:, uhf_result.n_beta : uhf_result.n_mo]

    ovlp = rohf_result.overlap_matrix
    m_oo_a = (c_oa_r.T @ ovlp) @ c_oa_u
    m_vv_a = (c_va_r.T @ ovlp) @ c_va_u
    m_oo_b = (c_ob_r.T @ ovlp) @ c_ob_u
    m_vv_b = (c_vb_r.T @ ovlp) @ c_vb_u

    # Project UCIS singles into the ROHF active MO basis.
    u_a_proj = np.zeros((n_u, n_c + n_o, n_v), dtype=np.float64)
    has_u_alpha = (
        ucis_result.n_alpha_active > 0
        and ucis_result.n_virt_alpha > 0
        and (n_c + n_o) > 0
        and n_v > 0
    )
    if has_u_alpha:
        for idx_u in range(n_u):
            u_a_proj[idx_u] = (m_oo_a @ ucis_result.amplitudes_alpha[idx_u]) @ m_vv_a.T

    u_b_proj = np.zeros((n_u, n_c, n_o + n_v), dtype=np.float64)
    has_u_beta = (
        ucis_result.n_beta_active > 0
        and ucis_result.n_virt_beta > 0
        and n_c > 0
        and (n_o + n_v) > 0
    )
    if has_u_beta:
        for idx_u in range(n_u):
            u_b_proj[idx_u] = (m_oo_b @ ucis_result.amplitudes_beta[idx_u]) @ m_vv_b.T

    # Unpack ROCIS singles components in the ROHF active MO basis.
    o1 = n_co
    o2 = o1 + n_ov
    o3 = o2 + n_cv
    r_a = np.zeros((n_r, n_c + n_o, n_v), dtype=np.float64)
    r_b = np.zeros((n_r, n_c, n_o + n_v), dtype=np.float64)
    for idx_r in range(n_r):
        vec = rocis_result.amplitudes[idx_r]
        if n_co > 0:
            r_b[idx_r, :, :n_o] = vec[:o1].reshape(n_c, n_o)
        if n_ov > 0:
            r_a[idx_r, n_c:, :] = vec[o1:o2].reshape(n_o, n_v)
        if n_cv > 0:
            x_s = vec[o2:o3].reshape(n_c, n_v)
            if has_cvt:
                x_t = vec[o3:].reshape(n_c, n_v)
                r_a[idx_r, :n_c, :] = inv_sqrt2 * x_s - alpha_s * x_t
                r_b[idx_r, :, n_o:] = inv_sqrt2 * x_s + alpha_s * x_t
            else:
                r_a[idx_r, :n_c, :] = inv_sqrt2 * x_s
                r_b[idx_r, :, n_o:] = inv_sqrt2 * x_s

    ov_mat = np.zeros((n_r, n_u), dtype=np.float64)
    if (n_c + n_o) > 0 and n_v > 0:
        ov_mat += r_a.reshape(n_r, -1) @ u_a_proj.reshape(n_u, -1).T
    if n_c > 0 and (n_o + n_v) > 0:
        ov_mat += r_b.reshape(n_r, -1) @ u_b_proj.reshape(n_u, -1).T

    abs_ov = np.abs(ov_mat)
    row_ind, col_ind = linear_sum_assignment(abs_ov, maximize=True)
    matched_r = tuple(int(i) for i in row_ind)
    matched_u = tuple(int(j) for j in col_ind)
    overlaps = np.array([float(abs_ov[i, j]) for i, j in zip(matched_r, matched_u, strict=True)])
    diffs_ha = np.array(
        [
            float(ucis_result.excitation_energies[j] - rocis_result.excitation_energies[i])
            for i, j in zip(matched_r, matched_u, strict=True)
        ],
        dtype=np.float64,
    )
    diffs_ev = diffs_ha * _HARTREE_TO_EV
    return matched_r, matched_u, overlaps, diffs_ha, diffs_ev


def compare_triplet_references(
    rohf_result: ROHFResult,
    uhf_result: UHFResult,
    *,
    rocis_result: ROCISResult | None = None,
    ucis_result: UCISResult | None = None,
    max_s2_deviation: float = 0.05,
) -> TripletReferenceComparison:
    """Compare a spin-pure ROHF triplet reference against a UHF triplet reference.

    Evaluates `evaluate_spin_contamination_gate` on both references, records
    the UHF minus ROHF ground-state energy gap, flags any spin-contaminated
    UCIS roots when ``ucis_result`` is provided, and reports one-to-one matched
    excitation energy differences when both ``rocis_result`` and
    ``ucis_result`` are provided.

    Args:
        rohf_result: Triplet `ROHFResult` spin-pure control reference.
        uhf_result: Triplet `UHFResult` reference to audit for spin
            contamination.
        rocis_result: Optional triplet `ROCISResult` computed on
            ``rohf_result``.
        ucis_result: Optional `UCISResult` computed on ``uhf_result``.
        max_s2_deviation: Nonnegative maximum allowed deviation from exact
            ``<S^2> == 2.0`` for both reference gates and UCIS roots. Defaults
            to ``0.05``.

    Returns:
        Frozen `TripletReferenceComparison` summarizing reference spin-purity
        gates, ground-state energy difference, UCIS root contamination flags,
        and optional matched excitation energy differences.

    Raises:
        ValueError: If inputs have invalid types, mismatched electron counts or
            AO dimensions, are not triplet references (``spin != 2``), or fail
            physical ``<S^2>`` validation in `evaluate_spin_contamination_gate`.
    """

    if not isinstance(rohf_result, ROHFResult):
        msg = f"rohf_result must be an ROHFResult, got {type(rohf_result).__name__}"
        raise ValueError(msg)
    if not isinstance(uhf_result, UHFResult):
        msg = f"uhf_result must be a UHFResult, got {type(uhf_result).__name__}"
        raise ValueError(msg)
    if rocis_result is not None and not isinstance(rocis_result, ROCISResult):
        msg = f"rocis_result must be a ROCISResult or None, got {type(rocis_result).__name__}"
        raise ValueError(msg)
    if ucis_result is not None and not isinstance(ucis_result, UCISResult):
        msg = f"ucis_result must be a UCISResult or None, got {type(ucis_result).__name__}"
        raise ValueError(msg)

    threshold = _require_nonneg_float(max_s2_deviation, "max_s2_deviation")

    if rohf_result.spin != 2 or uhf_result.spin != 2:
        msg = (
            "compare_triplet_references requires triplet references (spin == 2), "
            f"got rohf spin={rohf_result.spin}, uhf spin={uhf_result.spin}"
        )
        raise ValueError(msg)
    if rohf_result.n_alpha != uhf_result.n_alpha or rohf_result.n_beta != uhf_result.n_beta:
        msg = (
            "rohf_result and uhf_result must share electron counts, got "
            f"ROHF ({rohf_result.n_alpha}, {rohf_result.n_beta}) vs "
            f"UHF ({uhf_result.n_alpha}, {uhf_result.n_beta})"
        )
        raise ValueError(msg)
    if rohf_result.mo_coefficients.shape[0] != uhf_result.mo_coefficients_alpha.shape[0]:
        msg = (
            "rohf_result and uhf_result must share AO basis size, got "
            f"{rohf_result.mo_coefficients.shape[0]} vs {uhf_result.mo_coefficients_alpha.shape[0]}"
        )
        raise ValueError(msg)
    if rocis_result is not None and rocis_result.spin != rohf_result.spin:
        msg = (
            f"rocis_result spin ({rocis_result.spin}) does not match "
            f"rohf_result spin ({rohf_result.spin})"
        )
        raise ValueError(msg)

    rohf_gate = evaluate_spin_contamination_gate(rohf_result, max_s2_deviation=threshold)
    uhf_gate = evaluate_spin_contamination_gate(uhf_result, max_s2_deviation=threshold)
    expected_s2 = rohf_gate.expected_s2

    gap_ha = float(uhf_result.total_energy - rohf_result.total_energy)
    gap_ev = gap_ha * _HARTREE_TO_EV

    ucis_max_dev: float | None = None
    contam_indices: tuple[int, ...] = ()
    if ucis_result is not None:
        devs = np.abs(ucis_result.excited_s_squared - expected_s2)
        ucis_max_dev = float(np.max(devs)) if devs.size > 0 else 0.0
        contam_indices = tuple(int(i) for i in np.flatnonzero(devs > threshold))

    matched_r: tuple[int, ...] = ()
    matched_u: tuple[int, ...] = ()
    overlaps: np.ndarray | None = None
    diffs_ha: np.ndarray | None = None
    diffs_ev: np.ndarray | None = None
    max_abs_diff_ha: float | None = None
    if rocis_result is not None and ucis_result is not None:
        matched_r, matched_u, overlaps, diffs_ha, diffs_ev = _match_rocis_ucis_roots(
            rohf_result,
            uhf_result,
            rocis_result,
            ucis_result,
        )
        max_abs_diff_ha = float(np.max(np.abs(diffs_ha))) if diffs_ha.size > 0 else 0.0

    return TripletReferenceComparison(
        rohf_gate=rohf_gate,
        uhf_gate=uhf_gate,
        rohf_passed=rohf_gate.passed,
        uhf_passed=uhf_gate.passed,
        energy_gap_uhf_minus_rohf_ha=gap_ha,
        energy_gap_uhf_minus_rohf_ev=gap_ev,
        max_s2_deviation=threshold,
        ucis_max_s2_deviation=ucis_max_dev,
        ucis_contaminated_root_indices=contam_indices,
        ucis_has_spin_contaminated_roots=len(contam_indices) > 0,
        matched_rocis_indices=matched_r,
        matched_ucis_indices=matched_u,
        matched_overlaps=overlaps,
        matched_excitation_diffs_ha=diffs_ha,
        matched_excitation_diffs_ev=diffs_ev,
        max_abs_excitation_diff_ha=max_abs_diff_ha,
    )
