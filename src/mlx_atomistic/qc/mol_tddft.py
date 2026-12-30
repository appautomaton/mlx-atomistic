"""Density-fitted molecular time-dependent DFT (RI-TDA, RI-TDDFT, RI-UTDA, RI-SF-TDA)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._backend import bounded_qc_cache
from mlx_atomistic.qc._ks_identity import KSModel, tda_reference_fingerprint
from mlx_atomistic.qc._reference_stability import (
    is_reference_stable,
    require_stable_reference,
)
from mlx_atomistic.qc._ump2_metal import _gpu_gemm_fp32_nn, _gpu_gemm_fp32_nt
from mlx_atomistic.qc._validation import compute_basis_fingerprint, validate_scf_integrals_pair
from mlx_atomistic.qc.basis import BasisSet, default_aux_basis, load_basis
from mlx_atomistic.qc.excited import (
    _certify_orthogonal_complement,
    compute_dipole_integrals,
    davidson_eigensolver,
)
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_array,
    _as_real_f64_contiguous,
    _check_chunked_finite_and_symmetric,
    _contiguous_ri_factor,
    _symmetrize_matrix,
    _validate_basis_matches_system,
)
from mlx_atomistic.qc.mol_grids import (
    GridAOCache,
    MolecularGrid,
    _validate_grid_geometry,
    build_molecular_grid,
    prepare_grid_ao_cache,
)
from mlx_atomistic.qc.mol_ks import (
    RKSResult,
    UKSResult,
    build_ri_b_lr_tensor,
    compute_eri_2c_lr,
    compute_eri_3c_lr,
)
from mlx_atomistic.qc.mol_xc import (
    FunctionalSpec,
    GridBackend,
    _chunk_contract_ao_metal_fp32,
    _require_xc_support,
    _XCRequest,
    eval_xc_rks,
    eval_xc_uks,
    resolve_functional,
    resolve_grid_backend,
)
from mlx_atomistic.qc.molecule import MolecularSystem

TDDFTBackend = Literal["cpu", "mlx_fp32"]

__all__ = [
    "SFTDAResult",
    "TDDFTBackend",
    "TDDFTResult",
    "UTDAResult",
    "build_fxc_contraction_rks",
    "build_fxc_contraction_sf",
    "build_fxc_contraction_uks",
    "resolve_tddft_backend",
    "run_ri_sftda",
    "run_ri_tda",
    "run_ri_tddft",
    "run_ri_utda",
]

# Exact SI 2019 / CODATA 2018 unit conversion constants.
_HARTREE_TO_EV: float = 27.211386245988
_HC_EV_NM: float = 1239.8419843320026

_DEFAULT_DENSITY_FLOOR: float = 1e-15
_SF_UNPOLARIZED_TOL: float = 1e-10
_SF_GGA_RELATIVE_POL_TOL: float = 1e-2
_SF_LDA_RELATIVE_POL_TOL: float = 1e-6
_SF_FLOOR_ENERGY_TOL_HA: float = 1e-6
_FD_REL_STEP: float = 1e-4
_RI_CHUNK_CAP_BYTES: int = 64 << 20
_KERNEL_CACHE_CAP_BYTES: int = 64 << 20
_METAL_CACHE_LIMIT_BYTES: int = 64 << 20
_DIRECT_CASIDA_MAX_DIM: int = 64
_INSTABILITY_TOL: float = 1e-12
_FP32_DAVIDSON_TOL_FLOOR: float = 1e-5
_FP32_ANTISYMMETRY_TOL: float = 1e-4
_LR_DEFAULT_LINDEP: float = 1e-12
_LR_MAX_CUSTOM_LINDEP: float = 1e-6
_LR_GRAM_REL_TOL: float = 1e-7
_LR_GRAM_ABS_TOL: float = 1e-12
_LR_PROBE_MAX_AO: int = 24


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


def _require_finite_real(value: object, name: str) -> float:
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
    out = _require_finite_real(value, name)
    if out <= 0.0:
        msg = f"{name} must be positive and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _require_spin_state(spin_state: object) -> Literal["singlet", "triplet"]:
    if not isinstance(spin_state, str):
        msg = f"spin_state must be 'singlet' or 'triplet', got {spin_state!r}"
        raise ValueError(msg)
    key = spin_state.strip().lower()
    if key == "singlet":
        return "singlet"
    if key == "triplet":
        return "triplet"
    msg = f"spin_state must be 'singlet' or 'triplet', got {spin_state!r}"
    raise ValueError(msg)


def _opt_array_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is b
    return bool(np.array_equal(a, b))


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


def _energies_to_ev_and_nm(energies_ha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    energies_ev = energies_ha * _HARTREE_TO_EV
    with np.errstate(divide="ignore", invalid="ignore"):
        wavelengths_nm = np.where(energies_ev > 0.0, _HC_EV_NM / energies_ev, np.inf)
    return energies_ev, wavelengths_nm


def resolve_tddft_backend(backend: TDDFTBackend) -> TDDFTBackend:
    """Resolve the active RI contraction backend with clean CPU fallback.

    An explicit ``"mlx_fp32"`` request selects Metal whenever
    ``mx.metal.is_available()`` is ``True`` (ignoring
    ``MLX_ATOMISTIC_DEVICE=cpu``), falling back to ``"cpu"`` only when Metal
    is genuinely unavailable.

    Args:
        backend: Requested RI contraction backend, ``"cpu"`` or ``"mlx_fp32"``.

    Returns:
        ``"mlx_fp32"`` when requested and an Apple Silicon Metal GPU is
        available, or ``"cpu"`` otherwise.

    Raises:
        ValueError: If ``backend`` is neither ``"cpu"`` nor ``"mlx_fp32"``.
    """

    if not isinstance(backend, str) or backend not in ("cpu", "mlx_fp32"):
        msg = f"backend must be 'cpu' or 'mlx_fp32', got {backend!r}"
        raise ValueError(msg)
    if backend == "cpu":
        return "cpu"
    if not mx.metal.is_available():
        return "cpu"
    try:
        mx.get_active_memory()
    except RuntimeError:
        return "cpu"
    return "mlx_fp32"


@contextmanager
def _metal_cache_guard(limit_bytes: int = _METAL_CACHE_LIMIT_BYTES) -> Iterator[None]:
    """Bound the MLX Metal buffer cache during GPU work and restore it on exit."""

    with bounded_qc_cache(limit_bytes):
        yield


@dataclass(frozen=True)
class TDDFTResult:
    """Result container for closed-shell RI-TDA and full Casida RI-TDDFT states.

    Compatible with ``state_tracking.match_excited_states`` through the
    normalized 3D ``amplitudes`` array of shape
    ``(n_roots, n_occ_active, n_virt)`` and ``spin_state`` attribute. For full
    Casida RPA calculations, ``x_amplitudes`` and ``y_amplitudes`` store the
    exact bi-orthogonal excitation and de-excitation amplitudes satisfying
    ``X^T X - Y^T Y = I``, while ``amplitudes`` stores unit-norm effective
    singles amplitudes ``X / ||X||_F``. For TDA calculations, ``y_amplitudes``
    is all zeros and ``amplitudes`` equals ``x_amplitudes``.

    Attributes:
        excitation_energies: Vertical excitation energies in Hartree of shape
            ``(n_roots,)``.
        excitation_energies_ev: Vertical excitation energies in eV of shape
            ``(n_roots,)``.
        wavelengths_nm: Transition wavelengths in nanometers of shape
            ``(n_roots,)``.
        amplitudes: Unit-Frobenius-norm effective singles amplitudes of shape
            ``(n_roots, n_occ_active, n_virt)``.
        x_amplitudes: Casida excitation amplitudes ``X`` of shape
            ``(n_roots, n_occ_active, n_virt)``.
        y_amplitudes: Casida de-excitation amplitudes ``Y`` of shape
            ``(n_roots, n_occ_active, n_virt)`` (all zeros for TDA).
        transition_dipoles: Electric transition dipole vectors of shape
            ``(n_roots, 3)`` in atomic units, or ``None``.
        oscillator_strengths: Length-gauge oscillator strengths of shape
            ``(n_roots,)``, or ``None``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
        method: Linear-response approximation used, ``"tda"`` or ``"rpa"``.
        functional: Canonical lowercase XC functional name.
        converged: Whether the eigensolver converged for all requested roots.
            An iterative solve also searches for skipped lower roots and must find
            none below the highest returned root by more than its tolerance, which is
            about 1e-4 Hartree with an ``"mlx_fp32"`` backend. The search is strong
            evidence, not a proof.
        iterations: Number of eigensolver iterations performed.
        ground_energy: Ground-state RI-RKS total energy in Hartree.
        excited_total_energies: Excited-state total energies
            ``ground_energy + excitation_energies`` in Hartree.
        n_frozen: Number of frozen occupied spatial orbitals.
        n_occ_active: Number of active occupied spatial orbitals.
        n_virt: Number of virtual spatial orbitals.
        backend_used: Resolved RI contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        grid_backend_used: Resolved XC grid contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        scf_model: Functional parameters, density floor and grid identity of the SCF
            reference, or ``None`` if the reference does not record them.
        response_model: The same for the response kernel. After an override it can
            describe another method. ``response_model.differences_from(scf_model)``
            lists the differences.
        reference_fingerprint: Identity of the orbitals and molecular inputs used by
            `run_ri_tda`. Absent for full TDDFT and older results.
    """

    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    wavelengths_nm: np.ndarray
    amplitudes: np.ndarray
    x_amplitudes: np.ndarray
    y_amplitudes: np.ndarray
    transition_dipoles: np.ndarray | None
    oscillator_strengths: np.ndarray | None
    spin_state: Literal["singlet", "triplet"]
    method: Literal["tda", "rpa"]
    functional: str
    converged: bool
    iterations: int
    ground_energy: float
    excited_total_energies: np.ndarray
    n_frozen: int
    n_occ_active: int
    n_virt: int
    backend_used: TDDFTBackend
    grid_backend_used: GridBackend
    scf_model: KSModel | None = None
    response_model: KSModel | None = None
    reference_fingerprint: str | None = None

    def __post_init__(self) -> None:
        e_ha = _freeze_array(self.excitation_energies, "excitation_energies")
        e_ev = _freeze_array(self.excitation_energies_ev, "excitation_energies_ev")
        wl = _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        amps = _freeze_array(self.amplitudes, "amplitudes")
        x_amps = _freeze_array(self.x_amplitudes, "x_amplitudes")
        y_amps = _freeze_array(self.y_amplitudes, "y_amplitudes")
        e_tot = _freeze_array(self.excited_total_energies, "excited_total_energies")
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
        spin = _require_spin_state(self.spin_state)
        if not isinstance(self.method, str) or self.method not in ("tda", "rpa"):
            msg = f"method must be 'tda' or 'rpa', got {self.method!r}"
            raise ValueError(msg)
        if not isinstance(self.functional, str) or not self.functional.strip():
            msg = f"functional must be a nonempty string, got {self.functional!r}"
            raise ValueError(msg)
        if self.backend_used not in ("cpu", "mlx_fp32"):
            msg = f"backend_used must be 'cpu' or 'mlx_fp32', got {self.backend_used!r}"
            raise ValueError(msg)
        if self.grid_backend_used not in ("cpu", "mlx_fp32"):
            msg = f"grid_backend_used must be 'cpu' or 'mlx_fp32', got {self.grid_backend_used!r}"
            raise ValueError(msg)

        object.__setattr__(self, "excitation_energies", e_ha)
        object.__setattr__(self, "excitation_energies_ev", e_ev)
        object.__setattr__(self, "wavelengths_nm", wl)
        object.__setattr__(self, "amplitudes", amps)
        object.__setattr__(self, "x_amplitudes", x_amps)
        object.__setattr__(self, "y_amplitudes", y_amps)
        object.__setattr__(self, "transition_dipoles", tdip)
        object.__setattr__(self, "oscillator_strengths", osc)
        object.__setattr__(self, "spin_state", spin)
        object.__setattr__(self, "functional", self.functional.strip().lower())
        object.__setattr__(self, "converged", _require_bool(self.converged, "converged"))
        object.__setattr__(self, "iterations", _require_nonneg_int(self.iterations, "iterations"))
        object.__setattr__(
            self, "ground_energy", _require_finite_real(self.ground_energy, "ground_energy")
        )
        object.__setattr__(self, "excited_total_energies", e_tot)
        object.__setattr__(self, "n_frozen", _require_nonneg_int(self.n_frozen, "n_frozen"))
        object.__setattr__(
            self, "n_occ_active", _require_pos_int(self.n_occ_active, "n_occ_active")
        )
        object.__setattr__(self, "n_virt", _require_pos_int(self.n_virt, "n_virt"))

    @property
    def reference_stable_in_subspace(self) -> bool:
        """Return whether every solved root lies above the RKS reference.

        ``False`` means that a state of single excitations lies at or below the
        reference, within ``1e-6`` Hartree. ``True`` covers only the solved roots
        of ``spin_state``. Use `analyze_rks_stability` for a full test.
        """

        return is_reference_stable(self.excitation_energies)

    def __eq__(self, other: object) -> bool:
        """Compare two `TDDFTResult` instances by exact value equality."""

        if not isinstance(other, TDDFTResult):
            return NotImplemented
        return (
            self.spin_state == other.spin_state
            and self.method == other.method
            and self.functional == other.functional
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.ground_energy == other.ground_energy
            and self.n_frozen == other.n_frozen
            and self.n_occ_active == other.n_occ_active
            and self.n_virt == other.n_virt
            and self.backend_used == other.backend_used
            and self.grid_backend_used == other.grid_backend_used
            and self.scf_model == other.scf_model
            and self.response_model == other.response_model
            and self.reference_fingerprint == other.reference_fingerprint
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.amplitudes, other.amplitudes)
            and np.array_equal(self.x_amplitudes, other.x_amplitudes)
            and np.array_equal(self.y_amplitudes, other.y_amplitudes)
            and np.array_equal(self.excited_total_energies, other.excited_total_energies)
            and _opt_array_equal(self.transition_dipoles, other.transition_dipoles)
            and _opt_array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


@dataclass(frozen=True)
class UTDAResult:
    """Result container for spin-unrestricted open-shell RI-UTDA excited states.

    Attributes:
        excitation_energies: Vertical excitation energies in Hartree of shape
            ``(n_roots,)``.
        excitation_energies_ev: Vertical excitation energies in eV of shape
            ``(n_roots,)``.
        wavelengths_nm: Transition wavelengths in nanometers of shape
            ``(n_roots,)``.
        amplitudes_alpha: Alpha-spin singles amplitudes of shape
            ``(n_roots, n_alpha_active, n_virt_alpha)``.
        amplitudes_beta: Beta-spin singles amplitudes of shape
            ``(n_roots, n_beta_active, n_virt_beta)``. Together with
            ``amplitudes_alpha``, each root satisfies
            ``||X_alpha||_F^2 + ||X_beta||_F^2 == 1``.
        transition_dipoles: Electric transition dipole vectors of shape
            ``(n_roots, 3)`` in atomic units, or ``None``.
        oscillator_strengths: Length-gauge oscillator strengths of shape
            ``(n_roots,)``, or ``None``.
        delta_s_squared: Exact Maurice-Head-Gordon ``<S^2>_excited - <S^2>_UKS``
            spin-squared shifts of shape ``(n_roots,)``.
        excited_s_squared: Excited-state ``<S^2>`` expectation values of shape
            ``(n_roots,)``.
        reference_s_squared: Reference UKS determinant ``<S^2>`` expectation
            value.
        functional: Canonical lowercase XC functional name.
        converged: Whether the Davidson eigensolver converged for all roots.
        iterations: Number of Davidson iterations performed.
        ground_energy: Ground-state RI-UKS total energy in Hartree.
        excited_total_energies: Excited-state total energies in Hartree.
        n_frozen: Number of frozen core orbitals per spin channel.
        n_alpha_active: Number of active occupied alpha orbitals.
        n_beta_active: Number of active occupied beta orbitals.
        n_virt_alpha: Number of virtual alpha orbitals.
        n_virt_beta: Number of virtual beta orbitals.
        backend_used: Resolved RI contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        grid_backend_used: Resolved XC grid contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        scf_model: Functional parameters, density floor and grid identity of the SCF
            reference, or ``None`` if the reference does not record them.
        response_model: The same for the response kernel. After an override it can
            describe another method. ``response_model.differences_from(scf_model)``
            lists the differences.
    """

    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    wavelengths_nm: np.ndarray
    amplitudes_alpha: np.ndarray
    amplitudes_beta: np.ndarray
    transition_dipoles: np.ndarray | None
    oscillator_strengths: np.ndarray | None
    delta_s_squared: np.ndarray
    excited_s_squared: np.ndarray
    reference_s_squared: float
    functional: str
    converged: bool
    iterations: int
    ground_energy: float
    excited_total_energies: np.ndarray
    n_frozen: int
    n_alpha_active: int
    n_beta_active: int
    n_virt_alpha: int
    n_virt_beta: int
    backend_used: TDDFTBackend
    grid_backend_used: GridBackend
    scf_model: KSModel | None = None
    response_model: KSModel | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.functional, str) or not self.functional.strip():
            msg = f"functional must be a nonempty string, got {self.functional!r}"
            raise ValueError(msg)
        if self.backend_used not in ("cpu", "mlx_fp32"):
            msg = f"backend_used must be 'cpu' or 'mlx_fp32', got {self.backend_used!r}"
            raise ValueError(msg)
        if self.grid_backend_used not in ("cpu", "mlx_fp32"):
            msg = f"grid_backend_used must be 'cpu' or 'mlx_fp32', got {self.grid_backend_used!r}"
            raise ValueError(msg)

        object.__setattr__(
            self,
            "excitation_energies",
            _freeze_array(self.excitation_energies, "excitation_energies"),
        )
        object.__setattr__(
            self,
            "excitation_energies_ev",
            _freeze_array(self.excitation_energies_ev, "excitation_energies_ev"),
        )
        object.__setattr__(
            self, "wavelengths_nm", _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        )
        object.__setattr__(
            self, "amplitudes_alpha", _freeze_array(self.amplitudes_alpha, "amplitudes_alpha")
        )
        object.__setattr__(
            self, "amplitudes_beta", _freeze_array(self.amplitudes_beta, "amplitudes_beta")
        )
        object.__setattr__(
            self,
            "transition_dipoles",
            None
            if self.transition_dipoles is None
            else _freeze_array(self.transition_dipoles, "transition_dipoles"),
        )
        object.__setattr__(
            self,
            "oscillator_strengths",
            None
            if self.oscillator_strengths is None
            else _freeze_array(self.oscillator_strengths, "oscillator_strengths"),
        )
        object.__setattr__(
            self, "delta_s_squared", _freeze_array(self.delta_s_squared, "delta_s_squared")
        )
        object.__setattr__(
            self, "excited_s_squared", _freeze_array(self.excited_s_squared, "excited_s_squared")
        )
        object.__setattr__(
            self,
            "reference_s_squared",
            _require_finite_real(self.reference_s_squared, "reference_s_squared"),
        )
        object.__setattr__(self, "functional", self.functional.strip().lower())
        object.__setattr__(self, "converged", _require_bool(self.converged, "converged"))
        object.__setattr__(self, "iterations", _require_nonneg_int(self.iterations, "iterations"))
        object.__setattr__(
            self, "ground_energy", _require_finite_real(self.ground_energy, "ground_energy")
        )
        object.__setattr__(
            self,
            "excited_total_energies",
            _freeze_array(self.excited_total_energies, "excited_total_energies"),
        )
        object.__setattr__(self, "n_frozen", _require_nonneg_int(self.n_frozen, "n_frozen"))
        object.__setattr__(
            self, "n_alpha_active", _require_nonneg_int(self.n_alpha_active, "n_alpha_active")
        )
        object.__setattr__(
            self, "n_beta_active", _require_nonneg_int(self.n_beta_active, "n_beta_active")
        )
        object.__setattr__(
            self, "n_virt_alpha", _require_nonneg_int(self.n_virt_alpha, "n_virt_alpha")
        )
        object.__setattr__(
            self, "n_virt_beta", _require_nonneg_int(self.n_virt_beta, "n_virt_beta")
        )

    @property
    def reference_stable_in_subspace(self) -> bool:
        """Return whether every solved root lies above the UKS reference.

        ``False`` means that a state of single excitations lies at or below the
        reference, within ``1e-6`` Hartree. ``True`` covers only the solved roots
        that conserve spin. Use `analyze_uks_stability` for a full test.
        """

        return is_reference_stable(self.excitation_energies)

    def __eq__(self, other: object) -> bool:
        """Compare two `UTDAResult` instances by exact value equality."""

        if not isinstance(other, UTDAResult):
            return NotImplemented
        return (
            self.functional == other.functional
            and self.reference_s_squared == other.reference_s_squared
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.ground_energy == other.ground_energy
            and self.n_frozen == other.n_frozen
            and self.n_alpha_active == other.n_alpha_active
            and self.n_beta_active == other.n_beta_active
            and self.n_virt_alpha == other.n_virt_alpha
            and self.n_virt_beta == other.n_virt_beta
            and self.backend_used == other.backend_used
            and self.grid_backend_used == other.grid_backend_used
            and self.scf_model == other.scf_model
            and self.response_model == other.response_model
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.amplitudes_alpha, other.amplitudes_alpha)
            and np.array_equal(self.amplitudes_beta, other.amplitudes_beta)
            and np.array_equal(self.delta_s_squared, other.delta_s_squared)
            and np.array_equal(self.excited_s_squared, other.excited_s_squared)
            and np.array_equal(self.excited_total_energies, other.excited_total_energies)
            and _opt_array_equal(self.transition_dipoles, other.transition_dipoles)
            and _opt_array_equal(self.oscillator_strengths, other.oscillator_strengths)
        )


@dataclass(frozen=True)
class SFTDAResult:
    """Result container for collinear spin-flip RI-SF-TDA states (Delta M_S = -1).

    Targets alpha-occupied to beta-virtual spin-flip excitations from a UKS
    reference determinant. Excitation energies may be negative when a target
    ``M_S - 1`` state (such as ``S0`` from a high-spin ``M_S = +1`` triplet
    reference) lies below the reference energy.

    Attributes:
        excitation_energies: Spin-flip excitation energies relative to the
            reference UKS energy in Hartree of shape ``(n_roots,)``.
        excitation_energies_ev: Spin-flip excitation energies in eV of shape
            ``(n_roots,)``.
        wavelengths_nm: Transition wavelengths in nanometers of shape
            ``(n_roots,)`` (``inf`` for non-positive excitation energies).
        amplitudes: Normalized spin-flip singles amplitudes of shape
            ``(n_roots, n_alpha_active, n_virt_beta)`` with unit Frobenius norm
            per root.
        excited_s_squared: Exact spin-flip excited-state ``<S^2>`` expectation
            values of shape ``(n_roots,)``.
        reference_s_squared: Reference UKS determinant ``<S^2>`` expectation
            value.
        delta_ms: Spin projection change (always ``-1`` for alpha-to-beta
            spin-flip excitations).
        functional: Canonical lowercase XC functional name.
        converged: Whether the Davidson eigensolver converged for all roots. With
            PBE correlation, also whether no root takes more than ``1e-6`` Ha
            from points below ``density_floor``. Other functionals are not
            checked for this.
        iterations: Number of Davidson iterations performed.
        ground_energy: Reference RI-UKS total energy in Hartree.
        excited_total_energies: Target-state total energies
            ``ground_energy + excitation_energies`` in Hartree.
        n_alpha_active: Number of active occupied alpha orbitals.
        n_virt_beta: Number of virtual beta orbitals.
        backend_used: Resolved RI contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        grid_backend_used: Resolved XC grid contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        scf_model: Functional parameters, density floor and grid identity of the SCF
            reference, or ``None`` if the reference does not record them.
        response_model: The same for the response kernel. After an override it can
            describe another method. ``response_model.differences_from(scf_model)``
            lists the differences.
    """

    excitation_energies: np.ndarray
    excitation_energies_ev: np.ndarray
    wavelengths_nm: np.ndarray
    amplitudes: np.ndarray
    excited_s_squared: np.ndarray
    reference_s_squared: float
    delta_ms: int
    functional: str
    converged: bool
    iterations: int
    ground_energy: float
    excited_total_energies: np.ndarray
    n_alpha_active: int
    n_virt_beta: int
    backend_used: TDDFTBackend
    grid_backend_used: GridBackend
    scf_model: KSModel | None = None
    response_model: KSModel | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.functional, str) or not self.functional.strip():
            msg = f"functional must be a nonempty string, got {self.functional!r}"
            raise ValueError(msg)
        if self.backend_used not in ("cpu", "mlx_fp32"):
            msg = f"backend_used must be 'cpu' or 'mlx_fp32', got {self.backend_used!r}"
            raise ValueError(msg)
        if self.grid_backend_used not in ("cpu", "mlx_fp32"):
            msg = f"grid_backend_used must be 'cpu' or 'mlx_fp32', got {self.grid_backend_used!r}"
            raise ValueError(msg)
        if isinstance(self.delta_ms, bool) or int(self.delta_ms) != -1:
            msg = f"delta_ms must be -1 for alpha->beta SF-TDA, got {self.delta_ms!r}"
            raise ValueError(msg)

        object.__setattr__(
            self,
            "excitation_energies",
            _freeze_array(self.excitation_energies, "excitation_energies"),
        )
        object.__setattr__(
            self,
            "excitation_energies_ev",
            _freeze_array(self.excitation_energies_ev, "excitation_energies_ev"),
        )
        object.__setattr__(
            self, "wavelengths_nm", _freeze_wavelengths(self.wavelengths_nm, "wavelengths_nm")
        )
        object.__setattr__(self, "amplitudes", _freeze_array(self.amplitudes, "amplitudes"))
        object.__setattr__(
            self, "excited_s_squared", _freeze_array(self.excited_s_squared, "excited_s_squared")
        )
        object.__setattr__(
            self,
            "reference_s_squared",
            _require_finite_real(self.reference_s_squared, "reference_s_squared"),
        )
        object.__setattr__(self, "delta_ms", -1)
        object.__setattr__(self, "functional", self.functional.strip().lower())
        object.__setattr__(self, "converged", _require_bool(self.converged, "converged"))
        object.__setattr__(self, "iterations", _require_nonneg_int(self.iterations, "iterations"))
        object.__setattr__(
            self, "ground_energy", _require_finite_real(self.ground_energy, "ground_energy")
        )
        object.__setattr__(
            self,
            "excited_total_energies",
            _freeze_array(self.excited_total_energies, "excited_total_energies"),
        )
        object.__setattr__(
            self, "n_alpha_active", _require_pos_int(self.n_alpha_active, "n_alpha_active")
        )
        object.__setattr__(self, "n_virt_beta", _require_pos_int(self.n_virt_beta, "n_virt_beta"))

    def __eq__(self, other: object) -> bool:
        """Compare two `SFTDAResult` instances by exact value equality."""

        if not isinstance(other, SFTDAResult):
            return NotImplemented
        return (
            self.delta_ms == other.delta_ms
            and self.functional == other.functional
            and self.reference_s_squared == other.reference_s_squared
            and self.converged == other.converged
            and self.iterations == other.iterations
            and self.ground_energy == other.ground_energy
            and self.n_alpha_active == other.n_alpha_active
            and self.n_virt_beta == other.n_virt_beta
            and self.backend_used == other.backend_used
            and self.grid_backend_used == other.grid_backend_used
            and self.scf_model == other.scf_model
            and self.response_model == other.response_model
            and np.array_equal(self.excitation_energies, other.excitation_energies)
            and np.array_equal(self.excitation_energies_ev, other.excitation_energies_ev)
            and np.array_equal(self.wavelengths_nm, other.wavelengths_nm)
            and np.array_equal(self.amplitudes, other.amplitudes)
            and np.array_equal(self.excited_s_squared, other.excited_s_squared)
            and np.array_equal(self.excited_total_energies, other.excited_total_energies)
        )


def _validate_ao_matrix(mat: np.ndarray, n_ao: int, name: str) -> np.ndarray:
    arr = _as_real_f64_contiguous(mat, name)
    if arr.shape != (n_ao, n_ao) or not np.all(np.isfinite(arr)):
        msg = f"{name} must be a finite float64 array of shape {(n_ao, n_ao)}, got {arr.shape}"
        raise ValueError(msg)
    return 0.5 * (arr + arr.T)


def _validate_optional_ao_cache(ao_cache: object) -> GridAOCache | None:
    if ao_cache is None:
        return None
    if not isinstance(ao_cache, GridAOCache):
        msg = f"ao_cache must be a GridAOCache or None, got {type(ao_cache).__name__}"
        raise ValueError(msg)
    return ao_cache


def _fd4_scalar(
    fn: Callable[[np.ndarray], tuple[np.ndarray, ...]],
    x: np.ndarray,
    h: np.ndarray,
    low_bound: np.ndarray | float,
) -> list[np.ndarray]:
    """Evaluate 4th-order central derivatives with 4th-order forward boundary fallback."""

    cent = (x - low_bound) >= 2.5 * h
    fwd = ~cent
    xp1 = x + h
    xp2 = x + 2.0 * h
    xm1 = np.where(cent, x - h, x)
    xm2 = np.where(cent, x - 2.0 * h, x)
    fp1 = fn(xp1)
    fp2 = fn(xp2)
    fm1 = fn(xm1)
    fm2 = fn(xm2)
    inv_12h = 1.0 / (12.0 * h)
    outs = [
        (-p2 + 8.0 * p1 - 8.0 * m1 + m2) * inv_12h
        for p1, p2, m1, m2 in zip(fp1, fp2, fm1, fm2, strict=True)
    ]
    if np.any(fwd):
        f0 = fn(x)
        fp3 = fn(x + 3.0 * h)
        fp4 = fn(x + 4.0 * h)
        for k in range(len(outs)):
            fwd_val = (
                -25.0 * f0[k]
                + 48.0 * fp1[k]
                - 36.0 * fp2[k]
                + 16.0 * fp3[k]
                - 3.0 * fp4[k]
            ) * inv_12h
            outs[k] = np.where(fwd, fwd_val, outs[k])
    return outs


def _sigma_step_scale(sigma: np.ndarray, rho: np.ndarray, floor: float) -> np.ndarray:
    """Return scale-invariant finite-difference step for squared density gradients."""

    r_safe = np.maximum(rho, floor)
    r83 = np.power(r_safe, 8.0 / 3.0)
    return _FD_REL_STEP * np.maximum(sigma, 1e-4 * r83)


def _chunk_density_and_grad_cpu(
    ao_blk: np.ndarray,
    mat_sym: np.ndarray,
    *,
    is_gga: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if is_gga:
        chi = ao_blk[0]
        f_mat = chi @ mat_sym
        rho = np.einsum("gi,gi->g", f_mat, chi)
        gx = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[1])
        gy = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[2])
        gz = 2.0 * np.einsum("gi,gi->g", f_mat, ao_blk[3])
        return rho, np.column_stack((gx, gy, gz))
    f_mat = ao_blk @ mat_sym
    rho = np.einsum("gi,gi->g", f_mat, ao_blk)
    return rho, None


def _chunk_contract_ao_cpu(
    ao_blk: np.ndarray,
    weights: np.ndarray,
    v_rho: np.ndarray,
    grad_coeff: np.ndarray | None,
    *,
    is_gga: bool,
) -> np.ndarray:
    if is_gga:
        assert grad_coeff is not None
        chi = ao_blk[0]
        w_ao = (0.5 * weights * v_rho)[:, None] * chi
        w_ao += grad_coeff[:, 0:1] * ao_blk[1]
        w_ao += grad_coeff[:, 1:2] * ao_blk[2]
        w_ao += grad_coeff[:, 2:3] * ao_blk[3]
        return chi.T @ w_ao
    w_ao = (0.5 * weights * v_rho)[:, None] * ao_blk
    return ao_blk.T @ w_ao


def _chunk_density_and_grad_metal_fp32(
    ao_blk: np.ndarray,
    mat_gpu: mx.array,
    *,
    is_gga: bool,
) -> tuple[np.ndarray, np.ndarray | None, mx.array, mx.array | None]:
    if is_gga:
        chi_gpu = mx.array(np.ascontiguousarray(ao_blk[0], dtype=np.float32), dtype=mx.float32)
        dchi_gpu = mx.array(np.ascontiguousarray(ao_blk[1:4], dtype=np.float32), dtype=mx.float32)
        f_gpu = _gpu_gemm_fp32_nn(chi_gpu, mat_gpu)
        rho_gpu = mx.sum(f_gpu * chi_gpu, axis=1)
        gx_gpu = 2.0 * mx.sum(f_gpu * dchi_gpu[0], axis=1)
        gy_gpu = 2.0 * mx.sum(f_gpu * dchi_gpu[1], axis=1)
        gz_gpu = 2.0 * mx.sum(f_gpu * dchi_gpu[2], axis=1)
        grad_gpu = mx.stack([gx_gpu, gy_gpu, gz_gpu], axis=1)
        mx.eval(rho_gpu, grad_gpu)
        return (
            np.asarray(rho_gpu, dtype=np.float64),
            np.asarray(grad_gpu, dtype=np.float64),
            chi_gpu,
            dchi_gpu,
        )
    chi_gpu = mx.array(np.ascontiguousarray(ao_blk, dtype=np.float32), dtype=mx.float32)
    f_gpu = _gpu_gemm_fp32_nn(chi_gpu, mat_gpu)
    rho_gpu = mx.sum(f_gpu * chi_gpu, axis=1)
    mx.eval(rho_gpu)
    return np.asarray(rho_gpu, dtype=np.float64), None, chi_gpu, None


@dataclass(frozen=True)
class _RKSChunkKernel:
    """Precomputed closed-shell adiabatic XC second derivatives on one grid chunk."""

    k_rr: np.ndarray
    k_rs: np.ndarray | None
    k_ss: np.ndarray | None
    k_gg: np.ndarray | None
    grad_ref: np.ndarray | None


def _eval_rks_chunk_kernel(
    spec: FunctionalSpec,
    rho: np.ndarray,
    grad: np.ndarray | None,
    *,
    is_singlet: bool,
    density_floor: float,
) -> _RKSChunkKernel:
    """Compute exact closed-shell singlet or triplet pointwise ``f_xc`` coefficients.

    For a symmetric total perturbation matrix ``P`` (so ``delta_rho = tr(P chi chi^T)``):
    - Singlet: returns coefficients for ``d V_xc(D + t P) / dt |_{t=0}``.
    - Triplet: returns coefficients for ``d V_xc_alpha(D/2 + t P/2, D/2 - t P/2) / dt |_{t=0}``.
    """

    n_pts = int(rho.shape[0])
    zeros = np.zeros(n_pts, dtype=np.float64)
    if not spec.has_dft_xc or n_pts == 0:
        if spec.is_gga:
            return _RKSChunkKernel(zeros, zeros, zeros, zeros, grad)
        return _RKSChunkKernel(zeros, None, None, None, None)

    rho_pos = np.maximum(rho, 0.0)
    active = rho_pos > density_floor
    if not np.any(active):
        if spec.is_gga:
            return _RKSChunkKernel(zeros, zeros, zeros, zeros, grad)
        return _RKSChunkKernel(zeros, None, None, None, None)

    if is_singlet:
        sig = np.sum(grad * grad, axis=1) if (spec.is_gga and grad is not None) else None
        h_r = _FD_REL_STEP * np.maximum(rho_pos, density_floor)

        def eval_r(r_in: np.ndarray) -> tuple[np.ndarray, ...]:
            r_clean = np.where(active, r_in, 0.0)
            res = eval_xc_rks(spec, r_clean, sigma=sig, density_floor=density_floor)
            return (res.v_rho, res.v_sigma) if spec.is_gga else (res.v_rho,)

        dr_outs = _fd4_scalar(eval_r, rho_pos, h_r, density_floor)
        k_rr = np.where(active, dr_outs[0], 0.0)
        if not spec.is_gga:
            return _RKSChunkKernel(k_rr, None, None, None, None)

        assert sig is not None and grad is not None
        v2rs = np.where(active, dr_outs[1], 0.0)
        h_s = _sigma_step_scale(sig, rho_pos, density_floor)
        r_act = np.where(active, rho_pos, 0.0)

        def eval_s(s_in: np.ndarray) -> tuple[np.ndarray, ...]:
            res = eval_xc_rks(spec, r_act, sigma=s_in, density_floor=density_floor)
            return (res.v_sigma,)

        v2ss = np.where(active, _fd4_scalar(eval_s, sig, h_s, 0.0)[0], 0.0)
        vs0 = eval_xc_rks(spec, r_act, sigma=sig, density_floor=density_floor).v_sigma
        return _RKSChunkKernel(
            k_rr=k_rr,
            k_rs=2.0 * v2rs,
            k_ss=4.0 * v2ss,
            k_gg=2.0 * vs0,
            grad_ref=grad,
        )

    # Closed-shell triplet channel via exact alpha-beta symmetry of eval_xc_uks.
    # eval_xc_rks uses density_floor_uks = 0.5 * density_floor on half densities.
    half_floor = 0.5 * density_floor
    ra = 0.5 * rho_pos
    sig_q = 0.25 * np.sum(grad * grad, axis=1) if (spec.is_gga and grad is not None) else None
    h_ra = _FD_REL_STEP * np.maximum(ra, half_floor)

    def eval_ra(ra_in: np.ndarray) -> tuple[np.ndarray, ...]:
        ra_clean = np.where(active, ra_in, 0.0)
        rb_clean = np.where(active, ra, 0.0)
        res = eval_xc_uks(
            spec,
            ra_clean,
            rb_clean,
            sigma_aa=sig_q,
            sigma_ab=sig_q,
            sigma_bb=sig_q,
            density_floor=half_floor,
        )
        if spec.is_gga:
            return (res.v_rho_a, res.v_rho_b, res.v_sigma_aa, res.v_sigma_bb)
        return (res.v_rho_a, res.v_rho_b)

    dra_outs = _fd4_scalar(eval_ra, ra, h_ra, half_floor)
    f_rr_trip = np.where(active, dra_outs[0] - dra_outs[1], 0.0)
    # Scaling by 0.5 corresponds to delta_rho_a = +0.5 * delta_m, delta_rho_b = -0.5 * delta_m.
    k_rr = 0.5 * f_rr_trip
    if not spec.is_gga:
        return _RKSChunkKernel(k_rr, None, None, None, None)

    assert sig_q is not None and grad is not None
    # Triplet: delta_saa = +0.5 * (grad_tot . delta_grad_m), delta_sbb = -delta_saa, delta_sab = 0.
    f_rs_trip = np.where(active, dra_outs[2] - dra_outs[3], 0.0)
    h_sq = _sigma_step_scale(sig_q, ra, half_floor)
    ra_act = np.where(active, ra, 0.0)

    def eval_saa(saa_in: np.ndarray) -> tuple[np.ndarray, ...]:
        res = eval_xc_uks(
            spec,
            ra_act,
            ra_act,
            sigma_aa=saa_in,
            sigma_ab=sig_q,
            sigma_bb=sig_q,
            density_floor=half_floor,
        )
        return (res.v_sigma_aa, res.v_sigma_bb)

    dsaa_outs = _fd4_scalar(eval_saa, sig_q, h_sq, 0.0)
    f_ss_trip = np.where(active, dsaa_outs[0] - dsaa_outs[1], 0.0)
    xc0 = eval_xc_uks(
        spec,
        ra_act,
        ra_act,
        sigma_aa=sig_q,
        sigma_ab=sig_q,
        sigma_bb=sig_q,
        density_floor=half_floor,
    )
    f_gg_trip = np.where(active, 2.0 * xc0.v_sigma_aa - xc0.v_sigma_ab, 0.0)
    # Factor 0.5 converts f_xc^{aa} - f_xc^{ab} into d V_xc_a / dt for delta_rho_a = +P/2.
    return _RKSChunkKernel(
        k_rr=k_rr,
        k_rs=0.5 * f_rs_trip,
        k_ss=0.5 * f_ss_trip,
        k_gg=0.5 * f_gg_trip,
        grad_ref=grad,
    )


@dataclass(frozen=True)
class _UKSChunkKernel:
    """Precomputed spin-polarized adiabatic XC second derivatives on one grid chunk."""

    v2_aa: np.ndarray
    v2_ab: np.ndarray
    v2_bb: np.ndarray
    v2_a_saa: np.ndarray | None
    v2_a_sab: np.ndarray | None
    v2_a_sbb: np.ndarray | None
    v2_b_saa: np.ndarray | None
    v2_b_sab: np.ndarray | None
    v2_b_sbb: np.ndarray | None
    ss_aa_aa: np.ndarray | None
    ss_aa_ab: np.ndarray | None
    ss_aa_bb: np.ndarray | None
    ss_ab_ab: np.ndarray | None
    ss_ab_bb: np.ndarray | None
    ss_bb_bb: np.ndarray | None
    vs_aa: np.ndarray | None
    vs_ab: np.ndarray | None
    vs_bb: np.ndarray | None
    grad_a: np.ndarray | None
    grad_b: np.ndarray | None


def _eval_uks_chunk_kernel(
    spec: FunctionalSpec,
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    grad_a: np.ndarray | None,
    grad_b: np.ndarray | None,
    *,
    density_floor: float,
) -> _UKSChunkKernel:
    """Compute exact collinear spin-polarized pointwise ``f_xc`` Hessian on a grid chunk."""

    n_pts = int(rho_a.shape[0])
    zeros = np.zeros(n_pts, dtype=np.float64)
    if not spec.has_dft_xc or n_pts == 0:
        if spec.is_gga:
            return _UKSChunkKernel(
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                grad_a,
                grad_b,
            )
        return _UKSChunkKernel(
            zeros,
            zeros,
            zeros,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    ra = np.maximum(rho_a, 0.0)
    rb = np.maximum(rho_b, 0.0)
    rho = ra + rb
    act = rho > density_floor
    ma = ra > density_floor
    mb = rb > density_floor

    if spec.is_gga:
        assert grad_a is not None and grad_b is not None
        saa: np.ndarray | None = np.sum(grad_a * grad_a, axis=1)
        sab: np.ndarray | None = np.sum(grad_a * grad_b, axis=1)
        sbb: np.ndarray | None = np.sum(grad_b * grad_b, axis=1)
        stot = np.maximum(saa + 2.0 * sab + sbb, 0.0)
    else:
        saa = None
        sab = None
        sbb = None
        stot = None

    def eval_u(
        ra_i: np.ndarray,
        rb_i: np.ndarray,
        saa_i: np.ndarray | None,
        sab_i: np.ndarray | None,
        sbb_i: np.ndarray | None,
    ) -> tuple[np.ndarray, ...]:
        res = eval_xc_uks(
            spec,
            ra_i,
            rb_i,
            sigma_aa=saa_i,
            sigma_ab=sab_i,
            sigma_bb=sbb_i,
            density_floor=density_floor,
        )
        if spec.is_gga:
            return (res.v_rho_a, res.v_rho_b, res.v_sigma_aa, res.v_sigma_ab, res.v_sigma_bb)
        return (res.v_rho_a, res.v_rho_b)

    ha = _FD_REL_STEP * np.maximum(ra, density_floor)
    hb = _FD_REL_STEP * np.maximum(rb, density_floor)

    if np.any(ma):
        da_o = _fd4_scalar(
            lambda x: eval_u(np.where(ma, x, ra), rb, saa, sab, sbb),
            ra,
            ha,
            density_floor,
        )
    else:
        n_out = 5 if spec.is_gga else 2
        da_o = [zeros] * n_out

    if np.any(mb):
        db_o = _fd4_scalar(
            lambda x: eval_u(ra, np.where(mb, x, rb), saa, sab, sbb),
            rb,
            hb,
            density_floor,
        )
    else:
        n_out = 5 if spec.is_gga else 2
        db_o = [zeros] * n_out

    v2_aa = np.where(ma, da_o[0], 0.0)
    v2_bb = np.where(mb, db_o[1], 0.0)
    v2_ab = np.where(ma & mb, 0.5 * (da_o[1] + db_o[0]), 0.0)

    if not spec.is_gga:
        return _UKSChunkKernel(
            v2_aa,
            v2_ab,
            v2_bb,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    assert saa is not None and sab is not None and sbb is not None and stot is not None
    v2_a_saa = np.where(ma, da_o[2], 0.0)
    v2_a_sab = np.where(ma, da_o[3], 0.0)
    v2_a_sbb = np.where(ma, da_o[4], 0.0)
    v2_b_saa = np.where(mb, db_o[2], 0.0)
    v2_b_sab = np.where(mb, db_o[3], 0.0)
    v2_b_sbb = np.where(mb, db_o[4], 0.0)

    hsaa = _sigma_step_scale(saa, np.maximum(ra, rho), density_floor)
    hsbb = _sigma_step_scale(sbb, np.maximum(rb, rho), density_floor)
    hsab = _sigma_step_scale(np.maximum(np.abs(sab), 0.5 * stot), rho, density_floor)

    if np.any(act):
        d_saa = _fd4_scalar(
            lambda x: eval_u(ra, rb, x, sab, sbb)[2:],
            saa,
            hsaa,
            saa - np.minimum(saa, stot),
        )
        d_sbb = _fd4_scalar(
            lambda x: eval_u(ra, rb, saa, sab, x)[2:],
            sbb,
            hsbb,
            sbb - np.minimum(sbb, stot),
        )
        d_sab = _fd4_scalar(
            lambda x: eval_u(ra, rb, saa, x, sbb)[2:],
            sab,
            hsab,
            sab - 0.5 * stot,
        )
    else:
        d_saa = [zeros, zeros, zeros]
        d_sbb = [zeros, zeros, zeros]
        d_sab = [zeros, zeros, zeros]

    ss_aa_aa = np.where(act, d_saa[0], 0.0)
    ss_bb_bb = np.where(act, d_sbb[2], 0.0)
    ss_ab_ab = np.where(act, d_sab[1], 0.0)
    ss_aa_ab = np.where(act, 0.5 * (d_saa[1] + d_sab[0]), 0.0)
    ss_aa_bb = np.where(act, 0.5 * (d_saa[2] + d_sbb[0]), 0.0)
    ss_ab_bb = np.where(act, 0.5 * (d_sab[2] + d_sbb[1]), 0.0)

    xc0 = eval_xc_uks(
        spec,
        ra,
        rb,
        sigma_aa=saa,
        sigma_ab=sab,
        sigma_bb=sbb,
        density_floor=density_floor,
    )
    return _UKSChunkKernel(
        v2_aa=v2_aa,
        v2_ab=v2_ab,
        v2_bb=v2_bb,
        v2_a_saa=v2_a_saa,
        v2_a_sab=v2_a_sab,
        v2_a_sbb=v2_a_sbb,
        v2_b_saa=v2_b_saa,
        v2_b_sab=v2_b_sab,
        v2_b_sbb=v2_b_sbb,
        ss_aa_aa=ss_aa_aa,
        ss_aa_ab=ss_aa_ab,
        ss_aa_bb=ss_aa_bb,
        ss_ab_ab=ss_ab_ab,
        ss_ab_bb=ss_ab_bb,
        ss_bb_bb=ss_bb_bb,
        vs_aa=xc0.v_sigma_aa,
        vs_ab=xc0.v_sigma_ab,
        vs_bb=xc0.v_sigma_bb,
        grad_a=grad_a,
        grad_b=grad_b,
    )


@dataclass(frozen=True)
class _SFChunkKernel:
    """Precomputed collinear spin-flip XC kernel coefficients on one grid chunk."""

    k_uu: np.ndarray
    k_ug: np.ndarray | None
    k_ss: np.ndarray | None
    k_gg: np.ndarray | None
    grad_unpol: np.ndarray | None


def _eval_sf_chunk_kernel(
    spec: FunctionalSpec,
    rho_a: np.ndarray,
    rho_b: np.ndarray,
    grad_a: np.ndarray | None,
    grad_b: np.ndarray | None,
    *,
    density_floor: float,
) -> _SFChunkKernel:
    """Compute collinear ALDA/AGGA spin-flip kernel with nodal-surface screening.

    On strongly spin-polarized points (``|rho_a - rho_b| >= 1e-10`` and
    ``|rho_a - rho_b| >= rel_tol * (rho_a + rho_b)``, with ``rel_tol = 1e-2``
    for GGA and ``1e-6`` for LDA), evaluates the collinear non-degenerate
    spin-flip kernel:
    ``f_uu = (v_rho_a - v_rho_b) / m_z - ((b_a - b_b) . grad m_z) / m_z^2``
    and ``f_ug = (b_a - b_b) / m_z`` where
    ``b_a - b_b = 2 v_saa grad_a - 2 v_sbb grad_b + v_sab (grad_b - grad_a)``.
    On unpolarized and spin-density nodal-surface points below threshold,
    routes smoothly to the exact unpolarized closed-shell triplet limit
    ``f_xc^{aa} - f_xc^{ab}`` (``2 * f_xc^{triplet}``) so SF-TDA remains
    free of ``1 / m_z^2`` nodal poles and reproduces triplet TDA on
    closed-shell references.
    """

    n_pts = int(rho_a.shape[0])
    zeros = np.zeros(n_pts, dtype=np.float64)
    if not spec.has_dft_xc or n_pts == 0:
        if spec.is_gga:
            z3 = np.zeros((n_pts, 3), dtype=np.float64)
            return _SFChunkKernel(zeros, z3, zeros, zeros, z3)
        return _SFChunkKernel(zeros, None, None, None, None)

    ra = np.maximum(rho_a, 0.0)
    rb = np.maximum(rho_b, 0.0)
    rho = ra + rb
    mz = ra - rb
    active = rho > density_floor
    rel_tol = _SF_GGA_RELATIVE_POL_TOL if spec.is_gga else _SF_LDA_RELATIVE_POL_TOL
    pol = active & (np.abs(mz) >= _SF_UNPOLARIZED_TOL) & (np.abs(mz) >= rel_tol * rho)
    unpol = active & (~pol)

    k_uu = np.zeros(n_pts, dtype=np.float64)
    if spec.is_gga:
        assert grad_a is not None and grad_b is not None
        k_ug: np.ndarray | None = np.zeros((n_pts, 3), dtype=np.float64)
        k_ss: np.ndarray | None = np.zeros(n_pts, dtype=np.float64)
        k_gg: np.ndarray | None = np.zeros(n_pts, dtype=np.float64)
        grad_tot = grad_a + grad_b
    else:
        k_ug = None
        k_ss = None
        k_gg = None
        grad_tot = None

    if np.any(pol):
        saa = np.sum(grad_a * grad_a, axis=1) if (spec.is_gga and grad_a is not None) else None
        sab = (
            np.sum(grad_a * grad_b, axis=1)
            if (spec.is_gga and grad_a is not None and grad_b is not None)
            else None
        )
        sbb = np.sum(grad_b * grad_b, axis=1) if (spec.is_gga and grad_b is not None) else None
        xc = eval_xc_uks(
            spec,
            ra,
            rb,
            sigma_aa=saa,
            sigma_ab=sab,
            sigma_bb=sbb,
            density_floor=density_floor,
        )
        mz_safe = np.where(pol, mz, 1.0)
        f0 = np.where(pol, (xc.v_rho_a - xc.v_rho_b) / mz_safe, 0.0)
        if spec.is_gga:
            assert (
                grad_a is not None
                and grad_b is not None
                and k_ug is not None
            )
            b_diff = (
                (2.0 * xc.v_sigma_aa)[:, None] * grad_a
                - (2.0 * xc.v_sigma_bb)[:, None] * grad_b
                + xc.v_sigma_ab[:, None] * (grad_b - grad_a)
            )
            f1 = np.where(pol[:, None], b_diff / mz_safe[:, None], 0.0)
            f2 = np.where(
                pol,
                np.sum(b_diff * (grad_a - grad_b), axis=1) / (mz_safe * mz_safe),
                0.0,
            )
            k_uu = np.where(pol, f0 - f2, k_uu)
            k_ug = np.where(pol[:, None], f1, k_ug)
        else:
            k_uu = np.where(pol, f0, k_uu)

    if np.any(unpol):
        idx = np.flatnonzero(unpol)
        g_sub = grad_tot[idx] if grad_tot is not None else None
        # _eval_rks_chunk_kernel(..., is_singlet=False) stores 0.5 * (f_xc^{aa} - f_xc^{ab}).
        # Multiply by 2.0 to recover the exact spin-flip kernel f_xc^{aa} - f_xc^{ab}.
        trip = _eval_rks_chunk_kernel(
            spec,
            rho[idx],
            g_sub,
            is_singlet=False,
            density_floor=density_floor,
        )
        k_uu[idx] = 2.0 * trip.k_rr
        if spec.is_gga:
            assert (
                k_ug is not None
                and k_ss is not None
                and k_gg is not None
                and trip.k_rs is not None
                and trip.k_ss is not None
                and trip.k_gg is not None
                and g_sub is not None
            )
            k_ug[idx] = (2.0 * trip.k_rs)[:, None] * g_sub
            k_ss[idx] = 2.0 * trip.k_ss
            k_gg[idx] = 2.0 * trip.k_gg

    return _SFChunkKernel(k_uu=k_uu, k_ug=k_ug, k_ss=k_ss, k_gg=k_gg, grad_unpol=grad_tot)


class _RKSGridKernel:
    """Reusable closed-shell ``f_xc`` contraction operator with bounded cache."""

    def __init__(
        self,
        basis: BasisSet,
        grid: MolecularGrid,
        density: np.ndarray,
        spec: FunctionalSpec,
        *,
        is_singlet: bool,
        ao_cache: GridAOCache | None = None,
        grid_backend: GridBackend = "cpu",
        density_floor: float = _DEFAULT_DENSITY_FLOOR,
    ) -> None:
        _require_xc_support(spec, "singlet" if is_singlet else "triplet")
        self.basis = basis
        self.grid = grid
        self.n_ao = basis.n_ao
        self.d_sym = _validate_ao_matrix(density, self.n_ao, "density")
        self.spec = spec
        self.is_singlet = is_singlet
        self.is_gga = spec.is_gga
        self.density_floor = density_floor
        self.resolved_grid_backend = resolve_grid_backend(grid_backend)

        ao_cache = _validate_optional_ao_cache(ao_cache)
        deriv = 1 if self.is_gga else 0
        if (
            ao_cache is not None
            and ao_cache.deriv >= deriv
            and ao_cache.grid is grid
            and ao_cache.basis is basis
        ):
            self.ao_cache = ao_cache
            self._use_ao_deriv = ao_cache.deriv
        else:
            self.ao_cache = prepare_grid_ao_cache(basis, grid, deriv=deriv)
            self._use_ao_deriv = deriv

        self._cached_kernels: list[_RKSChunkKernel] | None = None
        if not spec.has_dft_xc:
            return

        arrays_per_pt = 7 if self.is_gga else 1
        est_bytes = 8 * arrays_per_pt * grid.n_grid
        if est_bytes <= _KERNEL_CACHE_CAP_BYTES:
            kernels: list[_RKSChunkKernel] = []
            for _, ao_raw in self.ao_cache.iter_batches():
                ao_blk = ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                rho, grad = _chunk_density_and_grad_cpu(ao_blk, self.d_sym, is_gga=self.is_gga)
                kernels.append(
                    _eval_rks_chunk_kernel(
                        spec,
                        rho,
                        grad,
                        is_singlet=is_singlet,
                        density_floor=density_floor,
                    )
                )
            self._cached_kernels = kernels

    def contract(self, perturbation: np.ndarray) -> np.ndarray:
        """Contract ``f_xc`` with a symmetric AO perturbation matrix."""

        n_ao = self.n_ao
        if not self.spec.has_dft_xc:
            return np.zeros((n_ao, n_ao), dtype=np.float64)
        x_sym = _validate_ao_matrix(perturbation, n_ao, "perturbation")
        if not np.any(x_sym):
            return np.zeros((n_ao, n_ao), dtype=np.float64)

        v_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
        if self.resolved_grid_backend == "mlx_fp32":
            with _metal_cache_guard(), mx.stream(mx.gpu):
                x_gpu = mx.array(np.ascontiguousarray(x_sym, dtype=np.float32), dtype=mx.float32)
                for chunk_idx, (w_blk, ao_raw) in enumerate(self.ao_cache.iter_batches()):
                    ao_blk = (
                        ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                    )
                    kern = self._chunk_kernel(chunk_idx, ao_blk)
                    drho, dgrad, chi_gpu, dchi_gpu = _chunk_density_and_grad_metal_fp32(
                        ao_blk,
                        x_gpu,
                        is_gga=self.is_gga,
                    )
                    dot_vr, grad_coeff = self._pointwise_response(kern, w_blk, drho, dgrad)
                    v_acc += _chunk_contract_ao_metal_fp32(
                        chi_gpu,
                        dchi_gpu,
                        w_blk,
                        dot_vr,
                        grad_coeff,
                        is_gga=self.is_gga,
                    )
                del x_gpu
        else:
            for chunk_idx, (w_blk, ao_raw) in enumerate(self.ao_cache.iter_batches()):
                ao_blk = ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                kern = self._chunk_kernel(chunk_idx, ao_blk)
                drho, dgrad = _chunk_density_and_grad_cpu(ao_blk, x_sym, is_gga=self.is_gga)
                dot_vr, grad_coeff = self._pointwise_response(kern, w_blk, drho, dgrad)
                v_acc += _chunk_contract_ao_cpu(
                    ao_blk,
                    w_blk,
                    dot_vr,
                    grad_coeff,
                    is_gga=self.is_gga,
                )

        return np.ascontiguousarray(v_acc + v_acc.T, dtype=np.float64)

    def _chunk_kernel(self, chunk_idx: int, ao_blk: np.ndarray) -> _RKSChunkKernel:
        if self._cached_kernels is not None:
            return self._cached_kernels[chunk_idx]
        rho, grad = _chunk_density_and_grad_cpu(ao_blk, self.d_sym, is_gga=self.is_gga)
        return _eval_rks_chunk_kernel(
            self.spec,
            rho,
            grad,
            is_singlet=self.is_singlet,
            density_floor=self.density_floor,
        )

    def _pointwise_response(
        self,
        kern: _RKSChunkKernel,
        w_blk: np.ndarray,
        drho: np.ndarray,
        dgrad: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if not self.is_gga:
            return kern.k_rr * drho, None
        assert (
            dgrad is not None
            and kern.k_rs is not None
            and kern.k_ss is not None
            and kern.k_gg is not None
            and kern.grad_ref is not None
        )
        g_dg = np.sum(kern.grad_ref * dgrad, axis=1)
        dot_vr = kern.k_rr * drho + kern.k_rs * g_dg
        grad_coeff = w_blk[:, None] * (
            (kern.k_rs * drho + kern.k_ss * g_dg)[:, None] * kern.grad_ref
            + kern.k_gg[:, None] * dgrad
        )
        return dot_vr, grad_coeff


class _UKSGridKernel:
    """Reusable open-shell collinear ``f_xc`` contraction operator with bounded cache."""

    def __init__(
        self,
        basis: BasisSet,
        grid: MolecularGrid,
        density_alpha: np.ndarray,
        density_beta: np.ndarray,
        spec: FunctionalSpec,
        *,
        ao_cache: GridAOCache | None = None,
        grid_backend: GridBackend = "cpu",
        density_floor: float = _DEFAULT_DENSITY_FLOOR,
    ) -> None:
        _require_xc_support(spec, "collinear")
        self.basis = basis
        self.grid = grid
        self.n_ao = basis.n_ao
        self.pa_sym = _validate_ao_matrix(density_alpha, self.n_ao, "density_alpha")
        self.pb_sym = _validate_ao_matrix(density_beta, self.n_ao, "density_beta")
        self.spec = spec
        self.is_gga = spec.is_gga
        self.density_floor = density_floor
        self.resolved_grid_backend = resolve_grid_backend(grid_backend)

        ao_cache = _validate_optional_ao_cache(ao_cache)
        deriv = 1 if self.is_gga else 0
        if (
            ao_cache is not None
            and ao_cache.deriv >= deriv
            and ao_cache.grid is grid
            and ao_cache.basis is basis
        ):
            self.ao_cache = ao_cache
            self._use_ao_deriv = ao_cache.deriv
        else:
            self.ao_cache = prepare_grid_ao_cache(basis, grid, deriv=deriv)
            self._use_ao_deriv = deriv

        self._cached_kernels: list[_UKSChunkKernel] | None = None
        if not spec.has_dft_xc:
            return

        arrays_per_pt = 24 if self.is_gga else 3
        est_bytes = 8 * arrays_per_pt * grid.n_grid
        if est_bytes <= _KERNEL_CACHE_CAP_BYTES:
            kernels: list[_UKSChunkKernel] = []
            for _, ao_raw in self.ao_cache.iter_batches():
                ao_blk = ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                ra, ga = _chunk_density_and_grad_cpu(ao_blk, self.pa_sym, is_gga=self.is_gga)
                rb, gb = _chunk_density_and_grad_cpu(ao_blk, self.pb_sym, is_gga=self.is_gga)
                kernels.append(
                    _eval_uks_chunk_kernel(
                        spec,
                        ra,
                        rb,
                        ga,
                        gb,
                        density_floor=density_floor,
                    )
                )
            self._cached_kernels = kernels

    def contract(
        self,
        perturbation_alpha: np.ndarray,
        perturbation_beta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Contract spin-polarized ``f_xc`` with symmetric alpha and beta AO perturbations."""

        n_ao = self.n_ao
        if not self.spec.has_dft_xc:
            z = np.zeros((n_ao, n_ao), dtype=np.float64)
            return z, z.copy()
        xa_sym = _validate_ao_matrix(perturbation_alpha, n_ao, "perturbation_alpha")
        xb_sym = _validate_ao_matrix(perturbation_beta, n_ao, "perturbation_beta")
        if not np.any(xa_sym) and not np.any(xb_sym):
            z = np.zeros((n_ao, n_ao), dtype=np.float64)
            return z, z.copy()

        va_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
        vb_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
        if self.resolved_grid_backend == "mlx_fp32":
            with _metal_cache_guard(), mx.stream(mx.gpu):
                xa_gpu = mx.array(np.ascontiguousarray(xa_sym, dtype=np.float32), dtype=mx.float32)
                xb_gpu = mx.array(np.ascontiguousarray(xb_sym, dtype=np.float32), dtype=mx.float32)
                for chunk_idx, (w_blk, ao_raw) in enumerate(self.ao_cache.iter_batches()):
                    ao_blk = (
                        ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                    )
                    kern = self._chunk_kernel(chunk_idx, ao_blk)
                    dra, dga, chi_gpu, dchi_gpu = _chunk_density_and_grad_metal_fp32(
                        ao_blk,
                        xa_gpu,
                        is_gga=self.is_gga,
                    )
                    fb_gpu = _gpu_gemm_fp32_nn(chi_gpu, xb_gpu)
                    drb_gpu = mx.sum(fb_gpu * chi_gpu, axis=1)
                    if self.is_gga:
                        assert dchi_gpu is not None
                        dgb_gpu = mx.stack(
                            [
                                2.0 * mx.sum(fb_gpu * dchi_gpu[0], axis=1),
                                2.0 * mx.sum(fb_gpu * dchi_gpu[1], axis=1),
                                2.0 * mx.sum(fb_gpu * dchi_gpu[2], axis=1),
                            ],
                            axis=1,
                        )
                        mx.eval(drb_gpu, dgb_gpu)
                        drb = np.asarray(drb_gpu, dtype=np.float64)
                        dgb: np.ndarray | None = np.asarray(dgb_gpu, dtype=np.float64)
                    else:
                        mx.eval(drb_gpu)
                        drb = np.asarray(drb_gpu, dtype=np.float64)
                        dgb = None
                    dot_vra, dot_vrb, ca, cb = self._pointwise_response(
                        kern, w_blk, dra, drb, dga, dgb
                    )
                    chi_t_gpu = mx.contiguous(mx.transpose(chi_gpu))
                    va_acc += _chunk_contract_ao_metal_fp32(
                        chi_gpu,
                        dchi_gpu,
                        w_blk,
                        dot_vra,
                        ca,
                        is_gga=self.is_gga,
                        chi_t_gpu=chi_t_gpu,
                    )
                    vb_acc += _chunk_contract_ao_metal_fp32(
                        chi_gpu,
                        dchi_gpu,
                        w_blk,
                        dot_vrb,
                        cb,
                        is_gga=self.is_gga,
                        chi_t_gpu=chi_t_gpu,
                    )
                    del chi_t_gpu
                del xa_gpu, xb_gpu
        else:
            for chunk_idx, (w_blk, ao_raw) in enumerate(self.ao_cache.iter_batches()):
                ao_blk = ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                kern = self._chunk_kernel(chunk_idx, ao_blk)
                dra, dga = _chunk_density_and_grad_cpu(ao_blk, xa_sym, is_gga=self.is_gga)
                drb, dgb = _chunk_density_and_grad_cpu(ao_blk, xb_sym, is_gga=self.is_gga)
                dot_vra, dot_vrb, ca, cb = self._pointwise_response(
                    kern, w_blk, dra, drb, dga, dgb
                )
                va_acc += _chunk_contract_ao_cpu(ao_blk, w_blk, dot_vra, ca, is_gga=self.is_gga)
                vb_acc += _chunk_contract_ao_cpu(ao_blk, w_blk, dot_vrb, cb, is_gga=self.is_gga)

        return (
            np.ascontiguousarray(va_acc + va_acc.T, dtype=np.float64),
            np.ascontiguousarray(vb_acc + vb_acc.T, dtype=np.float64),
        )

    def _chunk_kernel(self, chunk_idx: int, ao_blk: np.ndarray) -> _UKSChunkKernel:
        if self._cached_kernels is not None:
            return self._cached_kernels[chunk_idx]
        ra, ga = _chunk_density_and_grad_cpu(ao_blk, self.pa_sym, is_gga=self.is_gga)
        rb, gb = _chunk_density_and_grad_cpu(ao_blk, self.pb_sym, is_gga=self.is_gga)
        return _eval_uks_chunk_kernel(
            self.spec,
            ra,
            rb,
            ga,
            gb,
            density_floor=self.density_floor,
        )

    def _pointwise_response(
        self,
        kern: _UKSChunkKernel,
        w_blk: np.ndarray,
        dra: np.ndarray,
        drb: np.ndarray,
        dga: np.ndarray | None,
        dgb: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        if not self.is_gga:
            dot_vra = kern.v2_aa * dra + kern.v2_ab * drb
            dot_vrb = kern.v2_ab * dra + kern.v2_bb * drb
            return dot_vra, dot_vrb, None, None

        assert (
            dga is not None
            and dgb is not None
            and kern.grad_a is not None
            and kern.grad_b is not None
            and kern.v2_a_saa is not None
            and kern.v2_a_sab is not None
            and kern.v2_a_sbb is not None
            and kern.v2_b_saa is not None
            and kern.v2_b_sab is not None
            and kern.v2_b_sbb is not None
            and kern.ss_aa_aa is not None
            and kern.ss_aa_ab is not None
            and kern.ss_aa_bb is not None
            and kern.ss_ab_ab is not None
            and kern.ss_ab_bb is not None
            and kern.ss_bb_bb is not None
            and kern.vs_aa is not None
            and kern.vs_ab is not None
            and kern.vs_bb is not None
        )
        dsaa = 2.0 * np.sum(kern.grad_a * dga, axis=1)
        dsbb = 2.0 * np.sum(kern.grad_b * dgb, axis=1)
        dsab = np.sum(kern.grad_a * dgb + kern.grad_b * dga, axis=1)

        dot_vra = (
            kern.v2_aa * dra
            + kern.v2_ab * drb
            + kern.v2_a_saa * dsaa
            + kern.v2_a_sab * dsab
            + kern.v2_a_sbb * dsbb
        )
        dot_vrb = (
            kern.v2_ab * dra
            + kern.v2_bb * drb
            + kern.v2_b_saa * dsaa
            + kern.v2_b_sab * dsab
            + kern.v2_b_sbb * dsbb
        )
        dot_vsaa = (
            kern.v2_a_saa * dra
            + kern.v2_b_saa * drb
            + kern.ss_aa_aa * dsaa
            + kern.ss_aa_ab * dsab
            + kern.ss_aa_bb * dsbb
        )
        dot_vsab = (
            kern.v2_a_sab * dra
            + kern.v2_b_sab * drb
            + kern.ss_aa_ab * dsaa
            + kern.ss_ab_ab * dsab
            + kern.ss_ab_bb * dsbb
        )
        dot_vsbb = (
            kern.v2_a_sbb * dra
            + kern.v2_b_sbb * drb
            + kern.ss_aa_bb * dsaa
            + kern.ss_ab_bb * dsab
            + kern.ss_bb_bb * dsbb
        )
        coeff_a = w_blk[:, None] * (
            (2.0 * dot_vsaa)[:, None] * kern.grad_a
            + dot_vsab[:, None] * kern.grad_b
            + (2.0 * kern.vs_aa)[:, None] * dga
            + kern.vs_ab[:, None] * dgb
        )
        coeff_b = w_blk[:, None] * (
            (2.0 * dot_vsbb)[:, None] * kern.grad_b
            + dot_vsab[:, None] * kern.grad_a
            + (2.0 * kern.vs_bb)[:, None] * dgb
            + kern.vs_ab[:, None] * dga
        )
        return dot_vra, dot_vrb, coeff_a, coeff_b


class _SFGridKernel:
    """Reusable collinear spin-flip ``f_xc^{SF}`` contraction operator."""

    def __init__(
        self,
        basis: BasisSet,
        grid: MolecularGrid,
        density_alpha: np.ndarray,
        density_beta: np.ndarray,
        spec: FunctionalSpec,
        *,
        ao_cache: GridAOCache | None = None,
        grid_backend: GridBackend = "cpu",
        density_floor: float = _DEFAULT_DENSITY_FLOOR,
    ) -> None:
        _require_xc_support(spec, "spin_flip")
        self.basis = basis
        self.grid = grid
        self.n_ao = basis.n_ao
        self.pa_sym = _validate_ao_matrix(density_alpha, self.n_ao, "density_alpha")
        self.pb_sym = _validate_ao_matrix(density_beta, self.n_ao, "density_beta")
        self.spec = spec
        self.is_gga = spec.is_gga
        self.density_floor = density_floor
        self.resolved_grid_backend = resolve_grid_backend(grid_backend)

        ao_cache = _validate_optional_ao_cache(ao_cache)
        deriv = 1 if self.is_gga else 0
        if (
            ao_cache is not None
            and ao_cache.deriv >= deriv
            and ao_cache.grid is grid
            and ao_cache.basis is basis
        ):
            self.ao_cache = ao_cache
            self._use_ao_deriv = ao_cache.deriv
        else:
            self.ao_cache = prepare_grid_ao_cache(basis, grid, deriv=deriv)
            self._use_ao_deriv = deriv

        self._cached_kernels: list[_SFChunkKernel] | None = None
        if not spec.has_dft_xc:
            return

        arrays_per_pt = 9 if self.is_gga else 1
        est_bytes = 8 * arrays_per_pt * grid.n_grid
        if est_bytes <= _KERNEL_CACHE_CAP_BYTES:
            kernels: list[_SFChunkKernel] = []
            for _, ao_raw in self.ao_cache.iter_batches():
                ao_blk = ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                ra, ga = _chunk_density_and_grad_cpu(ao_blk, self.pa_sym, is_gga=self.is_gga)
                rb, gb = _chunk_density_and_grad_cpu(ao_blk, self.pb_sym, is_gga=self.is_gga)
                kernels.append(
                    _eval_sf_chunk_kernel(
                        spec,
                        ra,
                        rb,
                        ga,
                        gb,
                        density_floor=density_floor,
                    )
                )
            self._cached_kernels = kernels

    def contract(self, perturbation: np.ndarray) -> np.ndarray:
        """Contract ``f_xc^{SF}`` with a symmetric spin-flip AO transition density."""

        n_ao = self.n_ao
        if not self.spec.has_dft_xc:
            return np.zeros((n_ao, n_ao), dtype=np.float64)
        x_sym = _validate_ao_matrix(perturbation, n_ao, "perturbation")
        if not np.any(x_sym):
            return np.zeros((n_ao, n_ao), dtype=np.float64)

        v_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
        if self.resolved_grid_backend == "mlx_fp32":
            with _metal_cache_guard(), mx.stream(mx.gpu):
                x_gpu = mx.array(np.ascontiguousarray(x_sym, dtype=np.float32), dtype=mx.float32)
                for chunk_idx, (w_blk, ao_raw) in enumerate(self.ao_cache.iter_batches()):
                    ao_blk = (
                        ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                    )
                    kern = self._chunk_kernel(chunk_idx, ao_blk)
                    u_val, du_val, chi_gpu, dchi_gpu = _chunk_density_and_grad_metal_fp32(
                        ao_blk,
                        x_gpu,
                        is_gga=self.is_gga,
                    )
                    dot_vr, grad_coeff = self._pointwise_response(kern, w_blk, u_val, du_val)
                    v_acc += _chunk_contract_ao_metal_fp32(
                        chi_gpu,
                        dchi_gpu,
                        w_blk,
                        dot_vr,
                        grad_coeff,
                        is_gga=self.is_gga,
                    )
                del x_gpu
        else:
            for chunk_idx, (w_blk, ao_raw) in enumerate(self.ao_cache.iter_batches()):
                ao_blk = ao_raw[0] if (not self.is_gga and self._use_ao_deriv >= 1) else ao_raw
                kern = self._chunk_kernel(chunk_idx, ao_blk)
                u_val, du_val = _chunk_density_and_grad_cpu(ao_blk, x_sym, is_gga=self.is_gga)
                dot_vr, grad_coeff = self._pointwise_response(kern, w_blk, u_val, du_val)
                v_acc += _chunk_contract_ao_cpu(
                    ao_blk,
                    w_blk,
                    dot_vr,
                    grad_coeff,
                    is_gga=self.is_gga,
                )

        return np.ascontiguousarray(v_acc + v_acc.T, dtype=np.float64)

    def _chunk_kernel(self, chunk_idx: int, ao_blk: np.ndarray) -> _SFChunkKernel:
        if self._cached_kernels is not None:
            return self._cached_kernels[chunk_idx]
        ra, ga = _chunk_density_and_grad_cpu(ao_blk, self.pa_sym, is_gga=self.is_gga)
        rb, gb = _chunk_density_and_grad_cpu(ao_blk, self.pb_sym, is_gga=self.is_gga)
        return _eval_sf_chunk_kernel(
            self.spec,
            ra,
            rb,
            ga,
            gb,
            density_floor=self.density_floor,
        )

    def _pointwise_response(
        self,
        kern: _SFChunkKernel,
        w_blk: np.ndarray,
        u_val: np.ndarray,
        du_val: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if not self.is_gga:
            return kern.k_uu * u_val, None
        assert (
            du_val is not None
            and kern.k_ug is not None
            and kern.k_ss is not None
            and kern.k_gg is not None
            and kern.grad_unpol is not None
        )
        dot_vr = kern.k_uu * u_val + np.sum(kern.k_ug * du_val, axis=1)
        g_du = np.sum(kern.grad_unpol * du_val, axis=1)
        grad_coeff = w_blk[:, None] * (
            u_val[:, None] * kern.k_ug
            + (kern.k_ss * g_du)[:, None] * kern.grad_unpol
            + kern.k_gg[:, None] * du_val
        )
        return dot_vr, grad_coeff


def build_fxc_contraction_rks(
    basis: BasisSet,
    grid: MolecularGrid,
    density: np.ndarray,
    perturbation: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    ao_cache: GridAOCache | None = None,
    grid_backend: GridBackend = "cpu",
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> np.ndarray:
    """Contract the closed-shell adiabatic XC response kernel with an AO perturbation.

    Evaluates ``d V_xc(D + t P) / dt |_{t=0}`` for ``spin_state="singlet"``
    and ``d V_xc_alpha(D/2 + t P/2, D/2 - t P/2) / dt |_{t=0}`` for
    ``spin_state="triplet"``, where ``P`` is the symmetrized ``perturbation``
    matrix. For a closed-shell MO excitation vector ``X``, setting
    ``P = C_occ X C_virt^T + C_virt X^T C_occ^T`` directly yields the exact
    singlet ``(f_xc^{aa} + f_xc^{ab})`` or triplet ``(f_xc^{aa} - f_xc^{ab})``
    response potential in the AO basis.

    Args:
        basis: Validated orbital `BasisSet`.
        grid: Validated `MolecularGrid`.
        density: Closed-shell ground-state AO density matrix ``(n_ao, n_ao)``.
        perturbation: Real AO perturbation matrix ``(n_ao, n_ao)``.
        functional: Canonical functional name or `FunctionalSpec`.
        spin_state: Response spin channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        ao_cache: Optional precomputed `GridAOCache` reused across calls.
        grid_backend: Grid contraction backend, ``"cpu"`` (default) or
            ``"mlx_fp32"``.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.

    Returns:
        Contiguous symmetric float64 response matrix of shape ``(n_ao, n_ao)``.

    Raises:
        ValueError: If any input argument has an invalid type, shape, or value.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    spec = resolve_functional(functional)
    spin_norm = _require_spin_state(spin_state)
    floor = _require_pos_float(density_floor, "density_floor")
    kernel = _RKSGridKernel(
        basis,
        grid,
        density,
        spec,
        is_singlet=spin_norm == "singlet",
        ao_cache=ao_cache,
        grid_backend=grid_backend,
        density_floor=floor,
    )
    return kernel.contract(perturbation)


def build_fxc_contraction_uks(
    basis: BasisSet,
    grid: MolecularGrid,
    density_alpha: np.ndarray,
    density_beta: np.ndarray,
    perturbation_alpha: np.ndarray,
    perturbation_beta: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    ao_cache: GridAOCache | None = None,
    grid_backend: GridBackend = "cpu",
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Contract the spin-polarized collinear XC response kernel with AO perturbations.

    Evaluates ``(d V_xc_alpha / dt, d V_xc_beta / dt) |_{t=0}`` along the
    perturbed densities ``(P_alpha + t X_alpha, P_beta + t X_beta)`` in bounded
    grid chunks.

    Args:
        basis: Validated orbital `BasisSet`.
        grid: Validated `MolecularGrid`.
        density_alpha: Reference alpha spin AO density matrix ``(n_ao, n_ao)``.
        density_beta: Reference beta spin AO density matrix ``(n_ao, n_ao)``.
        perturbation_alpha: Alpha AO perturbation matrix ``(n_ao, n_ao)``.
        perturbation_beta: Beta AO perturbation matrix ``(n_ao, n_ao)``.
        functional: Canonical functional name or `FunctionalSpec`.
        ao_cache: Optional precomputed `GridAOCache` reused across calls.
        grid_backend: Grid contraction backend, ``"cpu"`` (default) or
            ``"mlx_fp32"``.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.

    Returns:
        Tuple ``(f_xc_alpha, f_xc_beta)`` of contiguous symmetric float64
        matrices of shape ``(n_ao, n_ao)``.

    Raises:
        ValueError: If any input argument has an invalid type, shape, or value.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    spec = resolve_functional(functional)
    floor = _require_pos_float(density_floor, "density_floor")
    kernel = _UKSGridKernel(
        basis,
        grid,
        density_alpha,
        density_beta,
        spec,
        ao_cache=ao_cache,
        grid_backend=grid_backend,
        density_floor=floor,
    )
    return kernel.contract(perturbation_alpha, perturbation_beta)


def build_fxc_contraction_sf(
    basis: BasisSet,
    grid: MolecularGrid,
    density_alpha: np.ndarray,
    density_beta: np.ndarray,
    perturbation: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    ao_cache: GridAOCache | None = None,
    grid_backend: GridBackend = "cpu",
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> np.ndarray:
    """Contract the collinear spin-flip XC response kernel with a transition density.

    Applies the collinear non-degenerate ALDA/AGGA spin-flip kernel with
    spin-density nodal-surface screening. Points with
    ``|rho_a - rho_b| < 1e-10`` or relative spin polarization
    ``|rho_a - rho_b| < 1e-2 * (rho_a + rho_b)`` (GGA) or
    ``1e-6 * (rho_a + rho_b)`` (LDA) are routed smoothly to the exact
    unpolarized closed-shell triplet limit ``2 * f_xc^{triplet}`` so nodal
    surfaces cannot trigger ``1 / m_z^2`` divergence while closed-shell
    references recover triplet response identically.

    Args:
        basis: Validated orbital `BasisSet`.
        grid: Validated `MolecularGrid`.
        density_alpha: Reference alpha spin AO density matrix ``(n_ao, n_ao)``.
        density_beta: Reference beta spin AO density matrix ``(n_ao, n_ao)``.
        perturbation: Spin-flip AO transition density matrix ``(n_ao, n_ao)``.
        functional: Canonical functional name or `FunctionalSpec`.
        ao_cache: Optional precomputed `GridAOCache` reused across calls.
        grid_backend: Grid contraction backend, ``"cpu"`` (default) or
            ``"mlx_fp32"``.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.

    Returns:
        Contiguous symmetric float64 response matrix of shape ``(n_ao, n_ao)``.

    Raises:
        ValueError: If any input argument has an invalid type, shape, or value.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    spec = resolve_functional(functional)
    floor = _require_pos_float(density_floor, "density_floor")
    kernel = _SFGridKernel(
        basis,
        grid,
        density_alpha,
        density_beta,
        spec,
        ao_cache=ao_cache,
        grid_backend=grid_backend,
        density_floor=floor,
    )
    return kernel.contract(perturbation)


def _transform_b_mo_block(
    b_tensor: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
    *,
    backend: TDDFTBackend = "cpu",
) -> np.ndarray:
    """Transform AO RI tensor ``(n_aux, n_ao, n_ao)`` to ``(n_aux, n_l, n_r)`` in chunks."""

    n_aux, n_ao, _ = b_tensor.shape
    n_l = int(c_left.shape[1])
    n_r = int(c_right.shape[1])
    out = np.empty((n_aux, n_l, n_r), dtype=np.float64)
    if n_aux == 0 or n_l == 0 or n_r == 0:
        return out

    if backend == "mlx_fp32":
        bytes_per_p = max(1, 4 * (n_ao * n_ao + n_ao * max(n_l, n_r) + n_l * n_r))
        p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // bytes_per_p))
        with _metal_cache_guard(), mx.stream(mx.gpu):
            cl_gpu = mx.array(np.ascontiguousarray(c_left, dtype=np.float32), dtype=mx.float32)
            cr_gpu = mx.array(np.ascontiguousarray(c_right, dtype=np.float32), dtype=mx.float32)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                b_blk = mx.array(
                    np.ascontiguousarray(b_tensor[p0:p1], dtype=np.float32),
                    dtype=mx.float32,
                )
                b_2d = mx.reshape(b_blk, (bp * n_ao, n_ao))
                tmp = mx.reshape(_gpu_gemm_fp32_nn(b_2d, cr_gpu), (bp, n_ao, n_r))
                tmp_pru = mx.reshape(
                    mx.contiguous(mx.transpose(tmp, (0, 2, 1))),
                    (bp * n_r, n_ao),
                )
                res_prl = mx.reshape(_gpu_gemm_fp32_nn(tmp_pru, cl_gpu), (bp, n_r, n_l))
                res = mx.contiguous(mx.transpose(res_prl, (0, 2, 1)))
                if c_left is c_right:
                    res = 0.5 * (res + mx.transpose(res, (0, 2, 1)))
                mx.eval(res)
                out[p0:p1] = np.asarray(res, dtype=np.float64)
                del b_blk, b_2d, tmp, tmp_pru, res_prl, res
            del cl_gpu, cr_gpu
        return out

    bytes_per_p = max(1, 8 * n_ao * max(n_l, n_r))
    p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // bytes_per_p))
    c_left_t = np.ascontiguousarray(c_left.T, dtype=np.float64)
    c_right_c = np.ascontiguousarray(c_right, dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        tmp = (b_tensor[p0:p1].reshape(bp * n_ao, n_ao) @ c_right_c).reshape(bp, n_ao, n_r)
        blk = np.matmul(c_left_t, tmp)
        if c_left is c_right:
            blk = 0.5 * (blk + blk.transpose(0, 2, 1))
        out[p0:p1] = blk
    return out


def _upload_ri_factor(factor: np.ndarray) -> mx.array:
    """Copy a host factor or slab with the same rounding as the FP32 contraction."""

    return mx.array(np.ascontiguousarray(factor, dtype=np.float32), dtype=mx.float32)


def _prepare_metal_ri_factors(
    *factors: np.ndarray | None,
) -> tuple[mx.array | np.ndarray | None, ...]:
    """Replace private MO factors after diagonal setup, within one shared chunk budget.

    The matvec closures own these arrays for one solve. Leave oversized factors on
    the host so each contraction still applies its own slab and scratch limits.
    """

    remaining = _RI_CHUNK_CAP_BYTES
    # The caller still owns all host factors during upload. Count only the
    # resident subset and the largest simultaneous FP32 staging copy.
    staging = 0
    uploads = []
    for index, factor in enumerate(factors):
        if factor is not None and 0 < factor.size * 4 <= remaining:
            upload = factor.size * 4
            remaining -= upload
            staging = max(staging, _RI_CHUNK_CAP_BYTES - remaining + upload)
            uploads.append((index, factor))
    if not uploads:
        return factors
    _admission.admit(additional_bytes=staging)
    prepared: list[mx.array | np.ndarray | None] = list(factors)
    with _metal_cache_guard(), mx.stream(mx.gpu):
        for index, factor in uploads:
            prepared[index] = _upload_ri_factor(factor)
    return tuple(prepared)


def _metal_ri_slab(factor: np.ndarray | mx.array, start: int, end: int) -> mx.array:
    if isinstance(factor, np.ndarray):
        return _upload_ri_factor(factor[start:end])
    return factor if start == 0 and end == factor.shape[0] else factor[start:end]


def _ri_coulomb_action(
    b_ov: np.ndarray | mx.array,
    x_mat: np.ndarray,
    *,
    backend: TDDFTBackend,
) -> np.ndarray:
    """Compute ``sum_P B_ov[P] * (sum_{jb} B_ov[P, j, b] X[j, b])`` in bounded slabs."""

    n_aux, n_occ, n_virt = b_ov.shape
    n_dim = n_occ * n_virt
    if n_aux == 0 or n_dim == 0:
        return np.zeros((n_occ, n_virt), dtype=np.float64)

    x_flat = np.ascontiguousarray(x_mat.ravel(), dtype=np.float64)
    if backend == "mlx_fp32":
        p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // max(1, 4 * n_dim)))
        out = np.zeros(n_dim, dtype=np.float64)
        with _metal_cache_guard(), mx.stream(mx.gpu):
            x_col = mx.array(
                np.ascontiguousarray(x_flat.reshape(n_dim, 1), dtype=np.float32),
                dtype=mx.float32,
            )
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                b_s = mx.reshape(_metal_ri_slab(b_ov, p0, p1), (p1 - p0, n_dim))
                v_q = _gpu_gemm_fp32_nn(b_s, x_col)
                v_q_t = mx.contiguous(mx.transpose(v_q))
                coul = _gpu_gemm_fp32_nn(v_q_t, b_s)
                mx.eval(coul)
                out += np.asarray(coul, dtype=np.float64).ravel()
                del b_s, v_q, v_q_t, coul
            del x_col
        return out.reshape(n_occ, n_virt)

    b_flat = b_ov.reshape(n_aux, n_dim)
    p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // max(1, 8 * n_dim)))
    out = np.zeros(n_dim, dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        b_s = b_flat[p0:p1]
        v_q = b_s @ x_flat
        out += v_q @ b_s
    return out.reshape(n_occ, n_virt)


def _ri_exchange_k1_action(
    b_oo: np.ndarray | mx.array,
    b_vv: np.ndarray | mx.array,
    x_mat: np.ndarray,
    *,
    backend: TDDFTBackend,
) -> np.ndarray:
    """Compute ``sum_P B_oo[P] @ X @ B_vv[P]`` in bounded ``P``-slabs."""

    n_aux, n_occ, _ = b_oo.shape
    n_virt = int(b_vv.shape[1])
    if n_aux == 0 or n_occ == 0 or n_virt == 0:
        return np.zeros((n_occ, n_virt), dtype=np.float64)

    if backend == "mlx_fp32":
        bytes_per_p = max(1, 4 * (n_occ * n_occ + n_virt * n_virt + 2 * n_occ * n_virt))
        p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // bytes_per_p))
        out = np.zeros((n_occ, n_virt), dtype=np.float64)
        with _metal_cache_guard(), mx.stream(mx.gpu):
            x_gpu = mx.array(np.ascontiguousarray(x_mat, dtype=np.float32), dtype=mx.float32)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                boo_s = _metal_ri_slab(b_oo, p0, p1)
                bvv_s = _metal_ri_slab(b_vv, p0, p1)
                t_2d = _gpu_gemm_fp32_nn(mx.reshape(boo_s, (bp * n_occ, n_occ)), x_gpu)
                t_i_pb = mx.reshape(
                    mx.contiguous(mx.transpose(mx.reshape(t_2d, (bp, n_occ, n_virt)), (1, 0, 2))),
                    (n_occ, bp * n_virt),
                )
                bvv_pb_a = mx.reshape(bvv_s, (bp * n_virt, n_virt))
                exch_s = _gpu_gemm_fp32_nn(t_i_pb, bvv_pb_a)
                mx.eval(exch_s)
                out += np.asarray(exch_s, dtype=np.float64)
                del boo_s, bvv_s, t_2d, t_i_pb, bvv_pb_a, exch_s
            del x_gpu
        return out

    bytes_per_p = max(1, 8 * (n_occ * n_occ + n_virt * n_virt + n_occ * n_virt))
    p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // bytes_per_p))
    out = np.zeros((n_occ, n_virt), dtype=np.float64)
    x_c = np.ascontiguousarray(x_mat, dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        t_pib = (b_oo[p0:p1].reshape(bp * n_occ, n_occ) @ x_c).reshape(bp, n_occ, n_virt)
        t_2d = np.ascontiguousarray(t_pib.transpose(1, 0, 2)).reshape(n_occ, bp * n_virt)
        bvv_2d = np.ascontiguousarray(b_vv[p0:p1]).reshape(bp * n_virt, n_virt)
        out += t_2d @ bvv_2d
    return out


def _ri_exchange_k2_action(
    b_ov: np.ndarray | mx.array,
    x_mat: np.ndarray,
    *,
    backend: TDDFTBackend,
) -> np.ndarray:
    """Compute ``sum_{P, j, b} B_ov[P, i, b] X[j, b] B_ov[P, j, a]`` in bounded slabs."""

    n_aux, n_occ, n_virt = b_ov.shape
    if n_aux == 0 or n_occ == 0 or n_virt == 0:
        return np.zeros((n_occ, n_virt), dtype=np.float64)

    if backend == "mlx_fp32":
        bytes_per_p = max(1, 4 * (n_occ * n_virt + 2 * n_occ * n_occ))
        p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // bytes_per_p))
        out = np.zeros((n_occ, n_virt), dtype=np.float64)
        with _metal_cache_guard(), mx.stream(mx.gpu):
            x_gpu = mx.array(np.ascontiguousarray(x_mat, dtype=np.float32), dtype=mx.float32)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                bov_2d = mx.reshape(_metal_ri_slab(b_ov, p0, p1), (bp * n_occ, n_virt))
                w_pij = mx.reshape(_gpu_gemm_fp32_nt(bov_2d, x_gpu), (bp, n_occ, n_occ))
                w_i_pj = mx.reshape(
                    mx.contiguous(mx.transpose(w_pij, (1, 0, 2))),
                    (n_occ, bp * n_occ),
                )
                k2_s = _gpu_gemm_fp32_nn(w_i_pj, bov_2d)
                mx.eval(k2_s)
                out += np.asarray(k2_s, dtype=np.float64)
                del bov_2d, w_pij, w_i_pj, k2_s
            del x_gpu
        return out

    bytes_per_p = max(1, 8 * (n_occ * n_virt + 2 * n_occ * n_occ))
    p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // bytes_per_p))
    out = np.zeros((n_occ, n_virt), dtype=np.float64)
    x_t = np.ascontiguousarray(x_mat.T, dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        bov_2d = b_ov[p0:p1].reshape(bp * n_occ, n_virt)
        w_pij = (bov_2d @ x_t).reshape(bp, n_occ, n_occ)
        w_2d = np.ascontiguousarray(w_pij.transpose(1, 0, 2)).reshape(n_occ, bp * n_occ)
        out += w_2d @ bov_2d
    return out


def _ri_diag_j_and_k1(
    b_oo: np.ndarray,
    b_ov: np.ndarray | None,
    b_vv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact diagonals ``(ia|ia)`` and ``(ii|aa)`` in bounded slabs."""

    n_aux, n_occ, _ = b_oo.shape
    n_virt = int(b_vv.shape[1])
    j_diag = np.zeros((n_occ, n_virt), dtype=np.float64)
    k1_diag = np.zeros((n_occ, n_virt), dtype=np.float64)
    if n_aux == 0 or n_occ == 0 or n_virt == 0:
        return j_diag, k1_diag

    bytes_per_p = max(1, 8 * (n_occ * n_virt + n_occ + n_virt))
    p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // bytes_per_p))
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        if b_ov is not None:
            bov_s = b_ov[p0:p1]
            j_diag += np.einsum("pia,pia->ia", bov_s, bov_s)
        oo_d = np.diagonal(b_oo[p0:p1], axis1=1, axis2=2)
        vv_d = np.diagonal(b_vv[p0:p1], axis1=1, axis2=2)
        k1_diag += oo_d.T @ vv_d
    return j_diag, k1_diag


def _inherit_ks_options(
    result: RKSResult | UKSResult,
    functional: str | FunctionalSpec | None,
    grid: MolecularGrid | None,
    density_floor: float | None,
    name: str,
    request: _XCRequest,
) -> tuple[FunctionalSpec, MolecularGrid | None, float]:
    """Fill omitted options with those of the SCF, and check the functional for ``request``.

    The grid stays ``None`` if it has to be built from ``result.grid_level``. An unsupported
    functional is refused here, before a solver builds a grid or integrals.
    """

    model = result.ks_model
    if model is None:
        spec = resolve_functional(result.functional if functional is None else functional)
        _require_xc_support(spec, request)
        return spec, grid, _DEFAULT_DENSITY_FLOOR if density_floor is None else density_floor
    if result.functional != model.functional.name or (
        model.grid_fingerprint is not None
        and (result.grid_level, result.grid_points) != (model.grid_level, model.grid_points)
    ):
        msg = (
            f"{name}.functional, grid_level or grid_points does not match {name}.ks_model. Pass "
            "the result as returned by the SCF, and use the functional and grid arguments to "
            "select another response method"
        )
        raise ValueError(msg)
    spec = model.functional if functional is None else resolve_functional(functional)
    _require_xc_support(spec, request)
    if density_floor is None:
        density_floor = model.density_floor
    return (
        spec,
        model.grid if grid is None else grid,
        _DEFAULT_DENSITY_FLOOR if density_floor is None else density_floor,
    )


def _resolve_ks_models(
    result: RKSResult | UKSResult,
    spec: FunctionalSpec,
    basis: BasisSet,
    grid: MolecularGrid | None,
    density_floor: float,
    *,
    is_grid_omitted: bool,
    name: str,
    method: str,
) -> tuple[KSModel | None, KSModel]:
    """Return the models of the SCF and of the response, and compare them.

    An explicit override that changes the model raises a warning. Omitting the grid asks for
    the one of the SCF, so another grid is then an error. Neither model keeps a reference to
    the grid, because no later step inherits from a response.
    """

    if grid is not None and spec.has_dft_xc:
        _validate_grid_geometry(grid, basis)
    response_model = KSModel.from_inputs(spec, density_floor, grid).without_grid()
    if result.ks_model is None:
        return None, response_model
    scf_model = result.ks_model.without_grid()
    if (
        is_grid_omitted
        and scf_model.grid_fingerprint is not None
        and response_model.grid_fingerprint is not None
        and response_model.grid_fingerprint != scf_model.grid_fingerprint
    ):
        source = (
            f"The grid rebuilt from {name}.grid_level"
            if result.ks_model.grid is None
            else f"{name}.ks_model.grid"
        )
        msg = (
            f"{source} is not the grid that the SCF used. Pass the SCF grid as grid, or rerun "
            "the SCF"
        )
        raise ValueError(msg)
    differences = response_model.differences_from(scf_model)
    if differences:
        msg = (
            f"{method} uses another Kohn-Sham model than its SCF reference: "
            f"{', '.join(differences)}. The orbitals and the response kernel then belong to "
            "different methods. Omit functional, grid and density_floor to use those of the SCF"
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return scf_model, response_model


@dataclass(frozen=True)
class _ValidatedLRTensor:
    """Trusted internal range-separated RI tensor bound to its basis fingerprints and omega."""

    tensor: np.ndarray
    orb_basis_fingerprint: str
    aux_basis_fingerprint: str
    omega: float


def _wrap_trusted_b_lr_tensor(
    tensor: np.ndarray,
    orb_basis: BasisSet,
    aux_basis: BasisSet,
    omega: float,
) -> _ValidatedLRTensor:
    """Bind an internally built or already-validated ``B_lr(omega)`` to its identity.

    Internal callers such as ``mol_tda_grad`` that invoke ``run_ri_tda`` more than
    once on the same pre-validated factor can pass this wrapper as ``b_lr_tensor``
    to skip repeated 2c eigendecompositions and 3c probe integrals while still
    checking basis fingerprints and ``omega`` in O(1).
    """

    if not isinstance(orb_basis, BasisSet):
        msg = f"orb_basis must be a BasisSet, got {type(orb_basis).__name__}"
        raise ValueError(msg)
    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    w_val = _require_finite_real(omega, "omega")
    if w_val < 0.0:
        msg = f"omega must be nonnegative, got {w_val!r}"
        raise ValueError(msg)
    arr = _as_real_array(tensor, "b_lr_tensor")
    n_ao = orb_basis.n_ao
    if arr.ndim != 3 or arr.shape[1:] != (n_ao, n_ao):
        msg = f"b_lr_tensor must have shape (n_aux_lr, {n_ao}, {n_ao}), got {arr.shape}"
        raise ValueError(msg)
    return _ValidatedLRTensor(
        tensor=_contiguous_ri_factor(arr),
        orb_basis_fingerprint=compute_basis_fingerprint(orb_basis),
        aux_basis_fingerprint=compute_basis_fingerprint(aux_basis),
        omega=w_val,
    )


def _symmetry_check_chunk(n_ao: int) -> int:
    return max(1, min(64, _RI_CHUNK_CAP_BYTES // max(1, 24 * n_ao * n_ao)))


def _check_chunked_finite_only(tensor: np.ndarray, name: str, *, chunk: int) -> None:
    for p0 in range(0, tensor.shape[0], chunk):
        if not np.all(np.isfinite(tensor[p0 : p0 + chunk])):
            msg = f"{name} must contain only finite values"
            raise ValueError(msg)


def _coerce_3d_f64_lr_array(
    value: np.ndarray,
    n_ao: int,
    *,
    require_nonempty: bool,
) -> np.ndarray:
    raw = _as_real_array(value, "b_lr_tensor")
    min_aux = 1 if require_nonempty else 0
    if raw.ndim != 3 or raw.shape[0] < min_aux or raw.shape[1:] != (n_ao, n_ao):
        if require_nonempty:
            msg = (
                f"b_lr_tensor must be a nonempty finite float64 array of shape "
                f"(n_aux_lr, {n_ao}, {n_ao}) with n_aux_lr >= 1, got {raw.shape}"
            )
        else:
            msg = (
                f"b_lr_tensor must be a finite float64 array of shape "
                f"(n_aux_lr, {n_ao}, {n_ao}), got {raw.shape}"
            )
        raise ValueError(msg)
    return _contiguous_ri_factor(raw)


def _resolve_basis_and_grid(
    system: MolecularSystem,
    basis: str | BasisSet,
    aux_basis: str | BasisSet | None,
    grid: MolecularGrid | None,
    default_grid_level: Literal["coarse", "medium", "fine"],
    spec: FunctionalSpec,
    n_ao: int,
) -> tuple[BasisSet, str | None, BasisSet | None, MolecularGrid | None]:
    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)

    basis_name: str | None = None
    if isinstance(basis, str):
        basis_name = basis
        orb_basis = load_basis(system, basis)
    elif isinstance(basis, BasisSet):
        orb_basis = basis
        _validate_basis_matches_system(system, orb_basis, "basis")
    else:
        msg = f"basis must be a basis name string or BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)

    if orb_basis.n_ao != n_ao:
        msg = f"basis.n_ao ({orb_basis.n_ao}) does not match integrals.n_ao ({n_ao})"
        raise ValueError(msg)

    scf_aux: BasisSet | None = None
    if aux_basis is not None:
        if isinstance(aux_basis, str):
            scf_aux = load_basis(system, aux_basis)
        elif isinstance(aux_basis, BasisSet):
            scf_aux = aux_basis
            _validate_basis_matches_system(system, scf_aux, "aux_basis")
        else:
            msg = (
                "aux_basis must be a basis name string, BasisSet, or None, "
                f"got {type(aux_basis).__name__}"
            )
            raise ValueError(msg)

    mol_grid: MolecularGrid | None
    if grid is not None:
        if not isinstance(grid, MolecularGrid):
            msg = f"grid must be a MolecularGrid or None, got {type(grid).__name__}"
            raise ValueError(msg)
        mol_grid = grid
    elif spec.has_dft_xc:
        mol_grid = build_molecular_grid(system, level=default_grid_level)
    else:
        mol_grid = None

    return orb_basis, basis_name, scf_aux, mol_grid


def _select_lr_probe_basis(orb_basis: BasisSet) -> tuple[BasisSet, np.ndarray | None]:
    """Select a bounded AO shell subset to probe ``b_lr_tensor`` without full 3c materialization."""

    if orb_basis.n_ao <= _LR_PROBE_MAX_AO:
        return orb_basis, None

    shells = orb_basis.shells
    n_sh = len(shells)
    starts = np.empty(n_sh, dtype=np.intp)
    pos = 0
    max_l_idx = 0
    for idx, sh in enumerate(shells):
        starts[idx] = pos
        pos += sh.n_functions
        if (
            sh.angular_momentum == orb_basis.max_l
            and shells[max_l_idx].angular_momentum != orb_basis.max_l
        ):
            max_l_idx = idx

    chosen: list[int] = []
    chosen_set: set[int] = set()
    total_ao = 0
    for must_idx in (0, max_l_idx, n_sh - 1):
        if must_idx not in chosen_set:
            chosen.append(must_idx)
            chosen_set.add(must_idx)
            total_ao += shells[must_idx].n_functions

    seen_atoms = {shells[i].atom_index for i in chosen}
    for idx, sh in enumerate(shells):
        if sh.atom_index not in seen_atoms and total_ao + sh.n_functions <= _LR_PROBE_MAX_AO:
            chosen.append(idx)
            chosen_set.add(idx)
            seen_atoms.add(sh.atom_index)
            total_ao += sh.n_functions

    step = max(1, n_sh // 8)
    for idx in range(0, n_sh, step):
        if idx not in chosen_set and total_ao + shells[idx].n_functions <= _LR_PROBE_MAX_AO:
            chosen.append(idx)
            chosen_set.add(idx)
            total_ao += shells[idx].n_functions

    chosen.sort()
    probe_shells = tuple(shells[i] for i in chosen)
    idx_list: list[int] = []
    for i in chosen:
        s0 = int(starts[i])
        idx_list.extend(range(s0, s0 + shells[i].n_functions))
    probe_orb = BasisSet(
        name="lr-verify-probe",
        role="orbital",
        spherical=orb_basis.spherical,
        shells=probe_shells,
        n_ao=len(idx_list),
        max_l=max(sh.angular_momentum for sh in probe_shells),
    )
    return probe_orb, np.asarray(idx_list, dtype=np.intp)


def _check_inferred_aux_matches_inputs(
    lr_aux: BasisSet,
    scf_result: RKSResult | UKSResult,
    integrals: RIIntegrals,
    scf_name: str,
    *,
    for_supplied_b_lr: bool,
) -> None:
    lr_aux_fp = compute_basis_fingerprint(lr_aux)
    for src_label, recorded_fp in (
        (scf_name, getattr(scf_result, "aux_basis_fingerprint", None)),
        ("integrals", getattr(integrals, "aux_basis_fingerprint", None)),
    ):
        if recorded_fp is not None and recorded_fp != lr_aux_fp:
            if for_supplied_b_lr:
                msg = (
                    f"cannot verify supplied b_lr_tensor against default auxiliary basis "
                    f"{lr_aux.name!r} because {src_label} used another auxiliary basis. "
                    "Pass the matching aux_basis explicitly"
                )
            else:
                msg = (
                    f"{src_label} SCF auxiliary basis fingerprint does not match "
                    f"default aux_basis {lr_aux.name!r}. Pass the matching aux_basis explicitly"
                )
            raise ValueError(msg)
    if integrals.n_aux > lr_aux.n_ao:
        msg = (
            f"default auxiliary basis {lr_aux.name!r} ({lr_aux.n_ao} functions) does not "
            f"match integrals.n_aux ({integrals.n_aux}). Pass the matching aux_basis explicitly"
        )
        raise ValueError(msg)


def _validate_supplied_b_lr_tensor(
    b_lr_tensor: np.ndarray,
    *,
    system: MolecularSystem,
    orb_basis: BasisSet,
    scf_aux: BasisSet | None,
    omega: float,
    scf_result: RKSResult | UKSResult,
    integrals: RIIntegrals,
    scf_name: str,
) -> np.ndarray:
    """Check shape, slice symmetry, metric rank, and sampled 4c RI consistency of ``b_lr_tensor``.

    For ``orb_basis.n_ao > _LR_PROBE_MAX_AO`` this probes a strided AO shell
    subset to keep memory bounded, serving as a consistency check against wrong
    ``omega`` or basis inputs rather than an element-by-element proof.
    """

    n_ao = orb_basis.n_ao
    arr = _coerce_3d_f64_lr_array(b_lr_tensor, n_ao, require_nonempty=True)
    _check_chunked_finite_and_symmetric(
        arr,
        "b_lr_tensor",
        chunk=_symmetry_check_chunk(n_ao),
    )

    if scf_aux is not None:
        lr_aux = scf_aux
    else:
        try:
            default_aux_name = default_aux_basis(orb_basis.name, role="jkfit")
            lr_aux = load_basis(system, default_aux_name)
        except ValueError as exc:
            msg = (
                f"cannot verify supplied b_lr_tensor for orbital basis "
                f"{orb_basis.name!r} without aux_basis. Pass aux_basis explicitly"
            )
            raise ValueError(msg) from exc
        _check_inferred_aux_matches_inputs(
            lr_aux,
            scf_result,
            integrals,
            scf_name,
            for_supplied_b_lr=True,
        )

    n_aux_lr = int(arr.shape[0])
    n_aux = lr_aux.n_ao
    if n_aux_lr > n_aux:
        msg = (
            f"b_lr_tensor auxiliary dimension ({n_aux_lr}) exceeds "
            f"aux_basis ({lr_aux.name!r}) function count ({n_aux})"
        )
        raise ValueError(msg)

    j2c_lr = _symmetrize_matrix(compute_eri_2c_lr(lr_aux, omega))
    with np.errstate(over="ignore", invalid="ignore"):
        evals, evecs = scipy.linalg.eigh(j2c_lr, check_finite=False)
    del j2c_lr
    if not np.all(np.isfinite(evals)) or float(evals[0]) < -1e-8:
        msg = f"J_2c_lr metric is invalid for aux_basis {lr_aux.name!r} and omega={omega!r}"
        raise ValueError(msg)

    n_eff_default = int(np.sum(evals > _LR_DEFAULT_LINDEP))
    min_kept = float(evals[n_aux - n_aux_lr])
    max_dropped = float(evals[n_aux - n_aux_lr - 1]) if n_aux_lr < n_aux else 0.0
    if min_kept <= 0.0 or (
        n_aux_lr != n_eff_default
        and (min_kept <= 1e-15 or max_dropped > _LR_MAX_CUSTOM_LINDEP)
    ):
        msg = (
            f"b_lr_tensor auxiliary dimension ({n_aux_lr}) does not match "
            f"expected rank ({n_eff_default}) for aux_basis {lr_aux.name!r} "
            f"and omega={omega!r}"
        )
        raise ValueError(msg)

    probe_orb, idx_arr = _select_lr_probe_basis(orb_basis)
    e3_probe = compute_eri_3c_lr(probe_orb, lr_aux, omega).reshape(n_aux, -1)
    evals_keep = evals[n_aux - n_aux_lr :]
    evecs_keep = evecs[:, n_aux - n_aux_lr :]
    if idx_arr is None:
        b_in = arr.reshape(n_aux_lr, -1)
    else:
        m_probe = int(idx_arr.size * idx_arr.size)
        b_in = np.empty((n_aux_lr, m_probe), dtype=np.float64)
        row_idx = idx_arr[:, None]
        col_idx = idx_arr[None, :]
        p_blk = max(1, min(n_aux_lr, _RI_CHUNK_CAP_BYTES // max(1, 8 * m_probe)))
        for p0 in range(0, n_aux_lr, p_blk):
            p1 = min(n_aux_lr, p0 + p_blk)
            b_in[p0:p1] = arr[p0:p1, row_idx, col_idx].reshape(p1 - p0, m_probe)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        b_exp = (1.0 / np.sqrt(evals_keep))[:, None] * (evecs_keep.T @ e3_probe)
        g_exp = b_exp.T @ b_exp
        g_in = b_in.T @ b_in
    scale = max(float(np.max(np.abs(g_exp))), float(np.max(np.abs(g_in))))
    tol = max(_LR_GRAM_ABS_TOL, _LR_GRAM_REL_TOL * scale)
    finite_ok = bool(np.all(np.isfinite(g_exp)) and np.all(np.isfinite(g_in)))
    g_exp -= g_in
    diff = float(np.max(np.abs(g_exp)))
    if not (finite_ok and math.isfinite(diff) and diff <= tol):
        msg = (
            f"b_lr_tensor does not match system, basis ({orb_basis.name!r}), "
            f"aux_basis ({lr_aux.name!r}), or omega={omega!r} "
            f"(max 4c RI error {diff:.3e} > {tol:.1e}). Rebuild b_lr_tensor for "
            "these inputs, pass matching aux_basis, or omit b_lr_tensor"
        )
        raise ValueError(msg)
    return arr


def _validate_trusted_b_lr_wrapper(
    wrapped: _ValidatedLRTensor,
    *,
    orb_basis: BasisSet,
    scf_aux: BasisSet | None,
    omega: float,
    scf_result: RKSResult | UKSResult,
    integrals: RIIntegrals,
    scf_name: str,
) -> np.ndarray:
    n_ao = orb_basis.n_ao
    arr = wrapped.tensor
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1:] != (n_ao, n_ao):
        msg = (
            f"b_lr_tensor must have shape (n_aux_lr, {n_ao}, {n_ao}) with n_aux_lr >= 1, "
            f"got {arr.shape}"
        )
        raise ValueError(msg)
    if wrapped.omega != omega:
        msg = f"trusted b_lr_tensor omega ({wrapped.omega!r}) does not match omega={omega!r}"
        raise ValueError(msg)
    if wrapped.orb_basis_fingerprint != compute_basis_fingerprint(orb_basis):
        msg = "trusted b_lr_tensor orbital basis fingerprint does not match basis"
        raise ValueError(msg)
    if scf_aux is not None and wrapped.aux_basis_fingerprint != compute_basis_fingerprint(scf_aux):
        msg = "trusted b_lr_tensor auxiliary basis fingerprint does not match aux_basis"
        raise ValueError(msg)
    for src_label, recorded_fp in (
        (scf_name, getattr(scf_result, "aux_basis_fingerprint", None)),
        ("integrals", getattr(integrals, "aux_basis_fingerprint", None)),
    ):
        if recorded_fp is not None and recorded_fp != wrapped.aux_basis_fingerprint:
            msg = (
                f"trusted b_lr_tensor auxiliary basis fingerprint does not match {src_label}"
            )
            raise ValueError(msg)
    return arr


def _resolve_b_lr_tensor(
    system: MolecularSystem,
    orb_basis: BasisSet,
    basis_name: str | None,
    scf_aux: BasisSet | None,
    b_lr_tensor: np.ndarray | _ValidatedLRTensor | None,
    spec: FunctionalSpec,
    *,
    scf_result: RKSResult | UKSResult,
    integrals: RIIntegrals,
    scf_name: str,
) -> np.ndarray | None:
    n_ao = orb_basis.n_ao
    if spec.lr_exchange_beta == 0.0:
        if isinstance(b_lr_tensor, _ValidatedLRTensor):
            if b_lr_tensor.tensor.ndim != 3 or b_lr_tensor.tensor.shape[1:] != (n_ao, n_ao):
                msg = (
                    f"b_lr_tensor must have shape (n_aux_lr, {n_ao}, {n_ao}), "
                    f"got {b_lr_tensor.tensor.shape}"
                )
                raise ValueError(msg)
        elif b_lr_tensor is not None:
            arr = _coerce_3d_f64_lr_array(b_lr_tensor, n_ao, require_nonempty=False)
            _check_chunked_finite_only(arr, "b_lr_tensor", chunk=_symmetry_check_chunk(n_ao))
        return None

    omega = spec.range_sep_omega_bohr_inv
    if omega == 0.0:
        if isinstance(b_lr_tensor, _ValidatedLRTensor):
            if b_lr_tensor.omega != 0.0 or b_lr_tensor.tensor.shape != (0, n_ao, n_ao):
                msg = (
                    f"b_lr_tensor shape {b_lr_tensor.tensor.shape} does not match empty "
                    f"range-separated tensor (0, {n_ao}, {n_ao}) for omega=0.0"
                )
                raise ValueError(msg)
        elif b_lr_tensor is not None:
            arr = _coerce_3d_f64_lr_array(b_lr_tensor, n_ao, require_nonempty=False)
            if arr.shape != (0, n_ao, n_ao):
                msg = (
                    f"b_lr_tensor shape {arr.shape} does not match empty "
                    f"range-separated tensor (0, {n_ao}, {n_ao}) for omega=0.0"
                )
                raise ValueError(msg)
        return None

    if isinstance(b_lr_tensor, _ValidatedLRTensor):
        return _validate_trusted_b_lr_wrapper(
            b_lr_tensor,
            orb_basis=orb_basis,
            scf_aux=scf_aux,
            omega=omega,
            scf_result=scf_result,
            integrals=integrals,
            scf_name=scf_name,
        )

    if b_lr_tensor is not None:
        return _validate_supplied_b_lr_tensor(
            b_lr_tensor,
            system=system,
            orb_basis=orb_basis,
            scf_aux=scf_aux,
            omega=omega,
            scf_result=scf_result,
            integrals=integrals,
            scf_name=scf_name,
        )

    eff_aux = scf_aux
    if eff_aux is None and basis_name is not None:
        eff_aux = load_basis(system, default_aux_basis(basis_name, role="jkfit"))
        _check_inferred_aux_matches_inputs(
            eff_aux,
            scf_result,
            integrals,
            scf_name,
            for_supplied_b_lr=False,
        )
    if eff_aux is None:
        msg = (
            f"range-separated functional {spec.name!r} "
            f"(beta={spec.lr_exchange_beta}, omega={omega}) "
            "requires b_lr_tensor or aux_basis"
        )
        raise ValueError(msg)
    b_lr = build_ri_b_lr_tensor(orb_basis, eff_aux, omega)
    if b_lr.shape[0] < 1:
        msg = (
            f"range-separated functional {spec.name!r} produced an empty "
            "b_lr_tensor from aux_basis"
        )
        raise ValueError(msg)
    return b_lr


def _resolve_dipole_ao(
    n_ao: int,
    orb_basis: BasisSet,
    dipole_ao: np.ndarray | None,
) -> np.ndarray:
    if dipole_ao is not None:
        arr = _as_real_f64_contiguous(dipole_ao, "dipole_ao")
        if arr.shape != (3, n_ao, n_ao):
            msg = f"dipole_ao must have shape (3, {n_ao}, {n_ao}), got {arr.shape}"
            raise ValueError(msg)
        _check_chunked_finite_and_symmetric(arr, "dipole_ao")
        return np.ascontiguousarray(0.5 * arr + 0.5 * arr.transpose(0, 2, 1), dtype=np.float64)
    return compute_dipole_integrals(orb_basis)


def _transform_dipole_ao_ov(
    dipole_ao: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
) -> np.ndarray:
    n_occ = int(c_occ.shape[1])
    n_vir = int(c_vir.shape[1])
    r_ov = np.empty((3, n_occ, n_vir), dtype=np.float64)
    if n_occ == 0 or n_vir == 0:
        return r_ov
    for axis in range(3):
        if n_occ <= n_vir:
            r_ov[axis] = (c_occ.T @ dipole_ao[axis]) @ c_vir
        else:
            r_ov[axis] = c_occ.T @ (dipole_ao[axis] @ c_vir)
    return r_ov


def _mgs_orthonormalize_columns(
    basis: np.ndarray,
    candidates: np.ndarray,
    *,
    norm_tol: float = 1e-12,
) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt orthonormalization against ``basis``."""

    accepted: list[np.ndarray] = []
    n_basis = basis.shape[1]
    for col_idx in range(candidates.shape[1]):
        vec = np.array(candidates[:, col_idx], dtype=np.float64, copy=True)
        for _ in range(2):
            if n_basis > 0:
                vec -= basis @ (basis.T @ vec)
            for prev in accepted:
                vec -= float(np.dot(prev, vec)) * prev
        nrm = float(np.linalg.norm(vec))
        if np.isfinite(nrm) and nrm > norm_tol:
            accepted.append(vec / nrm)
    if not accepted:
        return np.empty((basis.shape[0], 0), dtype=np.float64)
    return np.column_stack(accepted)


def _casida_eigh_projected(
    m_plus: np.ndarray,
    m_minus: np.ndarray,
    *,
    spin_label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the projected Casida eigenproblem ``M_- M_+ u = omega^2 u``.

    Fails closed with a descriptive `ValueError` whenever either ``M_-``
    (``A - B``) or ``M_+`` (``A + B``) encounters a zero or negative
    eigenvalue.
    """

    mp_sym = 0.5 * (m_plus + m_plus.T)
    mm_sym = 0.5 * (m_minus + m_minus.T)
    evals_m, evecs_m = scipy.linalg.eigh(mm_sym, check_finite=False)
    min_mm = float(evals_m[0])
    if not math.isfinite(min_mm) or min_mm <= _INSTABILITY_TOL:
        msg = (
            f"Casida RI-TDDFT ({spin_label}) encountered Kohn-Sham instability: "
            f"(A - B) is not positive definite (min eigenvalue = {min_mm:.3e} Ha)"
        )
        raise ValueError(msg)

    sqrt_m = np.sqrt(evals_m)
    inv_sqrt_m = 1.0 / sqrt_m
    mm_half = (evecs_m * sqrt_m[None, :]) @ evecs_m.T
    mm_inv_half = (evecs_m * inv_sqrt_m[None, :]) @ evecs_m.T

    omega_mat = mm_half @ mp_sym @ mm_half
    omega_mat = 0.5 * (omega_mat + omega_mat.T)
    evals_w2, evecs_z = scipy.linalg.eigh(omega_mat, check_finite=False)
    min_w2 = float(evals_w2[0])
    if not math.isfinite(min_w2) or min_w2 <= _INSTABILITY_TOL:
        min_mp = float(scipy.linalg.eigvalsh(mp_sym, check_finite=False)[0])
        msg = (
            f"Casida RI-TDDFT ({spin_label}) encountered Kohn-Sham instability: "
            f"(A + B) is not positive definite (min eigenvalue of (A + B) = {min_mp:.3e} Ha, "
            f"min omega^2 = {min_w2:.3e} Ha^2)"
        )
        raise ValueError(msg)

    omegas = np.sqrt(evals_w2)
    inv_sqrt_w = 1.0 / np.sqrt(omegas)
    sqrt_w = np.sqrt(omegas)
    c_u = (mm_half @ evecs_z) * inv_sqrt_w[None, :]
    c_v = (mm_inv_half @ evecs_z) * sqrt_w[None, :]
    return omegas, c_u, c_v


def _search_skipped_casida_roots(
    matvec_plus: Callable[[np.ndarray], np.ndarray],
    matvec_minus: Callable[[np.ndarray], np.ndarray],
    diag_plus: np.ndarray,
    diag_minus: np.ndarray,
    omegas: np.ndarray,
    u_vecs: np.ndarray,
    v_vecs: np.ndarray,
    *,
    tol: float,
    antisymmetry_tol: float | None,
    max_steps: int,
    search_round: int,
) -> tuple[Literal["found", "certified", "unresolved"], np.ndarray, int]:
    """Look for a Casida root below the highest converged root.

    Small residuals show that each root is a root, not that it is among the lowest.
    A root that no basis vector couples to leaves no trace in the residuals.

    Let ``theta`` be the highest converged root. When ``A + B`` and ``A - B`` are
    positive definite, the symmetric matrix
    ``[[A - theta, B], [B, A + theta]]`` acting on ``(X, Y)`` has one negative
    eigenvalue for each root below ``theta``. Without the converged roots
    ``(X_i, Y_i)`` and ``(Y_i, X_i)``, a negative eigenvalue marks a skipped root or
    an instability. Those roots are removed by keeping vectors orthogonal to
    ``(X_i, -Y_i)`` and ``(Y_i, -X_i)``.

    The missed-root check of `davidson_eigensolver` does the search. It starts from
    one random vector, so ``"certified"`` means that it converged without finding a
    lower root. It is strong evidence, not a proof.

    Returns:
        Tuple ``(status, new_vecs, steps)``. The columns of ``new_vecs`` are the
        ``X`` and ``Y`` parts to add to the subspace when ``status`` is ``"found"``.
        Each step applies both operators once.
    """

    n_dim, n_conv = u_vecs.shape
    theta = float(omegas[-1])
    x_conv = 0.5 * (u_vecs + v_vecs)
    y_conv = 0.5 * (u_vecs - v_vecs)
    removed, _ = np.linalg.qr(np.block([[x_conv, y_conv], [-y_conv, -x_conv]]))

    def shifted_matvec(vec: np.ndarray) -> np.ndarray:
        x_vec, y_vec = vec[:n_dim], vec[n_dim:]
        s_plus = matvec_plus(x_vec + y_vec)
        s_minus = matvec_minus(x_vec - y_vec)
        out = np.concatenate(
            [
                0.5 * (s_plus + s_minus) - theta * x_vec,
                0.5 * (s_plus - s_minus) + theta * y_vec,
            ]
        )
        return out - removed @ (removed.T @ out)

    diag_a = 0.5 * (diag_plus + diag_minus)
    diag_shifted = np.concatenate([diag_a - theta, diag_a + theta])
    # The shared check only passes vectors orthogonal to ``removed``. With zeros for the
    # removed roots, it looks for eigenvalues below zero.
    status, found, _, steps = _certify_orthogonal_complement(
        shifted_matvec,
        diag_shifted,
        removed,
        np.zeros_like(removed),
        np.zeros(2 * n_conv, dtype=np.float64),
        np.argsort(diag_shifted, kind="mergesort"),
        tol_val=tol,
        anti_tol_val=antisymmetry_tol,
        max_add=4,
        max_steps=max_steps,
        probe_round=search_round,
    )
    return status, np.hstack([found[:n_dim], found[n_dim:]]), steps


def _solve_casida_rpa(
    matvec_plus: Callable[[np.ndarray], np.ndarray],
    matvec_minus: Callable[[np.ndarray], np.ndarray],
    diag_plus: np.ndarray,
    diag_minus: np.ndarray,
    n_roots: int,
    *,
    spin_label: str,
    tol: float,
    max_iter: int,
    fp32_operator: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
    """Solve full Casida RPA via direct diagonalization or paired-subspace Davidson.

    The iterative branch reports convergence only when the residuals are small and
    `_search_skipped_casida_roots` finds no lower root. All searches together may use
    at most ``max_iter`` steps.
    """

    n_dim = int(diag_plus.shape[0])
    eff_tol = max(tol, _FP32_DAVIDSON_TOL_FLOOR) if fp32_operator else tol

    if n_dim <= _DIRECT_CASIDA_MAX_DIM or (n_dim <= 128 and n_roots * 2 >= n_dim):
        mp_mat = np.empty((n_dim, n_dim), dtype=np.float64)
        mm_mat = np.empty((n_dim, n_dim), dtype=np.float64)
        eye_v = np.zeros(n_dim, dtype=np.float64)
        for j in range(n_dim):
            eye_v[j] = 1.0
            mp_mat[:, j] = matvec_plus(eye_v)
            mm_mat[:, j] = matvec_minus(eye_v)
            eye_v[j] = 0.0
        omegas, u_vecs, v_vecs = _casida_eigh_projected(
            mp_mat, mm_mat, spin_label=spin_label
        )
        w_req = np.ascontiguousarray(omegas[:n_roots], dtype=np.float64)
        u_req = u_vecs[:, :n_roots]
        v_req = v_vecs[:, :n_roots]
        x_req = np.ascontiguousarray(0.5 * (u_req + v_req), dtype=np.float64)
        y_req = np.ascontiguousarray(0.5 * (u_req - v_req), dtype=np.float64)
        return w_req, x_req, y_req, True, 1

    # Check diagonal necessary condition for positive definiteness of (A - B).
    min_dm = float(np.min(diag_minus))
    if not math.isfinite(min_dm) or min_dm <= _INSTABILITY_TOL:
        msg = (
            f"Casida RI-TDDFT ({spin_label}) encountered Kohn-Sham instability: "
            f"(A - B) has non-positive diagonal entry ({min_dm:.3e} Ha)"
        )
        raise ValueError(msg)

    max_sub = min(n_dim, max(12 * n_roots, 2 * n_roots + 48, 64))
    w_diag_est = np.sqrt(np.maximum(diag_plus * diag_minus, 0.0))
    order = np.argsort(w_diag_est, kind="mergesort")
    init_dim = min(n_dim, max_sub, max(n_roots + 8, 2 * n_roots + 4, 16))
    while init_dim < min(n_dim, max_sub):
        if w_diag_est[order[init_dim]] - w_diag_est[order[init_dim - 1]] <= 1e-4:
            init_dim += 1
        else:
            break

    v_sub = np.zeros((n_dim, init_dim), dtype=np.float64)
    for col, idx in enumerate(order[:init_dim]):
        v_sub[int(idx), col] = 1.0

    p_sub = np.column_stack([matvec_plus(v_sub[:, j]) for j in range(init_dim)])
    q_sub = np.column_stack([matvec_minus(v_sub[:, j]) for j in range(init_dim)])

    shift_floor = 1e-4
    fallback_cursor = init_dim
    search_round = 0
    search_steps = 0
    converged = False
    iters = 0
    best_omegas = np.empty(n_roots, dtype=np.float64)
    best_u = np.empty((n_dim, n_roots), dtype=np.float64)
    best_v = np.empty((n_dim, n_roots), dtype=np.float64)

    def _next_fallback_unit(basis_v: np.ndarray) -> np.ndarray:
        nonlocal fallback_cursor
        for _ in range(n_dim):
            idx = int(order[fallback_cursor % n_dim])
            fallback_cursor += 1
            unit = np.zeros(n_dim, dtype=np.float64)
            unit[idx] = 1.0
            cand = _mgs_orthonormalize_columns(basis_v, unit[:, None])
            if cand.shape[1] > 0:
                return cand
        return np.empty((n_dim, 0), dtype=np.float64)

    for it in range(1, max_iter + 1):
        iters = it
        m_plus = v_sub.T @ p_sub
        m_minus = v_sub.T @ q_sub
        omegas, c_u_all, c_v_all = _casida_eigh_projected(
            m_plus, m_minus, spin_label=spin_label
        )
        best_omegas = omegas[:n_roots]
        c_u = c_u_all[:, :n_roots]
        c_v = c_v_all[:, :n_roots]
        best_u = v_sub @ c_u
        best_v = v_sub @ c_v
        res_plus = (p_sub @ c_u) - best_v * best_omegas[None, :]
        res_minus = (q_sub @ c_v) - best_u * best_omegas[None, :]
        if fp32_operator:
            in_sub_plus = v_sub.T @ res_plus
            in_sub_minus = v_sub.T @ res_minus
            res_plus_eff = res_plus - v_sub @ in_sub_plus
            res_minus_eff = res_minus - v_sub @ in_sub_minus
            res_norms = np.maximum(
                np.linalg.norm(res_plus_eff, axis=0),
                np.linalg.norm(res_minus_eff, axis=0),
            )
            anti_norms = np.maximum(
                np.linalg.norm(in_sub_plus, axis=0),
                np.linalg.norm(in_sub_minus, axis=0),
            )
            sub_converged = (
                float(np.max(res_norms)) <= eff_tol
                and float(np.max(anti_norms)) <= _FP32_ANTISYMMETRY_TOL
            )
        else:
            res_plus_eff = res_plus
            res_minus_eff = res_minus
            res_norms = np.maximum(
                np.linalg.norm(res_plus, axis=0),
                np.linalg.norm(res_minus, axis=0),
            )
            sub_converged = float(np.max(res_norms)) <= eff_tol
        corr_list: list[np.ndarray] = []
        if sub_converged:
            if v_sub.shape[1] == n_dim:
                converged = True  # A basis of the whole space cannot skip a root.
                break
            search_round += 1
            status, skipped, steps = _search_skipped_casida_roots(
                matvec_plus,
                matvec_minus,
                diag_plus,
                diag_minus,
                best_omegas,
                best_u,
                best_v,
                tol=eff_tol,
                antisymmetry_tol=_FP32_ANTISYMMETRY_TOL if fp32_operator else None,
                max_steps=max_iter - search_steps,
                search_round=search_round,
            )
            search_steps += steps
            if status != "found":
                converged = status == "certified"
                break
            corr_list.extend(skipped.T)
        if it == max_iter:
            break

        for k in np.argsort(-res_norms, kind="mergesort"):
            if res_norms[k] <= eff_tol:
                continue
            wk = float(best_omegas[k])
            det = diag_plus * diag_minus - wk * wk
            safe_det = np.where(
                np.abs(det) >= shift_floor,
                det,
                np.where(det >= 0.0, shift_floor, -shift_floor),
            )
            rp = res_plus_eff[:, k]
            rm = res_minus_eff[:, k]
            du = -(diag_minus * rp + wk * rm) / safe_det
            dv = -(wk * rp + diag_plus * rm) / safe_det
            corr_list.append(du)
            corr_list.append(dv)

        if not corr_list:
            break

        new_vecs = _mgs_orthonormalize_columns(v_sub, np.column_stack(corr_list))
        if new_vecs.shape[1] == 0:
            new_vecs = _next_fallback_unit(v_sub)
            if new_vecs.shape[1] == 0:
                break

        if v_sub.shape[1] + new_vecs.shape[1] > max_sub:
            n_keep_roots = min(
                c_u_all.shape[1],
                max(n_roots, min(max_sub // 4, n_roots + 4)),
            )
            keep_raw = np.hstack([c_u_all[:, :n_keep_roots], c_v_all[:, :n_keep_roots]])
            u_svd, s_svd, _ = np.linalg.svd(keep_raw, full_matrices=False)
            valid_sv = s_svd > 1e-12 * max(1.0, float(s_svd[0]))
            q_use = u_svd[:, valid_sv]
            if q_use.shape[1] < n_roots:
                q_use = u_svd[:, :n_roots]
            v_keep = v_sub @ q_use
            p_keep = p_sub @ q_use
            q_keep = q_sub @ q_use
            gram_err = float(np.max(np.abs(v_keep.T @ v_keep - np.eye(v_keep.shape[1]))))
            if gram_err > 1e-11:
                v_keep, r_qr = np.linalg.qr(v_keep, mode="reduced")
                p_keep = scipy.linalg.solve_triangular(r_qr.T, p_keep.T, lower=True).T
                q_keep = scipy.linalg.solve_triangular(r_qr.T, q_keep.T, lower=True).T
            v_sub = v_keep
            p_sub = p_keep
            q_sub = q_keep
            new_vecs = _mgs_orthonormalize_columns(v_sub, new_vecs)
            avail = max_sub - v_sub.shape[1]
            if avail <= 0:
                break
            if new_vecs.shape[1] == 0:
                new_vecs = _next_fallback_unit(v_sub)
                if new_vecs.shape[1] == 0:
                    break
            if new_vecs.shape[1] > avail:
                new_vecs = new_vecs[:, :avail]

        new_p = np.column_stack(
            [matvec_plus(new_vecs[:, j]) for j in range(new_vecs.shape[1])]
        )
        new_q = np.column_stack(
            [matvec_minus(new_vecs[:, j]) for j in range(new_vecs.shape[1])]
        )
        v_sub = np.hstack([v_sub, new_vecs])
        p_sub = np.hstack([p_sub, new_p])
        q_sub = np.hstack([q_sub, new_q])

    x_req = np.ascontiguousarray(0.5 * (best_u + best_v), dtype=np.float64)
    y_req = np.ascontiguousarray(0.5 * (best_u - best_v), dtype=np.float64)
    return np.ascontiguousarray(best_omegas, dtype=np.float64), x_req, y_req, converged, iters


def _validate_rks_and_integrals(
    rks_result: RKSResult,
    integrals: RIIntegrals,
    system: MolecularSystem,
    orb_basis: BasisSet,
    scf_aux: BasisSet | None,
    n_frozen: int,
) -> tuple[int, int]:
    if not isinstance(rks_result, RKSResult):
        msg = f"rks_result must be an RKSResult instance, got {type(rks_result).__name__}"
        raise ValueError(msg)
    if not rks_result.converged:
        msg = "closed-shell RI-TDA / RI-TDDFT requires a converged RKSResult"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    if integrals.n_ao != rks_result.mo_coefficients.shape[0]:
        msg = (
            f"integrals.n_ao ({integrals.n_ao}) does not match rks_result AO count "
            f"({rks_result.mo_coefficients.shape[0]})"
        )
        raise ValueError(msg)
    if integrals.n_electrons != 2 * rks_result.n_occ:
        msg = (
            f"integrals.n_electrons ({integrals.n_electrons}) does not match "
            f"2 * rks_result.n_occ ({2 * rks_result.n_occ})"
        )
        raise ValueError(msg)
    validate_scf_integrals_pair(
        rks_result,
        integrals,
        system=system,
        basis=orb_basis,
        aux_basis=scf_aux,
        check_aux_basis=scf_aux is not None,
        context="rks_result",
    )
    n_occ = int(rks_result.n_occ)
    n_mo = int(rks_result.n_mo)
    if n_frozen < 0 or n_frozen >= n_occ:
        msg = f"n_frozen ({n_frozen}) must lie in [0, rks_result.n_occ - 1 ({n_occ - 1})]"
        raise ValueError(msg)
    n_occ_act = n_occ - n_frozen
    n_virt = n_mo - n_occ
    if n_occ_act < 1 or n_virt < 1:
        msg = (
            "closed-shell TDDFT requires at least one active occupied and one virtual "
            f"orbital, got n_occ_active={n_occ_act}, n_virt={n_virt}"
        )
        raise ValueError(msg)
    return n_occ_act, n_virt


def _validate_uks_and_integrals(
    uks_result: UKSResult,
    integrals: RIIntegrals,
    system: MolecularSystem,
    orb_basis: BasisSet,
    scf_aux: BasisSet | None,
) -> None:
    if not isinstance(uks_result, UKSResult):
        msg = f"uks_result must be a UKSResult instance, got {type(uks_result).__name__}"
        raise ValueError(msg)
    if not uks_result.converged:
        msg = "open-shell RI-UTDA / RI-SF-TDA requires a converged UKSResult"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    if integrals.n_ao != uks_result.mo_coefficients_alpha.shape[0]:
        msg = (
            f"integrals.n_ao ({integrals.n_ao}) does not match uks_result AO count "
            f"({uks_result.mo_coefficients_alpha.shape[0]})"
        )
        raise ValueError(msg)
    if integrals.n_electrons != uks_result.n_alpha + uks_result.n_beta:
        msg = (
            f"integrals.n_electrons ({integrals.n_electrons}) does not match "
            f"uks_result.n_alpha + uks_result.n_beta ({uks_result.n_alpha + uks_result.n_beta})"
        )
        raise ValueError(msg)
    validate_scf_integrals_pair(
        uks_result,
        integrals,
        system=system,
        basis=orb_basis,
        aux_basis=scf_aux,
        check_aux_basis=scf_aux is not None,
        context="uks_result",
    )


def _compute_utda_spin_squared(
    uks: UKSResult,
    amps_a: np.ndarray,
    amps_b: np.ndarray,
    *,
    n_frozen: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Maurice-Head-Gordon ``(delta_s2, excited_s2)`` for UTDA roots."""

    n_roots = int(amps_a.shape[0])
    n_oa = int(uks.n_alpha)
    n_ob = int(uks.n_beta)
    n_va = int(uks.n_mo) - n_oa
    n_vb = int(uks.n_mo) - n_ob

    s_ab = uks.mo_coefficients_alpha.T @ uks.overlap_matrix @ uks.mo_coefficients_beta
    s_oo = s_ab[:n_oa, :n_ob]
    s_vo = s_ab[n_oa:, :n_ob]
    s_vv = s_ab[n_oa:, n_ob:]

    delta_s2 = np.empty(n_roots, dtype=np.float64)
    for k in range(n_roots):
        xa_act = amps_a[k]
        xb_act = amps_b[k]
        nrm = math.sqrt(float(np.sum(xa_act * xa_act) + np.sum(xb_act * xb_act)))
        if nrm <= 0.0:
            delta_s2[k] = 0.0
            continue
        xa = np.zeros((n_oa, n_va), dtype=np.float64)
        xb = np.zeros((n_ob, n_vb), dtype=np.float64)
        if xa_act.size > 0:
            xa[n_frozen:, :] = xa_act / nrm
        if xb_act.size > 0:
            xb[n_frozen:, :] = xb_act / nrm
        m_ak = (s_vv @ xb.T) - (xa.T @ s_oo)
        term1 = float(np.sum(m_ak * m_ak))
        term2 = float(np.sum((xa @ s_vo) ** 2))
        term3 = float(np.sum((s_vo @ xb) ** 2))
        delta_s2[k] = term1 - term2 - term3

    s2_exc = float(uks.s_squared) + delta_s2
    s2_exc = np.where((s2_exc < 0.0) & (s2_exc > -1e-11), 0.0, s2_exc)
    return delta_s2, s2_exc


def _compute_sftda_spin_squared(
    uks: UKSResult,
    amplitudes: np.ndarray,
    *,
    n_frozen: int = 0,
) -> np.ndarray:
    """Compute exact ``<S^2>`` expectation values for alpha->beta SF-TDA states."""

    n_roots = int(amplitudes.shape[0])
    n_oa = int(uks.n_alpha)
    n_ob = int(uks.n_beta)
    n_vb = int(uks.n_mo) - n_ob

    s_ab = uks.mo_coefficients_alpha.T @ uks.overlap_matrix @ uks.mo_coefficients_beta
    s_oo = s_ab[:n_oa, :n_ob]
    s_ov = s_ab[:n_oa, n_ob:]
    s_vo = s_ab[n_oa:, :n_ob]
    s_vv = s_ab[n_oa:, n_ob:]

    ms_target = 0.5 * float(n_oa - n_ob) - 1.0
    base_s2 = ms_target * (ms_target + 1.0) + float(np.sum(s_vo * s_vo))

    s2_out = np.empty(n_roots, dtype=np.float64)
    for k in range(n_roots):
        x_act = amplitudes[k]
        nrm = float(np.linalg.norm(x_act))
        x_full = np.zeros((n_oa, n_vb), dtype=np.float64)
        if nrm > 0.0:
            x_full[n_frozen:, :] = x_act / nrm
        c0 = float(np.sum(x_full * s_ov))
        term_aa = float(np.sum((x_full @ s_vv.T) ** 2))
        term_bb = float(np.sum((s_oo.T @ x_full) ** 2))
        val = base_s2 + c0 * c0 + term_aa + term_bb
        s2_out[k] = 0.0 if (val < 0.0 and val > -1e-11) else val
    return s2_out


def run_ri_tda(
    rks_result: RKSResult,
    integrals: RIIntegrals,
    *,
    system: MolecularSystem,
    basis: str | BasisSet,
    b_lr_tensor: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    n_roots: int = 4,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_frozen: int = 0,
    tol: float = 1e-7,
    max_iter: int = 200,
    backend: TDDFTBackend = "cpu",
    grid_backend: GridBackend = "cpu",
    functional: str | FunctionalSpec | None = None,
    dipole_ao: np.ndarray | None = None,
    ao_cache: GridAOCache | None = None,
    density_floor: float | None = None,
    allow_unstable_reference: bool = False,
) -> TDDFTResult:
    """Compute closed-shell density-fitted Tamm-Dancoff TDDFT (RI-TDA) states.

    Solves the Hermitian Tamm-Dancoff linear-response eigenproblem
    ``A X = omega X`` for closed-shell singlet or triplet excitations using
    density-fitted Coulomb, global hybrid ``alpha * K``, range-separated
    ``beta * K_lr(omega)``, and exact adiabatic ALDA/AGGA ``f_xc`` grid
    contractions. Reproduces `run_ri_cis` when ``functional="hf"``.

    Args:
        rks_result: Converged closed-shell `RKSResult`.
        integrals: Matching `RIIntegrals` container.
        system: Target `MolecularSystem` in Bohr.
        basis: Orbital `BasisSet` or basis name string matching ``system``.
        b_lr_tensor: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` for range-separated hybrids such as ``"cam-b3lyp"``.
            Checked for shape, slice symmetry, metric rank, and sampled 4c RI
            consistency against ``system``, ``basis``, ``aux_basis`` (or the
            default bundled ``jkfit`` basis when ``aux_basis`` is omitted), and
            the active functional ``omega``. This sampled check catches wrong
            ``omega`` or basis inputs without proving every tensor entry.
        aux_basis: Optional SCF auxiliary basis used to build or verify
            ``b_lr_tensor`` for range-separated hybrids. Required when
            ``b_lr_tensor`` uses a non-default auxiliary basis or ``basis`` has
            no bundled ``jkfit`` default.
        grid: Optional prebuilt `MolecularGrid`. Uses the grid of the SCF when
            omitted, and raises if that grid cannot be recovered. A result without
            ``ks_model`` uses the standard grid of ``rks_result.grid_level``.
        n_roots: Number of lowest excited states to compute. Defaults to ``4``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        n_frozen: Number of lowest occupied spatial orbitals to freeze.
            Defaults to ``0``.
        tol: Davidson residual convergence tolerance. Defaults to ``1e-7``.
        max_iter: Maximum Davidson iterations. Defaults to ``200``.
        backend: RI contraction backend, ``"cpu"`` (default float64) or
            ``"mlx_fp32"`` (Metal GPU ``P``-slab contractions with float64
            subspace accumulation).
        grid_backend: Grid AO contraction backend, ``"cpu"`` (default float64)
            or ``"mlx_fp32"``.
        functional: Optional functional name or `FunctionalSpec`. Uses the functional
            of the SCF with all its parameters when omitted. A result without
            ``ks_model`` supplies only its name.
        dipole_ao: Optional precomputed AO electric dipole tensor of shape
            ``(3, n_ao, n_ao)``.
        ao_cache: Optional precomputed `GridAOCache` reused for XC response.
        density_floor: Positive density cutoff masking quadrature tail points. Uses
            the value of the SCF when omitted, or ``1e-15`` if the result does not
            record it.
        allow_unstable_reference: Whether to return roots that lie at or below the
            RKS reference instead of raising. The result then reports
            ``reference_stable_in_subspace=False``. Defaults to ``False``.

    An explicit functional, grid or floor may differ from the SCF. This raises a
    `RuntimeWarning`, and ``scf_model`` and ``response_model`` of the result record both.

    Returns:
        Frozen `TDDFTResult` with ``method="tda"``, excitation energies,
        wavelengths, normalized amplitudes, length-gauge transition dipoles,
        and oscillator strengths.

    Raises:
        ValueError: If ``rks_result`` is unconverged or any input, active-space
            count, or backend selection is invalid.
            A lowest root at or below ``1e-6`` Hartree also raises unless
            ``allow_unstable_reference`` is ``True``.
    """

    spin_norm = _require_spin_state(spin_state)
    n_req = _require_pos_int(n_roots, "n_roots")
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    if density_floor is not None:
        density_floor = _require_pos_float(density_floor, "density_floor")
    ao_cache_val = _validate_optional_ao_cache(ao_cache)
    allow_unstable = _require_bool(allow_unstable_reference, "allow_unstable_reference")
    resolved_backend = resolve_tddft_backend(backend)
    resolved_grid_backend = resolve_grid_backend(grid_backend)

    if not isinstance(rks_result, RKSResult):
        msg = f"rks_result must be an RKSResult instance, got {type(rks_result).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)

    spec, response_grid, floor = _inherit_ks_options(
        rks_result, functional, grid, density_floor, "rks_result", spin_norm
    )
    orb_basis, basis_name, scf_aux, mol_grid = _resolve_basis_and_grid(
        system,
        basis,
        aux_basis,
        response_grid,
        rks_result.grid_level,
        spec,
        integrals.n_ao,
    )
    n_occ_act, n_virt = _validate_rks_and_integrals(
        rks_result, integrals, system, orb_basis, scf_aux, n_frz
    )
    b_lr = _resolve_b_lr_tensor(
        system,
        orb_basis,
        basis_name,
        scf_aux,
        b_lr_tensor,
        spec,
        scf_result=rks_result,
        integrals=integrals,
        scf_name="rks_result",
    )
    scf_model, response_model = _resolve_ks_models(
        rks_result,
        spec,
        orb_basis,
        mol_grid,
        floor,
        is_grid_omitted=grid is None,
        name="rks_result",
        method="RI-TDA",
    )
    n_dim = n_occ_act * n_virt
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds TDA dimension n_occ_active * n_virt ({n_dim})"
        raise ValueError(msg)

    is_singlet = spin_norm == "singlet"
    n_occ = int(rks_result.n_occ)
    n_mo = int(rks_result.n_mo)
    reference_fingerprint = tda_reference_fingerprint(rks_result, n_frz)
    c_act = np.ascontiguousarray(rks_result.mo_coefficients[:, n_frz:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(rks_result.mo_coefficients[:, n_occ:n_mo], dtype=np.float64)
    eps_act = np.ascontiguousarray(rks_result.orbital_energies[n_frz:n_occ], dtype=np.float64)
    eps_vir = np.ascontiguousarray(rks_result.orbital_energies[n_occ:n_mo], dtype=np.float64)
    eps_diff = eps_vir[None, :] - eps_act[:, None]

    alpha_hf = spec.hf_exchange_alpha
    beta_lr = spec.lr_exchange_beta
    need_k = alpha_hf != 0.0
    need_lr = beta_lr != 0.0 and b_lr is not None and b_lr.shape[0] > 0
    _memory.admit_mo_blocks(
        ((n_occ_act, n_virt),),
        exchange_aux=(integrals.n_aux if need_k else 0) + (b_lr.shape[0] if need_lr else 0),
        transition_aux=integrals.n_aux if is_singlet else 0,
    )

    b_ov = (
        _transform_b_mo_block(integrals.b_tensor, c_act, c_vir, backend=resolved_backend)
        if is_singlet
        else None
    )
    b_oo = (
        _transform_b_mo_block(integrals.b_tensor, c_act, c_act, backend=resolved_backend)
        if need_k
        else None
    )
    b_vv = (
        _transform_b_mo_block(integrals.b_tensor, c_vir, c_vir, backend=resolved_backend)
        if need_k
        else None
    )
    b_lr_oo = (
        _transform_b_mo_block(b_lr, c_act, c_act, backend=resolved_backend)
        if (need_lr and b_lr is not None)
        else None
    )
    b_lr_vv = (
        _transform_b_mo_block(b_lr, c_vir, c_vir, backend=resolved_backend)
        if (need_lr and b_lr is not None)
        else None
    )

    diag = eps_diff.copy()
    if is_singlet and b_ov is not None:
        diag += 2.0 * np.einsum("pia,pia->ia", b_ov, b_ov)
    if need_k and b_oo is not None and b_vv is not None:
        _, k1_d = _ri_diag_j_and_k1(b_oo, None, b_vv)
        diag -= alpha_hf * k1_d
    if need_lr and b_lr_oo is not None and b_lr_vv is not None:
        _, k1_lr_d = _ri_diag_j_and_k1(b_lr_oo, None, b_lr_vv)
        diag -= beta_lr * k1_lr_d
    diag_flat = np.ascontiguousarray(diag.ravel(), dtype=np.float64)
    if resolved_backend == "mlx_fp32":
        b_ov, b_oo, b_vv, b_lr_oo, b_lr_vv = _prepare_metal_ri_factors(
            b_ov, b_oo, b_vv, b_lr_oo, b_lr_vv
        )

    xc_kernel = (
        _RKSGridKernel(
            orb_basis,
            mol_grid,
            rks_result.density_matrix,
            spec,
            is_singlet=is_singlet,
            ao_cache=ao_cache_val,
            grid_backend=resolved_grid_backend,
            density_floor=floor,
        )
        if (spec.has_dft_xc and mol_grid is not None)
        else None
    )

    def matvec(vec: np.ndarray) -> np.ndarray:
        x_mat = vec.reshape(n_occ_act, n_virt)
        sigma = eps_diff * x_mat
        if is_singlet and b_ov is not None:
            sigma += 2.0 * _ri_coulomb_action(b_ov, x_mat, backend=resolved_backend)
        if need_k and b_oo is not None and b_vv is not None:
            sigma -= alpha_hf * _ri_exchange_k1_action(
                b_oo, b_vv, x_mat, backend=resolved_backend
            )
        if need_lr and b_lr_oo is not None and b_lr_vv is not None:
            sigma -= beta_lr * _ri_exchange_k1_action(
                b_lr_oo, b_lr_vv, x_mat, backend=resolved_backend
            )
        if xc_kernel is not None:
            t_ao = c_act @ x_mat @ c_vir.T
            f_xc_ao = xc_kernel.contract(t_ao + t_ao.T)
            sigma += c_act.T @ f_xc_ao @ c_vir
        return np.ascontiguousarray(sigma.ravel(), dtype=np.float64)

    use_fp32 = resolved_backend == "mlx_fp32" or (
        spec.has_dft_xc and resolved_grid_backend == "mlx_fp32"
    )
    eff_tol = max(tol_val, _FP32_DAVIDSON_TOL_FLOOR) if use_fp32 else tol_val
    evals, evecs, converged, iters = davidson_eigensolver(
        matvec,
        diag_flat,
        n_req,
        tol=eff_tol,
        max_iter=max_it,
        antisymmetry_tol=_FP32_ANTISYMMETRY_TOL if use_fp32 else None,
    )
    if not allow_unstable:
        require_stable_reference(evals, "RI-TDA", "RKS")
    amps = np.ascontiguousarray(evecs.T.reshape(n_req, n_occ_act, n_virt), dtype=np.float64)
    y_zeros = np.zeros_like(amps)
    e_ev, wl_nm = _energies_to_ev_and_nm(evals)

    dip_ao = _resolve_dipole_ao(integrals.n_ao, orb_basis, dipole_ao)
    if is_singlet:
        r_ov = _transform_dipole_ao_ov(dip_ao, c_act, c_vir)
        tdips = math.sqrt(2.0) * np.einsum("nia,xia->nx", amps, r_ov)
        osc = (2.0 / 3.0) * evals * np.sum(tdips * tdips, axis=1)
    else:
        tdips = np.zeros((n_req, 3), dtype=np.float64)
        osc = np.zeros((n_req,), dtype=np.float64)

    e0 = float(rks_result.total_energy)
    return TDDFTResult(
        excitation_energies=evals,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes=amps,
        x_amplitudes=amps,
        y_amplitudes=y_zeros,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        spin_state=spin_norm,
        method="tda",
        functional=spec.name,
        converged=converged,
        iterations=iters,
        ground_energy=e0,
        excited_total_energies=e0 + evals,
        n_frozen=n_frz,
        n_occ_active=n_occ_act,
        n_virt=n_virt,
        backend_used=resolved_backend,
        grid_backend_used=resolved_grid_backend,
        scf_model=scf_model,
        response_model=response_model,
        reference_fingerprint=reference_fingerprint,
    )


def run_ri_tddft(
    rks_result: RKSResult,
    integrals: RIIntegrals,
    *,
    system: MolecularSystem,
    basis: str | BasisSet,
    b_lr_tensor: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    n_roots: int = 4,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_frozen: int = 0,
    tol: float = 1e-7,
    max_iter: int = 200,
    backend: TDDFTBackend = "cpu",
    grid_backend: GridBackend = "cpu",
    functional: str | FunctionalSpec | None = None,
    dipole_ao: np.ndarray | None = None,
    ao_cache: GridAOCache | None = None,
    density_floor: float | None = None,
) -> TDDFTResult:
    """Compute closed-shell full Casida linear-response RI-TDDFT (RPA) states.

    Solves the non-Hermitian Casida equations
    ``A X + B Y = omega X`` and ``B X + A Y = -omega Y`` with exact
    bi-orthogonal normalization ``X^T X - Y^T Y = I``. Fails closed with a descriptive
    `ValueError` whenever either ``(A - B)`` or ``(A + B)`` encounters a zero
    or negative Kohn-Sham instability. Evaluates exact length-gauge transition
    dipoles ``sqrt(2) * Tr((X + Y) mu_ov)`` and oscillator strengths
    ``(2/3) * omega * |mu|^2``.

    Args:
        rks_result: Converged closed-shell `RKSResult`.
        integrals: Matching `RIIntegrals` container.
        system: Target `MolecularSystem` in Bohr.
        basis: Orbital `BasisSet` or basis name string matching ``system``.
        b_lr_tensor: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` for range-separated hybrids such as ``"cam-b3lyp"``.
            Checked for shape, slice symmetry, metric rank, and sampled 4c RI
            consistency against ``system``, ``basis``, ``aux_basis`` (or the
            default bundled ``jkfit`` basis when ``aux_basis`` is omitted), and
            the active functional ``omega``. This sampled check catches wrong
            ``omega`` or basis inputs without proving every tensor entry.
        aux_basis: Optional SCF auxiliary basis used to build or verify
            ``b_lr_tensor`` for range-separated hybrids. Required when
            ``b_lr_tensor`` uses a non-default auxiliary basis or ``basis`` has
            no bundled ``jkfit`` default.
        grid: Optional prebuilt `MolecularGrid`. Uses the grid of the SCF when
            omitted, and raises if that grid cannot be recovered. A result without
            ``ks_model`` uses the standard grid of ``rks_result.grid_level``.
        n_roots: Number of lowest excited states to compute. Defaults to ``4``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        n_frozen: Number of lowest occupied spatial orbitals to freeze.
            Defaults to ``0``.
        tol: Residual convergence tolerance. Defaults to ``1e-7``.
        max_iter: Maximum Davidson iterations. This is also the step limit of the
            search for skipped lower roots, which usually needs about 40 steps. Raise
            it if many states lie just above the highest requested root. Too few steps
            leave ``converged`` false. Defaults to ``200``.
        backend: RI contraction backend, ``"cpu"`` (default float64) or
            ``"mlx_fp32"``.
        grid_backend: Grid AO contraction backend, ``"cpu"`` (default float64)
            or ``"mlx_fp32"``.
        functional: Optional functional name or `FunctionalSpec`. Uses the functional
            of the SCF with all its parameters when omitted. A result without
            ``ks_model`` supplies only its name.
        dipole_ao: Optional precomputed AO electric dipole tensor of shape
            ``(3, n_ao, n_ao)``.
        ao_cache: Optional precomputed `GridAOCache` reused for XC response.
        density_floor: Positive density cutoff masking quadrature tail points. Uses
            the value of the SCF when omitted, or ``1e-15`` if the result does not
            record it.

    An explicit functional, grid or floor may differ from the SCF. This raises a
    `RuntimeWarning`, and ``scf_model`` and ``response_model`` of the result record both.

    Returns:
        Frozen `TDDFTResult` with ``method="rpa"``, excitation energies,
        wavelengths, normalized effective singles ``amplitudes``, exact
        bi-orthogonal ``x_amplitudes`` and ``y_amplitudes``, transition
        dipoles, and oscillator strengths.

    Raises:
        ValueError: If ``rks_result`` is unconverged, inputs are invalid, or a
            triplet/singlet Kohn-Sham instability is encountered in ``(A - B)``
            or ``(A + B)``.
    """

    spin_norm = _require_spin_state(spin_state)
    n_req = _require_pos_int(n_roots, "n_roots")
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    if density_floor is not None:
        density_floor = _require_pos_float(density_floor, "density_floor")
    ao_cache_val = _validate_optional_ao_cache(ao_cache)
    resolved_backend = resolve_tddft_backend(backend)
    resolved_grid_backend = resolve_grid_backend(grid_backend)

    if not isinstance(rks_result, RKSResult):
        msg = f"rks_result must be an RKSResult instance, got {type(rks_result).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)

    spec, response_grid, floor = _inherit_ks_options(
        rks_result, functional, grid, density_floor, "rks_result", spin_norm
    )
    orb_basis, basis_name, scf_aux, mol_grid = _resolve_basis_and_grid(
        system,
        basis,
        aux_basis,
        response_grid,
        rks_result.grid_level,
        spec,
        integrals.n_ao,
    )
    n_occ_act, n_virt = _validate_rks_and_integrals(
        rks_result, integrals, system, orb_basis, scf_aux, n_frz
    )
    b_lr = _resolve_b_lr_tensor(
        system,
        orb_basis,
        basis_name,
        scf_aux,
        b_lr_tensor,
        spec,
        scf_result=rks_result,
        integrals=integrals,
        scf_name="rks_result",
    )
    scf_model, response_model = _resolve_ks_models(
        rks_result,
        spec,
        orb_basis,
        mol_grid,
        floor,
        is_grid_omitted=grid is None,
        name="rks_result",
        method="RI-TDDFT",
    )
    n_dim = n_occ_act * n_virt
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds TDDFT dimension n_occ_active * n_virt ({n_dim})"
        raise ValueError(msg)

    is_singlet = spin_norm == "singlet"
    n_occ = int(rks_result.n_occ)
    n_mo = int(rks_result.n_mo)
    c_act = np.ascontiguousarray(rks_result.mo_coefficients[:, n_frz:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(rks_result.mo_coefficients[:, n_occ:n_mo], dtype=np.float64)
    eps_act = np.ascontiguousarray(rks_result.orbital_energies[n_frz:n_occ], dtype=np.float64)
    eps_vir = np.ascontiguousarray(rks_result.orbital_energies[n_occ:n_mo], dtype=np.float64)
    eps_diff = eps_vir[None, :] - eps_act[:, None]

    alpha_hf = spec.hf_exchange_alpha
    beta_lr = spec.lr_exchange_beta
    need_k = alpha_hf != 0.0
    need_lr = beta_lr != 0.0 and b_lr is not None and b_lr.shape[0] > 0
    _memory.admit_mo_blocks(
        ((n_occ_act, n_virt),),
        exchange_aux=(integrals.n_aux if need_k else 0) + (b_lr.shape[0] if need_lr else 0),
        transition_aux=(integrals.n_aux if is_singlet or need_k else 0)
        + (b_lr.shape[0] if need_lr else 0),
    )

    b_ov = (
        _transform_b_mo_block(integrals.b_tensor, c_act, c_vir, backend=resolved_backend)
        if (is_singlet or need_k)
        else None
    )
    b_oo = (
        _transform_b_mo_block(integrals.b_tensor, c_act, c_act, backend=resolved_backend)
        if need_k
        else None
    )
    b_vv = (
        _transform_b_mo_block(integrals.b_tensor, c_vir, c_vir, backend=resolved_backend)
        if need_k
        else None
    )
    b_lr_oo = (
        _transform_b_mo_block(b_lr, c_act, c_act, backend=resolved_backend)
        if (need_lr and b_lr is not None)
        else None
    )
    b_lr_ov = (
        _transform_b_mo_block(b_lr, c_act, c_vir, backend=resolved_backend)
        if (need_lr and b_lr is not None)
        else None
    )
    b_lr_vv = (
        _transform_b_mo_block(b_lr, c_vir, c_vir, backend=resolved_backend)
        if (need_lr and b_lr is not None)
        else None
    )

    xc_kernel = (
        _RKSGridKernel(
            orb_basis,
            mol_grid,
            rks_result.density_matrix,
            spec,
            is_singlet=is_singlet,
            ao_cache=ao_cache_val,
            grid_backend=resolved_grid_backend,
            density_floor=floor,
        )
        if (spec.has_dft_xc and mol_grid is not None)
        else None
    )

    def matvec_plus(vec: np.ndarray) -> np.ndarray:
        x_mat = vec.reshape(n_occ_act, n_virt)
        sigma = eps_diff * x_mat
        if is_singlet and b_ov is not None:
            sigma += 4.0 * _ri_coulomb_action(b_ov, x_mat, backend=resolved_backend)
        if need_k and b_oo is not None and b_ov is not None and b_vv is not None:
            k1 = _ri_exchange_k1_action(b_oo, b_vv, x_mat, backend=resolved_backend)
            k2 = _ri_exchange_k2_action(b_ov, x_mat, backend=resolved_backend)
            sigma -= alpha_hf * (k1 + k2)
        if need_lr and b_lr_oo is not None and b_lr_ov is not None and b_lr_vv is not None:
            k1_lr = _ri_exchange_k1_action(b_lr_oo, b_lr_vv, x_mat, backend=resolved_backend)
            k2_lr = _ri_exchange_k2_action(b_lr_ov, x_mat, backend=resolved_backend)
            sigma -= beta_lr * (k1_lr + k2_lr)
        if xc_kernel is not None:
            t_ao = c_act @ x_mat @ c_vir.T
            f_xc_ao = xc_kernel.contract(t_ao + t_ao.T)
            sigma += 2.0 * (c_act.T @ f_xc_ao @ c_vir)
        return np.ascontiguousarray(sigma.ravel(), dtype=np.float64)

    use_fp32 = resolved_backend == "mlx_fp32" or (
        spec.has_dft_xc and resolved_grid_backend == "mlx_fp32"
    )
    eff_tol = max(tol_val, _FP32_DAVIDSON_TOL_FLOOR) if use_fp32 else tol_val

    if not need_k and not need_lr:
        # Pure semilocal functional: (A - B) = diag(eps_vir - eps_occ) is strictly diagonal.
        d_flat = np.ascontiguousarray(eps_diff.ravel(), dtype=np.float64)
        min_d = float(np.min(d_flat))
        if not math.isfinite(min_d) or min_d <= _INSTABILITY_TOL:
            msg = (
                f"Casida RI-TDDFT ({spin_norm}) encountered Kohn-Sham instability: "
                f"(A - B) = diag(eps_vir - eps_occ) is not positive definite "
                f"(min gap = {min_d:.3e} Ha)"
            )
            raise ValueError(msg)
        d_half = np.sqrt(d_flat)
        d_inv_half = 1.0 / d_half

        diag_p = eps_diff.copy()
        if is_singlet and b_ov is not None:
            diag_p += 4.0 * np.einsum("pia,pia->ia", b_ov, b_ov)
        omega_diag = np.ascontiguousarray(d_flat * diag_p.ravel(), dtype=np.float64)
        if resolved_backend == "mlx_fp32" and b_ov is not None:
            (b_ov,) = _prepare_metal_ri_factors(b_ov)

        def omega_matvec(vec: np.ndarray) -> np.ndarray:
            return d_half * matvec_plus(d_half * vec)

        evals_w2, z_vecs, converged, iters = davidson_eigensolver(
            omega_matvec,
            omega_diag,
            n_req,
            tol=eff_tol,
            max_iter=max_it,
            antisymmetry_tol=_FP32_ANTISYMMETRY_TOL if use_fp32 else None,
        )
        min_w2 = float(evals_w2[0])
        if not math.isfinite(min_w2) or min_w2 <= _INSTABILITY_TOL:
            msg = (
                f"Casida RI-TDDFT ({spin_norm}) encountered Kohn-Sham instability: "
                f"(A + B) is not positive definite (min omega^2 = {min_w2:.3e} Ha^2)"
            )
            raise ValueError(msg)
        omegas = np.sqrt(evals_w2)
        u_vecs = (d_half[:, None] * z_vecs) / np.sqrt(omegas)[None, :]
        v_vecs = (d_inv_half[:, None] * z_vecs) * np.sqrt(omegas)[None, :]
        x_vecs = 0.5 * (u_vecs + v_vecs)
        y_vecs = 0.5 * (u_vecs - v_vecs)
    else:
        diag_p = eps_diff.copy()
        diag_m = eps_diff.copy()
        if is_singlet and b_ov is not None:
            j_d = np.einsum("pia,pia->ia", b_ov, b_ov)
            diag_p += 4.0 * j_d
        if need_k and b_oo is not None and b_ov is not None and b_vv is not None:
            j_k, k1_d = _ri_diag_j_and_k1(b_oo, b_ov, b_vv)
            diag_p -= alpha_hf * (k1_d + j_k)
            diag_m -= alpha_hf * (k1_d - j_k)
        if need_lr and b_lr_oo is not None and b_lr_ov is not None and b_lr_vv is not None:
            j_lr, k1_lr_d = _ri_diag_j_and_k1(b_lr_oo, b_lr_ov, b_lr_vv)
            diag_p -= beta_lr * (k1_lr_d + j_lr)
            diag_m -= beta_lr * (k1_lr_d - j_lr)
        if resolved_backend == "mlx_fp32":
            b_ov, b_oo, b_vv, b_lr_ov, b_lr_oo, b_lr_vv = _prepare_metal_ri_factors(
                b_ov, b_oo, b_vv, b_lr_ov, b_lr_oo, b_lr_vv
            )

        def matvec_minus(vec: np.ndarray) -> np.ndarray:
            x_mat = vec.reshape(n_occ_act, n_virt)
            sigma = eps_diff * x_mat
            if need_k and b_oo is not None and b_ov is not None and b_vv is not None:
                k1 = _ri_exchange_k1_action(b_oo, b_vv, x_mat, backend=resolved_backend)
                k2 = _ri_exchange_k2_action(b_ov, x_mat, backend=resolved_backend)
                sigma -= alpha_hf * (k1 - k2)
            if need_lr and b_lr_oo is not None and b_lr_ov is not None and b_lr_vv is not None:
                k1_lr = _ri_exchange_k1_action(
                    b_lr_oo, b_lr_vv, x_mat, backend=resolved_backend
                )
                k2_lr = _ri_exchange_k2_action(b_lr_ov, x_mat, backend=resolved_backend)
                sigma -= beta_lr * (k1_lr - k2_lr)
            return np.ascontiguousarray(sigma.ravel(), dtype=np.float64)

        omegas, x_vecs, y_vecs, converged, iters = _solve_casida_rpa(
            matvec_plus,
            matvec_minus,
            np.ascontiguousarray(diag_p.ravel(), dtype=np.float64),
            np.ascontiguousarray(diag_m.ravel(), dtype=np.float64),
            n_req,
            spin_label=spin_norm,
            tol=tol_val,
            max_iter=max_it,
            fp32_operator=use_fp32,
        )

    x_amps = np.ascontiguousarray(x_vecs.T.reshape(n_req, n_occ_act, n_virt), dtype=np.float64)
    y_amps = np.ascontiguousarray(y_vecs.T.reshape(n_req, n_occ_act, n_virt), dtype=np.float64)
    x_norms = np.linalg.norm(x_amps.reshape(n_req, -1), axis=1)
    eff_amps = np.ascontiguousarray(
        x_amps / np.where(x_norms > 0.0, x_norms, 1.0)[:, None, None],
        dtype=np.float64,
    )
    e_ev, wl_nm = _energies_to_ev_and_nm(omegas)

    dip_ao = _resolve_dipole_ao(integrals.n_ao, orb_basis, dipole_ao)
    if is_singlet:
        r_ov = _transform_dipole_ao_ov(dip_ao, c_act, c_vir)
        tdips = math.sqrt(2.0) * np.einsum("nia,xia->nx", x_amps + y_amps, r_ov)
        osc = (2.0 / 3.0) * omegas * np.sum(tdips * tdips, axis=1)
    else:
        tdips = np.zeros((n_req, 3), dtype=np.float64)
        osc = np.zeros((n_req,), dtype=np.float64)

    e0 = float(rks_result.total_energy)
    return TDDFTResult(
        excitation_energies=omegas,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes=eff_amps,
        x_amplitudes=x_amps,
        y_amplitudes=y_amps,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        spin_state=spin_norm,
        method="rpa",
        functional=spec.name,
        converged=converged,
        iterations=iters,
        ground_energy=e0,
        excited_total_energies=e0 + omegas,
        n_frozen=n_frz,
        n_occ_active=n_occ_act,
        n_virt=n_virt,
        backend_used=resolved_backend,
        grid_backend_used=resolved_grid_backend,
        scf_model=scf_model,
        response_model=response_model,
    )


def run_ri_utda(
    uks_result: UKSResult,
    integrals: RIIntegrals,
    *,
    system: MolecularSystem,
    basis: str | BasisSet,
    b_lr_tensor: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    n_roots: int = 4,
    n_frozen: int = 0,
    tol: float = 1e-7,
    max_iter: int = 200,
    backend: TDDFTBackend = "cpu",
    grid_backend: GridBackend = "cpu",
    functional: str | FunctionalSpec | None = None,
    dipole_ao: np.ndarray | None = None,
    ao_cache: GridAOCache | None = None,
    density_floor: float | None = None,
    allow_unstable_reference: bool = False,
) -> UTDAResult:
    """Compute spin-unrestricted open-shell collinear RI-UTDA excited states.

    Solves the coupled spin-conserving (``alpha -> alpha`` and
    ``beta -> beta``) Tamm-Dancoff eigenproblem on a converged `UKSResult`,
    with exact Maurice-Head-Gordon ``<S^2>`` diagnostics, length-gauge
    transition dipoles, and oscillator strengths. Reproduces `run_ri_ucis`
    when ``functional="hf"``.

    Args:
        uks_result: Converged open-shell or broken-symmetry `UKSResult`.
        integrals: Matching `RIIntegrals` container.
        system: Target `MolecularSystem` in Bohr.
        basis: Orbital `BasisSet` or basis name string matching ``system``.
        b_lr_tensor: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` for range-separated hybrids. Checked for shape,
            slice symmetry, metric rank, and sampled 4c RI consistency against
            ``system``, ``basis``, ``aux_basis`` (or the default bundled
            ``jkfit`` basis when ``aux_basis`` is omitted), and the active
            functional ``omega``. This sampled check catches wrong ``omega`` or
            basis inputs without proving every tensor entry.
        aux_basis: Optional SCF auxiliary basis used to build or verify
            ``b_lr_tensor`` for range-separated hybrids. Required when
            ``b_lr_tensor`` uses a non-default auxiliary basis or ``basis`` has
            no bundled ``jkfit`` default.
        grid: Optional prebuilt `MolecularGrid`. Uses the grid of the SCF when
            omitted, and raises if that grid cannot be recovered. A result without
            ``ks_model`` uses the standard grid of ``uks_result.grid_level``.
        n_roots: Number of lowest excited states to compute. Defaults to ``4``.
        n_frozen: Number of lowest core orbitals to freeze per spin channel.
            Defaults to ``0``.
        tol: Davidson residual convergence tolerance. Defaults to ``1e-7``.
        max_iter: Maximum Davidson iterations. Defaults to ``200``.
        backend: RI contraction backend, ``"cpu"`` (default float64) or
            ``"mlx_fp32"``.
        grid_backend: Grid AO contraction backend, ``"cpu"`` (default float64)
            or ``"mlx_fp32"``.
        functional: Optional functional name or `FunctionalSpec`. Uses the functional
            of the SCF with all its parameters when omitted. A result without
            ``ks_model`` supplies only its name.
        dipole_ao: Optional precomputed AO electric dipole tensor of shape
            ``(3, n_ao, n_ao)``.
        ao_cache: Optional precomputed `GridAOCache` reused for XC response.
        density_floor: Positive density cutoff masking quadrature tail points. Uses
            the value of the SCF when omitted, or ``1e-15`` if the result does not
            record it.
        allow_unstable_reference: Whether to return roots that lie at or below the
            UKS reference instead of raising. The result then reports
            ``reference_stable_in_subspace=False``. Defaults to ``False``.

    An explicit functional, grid or floor may differ from the SCF. This raises a
    `RuntimeWarning`, and ``scf_model`` and ``response_model`` of the result record both.

    Returns:
        Frozen `UTDAResult` with excitation energies, spin-resolved amplitudes,
        ``<S^2>`` diagnostics, transition dipoles, and oscillator strengths.

    Raises:
        ValueError: If ``uks_result`` is unconverged or any input, active-space
            count, or backend selection is invalid.
            A lowest root at or below ``1e-6`` Hartree also raises unless
            ``allow_unstable_reference`` is ``True``.
    """

    n_req = _require_pos_int(n_roots, "n_roots")
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    if density_floor is not None:
        density_floor = _require_pos_float(density_floor, "density_floor")
    ao_cache_val = _validate_optional_ao_cache(ao_cache)
    allow_unstable = _require_bool(allow_unstable_reference, "allow_unstable_reference")
    resolved_backend = resolve_tddft_backend(backend)
    resolved_grid_backend = resolve_grid_backend(grid_backend)

    if not isinstance(uks_result, UKSResult):
        msg = f"uks_result must be a UKSResult instance, got {type(uks_result).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)

    spec, response_grid, floor = _inherit_ks_options(
        uks_result, functional, grid, density_floor, "uks_result", "collinear"
    )
    orb_basis, basis_name, scf_aux, mol_grid = _resolve_basis_and_grid(
        system,
        basis,
        aux_basis,
        response_grid,
        uks_result.grid_level,
        spec,
        integrals.n_ao,
    )
    _validate_uks_and_integrals(uks_result, integrals, system, orb_basis, scf_aux)
    b_lr = _resolve_b_lr_tensor(
        system,
        orb_basis,
        basis_name,
        scf_aux,
        b_lr_tensor,
        spec,
        scf_result=uks_result,
        integrals=integrals,
        scf_name="uks_result",
    )
    scf_model, response_model = _resolve_ks_models(
        uks_result,
        spec,
        orb_basis,
        mol_grid,
        floor,
        is_grid_omitted=grid is None,
        name="uks_result",
        method="RI-UTDA",
    )

    max_frozen = min(int(uks_result.n_alpha), int(uks_result.n_beta))
    if n_frz > max_frozen:
        msg = f"n_frozen ({n_frz}) must lie in [0, min(n_alpha, n_beta) ({max_frozen})]"
        raise ValueError(msg)

    n_mo = int(uks_result.n_mo)
    noa = int(uks_result.n_alpha) - n_frz
    nva = n_mo - int(uks_result.n_alpha)
    nob = int(uks_result.n_beta) - n_frz
    nvb = n_mo - int(uks_result.n_beta)
    na1 = noa * nva
    nb1 = nob * nvb
    n_dim = na1 + nb1
    if n_dim < 1:
        msg = "RI-UTDA requires at least one active occupied-virtual transition"
        raise ValueError(msg)
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds UTDA dimension ({n_dim})"
        raise ValueError(msg)

    c_oa = np.ascontiguousarray(
        uks_result.mo_coefficients_alpha[:, n_frz : uks_result.n_alpha], dtype=np.float64
    )
    c_va = np.ascontiguousarray(
        uks_result.mo_coefficients_alpha[:, uks_result.n_alpha : n_mo], dtype=np.float64
    )
    c_ob = np.ascontiguousarray(
        uks_result.mo_coefficients_beta[:, n_frz : uks_result.n_beta], dtype=np.float64
    )
    c_vb = np.ascontiguousarray(
        uks_result.mo_coefficients_beta[:, uks_result.n_beta : n_mo], dtype=np.float64
    )
    e_oa = np.ascontiguousarray(
        uks_result.mo_energies_alpha[n_frz : uks_result.n_alpha], dtype=np.float64
    )
    e_va = np.ascontiguousarray(
        uks_result.mo_energies_alpha[uks_result.n_alpha : n_mo], dtype=np.float64
    )
    e_ob = np.ascontiguousarray(
        uks_result.mo_energies_beta[n_frz : uks_result.n_beta], dtype=np.float64
    )
    e_vb = np.ascontiguousarray(
        uks_result.mo_energies_beta[uks_result.n_beta : n_mo], dtype=np.float64
    )
    eps_diff_a = e_va[None, :] - e_oa[:, None]
    eps_diff_b = e_vb[None, :] - e_ob[:, None]

    alpha_hf = spec.hf_exchange_alpha
    beta_lr = spec.lr_exchange_beta
    need_k = alpha_hf != 0.0
    need_lr = beta_lr != 0.0 and b_lr is not None and b_lr.shape[0] > 0
    _memory.admit_mo_blocks(
        tuple((o, v) for o, v in ((noa, nva), (nob, nvb)) if o and v),
        exchange_aux=(integrals.n_aux if need_k else 0) + (b_lr.shape[0] if need_lr else 0),
        transition_aux=integrals.n_aux,
    )

    bov_a = (
        _transform_b_mo_block(integrals.b_tensor, c_oa, c_va, backend=resolved_backend)
        if na1 > 0
        else None
    )
    bov_b = (
        _transform_b_mo_block(integrals.b_tensor, c_ob, c_vb, backend=resolved_backend)
        if nb1 > 0
        else None
    )
    boo_a = (
        _transform_b_mo_block(integrals.b_tensor, c_oa, c_oa, backend=resolved_backend)
        if (need_k and na1 > 0)
        else None
    )
    bvv_a = (
        _transform_b_mo_block(integrals.b_tensor, c_va, c_va, backend=resolved_backend)
        if (need_k and na1 > 0)
        else None
    )
    boo_b = (
        _transform_b_mo_block(integrals.b_tensor, c_ob, c_ob, backend=resolved_backend)
        if (need_k and nb1 > 0)
        else None
    )
    bvv_b = (
        _transform_b_mo_block(integrals.b_tensor, c_vb, c_vb, backend=resolved_backend)
        if (need_k and nb1 > 0)
        else None
    )

    b_lr_oo_a = (
        _transform_b_mo_block(b_lr, c_oa, c_oa, backend=resolved_backend)
        if (need_lr and b_lr is not None and na1 > 0)
        else None
    )
    b_lr_vv_a = (
        _transform_b_mo_block(b_lr, c_va, c_va, backend=resolved_backend)
        if (need_lr and b_lr is not None and na1 > 0)
        else None
    )
    b_lr_oo_b = (
        _transform_b_mo_block(b_lr, c_ob, c_ob, backend=resolved_backend)
        if (need_lr and b_lr is not None and nb1 > 0)
        else None
    )
    b_lr_vv_b = (
        _transform_b_mo_block(b_lr, c_vb, c_vb, backend=resolved_backend)
        if (need_lr and b_lr is not None and nb1 > 0)
        else None
    )

    diag_parts: list[np.ndarray] = []
    if na1 > 0:
        da = eps_diff_a.copy()
        assert bov_a is not None
        da += np.einsum("pia,pia->ia", bov_a, bov_a)
        if need_k and boo_a is not None and bvv_a is not None:
            _, k1_da = _ri_diag_j_and_k1(boo_a, None, bvv_a)
            da -= alpha_hf * k1_da
        if need_lr and b_lr_oo_a is not None and b_lr_vv_a is not None:
            _, k1_lr_da = _ri_diag_j_and_k1(b_lr_oo_a, None, b_lr_vv_a)
            da -= beta_lr * k1_lr_da
        diag_parts.append(da.ravel())
    if nb1 > 0:
        db = eps_diff_b.copy()
        assert bov_b is not None
        db += np.einsum("pjb,pjb->jb", bov_b, bov_b)
        if need_k and boo_b is not None and bvv_b is not None:
            _, k1_db = _ri_diag_j_and_k1(boo_b, None, bvv_b)
            db -= alpha_hf * k1_db
        if need_lr and b_lr_oo_b is not None and b_lr_vv_b is not None:
            _, k1_lr_db = _ri_diag_j_and_k1(b_lr_oo_b, None, b_lr_vv_b)
            db -= beta_lr * k1_lr_db
        diag_parts.append(db.ravel())
    diag_flat = np.ascontiguousarray(np.concatenate(diag_parts), dtype=np.float64)
    if resolved_backend == "mlx_fp32":
        (
            bov_a, bov_b, boo_a, bvv_a, boo_b, bvv_b,
            b_lr_oo_a, b_lr_vv_a, b_lr_oo_b, b_lr_vv_b,
        ) = _prepare_metal_ri_factors(
            bov_a, bov_b, boo_a, bvv_a, boo_b, bvv_b,
            b_lr_oo_a, b_lr_vv_a, b_lr_oo_b, b_lr_vv_b,
        )

    xc_kernel = (
        _UKSGridKernel(
            orb_basis,
            mol_grid,
            uks_result.density_matrix_alpha,
            uks_result.density_matrix_beta,
            spec,
            ao_cache=ao_cache_val,
            grid_backend=resolved_grid_backend,
            density_floor=floor,
        )
        if (spec.has_dft_xc and mol_grid is not None)
        else None
    )

    n_aux = int(integrals.n_aux)

    def _coupled_coulomb(xa: np.ndarray, xb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if resolved_backend == "mlx_fp32":
            p_blk = max(1, min(n_aux, _RI_CHUNK_CAP_BYTES // max(1, 4 * max(1, na1 + nb1))))
            sa_j = np.zeros(na1, dtype=np.float64)
            sb_j = np.zeros(nb1, dtype=np.float64)
            with _metal_cache_guard(), mx.stream(mx.gpu):
                xa_col = (
                    mx.array(
                        np.ascontiguousarray(xa.reshape(na1, 1), dtype=np.float32),
                        dtype=mx.float32,
                    )
                    if na1 > 0
                    else None
                )
                xb_col = (
                    mx.array(
                        np.ascontiguousarray(xb.reshape(nb1, 1), dtype=np.float32),
                        dtype=mx.float32,
                    )
                    if nb1 > 0
                    else None
                )
                for p0 in range(0, n_aux, p_blk):
                    p1 = min(n_aux, p0 + p_blk)
                    bp = p1 - p0
                    ba_s = (
                        mx.reshape(_metal_ri_slab(bov_a, p0, p1), (bp, na1))
                        if (na1 > 0 and bov_a is not None)
                        else None
                    )
                    bb_s = (
                        mx.reshape(_metal_ri_slab(bov_b, p0, p1), (bp, nb1))
                        if (nb1 > 0 and bov_b is not None)
                        else None
                    )
                    v_q = mx.zeros((bp, 1), dtype=mx.float32)
                    if ba_s is not None and xa_col is not None:
                        v_q = v_q + _gpu_gemm_fp32_nn(ba_s, xa_col)
                    if bb_s is not None and xb_col is not None:
                        v_q = v_q + _gpu_gemm_fp32_nn(bb_s, xb_col)
                    v_q_t = mx.contiguous(mx.transpose(v_q))
                    if ba_s is not None:
                        ca_g = _gpu_gemm_fp32_nn(v_q_t, ba_s)
                        mx.eval(ca_g)
                        sa_j += np.asarray(ca_g, dtype=np.float64).ravel()
                        del ca_g
                    if bb_s is not None:
                        cb_g = _gpu_gemm_fp32_nn(v_q_t, bb_s)
                        mx.eval(cb_g)
                        sb_j += np.asarray(cb_g, dtype=np.float64).ravel()
                        del cb_g
                    del ba_s, bb_s, v_q, v_q_t
                del xa_col, xb_col
            return sa_j.reshape(noa, nva), sb_j.reshape(nob, nvb)

        v_q = np.zeros(n_aux, dtype=np.float64)
        if na1 > 0 and bov_a is not None:
            v_q += bov_a.reshape(n_aux, na1) @ xa.ravel()
        if nb1 > 0 and bov_b is not None:
            v_q += bov_b.reshape(n_aux, nb1) @ xb.ravel()
        sa_j = (
            (v_q @ bov_a.reshape(n_aux, na1)).reshape(noa, nva)
            if (na1 > 0 and bov_a is not None)
            else np.empty((noa, nva), dtype=np.float64)
        )
        sb_j = (
            (v_q @ bov_b.reshape(n_aux, nb1)).reshape(nob, nvb)
            if (nb1 > 0 and bov_b is not None)
            else np.empty((nob, nvb), dtype=np.float64)
        )
        return sa_j, sb_j

    def matvec(vec: np.ndarray) -> np.ndarray:
        xa = vec[:na1].reshape(noa, nva)
        xb = vec[na1:].reshape(nob, nvb)
        sa_j, sb_j = _coupled_coulomb(xa, xb)

        sa = (eps_diff_a * xa + sa_j) if na1 > 0 else np.empty((noa, nva), dtype=np.float64)
        sb = (eps_diff_b * xb + sb_j) if nb1 > 0 else np.empty((nob, nvb), dtype=np.float64)

        if need_k:
            if na1 > 0 and boo_a is not None and bvv_a is not None:
                sa -= alpha_hf * _ri_exchange_k1_action(
                    boo_a, bvv_a, xa, backend=resolved_backend
                )
            if nb1 > 0 and boo_b is not None and bvv_b is not None:
                sb -= alpha_hf * _ri_exchange_k1_action(
                    boo_b, bvv_b, xb, backend=resolved_backend
                )
        if need_lr:
            if na1 > 0 and b_lr_oo_a is not None and b_lr_vv_a is not None:
                sa -= beta_lr * _ri_exchange_k1_action(
                    b_lr_oo_a, b_lr_vv_a, xa, backend=resolved_backend
                )
            if nb1 > 0 and b_lr_oo_b is not None and b_lr_vv_b is not None:
                sb -= beta_lr * _ri_exchange_k1_action(
                    b_lr_oo_b, b_lr_vv_b, xb, backend=resolved_backend
                )
        if xc_kernel is not None:
            ta_ao = (
                c_oa @ xa @ c_va.T
                if na1 > 0
                else np.zeros((integrals.n_ao, integrals.n_ao), dtype=np.float64)
            )
            tb_ao = (
                c_ob @ xb @ c_vb.T
                if nb1 > 0
                else np.zeros((integrals.n_ao, integrals.n_ao), dtype=np.float64)
            )
            fa_xc, fb_xc = xc_kernel.contract(
                0.5 * (ta_ao + ta_ao.T),
                0.5 * (tb_ao + tb_ao.T),
            )
            if na1 > 0:
                sa += c_oa.T @ fa_xc @ c_va
            if nb1 > 0:
                sb += c_ob.T @ fb_xc @ c_vb

        return np.ascontiguousarray(np.concatenate([sa.ravel(), sb.ravel()]), dtype=np.float64)

    use_fp32 = resolved_backend == "mlx_fp32" or (
        spec.has_dft_xc and resolved_grid_backend == "mlx_fp32"
    )
    eff_tol = max(tol_val, _FP32_DAVIDSON_TOL_FLOOR) if use_fp32 else tol_val
    evals, evecs, converged, iters = davidson_eigensolver(
        matvec,
        diag_flat,
        n_req,
        tol=eff_tol,
        max_iter=max_it,
        antisymmetry_tol=_FP32_ANTISYMMETRY_TOL if use_fp32 else None,
    )
    if not allow_unstable:
        require_stable_reference(evals, "RI-UTDA", "UKS")
    amps_a = np.ascontiguousarray(evecs[:na1, :].T.reshape(n_req, noa, nva), dtype=np.float64)
    amps_b = np.ascontiguousarray(evecs[na1:, :].T.reshape(n_req, nob, nvb), dtype=np.float64)
    e_ev, wl_nm = _energies_to_ev_and_nm(evals)
    delta_s2, exc_s2 = _compute_utda_spin_squared(uks_result, amps_a, amps_b, n_frozen=n_frz)

    dip_ao = _resolve_dipole_ao(integrals.n_ao, orb_basis, dipole_ao)
    tdips = np.zeros((n_req, 3), dtype=np.float64)
    if na1 > 0:
        r_ov_a = _transform_dipole_ao_ov(dip_ao, c_oa, c_va)
        tdips += np.einsum("nia,xia->nx", amps_a, r_ov_a)
    if nb1 > 0:
        r_ov_b = _transform_dipole_ao_ov(dip_ao, c_ob, c_vb)
        tdips += np.einsum("njb,xjb->nx", amps_b, r_ov_b)
    osc = (2.0 / 3.0) * evals * np.sum(tdips * tdips, axis=1)

    e0 = float(uks_result.total_energy)
    return UTDAResult(
        excitation_energies=evals,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes_alpha=amps_a,
        amplitudes_beta=amps_b,
        transition_dipoles=tdips,
        oscillator_strengths=osc,
        delta_s_squared=delta_s2,
        excited_s_squared=exc_s2,
        reference_s_squared=float(uks_result.s_squared),
        functional=spec.name,
        converged=converged,
        iterations=iters,
        ground_energy=e0,
        excited_total_energies=e0 + evals,
        n_frozen=n_frz,
        n_alpha_active=noa,
        n_beta_active=nob,
        n_virt_alpha=nva,
        n_virt_beta=nvb,
        backend_used=resolved_backend,
        grid_backend_used=resolved_grid_backend,
        scf_model=scf_model,
        response_model=response_model,
    )


def _sf_floor_energy_share(
    kernel: _SFGridKernel,
    amps: np.ndarray,
    c_oa: np.ndarray,
    c_vb: np.ndarray,
) -> np.ndarray:
    """Return the energy in Hartree that each spin-flip root owes to the density floor.

    PBE correlation gives ``v_rho_b`` no finite limit as the beta density vanishes, so
    ``density_floor`` sets its value there. For a root ``X`` with
    ``psi_i = sum_a X_ia phi_a``, that value enters the excitation energy as
    ``v_rho_b * (sum_i psi_i^2 - (sum_i phi_i psi_i)^2 / rho_a)``. The bracket is never
    negative. It is zero for the spin-rotated reference and for a single alpha orbital.
    """

    share = np.zeros(amps.shape[0], dtype=np.float64)
    for w_blk, ao_blk in kernel.ao_cache.iter_batches():
        ra, ga = _chunk_density_and_grad_cpu(ao_blk, kernel.pa_sym, is_gga=True)
        rb, gb = _chunk_density_and_grad_cpu(ao_blk, kernel.pb_sym, is_gga=True)
        idx = np.flatnonzero((rb < kernel.density_floor) & (ra > kernel.density_floor))
        if idx.size == 0:
            continue
        ra, rb, ga, gb = ra[idx], rb[idx], ga[idx], gb[idx]
        v_rho_b = eval_xc_uks(
            kernel.spec,
            ra,
            rb,
            sigma_aa=np.sum(ga * ga, axis=1),
            sigma_ab=np.sum(ga * gb, axis=1),
            sigma_bb=np.sum(gb * gb, axis=1),
            density_floor=kernel.density_floor,
        ).v_rho_b
        phi_occ = ao_blk[0][idx] @ c_oa
        phi_vir = ao_blk[0][idx] @ c_vb
        w_abs_v = w_blk[idx] * np.abs(v_rho_b)
        for root, x_mat in enumerate(amps):
            psi = phi_vir @ x_mat.T
            excess = np.sum(psi * psi, axis=1) - np.sum(phi_occ * psi, axis=1) ** 2 / ra
            share[root] += float(w_abs_v @ np.maximum(excess, 0.0))
    return share


def run_ri_sftda(
    uks_result: UKSResult,
    integrals: RIIntegrals,
    *,
    system: MolecularSystem,
    basis: str | BasisSet,
    b_lr_tensor: np.ndarray | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    n_roots: int = 4,
    tol: float = 1e-7,
    max_iter: int = 200,
    backend: TDDFTBackend = "cpu",
    grid_backend: GridBackend = "cpu",
    functional: str | FunctionalSpec | None = None,
    ao_cache: GridAOCache | None = None,
    density_floor: float | None = None,
) -> SFTDAResult:
    """Compute collinear spin-flip RI-SF-TDA states (alpha_occ -> beta_virt).

    Solves the spin-flip Tamm-Dancoff eigenproblem in the
    ``n_alpha * n_virt_beta`` (``Delta M_S = -1``) excitation manifold,
    combining orbital-energy differences, full-range ``alpha * K`` and
    range-separated ``beta * K_lr(omega)`` exchange
    ``-(i_alpha j_alpha | a_beta b_beta)``, and the collinear non-degenerate
    ALDA/AGGA spin-flip kernel ``f_xc^{SF}`` with spin-density nodal-surface
    screening. Grid points with ``|rho_a - rho_b| < 1e-10`` or relative spin
    polarization below ``1e-2`` (GGA) or ``1e-6`` (LDA) are routed smoothly to
    the exact unpolarized closed-shell triplet kernel ``2 * f_xc^{triplet}``
    to prevent ``1 / m_z^2`` nodal poles while recovering closed-shell triplet
    TDA identically. Enables conical-intersection ``S0/S1`` and singlet-triplet
    gap calculations from a high-spin ``M_S = +1`` triplet reference.

    PBE correlation (``"pbe"`` and ``"pbe0"``) has no finite potential where the
    beta density vanishes and its gradient does not. Roots that move flipped
    density into such a region, as in triplet H2, depend on ``density_floor``.
    They trigger a ``RuntimeWarning`` and ``converged=False``. The spin-rotated
    reference near zero energy does not, provided that the UKS reference was
    converged at the default tolerances on the CPU. It is a triplet, and the
    singlet that other functionals place lowest can be missing, so check
    ``excited_s_squared``.

    Functionals with B88 exchange (``"blyp"``, ``"b3lyp"`` and ``"cam-b3lyp"``) have a
    finite limit there, but their roots can still move by about ``1e-3`` Ha with
    ``density_floor`` where the beta density is close to it. This is not checked.

    Args:
        uks_result: Converged `UKSResult` reference (for example, a high-spin
            ``M_S = +1`` triplet or closed-shell ``spin=0`` UKS state).
        integrals: Matching `RIIntegrals` container.
        system: Target `MolecularSystem` in Bohr.
        basis: Orbital `BasisSet` or basis name string matching ``system``.
        b_lr_tensor: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` for range-separated hybrids. Checked for shape,
            slice symmetry, metric rank, and sampled 4c RI consistency against
            ``system``, ``basis``, ``aux_basis`` (or the default bundled
            ``jkfit`` basis when ``aux_basis`` is omitted), and the active
            functional ``omega``. This sampled check catches wrong ``omega`` or
            basis inputs without proving every tensor entry.
        aux_basis: Optional SCF auxiliary basis used to build or verify
            ``b_lr_tensor`` for range-separated hybrids. Required when
            ``b_lr_tensor`` uses a non-default auxiliary basis or ``basis`` has
            no bundled ``jkfit`` default.
        grid: Optional prebuilt `MolecularGrid`. Uses the grid of the SCF when
            omitted, and raises if that grid cannot be recovered. A result without
            ``ks_model`` uses the standard grid of ``uks_result.grid_level``.
        n_roots: Number of lowest spin-flip states to compute. Defaults to ``4``.
        tol: Davidson residual convergence tolerance. Defaults to ``1e-7``.
        max_iter: Maximum Davidson iterations. Defaults to ``200``.
        backend: RI contraction backend, ``"cpu"`` (default float64) or
            ``"mlx_fp32"``.
        grid_backend: Grid AO contraction backend, ``"cpu"`` (default float64)
            or ``"mlx_fp32"``.
        functional: Optional functional name or `FunctionalSpec`. Uses the functional
            of the SCF with all its parameters when omitted. A result without
            ``ks_model`` supplies only its name.
        ao_cache: Optional precomputed `GridAOCache` reused for XC response.
        density_floor: Positive density cutoff masking quadrature tail points. Uses
            the value of the SCF when omitted, or ``1e-15`` if the result does not
            record it.

    An explicit functional, grid or floor may differ from the SCF. This raises a
    `RuntimeWarning`, and ``scf_model`` and ``response_model`` of the result record both.

    Returns:
        Frozen `SFTDAResult` with spin-flip excitation energies, normalized
        amplitudes, exact target-state ``<S^2>`` diagnostics, and target total
        energies.

    Raises:
        ValueError: If ``uks_result`` is unconverged or any input, orbital
            dimension, or backend selection is invalid.
    """

    n_req = _require_pos_int(n_roots, "n_roots")
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    if density_floor is not None:
        density_floor = _require_pos_float(density_floor, "density_floor")
    ao_cache_val = _validate_optional_ao_cache(ao_cache)
    resolved_backend = resolve_tddft_backend(backend)
    resolved_grid_backend = resolve_grid_backend(grid_backend)

    if not isinstance(uks_result, UKSResult):
        msg = f"uks_result must be a UKSResult instance, got {type(uks_result).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)

    spec, response_grid, floor = _inherit_ks_options(
        uks_result, functional, grid, density_floor, "uks_result", "spin_flip"
    )
    orb_basis, basis_name, scf_aux, mol_grid = _resolve_basis_and_grid(
        system,
        basis,
        aux_basis,
        response_grid,
        uks_result.grid_level,
        spec,
        integrals.n_ao,
    )
    _validate_uks_and_integrals(uks_result, integrals, system, orb_basis, scf_aux)
    b_lr = _resolve_b_lr_tensor(
        system,
        orb_basis,
        basis_name,
        scf_aux,
        b_lr_tensor,
        spec,
        scf_result=uks_result,
        integrals=integrals,
        scf_name="uks_result",
    )
    scf_model, response_model = _resolve_ks_models(
        uks_result,
        spec,
        orb_basis,
        mol_grid,
        floor,
        is_grid_omitted=grid is None,
        name="uks_result",
        method="RI-SF-TDA",
    )

    n_mo = int(uks_result.n_mo)
    noa = int(uks_result.n_alpha)
    nvb = n_mo - int(uks_result.n_beta)
    n_dim = noa * nvb
    if noa < 1 or nvb < 1:
        msg = (
            "RI-SF-TDA requires at least one occupied alpha orbital and one virtual "
            f"beta orbital, got n_alpha={noa}, n_virt_beta={nvb}"
        )
        raise ValueError(msg)
    if n_req > n_dim:
        msg = f"n_roots ({n_req}) exceeds SF-TDA dimension n_alpha * n_virt_beta ({n_dim})"
        raise ValueError(msg)

    c_oa = np.ascontiguousarray(uks_result.mo_coefficients_alpha[:, :noa], dtype=np.float64)
    c_vb = np.ascontiguousarray(
        uks_result.mo_coefficients_beta[:, uks_result.n_beta : n_mo], dtype=np.float64
    )
    e_oa = np.ascontiguousarray(uks_result.mo_energies_alpha[:noa], dtype=np.float64)
    e_vb = np.ascontiguousarray(
        uks_result.mo_energies_beta[uks_result.n_beta : n_mo], dtype=np.float64
    )
    eps_diff = e_vb[None, :] - e_oa[:, None]

    alpha_hf = spec.hf_exchange_alpha
    beta_lr = spec.lr_exchange_beta
    need_k = alpha_hf != 0.0
    need_lr = beta_lr != 0.0 and b_lr is not None and b_lr.shape[0] > 0
    _memory.admit_mo_blocks(
        ((noa, nvb),),
        exchange_aux=(integrals.n_aux if need_k else 0) + (b_lr.shape[0] if need_lr else 0),
        transition_aux=0,
    )

    boo_a = (
        _transform_b_mo_block(integrals.b_tensor, c_oa, c_oa, backend=resolved_backend)
        if need_k
        else None
    )
    bvv_b = (
        _transform_b_mo_block(integrals.b_tensor, c_vb, c_vb, backend=resolved_backend)
        if need_k
        else None
    )
    b_lr_oo_a = (
        _transform_b_mo_block(b_lr, c_oa, c_oa, backend=resolved_backend)
        if (need_lr and b_lr is not None)
        else None
    )
    b_lr_vv_b = (
        _transform_b_mo_block(b_lr, c_vb, c_vb, backend=resolved_backend)
        if (need_lr and b_lr is not None)
        else None
    )

    diag = eps_diff.copy()
    if need_k and boo_a is not None and bvv_b is not None:
        _, k1_d = _ri_diag_j_and_k1(boo_a, None, bvv_b)
        diag -= alpha_hf * k1_d
    if need_lr and b_lr_oo_a is not None and b_lr_vv_b is not None:
        _, k1_lr_d = _ri_diag_j_and_k1(b_lr_oo_a, None, b_lr_vv_b)
        diag -= beta_lr * k1_lr_d
    diag_flat = np.ascontiguousarray(diag.ravel(), dtype=np.float64)
    if resolved_backend == "mlx_fp32":
        boo_a, bvv_b, b_lr_oo_a, b_lr_vv_b = _prepare_metal_ri_factors(
            boo_a, bvv_b, b_lr_oo_a, b_lr_vv_b
        )

    xc_kernel = (
        _SFGridKernel(
            orb_basis,
            mol_grid,
            uks_result.density_matrix_alpha,
            uks_result.density_matrix_beta,
            spec,
            ao_cache=ao_cache_val,
            grid_backend=resolved_grid_backend,
            density_floor=floor,
        )
        if (spec.has_dft_xc and mol_grid is not None)
        else None
    )

    def matvec(vec: np.ndarray) -> np.ndarray:
        x_mat = vec.reshape(noa, nvb)
        sigma = eps_diff * x_mat
        if need_k and boo_a is not None and bvv_b is not None:
            sigma -= alpha_hf * _ri_exchange_k1_action(
                boo_a, bvv_b, x_mat, backend=resolved_backend
            )
        if need_lr and b_lr_oo_a is not None and b_lr_vv_b is not None:
            sigma -= beta_lr * _ri_exchange_k1_action(
                b_lr_oo_a, b_lr_vv_b, x_mat, backend=resolved_backend
            )
        if xc_kernel is not None:
            t_ao = c_oa @ x_mat @ c_vb.T
            f_xc_ao = xc_kernel.contract(0.5 * (t_ao + t_ao.T))
            sigma += c_oa.T @ f_xc_ao @ c_vb
        return np.ascontiguousarray(sigma.ravel(), dtype=np.float64)

    use_fp32 = resolved_backend == "mlx_fp32" or (
        spec.has_dft_xc and resolved_grid_backend == "mlx_fp32"
    )
    eff_tol = max(tol_val, _FP32_DAVIDSON_TOL_FLOOR) if use_fp32 else tol_val
    evals, evecs, converged, iters = davidson_eigensolver(
        matvec,
        diag_flat,
        n_req,
        tol=eff_tol,
        max_iter=max_it,
        antisymmetry_tol=_FP32_ANTISYMMETRY_TOL if use_fp32 else None,
    )
    amps = np.ascontiguousarray(evecs.T.reshape(n_req, noa, nvb), dtype=np.float64)
    if converged and xc_kernel is not None and spec.is_gga and spec.pbe_c_weight != 0.0:
        share = _sf_floor_energy_share(xc_kernel, amps, c_oa, c_vb)
        floor_roots = np.flatnonzero(share > _SF_FLOOR_ENERGY_TOL_HA)
        if floor_roots.size > 0:
            converged = False
            msg = (
                f"RI-SF-TDA roots {floor_roots.tolist()} (zero-based) with {spec.name!r} depend "
                "on density_floor, because the PBE correlation potential diverges where the "
                "beta density vanishes. The result is reported as not converged. Use a "
                "functional without PBE correlation for these states."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
    e_ev, wl_nm = _energies_to_ev_and_nm(evals)
    exc_s2 = _compute_sftda_spin_squared(uks_result, amps)
    e0 = float(uks_result.total_energy)

    return SFTDAResult(
        excitation_energies=evals,
        excitation_energies_ev=e_ev,
        wavelengths_nm=wl_nm,
        amplitudes=amps,
        excited_s_squared=exc_s2,
        reference_s_squared=float(uks_result.s_squared),
        delta_ms=-1,
        functional=spec.name,
        converged=converged,
        iterations=iters,
        ground_energy=e0,
        excited_total_energies=e0 + evals,
        n_alpha_active=noa,
        n_virt_beta=nvb,
        backend_used=resolved_backend,
        grid_backend_used=resolved_grid_backend,
        scf_model=scf_model,
        response_model=response_model,
    )
