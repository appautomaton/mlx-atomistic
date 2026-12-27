"""Analytical closed-shell molecular RI-TDA nuclear gradients and TDAForceTerm."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal

import mlx.core as mx
import numpy as np
import scipy.sparse.linalg

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.qc._backend import bounded_qc_cache
from mlx_atomistic.qc._eri_metal import apply_eri_3c_schwarz_mask
from mlx_atomistic.qc._grad_metal import (
    _AUTO_MIN_FLOP_PROXY,
    _AUTO_MIN_N_AO,
    compute_eri_3c_for_grad,
)
from mlx_atomistic.qc._gto_grad_kernels import (
    contract_1e_gradients,
    contract_eri_2c_gradient,
    nuclear_repulsion_gradient,
)
from mlx_atomistic.qc._gto_kernels import (
    _check_finite_array,
    compute_eri_2c_matrix,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
)
from mlx_atomistic.qc._ks_identity import KSModel, recorded_ks_model
from mlx_atomistic.qc._reference_stability import require_stable_reference
from mlx_atomistic.qc._response_exec import (
    RICPUResponseExecutor,
    RIMetalFP32ResponseExecutor,
)
from mlx_atomistic.qc._supplied_results import (
    _SUPPLIED_ROOT_ENERGY_TOL,
    validate_nondegenerate_root,
    validate_reference_result,
    validate_supplied_root,
    validate_supplied_scf,
)
from mlx_atomistic.qc._ump2_metal import _gpu_gemm_fp32_nn, _gpu_gemm_fp32_nt
from mlx_atomistic.qc._validation import compute_geometry_fingerprint, validate_integrals_identity
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.embedding import (
    compute_point_charge_attraction,
    contract_point_charge_gradients,
    nuclear_mm_repulsion_gradients,
)
from mlx_atomistic.qc.excited import (
    _HARTREE_TO_EV,
    _HC_EV_NM,
    _coerce_point_charge_field,
    _opt_array_equal,
    _require_bool,
    _require_nonneg_int,
    _require_pos_float,
    _require_pos_int,
    _require_spin_state,
    compute_dipole_integrals,
)
from mlx_atomistic.qc.excited_grad import (
    _EXCITED_STATE_DEGENERACY_TOL,
    _FP32_CLOSEROOT_REFINEMENT_GAP_HA,
    _freeze_mm_grad_array,
    _freeze_vec3,
    _min_adjacent_gap,
    _min_root_gap,
    _next_reference_amplitudes,
    _prepare_reference_amplitudes,
    _reference_disagrees_with_solved_roots,
    _reference_orbital_frame,
    _ReferenceOrbitalFrame,
    _require_energy_order,
    _require_supplied_neighbors,
    _sort_roots,
    _supplied_reference_frame,
    _warn_if_reference_orbitals_are_unknown,
    _warn_reference_orbitals,
)
from mlx_atomistic.qc.grad import (
    _FROZEN_ACTIVE_GAP_TOL,
    _GRAD_HOST_BUFFER_CAP_BYTES,
    EriBackend,
    EriPrecision,
    _build_b_from_factor,
    _build_dropped_ao_subspace,
    _contract_eri_3c_gradient_with_schwarz,
    _expected_nuclear_repulsion,
    _factorize_metric_2c,
    _freeze_grad_array,
    _make_local_ri_integrals,
    _MetricFactor,
    _relaxed_density_bytes,
    _require_finite_real_scalar,
    _resolve_bases_for_gradient,
    _resolve_grad_eri_options,
    _resolve_scf_schwarz_state,
    _scf_density_bytes,
    _transition_density_bytes,
    _validate_optional_eri_backend,
    _validate_optional_eri_precision,
    _validate_optional_nonneg_real,
    _validate_point_charges_for_integrals,
    _verify_or_align_b_gauge,
)
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _symmetrize_matrix,
    _validate_basis_matches_system,
    _validate_nonneg_real,
)
from mlx_atomistic.qc.mol_grids import (
    GridAOCache,
    GridLevel,
    MolecularGrid,
    _validate_grid_geometry,
    eval_ao_on_grid,
    prepare_grid_ao_cache,
)
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    RKSResult,
    run_rks,
)
from mlx_atomistic.qc.mol_ks_grad import (
    _HESS_IDX,
    _accumulate_becke_weight_gradient_chunk,
    _accumulate_spin_ao_xc_grad_chunk,
    _ao_atom_indices,
    _becke_geometry_tables,
    _build_rks_2e_densities,
    _build_rks_fock,
    _build_rks_lr_exchange_densities,
    _chunk_size_for_ao_deriv2,
    _iter_atom_grid_chunks,
    _ks_energy_scale_from_hartree,
    _other_grid_message,
    _prepare_lr_factor_and_b,
    _resolve_ks_options,
    _validate_rks_result_for_gradient,
    contract_eri_2c_lr_gradient,
    contract_eri_3c_lr_gradient,
    contract_xc_gradient_rks,
    eval_ao_on_grid_deriv2,
)
from mlx_atomistic.qc.mol_tddft import (
    TDDFTBackend,
    TDDFTResult,
    _chunk_contract_ao_cpu,
    _chunk_contract_ao_metal_fp32,
    _chunk_density_and_grad_cpu,
    _chunk_density_and_grad_metal_fp32,
    _eval_rks_chunk_kernel,
    _RKSGridKernel,
    _wrap_trusted_b_lr_tensor,
    resolve_tddft_backend,
    run_ri_tda,
)
from mlx_atomistic.qc.mol_xc import (
    _DEFAULT_DENSITY_FLOOR,
    FunctionalSpec,
    GridBackend,
    eval_xc_rks,
    eval_xc_uks,
    resolve_functional,
    resolve_grid_backend,
)
from mlx_atomistic.qc.molecule import (
    BOHR_TO_ANGSTROM,
    MolecularSystem,
    _validate_real_numeric_positions,
)
from mlx_atomistic.qc.state_tracking import (
    StateTrackingError,
    StateTrackingResult,
    compute_cross_ao_overlap,
    match_excited_states,
    project_cis_amplitudes_across_geometries,
    resolve_tracked_root,
)

TDAGradBackend = Literal["auto", "cpu", "mlx_fp32", "metal"]
TDAGridBackend = Literal["auto", "cpu", "mlx_fp32"]

__all__ = [
    "RITDAGradientResult",
    "TDAGradBackend",
    "TDAGridBackend",
    "TDAForceTerm",
    "build_gxc_contraction_rks",
    "contract_tda_xc_gradient_rks",
    "resolve_tda_grad_backend",
    "resolve_tda_grid_backend",
    "ri_tda_gradient",
    "run_ri_tda_gradient",
]

_METAL_CHUNK_CAP_BYTES: int = 64 << 20
_METAL_CACHE_LIMIT_BYTES: int = 64 << 20
_AUTO_GRID_MIN_N_AO: int = 32
_AUTO_GRID_MIN_N_GRID: int = 4096
_GXC_REL_STEP: float = 2e-3
# Smallest relative perturbation given a stencil. The hyperkernel is quadratic in the
# perturbation, so skipped points contribute below 1e-300, and 24 * h**2 stays finite.
_GXC_MIN_REL_SCALE: float = 1e-150
_FP32_CPKS_TOL_FLOOR: float = 1e-5
_GMRES_RESTART: int = 20
# Largest error in Hartree of the Fock matrix behind a close root, for supplied integrals and SCF
# results. Default SCF thresholds leave about 1e-8 and FP32 integrals about 1e-6.
_CLOSE_ROOT_FOCK_TOL_HA: float = 1e-7
# Largest element error of a supplied long-range RI tensor behind a close root. The same tensor
# rounded to float32 is off by about 1e-8.
_CLOSE_ROOT_LR_TENSOR_TOL: float = 1e-9
_GRID_LEVEL_INT_MAP: dict[int, GridLevel] = {
    1: "coarse",
    2: "medium",
    3: "fine",
}


def _normalize_grid_level(grid_level: GridLevel | int | None) -> GridLevel | None:
    """Normalize string or integer grid level aliases to ``'coarse' | 'medium' | 'fine'``."""

    if grid_level is None:
        return None
    if isinstance(grid_level, bool):
        msg = (
            "grid_level must be 'coarse', 'medium', 'fine', or an integer in (1, 2, 3), "
            f"got {grid_level!r}"
        )
        raise ValueError(msg)
    if isinstance(grid_level, (int, np.integer)):
        mapped = _GRID_LEVEL_INT_MAP.get(int(grid_level))
        if mapped is None:
            msg = f"integer grid_level must be 1, 2, or 3, got {int(grid_level)}"
            raise ValueError(msg)
        return mapped
    if isinstance(grid_level, str):
        key = grid_level.strip().lower()
        if key == "coarse":
            return "coarse"
        if key == "medium":
            return "medium"
        if key == "fine":
            return "fine"
    msg = (
        "grid_level must be 'coarse', 'medium', 'fine', or an integer in (1, 2, 3), "
        f"got {grid_level!r}"
    )
    raise ValueError(msg)


def resolve_tda_grad_backend(
    backend: TDAGradBackend,
    *,
    n_ao: int,
    n_aux: int,
) -> TDDFTBackend:
    """Resolve the RI contraction backend for RI-TDA gradients.

    An explicit ``"mlx_fp32"`` request executes on Metal whenever
    ``mx.metal.is_available()`` is ``True`` (ignoring
    ``MLX_ATOMISTIC_DEVICE=cpu``), falling back cleanly to ``"cpu"`` only when
    Metal is unavailable. ``"auto"`` respects ``MLX_ATOMISTIC_DEVICE=cpu`` and
    keeps small workloads on CPU float64.

    Args:
        backend: Requested backend selector, one of ``"auto"``, ``"cpu"``,
            ``"mlx_fp32"``, or ``"metal"``.
        n_ao: Orbital basis function count.
        n_aux: Auxiliary basis function count.

    Returns:
        Resolved backend string, either ``"cpu"`` or ``"mlx_fp32"``.

    Raises:
        ValueError: If ``backend`` is not supported or counts are negative.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    if not isinstance(backend, str) or backend not in ("auto", "cpu", "mlx_fp32", "metal"):
        msg = f"backend must be 'auto', 'cpu', 'mlx_fp32', or 'metal', got {backend!r}"
        raise ValueError(msg)
    n_ao_i = _require_nonneg_int(n_ao, "n_ao")
    n_aux_i = _require_nonneg_int(n_aux, "n_aux")

    if backend == "cpu":
        return "cpu"
    if backend == "mlx_fp32":
        return resolve_tddft_backend("mlx_fp32")
    if backend == "metal":
        if not mx.metal.is_available():
            msg = "Metal GPU gradient backend requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        return resolve_tddft_backend("mlx_fp32")

    if os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu":
        return "cpu"
    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and (n_ao_i * n_ao_i * n_aux_i >= _AUTO_MIN_FLOP_PROXY or n_ao_i >= _AUTO_MIN_N_AO)
    ):
        return resolve_tddft_backend("mlx_fp32")
    return "cpu"


def resolve_tda_grid_backend(
    grid_backend: TDAGridBackend,
    *,
    n_ao: int,
    n_grid: int,
) -> GridBackend:
    """Resolve the XC grid contraction backend for RI-TDA gradients.

    An explicit ``"mlx_fp32"`` request executes on Metal whenever
    ``mx.metal.is_available()`` is ``True`` (ignoring
    ``MLX_ATOMISTIC_DEVICE=cpu``), falling back cleanly to ``"cpu"`` only when
    Metal is unavailable. ``"auto"`` respects ``MLX_ATOMISTIC_DEVICE=cpu``.

    Args:
        grid_backend: Requested grid backend selector, one of ``"auto"``,
            ``"cpu"``, or ``"mlx_fp32"``.
        n_ao: Orbital basis function count.
        n_grid: Molecular quadrature grid point count.

    Returns:
        Resolved grid backend string, either ``"cpu"`` or ``"mlx_fp32"``.

    Raises:
        ValueError: If ``grid_backend`` is not supported or counts are negative.
    """

    if not isinstance(grid_backend, str) or grid_backend not in ("auto", "cpu", "mlx_fp32"):
        msg = f"grid_backend must be 'auto', 'cpu', or 'mlx_fp32', got {grid_backend!r}"
        raise ValueError(msg)
    n_ao_i = _require_nonneg_int(n_ao, "n_ao")
    n_grid_i = _require_nonneg_int(n_grid, "n_grid")

    if grid_backend == "cpu":
        return "cpu"
    if grid_backend == "mlx_fp32":
        return resolve_grid_backend("mlx_fp32")

    if os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() == "cpu":
        return "cpu"
    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and n_ao_i >= _AUTO_GRID_MIN_N_AO
        and n_grid_i >= _AUTO_GRID_MIN_N_GRID
    ):
        return resolve_grid_backend("mlx_fp32")
    return "cpu"


@contextmanager
def _metal_cache_guard(limit_bytes: int = _METAL_CACHE_LIMIT_BYTES) -> Iterator[None]:
    """Bound the MLX Metal buffer cache during GPU contractions and restore it on exit."""

    with bounded_qc_cache(limit_bytes):
        yield


@dataclass(frozen=True)
class RITDAGradientResult:
    """Analytical nuclear gradient result for closed-shell molecular RI-TDA states.

    All gradient, force, transition dipole, and state amplitude arrays are
    read-only float64 arrays in atomic units (Hartree and Hartree/bohr).

    Attributes:
        gradient: Total excited-state QM nuclear gradient
            ``d(E_RKS + omega)/dR`` of shape ``(n_atoms, 3)`` in Hartree/bohr.
        forces: Total excited-state QM nuclear forces ``-gradient`` of shape
            ``(n_atoms, 3)`` in Hartree/bohr.
        rks_gradient: Ground-state RI-RKS component of the QM nuclear gradient
            of shape ``(n_atoms, 3)``.
        tda_excitation_gradient: Excited-state TDA contribution
            ``gradient - rks_gradient`` of shape ``(n_atoms, 3)``.
        mm_gradient: Optional MM point-charge gradient of shape ``(n_mm, 3)``
            in Hartree/bohr, or ``None`` when ``point_charges`` is omitted.
        mm_forces: Optional MM point-charge forces ``-mm_gradient`` of shape
            ``(n_mm, 3)``, or ``None`` when ``point_charges`` is omitted.
        total_energy: Total excited-state energy ``rks_energy +
            excitation_energy`` in Hartree.
        rks_energy: Ground-state RI-RKS total energy in Hartree.
        excitation_energy: Vertical RI-TDA excitation energy in Hartree.
        excitation_energy_ev: Vertical RI-TDA excitation energy in eV.
        wavelength_nm: Vertical transition wavelength in nanometers.
        transition_dipole: Electric transition dipole vector ``(3,)`` in a.u.
        oscillator_strength: Length-gauge oscillator strength for the target
            state.
        functional: Canonical lowercase XC functional name.
        state_index: One-based excited-state index (``1`` selects S1 or T1).
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
        n_frozen: Number of frozen occupied spatial orbitals.
        cpks_converged: Whether the CPKS Z-vector linear solver met
            ``cpks_tol``.
        cpks_iterations: Number of CPKS Z-vector iterations executed.
        cpks_residual: Final maximum absolute CPKS residual entry.
        backend_used: Resolved RI contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        grid_backend_used: Resolved XC grid contraction backend (``"cpu"`` or
            ``"mlx_fp32"``). Always ``"cpu"`` for Hartree-Fock, which has no
            grid work.
        state_amplitudes: Optional read-only float64 array of shape
            ``(n_occ_active, n_virt)`` holding the phase-aligned TDA singles
            amplitudes of the differentiated state.
        tracking_result: Optional `StateTrackingResult` when
            ``reference_amplitudes`` was used to select the target root.
    """

    gradient: np.ndarray
    forces: np.ndarray
    rks_gradient: np.ndarray
    tda_excitation_gradient: np.ndarray
    mm_gradient: np.ndarray | None
    mm_forces: np.ndarray | None
    total_energy: float
    rks_energy: float
    excitation_energy: float
    excitation_energy_ev: float
    wavelength_nm: float
    transition_dipole: np.ndarray
    oscillator_strength: float
    functional: str
    state_index: int
    spin_state: Literal["singlet", "triplet"]
    n_frozen: int
    cpks_converged: bool
    cpks_iterations: int
    cpks_residual: float
    backend_used: TDDFTBackend
    grid_backend_used: GridBackend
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
            self, "rks_gradient", _freeze_grad_array(self.rks_gradient, n_atoms, "rks_gradient")
        )
        object.__setattr__(
            self,
            "tda_excitation_gradient",
            _freeze_grad_array(
                self.tda_excitation_gradient, n_atoms, "tda_excitation_gradient"
            ),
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
            self, "rks_energy", _require_finite_real_scalar(self.rks_energy, "rks_energy")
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
        if not isinstance(self.functional, str) or not self.functional.strip():
            msg = f"functional must be a nonempty string, got {self.functional!r}"
            raise ValueError(msg)
        object.__setattr__(self, "functional", self.functional.strip().lower())
        object.__setattr__(self, "state_index", _require_pos_int(self.state_index, "state_index"))
        object.__setattr__(self, "spin_state", _require_spin_state(self.spin_state))
        object.__setattr__(self, "n_frozen", _require_nonneg_int(self.n_frozen, "n_frozen"))
        object.__setattr__(
            self, "cpks_converged", _require_bool(self.cpks_converged, "cpks_converged")
        )
        object.__setattr__(
            self, "cpks_iterations", _require_nonneg_int(self.cpks_iterations, "cpks_iterations")
        )
        object.__setattr__(
            self, "cpks_residual", _require_finite_real_scalar(self.cpks_residual, "cpks_residual")
        )
        if self.backend_used not in ("cpu", "mlx_fp32"):
            msg = f"backend_used must be 'cpu' or 'mlx_fp32', got {self.backend_used!r}"
            raise ValueError(msg)
        if self.grid_backend_used not in ("cpu", "mlx_fp32"):
            msg = f"grid_backend_used must be 'cpu' or 'mlx_fp32', got {self.grid_backend_used!r}"
            raise ValueError(msg)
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
        """Compare two `RITDAGradientResult` instances by exact value equality."""

        if not isinstance(other, RITDAGradientResult):
            return NotImplemented
        return (
            self.total_energy == other.total_energy
            and self.rks_energy == other.rks_energy
            and self.excitation_energy == other.excitation_energy
            and self.excitation_energy_ev == other.excitation_energy_ev
            and self.wavelength_nm == other.wavelength_nm
            and self.oscillator_strength == other.oscillator_strength
            and self.functional == other.functional
            and self.state_index == other.state_index
            and self.spin_state == other.spin_state
            and self.n_frozen == other.n_frozen
            and self.cpks_converged == other.cpks_converged
            and self.cpks_iterations == other.cpks_iterations
            and self.cpks_residual == other.cpks_residual
            and self.backend_used == other.backend_used
            and self.grid_backend_used == other.grid_backend_used
            and self.tracking_result == other.tracking_result
            and np.array_equal(self.gradient, other.gradient)
            and np.array_equal(self.forces, other.forces)
            and np.array_equal(self.rks_gradient, other.rks_gradient)
            and np.array_equal(self.tda_excitation_gradient, other.tda_excitation_gradient)
            and np.array_equal(self.transition_dipole, other.transition_dipole)
            and _opt_array_equal(self.mm_gradient, other.mm_gradient)
            and _opt_array_equal(self.mm_forces, other.mm_forces)
            and _opt_array_equal(self.state_amplitudes, other.state_amplitudes)
        )


def _eval_gxc_pointwise(
    spec: FunctionalSpec,
    rho0: np.ndarray,
    grad0: np.ndarray | None,
    drho: np.ndarray,
    dgrad: np.ndarray | None,
    *,
    is_singlet: bool,
    density_floor: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None]:
    """Evaluate pointwise closed-shell second and third XC directional derivatives.

    Given ground-state density ``(rho0, grad0)`` and symmetrized transition
    density ``(drho, dgrad)`` corresponding to ``P_R = R + R^T``, computes the
    exact partial derivatives of the quadratic adiabatic kernel density
    ``E_f = 0.5 * d^2 e_xc(t) / dt^2 |_{t=0}``:

    - ``(a_d, b_d)``: derivatives with respect to ``(rho0, grad0)`` (the
      third-order ``g_xc`` hyperkernel contraction).
    - ``(a_p, b_p)``: derivatives with respect to ``(drho, dgrad)`` (the
      second-order ``f_xc`` response potential).

    Uses a scale-invariant 4th-order directional finite-difference stencil in
    spin-density space along ``(drho_a, drho_b) = (0.5 * drho, +-0.5 * drho)``
    with a reduced sub-floor on active points so stencil evaluations never cross
    the density-floor mask boundary.
    """

    n_pts = int(rho0.shape[0])
    a_d = np.zeros(n_pts, dtype=np.float64)
    a_p = np.zeros(n_pts, dtype=np.float64)
    b_d: np.ndarray | None = np.zeros((n_pts, 3), dtype=np.float64) if spec.is_gga else None
    b_p: np.ndarray | None = np.zeros((n_pts, 3), dtype=np.float64) if spec.is_gga else None
    if not spec.has_dft_xc or n_pts == 0:
        return a_d, b_d, a_p, b_p

    rho_pos = np.maximum(rho0, 0.0)
    active = rho_pos > density_floor
    if not np.any(active):
        return a_d, b_d, a_p, b_p

    r0_act = rho_pos[active]
    dr_act = drho[active]
    scale = np.abs(dr_act) / r0_act
    if spec.is_gga:
        assert grad0 is not None and dgrad is not None
        g0_act = grad0[active]
        dg_act = dgrad[active]
        g0_norm = np.linalg.norm(g0_act, axis=1)
        dg_norm = np.linalg.norm(dg_act, axis=1)
        r43 = r0_act * np.cbrt(r0_act)
        scale = np.maximum(scale, dg_norm / np.maximum(g0_norm, r43))

    nonzero = scale > _GXC_MIN_REL_SCALE
    if not np.any(nonzero):
        return a_d, b_d, a_p, b_p

    idx = np.flatnonzero(active)[nonzero]
    r0 = rho_pos[idx]
    dr = drho[idx]
    h = _GXC_REL_STEP / scale[nonzero]
    sub_floor = 0.125 * density_floor

    if spec.is_gga:
        assert grad0 is not None and dgrad is not None and b_d is not None and b_p is not None
        g0_n = grad0[idx]
        dg_n = dgrad[idx]

    if is_singlet:

        def _eval_singlet(t_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
            rt = r0 + t_vec * dr
            if spec.is_gga:
                gt = g0_n + t_vec[:, None] * dg_n
                st = np.sum(gt * gt, axis=1)
                xc = eval_xc_rks(spec, rt, sigma=st, density_floor=sub_floor)
                return xc.v_rho, (2.0 * xc.v_sigma)[:, None] * gt
            xc = eval_xc_rks(spec, rt, density_floor=sub_floor)
            return xc.v_rho, None

        z_vec = np.zeros_like(h)
        f0, w0 = _eval_singlet(z_vec)
        fp1, wp1 = _eval_singlet(h)
        fp2, wp2 = _eval_singlet(2.0 * h)
        fm1, wm1 = _eval_singlet(-h)
        fm2, wm2 = _eval_singlet(-2.0 * h)

        inv_12h = 1.0 / (12.0 * h)
        inv_24h2 = 1.0 / (24.0 * h * h)
        a_p[idx] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) * inv_12h
        a_d[idx] = (-fp2 + 16.0 * fp1 - 30.0 * f0 + 16.0 * fm1 - fm2) * inv_24h2
        if spec.is_gga:
            assert (
                w0 is not None
                and wp1 is not None
                and wp2 is not None
                and wm1 is not None
                and wm2 is not None
                and b_d is not None
                and b_p is not None
            )
            b_p[idx] = (-wp2 + 8.0 * wp1 - 8.0 * wm1 + wm2) * inv_12h[:, None]
            b_d[idx] = (-wp2 + 16.0 * wp1 - 30.0 * w0 + 16.0 * wm1 - wm2) * inv_24h2[:, None]
        return a_d, b_d, a_p, b_p

    # Triplet channel: f_D(t), w_D(t) are even in t while f_P(t), w_P(t) are odd in t.
    def _eval_triplet(
        t_vec: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        ra = 0.5 * (r0 + t_vec * dr)
        rb = 0.5 * (r0 - t_vec * dr)
        if spec.is_gga:
            ga = 0.5 * (g0_n + t_vec[:, None] * dg_n)
            gb = 0.5 * (g0_n - t_vec[:, None] * dg_n)
            saa = np.sum(ga * ga, axis=1)
            sab = np.sum(ga * gb, axis=1)
            sbb = np.sum(gb * gb, axis=1)
            xc = eval_xc_uks(
                spec,
                ra,
                rb,
                sigma_aa=saa,
                sigma_ab=sab,
                sigma_bb=sbb,
                density_floor=sub_floor,
            )
            fd = 0.5 * (xc.v_rho_a + xc.v_rho_b)
            fp = 0.5 * (xc.v_rho_a - xc.v_rho_b)
            wd = 0.5 * (
                (2.0 * xc.v_sigma_aa + xc.v_sigma_ab)[:, None] * ga
                + (2.0 * xc.v_sigma_bb + xc.v_sigma_ab)[:, None] * gb
            )
            wp = 0.5 * (
                (2.0 * xc.v_sigma_aa - xc.v_sigma_ab)[:, None] * ga
                + (-2.0 * xc.v_sigma_bb + xc.v_sigma_ab)[:, None] * gb
            )
            return fd, fp, wd, wp
        xc = eval_xc_uks(spec, ra, rb, density_floor=sub_floor)
        return (
            0.5 * (xc.v_rho_a + xc.v_rho_b),
            0.5 * (xc.v_rho_a - xc.v_rho_b),
            None,
            None,
        )

    z_vec = np.zeros_like(h)
    fd0, _, wd0, _ = _eval_triplet(z_vec)
    fd1, fp1, wd1, wp1 = _eval_triplet(h)
    fd2, fp2, wd2, wp2 = _eval_triplet(2.0 * h)
    inv_6h = 1.0 / (6.0 * h)
    inv_24h2 = 1.0 / (24.0 * h * h)
    a_p[idx] = (-fp2 + 8.0 * fp1) * inv_6h
    a_d[idx] = (-2.0 * fd2 + 32.0 * fd1 - 30.0 * fd0) * inv_24h2
    if spec.is_gga:
        assert (
            wd0 is not None
            and wd1 is not None
            and wd2 is not None
            and wp1 is not None
            and wp2 is not None
            and b_d is not None
            and b_p is not None
        )
        b_p[idx] = (-wp2 + 8.0 * wp1) * inv_6h[:, None]
        b_d[idx] = (-2.0 * wd2 + 32.0 * wd1 - 30.0 * wd0) * inv_24h2[:, None]
    return a_d, b_d, a_p, b_p


def build_gxc_contraction_rks(
    basis: BasisSet,
    grid: MolecularGrid,
    density: np.ndarray,
    transition_perturbation: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    ao_cache: GridAOCache | None = None,
    grid_backend: TDAGridBackend = "cpu",
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
) -> np.ndarray:
    """Assemble the third-order XC hyperkernel AO matrix ``V_gxc[D, P_R]``.

    Evaluates the symmetric AO matrix ``V_gxc`` satisfying
    ``Tr(M @ V_gxc) = d/de [0.5 * Tr(P_R @ f_xc^{(S)}[D + e * M](P_R))] |_{e=0}``
    for any symmetric ground-state density perturbation ``M``, where ``P_R`` is
    the symmetrized transition density ``R + R^T`` (``R = C_act X C_vir^T``).

    Args:
        basis: Validated orbital `BasisSet`.
        grid: Validated `MolecularGrid`.
        density: Closed-shell ground-state AO density matrix ``(n_ao, n_ao)``.
        transition_perturbation: Transition AO density matrix ``P_R = R + R^T``
            of shape ``(n_ao, n_ao)`` (symmetrized internally).
        functional: Canonical functional name or `FunctionalSpec`.
        spin_state: Target spin channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        ao_cache: Optional precomputed `GridAOCache` reused across calls.
        grid_backend: Grid contraction backend, ``"auto"``, ``"cpu"`` (default),
            or ``"mlx_fp32"``.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.

    Returns:
        Contiguous symmetric float64 matrix ``V_gxc`` of shape ``(n_ao, n_ao)``.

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

    n_ao = basis.n_ao
    d_raw = _as_real_f64_contiguous(density, "density")
    p_raw = _as_real_f64_contiguous(transition_perturbation, "transition_perturbation")
    if d_raw.shape != (n_ao, n_ao) or p_raw.shape != (n_ao, n_ao):
        msg = f"density and transition_perturbation must have shape {(n_ao, n_ao)}"
        raise ValueError(msg)
    _check_finite_array(d_raw, "density")
    _check_finite_array(p_raw, "transition_perturbation")
    d_sym = np.ascontiguousarray(0.5 * d_raw + 0.5 * d_raw.T, dtype=np.float64)
    p_sym = np.ascontiguousarray(0.5 * p_raw + 0.5 * p_raw.T, dtype=np.float64)

    resolved_gb = resolve_tda_grid_backend(grid_backend, n_ao=n_ao, n_grid=grid.n_grid)
    if not spec.has_dft_xc or grid.n_grid == 0 or not np.any(p_sym):
        return np.zeros((n_ao, n_ao), dtype=np.float64)

    deriv = 1 if spec.is_gga else 0
    if (
        ao_cache is not None
        and isinstance(ao_cache, GridAOCache)
        and ao_cache.deriv >= deriv
        and ao_cache.grid is grid
        and ao_cache.basis is basis
    ):
        cache_use = ao_cache
        cache_deriv = ao_cache.deriv
    else:
        if ao_cache is not None and not isinstance(ao_cache, GridAOCache):
            msg = f"ao_cache must be a GridAOCache or None, got {type(ao_cache).__name__}"
            raise ValueError(msg)
        cache_use = prepare_grid_ao_cache(basis, grid, deriv=deriv)
        cache_deriv = deriv

    is_singlet = spin_norm == "singlet"
    v_acc = np.zeros((n_ao, n_ao), dtype=np.float64)

    if resolved_gb == "mlx_fp32":
        with _metal_cache_guard(), mx.stream(mx.gpu):
            d_gpu = mx.array(np.ascontiguousarray(d_sym, dtype=np.float32), dtype=mx.float32)
            p_gpu = mx.array(np.ascontiguousarray(p_sym, dtype=np.float32), dtype=mx.float32)
            for w_blk, ao_raw in cache_use.iter_batches():
                ao_blk = ao_raw[0] if (not spec.is_gga and cache_deriv >= 1) else ao_raw
                rho0, grad0, chi_gpu, dchi_gpu = _chunk_density_and_grad_metal_fp32(
                    ao_blk,
                    d_gpu,
                    is_gga=spec.is_gga,
                )
                fp_gpu = _gpu_gemm_fp32_nn(chi_gpu, p_gpu)
                drho_gpu = mx.sum(fp_gpu * chi_gpu, axis=1)
                if spec.is_gga:
                    assert dchi_gpu is not None
                    dgrad_gpu = mx.stack(
                        [
                            2.0 * mx.sum(fp_gpu * dchi_gpu[0], axis=1),
                            2.0 * mx.sum(fp_gpu * dchi_gpu[1], axis=1),
                            2.0 * mx.sum(fp_gpu * dchi_gpu[2], axis=1),
                        ],
                        axis=1,
                    )
                    mx.eval(drho_gpu, dgrad_gpu)
                    drho = np.asarray(drho_gpu, dtype=np.float64)
                    dgrad: np.ndarray | None = np.asarray(dgrad_gpu, dtype=np.float64)
                    del dgrad_gpu
                else:
                    mx.eval(drho_gpu)
                    drho = np.asarray(drho_gpu, dtype=np.float64)
                    dgrad = None
                del fp_gpu, drho_gpu

                a_d, b_d, _, _ = _eval_gxc_pointwise(
                    spec,
                    rho0,
                    grad0,
                    drho,
                    dgrad,
                    is_singlet=is_singlet,
                    density_floor=floor,
                )
                grad_coeff = (w_blk[:, None] * b_d) if (spec.is_gga and b_d is not None) else None
                v_acc += _chunk_contract_ao_metal_fp32(
                    chi_gpu,
                    dchi_gpu,
                    w_blk,
                    a_d,
                    grad_coeff,
                    is_gga=spec.is_gga,
                )
                del chi_gpu, dchi_gpu
            del d_gpu, p_gpu
    else:
        for w_blk, ao_raw in cache_use.iter_batches():
            ao_blk = ao_raw[0] if (not spec.is_gga and cache_deriv >= 1) else ao_raw
            rho0, grad0 = _chunk_density_and_grad_cpu(ao_blk, d_sym, is_gga=spec.is_gga)
            drho, dgrad = _chunk_density_and_grad_cpu(ao_blk, p_sym, is_gga=spec.is_gga)
            a_d, b_d, _, _ = _eval_gxc_pointwise(
                spec,
                rho0,
                grad0,
                drho,
                dgrad,
                is_singlet=is_singlet,
                density_floor=floor,
            )
            grad_coeff = (w_blk[:, None] * b_d) if (spec.is_gga and b_d is not None) else None
            v_acc += _chunk_contract_ao_cpu(
                ao_blk,
                w_blk,
                a_d,
                grad_coeff,
                is_gga=spec.is_gga,
            )

    return np.ascontiguousarray(v_acc + v_acc.T, dtype=np.float64)


def _accumulate_spin_ao_xc_grad_chunk_metal_fp32(
    ao_blk: np.ndarray,
    chi_gpu: mx.array,
    dchi_gpu: mx.array | None,
    d_gpu: mx.array,
    f_mat_np: np.ndarray,
    a_w: np.ndarray,
    b_w: np.ndarray | None,
    ao_atom_idx: np.ndarray,
    g_ao_atom: np.ndarray,
    *,
    is_gga: bool,
) -> None:
    """Accumulate fixed-grid AO Pulay XC gradient using IEEE-754 FP32 Metal GEMM."""

    dchi_np = ao_blk[1:4]
    n_ao = int(d_gpu.shape[0])
    ao_grad = np.empty((n_ao, 3), dtype=np.float64)

    if not is_gga:
        af_mat = a_w[:, None] * f_mat_np
        for axis in range(3):
            ao_grad[:, axis] = -2.0 * np.einsum("gi,gi->i", dchi_np[axis], af_mat)
        np.add.at(g_ao_atom, ao_atom_idx, ao_grad)
        return

    assert b_w is not None and dchi_gpu is not None
    aw_gpu = mx.array(np.ascontiguousarray(a_w, dtype=np.float32), dtype=mx.float32)
    bw_gpu = mx.array(np.ascontiguousarray(b_w, dtype=np.float32), dtype=mx.float32)
    m_grid_gpu = (
        aw_gpu[:, None] * chi_gpu
        + bw_gpu[:, 0:1] * dchi_gpu[0]
        + bw_gpu[:, 1:2] * dchi_gpu[1]
        + bw_gpu[:, 2:3] * dchi_gpu[2]
    )
    md_gpu = _gpu_gemm_fp32_nn(m_grid_gpu, d_gpu)
    mx.eval(md_gpu)
    md_mat = np.asarray(md_gpu, dtype=np.float64)
    del aw_gpu, bw_gpu, m_grid_gpu, md_gpu

    for axis in range(3):
        i0, i1, i2 = _HESS_IDX[axis]
        b_hess = (
            b_w[:, 0:1] * ao_blk[i0]
            + b_w[:, 1:2] * ao_blk[i1]
            + b_w[:, 2:3] * ao_blk[i2]
        )
        ao_grad[:, axis] = -2.0 * (
            np.einsum("gi,gi->i", dchi_np[axis], md_mat)
            + np.einsum("gi,gi->i", b_hess, f_mat_np)
        )
    np.add.at(g_ao_atom, ao_atom_idx, ao_grad)


def contract_tda_xc_gradient_rks(
    system: MolecularSystem,
    basis: BasisSet,
    grid: MolecularGrid,
    density: np.ndarray,
    relaxed_diff_density: np.ndarray,
    transition_perturbation: np.ndarray,
    functional: str | FunctionalSpec,
    *,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    grid_backend: TDAGridBackend = "cpu",
    density_floor: float = _DEFAULT_DENSITY_FLOOR,
    include_grid_translation: bool = True,
    include_weight_gradient: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the explicit excited-state XC nuclear gradient for closed-shell RI-TDA.

    Evaluates the explicit nuclear gradient of
    ``Tr(P_rel @ V_xc[D]) + 0.5 * Tr(P_R @ f_xc^{(S)}[D](P_R))`` at fixed MO
    coefficients and amplitudes, combining:

    - AO basis-center Pulay derivatives (with exact ``deriv=2`` AO Hessians for
      GGA functionals) acting on ``D``, ``P_rel``, and ``P_R``.
    - Moving-grid parent-atom translation via exact per-atom translational
      invariance when ``include_grid_translation`` is ``True``.
    - Analytical Becke 1988 quadrature weight nuclear derivatives for the
      combined integrand ``e_V + e_f`` when ``include_weight_gradient`` is
      ``True``.

    Args:
        system: Target `MolecularSystem` in Bohr.
        basis: Validated orbital `BasisSet` matching ``system``.
        grid: Validated `MolecularGrid` built for ``system``.
        density: Ground-state closed-shell AO density matrix ``D`` of shape
            ``(n_ao, n_ao)``.
        relaxed_diff_density: Relaxed excited-state difference density matrix
            ``P_rel`` of shape ``(n_ao, n_ao)``.
        transition_perturbation: Symmetrized transition density matrix
            ``P_R = R + R^T`` of shape ``(n_ao, n_ao)``.
        functional: Canonical functional name or `FunctionalSpec`.
        spin_state: Target spin channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        grid_backend: Grid contraction backend, ``"auto"``, ``"cpu"`` (default),
            or ``"mlx_fp32"``.
        density_floor: Positive density threshold masking tiny tail points.
            Defaults to ``1e-15``.
        include_grid_translation: Whether to include the moving-grid parent-atom
            translation term. Defaults to ``True``.
        include_weight_gradient: Whether to include the analytical Becke 1988
            quadrature weight derivative term. Defaults to ``True``.

    Returns:
        Tuple ``(grad_xc_ao, grad_xc_weight)`` of contiguous float64 arrays
        with shape ``(n_atoms, 3)`` in Hartree/bohr.

    Raises:
        ValueError: If any argument has an invalid type, shape, or non-finite
            value.
    """

    _validate_basis_matches_system(system, basis, "basis")
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid, got {type(grid).__name__}"
        raise ValueError(msg)
    include_trans = _require_bool(include_grid_translation, "include_grid_translation")
    include_wt = _require_bool(include_weight_gradient, "include_weight_gradient")
    spec = resolve_functional(functional)
    spin_norm = _require_spin_state(spin_state)
    floor = _require_pos_float(density_floor, "density_floor")

    n_atoms = system.n_atoms
    n_ao = basis.n_ao
    d_raw = _as_real_f64_contiguous(density, "density")
    p_raw = _as_real_f64_contiguous(relaxed_diff_density, "relaxed_diff_density")
    r_raw = _as_real_f64_contiguous(transition_perturbation, "transition_perturbation")
    if d_raw.shape != (n_ao, n_ao) or p_raw.shape != (n_ao, n_ao) or r_raw.shape != (n_ao, n_ao):
        msg = (
            "density, relaxed_diff_density, and transition_perturbation must all have shape "
            f"{(n_ao, n_ao)}"
        )
        raise ValueError(msg)
    _check_finite_array(d_raw, "density")
    _check_finite_array(p_raw, "relaxed_diff_density")
    _check_finite_array(r_raw, "transition_perturbation")
    d_sym = np.ascontiguousarray(0.5 * d_raw + 0.5 * d_raw.T, dtype=np.float64)
    p_sym = np.ascontiguousarray(0.5 * p_raw + 0.5 * p_raw.T, dtype=np.float64)
    r_sym = np.ascontiguousarray(0.5 * r_raw + 0.5 * r_raw.T, dtype=np.float64)

    resolved_gb = resolve_tda_grid_backend(grid_backend, n_ao=n_ao, n_grid=grid.n_grid)
    grad_ao = np.zeros((n_atoms, 3), dtype=np.float64)
    grad_wt = np.zeros((n_atoms, 3), dtype=np.float64)
    if not spec.has_dft_xc or grid.n_grid == 0:
        return grad_ao, grad_wt
    _validate_grid_geometry(
        grid,
        system,
        require_atom_positions=include_trans or include_wt,
    )

    is_singlet = spin_norm == "singlet"
    ao_atom_idx = _ao_atom_indices(basis)
    chunk_size = _chunk_size_for_ao_deriv2(n_ao, is_gga=spec.is_gga)
    sorted_atoms = bool(np.all(grid.atom_indices[:-1] <= grid.atom_indices[1:]))
    positions, pair_dist, pair_unit, a_ij = _becke_geometry_tables(system)

    def _compute_pointwise_multipliers(
        w_blk: np.ndarray,
        rho0: np.ndarray,
        grad0: np.ndarray | None,
        rho_p: np.ndarray,
        grad_p: np.ndarray | None,
        drho: np.ndarray,
        dgrad: np.ndarray | None,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
    ]:
        if spec.is_gga:
            assert grad0 is not None and grad_p is not None and dgrad is not None
            sig0: np.ndarray | None = np.sum(grad0 * grad0, axis=1)
        else:
            sig0 = None
        xc0 = eval_xc_rks(spec, np.maximum(rho0, 0.0), sigma=sig0, density_floor=floor)
        kern_s = _eval_rks_chunk_kernel(
            spec,
            rho0,
            grad0,
            is_singlet=True,
            density_floor=floor,
        )
        a_d_gxc, b_d_gxc, a_r_fxc, b_r_fxc = _eval_gxc_pointwise(
            spec,
            rho0,
            grad0,
            drho,
            dgrad,
            is_singlet=is_singlet,
            density_floor=floor,
        )

        a_on_p = w_blk * xc0.v_rho
        a_on_r = w_blk * a_r_fxc
        if spec.is_gga:
            assert (
                grad0 is not None
                and grad_p is not None
                and dgrad is not None
                and kern_s.k_rs is not None
                and kern_s.k_ss is not None
                and kern_s.k_gg is not None
                and b_d_gxc is not None
                and b_r_fxc is not None
            )
            g0_gp = np.sum(grad0 * grad_p, axis=1)
            a_fxc_p = kern_s.k_rr * rho_p + kern_s.k_rs * g0_gp
            b_fxc_p = (
                (kern_s.k_rs * rho_p + kern_s.k_ss * g0_gp)[:, None] * grad0
                + kern_s.k_gg[:, None] * grad_p
            )
            a_on_d = w_blk * (a_fxc_p + a_d_gxc)
            b_on_d: np.ndarray | None = w_blk[:, None] * (b_fxc_p + b_d_gxc)
            b_on_p: np.ndarray | None = (2.0 * w_blk * xc0.v_sigma)[:, None] * grad0
            b_on_r: np.ndarray | None = w_blk[:, None] * b_r_fxc
            e_v = xc0.v_rho * rho_p + (2.0 * xc0.v_sigma) * g0_gp
            e_f = 0.5 * (a_r_fxc * drho + np.sum(b_r_fxc * dgrad, axis=1))
        else:
            a_on_d = w_blk * (kern_s.k_rr * rho_p + a_d_gxc)
            b_on_d = None
            b_on_p = None
            b_on_r = None
            e_v = xc0.v_rho * rho_p
            e_f = 0.5 * a_r_fxc * drho

        return a_on_d, b_on_d, a_on_p, b_on_p, a_on_r, b_on_r, e_v + e_f

    if resolved_gb == "mlx_fp32":
        with _metal_cache_guard(), mx.stream(mx.gpu):
            d_gpu = mx.array(np.ascontiguousarray(d_sym, dtype=np.float32), dtype=mx.float32)
            p_gpu = mx.array(np.ascontiguousarray(p_sym, dtype=np.float32), dtype=mx.float32)
            r_gpu = mx.array(np.ascontiguousarray(r_sym, dtype=np.float32), dtype=mx.float32)
            for atom_idx in range(n_atoms):
                g_ao_atom = np.zeros((n_atoms, 3), dtype=np.float64)
                for coords_blk, w_blk, _ in _iter_atom_grid_chunks(
                    grid, atom_idx, chunk_size, sorted_atoms=sorted_atoms
                ):
                    ao_blk = (
                        eval_ao_on_grid_deriv2(basis, coords_blk)
                        if spec.is_gga
                        else eval_ao_on_grid(basis, coords_blk, deriv=1)
                    )
                    chi_gpu = mx.array(
                        np.ascontiguousarray(ao_blk[0], dtype=np.float32),
                        dtype=mx.float32,
                    )
                    dchi_gpu: mx.array | None = (
                        mx.array(
                            np.ascontiguousarray(ao_blk[1:4], dtype=np.float32),
                            dtype=mx.float32,
                        )
                        if spec.is_gga
                        else None
                    )
                    fd_gpu = _gpu_gemm_fp32_nn(chi_gpu, d_gpu)
                    fp_gpu = _gpu_gemm_fp32_nn(chi_gpu, p_gpu)
                    fr_gpu = _gpu_gemm_fp32_nn(chi_gpu, r_gpu)
                    rho0_g = mx.sum(fd_gpu * chi_gpu, axis=1)
                    rhop_g = mx.sum(fp_gpu * chi_gpu, axis=1)
                    drho_g = mx.sum(fr_gpu * chi_gpu, axis=1)
                    if spec.is_gga:
                        assert dchi_gpu is not None
                        g0_g = mx.stack(
                            [2.0 * mx.sum(fd_gpu * dchi_gpu[k], axis=1) for k in range(3)],
                            axis=1,
                        )
                        gp_g = mx.stack(
                            [2.0 * mx.sum(fp_gpu * dchi_gpu[k], axis=1) for k in range(3)],
                            axis=1,
                        )
                        dg_g = mx.stack(
                            [2.0 * mx.sum(fr_gpu * dchi_gpu[k], axis=1) for k in range(3)],
                            axis=1,
                        )
                        mx.eval(fd_gpu, fp_gpu, fr_gpu, rho0_g, rhop_g, drho_g, g0_g, gp_g, dg_g)
                        grad0: np.ndarray | None = np.asarray(g0_g, dtype=np.float64)
                        grad_p: np.ndarray | None = np.asarray(gp_g, dtype=np.float64)
                        dgrad: np.ndarray | None = np.asarray(dg_g, dtype=np.float64)
                        del g0_g, gp_g, dg_g
                    else:
                        mx.eval(fd_gpu, fp_gpu, fr_gpu, rho0_g, rhop_g, drho_g)
                        grad0 = None
                        grad_p = None
                        dgrad = None

                    f_d_np = np.asarray(fd_gpu, dtype=np.float64)
                    f_p_np = np.asarray(fp_gpu, dtype=np.float64)
                    f_r_np = np.asarray(fr_gpu, dtype=np.float64)
                    rho0 = np.asarray(rho0_g, dtype=np.float64)
                    rho_p = np.asarray(rhop_g, dtype=np.float64)
                    drho = np.asarray(drho_g, dtype=np.float64)
                    del fd_gpu, fp_gpu, fr_gpu, rho0_g, rhop_g, drho_g

                    a_on_d, b_on_d, a_on_p, b_on_p, a_on_r, b_on_r, e_tot = (
                        _compute_pointwise_multipliers(
                            w_blk, rho0, grad0, rho_p, grad_p, drho, dgrad
                        )
                    )
                    _accumulate_spin_ao_xc_grad_chunk_metal_fp32(
                        ao_blk,
                        chi_gpu,
                        dchi_gpu,
                        d_gpu,
                        f_d_np,
                        a_on_d,
                        b_on_d,
                        ao_atom_idx,
                        g_ao_atom,
                        is_gga=spec.is_gga,
                    )
                    _accumulate_spin_ao_xc_grad_chunk_metal_fp32(
                        ao_blk,
                        chi_gpu,
                        dchi_gpu,
                        p_gpu,
                        f_p_np,
                        a_on_p,
                        b_on_p,
                        ao_atom_idx,
                        g_ao_atom,
                        is_gga=spec.is_gga,
                    )
                    _accumulate_spin_ao_xc_grad_chunk_metal_fp32(
                        ao_blk,
                        chi_gpu,
                        dchi_gpu,
                        r_gpu,
                        f_r_np,
                        a_on_r,
                        b_on_r,
                        ao_atom_idx,
                        g_ao_atom,
                        is_gga=spec.is_gga,
                    )
                    del chi_gpu, dchi_gpu
                    if include_wt and n_atoms >= 2:
                        _accumulate_becke_weight_gradient_chunk(
                            coords_blk,
                            w_blk * e_tot,
                            atom_idx,
                            positions,
                            pair_dist,
                            pair_unit,
                            a_ij,
                            grad_wt,
                        )
                if include_trans:
                    g_ao_atom[atom_idx] = 0.0
                    g_ao_atom[atom_idx] = -np.sum(g_ao_atom, axis=0)
                grad_ao += g_ao_atom
            del d_gpu, p_gpu, r_gpu
    else:
        for atom_idx in range(n_atoms):
            g_ao_atom = np.zeros((n_atoms, 3), dtype=np.float64)
            for coords_blk, w_blk, _ in _iter_atom_grid_chunks(
                grid, atom_idx, chunk_size, sorted_atoms=sorted_atoms
            ):
                ao_blk = (
                    eval_ao_on_grid_deriv2(basis, coords_blk)
                    if spec.is_gga
                    else eval_ao_on_grid(basis, coords_blk, deriv=1)
                )
                chi = ao_blk[0]
                f_d = chi @ d_sym
                f_p = chi @ p_sym
                f_r = chi @ r_sym
                rho0 = np.einsum("gi,gi->g", f_d, chi)
                rho_p = np.einsum("gi,gi->g", f_p, chi)
                drho = np.einsum("gi,gi->g", f_r, chi)
                if spec.is_gga:
                    grad0 = np.column_stack(
                        [2.0 * np.einsum("gi,gi->g", f_d, ao_blk[k]) for k in (1, 2, 3)]
                    )
                    grad_p = np.column_stack(
                        [2.0 * np.einsum("gi,gi->g", f_p, ao_blk[k]) for k in (1, 2, 3)]
                    )
                    dgrad = np.column_stack(
                        [2.0 * np.einsum("gi,gi->g", f_r, ao_blk[k]) for k in (1, 2, 3)]
                    )
                else:
                    grad0 = None
                    grad_p = None
                    dgrad = None

                a_on_d, b_on_d, a_on_p, b_on_p, a_on_r, b_on_r, e_tot = (
                    _compute_pointwise_multipliers(
                        w_blk, rho0, grad0, rho_p, grad_p, drho, dgrad
                    )
                )
                _accumulate_spin_ao_xc_grad_chunk(
                    ao_blk,
                    d_sym,
                    f_d,
                    a_on_d,
                    b_on_d,
                    ao_atom_idx,
                    g_ao_atom,
                    is_gga=spec.is_gga,
                )
                _accumulate_spin_ao_xc_grad_chunk(
                    ao_blk,
                    p_sym,
                    f_p,
                    a_on_p,
                    b_on_p,
                    ao_atom_idx,
                    g_ao_atom,
                    is_gga=spec.is_gga,
                )
                _accumulate_spin_ao_xc_grad_chunk(
                    ao_blk,
                    r_sym,
                    f_r,
                    a_on_r,
                    b_on_r,
                    ao_atom_idx,
                    g_ao_atom,
                    is_gga=spec.is_gga,
                )
                if include_wt and n_atoms >= 2:
                    _accumulate_becke_weight_gradient_chunk(
                        coords_blk,
                        w_blk * e_tot,
                        atom_idx,
                        positions,
                        pair_dist,
                        pair_unit,
                        a_ij,
                        grad_wt,
                    )
            if include_trans:
                g_ao_atom[atom_idx] = 0.0
                g_ao_atom[atom_idx] = -np.sum(g_ao_atom, axis=0)
            grad_ao += g_ao_atom

    _check_finite_array(grad_ao, "tda_xc_ao_gradient")
    _check_finite_array(grad_wt, "tda_xc_weight_gradient")
    return grad_ao, grad_wt


_REAL_METAL_RI_EXECUTOR = RIMetalFP32ResponseExecutor


def _open_metal_ri_response_executor(
    b_scf: np.ndarray,
    b_lr: np.ndarray | None = None,
) -> RIMetalFP32ResponseExecutor:
    """Create a Metal FP32 RI response executor wired to this module's GEMM helpers."""

    inst = RIMetalFP32ResponseExecutor(b_scf, b_lr)
    if isinstance(inst, _REAL_METAL_RI_EXECUTOR):
        inst._gemm_nn = _gpu_gemm_fp32_nn
        inst._gemm_nt = _gpu_gemm_fp32_nt
    return inst


def _ri_j_action_ao(
    b_tensor: np.ndarray,
    m_sym: np.ndarray,
    *,
    backend: TDDFTBackend,
    metal_ri_exec: RIMetalFP32ResponseExecutor | None = None,
) -> np.ndarray:
    """Compute ``J(M) = sum_P B_P * Tr(B_P M)`` in bounded slabs on CPU or Metal FP32."""

    n_eff, n_ao, _ = b_tensor.shape
    if n_eff == 0 or not np.any(m_sym):
        return np.zeros((n_ao, n_ao), dtype=np.float64)

    if backend == "mlx_fp32":
        if metal_ri_exec is not None:
            return metal_ri_exec.apply(m_sym, symmetric=True, c_j=1.0)
        with _open_metal_ri_response_executor(b_tensor) as local_exec:
            return local_exec.apply(m_sym, symmetric=True, c_j=1.0)

    with RICPUResponseExecutor(
        b_tensor,
        workspace_budget_bytes=_GRAD_HOST_BUFFER_CAP_BYTES,
    ) as cpu_exec:
        return cpu_exec.apply(m_sym, symmetric=True, c_j=1.0)


def _ri_k_action_ao(
    b_tensor: np.ndarray,
    m_ao: np.ndarray,
    *,
    backend: TDDFTBackend,
    symmetric_input: bool = False,
    metal_ri_exec: RIMetalFP32ResponseExecutor | None = None,
) -> np.ndarray:
    """Compute ``K(M) = sum_P B_P @ M @ B_P`` for symmetric or non-symmetric ``M``."""

    n_eff, n_ao, _ = b_tensor.shape
    if n_eff == 0 or not np.any(m_ao):
        return np.zeros((n_ao, n_ao), dtype=np.float64)

    if backend == "mlx_fp32":
        if metal_ri_exec is not None:
            return metal_ri_exec.apply(m_ao, symmetric=symmetric_input, c_k=1.0)
        with _open_metal_ri_response_executor(b_tensor) as local_exec:
            return local_exec.apply(m_ao, symmetric=symmetric_input, c_k=1.0)

    with RICPUResponseExecutor(
        b_tensor,
        workspace_budget_bytes=_GRAD_HOST_BUFFER_CAP_BYTES,
    ) as cpu_exec:
        return cpu_exec.apply(m_ao, symmetric=symmetric_input, c_k=1.0)


def _ks_fock_response_ao(
    b_scf: np.ndarray,
    b_lr: np.ndarray | None,
    xc_singlet_kernel: _RKSGridKernel | None,
    m_ao: np.ndarray,
    *,
    hf_exchange_alpha: float,
    lr_exchange_beta: float,
    backend: TDDFTBackend,
    cpu_ri_exec: RICPUResponseExecutor | None = None,
    metal_ri_exec: RIMetalFP32ResponseExecutor | None = None,
) -> np.ndarray:
    """Compute closed-shell KS response ``J - 0.5 c_x K - 0.5 c_lr K_lr + f_xc``."""

    has_lr = b_lr is not None and b_lr.shape[0] > 0
    eff_klr = -0.5 * lr_exchange_beta if (lr_exchange_beta != 0.0 and has_lr) else 0.0
    if backend == "mlx_fp32":
        if metal_ri_exec is not None:
            g_ao = metal_ri_exec.apply(
                m_ao,
                symmetric=True,
                c_j=1.0,
                c_k=-0.5 * hf_exchange_alpha,
                c_klr=eff_klr,
            )
        else:
            with _open_metal_ri_response_executor(
                b_scf,
                b_lr if has_lr else None,
            ) as local_metal_exec:
                g_ao = local_metal_exec.apply(
                    m_ao,
                    symmetric=True,
                    c_j=1.0,
                    c_k=-0.5 * hf_exchange_alpha,
                    c_klr=eff_klr,
                )
    elif cpu_ri_exec is not None:
        g_ao = cpu_ri_exec.apply(
            m_ao,
            symmetric=True,
            c_j=1.0,
            c_k=-0.5 * hf_exchange_alpha,
            c_klr=eff_klr,
        )
    else:
        with RICPUResponseExecutor(
            b_scf,
            b_lr if has_lr else None,
            workspace_budget_bytes=_GRAD_HOST_BUFFER_CAP_BYTES,
        ) as local_exec:
            g_ao = local_exec.apply(
                m_ao,
                symmetric=True,
                c_j=1.0,
                c_k=-0.5 * hf_exchange_alpha,
                c_klr=eff_klr,
            )

    if xc_singlet_kernel is not None:
        v_xc = xc_singlet_kernel.contract(m_ao)
        g_ao += v_xc
        np.copyto(v_xc, g_ao.T)
        g_ao += v_xc
        g_ao *= 0.5
    return g_ao


def _build_tda_r_response_ao(
    b_scf: np.ndarray,
    b_lr: np.ndarray | None,
    xc_tda_kernel: _RKSGridKernel | None,
    r_ao: np.ndarray,
    *,
    delta_s: float,
    hf_exchange_alpha: float,
    lr_exchange_beta: float,
    backend: TDDFTBackend,
    cpu_ri_exec: RICPUResponseExecutor | None = None,
    metal_ri_exec: RIMetalFP32ResponseExecutor | None = None,
) -> np.ndarray:
    """Compute non-symmetric TDA response ``2 delta_s J - c_x K - c_lr K_lr + f_xc``."""

    has_lr = b_lr is not None and b_lr.shape[0] > 0
    eff_klr = -lr_exchange_beta if (lr_exchange_beta != 0.0 and has_lr) else 0.0
    if backend == "mlx_fp32":
        if metal_ri_exec is not None:
            h_r = metal_ri_exec.apply(
                r_ao,
                symmetric=False,
                c_j=2.0 * delta_s,
                c_k=-hf_exchange_alpha,
                c_klr=eff_klr,
            )
        else:
            with _open_metal_ri_response_executor(
                b_scf,
                b_lr if has_lr else None,
            ) as local_metal_exec:
                h_r = local_metal_exec.apply(
                    r_ao,
                    symmetric=False,
                    c_j=2.0 * delta_s,
                    c_k=-hf_exchange_alpha,
                    c_klr=eff_klr,
                )
    elif cpu_ri_exec is not None:
        h_r = cpu_ri_exec.apply(
            r_ao,
            symmetric=False,
            c_j=2.0 * delta_s,
            c_k=-hf_exchange_alpha,
            c_klr=eff_klr,
        )
    else:
        with RICPUResponseExecutor(
            b_scf,
            b_lr if has_lr else None,
            workspace_budget_bytes=_GRAD_HOST_BUFFER_CAP_BYTES,
        ) as local_exec:
            h_r = local_exec.apply(
                r_ao,
                symmetric=False,
                c_j=2.0 * delta_s,
                c_k=-hf_exchange_alpha,
                c_klr=eff_klr,
            )

    if xc_tda_kernel is not None:
        h_r += xc_tda_kernel.contract(r_ao + r_ao.T)
    return h_r


def _solve_cpks_zvector(
    b_scf: np.ndarray,
    b_lr: np.ndarray | None,
    xc_singlet_kernel: _RKSGridKernel | None,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    eps_occ: np.ndarray,
    eps_vir: np.ndarray,
    lagrangian_vo: np.ndarray,
    *,
    hf_exchange_alpha: float,
    lr_exchange_beta: float,
    tol: float,
    max_iter: int,
    backend: TDDFTBackend,
    use_fp32: bool,
    cpu_ri_exec: RICPUResponseExecutor | None = None,
    metal_ri_exec: RIMetalFP32ResponseExecutor | None = None,
) -> tuple[np.ndarray, bool, int, float]:
    """Solve the closed-shell CPKS Z-vector equation via preconditioned CG with GMRES fallback.

    CG and the GMRES fallback each take at most ``max_iter`` Krylov steps. With
    ``use_fp32`` the residual comes from the FP32 response operator, so ``tol`` is
    raised to ``_FP32_CPKS_TOL_FLOOR * max(1, max|rhs|)``.
    """

    eps_diff = eps_vir[:, None] - eps_occ[None, :]
    if float(np.min(eps_diff)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "CPKS Z-vector requires strictly positive virtual-occupied orbital energy gaps"
        raise ValueError(msg)

    rhs = -np.ascontiguousarray(lagrangian_vo, dtype=np.float64)
    rhs_norm = float(np.max(np.abs(rhs)))
    eff_tol = max(tol, _FP32_CPKS_TOL_FLOOR * max(1.0, rhs_norm)) if use_fp32 else tol
    if rhs_norm <= eff_tol:
        return np.zeros_like(rhs), True, 0, rhs_norm

    if backend == "mlx_fp32" and metal_ri_exec is None:
        has_lr = b_lr is not None and b_lr.shape[0] > 0
        with _open_metal_ri_response_executor(
            b_scf,
            b_lr if has_lr else None,
        ) as owned_metal_exec:
            return _solve_cpks_zvector(
                b_scf,
                b_lr,
                xc_singlet_kernel,
                c_occ,
                c_vir,
                eps_occ,
                eps_vir,
                lagrangian_vo,
                hf_exchange_alpha=hf_exchange_alpha,
                lr_exchange_beta=lr_exchange_beta,
                tol=tol,
                max_iter=max_iter,
                backend=backend,
                use_fp32=use_fp32,
                metal_ri_exec=owned_metal_exec,
            )

    if backend != "mlx_fp32" and cpu_ri_exec is None:
        has_lr = b_lr is not None and b_lr.shape[0] > 0
        with RICPUResponseExecutor(
            b_scf,
            b_lr if has_lr else None,
            workspace_budget_bytes=_GRAD_HOST_BUFFER_CAP_BYTES,
        ) as owned_exec:
            return _solve_cpks_zvector(
                b_scf,
                b_lr,
                xc_singlet_kernel,
                c_occ,
                c_vir,
                eps_occ,
                eps_vir,
                lagrangian_vo,
                hf_exchange_alpha=hf_exchange_alpha,
                lr_exchange_beta=lr_exchange_beta,
                tol=tol,
                max_iter=max_iter,
                backend=backend,
                use_fp32=use_fp32,
                cpu_ri_exec=owned_exec,
            )

    inv_diag = 1.0 / eps_diff

    def matvec(z_mat: np.ndarray) -> np.ndarray:
        half_m = c_vir @ z_mat @ c_occ.T
        m_ao = half_m + half_m.T
        g_ao = _ks_fock_response_ao(
            b_scf,
            b_lr,
            xc_singlet_kernel,
            m_ao,
            hf_exchange_alpha=hf_exchange_alpha,
            lr_exchange_beta=lr_exchange_beta,
            backend=backend,
            cpu_ri_exec=cpu_ri_exec,
            metal_ri_exec=metal_ri_exec,
        )
        return eps_diff * z_mat + 2.0 * (c_vir.T @ g_ao @ c_occ)

    def _solve_gmres_fallback(x_init: np.ndarray) -> tuple[np.ndarray, bool, int, float]:
        n_v, n_o = rhs.shape
        n_total = n_v * n_o
        rhs_vec = rhs.ravel()
        inv_vec = inv_diag.ravel()
        gmres_iters = [0]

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
        rtol_gmres = min(0.5 * eff_tol / max(1.0, rhs_l2), 1e-12 if not use_fp32 else 1e-6)
        x0 = x_init.ravel() if np.all(np.isfinite(x_init)) else None
        # SciPy counts restart cycles in maxiter, so cap cycles * restart at max_iter.
        restart = min(_GMRES_RESTART, max_iter, n_total)
        sol, _ = scipy.sparse.linalg.gmres(
            lin_op,
            rhs_vec,
            x0=x0,
            M=precond,
            rtol=rtol_gmres,
            atol=0.5 * eff_tol,
            restart=restart,
            maxiter=max_iter // restart,
        )
        if not np.all(np.isfinite(sol)):
            return x_init, False, gmres_iters[0], float("inf")
        x_gm = sol.reshape(n_v, n_o)
        res_gm = float(np.max(np.abs(rhs - matvec(x_gm))))
        return x_gm, bool(np.isfinite(res_gm) and res_gm <= eff_tol), gmres_iters[0], res_gm

    x = np.zeros_like(rhs)
    r = rhs.copy()
    z = inv_diag * r
    p = z.copy()
    rz = float(np.sum(r * z))
    best_x = x.copy()
    best_res = rhs_norm

    for it in range(1, max_iter + 1):
        ap = matvec(p)
        pap = float(np.sum(p * ap))
        if not math.isfinite(pap) or pap <= 1e-30:
            x_gm, conv_gm, it_gm, res_gm = _solve_gmres_fallback(best_x)
            if conv_gm or res_gm < best_res:
                return x_gm, conv_gm, it + it_gm, res_gm
            return best_x, False, it, best_res

        alpha = rz / pap
        x = x + alpha * p
        r = r - alpha * ap
        res = float(np.max(np.abs(r)))
        if res < best_res:
            best_res = res
            best_x = x.copy()
        if res <= eff_tol:
            return x, True, it, res

        z = inv_diag * r
        rz_new = float(np.sum(r * z))
        if not math.isfinite(rz_new) or rz_new <= 0.0:
            x_gm, conv_gm, it_gm, res_gm = _solve_gmres_fallback(best_x)
            if conv_gm or res_gm < best_res:
                return x_gm, conv_gm, it + it_gm, res_gm
            return best_x, False, it, best_res
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    x_gm, conv_gm, it_gm, res_gm = _solve_gmres_fallback(best_x)
    if conv_gm or res_gm < best_res:
        return x_gm, conv_gm, max_iter + it_gm, res_gm
    return best_x, False, max_iter, best_res


def _tda_density_bytes(
    n_ao: int,
    factor: _MetricFactor,
    n_occ: int,
    n_occ_act: int,
    n_virt: int,
    *,
    coulomb: bool,
    exchange: bool,
) -> int:
    """Count the separable ``gamma_3c`` that stays live beside the transition one."""

    dense = 8 * factor.n_aux * n_ao**2
    # The separable Coulomb term adds two dense products to gamma_3c at once.
    size = (3 if coulomb else 2) * dense + 40 * factor.n_aux**2
    size = max(size, _scf_density_bytes(n_ao, factor))
    if exchange:
        size = max(
            size,
            _relaxed_density_bytes(n_ao, factor, n_occ),
            2 * dense + _transition_density_bytes(n_ao, factor, n_occ_act, n_virt),
        )
    return int(size)


def _build_tda_separable_2e_densities(
    b_tensor: np.ndarray,
    factor: _MetricFactor,
    c_occ: np.ndarray,
    d_mat: np.ndarray,
    p_rel_ao: np.ndarray,
    *,
    coulomb_coeff: float,
    exchange_coeff: float,
    eri_3c_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build separable RI 2e auxiliary densities for ``Tr(P_rel (c_J J - 0.5 c_K K)[D])``."""

    n_eff, n_ao, _ = b_tensor.shape
    n_aux = factor.n_aux
    n_occ = int(c_occ.shape[1])

    gamma_3c = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    gamma_2c = np.zeros((n_aux, n_aux), dtype=np.float64)
    if n_eff == 0 or (coulomb_coeff == 0.0 and exchange_coeff == 0.0):
        return gamma_3c, gamma_2c

    if coulomb_coeff != 0.0:
        b_flat = b_tensor.reshape(n_eff, n_ao * n_ao)
        c_d = factor.apply_inv_sqrt_t((b_flat @ d_mat.ravel())[:, None]).ravel()
        c_p = factor.apply_inv_sqrt_t((b_flat @ p_rel_ao.ravel())[:, None]).ravel()
        gamma_3c += coulomb_coeff * (
            c_d[:, None, None] * p_rel_ao[None, :, :] + c_p[:, None, None] * d_mat[None, :, :]
        )
        gamma_2c += (0.5 * coulomb_coeff) * (np.outer(c_d, c_p) + np.outer(c_p, c_d))
        if factor.has_dropped:
            assert eri_3c_raw is not None
            e_flat = eri_3c_raw.reshape(n_aux, n_ao * n_ao)
            gamma_2c += factor.dropped_2c_correction(
                e_flat @ d_mat.ravel(),
                e_flat @ p_rel_ao.ravel(),
                coeff=coulomb_coeff,
            )

    if exchange_coeff != 0.0 and n_occ > 0:
        b_pum = np.empty((n_eff, n_ao, n_occ), dtype=np.float64)
        p_blk = max(1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ)))
        for p0 in range(0, n_eff, p_blk):
            p1 = min(n_eff, p0 + p_blk)
            bp = p1 - p0
            b_pum[p0:p1] = (b_tensor[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(
                bp, n_ao, n_occ
            )
        tilde_e = factor.apply_inv_sqrt_t(b_pum.reshape(n_eff, n_ao * n_occ)).reshape(
            n_aux, n_ao, n_occ
        )
        m_pum = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
        for p0 in range(0, n_aux, p_blk):
            p1 = min(n_aux, p0 + p_blk)
            m_pum[p0:p1] = np.matmul(p_rel_ao, tilde_e[p0:p1])
            exch_blk = np.einsum("ui,pvi->puv", c_occ, m_pum[p0:p1])
            gamma_3c[p0:p1] -= exchange_coeff * (exch_blk + exch_blk.transpose(0, 2, 1))

        te_2d = tilde_e.reshape(n_aux, n_ao * n_occ)
        m_2d = m_pum.reshape(n_aux, n_ao * n_occ)
        exch_2c = te_2d @ m_2d.T
        gamma_2c -= (0.5 * exchange_coeff) * (exch_2c + exch_2c.T)

        if factor.has_dropped:
            assert eri_3c_raw is not None
            e_pum_raw = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
            pe_pum_raw = np.empty((n_aux, n_ao, n_occ), dtype=np.float64)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                e_pum_raw[p0:p1] = (
                    eri_3c_raw[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ
                ).reshape(bp, n_ao, n_occ)
                pe_pum_raw[p0:p1] = np.matmul(p_rel_ao, e_pum_raw[p0:p1])
            gamma_2c += factor.dropped_2c_correction(
                e_pum_raw,
                pe_pum_raw,
                coeff=-exchange_coeff,
            )

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _build_tda_r_2e_densities(
    b_tensor: np.ndarray,
    factor: _MetricFactor,
    c_act: np.ndarray,
    c_vir: np.ndarray,
    x_amp: np.ndarray,
    r_sym: np.ndarray,
    *,
    delta_s: float,
    exchange_coeff: float,
    eri_3c_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build non-separable RI 2e auxiliary densities for TDA transition Coulomb and exchange."""

    n_eff, n_ao, _ = b_tensor.shape
    n_aux = factor.n_aux
    n_occ_act = int(c_act.shape[1])
    n_virt = int(c_vir.shape[1])

    gamma_3c = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    gamma_2c = np.zeros((n_aux, n_aux), dtype=np.float64)
    if n_eff == 0 or (delta_s == 0.0 and exchange_coeff == 0.0):
        return gamma_3c, gamma_2c

    if delta_s != 0.0:
        b_flat = b_tensor.reshape(n_eff, n_ao * n_ao)
        c_r = factor.apply_inv_sqrt_t((b_flat @ r_sym.ravel())[:, None]).ravel()
        gamma_3c += (4.0 * delta_s) * c_r[:, None, None] * r_sym[None, :, :]
        gamma_2c += (2.0 * delta_s) * np.outer(c_r, c_r)
        if factor.has_dropped:
            assert eri_3c_raw is not None
            v_r_raw = eri_3c_raw.reshape(n_aux, n_ao * n_ao) @ r_sym.ravel()
            gamma_2c += factor.dropped_2c_correction(v_r_raw, v_r_raw, coeff=2.0 * delta_s)

    if exchange_coeff != 0.0:
        u_q = np.empty((n_eff, n_occ_act, n_virt), dtype=np.float64)
        w_q = np.empty((n_eff, n_occ_act, n_virt), dtype=np.float64)
        p_blk = max(
            1, min(n_eff, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * max(n_occ_act, n_virt)))
        )
        c_act_x = c_act @ x_amp
        c_vir_xt = c_vir @ x_amp.T
        for p0 in range(0, n_eff, p_blk):
            p1 = min(n_eff, p0 + p_blk)
            bp = p1 - p0
            b_2d = b_tensor[p0:p1].reshape(bp * n_ao, n_ao)
            tmp_u = (b_2d @ c_act_x).reshape(bp, n_ao, n_virt)
            u_q[p0:p1] = np.einsum("ui,pub->pib", c_act, tmp_u)
            tmp_w = (b_2d @ c_vir).reshape(bp, n_ao, n_virt)
            w_q[p0:p1] = np.einsum("ui,pub->pib", c_vir_xt, tmp_w)

        tu_2d = factor.apply_inv_sqrt_t(u_q.reshape(n_eff, n_occ_act * n_virt))
        tw_2d = factor.apply_inv_sqrt_t(w_q.reshape(n_eff, n_occ_act * n_virt))
        tu = tu_2d.reshape(n_aux, n_occ_act, n_virt)
        tw = tw_2d.reshape(n_aux, n_occ_act, n_virt)

        p_blk_aux = max(1, min(n_aux, _GRAD_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_ao)))
        for p0 in range(0, n_aux, p_blk_aux):
            p1 = min(n_aux, p0 + p_blk_aux)
            bp = p1 - p0
            tw_xt = (tw[p0:p1].reshape(bp * n_occ_act, n_virt) @ x_amp.T).reshape(
                bp, n_occ_act, n_occ_act
            )
            oo_tmp = (tw_xt.reshape(bp * n_occ_act, n_occ_act) @ c_act.T).reshape(
                bp, n_occ_act, n_ao
            )
            blk_oo = np.einsum("ui,piv->puv", c_act, oo_tmp)

            xt_tu = np.einsum("ia,pib->pab", x_amp, tu[p0:p1])
            vv_tmp = (xt_tu.reshape(bp * n_virt, n_virt) @ c_vir.T).reshape(bp, n_virt, n_ao)
            blk_vv = np.einsum("ua,pav->puv", c_vir, vv_tmp)

            gamma_3c[p0:p1] -= (0.5 * exchange_coeff) * (blk_oo + blk_oo.transpose(0, 2, 1))
            gamma_3c[p0:p1] -= (0.5 * exchange_coeff) * (blk_vv + blk_vv.transpose(0, 2, 1))

        exch_2c = tu_2d @ tw_2d.T
        gamma_2c -= (0.5 * exchange_coeff) * (exch_2c + exch_2c.T)

        if factor.has_dropped:
            assert eri_3c_raw is not None
            u_raw = np.empty((n_aux, n_occ_act, n_virt), dtype=np.float64)
            w_raw = np.empty((n_aux, n_occ_act, n_virt), dtype=np.float64)
            for p0 in range(0, n_aux, p_blk):
                p1 = min(n_aux, p0 + p_blk)
                bp = p1 - p0
                e_2d = eri_3c_raw[p0:p1].reshape(bp * n_ao, n_ao)
                tmp_u = (e_2d @ c_act_x).reshape(bp, n_ao, n_virt)
                u_raw[p0:p1] = np.einsum("ui,pub->pib", c_act, tmp_u)
                tmp_w = (e_2d @ c_vir).reshape(bp, n_ao, n_virt)
                w_raw[p0:p1] = np.einsum("ui,pub->pib", c_vir_xt, tmp_w)
            gamma_2c += factor.dropped_2c_correction(u_raw, w_raw, coeff=-exchange_coeff)

    gamma_2c = 0.5 * gamma_2c + 0.5 * gamma_2c.T
    return gamma_3c, gamma_2c


def _require_reference_functional(
    label: str,
    model: KSModel | None,
    spec: FunctionalSpec,
    name: str,
    part: str,
) -> None:
    """Require one calculation behind a tracking reference to use the functional of the gradient.

    The recorded parameters decide, so another name for the same functional is accepted. The
    grid and the density floor may differ, because the reference can belong to another
    geometry. Without a record, only the names can be compared.

    Args:
        label: Functional name that the reference gives for this calculation.
        model: Recorded model of the calculation, or ``None``.
        spec: Functional of the gradient.
        name: Argument name used in error messages.
        part: Name of the calculation used in error messages.
    """

    if model is None:
        if label != spec.name:
            msg = f"{name}.functional ({label!r}) does not match functional ({spec.name!r})"
            raise ValueError(msg)
        return
    differences = model.differences_from(KSModel(spec))
    if differences:
        msg = (
            f"{name} cannot select a state of this gradient, because its {part} used "
            f"{', '.join(differences)}. Solve the reference with the same functional"
        )
        raise ValueError(msg)


def _validate_reference_tddft_identity(
    reference: Any,
    spec: FunctionalSpec,
    name: str,
) -> None:
    """Require a reference `TDDFTResult` to be a converged TDA result for the target functional.

    Amplitudes are only meaningful in the MO basis that produced them, so a result
    from another functional cannot be read in this functional's MO frame. Plain
    arrays carry no identity and pass through.
    """

    if not isinstance(reference, TDDFTResult):
        return
    if reference.method != "tda":
        msg = f"{name} TDDFTResult must have method='tda', got {reference.method!r}"
        raise ValueError(msg)
    validate_reference_result(reference, name)
    response_model = reference.response_model
    if response_model is not None and reference.functional != response_model.functional.name:
        msg = (
            f"{name}.functional ({reference.functional!r}) does not match "
            f"{name}.response_model. Pass the result as returned by run_ri_tda"
        )
        raise ValueError(msg)
    _require_reference_functional(
        reference.functional, response_model, spec, name, "response kernel"
    )
    # The name of a TDA result belongs to its response kernel and says nothing about the SCF.
    if reference.scf_model is not None:
        _require_reference_functional(
            reference.functional, reference.scf_model, spec, name, "SCF"
        )


def _require_matching_reference_scf_model(
    reference: Any,
    rks_model: KSModel | None,
    ref_name: str,
    scf_name: str,
) -> None:
    """Require a reference `TDDFTResult` to record the same SCF model as its reference RKS."""

    if not isinstance(reference, TDDFTResult):
        return
    if reference.scf_model is None or rks_model is None:
        return
    differences = reference.scf_model.differences_from(rks_model)
    if differences:
        msg = (
            f"{ref_name} was not solved on {scf_name}, because its SCF used "
            f"{', '.join(differences)}. Pass the RKSResult that produced {ref_name}"
        )
        raise ValueError(msg)


def _resolve_tda_gradient_model(
    system: MolecularSystem,
    *,
    functional: str | FunctionalSpec | None,
    grid: MolecularGrid | None,
    grid_level: GridLevel | None,
    rks_result: RKSResult | None,
    tda_result: TDDFTResult | None,
    rks_config: RKSConfig | None,
) -> tuple[FunctionalSpec, MolecularGrid, float, bool]:
    """Resolve the Kohn-Sham model of the gradient and check it against supplied results.

    Omitted options come from ``rks_result``. Without one, the gradient runs its own SCF,
    and ``tda_result`` supplies the functional and whatever ``rks_config`` does not set.

    Both the SCF and the response of ``tda_result`` must have used exactly this model. Unlike
    for ``rks_result``, another grid is always an error, because the later check of the roots
    can miss a small difference. Nothing is compared for a model that is not recorded.

    A tracking reference is not checked here. It belongs to another geometry, so its grid
    differs, and its amplitudes only select a root.

    Returns:
        The functional, grid and density floor, and ``False`` if the caller passed a grid
        other than the one of ``rks_result``.
    """

    tda_model = None if tda_result is None else tda_result.response_model
    if tda_model is not None and tda_result.functional != tda_model.functional.name:
        msg = (
            "tda_result.functional does not match tda_result.response_model. Pass the result "
            "as returned by run_ri_tda"
        )
        raise ValueError(msg)
    is_floor_from_tda = False
    if rks_result is None and tda_result is not None:
        if functional is None:
            functional = tda_result.functional if tda_model is None else tda_model.functional
        if tda_model is not None and rks_config is None:
            if grid is None and grid_level is None:
                grid_level = tda_model.grid_level
            is_floor_from_tda = tda_model.density_floor is not None

    spec, mol_grid, density_floor, is_scf_grid = _resolve_ks_options(
        system,
        functional=functional,
        grid=grid,
        grid_level=grid_level,
        ks_result=rks_result,
        ks_config=rks_config,
        name="rks_result",
    )
    if is_floor_from_tda:
        density_floor = tda_model.density_floor

    # For an SCF of another geometry, the later check of the geometry gives the better error.
    is_same_frame = rks_result is None or rks_result.geometry_fingerprint in (
        None,
        compute_geometry_fingerprint(system),
    )
    if tda_result is not None and is_same_frame:
        used = KSModel.from_inputs(spec, density_floor, mol_grid)
        for part, model in (
            ("SCF reference", tda_result.scf_model),
            ("response kernel", tda_result.response_model),
        ):
            differences = [] if model is None else used.differences_from(model)
            if differences:
                msg = (
                    f"the {part} of tda_result used another Kohn-Sham model or geometry than "
                    f"this gradient, which has {', '.join(differences)}. Solve the SCF, the TDA "
                    "and the gradient with the same functional, grid and density_floor"
                )
                raise ValueError(msg)
    return spec, mol_grid, density_floor, is_scf_grid


def _require_accurate_lr_tensor(
    factor_lr: _MetricFactor | None,
    b_lr: np.ndarray,
    eri_3c_lr_raw: np.ndarray | None,
) -> None:
    """Compare a supplied long-range RI tensor with float64 integrals that are in memory.

    Those integrals exist when the metric dropped eigenvectors. Building them only for
    this check would cost as much as omitting the tensor, so the tensor is refused then.
    """

    error = math.inf
    if factor_lr is not None and eri_3c_lr_raw is not None:
        raw = eri_3c_lr_raw.reshape(eri_3c_lr_raw.shape[0], -1)
        supplied = b_lr.reshape(b_lr.shape[0], -1)
        step = max(1, _GRAD_HOST_BUFFER_CAP_BYTES // (8 * raw.shape[0]))
        error = 0.0
        for start in range(0, raw.shape[1], step):
            block = factor_lr.apply_inv_sqrt(raw[:, start : start + step])
            block -= supplied[:, start : start + step]
            error = max(error, float(np.max(np.abs(block))))
    if not error <= _CLOSE_ROOT_LR_TENSOR_TOL:
        reason = "cannot be verified" if math.isinf(error) else f"is off by {error:.1e}"
        msg = (
            "RI-TDA roots within 1e-3 Ha need a long-range RI tensor that is accurate to "
            f"float64, and the supplied b_tensor_lr {reason}. Omit b_tensor_lr to build it here"
        )
        raise ValueError(msg)


class _NeedsTDAFloat64Integrals(Exception):
    """Internal signal that close RI-TDA roots need float64 integrals."""

    def __init__(self, orbital_frame: _ReferenceOrbitalFrame) -> None:
        super().__init__()
        self.orbital_frame = orbital_frame


def _run_ri_tda_gradient_core(
    system: MolecularSystem,
    basis: str | BasisSet,
    **options: Any,
) -> tuple[
    RITDAGradientResult,
    np.ndarray,
    RKSResult,
    BasisSet,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Run the RI-TDA gradient, and again on float64 integrals if close roots need them."""

    try:
        return _run_ri_tda_gradient_once(system, basis, **options)
    except _NeedsTDAFloat64Integrals as exc:
        first_frame = exc.orbital_frame
    # New integrals give new orbitals, which can differ in sign or rotate within a near-degenerate
    # pair. Reference amplitudes without a frame of their own belong to the first orbitals.
    options = {**options, "eri_precision": "fp64"}
    if options.get("reference_orbital_frame") is None:
        options["reference_orbital_frame"] = first_frame
    return _run_ri_tda_gradient_once(system, basis, **options)


def _run_ri_tda_gradient_once(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    state_index: int = 1,
    n_roots: int | None = None,
    n_frozen: int = 0,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | int | None = None,
    point_charges: Any | None = None,
    rks_result: RKSResult | None = None,
    tda_result: TDDFTResult | None = None,
    integrals: RIIntegrals | None = None,
    b_tensor_lr: np.ndarray | None = None,
    rks_config: RKSConfig | None = None,
    tda_tol: float = 1e-10,
    tda_max_iter: int = 200,
    cpks_tol: float = 1e-10,
    cpks_max_iter: int = 80,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: TDAGradBackend = "auto",
    grid_backend: TDAGridBackend = "auto",
    reference_amplitudes: np.ndarray | TDDFTResult | None = None,
    reference_rks: RKSResult | None = None,
    reference_orbital_frame: _ReferenceOrbitalFrame | None = None,
    track_min_overlap: float = 0.5,
    allow_ambiguous_state_match: bool = False,
    allow_unstable_reference: bool = False,
) -> tuple[
    RITDAGradientResult,
    np.ndarray,
    RKSResult,
    BasisSet,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Internal RI-TDA gradient driver returning result, amplitudes, and MO frame.

    ``reference_orbital_frame`` holds the orbitals of the reference amplitudes. The
    functional and recorded SCF model of ``reference_rks`` are checked here once the
    gradient functional is resolved.
    """

    state_idx = _require_pos_int(state_index, "state_index")
    spin_norm = _require_spin_state(spin_state)
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    tda_tol_val = _require_pos_float(tda_tol, "tda_tol")
    tda_max_it = _require_pos_int(tda_max_iter, "tda_max_iter")
    cpks_tol_val = _require_pos_float(cpks_tol, "cpks_tol")
    cpks_max_it = _require_pos_int(cpks_max_iter, "cpks_max_iter")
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

    if rks_config is not None and not isinstance(rks_config, RKSConfig):
        msg = f"rks_config must be an RKSConfig or None, got {type(rks_config).__name__}"
        raise ValueError(msg)
    if integrals is not None and not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals or None, got {type(integrals).__name__}"
        raise ValueError(msg)
    if rks_result is not None and not isinstance(rks_result, RKSResult):
        msg = f"rks_result must be an RKSResult or None, got {type(rks_result).__name__}"
        raise ValueError(msg)
    if tda_result is not None and not isinstance(tda_result, TDDFTResult):
        msg = f"tda_result must be a TDDFTResult or None, got {type(tda_result).__name__}"
        raise ValueError(msg)
    if grid is not None and not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid or None, got {type(grid).__name__}"
        raise ValueError(msg)
    if grid is not None and grid_level is not None:
        msg = "pass either grid or grid_level, not both"
        raise ValueError(msg)

    norm_grid_level = _normalize_grid_level(grid_level)
    schwarz_opt = _validate_optional_nonneg_real(schwarz_tol, "schwarz_tol")
    eri_prec_opt = _validate_optional_eri_precision(eri_precision, "eri_precision")
    eri_bk_opt = _validate_optional_eri_backend(eri_backend, "eri_backend")

    orb_basis, scf_aux, _ = _resolve_bases_for_gradient(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=None,
        spherical=spherical,
    )

    spec, mol_grid, density_floor, is_scf_grid = _resolve_tda_gradient_model(
        system,
        functional=functional,
        grid=grid,
        grid_level=norm_grid_level,
        rks_result=rks_result,
        tda_result=tda_result,
        rks_config=rks_config,
    )
    if reference_amplitudes is not None:
        _validate_reference_tddft_identity(reference_amplitudes, spec, "reference_amplitudes")
    if reference_rks is not None:
        ref_rks_model = recorded_ks_model(reference_rks, "reference_rks")
        _require_reference_functional(
            reference_rks.functional,
            ref_rks_model,
            spec,
            "reference_rks",
            "SCF",
        )
        _require_matching_reference_scf_model(
            reference_amplitudes,
            ref_rks_model,
            "reference_amplitudes",
            "reference_rks",
        )

    resolved_backend = resolve_tda_grad_backend(
        backend,
        n_ao=orb_basis.n_ao,
        n_aux=scf_aux.n_ao,
    )
    resolved_grid_backend = resolve_tda_grid_backend(
        grid_backend,
        n_ao=orb_basis.n_ao,
        n_grid=mol_grid.n_grid,
    )
    if not spec.has_dft_xc:
        # Hartree-Fock has no grid work, so no grid backend request can take effect.
        resolved_grid_backend = "cpu"
    eri_grad_backend: Literal["cpu", "metal"] = (
        "metal" if (eri_bk_opt == "metal" and mx.metal.is_available()) else "cpu"
    )
    if eri_bk_opt == "metal" and not mx.metal.is_available():
        msg = "Metal GPU three-center ERI backend requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)
    eri_backend_eff, eri_precision_eff = _resolve_grad_eri_options(
        eri_grad_backend,
        eri_backend=eri_bk_opt,
        eri_precision=eri_prec_opt,
        integrals_eri_precision=None if integrals is None else integrals.eri_precision,
    )
    actual_eri_precision: EriPrecision = (
        "fp32" if (eri_backend_eff == "metal" and eri_precision_eff == "fp32") else "fp64"
    )
    scf_schwarz_tol, exp_int_schwarz_tol, exp_scf_schwarz_tol = _resolve_scf_schwarz_state(
        orb_basis,
        scf_aux,
        schwarz_val=1e-12 if schwarz_opt is None else schwarz_opt,
        schwarz_explicit=schwarz_opt is not None,
        eri_precision=actual_eri_precision,
        eri_backend=eri_backend_eff,
        integrals=integrals,
        scf_result=rks_result,  # type: ignore[arg-type]
    )
    scf_schwarz_active = scf_schwarz_tol > 0.0

    pc_field = _coerce_point_charge_field(point_charges)
    pc_field = _validate_point_charges_for_integrals(pc_field, integrals)
    expected_e_nuc = _expected_nuclear_repulsion(system, pc_field)
    overlap_exact = compute_overlap_matrix(orb_basis)
    j2c_scf_sym = _symmetrize_matrix(compute_eri_2c_matrix(scf_aux))
    factor_scf = _factorize_metric_2c(j2c_scf_sym, lindep=lindep_val)
    eri_3c_scf_raw: np.ndarray | None = None

    need_lr = spec.lr_exchange_beta != 0.0 and spec.range_sep_omega_bohr_inv > 0.0
    factor_lr: _MetricFactor | None = None
    b_lr: np.ndarray | None = None
    eri_3c_lr_raw: np.ndarray | None = None
    if need_lr:
        factor_lr, b_lr, eri_3c_lr_raw = _prepare_lr_factor_and_b(
            orb_basis,
            scf_aux,
            spec.range_sep_omega_bohr_inv,
            lindep=lindep_val,
            screen_tol=screen_tol,
            b_tensor_lr=b_tensor_lr,
        )

    if rks_config is None:
        eff_rks_cfg = RKSConfig(
            functional=spec,
            grid_level=mol_grid.level,
            grid_backend="cpu",
            max_iterations=150,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
            density_floor=density_floor,
            backend="cpu",
        )
    else:
        eff_rks_cfg = replace(rks_config, functional=spec, grid_level=mol_grid.level)

    def _build_core_hamiltonian() -> tuple[np.ndarray, np.ndarray]:
        kinetic = compute_kinetic_matrix(orb_basis)
        nuclear = compute_nuclear_matrix(system.atomic_numbers, system.positions_bohr, orb_basis)
        if pc_field is not None and pc_field.n_charges > 0:
            nuclear = nuclear + compute_point_charge_attraction(
                pc_field,
                orb_basis,
                backend="cpu",
            )
        return kinetic, nuclear

    if integrals is None:
        eri_3c_scf_raw = compute_eri_3c_for_grad(
            orb_basis,
            scf_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=(
                (1e-12 if schwarz_opt is None else schwarz_opt)
                if rks_result is None
                else scf_schwarz_tol
            ),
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
        kinetic, nuclear = _build_core_hamiltonian()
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

    ao_cache = (
        prepare_grid_ao_cache(orb_basis, mol_grid, deriv=1 if spec.is_gga else 0)
        if spec.has_dft_xc
        else None
    )

    if rks_result is None:
        rks = run_rks(
            ints_work,
            orb_basis,
            mol_grid,
            functional=spec,
            b_tensor_lr=b_lr if need_lr else None,
            config=eff_rks_cfg,
        )
        if not rks.converged:
            msg = (
                f"RI-RKS failed to converge in {rks.iterations} iterations "
                f"(max_diis_error={rks.max_diis_error:.3e})"
            )
            raise ValueError(msg)
    else:
        rks = rks_result

    c_mo, eps_mo, fock_ao = _validate_rks_result_for_gradient(
        rks,
        system,
        orb_basis,
        overlap_exact,
        spec,
        mol_grid,
        expected_e_nuc=expected_e_nuc,
        aux_basis=scf_aux,
        point_charges=pc_field,
        integrals=integrals,
        expected_schwarz_tol=exp_scf_schwarz_tol,
    )
    dropped_ao = _build_dropped_ao_subspace(overlap_exact, c_mo)

    n_occ = int(rks.n_occ)
    n_mo = int(rks.n_mo)
    if n_frz < 0 or n_frz >= n_occ:
        msg = f"n_frozen ({n_frz}) must lie in [0, rks.n_occ - 1 ({n_occ - 1})]"
        raise ValueError(msg)
    n_occ_act = n_occ - n_frz
    n_virt = n_mo - n_occ
    n_tda_dim = n_occ_act * n_virt
    if n_virt < 1:
        msg = "RI-TDA gradient requires at least one virtual orbital"
        raise ValueError(msg)
    if state_idx > n_tda_dim:
        msg = f"state_index ({state_idx}) exceeds TDA dimension ({n_tda_dim})"
        raise ValueError(msg)

    c_occ = np.ascontiguousarray(c_mo[:, :n_occ], dtype=np.float64)
    c_act = np.ascontiguousarray(c_mo[:, n_frz:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(c_mo[:, n_occ:n_mo], dtype=np.float64)

    def _build_fock(density: np.ndarray, h_core: np.ndarray, b_tensor: np.ndarray) -> np.ndarray:
        return _build_rks_fock(
            density,
            h_core,
            orb_basis,
            mol_grid,
            spec,
            b_tensor,
            b_lr,
            ao_cache=ao_cache,
            density_floor=eff_rks_cfg.density_floor,
        )

    h_core_work = ints_work.kinetic + ints_work.nuclear
    if rks_result is not None:
        validate_supplied_scf(
            rks,
            lambda density: _build_fock(density, h_core_work, b_scf),
            "rks_result",
            is_fp32="mlx_fp32" in (rks.backend_used, rks.grid_backend_used),
        )
        if not is_scf_grid:
            warnings.warn(_other_grid_message("rks_result"), RuntimeWarning, stacklevel=4)

    eps_frz = eps_mo[:n_frz]
    eps_occ = eps_mo[:n_occ]
    eps_act = eps_mo[n_frz:n_occ]
    eps_vir = eps_mo[n_occ:n_mo]
    if float(np.min(eps_vir)) - float(np.max(eps_occ)) <= _FROZEN_ACTIVE_GAP_TOL:
        msg = "RI-TDA gradient requires strictly positive virtual-occupied energy gaps"
        raise ValueError(msg)
    if n_frz > 0:
        min_fa_gap = float(np.min(np.abs(eps_act[None, :] - eps_frz[:, None])))
        if min_fa_gap < _FROZEN_ACTIVE_GAP_TOL:
            msg = (
                "frozen and active occupied orbitals are nearly degenerate "
                f"(min |eps_act - eps_frz| = {min_fa_gap:.3e} Ha)"
            )
            raise ValueError(msg)

    ref_amps_3d: np.ndarray | None = None
    ref_root0 = state_idx - 1
    warned_ref_orbitals = True
    if reference_amplitudes is not None:
        if reference_orbital_frame is not None:
            ref_n_occ_act = int(reference_orbital_frame[1].shape[1])
            ref_n_virt = int(reference_orbital_frame[2].shape[1])
        else:
            warned_ref_orbitals = _warn_if_reference_orbitals_are_unknown(
                reference_amplitudes, rks_result, "reference_rks"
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

    root_backends = (resolved_backend, resolved_grid_backend)
    # A long-range factor built here needs no second check by the solver, which would repeat its
    # metric and integrals for every solve. A tensor from the caller is still checked there.
    b_lr_solver = b_lr if need_lr else None
    if b_lr_solver is not None and b_tensor_lr is None and b_lr_solver.shape[0] > 0:
        b_lr_solver = _wrap_trusted_b_lr_tensor(
            b_lr_solver, orb_basis, scf_aux, spec.range_sep_omega_bohr_inv
        )

    def _solve_roots(n_requested: int) -> TDDFTResult:
        solved = run_ri_tda(
            rks,
            ints_work,
            system=system,
            basis=orb_basis,
            b_lr_tensor=b_lr_solver,
            aux_basis=scf_aux,
            grid=mol_grid,
            n_roots=n_requested,
            spin_state=spin_norm,
            n_frozen=n_frz,
            tol=tda_tol_val,
            max_iter=tda_max_it,
            backend=root_backends[0],
            grid_backend=root_backends[1],
            functional=spec,
            ao_cache=ao_cache,
            density_floor=eff_rks_cfg.density_floor,
            allow_unstable_reference=allow_unstable,
        )
        if not solved.converged:
            msg = (
                f"RI-TDA failed to converge in {solved.iterations} iterations "
                f"for {n_requested} root(s)"
            )
            raise ValueError(msg)
        return solved

    is_fp32_eri = ints_work.eri_precision == "fp32"
    is_fp32_scf = rks.backend_used == "mlx_fp32" or (
        spec.has_dft_xc and rks.grid_backend_used == "mlx_fp32"
    )
    is_fp32_reference = is_fp32_eri or is_fp32_scf or rks.eri_precision == "fp32"

    def _require_float64_reference() -> None:
        # Rounding of the integrals or orbitals stays in them after a cast to float64, and an
        # older or edited result can carry no label or a wrong one. The labels only refuse early.
        if is_fp32_reference:
            msg = (
                "RI-TDA roots within 1e-3 Ha need float64 integrals and Kohn-Sham orbitals. "
                "Pass eri_precision='fp64', do not supply FP32 integrals or an rks_result that "
                "was solved in FP32 or with FP32 integrals, and use backend='cpu' and "
                "grid_backend='cpu' in rks_config"
            )
            raise ValueError(msg)
        if b_tensor_lr is not None and b_lr is not None and b_lr.shape[0] > 0:
            _require_accurate_lr_tensor(factor_lr, b_lr, eri_3c_lr_raw)
        if integrals is None and rks_result is None:
            return
        fock = _build_fock(rks.density_matrix, h_core_work, b_scf)
        error = float(np.max(np.abs(c_mo.T @ fock @ c_mo - np.diag(eps_mo))))
        if integrals is not None:
            eri_3c = compute_eri_3c_for_grad(
                orb_basis,
                scf_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=scf_schwarz_tol,
                precision="fp64",
                backend="cpu",
            )
            if scf_schwarz_active:
                apply_eri_3c_schwarz_mask(
                    eri_3c, orb_basis, scf_aux, schwarz_tol=scf_schwarz_tol, in_place=True
                )
            _, b_exact = _build_b_from_factor(j2c_scf_sym, factor_scf, eri_3c, lindep=lindep_val)
            exact = _build_fock(rks.density_matrix, sum(_build_core_hamiltonian()), b_exact)
            error = max(error, float(np.max(np.abs(c_mo.T @ (fock - exact) @ c_mo))))
        if not error <= _CLOSE_ROOT_FOCK_TOL_HA:
            msg = (
                "RI-TDA roots within 1e-3 Ha need more accurate inputs than the supplied "
                f"integrals or rks_result (Fock matrix error {error:.1e} Ha > "
                f"{_CLOSE_ROOT_FOCK_TOL_HA:.0e} Ha). Build the integrals with "
                "eri_precision='fp64' and solve the SCF with its default or tighter thresholds, "
                "or omit both"
            )
            raise ValueError(msg)

    def _refine_roots(n_requested: int) -> TDDFTResult:
        nonlocal root_backends
        is_own_choice = integrals is None and rks_result is None and eri_prec_opt is None
        if is_fp32_eri and not is_fp32_scf and is_own_choice:
            raise _NeedsTDAFloat64Integrals((orb_basis, c_act, c_vir))
        if is_fp32_reference:
            _require_float64_reference()
        root_backends = ("cpu", "cpu")
        return _solve_roots(n_requested)

    if tda_result is None:
        n_min_check = min(n_tda_dim, state_idx + 1)
        ref_floor = (ref_amps_3d.shape[0] + 1) if ref_amps_3d is not None else 0
        n_solve = (
            min(n_tda_dim, max(state_idx + 2, ref_floor, 4))
            if n_roots_val is None
            else min(n_tda_dim, max(n_roots_val, n_min_check))
        )
        tda = _solve_roots(n_solve)
    else:
        if tda_result.method != "tda":
            msg = f"tda_result must have method='tda', got {tda_result.method!r}"
            raise ValueError(msg)
        if not tda_result.converged:
            msg = "RI-TDA analytical gradient requires a converged TDDFTResult"
            raise ValueError(msg)
        # A recorded model was already compared by its parameters, whatever its name.
        if tda_result.response_model is None and tda_result.functional != spec.name:
            msg = (
                f"tda_result.functional ({tda_result.functional!r}) does not match "
                f"requested functional ({spec.name!r})"
            )
            raise ValueError(msg)
        if abs(float(tda_result.ground_energy) - float(rks.total_energy)) > 1e-10:
            msg = (
                "tda_result.ground_energy does not match rks.total_energy "
                f"({tda_result.ground_energy:.12f} vs {rks.total_energy:.12f})"
            )
            raise ValueError(msg)
        if tda_result.spin_state != spin_norm:
            msg = f"tda_result.spin_state ({tda_result.spin_state!r}) != {spin_norm!r}"
            raise ValueError(msg)
        if tda_result.n_frozen != n_frz:
            msg = f"tda_result.n_frozen ({tda_result.n_frozen}) != n_frozen ({n_frz})"
            raise ValueError(msg)
        if tda_result.n_occ_active != n_occ_act or tda_result.n_virt != n_virt:
            msg = "tda_result orbital dimensions do not match rks"
            raise ValueError(msg)
        n_min_check = (
            min(n_tda_dim, 2) if ref_amps_3d is not None else min(n_tda_dim, state_idx + 1)
        )
        if tda_result.excitation_energies.shape[0] < n_min_check:
            msg = (
                f"tda_result has only {tda_result.excitation_energies.shape[0]} root(s), "
                f"need at least {n_min_check} to verify non-degeneracy for "
                f"state_index={state_idx}"
            )
            raise ValueError(msg)
        if not allow_unstable:
            require_stable_reference(tda_result.excitation_energies, "RI-TDA gradient", "RKS")
        tda = tda_result

    ref_amps_match: np.ndarray | None = None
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

    def _select_root(solved: TDDFTResult) -> tuple[StateTrackingResult | None, int, float]:
        nonlocal warned_ref_orbitals
        if ref_amps_match is None:
            return None, state_idx - 1, 1.0
        tracked = match_excited_states(
            ref_amps_match,
            solved.amplitudes,
            target_energies_ev=solved.excitation_energies_ev,
            min_overlap=track_min_ovlp,
        )
        if reference_orbital_frame is None and not warned_ref_orbitals:
            is_fp32_match = (
                is_fp32_reference
                or "mlx_fp32" in (solved.backend_used, solved.grid_backend_used)
                or "mlx_fp32" in (
                    getattr(reference_amplitudes, "backend_used", None),
                    getattr(reference_amplitudes, "grid_backend_used", None),
                )
            )
            if _reference_disagrees_with_solved_roots(
                reference_amplitudes,
                tracked,
                ref_root0,
                solved.excitation_energies,
                is_fp32=is_fp32_match,
            ):
                _warn_reference_orbitals("reference_rks", stacklevel=6)
                warned_ref_orbitals = True
        selected, sign = resolve_tracked_root(
            ref_root0,
            tracked,
            min_overlap=track_min_ovlp,
            allow_ambiguous=allow_ambig_match,
        )
        return tracked, selected, sign

    # FP32 rounding of size r rotates two roots into each other by about r / gap, and the force
    # error follows that angle. A fresh solve with a close root is therefore repeated in float64.
    can_refine = tda_result is None and (
        is_fp32_reference or "mlx_fp32" in (tda.backend_used, tda.grid_backend_used)
    )
    n_refine = 0
    probe_energies: np.ndarray | None = None
    try:
        tracking_res, root0, phase_sign = _select_root(tda)
    except StateTrackingError:
        # The rotation can also hide the tracked state.
        if not (
            can_refine
            and _min_adjacent_gap(tda.excitation_energies) <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA
        ):
            raise
        n_refine = tda.excitation_energies.shape[0]
    else:
        if can_refine:
            energies = tda.excitation_energies
            omega = float(energies[root0])
            n_needed = min(n_tda_dim, root0 + 2)
            if (
                _min_root_gap(energies, root0) > _FP32_CLOSEROOT_REFINEMENT_GAP_HA
                and energies.shape[0] < n_needed
            ):
                energies = probe_energies = _solve_roots(n_needed).excitation_energies
            if (
                _min_root_gap(energies, root0, omega_ref=omega)
                <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA
            ):
                n_refine = max(tda.excitation_energies.shape[0], n_needed)
    if n_refine > 0:
        tda = _refine_roots(n_refine)
        probe_energies = None
        tracking_res, root0, phase_sign = _select_root(tda)
    selected_state_idx = root0 + 1

    def _solve_check_energies(n_needed: int) -> np.ndarray:
        nonlocal probe_energies
        if probe_energies is None:
            probe_energies = _solve_roots(n_needed).excitation_energies
        return probe_energies

    omega = float(tda.excitation_energies[root0])
    if tda_result is not None and ref_amps_match is None:
        _require_energy_order(tda.excitation_energies, "tda_result")
    validate_nondegenerate_root(
        *_sort_roots(tda.excitation_energies, root0),
        n_tda_dim,
        "RI-TDA",
        "tda_result",
        tol=_EXCITED_STATE_DEGENERACY_TOL,
        solve_energies=_solve_check_energies if tda_result is None else None,
    )
    energies = tda.excitation_energies if probe_energies is None else probe_energies
    is_close_root = (
        _min_root_gap(energies, root0, omega_ref=omega) <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA
    )
    if is_close_root:
        _require_float64_reference()

    x_amp = np.ascontiguousarray(phase_sign * tda.amplitudes[root0], dtype=np.float64)
    delta_s = 1.0 if spin_norm == "singlet" else 0.0

    # Computed here because dipoles in a supplied result are not otherwise verified.
    if spin_norm == "triplet":
        tdip = np.zeros(3, dtype=np.float64)
    else:
        dip_ao = compute_dipole_integrals(orb_basis)
        r_ov = np.einsum("xuv,ui,va->xia", dip_ao, c_act, c_vir, optimize=True)
        tdip = math.sqrt(2.0) * np.einsum("ia,xia->x", x_amp, r_ov)
    osc = (2.0 / 3.0) * omega * float(np.dot(tdip, tdip))

    # 1. Ground-state RI-RKS nuclear gradient component.
    d_rks = 2.0 * (c_occ @ c_occ.T)
    d_rks = 0.5 * d_rks + 0.5 * d_rks.T
    w_rks = 2.0 * ((c_occ * eps_occ[None, :]) @ c_occ.T)
    w_rks = 0.5 * w_rks + 0.5 * w_rks.T
    if dropped_ao is not None:
        w_rks = w_rks + dropped_ao.rhf_delta_w(fock_ao, d_rks)
        w_rks = 0.5 * w_rks + 0.5 * w_rks.T

    n_ao = orb_basis.n_ao
    has_exchange = spec.hf_exchange_alpha != 0.0
    has_lr_density = need_lr and factor_lr is not None and b_lr is not None and b_lr.shape[0] > 0
    density_bytes = _scf_density_bytes(n_ao, factor_scf, *((n_occ,) if has_exchange else ()))
    if has_lr_density:
        density_bytes = max(density_bytes, _scf_density_bytes(n_ao, factor_lr, n_occ))
    _admission.admit(additional_bytes=density_bytes)
    gamma_3c_rks, gamma_2c_rks = _build_rks_2e_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_rks,
        hf_exchange_alpha=spec.hf_exchange_alpha,
        eri_3c_scf_raw=eri_3c_scf_raw,
    )
    g_nuc = nuclear_repulsion_gradient(system)
    g_1e_rks = contract_1e_gradients(system, orb_basis, d_rks, w_rks)
    g_2e_rks = _contract_eri_3c_gradient_with_schwarz(
        orb_basis,
        scf_aux,
        gamma_3c_rks,
        pair_screen_tol=screen_tol,
        schwarz_tol=scf_schwarz_tol,
        apply_schwarz=scf_schwarz_active,
        n_atoms=system.n_atoms,
        backend=eri_grad_backend,
        in_place=True,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c_rks, n_atoms=system.n_atoms)
    del gamma_3c_rks, gamma_2c_rks

    if has_lr_density:
        gamma_3c_lr_rks, gamma_2c_lr_rks = _build_rks_lr_exchange_densities(
            b_lr,
            factor_lr,
            c_occ,
            lr_exchange_beta=spec.lr_exchange_beta,
            eri_3c_lr_raw=eri_3c_lr_raw,
        )
        g_2e_rks = g_2e_rks + (
            contract_eri_3c_lr_gradient(
                orb_basis,
                scf_aux,
                gamma_3c_lr_rks,
                spec.range_sep_omega_bohr_inv,
                pair_screen_tol=screen_tol,
                n_atoms=system.n_atoms,
            )
            - contract_eri_2c_lr_gradient(
                scf_aux,
                gamma_2c_lr_rks,
                spec.range_sep_omega_bohr_inv,
                n_atoms=system.n_atoms,
            )
        )
        del gamma_3c_lr_rks, gamma_2c_lr_rks

    g_xc_ao_rks, g_xc_wt_rks = contract_xc_gradient_rks(
        system,
        orb_basis,
        mol_grid,
        d_rks,
        spec,
        density_floor=eff_rks_cfg.density_floor,
    )
    rks_grad = g_nuc + g_1e_rks + g_2e_rks + g_xc_ao_rks + g_xc_wt_rks

    mm_grad_rks: np.ndarray | None = None
    if pc_field is not None:
        g_nuc_mm_qm, g_nuc_mm_mm = nuclear_mm_repulsion_gradients(system, pc_field)
        g_el_mm_qm_rks, g_el_mm_mm_rks = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            d_rks,
            backend="cpu",
        )
        rks_grad = rks_grad + g_nuc_mm_qm + g_el_mm_qm_rks
        mm_grad_rks = g_nuc_mm_mm + g_el_mm_mm_rks

    # 2. Excited-state TDA response operators, g_xc hyperkernel, and CPKS Z-vector.
    use_fp32 = "mlx_fp32" in (resolved_backend, resolved_grid_backend)
    xc_singlet_kernel: _RKSGridKernel | None = (
        _RKSGridKernel(
            orb_basis,
            mol_grid,
            d_rks,
            spec,
            is_singlet=True,
            ao_cache=ao_cache,
            grid_backend=resolved_grid_backend,
            density_floor=eff_rks_cfg.density_floor,
        )
        if spec.has_dft_xc
        else None
    )
    if spin_norm == "singlet":
        xc_tda_kernel = xc_singlet_kernel
    else:
        xc_tda_kernel = (
            _RKSGridKernel(
                orb_basis,
                mol_grid,
                d_rks,
                spec,
                is_singlet=False,
                ao_cache=ao_cache,
                grid_backend=resolved_grid_backend,
                density_floor=eff_rks_cfg.density_floor,
            )
            if spec.has_dft_xc
            else None
        )

    r_ao = c_act @ x_amp @ c_vir.T
    r_sym = np.ascontiguousarray(0.5 * (r_ao + r_ao.T), dtype=np.float64)
    p_r_ao = np.ascontiguousarray(r_ao + r_ao.T, dtype=np.float64)
    b_lr_resp = b_lr if (need_lr and b_lr is not None and b_lr.shape[0] > 0) else None

    def _validate_supplied_tda_root(check_exec: RICPUResponseExecutor) -> None:
        # Check in float64 on CPU, so FP32 rounding of this run cannot reject a good result.
        check_kernel = xc_tda_kernel
        if resolved_grid_backend != "cpu":
            check_kernel = _RKSGridKernel(
                orb_basis,
                mol_grid,
                d_rks,
                spec,
                is_singlet=spin_norm == "singlet",
                ao_cache=ao_cache,
                grid_backend="cpu",
                density_floor=eff_rks_cfg.density_floor,
            )
        eps_diff = eps_vir[None, :] - eps_act[:, None]

        def _apply_tda(x_mat: np.ndarray) -> np.ndarray:
            response = _build_tda_r_response_ao(
                b_scf,
                b_lr if need_lr else None,
                check_kernel,
                c_act @ x_mat @ c_vir.T,
                delta_s=delta_s,
                hf_exchange_alpha=spec.hf_exchange_alpha,
                lr_exchange_beta=spec.lr_exchange_beta,
                backend="cpu",
                cpu_ri_exec=check_exec,
            )
            return eps_diff * x_mat + c_act.T @ response @ c_vir

        is_fp32 = "mlx_fp32" in (tda.backend_used, tda.grid_backend_used)
        try:
            validate_supplied_root(
                tda.amplitudes,
                tda.excitation_energies,
                root0,
                _apply_tda,
                eps_diff,
                "tda_result",
                is_fp32=is_fp32 and not is_close_root,
            )
            _require_supplied_neighbors(
                tda.amplitudes,
                tda.excitation_energies,
                root0,
                _apply_tda,
                eps_diff,
                "tda_result",
                energy_tol=_SUPPLIED_ROOT_ENERGY_TOL[is_fp32 and not is_close_root],
            )
        except ValueError as exc:
            if not is_close_root:
                raise
            msg = (
                f"{exc}. Another root lies within 1e-3 Ha, so tda_result must be accurate to "
                "float64. Omit it, or solve it with backend='cpu' and grid_backend='cpu'"
            )
            raise ValueError(msg) from None

    if tda_result is not None and resolved_backend == "mlx_fp32":
        with RICPUResponseExecutor(
            b_scf,
            b_lr_resp,
            workspace_budget_bytes=_GRAD_HOST_BUFFER_CAP_BYTES,
        ) as check_cpu_exec:
            _validate_supplied_tda_root(check_cpu_exec)

    with ExitStack() as resp_stack:
        cpu_ri_exec: RICPUResponseExecutor | None = None
        metal_ri_exec: RIMetalFP32ResponseExecutor | None = None
        if resolved_backend == "mlx_fp32":
            metal_ri_exec = resp_stack.enter_context(
                _open_metal_ri_response_executor(b_scf, b_lr_resp)
            )
        else:
            cpu_ri_exec = resp_stack.enter_context(
                RICPUResponseExecutor(
                    b_scf,
                    b_lr_resp,
                    workspace_budget_bytes=_GRAD_HOST_BUFFER_CAP_BYTES,
                )
            )
            if tda_result is not None:
                _validate_supplied_tda_root(cpu_ri_exec)

        h_r = _build_tda_r_response_ao(
            b_scf,
            b_lr if need_lr else None,
            xc_tda_kernel,
            r_ao,
            delta_s=delta_s,
            hf_exchange_alpha=spec.hf_exchange_alpha,
            lr_exchange_beta=spec.lr_exchange_beta,
            backend=resolved_backend,
            cpu_ri_exec=cpu_ri_exec,
            metal_ri_exec=metal_ri_exec,
        )

        v_gxc = (
            build_gxc_contraction_rks(
                orb_basis,
                mol_grid,
                d_rks,
                p_r_ao,
                spec,
                spin_state=spin_norm,
                ao_cache=ao_cache,
                grid_backend=resolved_grid_backend,
                density_floor=eff_rks_cfg.density_floor,
            )
            if spec.has_dft_xc
            else np.zeros((orb_basis.n_ao, orb_basis.n_ao), dtype=np.float64)
        )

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

        g_p_unrel = _ks_fock_response_ao(
            b_scf,
            b_lr if need_lr else None,
            xc_singlet_kernel,
            p_unrel_ao,
            hf_exchange_alpha=spec.hf_exchange_alpha,
            lr_exchange_beta=spec.lr_exchange_beta,
            backend=resolved_backend,
            cpu_ri_exec=cpu_ri_exec,
            metal_ri_exec=metal_ri_exec,
        )
        lag_vo = 4.0 * (c_vir.T @ (g_p_unrel + v_gxc) @ c_occ) - (c_occ.T @ y_ao_vir).T
        lag_vo[:, n_frz:n_occ] += c_vir.T @ x_ao_act

        z_vo, cpks_converged, cpks_iters, cpks_res = _solve_cpks_zvector(
            b_scf,
            b_lr if need_lr else None,
            xc_singlet_kernel,
            c_occ,
            c_vir,
            eps_occ,
            eps_vir,
            lag_vo,
            hf_exchange_alpha=spec.hf_exchange_alpha,
            lr_exchange_beta=spec.lr_exchange_beta,
            tol=cpks_tol_val,
            max_iter=cpks_max_it,
            backend=resolved_backend,
            use_fp32=use_fp32,
            cpu_ri_exec=cpu_ri_exec,
            metal_ri_exec=metal_ri_exec,
        )

        p_mo[n_occ:n_mo, :n_occ] = 0.5 * z_vo
        p_mo[:n_occ, n_occ:n_mo] = 0.5 * z_vo.T
        p_rel_ao = c_mo @ p_mo @ c_mo.T
        p_rel_ao = 0.5 * p_rel_ao + 0.5 * p_rel_ao.T

        g_p_rel_tot = (
            _ks_fock_response_ao(
                b_scf,
                b_lr if need_lr else None,
                xc_singlet_kernel,
                p_rel_ao,
                hf_exchange_alpha=spec.hf_exchange_alpha,
                lr_exchange_beta=spec.lr_exchange_beta,
                backend=resolved_backend,
                cpu_ri_exec=cpu_ri_exec,
                metal_ri_exec=metal_ri_exec,
            )
            + v_gxc
        )

    a_tot = 2.0 * (eps_mo[:, None] * p_mo)
    a_tot[:, :n_occ] += 4.0 * (c_mo.T @ g_p_rel_tot @ c_occ)
    a_tot[:, n_frz:n_occ] += c_mo.T @ x_ao_act
    a_tot[:, n_occ:n_mo] += c_mo.T @ y_ao_vir
    w_tda_mo = 0.25 * (a_tot + a_tot.T)
    w_tda_ao = c_mo @ w_tda_mo @ c_mo.T
    if dropped_ao is not None:
        w_tda_ao = w_tda_ao + dropped_ao.mp2_delta_w(
            fock_ao,
            p_rel_ao,
            g_p_rel_tot,
            d_rks,
            x_ao_act,
            c_act,
            y_ao_vir,
            c_vir,
        )
    w_tda_ao = 0.5 * w_tda_ao + 0.5 * w_tda_ao.T

    # 3. Excited-state 1e, 2e (full-range and range-separated), XC, and QM/MM gradients.
    orbitals = (n_occ, n_occ_act, n_virt)
    density_bytes = _tda_density_bytes(
        n_ao, factor_scf, *orbitals, coulomb=True, exchange=has_exchange
    )
    if has_lr_density:
        # The full-range tensors are released before the long-range build.
        density_bytes = max(
            density_bytes,
            _tda_density_bytes(n_ao, factor_lr, *orbitals, coulomb=False, exchange=True),
        )
    _admission.admit(additional_bytes=density_bytes)
    gamma_3c_tda, gamma_2c_tda = _build_tda_separable_2e_densities(
        b_scf,
        factor_scf,
        c_occ,
        d_rks,
        p_rel_ao,
        coulomb_coeff=1.0,
        exchange_coeff=spec.hf_exchange_alpha,
        eri_3c_raw=eri_3c_scf_raw,
    )
    gamma_3c_r, gamma_2c_r = _build_tda_r_2e_densities(
        b_scf,
        factor_scf,
        c_act,
        c_vir,
        x_amp,
        r_sym,
        delta_s=delta_s,
        exchange_coeff=spec.hf_exchange_alpha,
        eri_3c_raw=eri_3c_scf_raw,
    )
    gamma_3c_tda += gamma_3c_r
    gamma_2c_tda += gamma_2c_r
    del gamma_3c_r, gamma_2c_r

    g_1e_tda = contract_1e_gradients(system, orb_basis, p_rel_ao, w_tda_ao)
    g_2e_tda = _contract_eri_3c_gradient_with_schwarz(
        orb_basis,
        scf_aux,
        gamma_3c_tda,
        pair_screen_tol=screen_tol,
        schwarz_tol=scf_schwarz_tol,
        apply_schwarz=scf_schwarz_active,
        n_atoms=system.n_atoms,
        backend=eri_grad_backend,
        in_place=True,
    ) - contract_eri_2c_gradient(scf_aux, gamma_2c_tda, n_atoms=system.n_atoms)
    del gamma_3c_tda, gamma_2c_tda

    if has_lr_density:
        gamma_3c_lr_sep, gamma_2c_lr_sep = _build_tda_separable_2e_densities(
            b_lr,
            factor_lr,
            c_occ,
            d_rks,
            p_rel_ao,
            coulomb_coeff=0.0,
            exchange_coeff=spec.lr_exchange_beta,
            eri_3c_raw=eri_3c_lr_raw,
        )
        gamma_3c_lr_r, gamma_2c_lr_r = _build_tda_r_2e_densities(
            b_lr,
            factor_lr,
            c_act,
            c_vir,
            x_amp,
            r_sym,
            delta_s=0.0,
            exchange_coeff=spec.lr_exchange_beta,
            eri_3c_raw=eri_3c_lr_raw,
        )
        gamma_3c_lr_sep += gamma_3c_lr_r
        gamma_2c_lr_sep += gamma_2c_lr_r
        del gamma_3c_lr_r, gamma_2c_lr_r
        g_2e_tda = g_2e_tda + (
            contract_eri_3c_lr_gradient(
                orb_basis,
                scf_aux,
                gamma_3c_lr_sep,
                spec.range_sep_omega_bohr_inv,
                pair_screen_tol=screen_tol,
                n_atoms=system.n_atoms,
            )
            - contract_eri_2c_lr_gradient(
                scf_aux,
                gamma_2c_lr_sep,
                spec.range_sep_omega_bohr_inv,
                n_atoms=system.n_atoms,
            )
        )
        del gamma_3c_lr_sep, gamma_2c_lr_sep

    g_xc_ao_tda, g_xc_wt_tda = contract_tda_xc_gradient_rks(
        system,
        orb_basis,
        mol_grid,
        d_rks,
        p_rel_ao,
        p_r_ao,
        spec,
        spin_state=spin_norm,
        grid_backend=resolved_grid_backend,
        density_floor=eff_rks_cfg.density_floor,
    )
    tda_grad = g_1e_tda + g_2e_tda + g_xc_ao_tda + g_xc_wt_tda

    mm_grad_tot: np.ndarray | None = None
    mm_forces_tot: np.ndarray | None = None
    if pc_field is not None:
        assert mm_grad_rks is not None
        g_qm_mm_tda, mm_grad_tda = contract_point_charge_gradients(
            system,
            orb_basis,
            pc_field,
            p_rel_ao,
            backend="cpu",
        )
        tda_grad = tda_grad + g_qm_mm_tda
        mm_grad_tot = mm_grad_rks + mm_grad_tda
        mm_forces_tot = -mm_grad_tot

    total_grad = rks_grad + tda_grad
    omega_ev = omega * _HARTREE_TO_EV
    wl_nm = _HC_EV_NM / omega_ev if omega_ev > 0.0 else math.inf
    e_rks = float(rks.total_energy)

    res = RITDAGradientResult(
        gradient=total_grad,
        forces=-total_grad,
        rks_gradient=rks_grad,
        tda_excitation_gradient=tda_grad,
        mm_gradient=mm_grad_tot,
        mm_forces=mm_forces_tot,
        total_energy=e_rks + omega,
        rks_energy=e_rks,
        excitation_energy=omega,
        excitation_energy_ev=omega_ev,
        wavelength_nm=wl_nm,
        transition_dipole=tdip,
        oscillator_strength=osc,
        functional=spec.name,
        state_index=selected_state_idx,
        spin_state=spin_norm,
        n_frozen=n_frz,
        cpks_converged=cpks_converged,
        cpks_iterations=cpks_iters,
        cpks_residual=cpks_res,
        backend_used=resolved_backend,
        grid_backend_used=resolved_grid_backend,
        state_amplitudes=x_amp,
        tracking_result=tracking_res,
    )
    return (
        res,
        np.ascontiguousarray(tda.amplitudes, dtype=np.float64),
        rks,
        orb_basis,
        c_act,
        c_vir,
        ref_amps_match,
    )


def run_ri_tda_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    state_index: int = 1,
    n_roots: int | None = None,
    n_frozen: int = 0,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | int | None = None,
    point_charges: Any | None = None,
    rks_result: RKSResult | None = None,
    tda_result: TDDFTResult | None = None,
    integrals: RIIntegrals | None = None,
    b_tensor_lr: np.ndarray | None = None,
    rks_config: RKSConfig | None = None,
    tda_tol: float = 1e-10,
    tda_max_iter: int = 200,
    cpks_tol: float = 1e-10,
    cpks_max_iter: int = 80,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float | None = None,
    eri_precision: EriPrecision | None = None,
    eri_backend: EriBackend | None = None,
    backend: TDAGradBackend = "auto",
    grid_backend: TDAGridBackend = "auto",
    reference_amplitudes: np.ndarray | TDDFTResult | None = None,
    reference_rks: RKSResult | None = None,
    reference_system: MolecularSystem | None = None,
    track_min_overlap: float = 0.5,
    allow_ambiguous_state_match: bool = False,
    allow_unstable_reference: bool = False,
) -> RITDAGradientResult:
    """Compute the analytical nuclear gradient for closed-shell molecular RI-TDA.

    Evaluates exact closed-shell RI-TDA singlet and triplet nuclear gradients
    across semilocal (``"lda"``/``"svwn"``, ``"pbe"``, ``"blyp"``), global
    hybrid (``"pbe0"``, ``"b3lyp"``), range-separated hybrid (``"cam-b3lyp"``),
    and pure Hartree-Fock (``"hf"``) functionals. Includes the third-order
    ``g_xc`` hyperkernel, coupled-perturbed Kohn-Sham (CPKS) Z-vector orbital
    relaxation, frozen-core active-frozen coupling, exact ``deriv=2`` AO Pulay
    derivatives, moving-grid translation, analytical Becke 1988 quadrature
    weight derivatives, range-separated 2c/3c RI derivatives, optional QM/MM
    point-charge forces, and optional overlap-based state tracking.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        functional: Optional canonical functional name or `FunctionalSpec`.
            When omitted, uses the one of ``rks_result`` with all its parameters,
            then the one of ``tda_result``, then the one of ``rks_config``, then
            ``"pbe"``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        state_index: One-based index of the excited state to differentiate
            (``1`` selects S1 or T1). Defaults to ``1``.
        n_roots: Optional number of TDA roots solved during Davidson
            diagonalization. Defaults to ``max(state_index + 2, 4)`` clamped to
            the TDA space.
        n_frozen: Number of lowest occupied spatial orbitals to freeze.
            Defaults to ``0``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`.
        grid: Optional pre-built `MolecularGrid` matching ``system``. Cannot be
            passed together with ``grid_level``.
        grid_level: Optional quadrature grid level, either a literal
            (``"coarse"``, ``"medium"``, ``"fine"``) or integer alias
            (``1``, ``2``, ``3``). When ``grid`` and ``grid_level`` are omitted,
            uses the grid of ``rks_result``, or without one the level of
            ``rks_config``, then of ``tda_result``, then ``"medium"``.
        point_charges: Optional `PointChargeField` or duck-typed point-charge
            object exposing ``.coords_bohr``, ``.charges``, and optional
            ``.include_nuc_mm``.
        rks_result: Optional converged `RKSResult` matching ``system``,
            ``basis``, ``aux_basis``, ``functional``, ``grid``, and
            ``point_charges``. Its functional parameters and density floor must
            match. Its orbitals and orbital energies must satisfy the Fock matrix
            rebuilt on the current grid. If they do so on an explicit ``grid`` other
            than the one of the SCF, a `RuntimeWarning` says so. If another root lies
            within ``1e-3`` Hartree of the target, the result must also be accurate
            to ``1e-7`` Hartree in that matrix and must not come from an FP32 solver
            or FP32 integrals. The default thresholds of `run_rks` are enough.
        tda_result: Optional converged `TDDFTResult` with ``method="tda"``
            matching ``rks_result``, ``functional``, ``spin_state``, and
            ``n_frozen``, with orthonormal amplitudes, every root below the
            selected one, and the next root above it unless none exists. A
            root that mixes with a neighbor or is otherwise inaccurate is
            rejected. A missing lower root is rejected when one trial vector
            reveals it, which does not catch every case. The same holds for a root
            missing between the selected and the next supplied one. If another
            supplied root lies within ``1e-3`` Hartree, the result must be accurate
            to float64, so most FP32 results are rejected there. Without
            ``reference_amplitudes`` the energies must not decrease, because
            ``state_index`` counts the states by energy. With them the roots may come
            in any order. Its SCF and response must both have used the functional
            parameters, grid, and density floor of this gradient. A result that does
            not record them is not compared.
        integrals: Optional `RIIntegrals` matching the requested bases and
            embedding. For a target with another root within ``1e-3`` Hartree, they
            are compared with integrals rebuilt in float64.
        b_tensor_lr: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` for range-separated hybrids. For a target with another
            root within ``1e-3`` Hartree, a tensor that is not accurate to float64
            or cannot be verified is rejected. Omitting it always works.
        rks_config: Optional `RKSConfig` used when ``rks_result`` is omitted. An
            explicit ``functional``, ``grid``, or ``grid_level`` overrides the
            matching config field. With a result only ``density_floor`` is used,
            and it must be the one of the SCF.
        tda_tol: Davidson residual tolerance when solving RI-TDA internally.
            Defaults to ``1e-10``.
        tda_max_iter: Maximum Davidson iterations when solving RI-TDA
            internally. Defaults to ``200``.
        cpks_tol: Convergence tolerance on the maximum absolute CPKS Z-vector
            residual. Defaults to ``1e-10``. When either resolved backend is
            ``"mlx_fp32"``, the tolerance is raised to at least
            ``1e-5 * max(1, max|rhs|)`` and ``cpks_residual`` reports the FP32
            residual. Select ``"cpu"`` for both backends to enforce a tighter
            value.
        cpks_max_iter: Maximum conjugate-gradient steps for the CPKS Z-vector.
            If CG does not converge, a GMRES fallback takes at most this many
            further steps. Defaults to ``80``.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue cutoff for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals and derivatives. Defaults to ``1e-15``.
        schwarz_tol: Optional Cauchy-Schwarz shell-triple screening threshold
            for Metal FP32 three-center ERIs.
        eri_precision: Optional three-center ERI precision override, ``"fp64"``
            or ``"fp32"``.
        eri_backend: Optional three-center ERI backend override, ``"auto"``,
            ``"cpu"``, or ``"metal"``.
        backend: Execution backend selector for RI response contractions, one
            of ``"auto"``, ``"cpu"``, ``"mlx_fp32"``, or ``"metal"``. Defaults
            to ``"auto"``. When a fresh FP32 solve finds another root within
            ``1e-3`` Hartree of the target, the roots are solved again in
            float64 on the CPU. FP32 integrals built here because of
            ``eri_backend="metal"`` are then rebuilt in float64 too. The
            remaining response keeps this backend, and the result reports it.
        grid_backend: Execution backend selector for XC grid contractions, one
            of ``"auto"``, ``"cpu"``, or ``"mlx_fp32"``. Defaults to
            ``"auto"``. Close roots are solved as described for ``backend``.
        reference_amplitudes: Optional reference TDA amplitudes (3D array,
            single-state 2D array, flattened 2D array, or `TDDFTResult`) for
            one-to-one overlap-based root selection. A `TDDFTResult` must be converged
            and use the same functional parameters. Its grid is not checked against the
            gradient grid, and arrays carry no method to check. Without
            ``reference_rks`` the amplitudes are read in the orbitals of this gradient,
            which is only correct for amplitudes of ``rks_result``. A `RuntimeWarning`
            is emitted when no ``rks_result`` is supplied or when a reference result
            comes from another SCF or disagrees with the orbitals of ``rks_result``.
            Bare arrays passed next to ``rks_result`` are trusted.
        reference_rks: Optional converged `RKSResult` that ``reference_amplitudes``
            were solved on, with the same functional parameters. The amplitudes are
            then transformed to the orbitals of this gradient, so other orbital signs,
            another order or another geometry cannot select a wrong state unnoticed.
            Defaults to ``None``.
        reference_system: Optional geometry of ``reference_rks`` in Bohr with the
            atoms, charge and spin of ``system``. Defaults to ``system``.
        track_min_overlap: Minimum required overlap in ``[0.0, 1.0]`` when
            ``reference_amplitudes`` is supplied. Defaults to ``0.5``.
        allow_ambiguous_state_match: If ``False``, fail closed with
            `StateTrackingError` when the tracked root is flagged ambiguous.
            Defaults to ``False``.
        allow_unstable_reference: If ``False``, raise `ValueError` when a TDA
            root lies at or below the RKS reference, within ``1e-6`` Hartree.
            Defaults to ``False``.

    Returns:
        Frozen `RITDAGradientResult` with total excited-state gradient, forces,
        RKS and TDA gradient decomposition, optional MM point-charge gradient,
        energies, transition dipole, oscillator strength, phase-aligned state
        amplitudes, optional tracking diagnostics, CPKS diagnostics, and
        backend telemetry.

    Raises:
        ValueError: If inputs are invalid, ``system`` is open-shell,
            ``state_index`` exceeds the TDA space, SCF or TDA fails to
            converge, precomputed results are unconverged or mismatched, the
            target state is degenerate with an adjacent root within ``1e-6``
            Hartree, another root lies within ``1e-3`` Hartree of the target
            while FP32 or otherwise inaccurate integrals or Kohn-Sham orbitals were
            requested or supplied, or a TDA root is not above the RKS reference and
            ``allow_unstable_reference`` is ``False``.
        StateTrackingError: If ``reference_amplitudes`` is supplied and state
            tracking fails overlap or ambiguity checks.
        RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
            requested without an available Apple Silicon Metal GPU.
    """

    reference_orbital_frame = _supplied_reference_frame(
        reference_rks,
        "reference_rks",
        RKSResult,
        reference_amplitudes,
        reference_system=reference_system,
        system=system,
        basis=basis,
        spherical=spherical,
        n_frozen=n_frozen,
    )
    res, *_ = _run_ri_tda_gradient_core(
        system,
        basis,
        functional=functional,
        spin_state=spin_state,
        state_index=state_index,
        n_roots=n_roots,
        n_frozen=n_frozen,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
        point_charges=point_charges,
        rks_result=rks_result,
        tda_result=tda_result,
        integrals=integrals,
        b_tensor_lr=b_tensor_lr,
        rks_config=rks_config,
        tda_tol=tda_tol,
        tda_max_iter=tda_max_iter,
        cpks_tol=cpks_tol,
        cpks_max_iter=cpks_max_iter,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        backend=backend,
        grid_backend=grid_backend,
        reference_amplitudes=reference_amplitudes,
        reference_rks=reference_rks,
        reference_orbital_frame=reference_orbital_frame,
        track_min_overlap=track_min_overlap,
        allow_ambiguous_state_match=allow_ambiguous_state_match,
        allow_unstable_reference=allow_unstable_reference,
    )
    return res


ri_tda_gradient = run_ri_tda_gradient


class TDAForceTerm:
    """`ForceTerm` adapter exposing closed-shell RI-TDA excited-state energies and forces.

    Wraps `run_ri_tda_gradient` for MLX geometry optimizers such as
    `minimize_energy`, supporting direct S1 or T1 excited-state geometry
    relaxation, vertical emission wavelengths, and Stokes-shift calculations in
    gas phase or in an external MM point-charge environment, with optional
    cross-geometry orbital-frame excited-state tracking across steps.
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
        functional: str | FunctionalSpec | None = None,
        state_index: int = 1,
        spin_state: Literal["singlet", "triplet"] = "singlet",
        n_roots: int | None = None,
        n_frozen: int = 0,
        aux_basis: str | None = None,
        grid_level: GridLevel | int | None = None,
        point_charges: Any | None = None,
        charge: int = 0,
        spin: int = 0,
        spherical: bool | None = None,
        unit: Literal["angstrom", "bohr"] = "angstrom",
        energy_unit: str = "kJ/mol",
        rks_config: RKSConfig | None = None,
        tda_tol: float = 1e-10,
        tda_max_iter: int = 200,
        cpks_tol: float = 1e-10,
        cpks_max_iter: int = 80,
        lindep: float = 1e-12,
        pair_screen_tol: float = 1e-15,
        schwarz_tol: float | None = None,
        eri_precision: EriPrecision | None = None,
        eri_backend: EriBackend | None = None,
        backend: TDAGradBackend = "auto",
        grid_backend: TDAGridBackend = "auto",
        track_state: bool = False,
        initial_reference_amplitudes: np.ndarray | TDDFTResult | None = None,
        initial_reference_rks: RKSResult | None = None,
        initial_reference_positions: Any | None = None,
        require_reference_on_track: bool = False,
        track_min_overlap: float = 0.5,
        allow_ambiguous_state_match: bool = False,
        allow_unstable_reference: bool = False,
        name: str = "tda",
    ) -> None:
        """Configure a closed-shell RI-TDA excited-state `ForceTerm`.

        Args:
            symbols_or_numbers: Sequence of element symbols or atomic numbers.
            basis: Bundled orbital basis set name (for example ``"def2-svp"``).
            functional: Optional canonical functional name or `FunctionalSpec`.
                When omitted, taken from ``rks_config``, or ``"pbe"`` without
                one. An explicit value overrides ``rks_config.functional``.
            state_index: One-based target excited state (``1`` for S1 or T1).
                Defaults to ``1``.
            spin_state: Spin multiplicity channel, ``"singlet"`` or
                ``"triplet"``. Defaults to ``"singlet"``.
            n_roots: Optional number of TDA roots solved at each step.
            n_frozen: Number of frozen core occupied spatial orbitals. Defaults
                to ``0``.
            aux_basis: Optional SCF auxiliary basis name.
            grid_level: Becke quadrature grid level, either a literal
                (``"coarse"``, ``"medium"``, ``"fine"``) or integer alias
                (``1``, ``2``, ``3``). When omitted, taken from ``rks_config``,
                or ``"medium"`` without one. An explicit value overrides
                ``rks_config.grid_level``.
            point_charges: Optional `PointChargeField` or duck-typed MM
                point-charge field held fixed during QM geometry optimization.
            charge: Net molecular charge. Defaults to ``0``.
            spin: Spin excess ``N_alpha - N_beta`` (must be ``0``).
            spherical: Optional spherical/Cartesian override for the orbital
                basis.
            unit: Coordinate unit of input ``positions``, ``"angstrom"`` or
                ``"bohr"``. Defaults to ``"angstrom"``.
            energy_unit: Output energy unit, one of ``"kJ/mol"``,
                ``"kcal/mol"``, ``"hartree"``, or ``"eV"``. Defaults to
                ``"kJ/mol"``.
            rks_config: Optional `RKSConfig` overriding tight gradient defaults.
            tda_tol: Davidson residual tolerance. Defaults to ``1e-10``.
            tda_max_iter: Maximum Davidson iterations. Defaults to ``200``.
            cpks_tol: CPKS Z-vector convergence tolerance. Defaults to
                ``1e-10``. Raised on FP32 backends as described in
                `run_ri_tda_gradient`.
            cpks_max_iter: Maximum CPKS Z-vector iterations for CG, and again
                for its GMRES fallback. Defaults to ``80``.
            lindep: Auxiliary metric eigenvalue threshold. Defaults to
                ``1e-12``.
            pair_screen_tol: Three-center pair screening threshold. Defaults to
                ``1e-15``.
            schwarz_tol: Optional Cauchy-Schwarz shell-triple screening
                threshold for Metal FP32 three-center ERIs.
            eri_precision: Optional three-center ERI precision override,
                ``"fp64"`` or ``"fp32"``.
            eri_backend: Optional three-center ERI backend override, ``"auto"``,
                ``"cpu"``, or ``"metal"``.
            backend: Execution backend selector for RI contractions, one of
                ``"auto"``, ``"cpu"``, ``"mlx_fp32"``, or ``"metal"``. Defaults
                to ``"auto"``. Close roots are solved again in float64 as
                described in `run_ri_tda_gradient`.
            grid_backend: Execution backend selector for XC grid contractions,
                one of ``"auto"``, ``"cpu"``, or ``"mlx_fp32"``. Defaults to
                ``"auto"``.
            track_state: If ``True``, track the target excited state across
                steps using orbital-frame-transported one-to-one amplitude
                overlap matching. Defaults to ``False``.
            initial_reference_amplitudes: Optional initial reference TDA
                amplitudes (2D/3D array or `TDDFTResult`) used when
                ``track_state`` is ``True``. Requires both
                ``initial_reference_rks`` and ``initial_reference_positions``
                so amplitudes are transported across SCF orbital gauges and
                geometries. A `TDDFTResult` must be converged, use the same
                functional parameters, and come from ``initial_reference_rks``.
                Defaults to ``None``.
            initial_reference_rks: Optional converged `RKSResult` defining the
                MO basis of ``initial_reference_amplitudes``. It must use the same
                functional parameters, but its grid may differ. Required when
                ``track_state`` is ``True`` and
                ``initial_reference_amplitudes`` is provided. Defaults to
                ``None``.
            initial_reference_positions: Optional nuclear coordinates of shape
                ``(n_atoms, 3)`` in ``unit`` corresponding to
                ``initial_reference_rks``. Required when ``track_state`` is
                ``True`` and ``initial_reference_amplitudes`` is provided.
                Defaults to ``None``.
            require_reference_on_track: If ``True`` and ``track_state`` is
                ``True``, fail closed with `StateTrackingError` when
                ``initial_reference_amplitudes`` is omitted. Defaults to
                ``False``.
            track_min_overlap: Minimum required overlap in ``[0.0, 1.0]`` when
                ``track_state`` is ``True``. Defaults to ``0.5``.
            allow_ambiguous_state_match: If ``False``, fail closed with
                `StateTrackingError` on ambiguous state matches. Defaults to
                ``False``.
            allow_unstable_reference: If ``False``, raise `ValueError` when a TDA
                root lies at or below the RKS reference, within ``1e-6`` Hartree. A
                long trial step of an optimizer can reach such a geometry and end the
                run. ``minimize_energy(..., method="l-bfgs-two-loop")`` limits its
                steps. Defaults to ``False``.
            name: Force-term label for diagnostics. Defaults to ``"tda"``.

        Raises:
            ValueError: If any chemical, functional, basis, grid, state, spin,
                unit, reference orbital frame, or solver parameter is invalid.
            StateTrackingError: If ``track_state=True`` and
                ``require_reference_on_track=True`` without
                ``initial_reference_amplitudes``, or if ``track_state=True``
                with ``initial_reference_amplitudes`` omits either
                ``initial_reference_rks`` or ``initial_reference_positions``.
            RuntimeError: If ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without an available Apple Silicon Metal GPU.
        """

        if not isinstance(basis, str):
            msg = f"basis must be a bundled basis name string, got {type(basis).__name__}"
            raise ValueError(msg)
        if aux_basis is not None and not isinstance(aux_basis, str):
            msg = f"aux_basis must be a basis name string or None, got {type(aux_basis).__name__}"
            raise ValueError(msg)
        if rks_config is not None and not isinstance(rks_config, RKSConfig):
            msg = f"rks_config must be an RKSConfig or None, got {type(rks_config).__name__}"
            raise ValueError(msg)
        if functional is None:
            functional = "pbe" if rks_config is None else rks_config.functional
        spec = resolve_functional(functional)
        grid_level_norm = _normalize_grid_level(grid_level)
        if grid_level_norm is None:
            grid_level_norm = "medium" if rks_config is None else rks_config.grid_level
        if not isinstance(unit, str) or unit.strip().lower() not in ("angstrom", "bohr"):
            msg = f"unit must be 'angstrom' or 'bohr', got {unit!r}"
            raise ValueError(msg)
        if spherical is not None and not isinstance(spherical, bool):
            msg = f"spherical must be a bool or None, got {spherical!r}"
            raise ValueError(msg)
        if not isinstance(name, str) or not name.strip():
            msg = f"name must be a nonempty string, got {name!r}"
            raise ValueError(msg)
        if not isinstance(backend, str) or backend not in ("auto", "cpu", "mlx_fp32", "metal"):
            msg = f"backend must be 'auto', 'cpu', 'mlx_fp32', or 'metal', got {backend!r}"
            raise ValueError(msg)
        if not isinstance(grid_backend, str) or grid_backend not in ("auto", "cpu", "mlx_fp32"):
            msg = f"grid_backend must be 'auto', 'cpu', or 'mlx_fp32', got {grid_backend!r}"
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
            _validate_reference_tddft_identity(
                initial_reference_amplitudes, spec, "initial_reference_amplitudes"
            )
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
                "TDAForceTerm with track_state=True and require_reference_on_track=True "
                "requires initial_reference_amplitudes"
            )
            raise StateTrackingError(msg)

        if track_state_val and init_ref_arr is not None and (
            initial_reference_rks is None or initial_reference_positions is None
        ):
            msg = (
                "TDAForceTerm with track_state=True and initial_reference_amplitudes "
                "requires both initial_reference_rks and initial_reference_positions "
                "for cross-step orbital-frame transport"
            )
            raise StateTrackingError(msg)

        schwarz_val = _validate_optional_nonneg_real(schwarz_tol, "schwarz_tol")
        eri_precision_req = _validate_optional_eri_precision(eri_precision, "eri_precision")
        eri_backend_req = _validate_optional_eri_backend(eri_backend, "eri_backend")
        if backend == "metal" and not mx.metal.is_available():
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

        tda_tol_val = _require_pos_float(tda_tol, "tda_tol")
        tda_max_it = _require_pos_int(tda_max_iter, "tda_max_iter")
        cpks_tol_val = _require_pos_float(cpks_tol, "cpks_tol")
        cpks_max_it = _require_pos_int(cpks_max_iter, "cpks_max_iter")
        lindep_val = _validate_nonneg_real(lindep, "lindep")
        screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
        energy_unit_norm, energy_scale = _ks_energy_scale_from_hartree(energy_unit)
        unit_norm = unit.strip().lower()
        unit_lit: Literal["angstrom", "bohr"] = "bohr" if unit_norm == "bohr" else "angstrom"
        pc_field = _coerce_point_charge_field(point_charges)

        if isinstance(symbols_or_numbers, (str, bytes)):
            msg = "symbols_or_numbers must be a sequence of element identifiers, not str or bytes"
            raise ValueError(msg)
        raw_items = list(symbols_or_numbers)
        if not raw_items:
            msg = "TDAForceTerm requires at least one atom"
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
                "TDAForceTerm requires a closed-shell molecule (spin == 0, even electrons), "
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
        init_ref_rks_val: RKSResult | None = None
        init_ref_pos_ro: np.ndarray | None = None
        if track_state_val and init_ref_arr is not None:
            assert initial_reference_rks is not None and initial_reference_positions is not None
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
                initial_reference_rks,
                "initial_reference_rks",
                RKSResult,
                ref_sys,
                "initial_reference_positions",
                basis,
                spherical=spherical,
                n_frozen=n_frz,
            )
            init_rks_model = recorded_ks_model(initial_reference_rks, "initial_reference_rks")
            _require_reference_functional(
                initial_reference_rks.functional,
                init_rks_model,
                spec,
                "initial_reference_rks",
                "SCF",
            )
            validate_reference_result(
                initial_reference_amplitudes,
                "initial_reference_amplitudes",
                scf_energy=float(initial_reference_rks.total_energy),
                scf_name="initial_reference_rks",
            )
            _require_matching_reference_scf_model(
                initial_reference_amplitudes,
                init_rks_model,
                "initial_reference_amplitudes",
                "initial_reference_rks",
            )
            _prepare_reference_amplitudes(
                init_ref_arr,
                state_idx=state_idx,
                n_occ_act=init_ref_frame[1].shape[1],
                n_virt=init_ref_frame[2].shape[1],
                spin_state=spin_norm,
            )
            init_ref_rks_val = initial_reference_rks
            init_ref_pos_ro = np.array(ref_pos_np, dtype=np.float64, copy=True)
            init_ref_pos_ro.setflags(write=False)

        self.name = name.strip()
        self.symbols = probe_sys.symbols
        self.atomic_numbers = probe_sys.atomic_numbers
        self.n_atoms = probe_sys.n_atoms
        self.basis = basis
        self.functional: FunctionalSpec = spec
        self.state_index = state_idx
        self.spin_state = spin_norm
        self.n_roots = n_roots_val
        self.n_frozen = n_frz
        self.aux_basis = aux_basis
        self.grid_level: GridLevel = grid_level_norm
        self.point_charges = pc_field
        self.charge = probe_sys.charge
        self.spin = probe_sys.spin
        self.spherical = spherical
        self.unit: Literal["angstrom", "bohr"] = unit_lit
        self.energy_unit = energy_unit_norm
        self.rks_config = rks_config
        self.tda_tol = tda_tol_val
        self.tda_max_iter = tda_max_it
        self.cpks_tol = cpks_tol_val
        self.cpks_max_iter = cpks_max_it
        self.lindep = lindep_val
        self.pair_screen_tol = screen_tol
        self.schwarz_tol = schwarz_val
        self.eri_precision: EriPrecision | None = eri_precision_req
        self.eri_backend: EriBackend | None = eri_backend_req
        self.backend: TDAGradBackend = backend
        self.grid_backend: TDAGridBackend = grid_backend
        self.track_state = track_state_val
        self.require_reference_on_track = req_ref_val
        self.track_min_overlap = track_ovlp_val
        self.allow_ambiguous_state_match = allow_ambig_val
        self.allow_unstable_reference = allow_unstable_val
        self.reference_amplitudes: np.ndarray | None = init_ref_arr
        self.reference_rks: RKSResult | None = init_ref_rks_val
        self.reference_positions: np.ndarray | None = init_ref_pos_ro
        self._reference_orbital_frame: _ReferenceOrbitalFrame | None = init_ref_frame
        self._energy_scale = energy_scale
        self._force_scale = energy_scale * (1.0 if unit_norm == "bohr" else 1.0 / BOHR_TO_ANGSTROM)
        self.last_result: RITDAGradientResult | None = None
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
                ``point_charges`` are invalid, SCF/TDA fails to converge, the
                target excited state is degenerate with an adjacent root, or a
                TDA root is not above the RKS reference and
                ``allow_unstable_reference`` is ``False``.
            StateTrackingError: If ``track_state`` is enabled and the required
                reference or orbital frame is missing, or state matching fails
                overlap or ambiguity checks.
            RuntimeError: If the CPKS Z-vector linear solver fails to converge,
                or if ``backend="metal"`` or ``eri_backend="metal"`` is
                requested without a Metal GPU.
        """

        if cell is not None:
            msg = "TDAForceTerm only supports isolated non-periodic molecules (cell must be None)"
            raise ValueError(msg)
        if (
            self.track_state
            and self.require_reference_on_track
            and self.reference_amplitudes is None
        ):
            msg = (
                "TDAForceTerm requires reference_amplitudes when track_state=True and "
                "require_reference_on_track=True"
            )
            raise StateTrackingError(msg)
        if (
            self.track_state
            and self.reference_amplitudes is not None
            and self._reference_orbital_frame is None
        ):
            msg = (
                "TDAForceTerm requires a stored reference orbital frame when tracking "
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
        ref_arg = self.reference_amplitudes if self.track_state else None
        ref_frame = self._reference_orbital_frame if self.track_state else None
        (
            res,
            tda_amps,
            rks_cur,
            orb_basis_cur,
            c_act_cur,
            c_vir_cur,
            ref_amps_proj,
        ) = _run_ri_tda_gradient_core(
            system,
            self.basis,
            functional=self.functional,
            spin_state=self.spin_state,
            state_index=self.state_index,
            n_roots=self.n_roots,
            n_frozen=self.n_frozen,
            aux_basis=self.aux_basis,
            grid_level=self.grid_level,
            point_charges=active_pc,
            rks_config=self.rks_config,
            tda_tol=self.tda_tol,
            tda_max_iter=self.tda_max_iter,
            cpks_tol=self.cpks_tol,
            cpks_max_iter=self.cpks_max_iter,
            spherical=self.spherical,
            lindep=self.lindep,
            pair_screen_tol=self.pair_screen_tol,
            schwarz_tol=self.schwarz_tol,
            eri_precision=self.eri_precision,
            eri_backend=self.eri_backend,
            backend=self.backend,
            grid_backend=self.grid_backend,
            reference_amplitudes=ref_arg,
            reference_orbital_frame=ref_frame,
            track_min_overlap=self.track_min_overlap,
            allow_ambiguous_state_match=self.allow_ambiguous_state_match,
            allow_unstable_reference=self.allow_unstable_reference,
        )
        if not res.cpks_converged:
            msg = (
                f"RI-TDA CPKS Z-vector did not converge in {res.cpks_iterations} "
                f"iterations (residual={res.cpks_residual:.3e})"
            )
            raise RuntimeError(msg)
        if self.track_state:
            next_ref = _next_reference_amplitudes(
                ref_arg,
                ref_frame,
                tda_amps,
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
            self.reference_rks = rks_cur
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
                are invalid, SCF/TDA fails to converge, the target excited
                state is degenerate with an adjacent root, or a TDA root is not
                above the RKS reference and ``allow_unstable_reference`` is
                ``False``.
            StateTrackingError: If ``track_state`` is enabled and the required
                reference or orbital frame is missing, or state matching fails
                overlap or ambiguity checks.
            RuntimeError: If the CPKS Z-vector linear solver fails to converge,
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
