"""Responsive Thole-damped polarizable QM/MM embedding and SCF coupling."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Literal

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._backend import bounded_qc_allocator, bounded_qc_cache
from mlx_atomistic.qc._diis import PulayDIIS
from mlx_atomistic.qc._dispatch import plan_exchange
from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _build_pair_e3d,
    _check_finite_array,
    _collect_ao_pair_batch,
    _coulomb_r_tensor,
    _expand_basis,
    _group_shell_pairs_by_l,
    _tuv_add_table,
    _tuv_count,
)
from mlx_atomistic.qc._spherical import n_cart
from mlx_atomistic.qc._ump2_metal import _gpu_gemm_fp32_nn
from mlx_atomistic.qc._validation import (
    _scf_overlap_mask,
    _update_bool,
    _update_f64_array,
    compute_core_hamiltonian_fingerprint,
    compute_electronic_embedding_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet, load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.integrals import (
    _as_real_f64_contiguous,
    _scf_eri_precision,
    _validate_basis_matches_system,
    build_ri_integrals,
)
from mlx_atomistic.qc.molecule import (
    BOHR_TO_ANGSTROM,
    MolecularSystem,
    _validate_real_numeric_positions,
)
from mlx_atomistic.qc.rhf import (
    RHFConfig,
    RHFResult,
    _build_exchange_half,
    _build_exchange_half_from_density,
    _build_exchange_half_from_density_ozaki,
    _diagonalize_fock,
    _MetalFP32RHFFockBuilder,
    _orbitals_of_final_state,
    _validate_initial_density,
    _warn_if_start_was_left,
)

__all__ = [
    "PolarizableRHFResult",
    "PolarizableSiteField",
    "compute_electric_field_integrals",
    "compute_permanent_mm_field",
    "compute_state_specific_polarization_shift",
    "run_polarizable_ri_rhf",
    "solve_induced_dipoles",
    "thole_damping_factors",
]

DipoleBackend = Literal["cpu", "mlx_fp32"]

_DIRECT_SOLVE_MAX_SITES: int = 512
_MATVEC_SCRATCH_CAP_BYTES: int = 64 << 20
_FIELD_INT_SCRATCH_CAP_BYTES: int = 32 << 20
_DEFAULT_FIELD_INTEGRAL_BYTES: int = 512 << 20
_POL_METAL_CACHE_LIMIT_BYTES: int = 64 << 20
_METAL_FP32_CG_TOL_FLOOR: float = 1e-5
_SMALL_V_TAYLOR_CUTOFF_F64: float = 0.1
_SMALL_V_TAYLOR_CUTOFF_F32: float = 0.25
_MAX_EXP_ARG_F64: float = 700.0
_MAX_EXP_ARG_F32: float = 80.0
_LANCZOS_MAX_STEPS: int = 512
_LANCZOS_MISS_PROBABILITY: float = 1.0e-6
_LANCZOS_SEED: int = 0x504F4C4152
_FP64_GERSHGORIN_CERT_LIMIT: float = 1.0 - 1.0e-12
_FP32_GERSHGORIN_CERT_LIMIT: float = 1.0 - 1.0e-4
_SYMMETRY_TOL: float = 1e-10
_SITE_MODEL_DOMAIN: bytes = b"mlx_atomistic.qc.polarizable_site_model.v1\0"
_POL_CATASTROPHE_MSG: str = (
    "polarization catastrophe: dipole response matrix is not positive definite"
)


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        msg = f"{name} must be a bool, got {value!r}"
        raise ValueError(msg)
    return value


def _require_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 1:
        msg = f"{name} must be at least 1, got {out}"
        raise ValueError(msg)
    return out


def _require_pos_float(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a positive finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        msg = f"{name} must be positive and finite, got {out!r}"
        raise ValueError(msg)
    return out


def _as_real_f64_copy(value: object, name: str) -> np.ndarray:
    raw = _validate_real_numeric_positions(value, name)
    return np.array(raw, dtype=np.float64, copy=True, order="C")


_THOLE_FE_OVER_V_COEFFS_F64: tuple[float, ...] = (
    1.0,
    -0.5,
    1.0 / 6.0,
    -1.0 / 24.0,
    1.0 / 120.0,
    -1.0 / 720.0,
    1.0 / 5040.0,
    -1.0 / 40320.0,
    1.0 / 362880.0,
)
_THOLE_FT_OVER_V2_COEFFS_F64: tuple[float, ...] = (
    0.5,
    -1.0 / 3.0,
    0.125,
    -1.0 / 30.0,
    1.0 / 144.0,
    -1.0 / 840.0,
    1.0 / 5760.0,
    -1.0 / 45360.0,
    1.0 / 403200.0,
)


def _require_input_shape(value: object, shape: tuple[int, ...], name: str) -> None:
    """Refuse an array of another shape, or a sequence of another length, before a conversion."""

    if hasattr(value, "shape"):
        known, needed = tuple(value.shape), shape
    elif isinstance(value, Sequence):
        known, needed = (len(value),), shape[:1]
    else:
        return
    if known != needed and not (known == (0,) and shape[0] == 0):
        raise ValueError(f"{name} must have shape {shape}, got {known}")


def _horner_f64(v: np.ndarray, coeffs: tuple[float, ...]) -> np.ndarray:
    """Evaluate a float64 power series via Horner's method."""

    acc = np.full(v.shape, coeffs[-1], dtype=np.float64)
    for coeff in reversed(coeffs[:-1]):
        acc = acc * v + coeff
    return acc


def _validate_dipole_backend(backend: object) -> DipoleBackend:
    if not isinstance(backend, str) or backend not in ("cpu", "mlx_fp32"):
        msg = f"backend must be 'cpu' or 'mlx_fp32', got {backend!r}"
        raise ValueError(msg)
    return backend


def thole_damping_factors(
    r_bohr: np.ndarray | float,
    alpha_m: np.ndarray | float,
    alpha_n: np.ndarray | float,
    thole_damping: float = 0.39,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute derivative-consistent AMOEBA exponential Thole damping factors.

    Evaluates ``u = r / (alpha_m * alpha_n)^(1/6)`` and ``v = a * u^3``, then
    returns the electric-field screening factor ``f_e(v) = 1 - exp(-v)`` and
    the dipole-dipole screening factor ``f_t(v) = 1 - (1 + v) * exp(-v)``.
    These satisfy the exact derivative consistency relation
    ``d/dr_beta (-f_e(v) * r_alpha / r^3) = 3 f_t(v) r_alpha r_beta / r^5 -
    f_e(v) delta_{alpha,beta} / r^3`` so the dipole-dipole interaction tensor
    is strictly symmetric and conservative.

    Args:
        r_bohr: Pair separation distance(s) in Bohr (nonnegative float or
            array).
        alpha_m: Positive isotropic polarizability(ies) of site ``m`` in
            Bohr^3.
        alpha_n: Positive isotropic polarizability(ies) of site ``n`` in
            Bohr^3.
        thole_damping: Strictly positive exponential Thole damping parameter
            ``a``. Defaults to ``0.39``.

    Returns:
        Tuple ``(f_e, f_t)`` of float64 arrays broadcast to the common input
        shape.

    Raises:
        ValueError: If ``thole_damping`` is nonpositive, ``r_bohr`` is
            negative, polarizabilities are nonpositive, or inputs are
            non-finite.
    """

    a_val = _require_pos_float(thole_damping, "thole_damping")
    r_arr = _as_real_f64_copy(r_bohr, "r_bohr")
    am_arr = _as_real_f64_copy(alpha_m, "alpha_m")
    an_arr = _as_real_f64_copy(alpha_n, "alpha_n")
    if not np.all(np.isfinite(r_arr)) or bool(np.any(r_arr < 0.0)):
        msg = "r_bohr must contain finite nonnegative values"
        raise ValueError(msg)
    if not np.all(np.isfinite(am_arr)) or bool(np.any(am_arr <= 0.0)):
        msg = "alpha_m must contain finite strictly positive values"
        raise ValueError(msg)
    if not np.all(np.isfinite(an_arr)) or bool(np.any(an_arr <= 0.0)):
        msg = "alpha_n must contain finite strictly positive values"
        raise ValueError(msg)

    with np.errstate(**_IGNORE_FP):
        r_b, am_b, an_b = np.broadcast_arrays(r_arr, am_arr, an_arr)
        v = a_val * (r_b * r_b * r_b) / np.sqrt(am_b * an_b)
        v_exp = np.minimum(v, _MAX_EXP_ARG_F64)
        f_e = -np.expm1(-v_exp)
        small = v < _SMALL_V_TAYLOR_CUTOFF_F64
        v_s = np.where(small, v, 0.0)
        f_t_small = (v_s * v_s) * _horner_f64(v_s, _THOLE_FT_OVER_V2_COEFFS_F64)
        f_t_reg = f_e - np.where(v > _MAX_EXP_ARG_F64, 0.0, v_exp * np.exp(-v_exp))
        f_t = np.where(small, f_t_small, f_t_reg)
    return (
        np.asarray(f_e, dtype=np.float64),
        np.asarray(f_t, dtype=np.float64),
    )


@dataclass(frozen=True)
class PolarizableSiteField:
    """Immutable classical permanent-charge and Thole-polarizable site field.

    All numerical arrays are defensively copied, C-contiguous, and marked
    read-only. Sites with zero polarizability carry permanent electrostatic
    charges without induced dipole moments.

    Attributes:
        positions_bohr: Read-only float64 coordinates of shape ``(n_sites, 3)``
            in Bohr.
        charges: Read-only float64 permanent point charges of shape
            ``(n_sites,)`` in elementary charge units ``e``.
        polarizabilities_bohr3: Read-only nonnegative float64 isotropic
            polarizabilities of shape ``(n_sites,)`` in Bohr^3.
        thole_damping: Strictly positive exponential Thole screening parameter
            ``a``. Defaults to ``0.39``.
        exclusion_groups: Optional read-only int64 array of shape
            ``(n_sites,)`` assigning covalently bonded intra-group labels.
            Permanent MM-to-MM fields exclude pairs sharing the same group
            label while retaining all inter-group permanent fields.
        include_nuc_mm: Whether the nuclear-MM permanent Coulomb interaction is
            included in polarizable QM/MM energies. Defaults to ``True``.
    """

    positions_bohr: np.ndarray
    charges: np.ndarray
    polarizabilities_bohr3: np.ndarray
    thole_damping: float = 0.39
    exclusion_groups: np.ndarray | None = None
    include_nuc_mm: bool = True

    def __post_init__(self) -> None:
        inc = _require_bool(self.include_nuc_mm, "include_nuc_mm")
        a_val = _require_pos_float(self.thole_damping, "thole_damping")

        pos = _as_real_f64_copy(self.positions_bohr, "positions_bohr")
        if pos.ndim != 2 or pos.shape[1] != 3:
            msg = f"positions_bohr must have shape (n_sites, 3), got {pos.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(pos)):
            msg = "positions_bohr must contain only finite values"
            raise ValueError(msg)
        n_sites = int(pos.shape[0])

        q_arr = _as_real_f64_copy(self.charges, "charges")
        if q_arr.ndim != 1 or q_arr.shape[0] != n_sites:
            msg = f"charges must have shape ({n_sites},), got {q_arr.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(q_arr)):
            msg = "charges must contain only finite values"
            raise ValueError(msg)

        alpha = _as_real_f64_copy(self.polarizabilities_bohr3, "polarizabilities_bohr3")
        if alpha.ndim != 1 or alpha.shape[0] != n_sites:
            msg = (
                f"polarizabilities_bohr3 must have shape ({n_sites},), "
                f"got {alpha.shape}"
            )
            raise ValueError(msg)
        if not np.all(np.isfinite(alpha)) or bool(np.any(alpha < 0.0)):
            msg = "polarizabilities_bohr3 must contain only finite nonnegative values"
            raise ValueError(msg)

        excl_arr: np.ndarray | None = None
        if self.exclusion_groups is not None:
            raw_excl = np.asarray(self.exclusion_groups)
            if raw_excl.dtype == np.bool_ or not np.issubdtype(raw_excl.dtype, np.integer):
                msg = (
                    "exclusion_groups must contain integer labels, "
                    f"got dtype {raw_excl.dtype}"
                )
                raise ValueError(msg)
            excl_arr = np.array(raw_excl, dtype=np.int64, copy=True, order="C")
            if excl_arr.ndim != 1 or excl_arr.shape[0] != n_sites:
                msg = (
                    f"exclusion_groups must have shape ({n_sites},), "
                    f"got {excl_arr.shape}"
                )
                raise ValueError(msg)
            excl_arr.setflags(write=False)

        pos.setflags(write=False)
        q_arr.setflags(write=False)
        alpha.setflags(write=False)
        object.__setattr__(self, "positions_bohr", pos)
        object.__setattr__(self, "charges", q_arr)
        object.__setattr__(self, "polarizabilities_bohr3", alpha)
        object.__setattr__(self, "thole_damping", a_val)
        object.__setattr__(self, "exclusion_groups", excl_arr)
        object.__setattr__(self, "include_nuc_mm", inc)

    @property
    def n_sites(self) -> int:
        """Return the total number of MM sites."""

        return int(self.charges.shape[0])

    @property
    def n_polarizable(self) -> int:
        """Return the number of sites with strictly positive polarizability."""

        return int(np.count_nonzero(self.polarizabilities_bohr3 > 0.0))

    def to_point_charge_field(self) -> PointChargeField:
        """Return a `PointChargeField` view of the permanent MM charges."""

        return PointChargeField(
            coords_bohr=self.positions_bohr,
            charges=self.charges,
            include_nuc_mm=self.include_nuc_mm,
        )

    def __eq__(self, other: object) -> bool:
        """Compare two `PolarizableSiteField` instances by exact value equality."""

        if not isinstance(other, PolarizableSiteField):
            return NotImplemented
        excl_eq = (
            self.exclusion_groups is None and other.exclusion_groups is None
        ) or (
            self.exclusion_groups is not None
            and other.exclusion_groups is not None
            and np.array_equal(self.exclusion_groups, other.exclusion_groups)
        )
        return (
            self.thole_damping == other.thole_damping
            and self.include_nuc_mm == other.include_nuc_mm
            and excl_eq
            and np.array_equal(self.positions_bohr, other.positions_bohr)
            and np.array_equal(self.charges, other.charges)
            and np.array_equal(self.polarizabilities_bohr3, other.polarizabilities_bohr3)
        )

    @classmethod
    def from_positions(
        cls,
        positions: Sequence[Sequence[float]] | np.ndarray,
        charges: Sequence[float] | np.ndarray,
        polarizabilities_bohr3: Sequence[float] | np.ndarray,
        *,
        unit: str = "bohr",
        thole_damping: float = 0.39,
        exclusion_groups: Sequence[int] | np.ndarray | None = None,
        include_nuc_mm: bool = True,
    ) -> PolarizableSiteField:
        """Construct a `PolarizableSiteField` from coordinates in Bohr or Angstrom.

        Args:
            positions: Array-like coordinates of shape ``(n_sites, 3)`` (or an
                empty sequence when ``charges`` and ``polarizabilities_bohr3``
                are empty).
            charges: Array-like permanent point charges of shape ``(n_sites,)``
                in elementary charge units ``e``.
            polarizabilities_bohr3: Array-like nonnegative isotropic
                polarizabilities of shape ``(n_sites,)`` in Bohr^3.
            unit: Coordinate length unit, ``"bohr"`` or ``"angstrom"``.
                Defaults to ``"bohr"``.
            thole_damping: Positive exponential Thole damping parameter.
                Defaults to ``0.39``.
            exclusion_groups: Optional 1D integer group labels of shape
                ``(n_sites,)``.
            include_nuc_mm: Whether to include nuclear-MM Coulomb interactions.
                Defaults to ``True``.

        Returns:
            Validated immutable `PolarizableSiteField` in Bohr.

        Raises:
            ValueError: If ``unit`` or any field array is invalid.
        """

        if not isinstance(unit, str):
            msg = f"unit must be 'bohr' or 'angstrom', got {unit!r}"
            raise ValueError(msg)
        unit_key = unit.strip().lower()
        if unit_key not in {"bohr", "angstrom"}:
            msg = f"unit must be 'bohr' or 'angstrom', got {unit!r}"
            raise ValueError(msg)

        raw_pos = _validate_real_numeric_positions(positions, "positions")
        raw_q = _validate_real_numeric_positions(charges, "charges")
        raw_alpha = _validate_real_numeric_positions(
            polarizabilities_bohr3, "polarizabilities_bohr3"
        )
        pos_arr = np.asarray(raw_pos, dtype=np.float64)
        q_arr = np.asarray(raw_q, dtype=np.float64)
        alpha_arr = np.asarray(raw_alpha, dtype=np.float64)
        if pos_arr.ndim == 1 and pos_arr.size == 0 and q_arr.size == 0 and alpha_arr.size == 0:
            pos_arr = np.empty((0, 3), dtype=np.float64)
        if unit_key == "angstrom":
            with np.errstate(over="ignore"):
                pos_arr = pos_arr / BOHR_TO_ANGSTROM
        return cls(
            positions_bohr=pos_arr,
            charges=q_arr,
            polarizabilities_bohr3=alpha_arr,
            thole_damping=thole_damping,
            exclusion_groups=None if exclusion_groups is None else np.asarray(exclusion_groups),
            include_nuc_mm=include_nuc_mm,
        )

    @classmethod
    def from_angstrom(
        cls,
        positions_angstrom: Sequence[Sequence[float]] | np.ndarray,
        charges: Sequence[float] | np.ndarray,
        polarizabilities_bohr3: Sequence[float] | np.ndarray,
        *,
        thole_damping: float = 0.39,
        exclusion_groups: Sequence[int] | np.ndarray | None = None,
        include_nuc_mm: bool = True,
    ) -> PolarizableSiteField:
        """Construct a `PolarizableSiteField` from Angstrom coordinates.

        Args:
            positions_angstrom: Array-like coordinates of shape
                ``(n_sites, 3)`` in Angstrom.
            charges: Array-like permanent point charges of shape ``(n_sites,)``
                in elementary charge units ``e``.
            polarizabilities_bohr3: Array-like nonnegative isotropic
                polarizabilities of shape ``(n_sites,)`` in Bohr^3.
            thole_damping: Positive exponential Thole damping parameter.
                Defaults to ``0.39``.
            exclusion_groups: Optional 1D integer group labels of shape
                ``(n_sites,)``.
            include_nuc_mm: Whether to include nuclear-MM Coulomb interactions.
                Defaults to ``True``.

        Returns:
            Validated immutable `PolarizableSiteField` in Bohr.

        Raises:
            ValueError: If coordinates, charges, polarizabilities, or flags are
                invalid.
        """

        return cls.from_positions(
            positions_angstrom,
            charges,
            polarizabilities_bohr3,
            unit="angstrom",
            thole_damping=thole_damping,
            exclusion_groups=exclusion_groups,
            include_nuc_mm=include_nuc_mm,
        )


def _site_model_fingerprint(field: PolarizableSiteField) -> str:
    """Return a SHA-256 digest of every value of a site model, and of no field integral."""

    hasher = hashlib.sha256(_SITE_MODEL_DOMAIN)
    _update_f64_array(hasher, field.positions_bohr, "positions_bohr")
    _update_f64_array(hasher, field.charges, "charges")
    _update_f64_array(hasher, field.polarizabilities_bohr3, "polarizabilities_bohr3")
    _update_f64_array(hasher, np.array([field.thole_damping]), "thole_damping")
    _update_bool(hasher, field.include_nuc_mm)
    _update_bool(hasher, field.exclusion_groups is not None)
    if field.exclusion_groups is not None:
        hasher.update(field.exclusion_groups.astype("<i8").tobytes())
    return hasher.hexdigest()


def _solves_directly(n_pol: int, backend: DipoleBackend) -> bool:
    """Return whether the response matrix is factored instead of applied in tiles."""

    return backend == "cpu" and n_pol <= _DIRECT_SOLVE_MAX_SITES


def _pair_tile_bytes(n_sites: int) -> int:
    """Return the size of one tile, whose arrays hold at most 256 bytes for each pair of sites."""

    return 256 * min(n_sites, int(math.sqrt(_MATVEC_SCRATCH_CAP_BYTES / 256.0))) ** 2


def _dipole_response_bytes(n_sites: int, n_pol: int, backend: DipoleBackend) -> int:
    """Forecast one dipole solve, from the conversion of its field to the returned dipoles.

    The direct route holds the 3 x 3 blocks, the matrix and its factor together,
    at most 512 bytes for each pair of polarizable sites. The iterative routes hold
    one tile and the vectors of the stability check, which count even if the row
    sums already prove stability. The vectors of all other steps stay below 512
    bytes for each site, and the cast buffers of NumPy below 128 KiB. Metal adds its
    buffer cache.

    Existing inputs, Python objects and the internal buffers of BLAS, LAPACK and
    the Metal driver are not included.
    """

    vectors = 512 * n_sites + (128 << 10)
    if _solves_directly(n_pol, backend):
        return vectors + 512 * n_pol**2
    stability = 24 * n_pol * min(3 * n_pol, _LANCZOS_MAX_STEPS)
    cache = _POL_METAL_CACHE_LIMIT_BYTES if backend == "mlx_fp32" and n_pol else 0
    return vectors + stability + _pair_tile_bytes(n_pol) + cache


def _coupled_response_bytes(n_sites: int, n_pol: int, n_ao: int, backend: DipoleBackend) -> int:
    """Forecast what a coupled SCF holds in addition to an ordinary one.

    The field integrals and the site vectors live through the SCF. The setup of the
    fields ends before the dipole solver starts.
    """

    reaction_field = 40 * n_ao**2
    if n_sites == 0:
        return reaction_field
    setup = max(_FIELD_INT_SCRATCH_CAP_BYTES, _pair_tile_bytes(n_sites))
    held = 24 * n_sites * (n_ao**2 + 12)
    return reaction_field + held + max(setup, _dipole_response_bytes(n_sites, n_pol, backend))


def _orbital_response_factor(
    field: PolarizableSiteField, field_integrals: np.ndarray, c_occ: np.ndarray, c_virt: np.ndarray
) -> np.ndarray:
    """Return ``W = L^-1 G`` with ``A = L L^T`` and ``G[site axis, ia] = <i|F_site axis|a>``.

    ``W^T W`` is then ``G^T A^-1 G``. Only polarizable sites have rows. The caller
    already requested the memory and checked that the direct solver covers them.
    """

    sites = np.flatnonzero(field.polarizabilities_bohr3 > 0.0)
    n_ao, n_virt = c_virt.shape
    # LAPACK solves a column-major array in place, so G and W share their memory.
    factor = np.empty((3 * sites.size, c_occ.shape[1] * n_virt), dtype=np.float64, order="F")
    for row, site in enumerate(sites):
        half = (field_integrals[site].reshape(3 * n_ao, n_ao) @ c_virt).reshape(3, n_ao, n_virt)
        factor[3 * row : 3 * row + 3] = np.matmul(c_occ.T, half).reshape(3, -1)
    solver = _PolarizableDipoleSolver(
        field.positions_bohr[sites],
        field.polarizabilities_bohr3[sites],
        field.thole_damping,
        backend="cpu",
    )
    try:
        assert solver._cho is not None
        return scipy.linalg.solve_triangular(
            solver._cho[0], factor, lower=True, overwrite_b=True, check_finite=False
        )
    finally:
        solver.close()


def _check_field_integral_budget(n_sites: int, n_ao: int, max_bytes: int) -> None:
    """Admit the full site-resolved tensor before building RI factors or allocating it."""

    limit = _require_pos_int(max_bytes, "max_field_integral_bytes")
    required = n_sites * 3 * n_ao**2 * np.dtype(np.float64).itemsize
    if required > limit:
        raise MemoryError(
            f"Electric field integrals for {n_sites} sites and {n_ao} AOs require "
            f"{required} bytes, exceeding max_field_integral_bytes={limit}"
        )


def compute_electric_field_integrals(
    basis: BasisSet,
    site_positions_bohr: np.ndarray,
    *,
    max_field_integral_bytes: int = _DEFAULT_FIELD_INTEGRAL_BYTES,
) -> np.ndarray:
    """Compute exact float64 1-electron GTO electric-field operator matrices.

    Evaluates ``F[m, alpha, mu, nu] = <chi_mu | (r_alpha - R_{m, alpha}) /
    |r - R_m|^3 | chi_nu>`` for every MM site ``m`` and Cartesian component
    ``alpha in (0, 1, 2)`` using the exact McMurchie-Davidson Coulomb auxiliary
    recurrence ``R^0_{tuv}`` up to degree ``l_a + l_b + 1``. Satisfies
    ``F[m, alpha] == -d/dR_{m, alpha} V_mm(q_m=+1)`` for both spherical and
    Cartesian orbital bases.

    Args:
        basis: Validated orbital `BasisSet` instance.
        site_positions_bohr: Float64 site coordinates of shape ``(n_sites, 3)``
            in Bohr.
        max_field_integral_bytes: Positive byte limit for the returned tensor,
            excluding scratch space. Defaults to 512 MiB.

    Returns:
        Contiguous float64 array of shape ``(n_sites, 3, n_ao, n_ao)`` whose
        trailing ``(n_ao, n_ao)`` matrices are symmetric.

    Raises:
        ValueError: If ``basis`` is not a `BasisSet`, ``site_positions_bohr``
            has an invalid shape or non-finite values, the limit is invalid,
            or integral evaluation produces non-finite values.
        MemoryError: If the dense tensor exceeds ``max_field_integral_bytes``.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    coords = _validate_real_numeric_positions(site_positions_bohr, "site_positions_bohr")
    if coords.ndim == 1 and coords.size == 0:
        coords = np.empty((0, 3), dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        msg = f"site_positions_bohr must have shape (n_sites, 3), got {coords.shape}"
        raise ValueError(msg)
    n_sites = int(coords.shape[0])
    n_ao = basis.n_ao
    _check_field_integral_budget(n_sites, n_ao, max_field_integral_bytes)
    if n_sites:
        _admission.admit(additional_bytes=24 * n_sites * n_ao**2 + _FIELD_INT_SCRATCH_CAP_BYTES)
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    if not np.all(np.isfinite(coords)):
        msg = "site_positions_bohr must contain only finite values"
        raise ValueError(msg)

    out = np.zeros((n_sites, 3, n_ao, n_ao), dtype=np.float64)
    if n_sites == 0:
        return out

    subs = _expand_basis(basis)
    buckets = _group_shell_pairs_by_l(subs)

    for (l_a, l_b), pairs in buckets.items():
        l_ab = l_a + l_b
        n_tuv = _tuv_count(l_ab)
        n_tuv1 = _tuv_count(l_ab + 1)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        n_ab = n_fa * n_fb
        shift_table = _tuv_add_table(l_ab, 1, ket_exact_deg=True)

        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        site_hint = min(n_sites, 32)
        bytes_per_pp = max(
            1,
            24 * n_tuv1 * site_hint + 16 * n_ca * n_cb * n_tuv + 16 * n_ab * site_hint,
        )
        max_pp = max(1, _FIELD_INT_SCRATCH_CAP_BYTES // bytes_per_pp)

        sp_idx = 0
        while sp_idx < len(pairs):
            chunk_pairs: list[tuple[int, int]] = []
            pp_est = 0
            while sp_idx < len(pairs):
                ia_sh, ib_sh = pairs[sp_idx]
                n_pp = subs[ia_sh].exponents.size * subs[ib_sh].exponents.size
                if chunk_pairs and pp_est + n_pp > max_pp:
                    break
                chunk_pairs.append((ia_sh, ib_sh))
                pp_est += n_pp
                sp_idx += 1

            kept, starts, p, p_pos, pa, pb, k_ab, c_ab = _collect_ao_pair_batch(
                subs,
                chunk_pairs,
                l_a,
                l_b,
                screen_tol=0.0,
            )
            if not kept:
                continue
            n_p = int(p.shape[0])
            n_sp = len(kept)
            e_3d = _build_pair_e3d(
                l_a,
                l_b,
                p,
                pa,
                pb,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )
            with np.errstate(**_IGNORE_FP):
                neg_pref = -((2.0 * math.pi / p) * k_ab * c_ab)

            bytes_per_site = max(1, 24 * n_tuv1 * n_p + 16 * n_p * n_ab)
            site_chunk = max(1, _FIELD_INT_SCRATCH_CAP_BYTES // bytes_per_site)
            for m0 in range(0, n_sites, site_chunk):
                m1 = min(n_sites, m0 + site_chunk)
                bm = m1 - m0
                disp = (p_pos[:, None, :] - coords[None, m0:m1, :]).reshape(n_p * bm, 3)
                rho = np.repeat(p, bm)
                r_blk = _coulomb_r_tensor(l_ab + 1, rho, disp).reshape(n_tuv1, n_p, bm)

                with np.errstate(**_IGNORE_FP):
                    for axis in range(3):
                        # d/dR_{m,alpha} <mu | 1/|r - R_m| | nu> = -sum E_{tuv} R^0_{tuv+e_alpha}
                        # equals <mu | (r_alpha - R_{m,alpha}) / |r - R_m|^3 | nu>.
                        r_ax = r_blk[shift_table[:, axis]] * neg_pref[None, :, None]
                        f_prim = np.einsum("pft,tps->psf", e_3d, r_ax)
                        f_shell = np.add.reduceat(f_prim, starts, axis=0).reshape(
                            n_sp, bm, n_fa, n_fb
                        )
                        for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                            sa, sb = subs[ia_sh], subs[ib_sh]
                            blk = f_shell[k_sp]
                            out[m0:m1, axis, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = (
                                blk
                            )
                            if ia_sh != ib_sh:
                                out[
                                    m0:m1,
                                    axis,
                                    sb.ao_start : sb.ao_stop,
                                    sa.ao_start : sa.ao_stop,
                                ] = blk.transpose(0, 2, 1)

    tmp = np.empty((n_ao, n_ao), dtype=np.float64)
    for m in range(n_sites):
        for axis in range(3):
            blk = out[m, axis]
            blk *= 0.5
            np.add(blk, blk.T, out=tmp)
            blk[...] = tmp
    _check_finite_array(out.reshape(-1, n_ao, n_ao), "electric_field_integrals")
    return out


def compute_permanent_mm_field(field: PolarizableSiteField) -> np.ndarray:
    """Compute permanent MM-to-MM electric fields at all sites in atomic units.

    Evaluates ``E_perm[m] = sum_{n != m, not excluded} q_n f_e(m, n)
    (R_m - R_n) / |R_m - R_n|^3`` using tiled pairs capped under 64 MiB.
    Pairs with both polarizabilities positive use AMOEBA exponential Thole
    field damping ``f_e = 1 - exp(-a u^3)``, while pairs involving a
    zero-polarizability site use undamped Coulomb screening ``f_e = 1``.

    Args:
        field: Validated `PolarizableSiteField` in Bohr.

    Returns:
        Contiguous float64 array of shape ``(field.n_sites, 3)`` in atomic
        units (Hartree / (e * bohr)).

    Raises:
        ValueError: If ``field`` is not a `PolarizableSiteField`, any
            interacting distinct MM sites coincide, or computed fields are
            non-finite.
        MemoryError: If the shared memory budget has no room for one tile and
            the fields. The check precedes the first tile.
    """

    if not isinstance(field, PolarizableSiteField):
        msg = f"field must be a PolarizableSiteField, got {type(field).__name__}"
        raise ValueError(msg)
    if field.n_sites > 1:
        _admission.admit(additional_bytes=32 * field.n_sites + _pair_tile_bytes(field.n_sites))
    return _permanent_mm_field(field)


def _permanent_mm_field(field: PolarizableSiteField) -> np.ndarray:
    """Sum the permanent fields within memory that the caller already requested."""

    n_sites = field.n_sites
    out = np.zeros((n_sites, 3), dtype=np.float64)
    if n_sites <= 1:
        return out

    pos = field.positions_bohr
    charges = field.charges
    alpha = field.polarizabilities_bohr3
    sqrt_alpha = np.sqrt(alpha)
    thole_a = field.thole_damping
    excl = field.exclusion_groups

    tile = max(1, min(n_sites, int(math.sqrt(_MATVEC_SCRATCH_CAP_BYTES / 256.0))))
    with np.errstate(**_IGNORE_FP):
        for i0 in range(0, n_sites, tile):
            i1 = min(n_sites, i0 + tile)
            pos_i = pos[i0:i1]
            sa_i = sqrt_alpha[i0:i1]
            excl_i = None if excl is None else excl[i0:i1]

            for j0 in range(0, n_sites, tile):
                j1 = min(n_sites, j0 + tile)
                pos_j = pos[j0:j1]
                q_j = charges[j0:j1]
                sa_j = sqrt_alpha[j0:j1]
                disp = pos_i[:, None, :] - pos_j[None, :, :]
                r2 = np.sum(disp * disp, axis=2)

                skip = np.zeros((i1 - i0, j1 - j0), dtype=bool)
                if i0 == j0:
                    np.fill_diagonal(skip, True)
                if excl_i is not None and excl is not None:
                    skip |= excl_i[:, None] == excl[None, j0:j1]

                if bool(np.any((r2 == 0.0) & (~skip))):
                    msg = "coincident non-excluded MM sites are not allowed"
                    raise ValueError(msg)

                r2_safe = np.where(skip, 1.0, r2)
                r = np.sqrt(r2_safe)
                r3 = r2_safe * r

                sa_prod = sa_i[:, None] * sa_j[None, :]
                both_pol = (sa_prod > 0.0) & (~skip)
                sa_safe = np.where(both_pol, sa_prod, 1.0)
                c_mn = np.where(both_pol, thole_a / sa_safe, 0.0)
                v = c_mn * r3
                small_pol = both_pol & (v < _SMALL_V_TAYLOR_CUTOFF_F64)
                v_s = np.where(small_pol, v, 0.0)
                fe_over_v_s = _horner_f64(v_s, _THOLE_FE_OVER_V_COEFFS_F64)
                r3_reg = np.where(skip | small_pol, 1.0, r3)
                inv_r3_reg = np.where(skip | small_pol, 0.0, 1.0 / r3_reg)
                v_exp = np.minimum(v, _MAX_EXP_ARG_F64)
                f_e_reg = np.where(both_pol, -np.expm1(-v_exp), 1.0)
                fe_over_r3 = np.where(small_pol, c_mn * fe_over_v_s, f_e_reg * inv_r3_reg)

                weight = fe_over_r3 * q_j[None, :]
                out[i0:i1] += np.einsum("ij,ijk->ik", weight, disp)

    if not np.all(np.isfinite(out)):
        msg = "permanent MM electric field contains non-finite values"
        raise ValueError(msg)
    return np.ascontiguousarray(out, dtype=np.float64)


def _thole_reduced_kernels_f64(
    r2_safe: np.ndarray,
    r: np.ndarray,
    inv_sqrt_a_prod: np.ndarray,
    thole_a: float,
    skip_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute overflow-free ``(f_e / r^3, 3 * f_t / r^5)`` in float64."""

    c_mn = thole_a * inv_sqrt_a_prod
    r3 = r2_safe * r
    v = c_mn * r3
    small = v < _SMALL_V_TAYLOR_CUTOFF_F64
    v_s = np.where(small, v, 0.0)
    fe_over_v_s = _horner_f64(v_s, _THOLE_FE_OVER_V_COEFFS_F64)
    ft_over_v2_s = _horner_f64(v_s, _THOLE_FT_OVER_V2_COEFFS_F64)
    fe_over_r3_small = c_mn * fe_over_v_s
    ft3_over_r5_small = (3.0 * c_mn) * (c_mn * r) * ft_over_v2_s

    skip_reg = small if skip_mask is None else (small | skip_mask)
    r2_reg = np.where(skip_reg, 1.0, r2_safe)
    r_reg = np.where(skip_reg, 1.0, r)
    inv_r3_reg = 1.0 / (r2_reg * r_reg)
    inv_r5_reg = inv_r3_reg / r2_reg
    v_reg = np.where(skip_reg, 1.0, np.minimum(v, _MAX_EXP_ARG_F64))
    fe_reg = -np.expm1(-v_reg)
    ft_reg = fe_reg - np.where(v > _MAX_EXP_ARG_F64, 0.0, v_reg * np.exp(-v_reg))

    fe_over_r3 = np.where(small, fe_over_r3_small, fe_reg * inv_r3_reg)
    ft3_over_r5 = np.where(small, ft3_over_r5_small, (3.0 * ft_reg) * inv_r5_reg)
    if skip_mask is not None:
        fe_over_r3 = np.where(skip_mask, 0.0, fe_over_r3)
        ft3_over_r5 = np.where(skip_mask, 0.0, ft3_over_r5)
    return fe_over_r3, ft3_over_r5


def _thole_reduced_kernels_mlx_fp32(
    r2_safe: mx.array,
    r: mx.array,
    inv_sqrt_a_prod: mx.array,
    thole_a_f32: float,
    skip_mask: mx.array | None,
) -> tuple[mx.array, mx.array]:
    """Compute overflow-free ``(f_e / r^3, 3 * f_t / r^5)`` in MLX float32."""

    zero_f32 = mx.array(0.0, dtype=mx.float32)
    one_f32 = mx.array(1.0, dtype=mx.float32)
    max_exp_f32 = mx.array(_MAX_EXP_ARG_F32, dtype=mx.float32)

    c_mn = thole_a_f32 * inv_sqrt_a_prod
    r3 = r2_safe * r
    v = c_mn * r3
    small = v < _SMALL_V_TAYLOR_CUTOFF_F32
    v_s = mx.where(small, v, zero_f32)
    # Five-term Horner expansions hold relative accuracy near v = 0.25 without
    # catastrophic cancellation or division by r^3 and r^5.
    fe_over_v_s = 1.0 - v_s * (
        0.5 - v_s * ((1.0 / 6.0) - v_s * ((1.0 / 24.0) - v_s * (1.0 / 120.0)))
    )
    ft_over_v2_s = 0.5 - v_s * (
        (1.0 / 3.0) - v_s * (0.125 - v_s * ((1.0 / 30.0) - v_s * (1.0 / 144.0)))
    )
    fe_over_r3_small = c_mn * fe_over_v_s
    ft3_over_r5_small = (3.0 * c_mn) * (c_mn * r) * ft_over_v2_s

    skip_reg = small if skip_mask is None else (small | skip_mask)
    r2_reg = mx.where(skip_reg, one_f32, r2_safe)
    r_reg = mx.where(skip_reg, one_f32, r)
    inv_r3_reg = 1.0 / (r2_reg * r_reg)
    inv_r5_reg = inv_r3_reg / r2_reg
    v_reg = mx.where(skip_reg, one_f32, mx.minimum(v, max_exp_f32))
    exp_mv = mx.exp(-v_reg)
    fe_over_r3_reg = (1.0 - exp_mv) * inv_r3_reg
    ft3_over_r5_reg = (3.0 * (1.0 - (1.0 + v_reg) * exp_mv)) * inv_r5_reg

    fe_over_r3 = mx.where(small, fe_over_r3_small, fe_over_r3_reg)
    ft3_over_r5 = mx.where(small, ft3_over_r5_small, ft3_over_r5_reg)
    if skip_mask is not None:
        fe_over_r3 = mx.where(skip_mask, zero_f32, fe_over_r3)
        ft3_over_r5 = mx.where(skip_mask, zero_f32, ft3_over_r5)
    return fe_over_r3, ft3_over_r5


def _build_dipole_response_matrix(
    pos_pol: np.ndarray,
    alpha_pol: np.ndarray,
    thole_a: float,
) -> np.ndarray:
    """Assemble the exact symmetric ``(3*n_pol, 3*n_pol)`` response matrix ``alpha^{-1} - T_dd``."""

    n_pol = int(pos_pol.shape[0])
    disp = pos_pol[:, None, :] - pos_pol[None, :, :]
    r2 = np.sum(disp * disp, axis=2)
    self_mask = np.eye(n_pol, dtype=bool)
    if bool(np.any((r2 == 0.0) & (~self_mask))):
        msg = "coincident polarizable sites are not allowed"
        raise ValueError(msg)

    with np.errstate(**_IGNORE_FP):
        r2_safe = np.where(self_mask, 1.0, r2)
        r = np.sqrt(r2_safe)
        inv_sqrt_a = 1.0 / np.sqrt(alpha_pol)
        inv_sa_prod = inv_sqrt_a[:, None] * inv_sqrt_a[None, :]
        fe_over_r3, ft3_over_r5 = _thole_reduced_kernels_f64(
            r2_safe,
            r,
            inv_sa_prod,
            thole_a,
            self_mask,
        )

        # T_{mn, ab} = 3 f_t r_a r_b / r^5 - f_e delta_{ab} / r^3
        # Response matrix A = alpha^{-1} I - T_dd.
        t_blocks = ft3_over_r5[:, :, None, None] * (
            disp[:, :, :, None] * disp[:, :, None, :]
        )
        eye3 = np.eye(3, dtype=np.float64)
        t_blocks -= fe_over_r3[:, :, None, None] * eye3[None, None, :, :]

        a_blocks = -t_blocks
        idx = np.arange(n_pol)
        a_blocks[idx, idx] = (1.0 / alpha_pol)[:, None, None] * eye3[None, :, :]
        a_mat = a_blocks.transpose(0, 2, 1, 3).reshape(3 * n_pol, 3 * n_pol)

    a_sym = np.ascontiguousarray(0.5 * a_mat + 0.5 * a_mat.T, dtype=np.float64)
    if not np.all(np.isfinite(a_sym)):
        msg = "dipole response matrix contains non-finite values"
        raise ValueError(msg)
    return a_sym


def _tiled_dipole_matvec_cpu(
    pos_pol: np.ndarray,
    sqrt_alpha: np.ndarray,
    thole_a: float,
    vec: np.ndarray,
) -> np.ndarray:
    """Compute ``T_dd @ vec`` in float64 using memory-bounded tiles (<= 64 MiB)."""

    n_pol = int(pos_pol.shape[0])
    out = np.zeros((n_pol, 3), dtype=np.float64)
    inv_sqrt_alpha = 1.0 / sqrt_alpha
    tile = max(1, min(n_pol, int(math.sqrt(_MATVEC_SCRATCH_CAP_BYTES / 256.0))))

    with np.errstate(**_IGNORE_FP):
        for i0 in range(0, n_pol, tile):
            i1 = min(n_pol, i0 + tile)
            pos_i = pos_pol[i0:i1]
            isa_i = inv_sqrt_alpha[i0:i1]
            for j0 in range(0, n_pol, tile):
                j1 = min(n_pol, j0 + tile)
                pos_j = pos_pol[j0:j1]
                isa_j = inv_sqrt_alpha[j0:j1]
                vec_j = vec[j0:j1]

                disp = pos_i[:, None, :] - pos_j[None, :, :]
                r2 = np.sum(disp * disp, axis=2)
                self_mask = np.eye(i1 - i0, dtype=bool) if i0 == j0 else None
                if self_mask is not None:
                    if bool(np.any((r2 == 0.0) & (~self_mask))):
                        msg = "coincident polarizable sites are not allowed"
                        raise ValueError(msg)
                    r2_safe = np.where(self_mask, 1.0, r2)
                else:
                    if bool(np.any(r2 == 0.0)):
                        msg = "coincident polarizable sites are not allowed"
                        raise ValueError(msg)
                    r2_safe = r2

                r = np.sqrt(r2_safe)
                inv_sa_prod = isa_i[:, None] * isa_j[None, :]
                fe_over_r3, ft3_over_r5 = _thole_reduced_kernels_f64(
                    r2_safe,
                    r,
                    inv_sa_prod,
                    thole_a,
                    self_mask,
                )

                dot_rv = np.einsum("ijk,jk->ij", disp, vec_j)
                c1 = ft3_over_r5 * dot_rv
                out[i0:i1] += np.einsum("ij,ijk->ik", c1, disp) - (fe_over_r3 @ vec_j)

    return out


def _tiled_dipole_matvec_mlx_fp32(
    pos_gpu: mx.array,
    inv_sqrt_alpha_gpu: mx.array,
    thole_a_f32: float,
    vec_f64: np.ndarray,
    *,
    tile: int,
) -> np.ndarray:
    """Compute ``T_dd @ vec`` on Metal GPU in tiled FP32 (<= 64 MiB tile scratch)."""

    n_pol = int(pos_gpu.shape[0])
    vec_gpu = mx.array(np.ascontiguousarray(vec_f64, dtype=np.float32), dtype=mx.float32)
    one_f32 = mx.array(1.0, dtype=mx.float32)
    out_chunks: list[mx.array] = []

    for i0 in range(0, n_pol, tile):
        i1 = min(n_pol, i0 + tile)
        bi = i1 - i0
        pos_i = pos_gpu[i0:i1]
        isa_i = inv_sqrt_alpha_gpu[i0:i1]
        acc_i = mx.zeros((bi, 3), dtype=mx.float32)

        for j0 in range(0, n_pol, tile):
            j1 = min(n_pol, j0 + tile)
            pos_j = pos_gpu[j0:j1]
            isa_j = inv_sqrt_alpha_gpu[j0:j1]
            vec_j = vec_gpu[j0:j1]

            disp = pos_i[:, None, :] - pos_j[None, :, :]
            r2 = mx.sum(disp * disp, axis=2)

            if i0 == j0:
                self_mask: mx.array | None = mx.eye(bi, dtype=mx.bool_)
                r2_safe = mx.where(self_mask, one_f32, r2)
            else:
                self_mask = None
                r2_safe = r2

            r = mx.sqrt(r2_safe)
            inv_sa_prod = isa_i[:, None] * isa_j[None, :]
            fe_over_r3, ft3_over_r5 = _thole_reduced_kernels_mlx_fp32(
                r2_safe,
                r,
                inv_sa_prod,
                thole_a_f32,
                self_mask,
            )

            dot_rv = mx.sum(disp * vec_j[None, :, :], axis=2)
            c1 = ft3_over_r5 * dot_rv
            acc_i = (
                acc_i
                + mx.sum(c1[:, :, None] * disp, axis=1)
                - _gpu_gemm_fp32_nn(fe_over_r3, vec_j)
            )
            # Evaluate per tile so only one tile's scratch is ever in flight.
            mx.eval(acc_i)

        out_chunks.append(acc_i)

    out_gpu = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=0)
    mx.eval(out_gpu)
    return np.ascontiguousarray(np.asarray(out_gpu, dtype=np.float64), dtype=np.float64)


def _scan_dipole_stability_cpu(
    pos_pol: np.ndarray,
    sqrt_alpha: np.ndarray,
    thole_a: float,
) -> tuple[float, np.ndarray]:
    """Compute pairwise spectral norm max and block Gershgorin row sums on CPU."""

    n_pol = int(pos_pol.shape[0])
    g_row = np.zeros((n_pol,), dtype=np.float64)
    if n_pol <= 1:
        return 0.0, g_row

    inv_sqrt_alpha = 1.0 / sqrt_alpha
    tile = max(1, min(n_pol, int(math.sqrt(_MATVEC_SCRATCH_CAP_BYTES / 256.0))))
    max_pair = 0.0

    with np.errstate(**_IGNORE_FP):
        for i0 in range(0, n_pol, tile):
            i1 = min(n_pol, i0 + tile)
            pos_i = pos_pol[i0:i1]
            sa_i = sqrt_alpha[i0:i1]
            isa_i = inv_sqrt_alpha[i0:i1]
            for j0 in range(0, n_pol, tile):
                j1 = min(n_pol, j0 + tile)
                pos_j = pos_pol[j0:j1]
                sa_j = sqrt_alpha[j0:j1]
                isa_j = inv_sqrt_alpha[j0:j1]

                disp = pos_i[:, None, :] - pos_j[None, :, :]
                r2 = np.sum(disp * disp, axis=2)
                self_mask = np.eye(i1 - i0, dtype=bool) if i0 == j0 else None
                if self_mask is not None:
                    if bool(np.any((r2 == 0.0) & (~self_mask))):
                        msg = "coincident polarizable sites are not allowed"
                        raise ValueError(msg)
                    r2_safe = np.where(self_mask, 1.0, r2)
                else:
                    if bool(np.any(r2 == 0.0)):
                        msg = "coincident polarizable sites are not allowed"
                        raise ValueError(msg)
                    r2_safe = r2

                r = np.sqrt(r2_safe)
                inv_sa_prod = isa_i[:, None] * isa_j[None, :]
                fe_over_r3, ft3_over_r5 = _thole_reduced_kernels_f64(
                    r2_safe,
                    r,
                    inv_sa_prod,
                    thole_a,
                    self_mask,
                )
                sa_prod = sa_i[:, None] * sa_j[None, :]
                lam_par = sa_prod * (r2_safe * ft3_over_r5 - fe_over_r3)
                lam_perp = sa_prod * fe_over_r3
                pair_norm = np.maximum(np.abs(lam_par), lam_perp)
                if self_mask is not None:
                    pair_norm = np.where(self_mask, 0.0, pair_norm)
                tile_max = float(np.max(pair_norm))
                if not math.isfinite(tile_max):
                    raise ValueError(_POL_CATASTROPHE_MSG)
                if tile_max > max_pair:
                    max_pair = tile_max
                g_row[i0:i1] += np.sum(pair_norm, axis=1)

    if not math.isfinite(max_pair) or not np.all(np.isfinite(g_row)):
        raise ValueError(_POL_CATASTROPHE_MSG)
    return max_pair, g_row


def _scan_dipole_stability_mlx_fp32(
    pos_gpu: mx.array,
    isa_gpu: mx.array,
    sa_gpu: mx.array,
    thole_a_f32: float,
    *,
    tile: int,
) -> tuple[float, np.ndarray]:
    """Compute coincidence check, pairwise spectral max, and Gershgorin sums on Metal."""

    n_pol = int(pos_gpu.shape[0])
    if n_pol <= 1:
        return 0.0, np.zeros((n_pol,), dtype=np.float64)

    zero_f32 = mx.array(0.0, dtype=mx.float32)
    one_f32 = mx.array(1.0, dtype=mx.float32)
    any_zero = mx.array(False, dtype=mx.bool_)
    max_pair = mx.array(0.0, dtype=mx.float32)
    g_chunks: list[mx.array] = []

    for i0 in range(0, n_pol, tile):
        i1 = min(n_pol, i0 + tile)
        bi = i1 - i0
        pos_i = pos_gpu[i0:i1]
        isa_i = isa_gpu[i0:i1]
        sa_i = sa_gpu[i0:i1]
        g_i = mx.zeros((bi,), dtype=mx.float32)

        for j0 in range(0, n_pol, tile):
            j1 = min(n_pol, j0 + tile)
            pos_j = pos_gpu[j0:j1]
            isa_j = isa_gpu[j0:j1]
            sa_j = sa_gpu[j0:j1]

            disp = pos_i[:, None, :] - pos_j[None, :, :]
            r2 = mx.sum(disp * disp, axis=2)

            if i0 == j0:
                self_mask: mx.array | None = mx.eye(bi, dtype=mx.bool_)
                tile_zero = mx.any((r2 == 0.0) & (~self_mask))
                r2_safe = mx.where(self_mask, one_f32, r2)
            else:
                self_mask = None
                tile_zero = mx.any(r2 == 0.0)
                r2_safe = r2

            any_zero = mx.logical_or(any_zero, tile_zero)
            r = mx.sqrt(r2_safe)
            inv_sa_prod = isa_i[:, None] * isa_j[None, :]
            fe_over_r3, ft3_over_r5 = _thole_reduced_kernels_mlx_fp32(
                r2_safe,
                r,
                inv_sa_prod,
                thole_a_f32,
                self_mask,
            )
            sa_prod = sa_i[:, None] * sa_j[None, :]
            lam_par = sa_prod * (r2_safe * ft3_over_r5 - fe_over_r3)
            lam_perp = sa_prod * fe_over_r3
            pair_norm = mx.maximum(mx.abs(lam_par), lam_perp)
            if self_mask is not None:
                pair_norm = mx.where(self_mask, zero_f32, pair_norm)
            max_pair = mx.maximum(max_pair, mx.max(pair_norm))
            g_i = g_i + mx.sum(pair_norm, axis=1)
            mx.eval(any_zero, max_pair, g_i)

        g_chunks.append(g_i)

    g_gpu = g_chunks[0] if len(g_chunks) == 1 else mx.concatenate(g_chunks, axis=0)
    mx.eval(any_zero, max_pair, g_gpu)
    if bool(any_zero.item()):
        msg = "coincident polarizable sites are not allowed"
        raise ValueError(msg)
    max_pair_val = float(max_pair.item())
    g_row = np.ascontiguousarray(np.asarray(g_gpu, dtype=np.float64), dtype=np.float64)
    if not math.isfinite(max_pair_val) or not np.all(np.isfinite(g_row)):
        raise ValueError(_POL_CATASTROPHE_MSG)
    return max_pair_val, g_row


def _lanczos_verify_spd(
    apply_a: Callable[[np.ndarray], np.ndarray],
    sqrt_alpha: np.ndarray,
    max_eigenvalue_bound: float,
) -> None:
    """Certify that ``alpha^{1/2} A alpha^{1/2}`` is positive definite or fail closed.

    The smallest Ritz value is always an upper bound on the smallest eigenvalue,
    so a positive value alone proves nothing. For a random start vector, the
    Kuczynski-Wozniakowski bound limits the probability that the smallest Ritz
    value after ``k`` steps still exceeds the smallest eigenvalue by a fraction
    ``eps`` of the spectral spread to ``1.648 sqrt(dim) exp(-(2k - 1) sqrt(eps))``.
    Hiding a nonpositive eigenvalue needs ``eps >= min_ritz / max_eigenvalue``, so
    iteration stops once that has probability below ``_LANCZOS_MISS_PROBABILITY``.
    ``max_eigenvalue_bound`` must be a strict bound such as Gershgorin, because
    the largest Ritz value can miss the same isolated cluster. Matrices too close
    to singular to certify within ``_LANCZOS_MAX_STEPS`` are rejected.
    """

    n_pol = int(sqrt_alpha.shape[0])
    dim = 3 * n_pol
    max_steps = min(dim, _LANCZOS_MAX_STEPS)
    log_miss = math.log(1.648 * math.sqrt(float(dim)) / _LANCZOS_MISS_PROBABILITY)
    scale = sqrt_alpha[:, None]

    # The bound requires a uniformly random direction, so the start is unweighted.
    q = np.random.default_rng(_LANCZOS_SEED).standard_normal(dim)
    q /= np.linalg.norm(q)
    basis = np.empty((max_steps, dim), dtype=np.float64)
    diag = np.empty((max_steps,), dtype=np.float64)
    offdiag = np.empty((max_steps,), dtype=np.float64)

    for j in range(max_steps):
        basis[j] = q
        w = (scale * apply_a(scale * q.reshape(n_pol, 3))).ravel()
        diag[j] = float(np.dot(q, w))
        # Two Gram-Schmidt passes keep the basis orthonormal for FP64 and FP32 products.
        q_span = basis[: j + 1]
        w = w - (q_span @ w) @ q_span
        w = w - (q_span @ w) @ q_span
        offdiag[j] = float(np.linalg.norm(w))
        if not (math.isfinite(diag[j]) and math.isfinite(offdiag[j])):
            raise ValueError(_POL_CATASTROPHE_MSG)

        min_ritz = float(
            scipy.linalg.eigh_tridiagonal(
                diag[: j + 1], offdiag[:j], eigvals_only=True, check_finite=False
            )[0]
        )
        if min_ritz <= 0.0:
            raise ValueError(_POL_CATASTROPHE_MSG)
        # A random start reaches every eigenspace, so an exhausted Krylov space is exact.
        if j + 1 == dim or offdiag[j] <= 1e-13:
            return
        if (2 * j + 1) * math.sqrt(min_ritz / max_eigenvalue_bound) >= log_miss:
            return
        q = w / offdiag[j]

    msg = (
        "polarization catastrophe: dipole response matrix is too close to singular "
        f"to certify positive definiteness within {max_steps} Lanczos steps"
    )
    raise ValueError(msg)


class _PolarizableDipoleSolver:
    """Reusable induced-dipole response solver across SCF iterations.

    Caches the float64 Cholesky factorization for CPU ``n_pol <= 512``, certifies
    SPD stability once per site geometry for iterative PCG, keeps float64-centered
    site tensors resident on Metal GPU across SCF iterations, and returns the
    variational second-order-accurate polarization energy ``0.5 * mu . (A mu) - mu . E``.
    """

    def __init__(
        self,
        pos_pol: np.ndarray,
        alpha_pol: np.ndarray,
        thole_a: float,
        *,
        backend: DipoleBackend,
        force_pcg: bool = False,
    ) -> None:
        self.pos_pol = np.ascontiguousarray(pos_pol, dtype=np.float64)
        self.alpha_pol = np.ascontiguousarray(alpha_pol, dtype=np.float64)
        self.thole_a = float(thole_a)
        self.backend: DipoleBackend = backend
        self.n_pol = int(self.pos_pol.shape[0])
        self.inv_alpha = (
            1.0 / self.alpha_pol if self.n_pol > 0 else np.empty((0,), dtype=np.float64)
        )
        self.sqrt_alpha = (
            np.sqrt(self.alpha_pol) if self.n_pol > 0 else np.empty((0,), dtype=np.float64)
        )
        self._a_mat: np.ndarray | None = None
        self._cho: tuple[np.ndarray, bool] | None = None
        self._pos_gpu: mx.array | None = None
        self._isa_gpu: mx.array | None = None
        self._tile: int = 1

        if self.n_pol == 0:
            return

        if not force_pcg and _solves_directly(self.n_pol, backend):
            a_mat = _build_dipole_response_matrix(self.pos_pol, self.alpha_pol, self.thole_a)
            try:
                cho = scipy.linalg.cho_factor(a_mat, lower=True, check_finite=False)
            except scipy.linalg.LinAlgError as exc:
                raise ValueError(_POL_CATASTROPHE_MSG) from exc
            self._a_mat = a_mat
            self._cho = cho
            return

        if backend == "mlx_fp32":
            if not mx.metal.is_available():
                msg = "polarizable embedding backend='mlx_fp32' requires Apple Silicon Metal GPU"
                raise RuntimeError(msg)
            self._tile = max(
                1, min(self.n_pol, int(math.sqrt(_MATVEC_SCRATCH_CAP_BYTES / 256.0)))
            )
            # Center coordinates in float64 before float32 cast to prevent origin-shift loss.
            pos_centered = self.pos_pol - np.mean(self.pos_pol, axis=0, keepdims=True)
            with bounded_qc_cache(_POL_METAL_CACHE_LIMIT_BYTES), mx.stream(mx.gpu):
                try:
                    pos_gpu = mx.array(
                        np.ascontiguousarray(pos_centered, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    isa_gpu = mx.array(
                        np.ascontiguousarray(1.0 / self.sqrt_alpha, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    sa_gpu = mx.array(
                        np.ascontiguousarray(self.sqrt_alpha, dtype=np.float32),
                        dtype=mx.float32,
                    )
                    mx.eval(pos_gpu, isa_gpu, sa_gpu)
                    max_pair, g_row = _scan_dipole_stability_mlx_fp32(
                        pos_gpu,
                        isa_gpu,
                        sa_gpu,
                        self.thole_a,
                        tile=self._tile,
                    )
                    if max_pair >= 1.0:
                        raise ValueError(_POL_CATASTROPHE_MSG)
                    self._pos_gpu = pos_gpu
                    self._isa_gpu = isa_gpu
                    g_max = float(np.max(g_row))
                    if g_max >= _FP32_GERSHGORIN_CERT_LIMIT:
                        _lanczos_verify_spd(self._apply_a_gpu, self.sqrt_alpha, 1.0 + g_max)
                except Exception:
                    self._pos_gpu = None
                    self._isa_gpu = None
                    raise
            return

        max_pair, g_row = _scan_dipole_stability_cpu(
            self.pos_pol,
            self.sqrt_alpha,
            self.thole_a,
        )
        if max_pair >= 1.0:
            raise ValueError(_POL_CATASTROPHE_MSG)
        g_max = float(np.max(g_row))
        if g_max >= _FP64_GERSHGORIN_CERT_LIMIT:
            _lanczos_verify_spd(self._apply_a_cpu, self.sqrt_alpha, 1.0 + g_max)

    def _apply_a_cpu(self, v_arr: np.ndarray) -> np.ndarray:
        t_v = _tiled_dipole_matvec_cpu(self.pos_pol, self.sqrt_alpha, self.thole_a, v_arr)
        return self.inv_alpha[:, None] * v_arr - t_v

    def _apply_a_gpu(self, v_arr: np.ndarray) -> np.ndarray:
        assert self._pos_gpu is not None and self._isa_gpu is not None
        t_v = _tiled_dipole_matvec_mlx_fp32(
            self._pos_gpu,
            self._isa_gpu,
            self.thole_a,
            v_arr,
            tile=self._tile,
        )
        return self.inv_alpha[:, None] * v_arr - t_v

    def solve(
        self,
        e_pol: np.ndarray,
        *,
        tol: float,
        max_iter: int,
        initial_guess: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Solve for ``(mu_pol, variational_e_pol)`` over polarizable sites."""

        if self.n_pol == 0:
            return np.empty((0, 3), dtype=np.float64), 0.0

        b_norm = float(np.linalg.norm(e_pol))
        if b_norm == 0.0:
            return np.zeros((self.n_pol, 3), dtype=np.float64), 0.0

        if self._cho is not None and self._a_mat is not None:
            rhs = e_pol.ravel()
            mu_vec = scipy.linalg.cho_solve(self._cho, rhs, check_finite=False)
            a_mu_vec = self._a_mat @ mu_vec
            quad = float(mu_vec @ a_mu_vec)
            if not math.isfinite(quad) or quad <= 0.0:
                raise ValueError(_POL_CATASTROPHE_MSG)
            e_var = 0.5 * quad - float(mu_vec @ rhs)
            return np.ascontiguousarray(mu_vec.reshape(self.n_pol, 3), dtype=np.float64), e_var

        if self.backend == "mlx_fp32":
            eff_tol = max(tol, _METAL_FP32_CG_TOL_FLOOR)
            with bounded_qc_cache(_POL_METAL_CACHE_LIMIT_BYTES), mx.stream(mx.gpu):
                mu_pol, ax_final = _run_pcg_loop(
                    self._apply_a_gpu,
                    self.alpha_pol,
                    e_pol,
                    b_norm=b_norm,
                    tol=eff_tol,
                    max_iter=max_iter,
                    initial_guess=initial_guess,
                )
        else:
            mu_pol, ax_final = _run_pcg_loop(
                self._apply_a_cpu,
                self.alpha_pol,
                e_pol,
                b_norm=b_norm,
                tol=tol,
                max_iter=max_iter,
                initial_guess=initial_guess,
            )

        e_var = 0.5 * float(np.sum(mu_pol * ax_final)) - float(np.sum(mu_pol * e_pol))
        return mu_pol, e_var

    def close(self) -> None:
        """Release resident GPU arrays and cached factorization buffers."""

        self._pos_gpu = None
        self._isa_gpu = None
        self._a_mat = None
        self._cho = None


def _run_pcg_loop(
    apply_a: Callable[[np.ndarray], np.ndarray],
    alpha_pol: np.ndarray,
    e_pol: np.ndarray,
    *,
    b_norm: float,
    tol: float,
    max_iter: int,
    initial_guess: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute Jacobi-preconditioned CG returning ``(mu, A @ mu)`` with true-residual check."""

    n_pol = int(alpha_pol.shape[0])
    if b_norm == 0.0:
        zeros = np.zeros((n_pol, 3), dtype=np.float64)
        return zeros, zeros.copy()

    use_warm = (
        initial_guess is not None
        and initial_guess.shape == (n_pol, 3)
        and bool(np.all(np.isfinite(initial_guess)))
        and bool(np.any(initial_guess))
    )
    if use_warm:
        assert initial_guess is not None
        x = np.array(initial_guess, dtype=np.float64, copy=True, order="C")
        ax = apply_a(x)
        x_ax = float(np.sum(x * ax))
        if not math.isfinite(x_ax) or x_ax <= 0.0:
            raise ValueError(_POL_CATASTROPHE_MSG)
        r = e_pol - ax
        r_norm0 = float(np.linalg.norm(r))
        if r_norm0 <= tol * b_norm:
            return np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(
                ax, dtype=np.float64
            )
        if r_norm0 > b_norm:
            use_warm = False

    if not use_warm:
        # Initial guess from uncoupled polarizability mu_0 = alpha * E.
        x = alpha_pol[:, None] * e_pol
        ax = apply_a(x)
        x_ax = float(np.sum(x * ax))
        if not math.isfinite(x_ax) or x_ax <= 0.0:
            raise ValueError(_POL_CATASTROPHE_MSG)
        r = e_pol - ax
        if float(np.linalg.norm(r)) <= tol * b_norm:
            return np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(
                ax, dtype=np.float64
            )

    z = alpha_pol[:, None] * r
    p = z.copy()
    rz = float(np.sum(r * z))

    converged = False
    ax_final: np.ndarray | None = None
    for _ in range(max_iter):
        ap = apply_a(p)
        pap = float(np.sum(p * ap))
        if not math.isfinite(pap) or pap <= 0.0:
            raise ValueError(_POL_CATASTROPHE_MSG)

        step = rz / pap
        x = x + step * p
        r = r - step * ap

        r_norm = float(np.linalg.norm(r))
        if not math.isfinite(r_norm):
            raise ValueError(_POL_CATASTROPHE_MSG)
        if r_norm <= tol * b_norm:
            ax_cand = apply_a(x)
            quad_cand = float(np.sum(x * ax_cand))
            if not math.isfinite(quad_cand) or quad_cand <= 0.0:
                raise ValueError(_POL_CATASTROPHE_MSG)
            r_true = e_pol - ax_cand
            r_true_norm = float(np.linalg.norm(r_true))
            if not math.isfinite(r_true_norm):
                raise ValueError(_POL_CATASTROPHE_MSG)
            if r_true_norm <= tol * b_norm:
                ax_final = ax_cand
                converged = True
                break
            # Recursive residual drifted: reset search direction from true residual.
            r = r_true
            z = alpha_pol[:, None] * r
            p = z.copy()
            rz = float(np.sum(r * z))
            if rz <= 0.0:
                break
            continue

        z_next = alpha_pol[:, None] * r
        rz_next = float(np.sum(r * z_next))
        if rz <= 0.0:
            break
        beta = rz_next / rz
        p = z_next + beta * p
        rz = rz_next

    if not converged or ax_final is None:
        msg = (
            f"induced-dipole PCG failed to converge within {max_iter} iterations "
            f"(relative residual {float(np.linalg.norm(r)) / b_norm:.3e} > tol {tol:.3e})"
        )
        raise RuntimeError(msg)

    return np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(
        ax_final, dtype=np.float64
    )


def _solve_induced_dipoles_with_energy(
    field: PolarizableSiteField,
    external_field_at_sites: np.ndarray,
    *,
    tol: float = 1e-11,
    max_iter: int = 300,
    backend: DipoleBackend = "cpu",
) -> tuple[np.ndarray, float]:
    """Solve for induced dipoles and variational polarization energy together.

    The caller already requested ``_dipole_response_bytes``.
    """

    if not isinstance(field, PolarizableSiteField):
        msg = f"field must be a PolarizableSiteField, got {type(field).__name__}"
        raise ValueError(msg)
    tol_val = _require_pos_float(tol, "tol")
    max_it = _require_pos_int(max_iter, "max_iter")
    backend_val = _validate_dipole_backend(backend)

    e_ext = _as_real_f64_copy(external_field_at_sites, "external_field_at_sites")
    if e_ext.ndim == 1 and e_ext.size == 0 and field.n_sites == 0:
        e_ext = np.empty((0, 3), dtype=np.float64)
    if e_ext.shape != (field.n_sites, 3):
        msg = (
            f"external_field_at_sites must have shape {(field.n_sites, 3)}, "
            f"got {e_ext.shape}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(e_ext)):
        msg = "external_field_at_sites must contain only finite values"
        raise ValueError(msg)

    mu_full = np.zeros((field.n_sites, 3), dtype=np.float64)
    pol_idx = np.flatnonzero(field.polarizabilities_bohr3 > 0.0)
    if pol_idx.size == 0:
        return mu_full, 0.0

    pos_pol = np.ascontiguousarray(field.positions_bohr[pol_idx], dtype=np.float64)
    alpha_pol = np.ascontiguousarray(field.polarizabilities_bohr3[pol_idx], dtype=np.float64)
    e_pol = np.ascontiguousarray(e_ext[pol_idx], dtype=np.float64)

    solver = _PolarizableDipoleSolver(
        pos_pol,
        alpha_pol,
        field.thole_damping,
        backend=backend_val,
    )
    try:
        mu_pol, e_var = solver.solve(e_pol, tol=tol_val, max_iter=max_it)
    finally:
        solver.close()

    mu_full[pol_idx] = mu_pol
    return np.ascontiguousarray(mu_full, dtype=np.float64), float(e_var)


def solve_induced_dipoles(
    field: PolarizableSiteField,
    external_field_at_sites: np.ndarray,
    *,
    tol: float = 1e-11,
    max_iter: int = 300,
    backend: DipoleBackend = "cpu",
) -> np.ndarray:
    """Solve the Thole-damped isotropic induced-dipole linear system.

    Solves ``(alpha^{-1} - T_dd) mu_ind = E_ext`` over all sites with strictly
    positive polarizability (sites with ``alpha_m == 0`` receive identically
    zero induced dipoles). Uses exact float64 Cholesky factorization on CPU
    for ``n_pol <= 512`` and matrix-free tiled Jacobi-preconditioned Conjugate
    Gradient (capped at 64 MiB tile scratch) for larger ``n_pol`` or explicit
    ``backend="mlx_fp32"``. On ``backend="mlx_fp32"``, the dipole-dipole field
    products execute on Metal GPU in FP32 with bounded MLX cache limits
    restored in ``finally`` and effective residual tolerance floored at
    ``1e-5``. Fails closed with ``ValueError`` if polarization catastrophe
    makes ``alpha^{-1} - T_dd`` non-positive-definite. Iterative solves certify
    this independently of the applied field and also reject matrices too close
    to singular to certify. The FP32 path resolves coordinates relative to the
    site centroid, so distinct sites closer than FP32 spacing at that distance
    are reported as coincident.

    Args:
        field: Validated `PolarizableSiteField` in Bohr.
        external_field_at_sites: Electric field vector at each site of shape
            ``(field.n_sites, 3)`` in atomic units.
        tol: Relative Euclidean residual convergence tolerance for iterative
            CG solves. Defaults to ``1e-11``.
        max_iter: Maximum number of CG iterations. Defaults to ``300``.
        backend: Execution backend, ``"cpu"`` or ``"mlx_fp32"``. Defaults to
            ``"cpu"``.

    Returns:
        Contiguous float64 induced-dipole array of shape ``(field.n_sites, 3)``
        in atomic units (e * bohr).

    Raises:
        ValueError: If inputs are invalid, polarizable sites coincide, or the
            dipole response matrix is not positive definite (polarization
            catastrophe).
        RuntimeError: If ``backend="mlx_fp32"`` is requested without Metal GPU
            support, or if iterative CG does not converge within ``max_iter``.
        MemoryError: If the shared memory budget has no room for the chosen
            solver. The one check precedes the conversion of the field.
    """

    if not isinstance(field, PolarizableSiteField):
        msg = f"field must be a PolarizableSiteField, got {type(field).__name__}"
        raise ValueError(msg)
    n_sites = field.n_sites
    _require_input_shape(external_field_at_sites, (n_sites, 3), "external_field_at_sites")
    chosen = _validate_dipole_backend(backend)
    if n_sites:
        _admission.admit(
            additional_bytes=_dipole_response_bytes(n_sites, field.n_polarizable, chosen)
        )
    mu_full, _ = _solve_induced_dipoles_with_energy(
        field,
        external_field_at_sites,
        tol=tol,
        max_iter=max_iter,
        backend=backend,
    )
    return mu_full


def _compute_nuclear_field_at_sites(
    system: MolecularSystem,
    site_positions_bohr: np.ndarray,
) -> np.ndarray:
    """Compute QM nuclear electric field ``sum_A Z_A (R_m - R_A) / |R_m - R_A|^3``."""

    n_sites = int(site_positions_bohr.shape[0])
    out = np.zeros((n_sites, 3), dtype=np.float64)
    if n_sites == 0:
        return out

    coords_qm = system.positions_bohr
    z_qm = np.asarray(system.atomic_numbers, dtype=np.float64)
    n_qm = system.n_atoms
    chunk = max(1, _FIELD_INT_SCRATCH_CAP_BYTES // max(1, 64 * n_qm))

    with np.errstate(**_IGNORE_FP):
        for m0 in range(0, n_sites, chunk):
            m1 = min(n_sites, m0 + chunk)
            disp = site_positions_bohr[m0:m1, None, :] - coords_qm[None, :, :]
            r2 = np.sum(disp * disp, axis=2)
            if bool(np.any(r2 == 0.0)):
                msg = "coincident QM nucleus and MM polarizable site are not allowed"
                raise ValueError(msg)
            r = np.sqrt(r2)
            inv_r3 = 1.0 / (r2 * r)
            weights = inv_r3 * z_qm[None, :]
            out[m0:m1] = np.einsum("ma,mak->mk", weights, disp)

    if not np.all(np.isfinite(out)):
        msg = "nuclear electric field at MM sites contains non-finite values"
        raise ValueError(msg)
    return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class PolarizableRHFResult:
    """Result container for self-consistent polarizable QM/MM RI-RHF.

    Attributes:
        rhf: Converged `RHFResult` whose orbitals, eigenvalues, and Fock matrix
            include the self-consistent reaction-field operator and whose
            ``total_energy`` matches ``total_energy``. Occupied orbitals come
            first, also when one of them lies above an empty orbital, as can
            happen for separated fragments. This raises a ``RuntimeWarning``.
            The state is stationary, but its stability is not tested.
        polarizable_field: Immutable `PolarizableSiteField` used during SCF.
        induced_dipoles_au: Read-only float64 array of shape ``(n_sites, 3)``
            containing converged induced dipole moments in atomic units.
        permanent_mm_field_au: Read-only float64 array of shape
            ``(n_sites, 3)`` containing permanent MM-to-MM electric fields.
        qm_field_au: Read-only float64 array of shape ``(n_sites, 3)``
            containing the converged QM nuclear plus electronic electric fields.
        total_field_au: Read-only float64 array of shape ``(n_sites, 3)``
            containing the total polarizing electric field at each site.
        polarization_energy: Variational induced-dipole polarization energy
            ``0.5 * mu_ind^T (alpha^{-1} - T_dd) mu_ind - mu_ind^T E_tot`` in
            Hartree (equal to ``-0.5 * sum_m mu_ind_m . E_tot_m`` at exact
            dipole convergence).
        unpolarized_rhf_energy: Permanent-charge embedded RHF energy evaluated
            at the converged density excluding ``polarization_energy``, in
            Hartree.
        total_energy: Variational total polarizable QM/MM energy
            ``unpolarized_rhf_energy + polarization_energy`` in Hartree.
        reaction_field_matrix: Read-only symmetric float64 AO reaction-field
            operator ``V_pol = -sum_m mu_ind_m . F_m`` of shape
            ``(n_ao, n_ao)`` in Hartree.
        electric_field_integrals: Read-only float64 AO electric-field operator
            tensor of shape ``(n_sites, 3, n_ao, n_ao)``.
        converged: Whether coupled SCF and induced dipoles satisfied all
            convergence tolerances.
        iterations: Number of coupled SCF iterations executed.
        dipole_backend: Execution backend used for induced-dipole solves
            (``"cpu"`` or ``"mlx_fp32"``).
        site_model_fingerprint: Digest of the site model that the SCF used, or
            ``None`` for a result from before this field existed. It detects a
            replaced ``polarizable_field``, also one with the same permanent
            charges. It does not cover the arrays of the result.
    """

    rhf: RHFResult
    polarizable_field: PolarizableSiteField
    induced_dipoles_au: np.ndarray
    permanent_mm_field_au: np.ndarray
    qm_field_au: np.ndarray
    total_field_au: np.ndarray
    polarization_energy: float
    unpolarized_rhf_energy: float
    total_energy: float
    reaction_field_matrix: np.ndarray
    electric_field_integrals: np.ndarray
    converged: bool
    iterations: int
    dipole_backend: DipoleBackend
    site_model_fingerprint: str | None = None


def _require_coupled_reference(result: PolarizableRHFResult) -> None:
    """Refuse a result whose dipoles do not belong to a converged coupled state of its sites."""

    rhf = result.rhf
    if not isinstance(rhf, RHFResult) or not rhf.polarizable:
        raise ValueError("the rhf of a polarizable result must come from the coupled calculation")
    if not (result.converged and rhf.converged):
        raise ValueError(
            "a converged coupled reference is required, but the result has converged="
            f"{result.converged} and its rhf has converged={rhf.converged}"
        )
    if result.total_energy != rhf.total_energy:
        raise ValueError("the polarizable result and its rhf have different total energies")
    field = result.polarizable_field
    known = result.site_model_fingerprint
    if known is not None:
        same = known == _site_model_fingerprint(field)
    else:
        # An older result identifies only its permanent charges.
        permanent = rhf.electronic_embedding_fingerprint
        same = permanent is None or permanent == compute_electronic_embedding_fingerprint(
            field.to_point_charge_field()
        )
    if not same:
        raise ValueError("polarizable_field is not the site model of the converged calculation")


def run_polarizable_ri_rhf(
    system: MolecularSystem,
    basis: str | BasisSet = "def2-svp",
    *,
    polarizable_field: PolarizableSiteField,
    max_field_integral_bytes: int = _DEFAULT_FIELD_INTEGRAL_BYTES,
    aux_basis: str | BasisSet | None = None,
    rhf_config: RHFConfig | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
    dipole_tol: float = 1e-11,
    dipole_max_iter: int = 300,
    dipole_backend: DipoleBackend = "cpu",
    external_field_at_sites: np.ndarray | None = None,
    initial_density: np.ndarray | None = None,
) -> PolarizableRHFResult:
    """Run self-consistent polarizable QM/MM closed-shell RI-RHF.

    Couples permanent point-charge electrostatic embedding with responsive
    Thole-damped induced dipoles on MM sites by solving
    ``(alpha^{-1} - T_dd) mu_ind = E_perm + E_qm(D) + E_ext`` at every SCF
    iteration and adding the exact variational reaction-field operator
    ``V_pol = -sum_m mu_ind_m . F_m`` to the Fock matrix. Minimizes the total
    variational energy functional
    ``E_total(D) = E_0(D) - 0.5 * E_tot(D)^T (alpha^{-1} - T_dd)^{-1} E_tot(D)``.

    Args:
        system: Closed-shell QM `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
            Defaults to ``"def2-svp"``.
        polarizable_field: Validated `PolarizableSiteField` in Bohr.
        max_field_integral_bytes: Positive byte limit for the retained electric
            field integrals. The full tensor needs ``24 * n_sites * n_ao**2``
            bytes, including sites with zero polarizability. Defaults to
            512 MiB. RI factors and solver workspaces are separate.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`.
        rhf_config: Optional `RHFConfig` controlling SCF convergence and
            exchange dispatch.
        spherical: Optional spherical/Cartesian override when ``basis`` is a
            basis name string.
        lindep: Eigenvalue threshold for two-center RI metric factorization.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance for three-center
            integrals. Defaults to ``1e-15``.
        schwarz_tol: Cauchy-Schwarz shell-triple screening threshold. Defaults
            to ``1e-12``.
        eri_precision: Three-center ERI evaluation precision, ``"fp64"`` or
            ``"fp32"``. Defaults to ``"fp64"``.
        eri_backend: Execution backend for three-center ERIs and point-charge
            embedding integrals, ``"auto"``, ``"cpu"``, or ``"metal"``.
            Defaults to ``"auto"``.
        dipole_tol: Relative CG tolerance for induced-dipole solves. Defaults
            to ``1e-11``.
        dipole_max_iter: Maximum CG iterations for induced-dipole solves.
            Defaults to ``300``.
        dipole_backend: Backend for induced-dipole linear solves, ``"cpu"`` or
            ``"mlx_fp32"``. Defaults to ``"cpu"``.
        external_field_at_sites: Optional additional external electric field of
            shape ``(polarizable_field.n_sites, 3)`` in atomic units applied at
            the polarizable MM sites.
        initial_density: Optional symmetric ``(n_ao, n_ao)`` initial density
            matrix. A ``RuntimeWarning`` is raised if the run converges to
            another state than a stationary one given here.

    Returns:
        Frozen `PolarizableRHFResult` containing converged energies, induced
        dipoles, electric fields, reaction-field Fock matrix, and the coupled
        `RHFResult`.

    Raises:
        ValueError: If ``system`` is open-shell, ``polarizable_field`` or
            optional fields are invalid, polarization catastrophe occurs, or
            SCF validation fails.
        RuntimeError: If a requested Metal backend is unavailable or iterative
            dipole solves fail to converge.
        MemoryError: If the field tensor exceeds ``max_field_integral_bytes``.
            This check precedes the RI integral build. Also if the shared memory
            budget has no room for the RI integrals, or afterwards for the SCF
            arrays together with the field tensor and the dipole solver.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if system.spin != 0 or system.n_electrons % 2 != 0:
        msg = (
            "polarizable RI-RHF requires spin == 0 and an even electron count, "
            f"got spin={system.spin}, n_electrons={system.n_electrons}"
        )
        raise ValueError(msg)
    if not isinstance(polarizable_field, PolarizableSiteField):
        msg = (
            "polarizable_field must be a PolarizableSiteField, "
            f"got {type(polarizable_field).__name__}"
        )
        raise ValueError(msg)

    dip_tol = _require_pos_float(dipole_tol, "dipole_tol")
    dip_max_iter = _require_pos_int(dipole_max_iter, "dipole_max_iter")
    dip_backend = _validate_dipole_backend(dipole_backend)

    n_sites = polarizable_field.n_sites
    if isinstance(basis, BasisSet):
        _validate_basis_matches_system(system, basis, "basis")
        basis_obj = basis
    else:
        basis_obj = load_basis(system, basis, spherical=spherical)
    _check_field_integral_budget(n_sites, basis_obj.n_ao, max_field_integral_bytes)

    if external_field_at_sites is None:
        e_ext = np.zeros((n_sites, 3), dtype=np.float64)
    else:
        _require_input_shape(external_field_at_sites, (n_sites, 3), "external_field_at_sites")
        e_ext = _as_real_f64_copy(external_field_at_sites, "external_field_at_sites")
        if e_ext.shape != (n_sites, 3) or not np.all(np.isfinite(e_ext)):
            msg = (
                f"external_field_at_sites must be finite with shape {(n_sites, 3)}, "
                f"got {e_ext.shape}"
            )
            raise ValueError(msg)

    pc_field = polarizable_field.to_point_charge_field()
    integrals = build_ri_integrals(
        system,
        basis_obj,
        aux_basis=aux_basis,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        point_charges=pc_field,
    )

    cfg = RHFConfig() if rhf_config is None else rhf_config
    n_occ = integrals.n_electrons // 2
    n_ao = integrals.n_ao
    n_aux = integrals.n_aux
    _memory.admit_scf(
        integrals, channels=1, history=min(cfg.diis_space, cfg.max_iterations),
        exchange_columns=n_occ if initial_density is None else n_ao,
        response_bytes=_coupled_response_bytes(
            n_sites, polarizable_field.n_polarizable, n_ao, dip_backend
        ),
    )

    overlap = np.ascontiguousarray(0.5 * integrals.overlap + 0.5 * integrals.overlap.T)
    s_evals, s_evecs = scipy.linalg.eigh(overlap, check_finite=False)
    if (
        not np.all(np.isfinite(s_evals))
        or float(s_evals[0]) < -1e-10
        or float(s_evals[-1]) <= 0.0
    ):
        msg = (
            "overlap must be positive semidefinite with positive maximum eigenvalue, "
            f"got eigenvalue range [{float(s_evals[0]):.3e}, {float(s_evals[-1]):.3e}]"
        )
        raise ValueError(msg)
    keep = _scf_overlap_mask(s_evals, cfg.lindep_ao)
    n_mo = int(np.sum(keep))
    if n_mo < n_occ:
        msg = f"linearly independent orbital count ({n_mo}) is smaller than n_occ ({n_occ})"
        raise ValueError(msg)

    backend, (p_blk,) = plan_exchange(
        cfg,
        n_ao,
        n_aux,
        (n_occ,),
        extra_factors=integrals.b_tensor_mp2,
        has_initial_density=initial_density is not None,
    )
    automatic = cfg.backend == "auto"
    if automatic:
        cfg = replace(cfg, backend=backend)

    ortho = s_evecs[:, keep] * (1.0 / np.sqrt(s_evals[keep]))[None, :]
    h_raw = integrals.kinetic + integrals.nuclear
    h_core = np.ascontiguousarray(0.5 * h_raw + 0.5 * h_raw.T, dtype=np.float64)
    b_tensor = integrals.b_tensor
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    e_nuc = integrals.nuclear_repulsion_energy

    field_ints = compute_electric_field_integrals(
        basis_obj,
        polarizable_field.positions_bohr,
        max_field_integral_bytes=max_field_integral_bytes,
    )
    field_ints_flat = field_ints.reshape(n_sites * 3, n_ao * n_ao)
    e_nuc_sites = _compute_nuclear_field_at_sites(system, polarizable_field.positions_bohr)
    e_perm_sites = _permanent_mm_field(polarizable_field)
    e_non_elec = e_perm_sites + e_nuc_sites + e_ext

    pol_idx = np.flatnonzero(polarizable_field.polarizabilities_bohr3 > 0.0)
    has_pol = pol_idx.size > 0
    pos_pol = np.ascontiguousarray(polarizable_field.positions_bohr[pol_idx], dtype=np.float64)
    alpha_pol = np.ascontiguousarray(
        polarizable_field.polarizabilities_bohr3[pol_idx], dtype=np.float64
    )

    c_occ: np.ndarray | None
    # All orbitals of the current density. c_occ is a view of the same array.
    mo_current: np.ndarray | None
    if initial_density is None:
        _, mo_current, c_occ, density = _diagonalize_fock(h_core, ortho, n_occ)
    else:
        density = _validate_initial_density(initial_density, n_ao)
        mo_current = None
        c_occ = None
    start: np.ndarray | None = None  # A stationary initial_density that the SCF leaves.

    diis = PulayDIIS(max_space=cfg.diis_space) if cfg.diis_space > 0 else None
    gemm_infos: list[GemmInfo] = []
    prev_e_tot: float | None = None
    prev_density: np.ndarray | None = None
    prev_mu: np.ndarray | None = None
    prev_mu_pol: np.ndarray | None = None
    converged = False
    iterations = 0
    max_err = float("inf")

    fock = h_core.copy()
    v_pol = np.zeros((n_ao, n_ao), dtype=np.float64)
    mu_ind = np.zeros((n_sites, 3), dtype=np.float64)
    e_qm_sites = e_nuc_sites.copy()
    e_tot_sites = e_non_elec.copy()
    e_elec_0 = 0.0
    e_unpol = e_nuc
    e_pol = 0.0
    e_tot = e_nuc

    eff_dip_tol = max(dip_tol, _METAL_FP32_CG_TOL_FLOOR) if dip_backend == "mlx_fp32" else dip_tol
    mu_conv_tol = max(cfg.density_tol, eff_dip_tol)
    allocator_ctx = bounded_qc_allocator() if cfg.backend != "cpu" else nullcontext()
    stream_ctx = mx.stream(mx.gpu) if cfg.backend == "mlx_fp32" else nullcontext()
    with allocator_ctx, stream_ctx:
        fp32_builder = (
            _MetalFP32RHFFockBuilder(b_tensor, overlap)
            if cfg.backend == "mlx_fp32"
            else None
        )
        dipole_solver: _PolarizableDipoleSolver | None = None
        try:
            if has_pol:
                dipole_solver = _PolarizableDipoleSolver(
                    pos_pol,
                    alpha_pol,
                    polarizable_field.thole_damping,
                    backend=dip_backend,
                )
            for it in range(1, cfg.max_iterations + 1):
                iterations = it
                if cfg.backend == "mlx_fp32":
                    assert fp32_builder is not None
                    fock_0, e_elec_0, e_unpol, step_infos = fp32_builder.build(
                        h_core,
                        density,
                        c_occ,
                        e_nuc,
                    )
                    gemm_infos.extend(step_infos)
                else:
                    v_aux = b_flat @ density.ravel()
                    coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
                    coulomb = 0.5 * coulomb + 0.5 * coulomb.T

                    if c_occ is not None:
                        k_half, step_infos = _build_exchange_half(
                            b_tensor,
                            c_occ,
                            p_blk=p_blk,
                            config=cfg,
                        )
                        gemm_infos.extend(step_infos)
                    elif cfg.backend == "ozaki":
                        k_half, step_infos = _build_exchange_half_from_density_ozaki(
                            b_tensor,
                            density,
                            config=cfg,
                        )
                        gemm_infos.extend(step_infos)
                    else:
                        k_half = _build_exchange_half_from_density(b_tensor, density)

                    fock_0 = h_core + coulomb - k_half
                    fock_0 = 0.5 * fock_0 + 0.5 * fock_0.T
                    e_elec_0 = 0.5 * float(np.sum(density * (h_core + fock_0)))
                    e_unpol = e_elec_0 + e_nuc

                if n_sites > 0:
                    e_elec_sites = (field_ints_flat @ density.ravel()).reshape(n_sites, 3)
                else:
                    e_elec_sites = np.zeros((0, 3), dtype=np.float64)
                e_qm_sites = e_nuc_sites + e_elec_sites
                e_tot_sites = e_perm_sites + e_qm_sites + e_ext

                if has_pol:
                    assert dipole_solver is not None
                    e_pol_sites = np.ascontiguousarray(e_tot_sites[pol_idx], dtype=np.float64)
                    mu_pol, e_pol = dipole_solver.solve(
                        e_pol_sites,
                        tol=dip_tol,
                        max_iter=dip_max_iter,
                        initial_guess=prev_mu_pol,
                    )
                    mu_ind = np.zeros((n_sites, 3), dtype=np.float64)
                    mu_ind[pol_idx] = mu_pol
                    v_pol_raw = -(mu_ind.ravel() @ field_ints_flat).reshape(n_ao, n_ao)
                    v_pol = np.ascontiguousarray(
                        0.5 * v_pol_raw + 0.5 * v_pol_raw.T, dtype=np.float64
                    )
                else:
                    mu_pol = np.empty((0, 3), dtype=np.float64)
                    mu_ind = np.zeros((n_sites, 3), dtype=np.float64)
                    e_pol = 0.0
                    v_pol = np.zeros((n_ao, n_ao), dtype=np.float64)

                e_tot = e_unpol + e_pol
                fock = np.ascontiguousarray(fock_0 + v_pol, dtype=np.float64)
                fock = 0.5 * fock + 0.5 * fock.T

                comm = fock @ density @ overlap - overlap @ density @ fock
                err_orth = ortho.T @ comm @ ortho
                max_err = float(np.max(np.abs(err_orth)))

                if (
                    it >= 2
                    and prev_e_tot is not None
                    and prev_density is not None
                    and prev_mu is not None
                ):
                    delta_e = abs(e_tot - prev_e_tot)
                    rms_d = float(np.linalg.norm(density - prev_density)) / n_ao
                    rms_mu = (
                        float(np.linalg.norm(mu_ind - prev_mu))
                        / math.sqrt(float(max(1, polarizable_field.n_polarizable)))
                        if has_pol
                        else 0.0
                    )
                    if (
                        delta_e <= cfg.energy_tol
                        and rms_d <= cfg.density_tol
                        and max_err <= cfg.grad_tol
                        and rms_mu <= mu_conv_tol
                    ):
                        converged = True
                        break

                if it == cfg.max_iterations and not (initial_density is not None and it == 1):
                    break

                f_step = (
                    diis.update(fock, err_orth)
                    if diis is not None and it >= cfg.diis_start
                    else fock
                )
                _, mo_next, c_occ_next, density_next = _diagonalize_fock(f_step, ortho, n_occ)
                if initial_density is not None and it == 1:
                    rms_d1 = float(np.linalg.norm(density_next - density)) / n_ao
                    if max_err <= cfg.grad_tol and rms_d1 <= cfg.density_tol:
                        converged = True
                        break
                    if max_err <= cfg.grad_tol:
                        start = density

                prev_density = density
                prev_mu = mu_ind
                prev_mu_pol = mu_pol if has_pol else None
                density = density_next
                c_occ = c_occ_next
                mo_current = mo_next
                prev_e_tot = e_tot
        finally:
            if dipole_solver is not None:
                dipole_solver.close()
            if fp32_builder is not None:
                fp32_builder.close()

    # The energies, fields and dipoles belong to the density of the last Fock build.
    name = "Polarizable RI-RHF"
    eps, mo_coeff, density_final = _orbitals_of_final_state(
        name, fock, ortho, density, mo_current if converged else None, n_occ, cfg
    )
    if converged and start is not None:
        _warn_if_start_was_left(name, (0.5 * start,) * 2, (0.5 * density_final,) * 2, overlap)
    emb_fp = getattr(integrals, "electronic_embedding_fingerprint", None)
    if emb_fp is None:
        emb_fp = compute_electronic_embedding_fingerprint(pc_field)
    hcore_fp = getattr(integrals, "core_hamiltonian_fingerprint", None)
    if hcore_fp is None:
        hcore_fp = compute_core_hamiltonian_fingerprint(
            integrals.overlap,
            integrals.kinetic,
            integrals.nuclear,
        )

    rhf_res = RHFResult(
        converged=converged,
        iterations=iterations,
        total_energy=e_tot,
        electronic_energy=e_elec_0 + e_pol,
        nuclear_repulsion_energy=e_nuc,
        orbital_energies=eps,
        mo_coefficients=mo_coeff,
        density_matrix=density_final,
        overlap_matrix=overlap.copy(),
        fock_matrix=fock.copy(),
        n_occ=n_occ,
        n_mo=n_mo,
        backend_used="cpu" if automatic and not gemm_infos else cfg.backend,
        gemm_info=tuple(gemm_infos),
        max_diis_error=max_err,
        geometry_fingerprint=getattr(integrals, "geometry_fingerprint", None),
        basis_fingerprint=getattr(integrals, "basis_fingerprint", None),
        aux_basis_fingerprint=getattr(integrals, "aux_basis_fingerprint", None),
        geometry_basis_fingerprint=getattr(integrals, "geometry_basis_fingerprint", None),
        electronic_embedding_fingerprint=emb_fp,
        core_hamiltonian_fingerprint=hcore_fp,
        eri_schwarz_tol=getattr(integrals, "eri_schwarz_tol", None),
        eri_precision=_scf_eri_precision(integrals),
        polarizable=True,
    )

    mu_ro = np.ascontiguousarray(mu_ind, dtype=np.float64)
    e_perm_ro = np.ascontiguousarray(e_perm_sites, dtype=np.float64)
    e_qm_ro = np.ascontiguousarray(e_qm_sites, dtype=np.float64)
    e_tot_ro = np.ascontiguousarray(e_tot_sites, dtype=np.float64)
    v_pol_ro = np.ascontiguousarray(v_pol, dtype=np.float64)
    f_ints_ro = np.ascontiguousarray(field_ints, dtype=np.float64)
    for arr in (mu_ro, e_perm_ro, e_qm_ro, e_tot_ro, v_pol_ro, f_ints_ro):
        arr.setflags(write=False)

    return PolarizableRHFResult(
        rhf=rhf_res,
        polarizable_field=polarizable_field,
        induced_dipoles_au=mu_ro,
        permanent_mm_field_au=e_perm_ro,
        qm_field_au=e_qm_ro,
        total_field_au=e_tot_ro,
        polarization_energy=e_pol,
        unpolarized_rhf_energy=e_unpol,
        total_energy=e_tot,
        reaction_field_matrix=v_pol_ro,
        electric_field_integrals=f_ints_ro,
        converged=converged,
        iterations=iterations,
        dipole_backend=dip_backend,
        site_model_fingerprint=_site_model_fingerprint(polarizable_field),
    )


def compute_state_specific_polarization_shift(
    polarizable_rhf_result: PolarizableRHFResult,
    delta_density_ao: np.ndarray,
    *,
    include_frozen_ground_shift: bool = False,
    tol: float = 1e-11,
    max_iter: int = 300,
    backend: DipoleBackend | None = None,
) -> float:
    """Compute the state-specific electronic reaction-field solvatochromic shift.

    Given an excited-minus-ground AO difference density ``Delta D`` (for
    example from CIS or TD-HF), evaluates the excited-state QM electric-field
    change ``Delta E_qm[m] = Tr(Delta D * F_m)`` and solves for the induced
    dipole relaxation ``Delta mu = (alpha^{-1} - T_dd)^{-1} Delta E_qm``.

    When ``include_frozen_ground_shift=False`` (the default), returns the pure
    state-specific solvent reorganization correction
    ``-0.5 * Delta E_qm^T (alpha^{-1} - T_dd)^{-1} Delta E_qm <= 0`` to add on
    top of a vertical excitation energy computed from
    ``polarizable_rhf_result.rhf`` (which already includes the frozen
    ground-state dipole potential). When ``include_frozen_ground_shift=True``,
    includes the frozen ground-state dipole cross term
    ``-mu_0^T Delta E_qm`` to return the full polarization energy difference
    ``E_pol(mu_exc, D_exc) - E_pol(mu_0, D_0)``.

    The cross term is meaningful only for the converged dipoles ``mu_0``. After an
    unfinished SCF it can even have the wrong sign, so such a result is refused with
    either setting. A result from before ``site_model_fingerprint`` existed is
    checked for its permanent charges only. Changed polarizabilities or damping stay
    unnoticed there, and a new calculation makes them detectable.

    Args:
        polarizable_rhf_result: Converged `PolarizableRHFResult` for the
            electronic ground state, with the site model it was calculated for.
        delta_density_ao: Symmetric AO difference density matrix
            ``D_excited - D_ground`` of shape ``(n_ao, n_ao)``.
        include_frozen_ground_shift: If ``True``, include the linear frozen
            ground-state dipole interaction ``-mu_0 . Delta E_qm`` in addition
            to the quadratic reorganization shift. Defaults to ``False``.
        tol: Relative CG tolerance when solving for ``Delta mu``. Defaults to
            ``1e-11``.
        max_iter: Maximum CG iterations. Defaults to ``300``.
        backend: Optional dipole-solver backend override, ``"cpu"`` or
            ``"mlx_fp32"``. Defaults to
            ``polarizable_rhf_result.dipole_backend``.

    Returns:
        State-specific polarization energy shift in Hartree.

    Raises:
        ValueError: If the reference is not converged, the result and its ``rhf``
            disagree, the site model was replaced, arguments have invalid types,
            shapes, asymmetry, or non-finite values, or polarization catastrophe
            occurs.
        RuntimeError: If a requested Metal backend is unavailable or iterative
            CG fails to converge.
        MemoryError: If the shared memory budget has no room for the density
            and the dipole solve. The one check precedes the conversion of the
            density.
    """

    if not isinstance(polarizable_rhf_result, PolarizableRHFResult):
        msg = (
            "polarizable_rhf_result must be a PolarizableRHFResult, "
            f"got {type(polarizable_rhf_result).__name__}"
        )
        raise ValueError(msg)
    _require_coupled_reference(polarizable_rhf_result)
    inc_frozen = _require_bool(include_frozen_ground_shift, "include_frozen_ground_shift")
    dip_backend = (
        polarizable_rhf_result.dipole_backend
        if backend is None
        else _validate_dipole_backend(backend)
    )

    field = polarizable_rhf_result.polarizable_field
    n_ao = int(polarizable_rhf_result.rhf.overlap_matrix.shape[0])
    _require_input_shape(delta_density_ao, (n_ao, n_ao), "delta_density_ao")
    _admission.admit(
        additional_bytes=40 * n_ao**2
        + _dipole_response_bytes(field.n_sites, field.n_polarizable, dip_backend)
    )
    d_raw = _as_real_f64_contiguous(delta_density_ao, "delta_density_ao")
    if d_raw.shape != (n_ao, n_ao):
        msg = f"delta_density_ao must have shape {(n_ao, n_ao)}, got {d_raw.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(d_raw)):
        msg = "delta_density_ao must contain only finite values"
        raise ValueError(msg)
    asym = float(np.max(np.abs(d_raw - d_raw.T)))
    if asym > _SYMMETRY_TOL:
        msg = (
            f"delta_density_ao must be symmetric within {_SYMMETRY_TOL:.1e}, "
            f"got max asymmetry {asym:.3e}"
        )
        raise ValueError(msg)
    d_sym = 0.5 * d_raw + 0.5 * d_raw.T

    if field.n_sites == 0 or field.n_polarizable == 0:
        return 0.0

    f_ints = polarizable_rhf_result.electric_field_integrals
    delta_e_qm = (f_ints.reshape(field.n_sites * 3, n_ao * n_ao) @ d_sym.ravel()).reshape(
        field.n_sites, 3
    )
    _, reorg_shift = _solve_induced_dipoles_with_energy(
        field,
        delta_e_qm,
        tol=tol,
        max_iter=max_iter,
        backend=dip_backend,
    )
    if not inc_frozen:
        return reorg_shift
    frozen_shift = -float(np.sum(polarizable_rhf_result.induced_dipoles_au * delta_e_qm))
    return frozen_shift + reorg_shift
