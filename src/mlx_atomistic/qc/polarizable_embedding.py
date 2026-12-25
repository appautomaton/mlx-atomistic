"""Responsive Thole-damped polarizable QM/MM embedding and SCF coupling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Literal

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic.qc._backend import bounded_qc_allocator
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
    compute_core_hamiltonian_fingerprint,
    compute_electronic_embedding_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet, load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.integrals import (
    _as_real_f64_contiguous,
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
    _validate_initial_density,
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
_POL_METAL_CACHE_LIMIT_BYTES: int = 64 << 20
_METAL_FP32_CG_TOL_FLOOR: float = 1e-5
_SMALL_V_TAYLOR_CUTOFF: float = 1e-4
_SYMMETRY_TOL: float = 1e-10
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
        f_e = -np.expm1(-v)
        small = v < _SMALL_V_TAYLOR_CUTOFF
        v_small = np.where(small, v, 0.0)
        f_t_small = (v_small * v_small) * (
            0.5 - v_small * (1.0 / 3.0 - v_small * (0.125 - v_small / 30.0))
        )
        f_t_reg = f_e - v * np.exp(-v)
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


def compute_electric_field_integrals(
    basis: BasisSet,
    site_positions_bohr: np.ndarray,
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

    Returns:
        Contiguous float64 array of shape ``(n_sites, 3, n_ao, n_ao)`` whose
        trailing ``(n_ao, n_ao)`` matrices are symmetric.

    Raises:
        ValueError: If ``basis`` is not a `BasisSet`, ``site_positions_bohr``
            has an invalid shape or non-finite values, or integral evaluation
            produces non-finite values.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    coords = _as_real_f64_copy(site_positions_bohr, "site_positions_bohr")
    if coords.ndim == 1 and coords.size == 0:
        coords = np.empty((0, 3), dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        msg = f"site_positions_bohr must have shape (n_sites, 3), got {coords.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(coords)):
        msg = "site_positions_bohr must contain only finite values"
        raise ValueError(msg)

    n_sites = int(coords.shape[0])
    n_ao = basis.n_ao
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

    res = np.ascontiguousarray(0.5 * out + 0.5 * out.swapaxes(-1, -2), dtype=np.float64)
    _check_finite_array(res.reshape(-1, n_ao, n_ao), "electric_field_integrals")
    return res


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
    """

    if not isinstance(field, PolarizableSiteField):
        msg = f"field must be a PolarizableSiteField, got {type(field).__name__}"
        raise ValueError(msg)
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
                inv_r3 = np.where(skip, 0.0, 1.0 / (r2_safe * r))

                sa_prod = sa_i[:, None] * sa_j[None, :]
                both_pol = (sa_prod > 0.0) & (~skip)
                sa_safe = np.where(both_pol, sa_prod, 1.0)
                v = thole_a * (r2_safe * r) / sa_safe
                f_e = np.where(both_pol, -np.expm1(-v), 1.0)

                weight = (f_e * inv_r3) * q_j[None, :]
                out[i0:i1] += np.einsum("ij,ijk->ik", weight, disp)

    if not np.all(np.isfinite(out)):
        msg = "permanent MM electric field contains non-finite values"
        raise ValueError(msg)
    return np.ascontiguousarray(out, dtype=np.float64)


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
        inv_r3 = np.where(self_mask, 0.0, 1.0 / (r2_safe * r))
        inv_r5 = np.where(self_mask, 0.0, inv_r3 / r2_safe)

        sqrt_a = np.sqrt(alpha_pol)
        v = thole_a * (r2_safe * r) / (sqrt_a[:, None] * sqrt_a[None, :])
        f_e = -np.expm1(-v)
        small = v < _SMALL_V_TAYLOR_CUTOFF
        v_s = np.where(small, v, 0.0)
        f_t_s = (v_s * v_s) * (0.5 - v_s * (1.0 / 3.0 - v_s * (0.125 - v_s / 30.0)))
        f_t = np.where(small, f_t_s, f_e - v * np.exp(-v))

        # T_{mn, ab} = 3 f_t r_a r_b / r^5 - f_e delta_{ab} / r^3
        # Response matrix A = alpha^{-1} I - T_dd.
        t_blocks = (3.0 * f_t * inv_r5)[:, :, None, None] * (
            disp[:, :, :, None] * disp[:, :, None, :]
        )
        eye3 = np.eye(3, dtype=np.float64)
        t_blocks -= (f_e * inv_r3)[:, :, None, None] * eye3[None, None, :, :]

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
    tile = max(1, min(n_pol, int(math.sqrt(_MATVEC_SCRATCH_CAP_BYTES / 256.0))))

    with np.errstate(**_IGNORE_FP):
        for i0 in range(0, n_pol, tile):
            i1 = min(n_pol, i0 + tile)
            pos_i = pos_pol[i0:i1]
            sa_i = sqrt_alpha[i0:i1]
            for j0 in range(0, n_pol, tile):
                j1 = min(n_pol, j0 + tile)
                pos_j = pos_pol[j0:j1]
                sa_j = sqrt_alpha[j0:j1]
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
                inv_r3 = 1.0 / (r2_safe * r)
                if self_mask is not None:
                    inv_r3 = np.where(self_mask, 0.0, inv_r3)
                inv_r5 = inv_r3 / r2_safe

                v = thole_a * (r2_safe * r) / (sa_i[:, None] * sa_j[None, :])
                f_e = -np.expm1(-v)
                small = v < _SMALL_V_TAYLOR_CUTOFF
                v_s = np.where(small, v, 0.0)
                f_t_s = (v_s * v_s) * (0.5 - v_s * (1.0 / 3.0 - v_s * (0.125 - v_s / 30.0)))
                f_t = np.where(small, f_t_s, f_e - v * np.exp(-v))

                dot_rv = np.einsum("ijk,jk->ij", disp, vec_j)
                c1 = (3.0 * f_t * inv_r5) * dot_rv
                c2 = f_e * inv_r3
                out[i0:i1] += np.einsum("ij,ijk->ik", c1, disp) - (c2 @ vec_j)

    return out


def _tiled_dipole_matvec_mlx_fp32(
    pos_gpu: mx.array,
    inv_sqrt_alpha_gpu: mx.array,
    thole_a_f32: float,
    vec_f64: np.ndarray,
    *,
    tile: int,
    check_coincident: bool,
) -> np.ndarray:
    """Compute ``T_dd @ vec`` on Metal GPU in tiled FP32 (<= 64 MiB tile scratch)."""

    n_pol = int(pos_gpu.shape[0])
    vec_gpu = mx.array(np.ascontiguousarray(vec_f64, dtype=np.float32), dtype=mx.float32)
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
                self_mask = mx.eye(bi, dtype=mx.bool_)
                if check_coincident:
                    has_zero = mx.any((r2 == 0.0) & (~self_mask))
                    mx.eval(has_zero)
                    if bool(has_zero.item()):
                        msg = "coincident polarizable sites are not allowed"
                        raise ValueError(msg)
                r2_safe = mx.where(self_mask, mx.array(1.0, dtype=mx.float32), r2)
            else:
                if check_coincident:
                    has_zero = mx.any(r2 == 0.0)
                    mx.eval(has_zero)
                    if bool(has_zero.item()):
                        msg = "coincident polarizable sites are not allowed"
                        raise ValueError(msg)
                r2_safe = r2

            r = mx.sqrt(r2_safe)
            r3 = r2_safe * r
            inv_r3 = 1.0 / r3
            if i0 == j0:
                inv_r3 = mx.where(self_mask, mx.array(0.0, dtype=mx.float32), inv_r3)
            inv_r5 = inv_r3 / r2_safe

            v = thole_a_f32 * r3 * (isa_i[:, None] * isa_j[None, :])
            exp_mv = mx.exp(-v)
            small = v < 1.0e-2
            v_s = mx.where(small, v, mx.array(0.0, dtype=mx.float32))
            f_e_s = v_s * (1.0 - v_s * (0.5 - v_s * (1.0 / 6.0)))
            f_t_s = (v_s * v_s) * (0.5 - v_s * (1.0 / 3.0 - v_s * 0.125))
            f_e = mx.where(small, f_e_s, 1.0 - exp_mv)
            f_t = mx.where(small, f_t_s, 1.0 - (1.0 + v) * exp_mv)

            dot_rv = mx.sum(disp * vec_j[None, :, :], axis=2)
            c1 = (3.0 * f_t * inv_r5) * dot_rv
            c2 = f_e * inv_r3
            acc_i = acc_i + mx.sum(c1[:, :, None] * disp, axis=1) - _gpu_gemm_fp32_nn(c2, vec_j)
            mx.eval(acc_i)

        out_chunks.append(acc_i)

    out_gpu = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=0)
    mx.eval(out_gpu)
    return np.ascontiguousarray(np.asarray(out_gpu, dtype=np.float64), dtype=np.float64)


def _solve_induced_dipoles_pcg(
    pos_pol: np.ndarray,
    alpha_pol: np.ndarray,
    thole_a: float,
    e_pol: np.ndarray,
    *,
    tol: float,
    max_iter: int,
    backend: DipoleBackend,
) -> np.ndarray:
    """Solve ``(alpha^{-1} - T_dd) mu = E`` via Jacobi-preconditioned CG."""

    n_pol = int(pos_pol.shape[0])
    inv_alpha = 1.0 / alpha_pol
    sqrt_alpha = np.sqrt(alpha_pol)
    b_norm = float(np.linalg.norm(e_pol))

    if backend == "mlx_fp32":
        if not mx.metal.is_available():
            msg = "polarizable embedding backend='mlx_fp32' requires Apple Silicon Metal GPU"
            raise RuntimeError(msg)
        eff_tol = max(tol, _METAL_FP32_CG_TOL_FLOOR)
        tile = max(1, min(n_pol, int(math.sqrt(_MATVEC_SCRATCH_CAP_BYTES / 256.0))))
        prev_cache = mx.set_cache_limit(_POL_METAL_CACHE_LIMIT_BYTES)
        try:
            with mx.stream(mx.gpu):
                pos_gpu = mx.array(
                    np.ascontiguousarray(pos_pol, dtype=np.float32), dtype=mx.float32
                )
                isa_gpu = mx.array(
                    np.ascontiguousarray(1.0 / sqrt_alpha, dtype=np.float32), dtype=mx.float32
                )
                mx.eval(pos_gpu, isa_gpu)
                checked = False

                def apply_a_gpu(v_arr: np.ndarray) -> np.ndarray:
                    nonlocal checked
                    t_v = _tiled_dipole_matvec_mlx_fp32(
                        pos_gpu,
                        isa_gpu,
                        float(thole_a),
                        v_arr,
                        tile=tile,
                        check_coincident=not checked,
                    )
                    checked = True
                    return inv_alpha[:, None] * v_arr - t_v

                return _run_pcg_loop(
                    apply_a_gpu,
                    alpha_pol,
                    e_pol,
                    b_norm=b_norm,
                    tol=eff_tol,
                    max_iter=max_iter,
                )
        finally:
            mx.set_cache_limit(prev_cache)

    def apply_a_cpu(v_arr: np.ndarray) -> np.ndarray:
        t_v = _tiled_dipole_matvec_cpu(pos_pol, sqrt_alpha, thole_a, v_arr)
        return inv_alpha[:, None] * v_arr - t_v

    return _run_pcg_loop(
        apply_a_cpu,
        alpha_pol,
        e_pol,
        b_norm=b_norm,
        tol=tol,
        max_iter=max_iter,
    )


def _run_pcg_loop(
    apply_a: object,
    alpha_pol: np.ndarray,
    e_pol: np.ndarray,
    *,
    b_norm: float,
    tol: float,
    max_iter: int,
) -> np.ndarray:
    """Execute Jacobi-preconditioned Conjugate Gradient with SPD catastrophe checks."""

    n_pol = int(alpha_pol.shape[0])
    if b_norm == 0.0:
        # Probe a unit vector to verify positive definiteness even for zero field.
        probe = np.zeros((n_pol, 3), dtype=np.float64)
        probe[:, 0] = 1.0 / math.sqrt(float(n_pol))
        ap_probe = apply_a(probe)  # type: ignore[operator]
        if float(np.sum(probe * ap_probe)) <= 0.0:
            raise ValueError(_POL_CATASTROPHE_MSG)
        return np.zeros((n_pol, 3), dtype=np.float64)

    # Initial guess from uncoupled polarizability mu_0 = alpha * E.
    x = alpha_pol[:, None] * e_pol
    ax = apply_a(x)  # type: ignore[operator]
    x_ax = float(np.sum(x * ax))
    if not math.isfinite(x_ax) or x_ax <= 0.0:
        raise ValueError(_POL_CATASTROPHE_MSG)

    r = e_pol - ax
    if float(np.linalg.norm(r)) <= tol * b_norm:
        return np.ascontiguousarray(x, dtype=np.float64)

    z = alpha_pol[:, None] * r
    p = z.copy()
    rz = float(np.sum(r * z))

    converged = False
    for _ in range(max_iter):
        ap = apply_a(p)  # type: ignore[operator]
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
            converged = True
            break

        z_next = alpha_pol[:, None] * r
        rz_next = float(np.sum(r * z_next))
        if rz <= 0.0:
            break
        beta = rz_next / rz
        p = z_next + beta * p
        rz = rz_next

    if not converged:
        msg = (
            f"induced-dipole PCG failed to converge within {max_iter} iterations "
            f"(relative residual {float(np.linalg.norm(r)) / b_norm:.3e} > tol {tol:.3e})"
        )
        raise RuntimeError(msg)

    ax_final = apply_a(x)  # type: ignore[operator]
    quad_final = float(np.sum(x * ax_final))
    if not math.isfinite(quad_final) or quad_final <= 0.0:
        raise ValueError(_POL_CATASTROPHE_MSG)
    return np.ascontiguousarray(x, dtype=np.float64)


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
    makes ``alpha^{-1} - T_dd`` non-positive-definite.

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
    n_pol = int(pol_idx.shape[0])
    if n_pol == 0:
        return mu_full

    pos_pol = np.ascontiguousarray(field.positions_bohr[pol_idx], dtype=np.float64)
    alpha_pol = np.ascontiguousarray(field.polarizabilities_bohr3[pol_idx], dtype=np.float64)
    e_pol = np.ascontiguousarray(e_ext[pol_idx], dtype=np.float64)

    if backend_val == "cpu" and n_pol <= _DIRECT_SOLVE_MAX_SITES:
        a_mat = _build_dipole_response_matrix(pos_pol, alpha_pol, field.thole_damping)
        try:
            cho = scipy.linalg.cho_factor(a_mat, lower=True, check_finite=False)
        except scipy.linalg.LinAlgError as exc:
            raise ValueError(_POL_CATASTROPHE_MSG) from exc
        if np.any(e_pol):
            rhs = e_pol.ravel()
            mu_vec = scipy.linalg.cho_solve(cho, rhs, check_finite=False)
            quad = float(mu_vec @ (a_mat @ mu_vec))
            if not math.isfinite(quad) or quad <= 0.0:
                raise ValueError(_POL_CATASTROPHE_MSG)
            mu_pol = mu_vec.reshape(n_pol, 3)
        else:
            mu_pol = np.zeros((n_pol, 3), dtype=np.float64)
    else:
        mu_pol = _solve_induced_dipoles_pcg(
            pos_pol,
            alpha_pol,
            field.thole_damping,
            e_pol,
            tol=tol_val,
            max_iter=max_it,
            backend=backend_val,
        )

    mu_full[pol_idx] = mu_pol
    return np.ascontiguousarray(mu_full, dtype=np.float64)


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
            ``total_energy`` matches ``total_energy``.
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
            ``-0.5 * sum_m mu_ind_m . E_tot_m`` in Hartree.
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


def run_polarizable_ri_rhf(
    system: MolecularSystem,
    basis: str | BasisSet = "def2-svp",
    *,
    polarizable_field: PolarizableSiteField,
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
            matrix.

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
    if external_field_at_sites is None:
        e_ext = np.zeros((n_sites, 3), dtype=np.float64)
    else:
        e_ext = _as_real_f64_copy(external_field_at_sites, "external_field_at_sites")
        if e_ext.shape != (n_sites, 3) or not np.all(np.isfinite(e_ext)):
            msg = (
                f"external_field_at_sites must be finite with shape {(n_sites, 3)}, "
                f"got {e_ext.shape}"
            )
            raise ValueError(msg)

    if isinstance(basis, BasisSet):
        _validate_basis_matches_system(system, basis, "basis")
        basis_obj = basis
    else:
        basis_obj = load_basis(system, basis, spherical=spherical)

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
    keep = s_evals > cfg.lindep_ao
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

    field_ints = compute_electric_field_integrals(basis_obj, polarizable_field.positions_bohr)
    field_ints_flat = field_ints.reshape(n_sites * 3, n_ao * n_ao)
    e_nuc_sites = _compute_nuclear_field_at_sites(system, polarizable_field.positions_bohr)
    e_perm_sites = compute_permanent_mm_field(polarizable_field)
    e_non_elec = e_perm_sites + e_nuc_sites + e_ext

    has_pol = polarizable_field.n_polarizable > 0

    c_occ: np.ndarray | None
    if initial_density is None:
        _, _, c_occ, density = _diagonalize_fock(h_core, ortho, n_occ)
    else:
        density = _validate_initial_density(initial_density, n_ao)
        c_occ = None

    diis = PulayDIIS(max_space=cfg.diis_space) if cfg.diis_space > 0 else None
    gemm_infos: list[GemmInfo] = []
    prev_e_tot: float | None = None
    prev_density: np.ndarray | None = None
    prev_mu: np.ndarray | None = None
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

    mu_conv_tol = max(cfg.density_tol, dip_tol)
    allocator_ctx = bounded_qc_allocator() if cfg.backend != "cpu" else nullcontext()
    stream_ctx = mx.stream(mx.gpu) if cfg.backend == "mlx_fp32" else nullcontext()
    with allocator_ctx, stream_ctx:
        fp32_builder = (
            _MetalFP32RHFFockBuilder(b_tensor, overlap)
            if cfg.backend == "mlx_fp32"
            else None
        )
        try:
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
                    mu_ind = solve_induced_dipoles(
                        polarizable_field,
                        e_tot_sites,
                        tol=dip_tol,
                        max_iter=dip_max_iter,
                        backend=dip_backend,
                    )
                    e_pol = -0.5 * float(np.sum(mu_ind * e_tot_sites))
                    v_pol_raw = -(mu_ind.ravel() @ field_ints_flat).reshape(n_ao, n_ao)
                    v_pol = np.ascontiguousarray(
                        0.5 * v_pol_raw + 0.5 * v_pol_raw.T, dtype=np.float64
                    )
                else:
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
                _, _, c_occ_next, density_next = _diagonalize_fock(f_step, ortho, n_occ)
                if initial_density is not None and it == 1:
                    rms_d1 = float(np.linalg.norm(density_next - density)) / n_ao
                    if max_err <= cfg.grad_tol and rms_d1 <= cfg.density_tol:
                        converged = True
                        break

                prev_density = density
                prev_mu = mu_ind
                density = density_next
                c_occ = c_occ_next
                prev_e_tot = e_tot
        finally:
            if fp32_builder is not None:
                fp32_builder.close()

    eps, mo_coeff, _, density_final = _diagonalize_fock(fock, ortho, n_occ)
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

    Args:
        polarizable_rhf_result: Converged `PolarizableRHFResult` for the
            electronic ground state.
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
        ValueError: If arguments have invalid types, shapes, asymmetry, or
            non-finite values, or if polarization catastrophe occurs.
        RuntimeError: If a requested Metal backend is unavailable or iterative
            CG fails to converge.
    """

    if not isinstance(polarizable_rhf_result, PolarizableRHFResult):
        msg = (
            "polarizable_rhf_result must be a PolarizableRHFResult, "
            f"got {type(polarizable_rhf_result).__name__}"
        )
        raise ValueError(msg)
    inc_frozen = _require_bool(include_frozen_ground_shift, "include_frozen_ground_shift")
    dip_backend = (
        polarizable_rhf_result.dipole_backend
        if backend is None
        else _validate_dipole_backend(backend)
    )

    n_ao = int(polarizable_rhf_result.rhf.overlap_matrix.shape[0])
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

    field = polarizable_rhf_result.polarizable_field
    if field.n_sites == 0 or field.n_polarizable == 0:
        return 0.0

    f_ints = polarizable_rhf_result.electric_field_integrals
    delta_e_qm = (f_ints.reshape(field.n_sites * 3, n_ao * n_ao) @ d_sym.ravel()).reshape(
        field.n_sites, 3
    )
    delta_mu = solve_induced_dipoles(
        field,
        delta_e_qm,
        tol=tol,
        max_iter=max_iter,
        backend=dip_backend,
    )

    reorg_shift = -0.5 * float(np.sum(delta_e_qm * delta_mu))
    if not inc_frozen:
        return reorg_shift
    frozen_shift = -float(np.sum(polarizable_rhf_result.induced_dipoles_au * delta_e_qm))
    return frozen_shift + reorg_shift
