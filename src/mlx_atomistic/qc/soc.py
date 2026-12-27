"""Single-electron Breit-Pauli spin-orbit coupling integrals and CIS/ADC(2) elements."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Literal

import numpy as np

from mlx_atomistic.qc._gto_grad_kernels import (
    _build_pair_e3d_and_grad_small,
    _collect_ao_pair_batch_grad,
    _expand_basis_grad,
    _group_shell_pairs_by_l_grad,
)
from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _check_finite_array,
    _coulomb_r_tensor,
    _tuv_count,
    _tuv_index_map,
    _tuv_list,
)
from mlx_atomistic.qc._reference_stability import require_stable_reference
from mlx_atomistic.qc._spherical import n_cart
from mlx_atomistic.qc._validation import validate_rhf_identity
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.integrals import _as_real_f64_contiguous, _validate_basis_matches_system
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFResult

FINE_STRUCTURE_ALPHA: float = 7.2973525693e-3
HARTREE_TO_CM_INV: float = 219474.6313632

__all__ = [
    "FINE_STRUCTURE_ALPHA",
    "HARTREE_TO_CM_INV",
    "KOSEKI_EFFECTIVE_CHARGES",
    "SOCResult",
    "compute_cis_soc",
    "compute_excited_soc",
    "compute_s0_triplet_soc",
    "compute_soc_1e_integrals",
    "koseki_effective_charge",
]

_SOC_PREFACTOR: float = 0.5 * FINE_STRUCTURE_ALPHA * FINE_STRUCTURE_ALPHA
_SOC_SCRATCH_CAP_BYTES: int = 32 << 20
_SOC_ANTISYM_TOL: float = 1e-10
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

# Effective nuclear charges for Z = 1..36 with all-electron orbital bases.
#
# The original tables were not accessed. They are Koseki, Schmidt, Gordon,
# J. Phys. Chem. 1992, 96, 10768 (H..Ar), Koseki, Gordon, Schmidt, Matsunaga,
# J. Phys. Chem. 1995, 99, 12764 (main group), and Koseki, Schmidt, Gordon,
# J. Phys. Chem. A 1998, 102, 10430 (transition metals). The rows below were
# compared with these secondary sources instead:
#   [G] https://github.com/gms-bbg/test-validation/blob/4825ba71b2f559022f38d7b0f655f482b481e958/relwfn/parallel/
#       na-soc.inp uses Na 10.04 with 6-31G. aro-soc.inp uses Ar 14.85 and
#       O 5.60, "taken from Koseki". Both files belong to the GAMESS group.
#   [P] https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/zfs/uhf.py#L43-L63
#       ascribes the first three formulas to the 1992 paper and the Sc..Zn
#       formula to the 1998 paper.
#
#   Z = 1..2:   Z                             [P]
#   Z = 3..10:  Z * (0.30 + 0.05 * Z)         [P], O in [G]
#   Z = 11..18: Z * (1.05 - 0.0125 * Z)       [P], Na and Ar in [G]
#   Z = 21..30: Z * (0.385 + 0.025 * (Z - 20))
#               [P]. Its use with all-electron bases is unverified.
#   Z = 19..20: Z * (0.60 + 0.05 * (Z - 18))
#   Z = 31..36: Z * (0.60 + 0.05 * (Z - 28))
#               No source was found for these two rows. The abstract of the 1995
#               paper describes effective core potential bases, whose charges
#               do not apply to an all-electron basis.
_KOSEKI_TABLE: dict[int, float] = {
    1: 1.00,
    2: 2.00,
    3: 1.35,
    4: 2.00,
    5: 2.75,
    6: 3.60,
    7: 4.55,
    8: 5.60,
    9: 6.75,
    10: 8.00,
    11: 10.0375,
    12: 10.80,
    13: 11.5375,
    14: 12.25,
    15: 12.9375,
    16: 13.60,
    17: 14.2375,
    18: 14.85,
    19: 12.35,
    20: 14.00,
    21: 8.61,
    22: 9.57,
    23: 10.58,
    24: 11.64,
    25: 12.75,
    26: 13.91,
    27: 15.12,
    28: 16.38,
    29: 17.69,
    30: 19.05,
    31: 23.25,
    32: 25.60,
    33: 28.05,
    34: 30.60,
    35: 33.25,
    36: 36.00,
}

KOSEKI_EFFECTIVE_CHARGES: Mapping[int, float] = MappingProxyType(_KOSEKI_TABLE)


def koseki_effective_charge(atomic_number: int) -> float:
    """Return the Koseki-Schmidt-Gordon effective nuclear charge for ``Z = 1..36``.

    Effective nuclear charges empirically fold two-electron spin-other-orbit
    screening into the one-electron Breit-Pauli spin-orbit operator for
    all-electron Gaussian basis sets. Do not use them with an effective core
    potential, which needs charges fitted to that potential.

    The values for H to Ar follow the formulas that later programs ascribe to
    Koseki, Schmidt, and Gordon, J. Phys. Chem. 1992, 96, 10768. The original
    tables were not accessed. The values for Sc to Zn follow a formula ascribed
    to J. Phys. Chem. A 1998, 102, 10430, and their use with all-electron bases
    is unverified. No source was found for the values of K, Ca, and Ga to Kr.
    Pass explicit charges to `compute_soc_1e_integrals` when these elements
    matter. The comments above the table give the sources.

    Args:
        atomic_number: Positive integer nuclear charge in ``[1, 36]``.

    Returns:
        Positive float64 effective nuclear charge ``Z_eff``.

    Raises:
        ValueError: If ``atomic_number`` is not an integer in ``[1, 36]``.
    """

    if isinstance(atomic_number, bool) or not isinstance(atomic_number, (int, np.integer)):
        msg = f"atomic_number must be an integer, got {atomic_number!r}"
        raise ValueError(msg)
    z = int(atomic_number)
    if z not in _KOSEKI_TABLE:
        msg = (
            f"Koseki effective nuclear charges cover Z=1..36, got Z={z}. "
            "Pass effective_charges='nuclear' or an explicit per-atom sequence instead."
        )
        raise ValueError(msg)
    return _KOSEKI_TABLE[z]


def _resolve_effective_charges(
    system: MolecularSystem,
    effective_charges: Literal["koseki", "nuclear"] | Sequence[float] | np.ndarray,
) -> np.ndarray:
    if isinstance(effective_charges, str):
        key = effective_charges.strip().lower()
        if key == "koseki":
            return np.asarray(
                [koseki_effective_charge(z) for z in system.atomic_numbers],
                dtype=np.float64,
            )
        if key == "nuclear":
            return np.asarray(system.atomic_numbers, dtype=np.float64)
        msg = (
            "effective_charges string must be 'koseki' or 'nuclear', "
            f"got {effective_charges!r}"
        )
        raise ValueError(msg)
    if isinstance(effective_charges, bytes):
        msg = "effective_charges must be 'koseki', 'nuclear', or a numeric sequence, not bytes"
        raise ValueError(msg)
    z_arr = _as_real_f64_contiguous(np.asarray(effective_charges), "effective_charges")
    if z_arr.ndim != 1 or z_arr.shape[0] != system.n_atoms:
        msg = (
            f"effective_charges must have shape ({system.n_atoms},), "
            f"got {z_arr.shape}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(z_arr)) or bool(np.any(z_arr < 0.0)):
        msg = "effective_charges must contain finite nonnegative values"
        raise ValueError(msg)
    return z_arr


@lru_cache(maxsize=64)
def _tuv_shift_indices(l_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return index arrays mapping ``(t, u, v)`` in ``l_max`` to ``+e_x/+e_y/+e_z``."""

    triples = _tuv_list(l_max)
    dst_map = _tuv_index_map(l_max + 1)
    n_src = len(triples)
    sx = np.empty(n_src, dtype=np.intp)
    sy = np.empty(n_src, dtype=np.intp)
    sz = np.empty(n_src, dtype=np.intp)
    for idx, (t, u, v) in enumerate(triples):
        sx[idx] = dst_map[(t + 1, u, v)]
        sy[idx] = dst_map[(t, u + 1, v)]
        sz[idx] = dst_map[(t, u, v + 1)]
    sx.setflags(write=False)
    sy.setflags(write=False)
    sz.setflags(write=False)
    return sx, sy, sz


def compute_soc_1e_integrals(
    system: MolecularSystem,
    basis: BasisSet,
    *,
    effective_charges: Literal["koseki", "nuclear"] | Sequence[float] | np.ndarray = "koseki",
) -> np.ndarray:
    """Compute exact AO one-electron Breit-Pauli spin-orbit integral matrices.

    Evaluates the three real antisymmetric AO spatial matrices ``h_SO_real[k]``
    for ``k in (x, y, z)`` in Hartree:

        h_SO_real[k, mu, nu] = (alpha_fs^2 / 2) * sum_A Z_eff(A)
            * <mu | ((r - R_A) x nabla)_k / |r - R_A|^3 | nu>

    The Hermitian one-electron spatial spin-orbit operator is related by a
    factor of ``-i``, namely ``h_SO^(k) = -i * h_SO_real[k]``, so the full
    one-electron Breit-Pauli spin-orbit Hamiltonian is:

        H_SO = sum_i sum_k (-i * h_SO_real[k](i)) * s_k(i)

    with ``s_k = sigma_k / 2`` and ``alpha_fs = FINE_STRUCTURE_ALPHA``. Using
    integration by parts on ``(r - R_A) / |r - R_A|^3 = -nabla(1 / |r - R_A|)``,
    each cyclic component ``(i, j, k)`` reduces analytically to:

        <mu | ((r - R_A) x nabla)_k / |r - R_A|^3 | nu>
            = <d_i mu | 1/|r - R_A| | d_j nu> - <d_j mu | 1/|r - R_A| | d_i nu>

    which is evaluated exactly via McMurchie-Davidson Hermite expansion without
    numerical quadrature. For ``effective_charges="nuclear"``, the unscaled
    matrix ``h_SO_real / (alpha_fs^2 / 2)`` equals ``-mol.intor("int1e_pnucxp")``
    in PySCF conventions.

    Args:
        system: Validated `MolecularSystem` providing nuclear coordinates in
            Bohr and atomic numbers.
        basis: Orbital `BasisSet` bound to ``system``.
        effective_charges: Effective nuclear charge model. Use ``"koseki"``
            (default) for Koseki-Schmidt-Gordon screened charges (``Z = 1..36``),
            ``"nuclear"`` for bare nuclear charges ``Z_A``, or a custom
            length-``n_atoms`` sequence of nonnegative effective charges. The
            values for K, Ca, and Sc to Kr are unverified. See
            `koseki_effective_charge`.

    Returns:
        Contiguous float64 array of shape ``(3, n_ao, n_ao)`` in Hartree,
        strictly antisymmetric on the last two axes (``M[k] == -M[k].T``).

    Raises:
        ValueError: If ``system``, ``basis``, or ``effective_charges`` is
            invalid, or if intermediate integral evaluations are non-finite.
    """

    _validate_basis_matches_system(system, basis, "basis")
    z_arr = _resolve_effective_charges(system, effective_charges)

    subs = _expand_basis_grad(basis)
    n_ao = basis.n_ao
    out = np.zeros((3, n_ao, n_ao), dtype=np.float64)
    positions_bohr = system.positions_bohr
    n_atoms = z_arr.shape[0]
    buckets = _group_shell_pairs_by_l_grad(subs)

    for (l_a, l_b), pairs in buckets.items():
        l_ab = l_a + l_b
        l_r = l_ab + 2
        n_tuv1 = _tuv_count(l_ab + 1)
        n_tuv2 = _tuv_count(l_r)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        shift_x, shift_y, shift_z = _tuv_shift_indices(l_ab + 1)

        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        bytes_per_pp = max(
            1,
            24 * n_tuv2 * max(1, n_atoms) + 48 * n_ca * n_cb * n_tuv1,
        )
        max_pp = max(1, _SOC_SCRATCH_CAP_BYTES // bytes_per_pp)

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

            (
                kept,
                starts,
                alpha_all,
                beta_all,
                p,
                p_pos,
                pa,
                pb,
                k_ab,
                c_ab,
            ) = _collect_ao_pair_batch_grad(
                subs,
                chunk_pairs,
                l_a,
                l_b,
                screen_tol=0.0,
            )
            if not kept:
                continue

            n_p = p.shape[0]
            _, e_3d_ds, mask_bra = _build_pair_e3d_and_grad_small(
                l_a,
                l_b,
                alpha_all,
                beta_all,
                p,
                pa,
                pb,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )

            # Accumulate +Z_eff(A) * R^0_{tuv}(p, P - R_A) up to total degree l_a + l_b + 2.
            r_nuc = np.zeros((n_tuv2, n_p), dtype=np.float64)
            atom_chunk = max(1, _SOC_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv2 * n_p))
            for a0 in range(0, n_atoms, atom_chunk):
                a1 = min(n_atoms, a0 + atom_chunk)
                ba = a1 - a0
                disp = (p_pos[:, None, :] - positions_bohr[None, a0:a1, :]).reshape(n_p * ba, 3)
                rho = np.repeat(p, ba)
                r_blk = _coulomb_r_tensor(l_r, rho, disp).reshape(n_tuv2, n_p, ba)
                r_nuc += np.tensordot(r_blk, z_arr[a0:a1], axes=([2], [0]))

            with np.errstate(**_IGNORE_FP):
                # On mask_bra (alpha <= beta), e_3d_ds holds d/dA = -d/dr_bra, giving
                # +[e_3d_ds[i] . R_{+e_j} - e_3d_ds[j] . R_{+e_i}]. On mask_ket, e_3d_ds
                # holds d/dB = -d/dr_ket, which flips the overall sign via the product rule.
                side_sign = np.where(mask_bra, 1.0, -1.0)
                pref = (_SOC_PREFACTOR * (2.0 * math.pi) / p) * k_ab * c_ab * side_sign
                r_nuc *= pref[None, :]

                rx = np.ascontiguousarray(r_nuc[shift_x].T)
                ry = np.ascontiguousarray(r_nuc[shift_y].T)
                rz = np.ascontiguousarray(r_nuc[shift_z].T)

                ex_ds, ey_ds, ez_ds = e_3d_ds[0], e_3d_ds[1], e_3d_ds[2]
                # Cyclic (i, j, k): x -> (y, z), y -> (z, x), z -> (x, y).
                soc_x = np.einsum("pmt,pt->pm", ey_ds, rz) - np.einsum("pmt,pt->pm", ez_ds, ry)
                soc_y = np.einsum("pmt,pt->pm", ez_ds, rx) - np.einsum("pmt,pt->pm", ex_ds, rz)
                soc_z = np.einsum("pmt,pt->pm", ex_ds, ry) - np.einsum("pmt,pt->pm", ey_ds, rx)

                soc_prim = np.stack((soc_x, soc_y, soc_z), axis=1).reshape(n_p, 3, n_fa, n_fb)
                soc_shell = np.add.reduceat(soc_prim, starts, axis=0)

            for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                sa, sb = subs[ia_sh], subs[ib_sh]
                blk = soc_shell[k_sp]
                out[:, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
                if ia_sh != ib_sh:
                    out[:, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] = -blk.transpose(
                        0, 2, 1
                    )

    res = np.ascontiguousarray(0.5 * (out - out.transpose(0, 2, 1)), dtype=np.float64)
    _check_finite_array(res, "soc_1e")
    return res


@dataclass(frozen=True)
class SOCResult:
    """Spin-orbit coupling matrix elements between a singlet state and triplet manifold.

    Spherical triplet sublevel matrix elements are ordered ``M_s = (-1, 0, +1)``
    using standard Condon-Shortley ladder phases for the triplet manifold. The
    Cartesian components correspond to the zero-field spin states
    ``(|T_x>, |T_y>, |T_z>)`` and satisfy
    ``rms_cm_inv == sqrt(sum |elements_cm_inv|^2) == sqrt(sum |cartesian_cm_inv|^2)``.

    Attributes:
        elements_hartree: Read-only complex128 array of shape ``(3,)`` holding
            ``<S | H_SO | T(M_s)>`` in Hartree for ``M_s = (-1, 0, +1)``.
        elements_cm_inv: Read-only complex128 array of shape ``(3,)`` holding
            ``<S | H_SO | T(M_s)>`` in inverse centimeters for
            ``M_s = (-1, 0, +1)``.
        cartesian_cm_inv: Read-only complex128 array of shape ``(3,)`` holding
            Cartesian components ``(<S|H_SO|T_x>, <S|H_SO|T_y>, <S|H_SO|T_z>)``
            in inverse centimeters.
        rms_hartree: Rotationally invariant Frobenius norm
            ``sqrt(sum_{M_s} |<S | H_SO | T(M_s)>|^2)`` in Hartree.
        rms_cm_inv: Rotationally invariant coupling magnitude in inverse
            centimeters (``rms_hartree * HARTREE_TO_CM_INV``).
    """

    elements_hartree: np.ndarray
    elements_cm_inv: np.ndarray
    cartesian_cm_inv: np.ndarray
    rms_hartree: float
    rms_cm_inv: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SOCResult):
            return NotImplemented
        return (
            self.rms_hartree == other.rms_hartree
            and self.rms_cm_inv == other.rms_cm_inv
            and np.array_equal(self.elements_hartree, other.elements_hartree)
            and np.array_equal(self.elements_cm_inv, other.elements_cm_inv)
            and np.array_equal(self.cartesian_cm_inv, other.cartesian_cm_inv)
        )


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


def _validate_mo_and_soc_inputs(
    mo_coefficients: np.ndarray,
    n_occ: int,
    soc_integrals: np.ndarray,
    *,
    n_frozen: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    c_mo = _as_real_f64_contiguous(mo_coefficients, "mo_coefficients")
    if c_mo.ndim != 2 or c_mo.shape[0] < 1 or c_mo.shape[1] < 1:
        msg = f"mo_coefficients must be a nonempty 2D array, got shape {c_mo.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(c_mo)):
        msg = "mo_coefficients must contain only finite values"
        raise ValueError(msg)
    n_ao, n_mo = c_mo.shape

    n_occ_i = _require_nonneg_int(n_occ, "n_occ")
    n_frz_i = _require_nonneg_int(n_frozen, "n_frozen")
    if n_occ_i < 1 or n_occ_i >= n_mo:
        msg = f"n_occ ({n_occ_i}) must satisfy 1 <= n_occ < n_mo ({n_mo})"
        raise ValueError(msg)
    if n_frz_i >= n_occ_i:
        msg = f"n_frozen ({n_frz_i}) must be strictly less than n_occ ({n_occ_i})"
        raise ValueError(msg)

    soc = _as_real_f64_contiguous(soc_integrals, "soc_integrals")
    if soc.shape != (3, n_ao, n_ao):
        msg = f"soc_integrals must have shape (3, {n_ao}, {n_ao}), got {soc.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(soc)):
        msg = "soc_integrals must contain only finite values"
        raise ValueError(msg)
    with np.errstate(**_IGNORE_FP):
        scale = max(1.0, float(np.max(np.abs(soc))))
        asym = float(np.max(np.abs(soc + soc.transpose(0, 2, 1))))
    if not np.isfinite(asym) or asym > _SOC_ANTISYM_TOL * scale:
        msg = (
            "soc_integrals must be antisymmetric on its last two axes "
            f"(max |M + M^T| = {asym:.3e})"
        )
        raise ValueError(msg)

    c_occ_act = np.ascontiguousarray(c_mo[:, n_frz_i:n_occ_i], dtype=np.float64)
    c_virt = np.ascontiguousarray(c_mo[:, n_occ_i:], dtype=np.float64)
    return c_occ_act, c_virt, soc, n_occ_i - n_frz_i, n_mo - n_occ_i


def _validate_amplitude(
    amplitude: np.ndarray,
    name: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    arr = _as_real_f64_contiguous(amplitude, name)
    if arr.shape != expected_shape:
        msg = f"{name} must have shape {expected_shape}, got {arr.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(arr)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    return arr


def _build_soc_result(cartesian_hartree: np.ndarray) -> SOCResult:
    """Assemble spherical ``M_s = (-1, 0, +1)`` elements and RMS norm from Cartesian vector."""

    vx, vy, vz = cartesian_hartree[0], cartesian_hartree[1], cartesian_hartree[2]
    elem_ha = np.array(
        [
            _INV_SQRT2 * (vx - 1j * vy),
            vz,
            -_INV_SQRT2 * (vx + 1j * vy),
        ],
        dtype=np.complex128,
    )
    elem_cm = elem_ha * HARTREE_TO_CM_INV
    cart_cm = np.array(cartesian_hartree * HARTREE_TO_CM_INV, dtype=np.complex128, copy=True)
    rms_ha = float(np.sqrt(np.sum(np.abs(elem_ha) ** 2)))
    rms_cm = float(rms_ha * HARTREE_TO_CM_INV)

    elem_ha.setflags(write=False)
    elem_cm.setflags(write=False)
    cart_cm.setflags(write=False)
    return SOCResult(
        elements_hartree=elem_ha,
        elements_cm_inv=elem_cm,
        cartesian_cm_inv=cart_cm,
        rms_hartree=rms_ha,
        rms_cm_inv=rms_cm,
    )


def compute_cis_soc(
    mo_coefficients: np.ndarray,
    n_occ: int,
    singlet_amplitude: np.ndarray,
    triplet_amplitude: np.ndarray,
    soc_integrals: np.ndarray,
    *,
    n_frozen: int = 0,
) -> SOCResult:
    """Compute exact singlet-triplet spin-orbit coupling between excited CIS/ADC(2) states.

    Evaluates ``<S_m | H_SO | T_n(M_s)>`` for ``M_s in (-1, 0, +1)`` using the
    exact Slater-Condon rules for spin-adapted singly excited wavefunctions:

        |S_m>     = (1 / sqrt(2)) sum_{i,a} X_{ia} (a_{a,a}^+ a_{i,a} + a_{a,b}^+ a_{i,b}) |S_0>
        |T_n(0)>  = (1 / sqrt(2)) sum_{j,b} Y_{jb} (a_{b,a}^+ a_{j,a} - a_{b,b}^+ a_{j,b}) |S_0>
        |T_n(+1)> = -sum_{j,b} Y_{jb} a_{b,a}^+ a_{j,b} |S_0>
        |T_n(-1)> = +sum_{j,b} Y_{jb} a_{b,b}^+ a_{j,a} |S_0>

    With ``h_SO^(k) = -i * L^(k)`` in the MO basis (where ``L^(k)`` is real and
    antisymmetric), the Cartesian coupling vector in Hartree is:

        V_k = (-i / 2) * (sum_{i,a,b} X_{ia} L_{ab}^{(k)} Y_{ib}
                        - sum_{i,j,a} X_{ia} L_{ji}^{(k)} Y_{ja})

    and the spherical triplet sublevel couplings are ``+(V_x - i*V_y)/sqrt(2)``,
    ``V_z``, and ``-(V_x + i*V_y)/sqrt(2)`` for ``M_s = (-1, 0, +1)``.

    Args:
        mo_coefficients: Real MO coefficient matrix of shape ``(n_ao, n_mo)``.
        n_occ: Total number of doubly occupied spatial orbitals in the closed-shell
            reference determinant.
        singlet_amplitude: Singlet singles amplitude matrix ``X_S`` of shape
            ``(n_occ - n_frozen, n_mo - n_occ)`` (typically unit Frobenius norm
            for CIS/TDA or singles block for ADC(2)).
        triplet_amplitude: Triplet singles amplitude matrix ``X_T`` of shape
            ``(n_occ - n_frozen, n_mo - n_occ)``.
        soc_integrals: Real antisymmetric AO spin-orbit matrices of shape
            ``(3, n_ao, n_ao)`` in Hartree returned by `compute_soc_1e_integrals`.
        n_frozen: Number of frozen core spatial orbitals excluded from the
            amplitude occupied axis. Defaults to ``0``.

    Returns:
        `SOCResult` containing ``M_s = (-1, 0, +1)`` matrix elements, Cartesian
        components, and the rotationally invariant RMS coupling magnitude.

    Raises:
        ValueError: If array shapes, orbital counts, antisymmetry, or finiteness
            checks fail.
    """

    c_occ_act, c_virt, soc, n_occ_act, n_virt = _validate_mo_and_soc_inputs(
        mo_coefficients,
        n_occ,
        soc_integrals,
        n_frozen=n_frozen,
    )
    x_s = _validate_amplitude(singlet_amplitude, "singlet_amplitude", (n_occ_act, n_virt))
    x_t = _validate_amplitude(triplet_amplitude, "triplet_amplitude", (n_occ_act, n_virt))

    # Build particle-particle and hole-hole transition contractions once across k.
    # vv_dens[a, b] = sum_i X_S[i, a] * X_T[i, b]
    # oo_dens[i, j] = sum_a X_S[i, a] * X_T[j, a]
    vv_dens = x_s.T @ x_t
    oo_dens = x_s @ x_t.T

    cart_ha = np.empty(3, dtype=np.complex128)
    for k in range(3):
        l_ao = soc[k]
        l_vv = c_virt.T @ l_ao @ c_virt
        l_oo = c_occ_act.T @ l_ao @ c_occ_act
        # sum_{a,b} vv_dens[a, b] * L_vv[a, b] - sum_{i,j} oo_dens[i, j] * L_oo[j, i]
        part_term = float(np.sum(vv_dens * l_vv))
        hole_term = float(np.sum(oo_dens * l_oo.T))
        cart_ha[k] = -0.5j * (part_term - hole_term)

    return _build_soc_result(cart_ha)


def compute_s0_triplet_soc(
    mo_coefficients: np.ndarray,
    n_occ: int,
    triplet_amplitude: np.ndarray,
    soc_integrals: np.ndarray,
    *,
    n_frozen: int = 0,
) -> SOCResult:
    """Compute exact ground-state to triplet spin-orbit coupling ``<S_0 | H_SO | T_n>``.

    Evaluates ``<S_0 | H_SO | T_n(M_s)>`` for ``M_s in (-1, 0, +1)`` between
    the closed-shell RHF reference determinant ``|S_0>`` and a spin-adapted
    singly excited triplet state ``|T_n(M_s)>``. With ``h_SO^(k) = -i * L^(k)``
    in the MO basis, the Cartesian coupling vector in Hartree is:

        V_k = (-i / sqrt(2)) * sum_{j,b} L_{jb}^{(k)} Y_{jb}

    Args:
        mo_coefficients: Real MO coefficient matrix of shape ``(n_ao, n_mo)``.
        n_occ: Total number of doubly occupied spatial orbitals in ``|S_0>``.
        triplet_amplitude: Triplet singles amplitude matrix ``X_T`` of shape
            ``(n_occ - n_frozen, n_mo - n_occ)``.
        soc_integrals: Real antisymmetric AO spin-orbit matrices of shape
            ``(3, n_ao, n_ao)`` in Hartree returned by `compute_soc_1e_integrals`.
        n_frozen: Number of frozen core spatial orbitals excluded from the
            amplitude occupied axis. Defaults to ``0``.

    Returns:
        `SOCResult` containing ``M_s = (-1, 0, +1)`` matrix elements, Cartesian
        components, and the rotationally invariant RMS coupling magnitude.

    Raises:
        ValueError: If array shapes, orbital counts, antisymmetry, or finiteness
            checks fail.
    """

    c_occ_act, c_virt, soc, n_occ_act, n_virt = _validate_mo_and_soc_inputs(
        mo_coefficients,
        n_occ,
        soc_integrals,
        n_frozen=n_frozen,
    )
    x_t = _validate_amplitude(triplet_amplitude, "triplet_amplitude", (n_occ_act, n_virt))

    cart_ha = np.empty(3, dtype=np.complex128)
    for k in range(3):
        l_ov = c_occ_act.T @ soc[k] @ c_virt
        cart_ha[k] = (-1j * _INV_SQRT2) * float(np.sum(l_ov * x_t))

    return _build_soc_result(cart_ha)


def compute_excited_soc(
    system: MolecularSystem,
    basis: BasisSet,
    rhf_result: RHFResult,
    singlet_amplitude: np.ndarray | None,
    triplet_amplitude: np.ndarray,
    *,
    effective_charges: Literal["koseki", "nuclear"] | Sequence[float] | np.ndarray = "koseki",
    n_frozen: int = 0,
    soc_integrals: np.ndarray | None = None,
    excitation_energies: Sequence[float] | np.ndarray | None = None,
) -> SOCResult:
    """Compute singlet-triplet SOC directly from geometry, basis, RHF result, and amplitudes.

    Pass ``singlet_amplitude=None`` to evaluate ground-state to triplet
    coupling ``<S_0 | H_SO | T_n>``, or pass a singlet amplitude array ``X_S``
    to evaluate excited singlet-triplet coupling ``<S_m | H_SO | T_n>``.
    Supply precomputed ``soc_integrals`` to amortize AO integral evaluation
    across multiple state pairs.

    Args:
        system: Validated `MolecularSystem` in Bohr.
        basis: Orbital `BasisSet` bound to ``system``.
        rhf_result: Converged `RHFResult` supplying canonical MO coefficients
            and occupied orbital count.
        singlet_amplitude: Optional singlet amplitude matrix of shape
            ``(n_occ - n_frozen, n_virt)``. When ``None``, evaluates
            ``<S_0 | H_SO | T_n>``.
        triplet_amplitude: Triplet amplitude matrix of shape
            ``(n_occ - n_frozen, n_virt)``.
        effective_charges: Effective nuclear charge model forwarded to
            `compute_soc_1e_integrals` when ``soc_integrals`` is ``None``.
            Defaults to ``"koseki"``.
        n_frozen: Number of frozen core orbitals excluded from amplitudes.
            Defaults to ``0``.
        soc_integrals: Optional precomputed ``(3, n_ao, n_ao)`` AO spin-orbit
            matrices in Hartree.
        excitation_energies: Optional excitation energies in Hartree of all roots
            that were solved with the amplitudes, singlets and triplets together.
            Every value must be above ``1e-6``, because the coupling is only
            meaningful for states above the RHF reference. Bare amplitudes do not
            carry this information. `run_ri_cis` and `run_ri_tda` already refuse
            such a reference, so pass the energies when the amplitudes come from
            ``allow_unstable_reference=True`` or from another program.

    Returns:
        `SOCResult` for the requested singlet-triplet pair.

    Raises:
        ValueError: If ``rhf_result`` is unconverged or belongs to another geometry or
            basis, if ``system``, ``basis``, ``soc_integrals``, or amplitudes fail
            validation, or if ``excitation_energies`` contains a state that is not
            above the reference.
    """

    if not isinstance(rhf_result, RHFResult):
        msg = f"rhf_result must be an RHFResult, got {type(rhf_result).__name__}"
        raise ValueError(msg)
    if not rhf_result.converged:
        msg = "compute_excited_soc requires a converged RHFResult"
        raise ValueError(msg)
    if excitation_energies is not None:
        energies = _as_real_f64_contiguous(excitation_energies, "excitation_energies")
        if energies.ndim != 1 or energies.size == 0 or not np.all(np.isfinite(energies)):
            msg = (
                "excitation_energies must be a nonempty finite 1D array, "
                f"got shape {energies.shape}"
            )
            raise ValueError(msg)
        require_stable_reference(energies, "compute_excited_soc", "RHF", can_allow=False)
    _validate_basis_matches_system(system, basis, "basis")
    if rhf_result.mo_coefficients.shape[0] != basis.n_ao:
        msg = (
            f"rhf_result AO dimension ({rhf_result.mo_coefficients.shape[0]}) "
            f"does not match basis.n_ao ({basis.n_ao})"
        )
        raise ValueError(msg)
    # Point charges are not an argument here, so an embedded state is accepted as it is.
    validate_rhf_identity(rhf_result, system=system, basis=basis, check_embedding=False)
    if soc_integrals is None:
        h_so = compute_soc_1e_integrals(
            system,
            basis,
            effective_charges=effective_charges,
        )
    else:
        h_so = soc_integrals

    if singlet_amplitude is None:
        return compute_s0_triplet_soc(
            rhf_result.mo_coefficients,
            rhf_result.n_occ,
            triplet_amplitude,
            h_so,
            n_frozen=n_frozen,
        )
    return compute_cis_soc(
        rhf_result.mo_coefficients,
        rhf_result.n_occ,
        singlet_amplitude,
        triplet_amplitude,
        h_so,
        n_frozen=n_frozen,
    )
