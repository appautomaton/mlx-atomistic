"""Density-fitted molecular Kohn-Sham DFT solvers (RKS and UKS) with hybrid exchange."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mlx_atomistic.qc.scf_guess import SCFGuess

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._backend import bounded_qc_allocator
from mlx_atomistic.qc._diis import PulayDIIS
from mlx_atomistic.qc._dispatch import plan_exchange, resident_factor_bytes
from mlx_atomistic.qc._gto_kernels import (
    _ERI2C_SCRATCH_CAP_BYTES,
    _ERI3C_SCRATCH_CAP_BYTES,
    _IGNORE_FP,
    _TWO_PI_5_2,
    _ao_indices_for_shell_chunk,
    _aux_screening_log_scale,
    _build_pair_e3d,
    _check_finite_array,
    _collect_ao_pair_batch,
    _coulomb_r_tensor,
    _expand_basis,
    _group_aux_by_l,
    _group_shell_pairs_by_l,
    _shell_slice_chunks,
    _tuv_add_table,
    _tuv_count,
    _tuv_index_map,
)
from mlx_atomistic.qc._ks_identity import KSModel
from mlx_atomistic.qc._spherical import cart_exponents, cart_to_sph_matrix, n_cart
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
    _validate_scf_guess,
    compute_core_hamiltonian_fingerprint,
    compute_electronic_embedding_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet, default_aux_basis, load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_array,
    _as_real_f64_contiguous,
    _check_chunked_finite_and_symmetric,
    _contiguous_ri_factor,
    _scf_eri_precision,
    _validate_basis_matches_system,
    build_ri_integrals,
)
from mlx_atomistic.qc.mol_grids import (
    _AO_CACHE_BUDGET_BYTES,
    GridLevel,
    MolecularGrid,
    _GridAOPlan,
    _plan_grid_ao_cache,
    build_molecular_grid,
)
from mlx_atomistic.qc.mol_xc import (
    FunctionalSpec,
    GridBackend,
    build_vxc_matrix,
    build_vxc_matrix_uks,
    resolve_functional,
    resolve_grid_backend,
)
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import (
    RHFConfig,
    _build_exchange_half,
    _build_exchange_half_from_density,
    _build_exchange_half_from_density_ozaki,
    _validate_initial_density,
)
from mlx_atomistic.qc.uhf import (
    UHFConfig,
    _build_spin_exchange_from_density,
    _build_spin_exchange_from_density_ozaki,
    _build_spin_exchange_from_mo,
    _build_spin_exchange_from_mo_ozaki,
    _compute_spin_diagnostics,
    _diagonalize_spin_fock,
    _initial_guess,
    _JointUHFDIIS,
    _validate_initial_density_pair,
)

KSBackend = Literal["auto", "cpu", "ozaki", "mlx_fp32"]
KSResolvedBackend = Literal["cpu", "ozaki", "mlx_fp32"]

__all__ = [
    "KSBackend",
    "KSResolvedBackend",
    "RKSConfig",
    "RKSResult",
    "UKSConfig",
    "UKSResult",
    "build_lr_exchange_matrix",
    "build_ri_b_lr_tensor",
    "compute_eri_2c_lr",
    "compute_eri_3c_lr",
    "run_ri_rks",
    "run_ri_uks",
    "run_rks",
    "run_uks",
]

_KS_HOST_BUFFER_CAP_BYTES = 128 << 20
_KS_GPU_FP32_SLAB_CAP_BYTES = 256 << 20
_KS_GPU_FP32_RESIDENT_CAP_BYTES = 512 << 20

# Softened check for PBE correlation. A correct state moves far less than half an electron.
_SOFT_CHECK_DENSITY_FLOOR = 1e-4
_SOFT_CHECK_MOVED_ELECTRONS = 0.5
_SOFT_CHECK_ENERGY_MARGIN_HA = 1e-6
_RESTART_SPIN_CONTAMINATION = 0.5
# Largest change of the potential in one more SCF step. FP32 noise in ordinary molecules
# reaches about 1e-5 Ha.
_VXC_CONSISTENCY_TOL_HA = 1e-7
_VXC_CONSISTENCY_TOL_FP32_HA = 1e-4
_SYMMETRY_TOL = 1e-10
# Largest distance of an occupation number from 0 or 1 in the density of a determinant.
_OCCUPATION_TOL = 1e-10
# How much lower a state with moved electrons must be to replace a stationary one. The grid
# separates the equivalent orientations of an open-shell atom by about 1e-5 Ha.
_MOVED_ENERGY_MARGIN_HA = 1e-4


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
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


def _require_nonneg_float(value: object, name: str) -> float:
    out = _require_finite_real(value, name)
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


def _attenuated_rho_and_scale(
    rho: np.ndarray,
    omega: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rho_eff, theta)`` for ``erf(omega * r12) / r12`` without overflow."""

    with np.errstate(**_IGNORE_FP):
        denom = np.hypot(np.sqrt(rho), omega)
        theta = omega / denom
        rho_eff = rho * (theta * theta)
    return rho_eff, theta


def compute_eri_2c_lr(aux_basis: BasisSet, omega: float) -> np.ndarray:
    """Compute the two-center range-separated Coulomb metric ``(P | erf(w r12)/r12 | Q)``.

    Uses the exact Gaussian range-separation identity on McMurchie-Davidson
    Hermite primitives, replacing reduced pair exponent ``rho`` by
    ``rho_eff = rho * omega^2 / (rho + omega^2)`` and scaling the Coulomb
    auxiliary integral by ``omega / sqrt(rho + omega^2)``.

    Args:
        aux_basis: Auxiliary `BasisSet` instance.
        omega: Nonnegative range-separation parameter in inverse Bohr. Returns
            a zero matrix when ``omega == 0.0``.

    Returns:
        Contiguous symmetric float64 matrix of shape ``(n_aux, n_aux)``.

    Raises:
        ValueError: If ``aux_basis`` is not a `BasisSet`, ``omega`` is
            negative or non-finite, or intermediate values overflow.
    """

    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    w_val = _require_nonneg_float(omega, "omega")
    n_aux = aux_basis.n_ao
    out = np.zeros((n_aux, n_aux), dtype=np.float64)
    if w_val == 0.0:
        return out

    subs = _expand_basis(aux_basis)
    groups = _group_aux_by_l(subs, spherical=aux_basis.spherical)

    for gi_idx, gp in enumerate(groups):
        lp = gp.ang
        n_fp = gp.n_func
        for gj_idx in range(gi_idx, len(groups)):
            gq = groups[gj_idx]
            lq = gq.ang
            n_fq = gq.n_func
            l_tot = lp + lq
            n_tuv_tot = _tuv_count(l_tot)

            if aux_basis.spherical:
                r_g_elems = n_cart(lp) * n_cart(lq)
            else:
                r_g_elems = _tuv_count(lp) * _tuv_count(lq) + n_fp * _tuv_count(lq)
            bytes_per_pair = max(1, 24 * n_tuv_tot + 16 * r_g_elems)
            max_pairs = max(1, _ERI2C_SCRATCH_CAP_BYTES // bytes_per_pair)
            side = max(1, int(math.sqrt(max_pairs)))
            p_chunks = _shell_slice_chunks(gp.prim_starts, gp.exponents.size, side)
            q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, side)

            if aux_basis.spherical:
                c_p = cart_to_sph_matrix(lp)
                c_q = cart_to_sph_matrix(lq)
                p_exps = cart_exponents(lp)
                q_exps = cart_exponents(lq)
                tot_map = _tuv_index_map(l_tot)
                add_idx = np.empty((len(p_exps), len(q_exps)), dtype=np.intp)
                for ip, (tp, up, vp) in enumerate(p_exps):
                    for iq, (tq, uq, vq) in enumerate(q_exps):
                        add_idx[ip, iq] = tot_map[(tp + tq, up + uq, vp + vq)]
                assert gp.sph_scale_bra is not None and gq.sph_scale_ket is not None
            else:
                add_idx = _tuv_add_table(lp, lq, ket_exact_deg=False)
                assert gp.cart_h_bra is not None and gq.cart_h_ket is not None

            for p_sh0, p_sh1, pp0, pp1 in p_chunks:
                n_pp = pp1 - pp0
                n_psh = p_sh1 - p_sh0
                p_rel_starts = gp.prim_starts[p_sh0:p_sh1] - pp0
                p_ao_idx = _ao_indices_for_shell_chunk(gp.ao_starts[p_sh0:p_sh1], n_fp)
                exp_p = gp.exponents[pp0:pp1]
                cen_p = gp.centers[pp0:pp1]

                for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                    if gi_idx == gj_idx and q_sh1 <= p_sh0:
                        continue
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    alpha = exp_p[:, None]
                    beta = exp_q[None, :]
                    with np.errstate(**_IGNORE_FP):
                        p_sum = alpha + beta
                        rho = (alpha / p_sum) * beta
                        rho_eff, theta = _attenuated_rho_and_scale(rho, w_val)
                        pref = (_TWO_PI_5_2 * theta) / (alpha * beta * np.sqrt(p_sum))
                    if (
                        not np.all(np.isfinite(p_sum))
                        or not np.all(np.isfinite(rho_eff))
                        or not np.all(np.isfinite(pref))
                    ):
                        msg = "range-separated two-center ERI prefactor overflowed"
                        raise ValueError(msg)
                    disp = (cen_p[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho_eff.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )

                    with np.errstate(**_IGNORE_FP):
                        if aux_basis.spherical:
                            assert gp.sph_scale_bra is not None and gq.sph_scale_ket is not None
                            scale = (
                                pref
                                * gp.sph_scale_bra[pp0:pp1, None]
                                * gq.sph_scale_ket[None, qp0:qp1]
                            )
                            r_tot *= scale[None, :, :]
                            r_g = r_tot[add_idx]
                            if lp >= 2:
                                r_g = np.tensordot(c_p, r_g, axes=([1], [0]))
                            if lq >= 2:
                                r_g = np.tensordot(c_q, r_g, axes=([1], [1])).transpose(1, 0, 2, 3)
                            j_blk = np.add.reduceat(r_g, p_rel_starts, axis=2)
                            j_blk = np.add.reduceat(j_blk, q_rel_starts, axis=3)
                        else:
                            assert gp.cart_h_bra is not None and gq.cart_h_ket is not None
                            r_tot *= pref[None, :, :]
                            r_g = r_tot[add_idx]
                            hp = gp.cart_h_bra[pp0:pp1]
                            hq = gq.cart_h_ket[qp0:qp1]
                            tmp = np.einsum("pmk,klpq->mlpq", hp, r_g)
                            j_prim = np.einsum("qnl,mlpq->mnpq", hq, tmp)
                            j_blk = np.add.reduceat(j_prim, p_rel_starts, axis=2)
                            j_blk = np.add.reduceat(j_blk, q_rel_starts, axis=3)

                    mat = j_blk.transpose(2, 0, 3, 1).reshape(n_psh * n_fp, n_qsh * n_fq)
                    out[np.ix_(p_ao_idx, q_ao_idx)] = mat
                    if gi_idx != gj_idx or p_sh0 != q_sh0:
                        out[np.ix_(q_ao_idx, p_ao_idx)] = mat.T

    res = np.ascontiguousarray(0.5 * out + 0.5 * out.T, dtype=np.float64)
    _check_finite_array(res, "eri_2c_lr")
    return res


def compute_eri_3c_lr(
    basis: BasisSet,
    aux_basis: BasisSet,
    omega: float,
    *,
    pair_screen_tol: float = 1e-15,
) -> np.ndarray:
    """Compute the three-center range-separated ERI tensor ``(P | erf(w r12)/r12 | mu nu)``.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        omega: Nonnegative range-separation parameter in inverse Bohr. Returns
            a zero tensor when ``omega == 0.0``.
        pair_screen_tol: Conservative primitive-pair screening threshold.
            Defaults to ``1e-15``.

    Returns:
        Contiguous float64 tensor of shape ``(n_aux, n_ao, n_ao)`` with
        symmetric ``(n_ao, n_ao)`` slices.

    Raises:
        ValueError: If inputs are invalid or intermediate values overflow.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    w_val = _require_nonneg_float(omega, "omega")
    screen_tol = _require_nonneg_float(pair_screen_tol, "pair_screen_tol")

    n_ao = basis.n_ao
    n_aux = aux_basis.n_ao
    _admission.ensure_workspace(8 * n_aux * n_ao**2)
    out = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    if w_val == 0.0:
        return out

    ao_subs = _expand_basis(basis)
    aux_subs = _expand_basis(aux_basis)
    ao_buckets = _group_shell_pairs_by_l(ao_subs)
    aux_groups = _group_aux_by_l(aux_subs, spherical=aux_basis.spherical)
    log_aux_scale = _aux_screening_log_scale(aux_subs) if screen_tol > 0.0 else 0.0

    for (l_a, l_b), pairs in ao_buckets.items():
        l_ab = l_a + l_b
        n_tuv_ab = _tuv_count(l_ab)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        n_ab = n_fa * n_fb

        kept_all, starts_all, p_all, p_pos_all, pa_all, pb_all, k_all, c_all = (
            _collect_ao_pair_batch(
                ao_subs,
                pairs,
                l_a,
                l_b,
                screen_tol=screen_tol,
                log_aux_scale=log_aux_scale,
            )
        )
        if not kept_all:
            continue

        n_pp_total = p_all.shape[0]
        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        max_pp_e = max(
            1,
            _ERI3C_SCRATCH_CAP_BYTES // max(1, 16 * (n_ca * n_cb + n_ab) * n_tuv_ab),
        )
        ao_chunks = _shell_slice_chunks(starts_all, n_pp_total, min(max_pp_e, 512))

        for sp0, sp1, pp0, pp1 in ao_chunks:
            n_pp = pp1 - pp0
            sp_starts = starts_all[sp0:sp1] - pp0
            chunk_kept = kept_all[sp0:sp1]
            p_c = p_all[pp0:pp1]
            p_pos_c = p_pos_all[pp0:pp1]
            pa_c = pa_all[pp0:pp1]
            pb_c = pb_all[pp0:pp1]
            with np.errstate(**_IGNORE_FP):
                kc_ab = k_all[pp0:pp1] * c_all[pp0:pp1]

            e_3d = _build_pair_e3d(
                l_a,
                l_b,
                p_c,
                pa_c,
                pb_c,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )

            for gq in aux_groups:
                lq = gq.ang
                n_fq = gq.n_func
                l_tot = l_ab + lq
                n_tuv_tot = _tuv_count(l_tot)

                r_g_per_q = (
                    16 * n_tuv_ab * n_cart(lq)
                    if aux_basis.spherical
                    else 8 * n_tuv_ab * _tuv_count(lq)
                )
                bytes_per_q = max(
                    1,
                    (24 * n_tuv_tot + r_g_per_q + 8 * (n_tuv_ab + n_ab) * n_fq) * n_pp,
                )
                max_q = max(1, _ERI3C_SCRATCH_CAP_BYTES // bytes_per_q)
                q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, max_q)

                if aux_basis.spherical:
                    add_idx = _tuv_add_table(l_ab, lq, ket_exact_deg=True)
                    c_q = cart_to_sph_matrix(lq)
                    n_cq = c_q.shape[1]
                    assert gq.sph_scale_ket is not None
                else:
                    add_idx = _tuv_add_table(l_ab, lq, ket_exact_deg=False)
                    assert gq.cart_h_ket is not None

                for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    with np.errstate(**_IGNORE_FP):
                        pq_sum = p_c[:, None] + exp_q[None, :]
                        rho = (p_c[:, None] / pq_sum) * exp_q[None, :]
                        rho_eff, theta = _attenuated_rho_and_scale(rho, w_val)
                        pref = (
                            (_TWO_PI_5_2 * kc_ab[:, None] * theta)
                            / (p_c[:, None] * exp_q[None, :] * np.sqrt(pq_sum))
                        )
                    if (
                        not np.all(np.isfinite(pq_sum))
                        or not np.all(np.isfinite(rho_eff))
                        or not np.all(np.isfinite(pref))
                    ):
                        msg = "range-separated three-center ERI prefactor overflowed"
                        raise ValueError(msg)
                    disp = (p_pos_c[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho_eff.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )

                    with np.errstate(**_IGNORE_FP):
                        if aux_basis.spherical:
                            assert gq.sph_scale_ket is not None
                            r_tot *= (pref * gq.sph_scale_ket[None, qp0:qp1])[None, :, :]
                            r_g = r_tot[add_idx]
                            if lq >= 2:
                                r_g_2d = np.ascontiguousarray(r_g.transpose(1, 0, 2, 3)).reshape(
                                    n_cq, n_tuv_ab * n_pp * n_qp
                                )
                                r_sph = (c_q @ r_g_2d).reshape(n_fq, n_tuv_ab, n_pp, n_qp)
                                r_for_ab = np.ascontiguousarray(
                                    r_sph.transpose(2, 1, 0, 3)
                                ).reshape(n_pp, n_tuv_ab, n_fq * n_qp)
                            else:
                                r_for_ab = np.ascontiguousarray(
                                    r_g.transpose(2, 0, 1, 3)
                                ).reshape(n_pp, n_tuv_ab, n_fq * n_qp)
                        else:
                            assert gq.cart_h_ket is not None
                            r_tot *= pref[None, :, :]
                            r_g = r_tot[add_idx]
                            hq = gq.cart_h_ket[qp0:qp1]
                            r_sph = np.einsum("qmk,tkpq->ptmq", hq, r_g)
                            r_for_ab = np.ascontiguousarray(r_sph).reshape(
                                n_pp, n_tuv_ab, n_fq * n_qp
                            )

                        eri_pp = np.matmul(e_3d, r_for_ab).reshape(n_pp, n_fa, n_fb, n_fq, n_qp)
                        eri_sp = np.add.reduceat(eri_pp, sp_starts, axis=0)
                        if n_qsh < n_qp:
                            eri_sp = np.add.reduceat(eri_sp, q_rel_starts, axis=4)
                        eri_chunk = np.ascontiguousarray(
                            eri_sp.transpose(0, 4, 3, 1, 2).reshape(
                                len(chunk_kept), n_qsh * n_fq, n_fa, n_fb
                            )
                        )

                    for s_i, (ia_sh, ib_sh) in enumerate(chunk_kept):
                        sa = ao_subs[ia_sh]
                        sb = ao_subs[ib_sh]
                        blk = eri_chunk[s_i]
                        if ia_sh == ib_sh:
                            blk = 0.5 * (blk + blk.transpose(0, 2, 1))
                            out[q_ao_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
                        else:
                            out[q_ao_idx, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] = blk
                            out[
                                q_ao_idx,
                                sb.ao_start : sb.ao_stop,
                                sa.ao_start : sa.ao_stop,
                            ] = blk.transpose(0, 2, 1)

    _check_finite_array(out, "eri_3c_lr")
    return out


@_admission.workspace_scope()
def build_ri_b_lr_tensor(
    basis: BasisSet,
    aux_basis: BasisSet,
    omega: float,
    *,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
) -> np.ndarray:
    """Build the range-separated RI factor ``B_lr(omega) = J_lr^{-1/2} (P|erf(w r12)/r12|mu nu)``.

    Factorizes the two-center range-separated metric ``J_2c_lr(omega)`` using
    symmetric eigendecomposition with PSD eigenvalue cutoff ``lindep`` so small
    values of ``omega`` remain numerically stable.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        omega: Nonnegative range-separation parameter in inverse Bohr. Returns
            an empty read-only ``(0, n_ao, n_ao)`` tensor when ``omega == 0.0``
            or when all metric eigenvalues lie at or below ``lindep``.
        lindep: Positive eigenvalue floor for symmetric ``J_2c_lr^{-1/2}``.
            Defaults to ``1e-12``.
        pair_screen_tol: Conservative primitive-pair screening threshold.
            Defaults to ``1e-15``.

    Returns:
        Read-only contiguous float64 tensor of shape ``(n_aux_eff, n_ao, n_ao)``
        with symmetric ``(n_ao, n_ao)`` slices.

    Raises:
        ValueError: If inputs are invalid or ``J_2c_lr`` has significantly
            negative eigenvalues below ``-1e-8``.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    w_val = _require_nonneg_float(omega, "omega")
    lindep_val = _require_nonneg_float(lindep, "lindep")
    screen_tol = _require_nonneg_float(pair_screen_tol, "pair_screen_tol")
    n_ao = basis.n_ao

    if w_val == 0.0:
        empty = np.zeros((0, n_ao, n_ao), dtype=np.float64)
        empty.setflags(write=False)
        return empty

    _admission.ensure_workspace(_memory.ri_build_bytes(n_ao, aux_basis.n_ao))
    j2c_lr = compute_eri_2c_lr(aux_basis, w_val)
    evals, evecs = scipy.linalg.eigh(j2c_lr, check_finite=False)
    if not np.all(np.isfinite(evals)):
        msg = "J_2c_lr eigendecomposition produced non-finite eigenvalues"
        raise ValueError(msg)
    if float(evals[0]) < -1e-8:
        msg = f"J_2c_lr is not positive semidefinite, min eigenvalue = {float(evals[0]):.3e}"
        raise ValueError(msg)

    keep = evals > lindep_val
    if not np.any(keep):
        empty = np.zeros((0, n_ao, n_ao), dtype=np.float64)
        empty.setflags(write=False)
        return empty

    eri3c_lr = compute_eri_3c_lr(basis, aux_basis, w_val, pair_screen_tol=screen_tol)
    inv_sqrt = 1.0 / np.sqrt(evals[keep])
    projector = np.ascontiguousarray(inv_sqrt[:, None] * evecs[:, keep].T, dtype=np.float64)
    n_aux = aux_basis.n_ao
    n_aux_eff = int(projector.shape[0])
    eri_2d = eri3c_lr.reshape(n_aux, n_ao * n_ao)

    # Contract in bounded host chunks to respect the 128 MiB chunk cap.
    row_blk = max(1, min(n_aux_eff, _KS_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_ao)))
    b_lr = np.empty((n_aux_eff, n_ao, n_ao), dtype=np.float64)
    for r0 in range(0, n_aux_eff, row_blk):
        r1 = min(n_aux_eff, r0 + row_blk)
        blk = (projector[r0:r1] @ eri_2d).reshape(r1 - r0, n_ao, n_ao)
        b_lr[r0:r1] = 0.5 * (blk + blk.transpose(0, 2, 1))
    _check_finite_array(b_lr, "b_tensor_lr")
    b_lr.setflags(write=False)
    return b_lr


def build_lr_exchange_matrix(b_tensor_lr: np.ndarray, density: np.ndarray) -> np.ndarray:
    """Contract the range-separated RI exchange matrix ``K_lr(D)`` from ``B_lr(omega)``.

    Computes ``K_lr[mu, nu] = sum_P sum_{lam, sig} B_lr[P, mu, lam] D[lam, sig] B_lr[P, sig, nu]``
    in bounded host slabs capped at ``128 MiB``.

    Args:
        b_tensor_lr: Range-separated RI tensor of shape ``(n_aux_eff, n_ao, n_ao)``.
        density: Symmetric AO density matrix of shape ``(n_ao, n_ao)``.

    Returns:
        Contiguous symmetric float64 exchange matrix of shape ``(n_ao, n_ao)``.

    Raises:
        ValueError: If shapes or values are invalid.
    """

    b_arr = _as_real_array(b_tensor_lr, "b_tensor_lr")
    d_arr = _as_real_f64_contiguous(density, "density")
    if b_arr.ndim != 3 or b_arr.shape[1] != b_arr.shape[2] or b_arr.shape[1] < 1:
        msg = f"b_tensor_lr must have shape (n_aux, n_ao, n_ao), got {b_arr.shape}"
        raise ValueError(msg)
    n_aux_lr, n_ao, _ = b_arr.shape
    if d_arr.shape != (n_ao, n_ao):
        msg = f"density must have shape {(n_ao, n_ao)}, got {d_arr.shape}"
        raise ValueError(msg)
    if n_aux_lr == 0 or not np.any(d_arr):
        return np.zeros((n_ao, n_ao), dtype=np.float64)
    b_arr = _contiguous_ri_factor(b_arr)
    d_sym = 0.5 * (d_arr + d_arr.T)
    p_blk = max(1, min(n_aux_lr, _KS_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_ao)))
    k_acc = np.zeros((n_ao, n_ao), dtype=np.float64)
    for p0 in range(0, n_aux_lr, p_blk):
        p1 = min(n_aux_lr, p0 + p_blk)
        bp = p1 - p0
        b_blk = b_arr[p0:p1]
        t_blk = np.matmul(d_sym, b_blk)
        k_acc += b_blk.reshape(bp * n_ao, n_ao).T @ t_blk.reshape(bp * n_ao, n_ao)
    return np.ascontiguousarray(0.5 * (k_acc + k_acc.T), dtype=np.float64)


def _build_lr_exchange_from_mo(b_tensor_lr: np.ndarray, c_occ: np.ndarray) -> np.ndarray:
    """Contract ``sum_{P, i} (B_lr[P] C_occ)_i (B_lr[P] C_occ)_i^T`` in bounded slabs."""

    n_aux_lr, n_ao, _ = b_tensor_lr.shape
    n_occ = int(c_occ.shape[1])
    if n_aux_lr == 0 or n_occ == 0:
        return np.zeros((n_ao, n_ao), dtype=np.float64)
    p_blk = max(1, min(n_aux_lr, _KS_HOST_BUFFER_CAP_BYTES // max(1, 8 * n_ao * n_occ)))
    k_mat = np.zeros((n_ao, n_ao), dtype=np.float64)
    for p0 in range(0, n_aux_lr, p_blk):
        p1 = min(n_aux_lr, p0 + p_blk)
        bp = p1 - p0
        l_pui = (b_tensor_lr[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
        l_2d = np.ascontiguousarray(l_pui.transpose(1, 0, 2)).reshape(n_ao, bp * n_occ)
        k_mat += l_2d @ l_2d.T
        del l_pui, l_2d
    return np.ascontiguousarray(0.5 * (k_mat + k_mat.T), dtype=np.float64)


def _plan_ks_exchange(
    config: RHFConfig | UHFConfig,
    integrals: RIIntegrals,
    b_lr: np.ndarray | None,
    occupied: tuple[int, ...],
    *,
    need_full_k: bool,
    has_initial_density: bool,
) -> tuple[KSResolvedBackend, tuple[int, ...], tuple[int, ...]]:
    """Plan each exchange rank against all live factors before rounding any inputs."""
    n_lr = 0 if b_lr is None else b_lr.shape[0]
    if not need_full_k and not n_lr and config.backend == "auto":
        return "cpu", (), ()
    resident = resident_factor_bytes(integrals, integrals.b_tensor if b_lr is None else b_lr)

    def plan(rank: int):
        return plan_exchange(
            config, integrals.n_ao, rank, occupied, resident_bytes=resident,
            has_initial_density=has_initial_density,
        )

    backend, blocks = plan(integrals.n_aux if need_full_k or not n_lr else n_lr)
    if backend == "ozaki" and need_full_k and n_lr:
        # Automatic dispatch requires both exchange plans to fit. The LR
        # metric can have a different numerical rank from the Coulomb metric.
        lr_backend, lr_blocks = plan(n_lr)
        if lr_backend == "cpu":
            _, blocks = plan_exchange(
                replace(config, backend="cpu"), integrals.n_ao, integrals.n_aux, occupied
            )
            return "cpu", blocks, ()
        return backend, blocks, lr_blocks
    return backend, blocks, blocks


def _plan_fp32_pair(
    backend: KSBackend, integrals: RIIntegrals, b_lr: np.ndarray | None,
) -> tuple[int, tuple[int, bool] | None, tuple[int, bool] | None]:
    """Charge the full and any long-range factor before the grid or Fock upload."""
    if backend != "mlx_fp32":
        return 0, None, None
    return _memory.plan_fp32_ks_fock(
        integrals.n_aux, 0 if b_lr is None else b_lr.shape[0], integrals.n_ao,
        slab_cap=_KS_GPU_FP32_SLAB_CAP_BYTES, resident_cap=_KS_GPU_FP32_RESIDENT_CAP_BYTES,
    )


def _ozaki_spin_exchange(
    factor: np.ndarray, density: np.ndarray, occupied: np.ndarray | None,
    width: int, config: UHFConfig,
) -> tuple[np.ndarray, list[GemmInfo]]:
    if occupied is None:
        return _build_spin_exchange_from_density_ozaki(factor, density, config=config)
    return _build_spin_exchange_from_mo_ozaki(factor, occupied, p_blk=width, config=config)


def _lr_routes(infos: list[GemmInfo], *, from_density: bool) -> Iterator[GemmInfo]:
    """Identify long-range contractions while preserving their actual execution routes."""
    source = "density" if from_density else "occupied"
    for info in infos:
        yield replace(info, reason=f"long-range {source} exchange ({info.reason})")


class _MetalFP32KSJKBuilder:
    """Chunked Metal FP32 Coulomb and optional exact exchange builder with host FP64 reduction."""

    def __init__(self, b_tensor: np.ndarray, *, plan: tuple[int, bool] | None = None) -> None:
        self._b_tensor = b_tensor
        self._n_aux, self._n_ao, _ = b_tensor.shape
        if plan is None:
            plan = _memory.admit_fp32_fock(
                self._n_aux, self._n_ao,
                slab_cap=_KS_GPU_FP32_SLAB_CAP_BYTES,
                resident_cap=_KS_GPU_FP32_RESIDENT_CAP_BYTES,
            )
        self._p_blk, resident = plan
        self._b_gpu_full: mx.array | None = None
        self._b_full_bytes = 0
        self._b_full_reported = False
        if resident:
            with np.errstate(over="ignore", invalid="ignore"):
                arr = np.ascontiguousarray(b_tensor, dtype=np.float32)
            with mx.stream(mx.gpu):
                self._b_gpu_full = mx.array(arr, dtype=mx.float32)
                mx.eval(self._b_gpu_full)
            self._b_full_bytes = int(arr.nbytes)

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
                with mx.stream(mx.gpu):
                    slab_view = self._b_gpu_full[p0:p1]
                yield p1 - p0, slab_view, slab_copy, False
            return
        for p0 in range(0, self._n_aux, self._p_blk):
            p1 = min(self._n_aux, p0 + self._p_blk)
            bp = p1 - p0
            with np.errstate(over="ignore", invalid="ignore"):
                arr = np.ascontiguousarray(self._b_tensor[p0:p1], dtype=np.float32)
            with mx.stream(mx.gpu):
                slab_gpu = mx.array(arr, dtype=mx.float32)
            yield bp, slab_gpu, int(arr.nbytes), True

    @staticmethod
    def _upload_f32(arr: np.ndarray) -> tuple[mx.array, int]:
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.ascontiguousarray(arr, dtype=np.float32)
        with mx.stream(mx.gpu):
            gpu_arr = mx.array(raw, dtype=mx.float32)
        return gpu_arr, int(raw.nbytes)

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
        with mx.stream(mx.gpu):
            gpu_arr = mx.array(packed, dtype=mx.float32)
        return gpu_arr, int(packed.nbytes)

    def build_rks_jk(
        self,
        density: np.ndarray,
        c_occ: np.ndarray | None,
        *,
        need_k: bool,
        need_j: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray, list[GemmInfo]]:
        n_ao = self._n_ao
        coulomb = np.zeros((n_ao, n_ao), dtype=np.float64) if need_j else None
        k_half = np.zeros((n_ao, n_ao), dtype=np.float64)
        infos: list[GemmInfo] = []

        with mx.stream(mx.gpu):
            d_df, copy_in = self._upload_df(density) if need_j else (None, 0)
            c_gpu: mx.array | None = None
            d_gpu: mx.array | None = None
            n_occ = 0 if c_occ is None else int(c_occ.shape[1])
            if need_k:
                if c_occ is not None and n_occ > 0:
                    c_gpu, c_bytes = self._upload_f32(c_occ)
                    copy_in += c_bytes
                elif c_occ is None and bool(np.any(density)):
                    d_gpu, d_bytes = self._upload_f32(density)
                    copy_in += d_bytes

            if not need_j and c_gpu is None and d_gpu is None:
                return None, k_half, infos
            first_slab = True
            for bp, b_blk_gpu, slab_copy_bytes, owns_slab in self._iter_slabs():
                slab_peak = 0
                slab_copy = slab_copy_bytes + (copy_in if first_slab else 0)
                first_slab = False
                if coulomb is not None:
                    assert d_df is not None
                    b_flat_gpu = mx.reshape(b_blk_gpu, (bp, n_ao * n_ao))
                    j_blk, slab_peak, j_out = _gpu_coulomb_df(b_flat_gpu, d_df, n_ao)
                    coulomb += j_blk
                    slab_copy += j_out
                    del b_flat_gpu, j_blk

                if need_k:
                    b_2d = mx.reshape(b_blk_gpu, (bp * n_ao, n_ao))
                    if c_gpu is not None:
                        l_pui = mx.reshape(_gpu_gemm_fp32_nn(b_2d, c_gpu), (bp, n_ao, n_occ))
                        l_2d = mx.reshape(mx.transpose(l_pui, (1, 0, 2)), (n_ao, bp * n_occ))
                        k_blk, k_peak, k_out = _gpu_syrk_df(l_2d)
                        k_half += k_blk
                        slab_peak = max(slab_peak, int(b_blk_gpu.nbytes + l_pui.nbytes) + k_peak)
                        slab_copy += k_out
                        del l_pui, l_2d
                    elif d_gpu is not None:
                        b_mat_dens = mx.reshape(
                            mx.transpose(b_blk_gpu, (1, 0, 2)),
                            (n_ao, bp * n_ao),
                        )
                        w_3d = mx.reshape(_gpu_gemm_fp32_nt(b_2d, d_gpu), (bp, n_ao, n_ao))
                        w_mat = mx.reshape(mx.transpose(w_3d, (1, 0, 2)), (n_ao, bp * n_ao))
                        k_full_blk = _gpu_gemm_fp32_nt(w_mat, b_mat_dens)
                        mx.eval(k_full_blk)
                        k_half += 0.5 * np.asarray(k_full_blk, dtype=np.float64)
                        slab_peak = max(
                            slab_peak,
                            int(
                                b_blk_gpu.nbytes
                                + b_mat_dens.nbytes
                                + w_3d.nbytes
                                + w_mat.nbytes
                                + k_full_blk.nbytes
                            ),
                        )
                        slab_copy += int(k_full_blk.nbytes)
                        del b_mat_dens, w_3d, w_mat, k_full_blk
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

            del d_df, c_gpu, d_gpu
        if coulomb is not None:
            coulomb = 0.5 * (coulomb + coulomb.T)
        return coulomb, 0.5 * (k_half + k_half.T), infos

    def build_uks_jk(
        self,
        p_tot: np.ndarray,
        p_a: np.ndarray,
        p_b: np.ndarray,
        c_occ_a: np.ndarray | None,
        c_occ_b: np.ndarray | None,
        *,
        need_k: bool,
        need_j: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, list[GemmInfo]]:
        n_ao = self._n_ao
        coulomb = np.zeros((n_ao, n_ao), dtype=np.float64) if need_j else None
        k_a = np.zeros((n_ao, n_ao), dtype=np.float64)
        k_b = np.zeros((n_ao, n_ao), dtype=np.float64)
        infos: list[GemmInfo] = []

        with mx.stream(mx.gpu):
            p_tot_df, copy_in = self._upload_df(p_tot) if need_j else (None, 0)
            ca_gpu: mx.array | None = None
            cb_gpu: mx.array | None = None
            pa_gpu: mx.array | None = None
            pb_gpu: mx.array | None = None
            n_oa = 0 if c_occ_a is None else int(c_occ_a.shape[1])
            n_ob = 0 if c_occ_b is None else int(c_occ_b.shape[1])
            if need_k:
                if c_occ_a is not None and n_oa > 0:
                    ca_gpu, b1 = self._upload_f32(c_occ_a)
                    copy_in += b1
                elif c_occ_a is None and bool(np.any(p_a)):
                    pa_gpu, b1 = self._upload_f32(p_a)
                    copy_in += b1
                if c_occ_b is not None and n_ob > 0:
                    cb_gpu, b2 = self._upload_f32(c_occ_b)
                    copy_in += b2
                elif c_occ_b is None and bool(np.any(p_b)):
                    pb_gpu, b2 = self._upload_f32(p_b)
                    copy_in += b2

            if not need_j and all(v is None for v in (ca_gpu, cb_gpu, pa_gpu, pb_gpu)):
                return None, k_a, k_b, infos
            first_slab = True
            for bp, b_blk_gpu, slab_copy_bytes, owns_slab in self._iter_slabs():
                slab_peak = 0
                slab_copy = slab_copy_bytes + (copy_in if first_slab else 0)
                first_slab = False
                if coulomb is not None:
                    assert p_tot_df is not None
                    b_flat_gpu = mx.reshape(b_blk_gpu, (bp, n_ao * n_ao))
                    j_blk, slab_peak, j_out = _gpu_coulomb_df(b_flat_gpu, p_tot_df, n_ao)
                    coulomb += j_blk
                    slab_copy += j_out
                    del b_flat_gpu, j_blk

                if need_k:
                    b_2d = mx.reshape(b_blk_gpu, (bp * n_ao, n_ao))
                    b_mat_dens: mx.array | None = None
                    if ca_gpu is not None:
                        l_pui = mx.reshape(_gpu_gemm_fp32_nn(b_2d, ca_gpu), (bp, n_ao, n_oa))
                        l_2d = mx.reshape(mx.transpose(l_pui, (1, 0, 2)), (n_ao, bp * n_oa))
                        k_blk, k_peak, k_out = _gpu_syrk_df(l_2d)
                        k_a += k_blk
                        slab_peak = max(slab_peak, int(b_blk_gpu.nbytes + l_pui.nbytes) + k_peak)
                        slab_copy += k_out
                        del l_pui, l_2d
                    elif pa_gpu is not None:
                        b_mat_dens = mx.reshape(
                            mx.transpose(b_blk_gpu, (1, 0, 2)),
                            (n_ao, bp * n_ao),
                        )
                        w_3d = mx.reshape(_gpu_gemm_fp32_nt(b_2d, pa_gpu), (bp, n_ao, n_ao))
                        w_mat = mx.reshape(mx.transpose(w_3d, (1, 0, 2)), (n_ao, bp * n_ao))
                        k_blk_g = _gpu_gemm_fp32_nt(w_mat, b_mat_dens)
                        mx.eval(k_blk_g)
                        k_a += np.asarray(k_blk_g, dtype=np.float64)
                        slab_peak = max(
                            slab_peak,
                            int(
                                b_blk_gpu.nbytes
                                + b_mat_dens.nbytes
                                + w_3d.nbytes
                                + w_mat.nbytes
                                + k_blk_g.nbytes
                            ),
                        )
                        slab_copy += int(k_blk_g.nbytes)
                        del w_3d, w_mat, k_blk_g

                    if cb_gpu is not None:
                        l_pui = mx.reshape(_gpu_gemm_fp32_nn(b_2d, cb_gpu), (bp, n_ao, n_ob))
                        l_2d = mx.reshape(mx.transpose(l_pui, (1, 0, 2)), (n_ao, bp * n_ob))
                        k_blk, k_peak, k_out = _gpu_syrk_df(l_2d)
                        k_b += k_blk
                        slab_peak = max(slab_peak, int(b_blk_gpu.nbytes + l_pui.nbytes) + k_peak)
                        slab_copy += k_out
                        del l_pui, l_2d
                    elif pb_gpu is not None:
                        if b_mat_dens is None:
                            b_mat_dens = mx.reshape(
                                mx.transpose(b_blk_gpu, (1, 0, 2)),
                                (n_ao, bp * n_ao),
                            )
                        w_3d = mx.reshape(_gpu_gemm_fp32_nt(b_2d, pb_gpu), (bp, n_ao, n_ao))
                        w_mat = mx.reshape(mx.transpose(w_3d, (1, 0, 2)), (n_ao, bp * n_ao))
                        k_blk_g = _gpu_gemm_fp32_nt(w_mat, b_mat_dens)
                        mx.eval(k_blk_g)
                        k_b += np.asarray(k_blk_g, dtype=np.float64)
                        slab_peak = max(
                            slab_peak,
                            int(
                                b_blk_gpu.nbytes
                                + b_mat_dens.nbytes
                                + w_3d.nbytes
                                + w_mat.nbytes
                                + k_blk_g.nbytes
                            ),
                        )
                        slab_copy += int(k_blk_g.nbytes)
                        del w_3d, w_mat, k_blk_g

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

            del p_tot_df, ca_gpu, cb_gpu, pa_gpu, pb_gpu
        if coulomb is not None:
            coulomb = 0.5 * (coulomb + coulomb.T)
        return coulomb, 0.5 * (k_a + k_a.T), 0.5 * (k_b + k_b.T), infos


@dataclass(frozen=True)
class RKSConfig:
    """Configuration for closed-shell density-fitted molecular RKS SCF.

    Attributes:
        functional: Canonical functional name or `FunctionalSpec`. Defaults to
            ``"pbe"``.
        grid_level: Becke quadrature grid quality preset (``"coarse"``,
            ``"medium"``, or ``"fine"``). Defaults to ``"medium"``.
        grid_backend: Grid AO contraction backend, ``"cpu"`` (default float64)
            or ``"mlx_fp32"`` (Metal FP32 contractions with float64 host
            reduction and clean CPU fallback).
        max_iterations: Maximum SCF iterations. Defaults to ``100``.
        energy_tol: Total-energy convergence threshold in Hartree.
        density_tol: RMS density-change convergence threshold.
        grad_tol: Max absolute orthogonalized commutator threshold.
        diis_space: Maximum number of Fock vectors retained by Pulay DIIS.
        diis_start: First 1-indexed iteration applying DIIS extrapolation.
        damping: Linear Fock damping factor in ``[0.0, 1.0)``.
        lindep_ao: Overlap eigenvalue cutoff for canonical orthogonalization.
        density_floor: Density threshold masking tiny quadrature tail points.
        backend: Backend for RI Coulomb and both exchange terms (``"auto"``,
            ``"cpu"``, ``"ozaki"``, or ``"mlx_fp32"``). Defaults to ``"auto"``.
        ozaki_workspace_bytes: Metal workspace cap in bytes for Ozaki-II GEMMs.
        ozaki_target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        ozaki_min_dim: Minimum matrix dimension for Ozaki-II dispatch.
        ozaki_min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II dispatch.
        ao_cache_budget_bytes: Maximum bytes of host AO values and gradients
            retained between XC passes. ``None`` keeps the 64 MiB all-or-stream
            default. A nonnegative integer retains as many complete leading
            batches as fit after device retention. Zero streams the host portion.
        ao_device_cache_budget_bytes: Maximum bytes of FP32 AO values and
            gradients retained on Metal for this solve. Defaults to zero.
            Device batches take precedence over host retention. On CPU the
            entire grid follows the host budget.
    """

    functional: str | FunctionalSpec = "pbe"
    grid_level: GridLevel = "medium"
    grid_backend: GridBackend = "cpu"
    max_iterations: int = 100
    energy_tol: float = 1e-10
    density_tol: float = 1e-8
    grad_tol: float = 1e-8
    diis_space: int = 8
    diis_start: int = 1
    damping: float = 0.0
    lindep_ao: float = 1e-10
    density_floor: float = 1e-15
    backend: KSBackend = "auto"
    ozaki_workspace_bytes: int = MAX_WORKSPACE
    ozaki_target_prefix: Literal[16, 18] = 18
    ozaki_min_dim: int = 256
    ozaki_min_ops: int = 2**31
    ao_cache_budget_bytes: int | None = None
    ao_device_cache_budget_bytes: int = 0

    def __post_init__(self) -> None:
        resolve_functional(self.functional)
        if self.ao_cache_budget_bytes is not None:
            budget = _require_nonneg_int(self.ao_cache_budget_bytes, "ao_cache_budget_bytes")
            object.__setattr__(self, "ao_cache_budget_bytes", budget)
        device_budget = _require_nonneg_int(
            self.ao_device_cache_budget_bytes, "ao_device_cache_budget_bytes",
        )
        object.__setattr__(self, "ao_device_cache_budget_bytes", device_budget)
        if not isinstance(self.grid_level, str) or self.grid_level not in (
            "coarse",
            "medium",
            "fine",
        ):
            msg = f"grid_level must be 'coarse', 'medium', or 'fine', got {self.grid_level!r}"
            raise ValueError(msg)
        if not isinstance(self.grid_backend, str) or self.grid_backend not in ("cpu", "mlx_fp32"):
            msg = f"grid_backend must be 'cpu' or 'mlx_fp32', got {self.grid_backend!r}"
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
        lindep_ao = _require_nonneg_float(self.lindep_ao, "lindep_ao")
        density_floor = _require_pos_float(self.density_floor, "density_floor")
        if not isinstance(self.backend, str) or self.backend not in (
            "auto",
            "cpu",
            "ozaki",
            "mlx_fp32",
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
        object.__setattr__(self, "lindep_ao", lindep_ao)
        object.__setattr__(self, "density_floor", density_floor)
        object.__setattr__(self, "ozaki_workspace_bytes", workspace)
        object.__setattr__(self, "ozaki_target_prefix", target_prefix)
        object.__setattr__(self, "ozaki_min_dim", min_dim)
        object.__setattr__(self, "ozaki_min_ops", min_ops)


@dataclass(frozen=True)
class UKSConfig:
    """Configuration for open-shell density-fitted molecular UKS SCF.

    Attributes:
        functional: Canonical functional name or `FunctionalSpec`. Defaults to
            ``"pbe"``.
        grid_level: Becke quadrature grid quality preset (``"coarse"``,
            ``"medium"``, or ``"fine"``). Defaults to ``"medium"``.
        grid_backend: Grid AO contraction backend, ``"cpu"`` (default float64)
            or ``"mlx_fp32"`` (Metal FP32 contractions with float64 host
            reduction and clean CPU fallback).
        max_iterations: Maximum iterations of each SCF stage. Defaults to ``100``.
        energy_tol: Total-energy convergence threshold in Hartree.
        density_tol: Maximum spin-channel RMS density-change threshold.
        grad_tol: Maximum absolute orthogonalized commutator threshold across
            alpha and beta spin channels.
        diis_space: Maximum number of joint alpha/beta Fock vectors retained by
            CDIIS. Set to ``0`` to disable DIIS.
        diis_start: First 1-indexed iteration applying DIIS extrapolation.
        damping: Linear Fock damping factor in ``[0.0, 1.0)``.
        level_shift: Nonnegative virtual-orbital level shift in Hartree.
        lindep_ao: Overlap eigenvalue cutoff for canonical orthogonalization.
        density_floor: Density threshold masking tiny quadrature tail points.
            A value of 1e-4 or more also turns off the charge-transfer test and the
            repeated SCF that `run_uks` applies to PBE correlation.
        mix_homo_lumo: Whether to break alpha/beta spin symmetry on the default
            initial guess by mixing HOMO and LUMO orbitals.
        backend: Backend for RI Coulomb and both exchange terms (``"auto"``,
            ``"cpu"``, ``"ozaki"``, or ``"mlx_fp32"``). Defaults to ``"auto"``.
        ozaki_workspace_bytes: Metal workspace cap in bytes for Ozaki-II GEMMs.
        ozaki_target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        ozaki_min_dim: Minimum matrix dimension for Ozaki-II dispatch.
        ozaki_min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II dispatch.
        ao_cache_budget_bytes: Maximum bytes of host AO values and gradients
            retained between XC passes of each SCF stage. ``None`` keeps the
            64 MiB all-or-stream default. A nonnegative integer retains as
            many complete batches as fit after device retention. Zero streams
            the host portion.
        ao_device_cache_budget_bytes: Maximum bytes of FP32 AO values and
            gradients retained on Metal for each SCF stage. Both spins use
            the same panels. Defaults to zero. The host budget covers the
            remaining grid, or the entire grid on CPU.
    """

    functional: str | FunctionalSpec = "pbe"
    grid_level: GridLevel = "medium"
    grid_backend: GridBackend = "cpu"
    max_iterations: int = 100
    energy_tol: float = 1e-10
    density_tol: float = 1e-8
    grad_tol: float = 1e-8
    diis_space: int = 8
    diis_start: int = 1
    damping: float = 0.0
    level_shift: float = 0.0
    lindep_ao: float = 1e-10
    density_floor: float = 1e-15
    mix_homo_lumo: bool = False
    backend: KSBackend = "auto"
    ozaki_workspace_bytes: int = MAX_WORKSPACE
    ozaki_target_prefix: Literal[16, 18] = 18
    ozaki_min_dim: int = 256
    ozaki_min_ops: int = 2**31
    ao_cache_budget_bytes: int | None = None
    ao_device_cache_budget_bytes: int = 0

    def __post_init__(self) -> None:
        resolve_functional(self.functional)
        if self.ao_cache_budget_bytes is not None:
            budget = _require_nonneg_int(self.ao_cache_budget_bytes, "ao_cache_budget_bytes")
            object.__setattr__(self, "ao_cache_budget_bytes", budget)
        device_budget = _require_nonneg_int(
            self.ao_device_cache_budget_bytes, "ao_device_cache_budget_bytes",
        )
        object.__setattr__(self, "ao_device_cache_budget_bytes", device_budget)
        if not isinstance(self.grid_level, str) or self.grid_level not in (
            "coarse",
            "medium",
            "fine",
        ):
            msg = f"grid_level must be 'coarse', 'medium', or 'fine', got {self.grid_level!r}"
            raise ValueError(msg)
        if not isinstance(self.grid_backend, str) or self.grid_backend not in ("cpu", "mlx_fp32"):
            msg = f"grid_backend must be 'cpu' or 'mlx_fp32', got {self.grid_backend!r}"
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
        density_floor = _require_pos_float(self.density_floor, "density_floor")
        if not isinstance(self.mix_homo_lumo, bool):
            msg = f"mix_homo_lumo must be a bool, got {self.mix_homo_lumo!r}"
            raise ValueError(msg)
        if not isinstance(self.backend, str) or self.backend not in (
            "auto",
            "cpu",
            "ozaki",
            "mlx_fp32",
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
        object.__setattr__(self, "density_floor", density_floor)
        object.__setattr__(self, "ozaki_workspace_bytes", workspace)
        object.__setattr__(self, "ozaki_target_prefix", target_prefix)
        object.__setattr__(self, "ozaki_min_dim", min_dim)
        object.__setattr__(self, "ozaki_min_ops", min_ops)


@dataclass(frozen=True)
class RKSResult:
    """Result container for a closed-shell molecular RI-RKS SCF calculation.

    Attributes:
        converged: Whether all SCF convergence criteria were satisfied.
        iterations: Number of SCF iterations executed.
        total_energy: Total Kohn-Sham energy including nuclear repulsion in Ha.
        electronic_energy: Electronic Kohn-Sham energy in Ha.
        nuclear_repulsion_energy: Nuclear (plus optional nuclear-MM) repulsion
            energy in Ha.
        one_electron_energy: One-electron core Hamiltonian energy ``Tr(D H)``.
        coulomb_energy: Classical electron-electron Coulomb energy
            ``0.5 * Tr(D J)``.
        exact_exchange_energy: Exact Hartree-Fock plus range-separated exchange
            energy in Ha.
        xc_energy: Semilocal DFT exchange-correlation energy ``E_xc`` in Ha.
        integrated_electrons: Numerical integral ``sum_g w_g rho(r_g)``.
        functional: Canonical lowercase functional name.
        grid_level: Quadrature grid quality preset used.
        grid_points: Number of quadrature points on the molecular grid.
        orbital_energies: Read-only orbital energies ``(n_mo,)``. If ``converged``, orbitals are
            canonical within the occupied and the virtual space, with the occupied ones first.
            Fock matrix elements between the two are the orbital gradient, which ``grad_tol``
            limits.
        mo_coefficients: Read-only MO coefficients ``(n_ao, n_mo)``.
        density_matrix: Read-only closed-shell density matrix ``(n_ao, n_ao)``.
        overlap_matrix: Read-only AO overlap matrix ``(n_ao, n_ao)``.
        fock_matrix: Read-only final unextrapolated KS Fock matrix
            ``(n_ao, n_ao)``.
        vxc_matrix: Read-only final AO exchange-correlation potential matrix
            ``(n_ao, n_ao)``.
        n_occ: Number of doubly occupied spatial orbitals.
        n_mo: Number of linearly independent molecular orbitals.
        backend_used: Resolved RI J/K backend (``"cpu"``, ``"ozaki"``, or
            ``"mlx_fp32"``). An Ozaki request reports ``"cpu"`` when the
            functional has no exact exchange for it to accelerate.
        grid_backend_used: Resolved grid contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        gemm_info: Recorded GEMM routes for RI exchange and Fock builds.
            Ozaki exchange includes half-transforms that fell back to BLAS.
            Long-range Ozaki and Metal FP32 entries identify density or
            occupied-orbital exchange in the reason for the route.
        max_diis_error: Maximum absolute entry of the final orbital gradient.
        geometry_fingerprint: Optional SHA-256 fingerprint of molecular
            geometry.
        basis_fingerprint: Optional SHA-256 fingerprint of the orbital basis.
        aux_basis_fingerprint: Optional SHA-256 fingerprint of the SCF
            auxiliary basis.
        geometry_basis_fingerprint: Optional SHA-256 fingerprint binding
            geometry and orbital basis.
        electronic_embedding_fingerprint: Optional SHA-256 fingerprint of the
            electronic point-charge field.
        core_hamiltonian_fingerprint: Optional SHA-256 fingerprint binding
            ``overlap``, ``kinetic``, and ``nuclear`` matrices.
        eri_schwarz_tol: Optional applied Cauchy-Schwarz screening threshold.
        ks_model: Functional parameters, density floor and grid identity that the SCF
            used. The response solvers take omitted options from it. A grid passed by
            the caller is kept as a reference. ``None`` if unknown, as for a result
            stored before this field existed.
        eri_precision: Precision of the three-center integrals that the SCF used,
            ``"fp64"`` or ``"fp32"``, as recorded by its `RIIntegrals`. ``None`` if
            unknown, as for a result stored before this field existed.
    """

    converged: bool
    iterations: int
    total_energy: float
    electronic_energy: float
    nuclear_repulsion_energy: float
    one_electron_energy: float
    coulomb_energy: float
    exact_exchange_energy: float
    xc_energy: float
    integrated_electrons: float
    functional: str
    grid_level: GridLevel
    grid_points: int
    orbital_energies: np.ndarray
    mo_coefficients: np.ndarray
    density_matrix: np.ndarray
    overlap_matrix: np.ndarray
    fock_matrix: np.ndarray
    vxc_matrix: np.ndarray
    n_occ: int
    n_mo: int
    backend_used: KSResolvedBackend
    grid_backend_used: GridBackend
    gemm_info: tuple[GemmInfo, ...]
    max_diis_error: float
    geometry_fingerprint: str | None = None
    basis_fingerprint: str | None = None
    aux_basis_fingerprint: str | None = None
    geometry_basis_fingerprint: str | None = None
    electronic_embedding_fingerprint: str | None = None
    core_hamiltonian_fingerprint: str | None = None
    eri_schwarz_tol: float | None = None
    ks_model: KSModel | None = None
    eri_precision: Literal["fp64", "fp32"] | None = None

    def __post_init__(self) -> None:
        _require_optional_eri_precision(self.eri_precision)
        n_mo = int(self.n_mo)
        n_ao = int(np.asarray(self.overlap_matrix).shape[0])
        object.__setattr__(
            self,
            "orbital_energies",
            _freeze_array(self.orbital_energies, (n_mo,), "orbital_energies"),
        )
        object.__setattr__(
            self,
            "mo_coefficients",
            _freeze_array(self.mo_coefficients, (n_ao, n_mo), "mo_coefficients"),
        )
        object.__setattr__(
            self,
            "density_matrix",
            _freeze_array(self.density_matrix, (n_ao, n_ao), "density_matrix"),
        )
        object.__setattr__(
            self,
            "overlap_matrix",
            _freeze_array(self.overlap_matrix, (n_ao, n_ao), "overlap_matrix"),
        )
        object.__setattr__(
            self,
            "fock_matrix",
            _freeze_array(self.fock_matrix, (n_ao, n_ao), "fock_matrix"),
        )
        object.__setattr__(
            self,
            "vxc_matrix",
            _freeze_array(self.vxc_matrix, (n_ao, n_ao), "vxc_matrix"),
        )

    def __eq__(self, other: object) -> bool:
        """Compare two `RKSResult` instances by exact value equality."""

        if not isinstance(other, RKSResult):
            return NotImplemented
        return (
            self.converged == other.converged
            and self.iterations == other.iterations
            and self.total_energy == other.total_energy
            and self.electronic_energy == other.electronic_energy
            and self.nuclear_repulsion_energy == other.nuclear_repulsion_energy
            and self.one_electron_energy == other.one_electron_energy
            and self.coulomb_energy == other.coulomb_energy
            and self.exact_exchange_energy == other.exact_exchange_energy
            and self.xc_energy == other.xc_energy
            and self.integrated_electrons == other.integrated_electrons
            and self.functional == other.functional
            and self.grid_level == other.grid_level
            and self.grid_points == other.grid_points
            and self.n_occ == other.n_occ
            and self.n_mo == other.n_mo
            and self.backend_used == other.backend_used
            and self.grid_backend_used == other.grid_backend_used
            and self.gemm_info == other.gemm_info
            and self.max_diis_error == other.max_diis_error
            and self.geometry_fingerprint == other.geometry_fingerprint
            and self.basis_fingerprint == other.basis_fingerprint
            and self.aux_basis_fingerprint == other.aux_basis_fingerprint
            and self.geometry_basis_fingerprint == other.geometry_basis_fingerprint
            and self.electronic_embedding_fingerprint == other.electronic_embedding_fingerprint
            and self.core_hamiltonian_fingerprint == other.core_hamiltonian_fingerprint
            and self.eri_schwarz_tol == other.eri_schwarz_tol
            and self.ks_model == other.ks_model
            and self.eri_precision == other.eri_precision
            and np.array_equal(self.orbital_energies, other.orbital_energies)
            and np.array_equal(self.mo_coefficients, other.mo_coefficients)
            and np.array_equal(self.density_matrix, other.density_matrix)
            and np.array_equal(self.overlap_matrix, other.overlap_matrix)
            and np.array_equal(self.fock_matrix, other.fock_matrix)
            and np.array_equal(self.vxc_matrix, other.vxc_matrix)
        )


@dataclass(frozen=True)
class UKSResult:
    """Result container for an open-shell molecular RI-UKS SCF calculation.

    Attributes:
        converged: Whether all SCF convergence criteria were satisfied. With PBE
            correlation, the stored XC potential must also match the one of the
            returned densities, to 1e-7 Ha (1e-4 Ha if any part runs in FP32) or
            to ``10 * grad_tol`` if that is larger. The state must also pass the
            charge-transfer test of `run_uks`, unless it was started from
            ``initial_density`` or the test is turned off.
        iterations: Number of SCF iterations executed. With PBE correlation a
            repeated SCF can add two more stages. All stages are counted, so the
            total can exceed ``max_iterations``.
        total_energy: Total Kohn-Sham energy including nuclear repulsion in Ha.
        electronic_energy: Electronic Kohn-Sham energy in Ha.
        nuclear_repulsion_energy: Nuclear (plus optional nuclear-MM) repulsion
            energy in Ha.
        one_electron_energy: One-electron core Hamiltonian energy.
        coulomb_energy: Classical electron-electron Coulomb energy in Ha.
        exact_exchange_energy: Exact Hartree-Fock plus range-separated exchange
            energy in Ha.
        xc_energy: Semilocal DFT exchange-correlation energy ``E_xc`` in Ha.
        integrated_electrons: Numerical integral ``sum_g w_g (rho_a + rho_b)``.
        functional: Canonical lowercase functional name.
        grid_level: Quadrature grid quality preset used.
        grid_points: Number of quadrature points on the molecular grid.
        mo_energies_alpha: Read-only alpha orbital energies ``(n_mo,)``. If ``converged``,
            orbitals are canonical within the occupied and the virtual space, with the
            occupied ones first. Fock matrix elements between the two are the orbital
            gradient, which ``grad_tol`` limits.
        mo_energies_beta: Read-only beta orbital energies ``(n_mo,)``.
        mo_coefficients_alpha: Read-only alpha MO coefficients ``(n_ao, n_mo)``.
        mo_coefficients_beta: Read-only beta MO coefficients ``(n_ao, n_mo)``.
        density_matrix_alpha: Read-only alpha spin density ``(n_ao, n_ao)``.
        density_matrix_beta: Read-only beta spin density ``(n_ao, n_ao)``.
        overlap_matrix: Read-only AO overlap matrix ``(n_ao, n_ao)``.
        fock_matrix_alpha: Read-only final alpha KS Fock matrix ``(n_ao, n_ao)``.
        fock_matrix_beta: Read-only final beta KS Fock matrix ``(n_ao, n_ao)``.
        vxc_matrix_alpha: Read-only final alpha XC potential ``(n_ao, n_ao)``.
        vxc_matrix_beta: Read-only final beta XC potential ``(n_ao, n_ao)``.
        n_alpha: Number of occupied alpha spin orbitals.
        n_beta: Number of occupied beta spin orbitals.
        n_mo: Number of linearly independent molecular orbitals.
        spin: Spin excess ``n_alpha - n_beta``.
        s_squared: Expectation value ``<S^2>`` of the Kohn-Sham determinant.
        spin_contamination: Difference ``<S^2> - Sz * (Sz + 1)``.
        multiplicity: Effective spin multiplicity ``sqrt(1 + 4 * <S^2>)``.
        backend_used: Resolved RI J/K backend (``"cpu"``, ``"ozaki"``, or
            ``"mlx_fp32"``). An Ozaki request reports ``"cpu"`` when the
            functional has no exact exchange for it to accelerate.
        grid_backend_used: Resolved grid contraction backend (``"cpu"`` or
            ``"mlx_fp32"``).
        gemm_info: Recorded GEMM routes for RI exchange and Fock builds.
            Ozaki exchange includes half-transforms that fell back to BLAS.
            Long-range Ozaki and Metal FP32 entries identify density or
            occupied-orbital exchange in the reason for the route.
        max_diis_error: Maximum absolute orthonormal commutator entry.
        geometry_fingerprint: Optional SHA-256 fingerprint of molecular
            geometry.
        basis_fingerprint: Optional SHA-256 fingerprint of the orbital basis.
        aux_basis_fingerprint: Optional SHA-256 fingerprint of the SCF
            auxiliary basis.
        geometry_basis_fingerprint: Optional SHA-256 fingerprint binding
            geometry and orbital basis.
        electronic_embedding_fingerprint: Optional SHA-256 fingerprint of the
            electronic point-charge field.
        core_hamiltonian_fingerprint: Optional SHA-256 fingerprint binding
            ``overlap``, ``kinetic``, and ``nuclear`` matrices.
        eri_schwarz_tol: Optional applied Cauchy-Schwarz screening threshold.
        charge_transfer_suspected: Whether the SCF reached a state that failed the
            charge-transfer test of `run_uks` and repeating it did not resolve this.
            ``converged`` is then ``False``. Stays ``False`` for a state kept from
            ``initial_density``.
        ks_model: Functional parameters, density floor and grid identity that the SCF
            used. The response solvers take omitted options from it. A grid passed by
            the caller is kept as a reference. ``None`` if unknown, as for a result
            stored before this field existed.
        eri_precision: Precision of the three-center integrals that the SCF used,
            ``"fp64"`` or ``"fp32"``, as recorded by its `RIIntegrals`. ``None`` if
            unknown, as for a result stored before this field existed.
    """

    converged: bool
    iterations: int
    total_energy: float
    electronic_energy: float
    nuclear_repulsion_energy: float
    one_electron_energy: float
    coulomb_energy: float
    exact_exchange_energy: float
    xc_energy: float
    integrated_electrons: float
    functional: str
    grid_level: GridLevel
    grid_points: int
    mo_energies_alpha: np.ndarray
    mo_energies_beta: np.ndarray
    mo_coefficients_alpha: np.ndarray
    mo_coefficients_beta: np.ndarray
    density_matrix_alpha: np.ndarray
    density_matrix_beta: np.ndarray
    overlap_matrix: np.ndarray
    fock_matrix_alpha: np.ndarray
    fock_matrix_beta: np.ndarray
    vxc_matrix_alpha: np.ndarray
    vxc_matrix_beta: np.ndarray
    n_alpha: int
    n_beta: int
    n_mo: int
    spin: int
    s_squared: float
    spin_contamination: float
    multiplicity: float
    backend_used: KSResolvedBackend
    grid_backend_used: GridBackend
    gemm_info: tuple[GemmInfo, ...]
    max_diis_error: float
    geometry_fingerprint: str | None = None
    basis_fingerprint: str | None = None
    aux_basis_fingerprint: str | None = None
    geometry_basis_fingerprint: str | None = None
    electronic_embedding_fingerprint: str | None = None
    core_hamiltonian_fingerprint: str | None = None
    eri_schwarz_tol: float | None = None
    charge_transfer_suspected: bool = False
    ks_model: KSModel | None = None
    eri_precision: Literal["fp64", "fp32"] | None = None

    def __post_init__(self) -> None:
        _require_optional_eri_precision(self.eri_precision)
        n_mo = int(self.n_mo)
        n_ao = int(np.asarray(self.overlap_matrix).shape[0])
        for name, shape in (
            ("mo_energies_alpha", (n_mo,)),
            ("mo_energies_beta", (n_mo,)),
            ("mo_coefficients_alpha", (n_ao, n_mo)),
            ("mo_coefficients_beta", (n_ao, n_mo)),
            ("density_matrix_alpha", (n_ao, n_ao)),
            ("density_matrix_beta", (n_ao, n_ao)),
            ("overlap_matrix", (n_ao, n_ao)),
            ("fock_matrix_alpha", (n_ao, n_ao)),
            ("fock_matrix_beta", (n_ao, n_ao)),
            ("vxc_matrix_alpha", (n_ao, n_ao)),
            ("vxc_matrix_beta", (n_ao, n_ao)),
        ):
            object.__setattr__(self, name, _freeze_array(getattr(self, name), shape, name))

    def __eq__(self, other: object) -> bool:
        """Compare two `UKSResult` instances by exact value equality."""

        if not isinstance(other, UKSResult):
            return NotImplemented
        return (
            self.converged == other.converged
            and self.iterations == other.iterations
            and self.total_energy == other.total_energy
            and self.electronic_energy == other.electronic_energy
            and self.nuclear_repulsion_energy == other.nuclear_repulsion_energy
            and self.one_electron_energy == other.one_electron_energy
            and self.coulomb_energy == other.coulomb_energy
            and self.exact_exchange_energy == other.exact_exchange_energy
            and self.xc_energy == other.xc_energy
            and self.integrated_electrons == other.integrated_electrons
            and self.functional == other.functional
            and self.grid_level == other.grid_level
            and self.grid_points == other.grid_points
            and self.n_alpha == other.n_alpha
            and self.n_beta == other.n_beta
            and self.n_mo == other.n_mo
            and self.spin == other.spin
            and self.s_squared == other.s_squared
            and self.spin_contamination == other.spin_contamination
            and self.multiplicity == other.multiplicity
            and self.backend_used == other.backend_used
            and self.grid_backend_used == other.grid_backend_used
            and self.gemm_info == other.gemm_info
            and self.max_diis_error == other.max_diis_error
            and self.geometry_fingerprint == other.geometry_fingerprint
            and self.basis_fingerprint == other.basis_fingerprint
            and self.aux_basis_fingerprint == other.aux_basis_fingerprint
            and self.geometry_basis_fingerprint == other.geometry_basis_fingerprint
            and self.electronic_embedding_fingerprint == other.electronic_embedding_fingerprint
            and self.core_hamiltonian_fingerprint == other.core_hamiltonian_fingerprint
            and self.eri_schwarz_tol == other.eri_schwarz_tol
            and self.charge_transfer_suspected == other.charge_transfer_suspected
            and self.ks_model == other.ks_model
            and self.eri_precision == other.eri_precision
            and np.array_equal(self.mo_energies_alpha, other.mo_energies_alpha)
            and np.array_equal(self.mo_energies_beta, other.mo_energies_beta)
            and np.array_equal(self.mo_coefficients_alpha, other.mo_coefficients_alpha)
            and np.array_equal(self.mo_coefficients_beta, other.mo_coefficients_beta)
            and np.array_equal(self.density_matrix_alpha, other.density_matrix_alpha)
            and np.array_equal(self.density_matrix_beta, other.density_matrix_beta)
            and np.array_equal(self.overlap_matrix, other.overlap_matrix)
            and np.array_equal(self.fock_matrix_alpha, other.fock_matrix_alpha)
            and np.array_equal(self.fock_matrix_beta, other.fock_matrix_beta)
            and np.array_equal(self.vxc_matrix_alpha, other.vxc_matrix_alpha)
            and np.array_equal(self.vxc_matrix_beta, other.vxc_matrix_beta)
        )


def _validate_b_tensor_lr(
    b_tensor_lr: np.ndarray | None,
    spec: FunctionalSpec,
    n_ao: int,
) -> np.ndarray | None:
    if spec.lr_exchange_beta == 0.0:
        return None
    if spec.range_sep_omega_bohr_inv == 0.0:
        empty = np.zeros((0, n_ao, n_ao), dtype=np.float64)
        empty.setflags(write=False)
        return empty
    if b_tensor_lr is None:
        msg = (
            f"range-separated functional {spec.name!r} (beta={spec.lr_exchange_beta}, "
            f"omega={spec.range_sep_omega_bohr_inv}) requires b_tensor_lr"
        )
        raise ValueError(msg)
    arr = _as_real_array(b_tensor_lr, "b_tensor_lr")
    if arr.ndim != 3 or arr.shape[1:] != (n_ao, n_ao):
        msg = f"b_tensor_lr must have shape (n_aux_lr, {n_ao}, {n_ao}), got {arr.shape}"
        raise ValueError(msg)
    arr = _contiguous_ri_factor(arr)
    # Density and occupied-orbital contractions rely on the same symmetric AO pairs.
    chunk = max(1, min(64, (8 << 20) // (16 * n_ao**2)))
    _check_chunked_finite_and_symmetric(arr, "b_tensor_lr", chunk=chunk)
    return arr


@dataclass(frozen=True)
class _SCFProvenance:
    """Typed provenance bundle propagated from `RIIntegrals` into KS results."""

    geometry_fingerprint: str | None
    basis_fingerprint: str | None
    aux_basis_fingerprint: str | None
    geometry_basis_fingerprint: str | None
    electronic_embedding_fingerprint: str | None
    core_hamiltonian_fingerprint: str | None
    eri_schwarz_tol: float | None
    eri_precision: Literal["fp64", "fp32"] | None


def _extract_provenance(integrals: RIIntegrals) -> _SCFProvenance:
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
    return _SCFProvenance(
        geometry_fingerprint=getattr(integrals, "geometry_fingerprint", None),
        basis_fingerprint=getattr(integrals, "basis_fingerprint", None),
        aux_basis_fingerprint=getattr(integrals, "aux_basis_fingerprint", None),
        geometry_basis_fingerprint=getattr(integrals, "geometry_basis_fingerprint", None),
        electronic_embedding_fingerprint=emb_fp,
        core_hamiltonian_fingerprint=hcore_fp,
        eri_schwarz_tol=getattr(integrals, "eri_schwarz_tol", None),
        eri_precision=_scf_eri_precision(integrals),
    )


def _drop_rebuildable_grid[KSResultT: (RKSResult, UKSResult)](result: KSResultT) -> KSResultT:
    """Release the grid of a driver that built it from its level.

    Its level and fingerprint are enough to rebuild and check it.
    """

    model = result.ks_model
    if model is None or model.grid is None:
        return result
    return replace(result, ks_model=model.without_grid())


def _resolve_bases_for_driver(
    system: MolecularSystem,
    basis: str | BasisSet,
    aux_basis: str | BasisSet | None,
    spherical: bool | None,
) -> tuple[BasisSet, BasisSet]:
    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if spherical is not None and not isinstance(spherical, bool):
        msg = f"spherical must be a bool or None, got {spherical!r}"
        raise ValueError(msg)

    if isinstance(basis, str):
        orb_basis = load_basis(system, basis, spherical=spherical)
    elif isinstance(basis, BasisSet):
        if spherical is not None and basis.spherical != spherical:
            msg = (
                f"spherical={spherical} conflicts with pre-built basis.spherical={basis.spherical}"
            )
            raise ValueError(msg)
        _validate_basis_matches_system(system, basis, "basis")
        orb_basis = basis
    else:
        msg = f"basis must be a basis name string or BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)

    if aux_basis is None:
        try:
            aux_name = default_aux_basis(orb_basis.name, role="jkfit")
        except ValueError as exc:
            msg = (
                f"cannot determine default auxiliary basis for {orb_basis.name!r}, "
                "pass aux_basis explicitly"
            )
            raise ValueError(msg) from exc
        scf_aux = load_basis(system, aux_name)
    elif isinstance(aux_basis, str):
        scf_aux = load_basis(system, aux_basis)
    elif isinstance(aux_basis, BasisSet):
        _validate_basis_matches_system(system, aux_basis, "aux_basis")
        scf_aux = aux_basis
    else:
        msg = (
            "aux_basis must be a basis name string, BasisSet, or None, "
            f"got {type(aux_basis).__name__}"
        )
        raise ValueError(msg)
    return orb_basis, scf_aux


def _orbitals_of_density(
    fock: np.ndarray, ortho: np.ndarray, p_orth: np.ndarray, n_occ: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return the orbitals of a converged density without changing that density.

    Diagonalizing the converged Fock matrix gives the orbitals of the next iteration. For
    separated fragments these can hold an electron on another fragment although the orbital
    gradient is tiny. The energy and the Fock matrix would then belong to another state. Here
    the orbitals are rotated only within the occupied and within the virtual space.

    Args:
        fock: Fock matrix built from the density.
        ortho: Orthogonalizer of shape ``(n_ao, n_mo)``.
        p_orth: Density of one spin in the orthonormal basis.
        n_occ: Number of occupied orbitals.

    Returns:
        Orbital energies, MO coefficients and the occupied orbitals in the orthonormal basis,
        with the occupied orbitals first. ``None`` if an occupation is neither 0 nor 1.
    """

    n_virt = p_orth.shape[0] - n_occ
    occupations, basis = scipy.linalg.eigh(p_orth, check_finite=False)
    expected = np.repeat((0.0, 1.0), (n_virt, n_occ))
    if float(np.max(np.abs(occupations - expected))) > _OCCUPATION_TOL:
        return None
    f_orth = ortho.T @ fock @ ortho
    f_orth = 0.5 * f_orth + 0.5 * f_orth.T
    energies: list[np.ndarray] = []
    orbitals: list[np.ndarray] = []
    for space in (basis[:, n_virt:], basis[:, :n_virt]):
        if space.shape[1] > 0:
            eps, u = scipy.linalg.eigh(space.T @ f_orth @ space, check_finite=False)
            energies.append(eps)
            orbitals.append(space @ u)
    c_orth = np.concatenate(orbitals, axis=1)
    mo_coeff = np.ascontiguousarray(ortho @ c_orth, dtype=np.float64)
    return np.concatenate(energies), mo_coeff, np.ascontiguousarray(c_orth[:, :n_occ])


def _has_lowest_occupied(eps: np.ndarray, n_occ: int, tol: float) -> bool:
    """Return whether no occupied orbital lies above an empty one by more than ``tol``."""

    return n_occ in (0, eps.size) or bool(eps[n_occ - 1] <= eps[n_occ] + tol)


def _is_tentative(guess: SCFGuess | None) -> bool:
    """Return whether the caller discards a run from this guess if it does not converge.

    The solver then gives no warning about the unconverged run.
    """

    return guess is not None and guess._is_tentative


def _warn_about_left_state(
    name: str,
    left: tuple[np.ndarray, ...] | None,
    start: tuple[np.ndarray, ...] | None,
    final: tuple[np.ndarray, ...],
    *,
    converged: bool,
    stacklevel: int,
) -> None:
    """Explain a run that left a stationary state to move electrons to lower orbitals.

    Args:
        name: Method name used in the message.
        left: Density of the first stationary state that the SCF left, or ``None``. This and
            the next two hold one matrix per spin in the orthonormal basis.
        start: Stationary state reached from the ``initial_density`` of the caller, or ``None``.
        final: Density of the result.
        converged: Whether the result is converged.
        stacklevel: Stack level of the warning, counted from the calling function.
    """

    if not converged and left is not None:
        msg = (
            f"{name} is not converged. It reached a stationary state, but moving electrons to "
            "lower orbitals gives a lower energy, and the SCF did not settle there. This is "
            "common for separated fragments, where the functional favors fractional charges."
        )
    elif (
        converged
        and start is not None
        and sum(0.5 * float(np.sum((p - q) ** 2)) for p, q in zip(final, start, strict=True))
        > _SOFT_CHECK_MOVED_ELECTRONS
    ):
        msg = (
            f"{name} did not keep the stationary state reached from initial_density, because "
            "one of its occupied orbitals lies above an empty one. It returns another state."
        )
    else:
        return
    warnings.warn(msg, RuntimeWarning, stacklevel=stacklevel + 1)


def _scf_grid_plan(
    basis: BasisSet, grid: MolecularGrid, spec: FunctionalSpec, budget: int | None,
    *, device_budget: int = 0,
) -> _GridAOPlan:
    """Only SCF builders that release each streamed batch opt into a partial cache."""

    return _plan_grid_ao_cache(
        basis, grid, deriv=1 if spec.is_gga else 0,
        cache_budget_bytes=_AO_CACHE_BUDGET_BYTES if budget is None else budget,
        allow_partial=budget is not None,
        device_budget_bytes=device_budget,
    )


def run_rks(
    integrals: RIIntegrals,
    basis: BasisSet,
    grid: MolecularGrid,
    *,
    functional: str | FunctionalSpec | None = None,
    b_tensor_lr: np.ndarray | None = None,
    config: RKSConfig | None = None,
    initial_density: np.ndarray | None = None,
    initial_guess: SCFGuess | None = None,
) -> RKSResult:
    """Run closed-shell density-fitted molecular RKS SCF on prebuilt integrals.

    With ``converged=True`` the energies, orbitals, density, Fock and XC matrices all describe
    one stationary state. If an occupied orbital of that state lies above an empty one, the
    state is kept only if moving the electrons down does not lower the energy. Otherwise the
    SCF continues from the lower state, and if it does not settle, the result has
    ``converged=False`` and a ``RuntimeWarning`` is raised. This is common for separated
    fragments, where many functionals favor fractional charges. No other test of stability is
    made, so the state need not be the ground state. `analyze_rks_stability` searches for
    orbital rotations that lower the energy.

    Args:
        integrals: Validated `RIIntegrals` container with an even electron
            count.
        basis: Orbital `BasisSet` matching ``integrals.n_ao``.
        grid: Read-only `MolecularGrid` used for XC integration.
        functional: Optional override for the functional name or
            `FunctionalSpec`. Uses ``config.functional`` when omitted.
        b_tensor_lr: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` required when ``lr_exchange_beta != 0``.
        config: Optional `RKSConfig`. Uses defaults when omitted.
        initial_guess: Guess from `project_scf_guess` or `minao_scf_guess` for
            these integrals. Mutually exclusive with `initial_density`.
        initial_density: Optional symmetric ``(n_ao, n_ao)`` initial density
            matrix. Uses the core Hamiltonian guess when omitted. A ``RuntimeWarning``
            is raised if the SCF leaves a stationary state reached from it.

    Returns:
        Frozen `RKSResult` containing converged energies, energy breakdown,
        orbitals, density, Fock and XC matrices, and provenance.

    Raises:
        ValueError: If electron count is odd, dimensions mismatch, overlap is
            not positive semidefinite, or required range-separated integrals
            are missing.
        RuntimeError: If an explicit Metal backend is requested on an
            unsupported host.
    """

    cfg = RKSConfig() if config is None else config
    if not isinstance(cfg, RKSConfig):
        msg = f"config must be an RKSConfig instance, got {type(cfg).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet instance, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid instance, got {type(grid).__name__}"
        raise ValueError(msg)
    if basis.n_ao != integrals.n_ao:
        msg = f"basis.n_ao ({basis.n_ao}) does not match integrals.n_ao ({integrals.n_ao})"
        raise ValueError(msg)
    if integrals.n_electrons % 2 != 0:
        msg = f"closed-shell RI-RKS requires an even electron count, got {integrals.n_electrons}"
        raise ValueError(msg)

    spec = resolve_functional(cfg.functional if functional is None else functional)
    n_occ = integrals.n_electrons // 2
    n_ao = integrals.n_ao
    n_aux = integrals.n_aux
    b_lr = _validate_b_tensor_lr(b_tensor_lr, spec, n_ao)
    fock_bytes, full_plan, lr_plan = _plan_fp32_pair(cfg.backend, integrals, b_lr)
    atomic_cols = _atomic_columns(initial_guess)
    exchange_cols = max((n_occ, *atomic_cols)) if initial_density is None else n_ao
    resolved_grid_backend = resolve_grid_backend(cfg.grid_backend)
    ao_plan = _scf_grid_plan(
        basis, grid, spec, cfg.ao_cache_budget_bytes,
        device_budget=(
            cfg.ao_device_cache_budget_bytes if resolved_grid_backend == "mlx_fp32" else 0
        ),
    )
    _memory.admit_scf(
        integrals,
        channels=1,
        grid_plan=ao_plan,
        grid_fp32=resolved_grid_backend == "mlx_fp32",
        history=min(cfg.diis_space, cfg.max_iterations),
        exchange_columns=exchange_cols if spec.hf_exchange_alpha or b_lr is not None else 0,
        lr_bytes=0 if b_lr is None else b_lr.nbytes,
        fock_bytes=fock_bytes,
    )

    overlap = np.ascontiguousarray(0.5 * (integrals.overlap + integrals.overlap.T))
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
    if n_mo < n_occ:
        msg = f"linearly independent orbital count ({n_mo}) is smaller than n_occ ({n_occ})"
        raise ValueError(msg)

    need_full_k = spec.hf_exchange_alpha != 0.0
    need_lr_k = spec.lr_exchange_beta != 0.0 and b_lr is not None and b_lr.shape[0] > 0
    # Automatic exchange dispatch samples the live Metal allocation.
    ao_cache = ao_plan.materialize() if ao_plan.device_points else None
    rhf_plan_cfg = RHFConfig(
        max_iterations=cfg.max_iterations,
        energy_tol=cfg.energy_tol,
        density_tol=cfg.density_tol,
        grad_tol=cfg.grad_tol,
        diis_space=cfg.diis_space,
        diis_start=cfg.diis_start,
        lindep_ao=cfg.lindep_ao,
        backend=cfg.backend,
        ozaki_workspace_bytes=cfg.ozaki_workspace_bytes,
        ozaki_target_prefix=cfg.ozaki_target_prefix,
        ozaki_min_dim=cfg.ozaki_min_dim,
        ozaki_min_ops=cfg.ozaki_min_ops,
    )
    resolved_backend, blocks, lr_blocks = _plan_ks_exchange(
        rhf_plan_cfg, integrals, b_lr, (n_occ, *atomic_cols), need_full_k=need_full_k,
        has_initial_density=initial_density is not None,
    )
    rhf_exec_cfg = replace(rhf_plan_cfg, backend=resolved_backend)

    ortho = np.ascontiguousarray(
        s_evecs[:, keep] * (1.0 / np.sqrt(s_evals[keep]))[None, :],
        dtype=np.float64,
    )
    h_raw = integrals.kinetic + integrals.nuclear
    h_core = np.ascontiguousarray(0.5 * (h_raw + h_raw.T), dtype=np.float64)
    b_tensor = integrals.b_tensor
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    e_nuc = integrals.nuclear_repulsion_energy

    if ao_cache is None:
        ao_cache = ao_plan.materialize()

    c_occ: np.ndarray | None
    if initial_guess is not None:
        _validate_scf_guess(
            initial_guess, integrals, spin=0, lindep_ao=cfg.lindep_ao,
            channels=1, other_start=initial_density,
        )
        (density,), (c_occ,) = initial_guess._start(1)
        if not atomic_cols:
            initial_density = density
        # A sum of atomic densities is no state that the caller chose, so it
        # follows the rules of the default start below.
    elif initial_density is None:
        _, _, c_occ, p_spin, p_orth, _ = _diagonalize_spin_fock(h_core, ortho, n_occ)
        density = 2.0 * p_spin
    else:
        density = _validate_initial_density(initial_density, n_ao)
        c_occ = None
    if initial_guess is not None or initial_density is not None:
        s_x = overlap @ ortho
        p_orth = 0.5 * (s_x.T @ density @ s_x)

    diis = PulayDIIS(max_space=cfg.diis_space) if cfg.diis_space > 0 else None
    gemm_infos: list[GemmInfo] = []
    prev_e_tot: float | None = None
    prev_density: np.ndarray | None = None
    prev_fock: np.ndarray | None = None
    converged = False
    returned: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    held: tuple | None = None
    held_energy = 0.0
    p_left: tuple[np.ndarray, ...] | None = None
    p_start: tuple[np.ndarray, ...] | None = None
    iterations = 0
    max_err = float("inf")
    fock = h_core
    v_xc = np.zeros((n_ao, n_ao), dtype=np.float64)
    e_1e = 0.0
    e_j = 0.0
    e_x_hf = 0.0
    e_xc = 0.0
    e_elec = 0.0
    e_tot = e_nuc
    n_elec_int = 0.0

    allocator_ctx = bounded_qc_allocator() if resolved_backend != "cpu" else nullcontext()
    stream_ctx = mx.stream(mx.gpu) if resolved_backend == "mlx_fp32" else nullcontext()
    with allocator_ctx, stream_ctx:
        fp32_jk = fp32_lr = None
        try:
            if resolved_backend == "mlx_fp32":
                fp32_jk = _MetalFP32KSJKBuilder(b_tensor, plan=full_plan)
                if lr_plan is not None:
                    assert b_lr is not None
                    fp32_lr = _MetalFP32KSJKBuilder(b_lr, plan=lr_plan)
            for it in range(1, cfg.max_iterations + 1):
                iterations = it
                # The factor of an atomic start has its own width.
                width = -1 if it == 1 else 0
                if resolved_backend == "mlx_fp32":
                    assert fp32_jk is not None
                    coulomb, k_half, step_infos = fp32_jk.build_rks_jk(
                        density,
                        c_occ,
                        need_k=need_full_k,
                    )
                    assert coulomb is not None
                    gemm_infos.extend(step_infos)
                else:
                    v_aux = b_flat @ density.ravel()
                    coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
                    coulomb = 0.5 * (coulomb + coulomb.T)
                    if need_full_k:
                        if c_occ is not None:
                            k_half, step_infos = _build_exchange_half(
                                b_tensor,
                                c_occ,
                                p_blk=blocks[width],
                                config=rhf_exec_cfg,
                            )
                            gemm_infos.extend(step_infos)
                        elif resolved_backend == "ozaki":
                            k_half, step_infos = _build_exchange_half_from_density_ozaki(
                                b_tensor,
                                density,
                                config=rhf_exec_cfg,
                            )
                            gemm_infos.extend(step_infos)
                        else:
                            k_half = _build_exchange_half_from_density(b_tensor, density)
                    else:
                        k_half = np.zeros((n_ao, n_ao), dtype=np.float64)

                if need_lr_k:
                    assert b_lr is not None
                    if resolved_backend == "mlx_fp32":
                        assert fp32_lr is not None
                        _, k_lr_half, infos = fp32_lr.build_rks_jk(
                            density, c_occ, need_k=True, need_j=False,
                        )
                        gemm_infos.extend(_lr_routes(infos, from_density=c_occ is None))
                    elif resolved_backend == "ozaki":
                        if c_occ is None:
                            k_lr_half, infos = _build_exchange_half_from_density_ozaki(
                                b_lr, density, config=rhf_exec_cfg,
                            )
                        else:
                            k_lr_half, infos = _build_exchange_half(
                                b_lr, c_occ, p_blk=lr_blocks[width], config=rhf_exec_cfg,
                            )
                        gemm_infos.extend(_lr_routes(infos, from_density=c_occ is None))
                    elif c_occ is not None:
                        k_lr_half = _build_lr_exchange_from_mo(b_lr, c_occ)
                    else:
                        k_lr_half = 0.5 * build_lr_exchange_matrix(b_lr, density)
                else:
                    k_lr_half = np.zeros((n_ao, n_ao), dtype=np.float64)

                e_xc, v_xc, n_elec_int = build_vxc_matrix(
                    basis,
                    grid,
                    density,
                    spec,
                    ao_cache=ao_cache,
                    grid_backend=resolved_grid_backend,
                    density_floor=cfg.density_floor,
                )

                k_eff_half = spec.hf_exchange_alpha * k_half + spec.lr_exchange_beta * k_lr_half
                fock = h_core + coulomb - k_eff_half + v_xc
                fock = np.ascontiguousarray(0.5 * (fock + fock.T), dtype=np.float64)

                e_1e = float(np.sum(density * h_core))
                e_j = 0.5 * float(np.sum(density * coulomb))
                e_x_hf = -0.5 * float(np.sum(density * k_eff_half))
                e_elec = e_1e + e_j + e_x_hf + e_xc
                e_tot = e_elec + e_nuc

                if not (np.all(np.isfinite(fock)) and math.isfinite(e_tot)):
                    msg = f"RI-RKS Fock matrix or energy diverged at iteration {it}"
                    raise _SCFConvergenceError(msg)

                if held is not None:
                    if e_tot >= held_energy - _MOVED_ENERGY_MARGIN_HA:
                        density, p_orth, fock, v_xc, returned, max_err, *energies = held
                        e_1e, e_j, e_x_hf, e_xc, e_elec, e_tot, n_elec_int = energies
                        converged = True
                        break
                    if p_left is None:
                        p_left = (held[1], held[1])
                    held = None

                comm = fock @ density @ overlap - overlap @ density @ fock
                err_orth = ortho.T @ comm @ ortho
                max_err = float(np.max(np.abs(err_orth)))

                is_first = it == 1 and initial_density is not None
                is_stationary = is_first and max_err <= cfg.grad_tol
                if it >= 2 and prev_e_tot is not None and prev_density is not None:
                    delta_e = abs(e_tot - prev_e_tot)
                    rms_d = float(np.linalg.norm(density - prev_density)) / n_ao
                    is_stationary = (
                        delta_e <= cfg.energy_tol
                        and rms_d <= cfg.density_tol
                        and max_err <= cfg.grad_tol
                    )
                returned = (
                    _orbitals_of_density(fock, ortho, p_orth, n_occ) if is_stationary else None
                )
                can_move_down = returned is not None and not _has_lowest_occupied(
                    returned[0], n_occ, cfg.grad_tol
                )
                if returned is not None and not can_move_down and not is_first:
                    converged = True
                    break

                if it == cfg.max_iterations and not is_first:
                    break

                if is_first and is_stationary:
                    p_start = (p_orth, p_orth)
                if can_move_down:
                    # Compare with the energy of the lowest orbitals of this Fock matrix. The
                    # extrapolation would return to this density, so restart it.
                    held = (density, p_orth, fock, v_xc, returned, max_err)
                    held += (e_1e, e_j, e_x_hf, e_xc, e_elec, e_tot, n_elec_int)
                    held_energy = e_tot
                    if diis is not None:
                        diis = PulayDIIS(max_space=cfg.diis_space)
                    f_step = fock
                else:
                    f_step = (
                        diis.update(fock, err_orth)
                        if diis is not None and it >= cfg.diis_start
                        else fock
                    )
                    if cfg.damping > 0.0 and prev_fock is not None:
                        f_step = (1.0 - cfg.damping) * f_step + cfg.damping * prev_fock
                        f_step = 0.5 * (f_step + f_step.T)

                _, _, c_occ_next, p_spin, p_orth_next, _ = _diagonalize_spin_fock(
                    f_step, ortho, n_occ
                )
                density_next = 2.0 * p_spin
                if is_first and returned is not None and not can_move_down:
                    rms_d1 = float(np.linalg.norm(density_next - density)) / n_ao
                    if rms_d1 <= cfg.density_tol:
                        converged = True
                        break

                prev_density = density
                prev_fock = fock
                prev_e_tot = e_tot
                density = density_next
                c_occ = c_occ_next
                p_orth = p_orth_next
        finally:
            if fp32_lr is not None:
                fp32_lr.close()
            if fp32_jk is not None:
                fp32_jk.close()

    if converged:
        assert returned is not None
        eps, mo_coeff, _ = returned
    else:
        eps, mo_coeff, _, p_spin, _, _ = _diagonalize_spin_fock(fock, ortho, n_occ)
        density = 2.0 * p_spin
    _warn_about_left_state(
        "RI-RKS",
        None if _is_tentative(initial_guess) else p_left,
        p_left if p_start is None and initial_density is not None else p_start,
        (p_orth, p_orth),
        converged=converged,
        stacklevel=2,
    )
    prov = _extract_provenance(integrals)
    return RKSResult(
        converged=converged,
        iterations=iterations,
        total_energy=e_tot,
        electronic_energy=e_elec,
        nuclear_repulsion_energy=e_nuc,
        one_electron_energy=e_1e,
        coulomb_energy=e_j,
        exact_exchange_energy=e_x_hf,
        xc_energy=e_xc,
        integrated_electrons=n_elec_int,
        functional=spec.name,
        grid_level=grid.level,
        grid_points=grid.n_grid,
        orbital_energies=eps,
        mo_coefficients=mo_coeff,
        density_matrix=density,
        overlap_matrix=overlap,
        fock_matrix=fock,
        vxc_matrix=v_xc,
        n_occ=n_occ,
        n_mo=n_mo,
        # Pure functionals build no exchange, so an Ozaki request runs no Ozaki product.
        backend_used=(
            "cpu" if resolved_backend == "ozaki" and not gemm_infos else resolved_backend
        ),
        grid_backend_used=resolved_grid_backend,
        gemm_info=tuple(gemm_infos),
        max_diis_error=max_err,
        geometry_fingerprint=prov.geometry_fingerprint,
        basis_fingerprint=prov.basis_fingerprint,
        aux_basis_fingerprint=prov.aux_basis_fingerprint,
        geometry_basis_fingerprint=prov.geometry_basis_fingerprint,
        electronic_embedding_fingerprint=prov.electronic_embedding_fingerprint,
        core_hamiltonian_fingerprint=prov.core_hamiltonian_fingerprint,
        eri_schwarz_tol=prov.eri_schwarz_tol,
        ks_model=KSModel.from_inputs(spec, cfg.density_floor, grid),
        eri_precision=prov.eri_precision,
    )


def run_ri_rks(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    config: RKSConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
    initial_density: np.ndarray | None = None,
) -> RKSResult:
    """Build RI integrals, molecular grid, and run closed-shell RI-RKS SCF.

    Supports semilocal (`LDA`, `PBE`, `BLYP`), global hybrid (`PBE0`, `B3LYP`),
    and range-separated hybrid (`CAM-B3LYP`) functionals with optional QM/MM
    electrostatic embedding via `PointChargeField`.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        functional: Optional functional name or `FunctionalSpec` overriding
            ``config.functional``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            the bundled ``jkfit`` pairing for ``basis``.
        grid: Optional pre-built `MolecularGrid`. Built automatically at
            ``grid_level`` when omitted.
        grid_level: Optional quadrature grid level overriding
            ``config.grid_level`` when ``grid`` is omitted.
        config: Optional `RKSConfig`. Uses defaults when omitted.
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
            Defaults to ``"auto"``.
        initial_density: Optional symmetric ``(n_ao, n_ao)`` initial density
            matrix.

    Returns:
        Frozen `RKSResult` with converged energies, orbitals, potentials, and
        provenance metadata.

    Raises:
        ValueError: If ``system`` is open-shell or any basis, grid, embedding,
            or SCF input is invalid.
        RuntimeError: If an explicit GPU backend is requested on an unsupported
            host.
    """

    cfg = RKSConfig() if config is None else config
    if not isinstance(cfg, RKSConfig):
        msg = f"config must be an RKSConfig instance, got {type(cfg).__name__}"
        raise ValueError(msg)
    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if system.spin != 0 or system.n_electrons % 2 != 0:
        msg = (
            "closed-shell RI-RKS requires spin == 0 and an even electron count, "
            f"got spin={system.spin}, n_electrons={system.n_electrons}"
        )
        raise ValueError(msg)

    if grid is not None and grid_level is not None:
        msg = "pass either grid or grid_level, not both"
        raise ValueError(msg)
    spec = resolve_functional(cfg.functional if functional is None else functional)
    orb_basis, scf_aux = _resolve_bases_for_driver(system, basis, aux_basis, spherical)
    mol_grid = (
        build_molecular_grid(system, level=cfg.grid_level if grid_level is None else grid_level)
        if grid is None
        else grid
    )
    integrals = build_ri_integrals(
        system,
        orb_basis,
        aux_basis=scf_aux,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        point_charges=point_charges,
    )
    b_lr: np.ndarray | None = None
    if spec.lr_exchange_beta != 0.0:
        b_lr = build_ri_b_lr_tensor(
            orb_basis,
            scf_aux,
            spec.range_sep_omega_bohr_inv,
            lindep=lindep,
            pair_screen_tol=pair_screen_tol,
        )
    result = run_rks(
        integrals,
        orb_basis,
        mol_grid,
        functional=spec,
        b_tensor_lr=b_lr,
        config=cfg,
        initial_density=initial_density,
    )
    return result if grid is not None else _drop_rebuildable_grid(result)


def run_uks(
    integrals: RIIntegrals,
    basis: BasisSet,
    grid: MolecularGrid,
    *,
    spin: int | None = None,
    functional: str | FunctionalSpec | None = None,
    b_tensor_lr: np.ndarray | None = None,
    config: UKSConfig | None = None,
    initial_density: tuple[np.ndarray, np.ndarray] | None = None,
    initial_guess: SCFGuess | None = None,
) -> UKSResult:
    """Run open-shell density-fitted molecular UKS SCF on prebuilt integrals.

    With ``converged=True`` the energies, orbitals, densities, Fock and XC matrices all
    describe one stationary state. If an occupied orbital of that state lies above an empty
    one, as in some open-shell atoms, the state is kept only if moving the electrons down does
    not lower the energy. Otherwise the SCF continues from the lower state, and if it does not
    settle, the result has ``converged=False`` and a ``RuntimeWarning`` is raised. This is
    common for separated fragments, where many functionals favor fractional charges. With PBE
    correlation the SCF always continues, and the test below applies.

    PBE correlation (``"pbe"`` and ``"pbe0"``) can hold an electron on the wrong
    fragment of a separated system, because its potential diverges where one spin
    density vanishes. For these functionals the converged state is tested with a
    softened potential. The SCF is then repeated once, through a softened solution,
    in three cases:

    - An electron would move. Unless the repeated SCF ends in a lower state that
      passes the test, the result has ``converged=False`` and a
      ``RuntimeWarning`` is raised. This is common for separated ions such as
      He2+ or F- and H, where these functionals favor fractional charges.
    - The SCF did not converge. The new state is used if it converges, passes the
      test and is not higher in energy.
    - ``spin_contamination`` exceeds 0.5, as for a fragment in the wrong spin
      state. The new state must also be lower, unless the first SCF did not
      converge. Broken-symmetry states that are already the lowest are kept, but
      take longer. The softened solution then starts from the default guess, and
      otherwise from the densities of the first SCF.

    If the first SCF converged and the repeated SCF finds a lower energy but does not
    settle there, the first state is returned with a ``RuntimeWarning``.

    This removes known kinds of wrong states and does not prove that the result is
    the ground state. There is no test and no repeated SCF if
    ``config.density_floor`` is 1e-4 or more.

    Args:
        integrals: Validated `RIIntegrals` container.
        basis: Orbital `BasisSet` matching ``integrals.n_ao``.
        grid: Read-only `MolecularGrid` used for XC integration.
        spin: Spin excess ``n_alpha - n_beta >= 0``. Defaults to
            ``integrals.n_electrons % 2``.
        functional: Optional override for the functional name or
            `FunctionalSpec`. Uses ``config.functional`` when omitted.
        b_tensor_lr: Optional precomputed range-separated RI tensor
            ``B_lr(omega)`` required when ``lr_exchange_beta != 0``.
        config: Optional `UKSConfig`. Uses defaults when omitted.
        initial_guess: Guess from `project_scf_guess` or `minao_scf_guess` for
            these integrals. Mutually exclusive with `initial_density`. This guess
            keeps automatic charge-transfer recovery enabled.
        initial_density: Optional ``(P_alpha, P_beta)`` symmetric AO density
            matrices. Cannot be combined with ``config.mix_homo_lumo=True``.
            The SCF is never repeated then. If the softened test finds that an
            electron would move, the state is kept with a ``RuntimeWarning``, so
            this is the way to keep a chosen charge state. A ``RuntimeWarning`` is
            also raised if the SCF leaves a stationary state reached from it.

    Returns:
        Frozen `UKSResult` containing converged energies, energy breakdown,
        spin diagnostics, alpha and beta orbitals, densities, Fock and XC
        matrices, and provenance.

    Raises:
        ValueError: If spin parity, orbital counts, overlap PSD check, or
            inputs are invalid.
        RuntimeError: If an explicit Metal backend is requested on an
            unsupported host.
    """

    def solve(
        stage_config: UKSConfig | None, start: tuple[np.ndarray, np.ndarray] | None,
        guess: SCFGuess | None = None,
    ) -> tuple[UKSResult, float | None]:
        return _run_uks_scf(
            integrals,
            basis,
            grid,
            spin=spin,
            functional=functional,
            b_tensor_lr=b_tensor_lr,
            config=stage_config,
            initial_density=start,
            is_start_chosen=initial_density is not None,
            initial_guess=guess,
        )

    result, moved = solve(config, initial_density, initial_guess)
    if moved is None:
        return result
    is_suspect = moved > _SOFT_CHECK_MOVED_ELECTRONS
    reason = (
        f"a state with charge moved between fragments appears to be lower. {result.functional!r} "
        "can hold an electron back, because its correlation potential diverges where a spin "
        "density vanishes."
    )
    if initial_density is not None:
        if is_suspect:
            msg = f"RI-UKS kept the state reached from initial_density, but {reason}"
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return result

    cfg = UKSConfig() if config is None else config
    restart_cfg = replace(cfg, mix_homo_lumo=False)
    soft_cfg = replace(restart_cfg, density_floor=_SOFT_CHECK_DENSITY_FLOOR)
    if result.spin_contamination > _RESTART_SPIN_CONTAMINATION:
        # A fragment in the wrong spin state needs one move in each spin channel. The test
        # sees single moves, and a softened SCF from this state would stay in it. Start again.
        soft, _ = solve(replace(soft_cfg, mix_homo_lumo=cfg.mix_homo_lumo), None)
    elif is_suspect or not result.converged:
        soft, _ = solve(soft_cfg, (result.density_matrix_alpha, result.density_matrix_beta))
    else:
        return result
    retry, retry_moved = solve(restart_cfg, (soft.density_matrix_alpha, soft.density_matrix_beta))
    is_lower = retry.total_energy < result.total_energy - _SOFT_CHECK_ENERGY_MARGIN_HA
    is_higher = retry.total_energy > result.total_energy + _SOFT_CHECK_ENERGY_MARGIN_HA
    is_settled = retry.converged and retry_moved <= _SOFT_CHECK_MOVED_ELECTRONS
    stages = (result, soft, retry)
    if is_settled and (is_lower or not (result.converged or is_higher)):
        result, is_suspect = retry, False
    elif is_suspect:
        msg = (
            f"RI-UKS is reported as not converged: {reason} Restarting did not settle in that "
            "state. Check the charge on each fragment. To keep a chosen state, pass its densities "
            "as initial_density."
        )
        if not _is_tentative(initial_guess):
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        result = retry if is_lower else result
    elif result.converged and is_lower:
        msg = (
            "RI-UKS converged, but repeating the SCF found a lower energy and did not settle "
            "there. The returned state is not the ground state. Try damping, a level shift or "
            "another initial_density."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return replace(
        result,
        converged=result.converged and not is_suspect,
        charge_transfer_suspected=is_suspect,
        iterations=sum(stage.iterations for stage in stages),
        gemm_info=tuple(info for stage in stages for info in stage.gemm_info),
    )


def _softened_moved_electrons(
    v_xc: tuple[np.ndarray, np.ndarray],
    v_soft: tuple[np.ndarray, np.ndarray],
    mo_energies: tuple[np.ndarray, np.ndarray],
    mo_coefficients: tuple[np.ndarray, np.ndarray],
    n_occ: tuple[int, int],
) -> float:
    """Count electrons that leave the occupied space when ``v_soft`` replaces ``v_xc``."""

    moved = 0.0
    for v, v_s, eps, c, n in zip(v_xc, v_soft, mo_energies, mo_coefficients, n_occ, strict=True):
        f_mo = np.diag(eps) + c.T @ (v_s - v) @ c
        _, u = scipy.linalg.eigh(0.5 * (f_mo + f_mo.T), check_finite=False)
        moved += n - float(np.sum(u[:n, :n] ** 2))
    return moved


def _run_uks_scf(
    integrals: RIIntegrals,
    basis: BasisSet,
    grid: MolecularGrid,
    *,
    spin: int | None,
    functional: str | FunctionalSpec | None,
    b_tensor_lr: np.ndarray | None,
    config: UKSConfig | None,
    initial_density: tuple[np.ndarray, np.ndarray] | None,
    is_start_chosen: bool,
    initial_guess: SCFGuess | None = None,
) -> tuple[UKSResult, float | None]:
    """Run one UKS SCF. Also return its softened-check electron count, or None if not checked.

    ``is_start_chosen`` tells an ``initial_density`` of the caller from one of a repeated SCF.
    """

    cfg = UKSConfig() if config is None else config
    if not isinstance(cfg, UKSConfig):
        msg = f"config must be a UKSConfig instance, got {type(cfg).__name__}"
        raise ValueError(msg)
    if not isinstance(integrals, RIIntegrals):
        msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
        raise ValueError(msg)
    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet instance, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(grid, MolecularGrid):
        msg = f"grid must be a MolecularGrid instance, got {type(grid).__name__}"
        raise ValueError(msg)
    if basis.n_ao != integrals.n_ao:
        msg = f"basis.n_ao ({basis.n_ao}) does not match integrals.n_ao ({integrals.n_ao})"
        raise ValueError(msg)
    if (initial_density is not None or initial_guess is not None) and cfg.mix_homo_lumo:
        msg = "mix_homo_lumo=True cannot be combined with explicit initial_density"
        raise ValueError(msg)

    resolved_spin = (
        integrals.n_electrons % 2 if spin is None else _require_nonneg_int(spin, "spin")
    )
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

    spec = resolve_functional(cfg.functional if functional is None else functional)
    b_lr = _validate_b_tensor_lr(b_tensor_lr, spec, n_ao)
    fock_bytes, full_plan, lr_plan = _plan_fp32_pair(cfg.backend, integrals, b_lr)
    atomic_cols = _atomic_columns(initial_guess)
    exchange_cols = max((n_alpha, *atomic_cols)) if initial_density is None else n_ao
    resolved_grid_backend = resolve_grid_backend(cfg.grid_backend)
    ao_plan = _scf_grid_plan(
        basis, grid, spec, cfg.ao_cache_budget_bytes,
        device_budget=(
            cfg.ao_device_cache_budget_bytes if resolved_grid_backend == "mlx_fp32" else 0
        ),
    )
    _memory.admit_scf(
        integrals,
        channels=2,
        grid_plan=ao_plan,
        grid_fp32=resolved_grid_backend == "mlx_fp32",
        history=min(cfg.diis_space, cfg.max_iterations),
        exchange_columns=exchange_cols if spec.hf_exchange_alpha or b_lr is not None else 0,
        lr_bytes=0 if b_lr is None else b_lr.nbytes,
        fock_bytes=fock_bytes,
    )

    overlap = np.ascontiguousarray(0.5 * (integrals.overlap + integrals.overlap.T))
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

    need_full_k = spec.hf_exchange_alpha != 0.0
    need_lr_k = spec.lr_exchange_beta != 0.0 and b_lr is not None and b_lr.shape[0] > 0
    # Keep these panels through the final spin and stationarity checks.
    ao_cache = ao_plan.materialize() if ao_plan.device_points else None
    uhf_plan_cfg = UHFConfig(
        max_iterations=cfg.max_iterations,
        energy_tol=cfg.energy_tol,
        density_tol=cfg.density_tol,
        grad_tol=cfg.grad_tol,
        diis_space=cfg.diis_space,
        diis_start=cfg.diis_start,
        damping=cfg.damping,
        level_shift=cfg.level_shift,
        lindep_ao=cfg.lindep_ao,
        mix_homo_lumo=cfg.mix_homo_lumo,
        backend=cfg.backend,
        ozaki_workspace_bytes=cfg.ozaki_workspace_bytes,
        ozaki_target_prefix=cfg.ozaki_target_prefix,
        ozaki_min_dim=cfg.ozaki_min_dim,
        ozaki_min_ops=cfg.ozaki_min_ops,
    )
    resolved_backend, blocks, lr_blocks = _plan_ks_exchange(
        uhf_plan_cfg, integrals, b_lr, (n_alpha, n_beta, *atomic_cols), need_full_k=need_full_k,
        has_initial_density=initial_density is not None,
    )
    uhf_exec_cfg = replace(uhf_plan_cfg, backend=resolved_backend)

    ortho = np.ascontiguousarray(
        s_evecs[:, keep] * (1.0 / np.sqrt(s_evals[keep]))[None, :],
        dtype=np.float64,
    )
    h_raw = integrals.kinetic + integrals.nuclear
    h_core = np.ascontiguousarray(0.5 * (h_raw + h_raw.T), dtype=np.float64)
    # PBE correlation has no finite potential where one spin density vanishes. The potential,
    # and with it the virtual orbital energies, can still move by 0.1 Ha after the usual
    # criteria are met.
    has_steep_vxc = spec.is_gga and spec.pbe_c_weight != 0.0 and n_beta > 0
    uses_fp32 = "mlx_fp32" in (resolved_backend, resolved_grid_backend)
    vxc_tol = max(
        _VXC_CONSISTENCY_TOL_FP32_HA if uses_fp32 else _VXC_CONSISTENCY_TOL_HA,
        10.0 * cfg.grad_tol,
    )

    b_tensor = integrals.b_tensor
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    e_nuc = integrals.nuclear_repulsion_energy

    if ao_cache is None:
        ao_cache = ao_plan.materialize()

    def build_vxc(
        p_alpha: np.ndarray, p_beta: np.ndarray, floor: float
    ) -> tuple[float, np.ndarray, np.ndarray, float]:
        return build_vxc_matrix_uks(
            basis,
            grid,
            p_alpha,
            p_beta,
            spec,
            ao_cache=ao_cache,
            grid_backend=resolved_grid_backend,
            density_floor=floor,
        )

    def orbitals_of_densities() -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None:
        alpha = _orbitals_of_density(f_a, ortho, p_orth_a, n_alpha)
        beta = _orbitals_of_density(f_b, ortho, p_orth_b, n_beta)
        return None if alpha is None or beta is None else (alpha, beta)

    def can_move_down() -> bool:
        return returned is not None and not (
            _has_lowest_occupied(returned[0][0], n_alpha, cfg.grad_tol)
            and _has_lowest_occupied(returned[1][0], n_beta, cfg.grad_tol)
        )

    def current_state() -> tuple:
        energies = (e_1e, e_j, e_x_hf, e_xc, e_elec, e_tot, n_elec_int)
        matrices = (p_a, p_b, p_orth_a, p_orth_b, f_a, f_b, v_xc_a, v_xc_b)
        return *matrices, returned, max_err, *energies

    def is_vxc_settled(p_alpha: np.ndarray, p_beta: np.ndarray) -> bool:
        if not has_steep_vxc:
            return True
        _, v_a, v_b, _ = build_vxc(p_alpha, p_beta, cfg.density_floor)
        mismatch = max(np.max(np.abs(v_a - v_xc_a)), np.max(np.abs(v_b - v_xc_b)))
        return bool(mismatch <= vxc_tol)

    c_occ_a: np.ndarray | None
    c_occ_b: np.ndarray | None
    if initial_guess is not None:
        _validate_scf_guess(
            initial_guess, integrals, spin=resolved_spin, lindep_ao=cfg.lindep_ao,
            channels=2, other_start=initial_density,
        )
        (p_a, p_b), (c_occ_a, c_occ_b) = initial_guess._start(2)
        if not atomic_cols:
            initial_density = (p_a, p_b)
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
        p_a, p_b = _validate_initial_density_pair(initial_density, n_ao)
        c_occ_a = c_occ_b = None
    if initial_guess is not None or initial_density is not None:
        s_x = overlap @ ortho
        p_orth_a = s_x.T @ p_a @ s_x
        p_orth_a = 0.5 * (p_orth_a + p_orth_a.T)
        p_orth_b = s_x.T @ p_b @ s_x
        p_orth_b = 0.5 * (p_orth_b + p_orth_b.T)

    diis = _JointUHFDIIS(max_space=cfg.diis_space) if cfg.diis_space > 0 else None
    gemm_infos: list[GemmInfo] = []
    prev_e_tot: float | None = None
    prev_p_a: np.ndarray | None = None
    prev_p_b: np.ndarray | None = None
    prev_f_a: np.ndarray | None = None
    prev_f_b: np.ndarray | None = None
    converged = False
    returned: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None = None
    held: tuple | None = None
    held_energy = 0.0
    p_left: tuple[np.ndarray, ...] | None = None
    p_start: tuple[np.ndarray, ...] | None = None
    iterations = 0
    max_err = float("inf")
    f_a = h_core
    f_b = h_core
    v_xc_a = np.zeros((n_ao, n_ao), dtype=np.float64)
    v_xc_b = np.zeros((n_ao, n_ao), dtype=np.float64)
    e_1e = 0.0
    e_j = 0.0
    e_x_hf = 0.0
    e_xc = 0.0
    e_elec = 0.0
    e_tot = e_nuc
    n_elec_int = 0.0

    allocator_ctx = bounded_qc_allocator() if resolved_backend != "cpu" else nullcontext()
    stream_ctx = mx.stream(mx.gpu) if resolved_backend == "mlx_fp32" else nullcontext()
    with allocator_ctx, stream_ctx:
        fp32_jk = fp32_lr = None
        try:
            if resolved_backend == "mlx_fp32":
                fp32_jk = _MetalFP32KSJKBuilder(b_tensor, plan=full_plan)
                if lr_plan is not None:
                    assert b_lr is not None
                    fp32_lr = _MetalFP32KSJKBuilder(b_lr, plan=lr_plan)
            for it in range(1, cfg.max_iterations + 1):
                iterations = it
                # The factor of an atomic start has its own width in both spins.
                w_a, w_b = (-1, -1) if it == 1 and atomic_cols else (0, 1)
                p_tot = p_a + p_b
                if resolved_backend == "mlx_fp32":
                    assert fp32_jk is not None
                    coulomb, k_a, k_b, step_infos = fp32_jk.build_uks_jk(
                        p_tot,
                        p_a,
                        p_b,
                        c_occ_a,
                        c_occ_b,
                        need_k=need_full_k,
                    )
                    assert coulomb is not None
                    gemm_infos.extend(step_infos)
                else:
                    v_aux = b_flat @ p_tot.ravel()
                    coulomb = (v_aux @ b_flat).reshape(n_ao, n_ao)
                    coulomb = 0.5 * (coulomb + coulomb.T)
                    if need_full_k:
                        if resolved_backend == "ozaki":
                            k_a, infos_a = _ozaki_spin_exchange(
                                b_tensor, p_a, c_occ_a, blocks[w_a], uhf_exec_cfg,
                            )
                            gemm_infos.extend(infos_a)
                            k_b, infos_b = _ozaki_spin_exchange(
                                b_tensor, p_b, c_occ_b, blocks[w_b], uhf_exec_cfg,
                            )
                            gemm_infos.extend(infos_b)
                        else:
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
                    else:
                        k_a = np.zeros((n_ao, n_ao), dtype=np.float64)
                        k_b = np.zeros((n_ao, n_ao), dtype=np.float64)

                if need_lr_k and resolved_backend == "mlx_fp32":
                    assert fp32_lr is not None
                    _, k_lr_a, k_lr_b, infos = fp32_lr.build_uks_jk(
                        p_tot, p_a, p_b, c_occ_a, c_occ_b, need_k=True, need_j=False,
                    )
                    gemm_infos.extend(_lr_routes(infos, from_density=c_occ_a is None))
                elif need_lr_k and resolved_backend == "ozaki":
                    assert b_lr is not None
                    k_lr_a, infos_a = _ozaki_spin_exchange(
                        b_lr, p_a, c_occ_a, lr_blocks[w_a], uhf_exec_cfg,
                    )
                    k_lr_b, infos_b = _ozaki_spin_exchange(
                        b_lr, p_b, c_occ_b, lr_blocks[w_b], uhf_exec_cfg,
                    )
                    gemm_infos.extend(_lr_routes(infos_a, from_density=c_occ_a is None))
                    gemm_infos.extend(_lr_routes(infos_b, from_density=c_occ_b is None))
                elif need_lr_k:
                    assert b_lr is not None
                    k_lr_a = (
                        _build_lr_exchange_from_mo(b_lr, c_occ_a)
                        if c_occ_a is not None
                        else build_lr_exchange_matrix(b_lr, p_a)
                    )
                    k_lr_b = (
                        _build_lr_exchange_from_mo(b_lr, c_occ_b)
                        if c_occ_b is not None
                        else build_lr_exchange_matrix(b_lr, p_b)
                    )
                else:
                    k_lr_a = np.zeros((n_ao, n_ao), dtype=np.float64)
                    k_lr_b = np.zeros((n_ao, n_ao), dtype=np.float64)

                e_xc, v_xc_a, v_xc_b, n_elec_int = build_vxc(p_a, p_b, cfg.density_floor)

                k_eff_a = spec.hf_exchange_alpha * k_a + spec.lr_exchange_beta * k_lr_a
                k_eff_b = spec.hf_exchange_alpha * k_b + spec.lr_exchange_beta * k_lr_b

                f_a = np.ascontiguousarray(h_core + coulomb - k_eff_a + v_xc_a, dtype=np.float64)
                f_a = 0.5 * (f_a + f_a.T)
                f_b = np.ascontiguousarray(h_core + coulomb - k_eff_b + v_xc_b, dtype=np.float64)
                f_b = 0.5 * (f_b + f_b.T)

                e_1e = float(np.sum(p_tot * h_core))
                e_j = 0.5 * float(np.sum(p_tot * coulomb))
                e_x_hf = -0.5 * (
                    float(np.sum(p_a * k_eff_a)) + float(np.sum(p_b * k_eff_b))
                )
                e_elec = e_1e + e_j + e_x_hf + e_xc
                e_tot = e_elec + e_nuc

                if not (
                    np.all(np.isfinite(f_a))
                    and np.all(np.isfinite(f_b))
                    and math.isfinite(e_tot)
                ):
                    msg = f"RI-UKS Fock matrix or energy diverged at iteration {it}"
                    raise _SCFConvergenceError(msg)

                if held is not None:
                    if e_tot >= held_energy - _MOVED_ENERGY_MARGIN_HA and not has_steep_vxc:
                        p_a, p_b, p_orth_a, p_orth_b, f_a, f_b, v_xc_a, v_xc_b = held[:8]
                        returned, max_err, *energies = held[8:]
                        e_1e, e_j, e_x_hf, e_xc, e_elec, e_tot, n_elec_int = energies
                        converged = True
                        break
                    if p_left is None:
                        p_left = (held[2], held[3])
                    held = None

                if c_occ_a is not None:
                    f_orth_a = ortho.T @ f_a @ ortho
                    f_orth_a = 0.5 * (f_orth_a + f_orth_a.T)
                    err_a = f_orth_a @ p_orth_a - p_orth_a @ f_orth_a
                else:
                    comm_a = f_a @ p_a @ overlap - overlap @ p_a @ f_a
                    err_a = ortho.T @ comm_a @ ortho
                if c_occ_b is not None:
                    f_orth_b = ortho.T @ f_b @ ortho
                    f_orth_b = 0.5 * (f_orth_b + f_orth_b.T)
                    err_b = f_orth_b @ p_orth_b - p_orth_b @ f_orth_b
                else:
                    comm_b = f_b @ p_b @ overlap - overlap @ p_b @ f_b
                    err_b = ortho.T @ comm_b @ ortho
                max_err = max(float(np.max(np.abs(err_a))), float(np.max(np.abs(err_b))))
                if not math.isfinite(max_err):
                    msg = f"RI-UKS orbital gradient diverged at iteration {it}"
                    raise _SCFConvergenceError(msg)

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
                        returned = orbitals_of_densities()
                        is_out_of_order = can_move_down()
                        needs_step = (
                            is_out_of_order
                            or has_steep_vxc
                            or cfg.level_shift > 0.0
                            or returned is None
                        )
                        if not needs_step:
                            converged = True
                            break
                        _, _, c_a_u, p_a_u, p_orth_a_u, _ = _diagonalize_spin_fock(
                            f_a, ortho, n_alpha
                        )
                        _, _, c_b_u, p_b_u, p_orth_b_u, _ = _diagonalize_spin_fock(
                            f_b, ortho, n_beta
                        )
                        rms_unsh = max(
                            float(np.linalg.norm(p_a_u - p_a)) / n_ao,
                            float(np.linalg.norm(p_b_u - p_b)) / n_ao,
                        )
                        must_leave = (
                            is_out_of_order
                            or returned is None
                            or (cfg.level_shift > 0.0 and rms_unsh > cfg.density_tol)
                        )
                        if not must_leave and is_vxc_settled(p_a_u, p_b_u):
                            converged = True
                            break
                        if it == cfg.max_iterations:
                            break
                        if is_out_of_order:
                            # Compare with the energy of the lowest orbitals.
                            held, held_energy = current_state(), e_tot
                        # The extrapolation would return to these densities, so restart it.
                        if diis is not None and must_leave:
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
                    f_step_a = 0.5 * (f_step_a + f_step_a.T)
                    f_step_b = 0.5 * (f_step_b + f_step_b.T)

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

                if it == 1 and max_err <= cfg.grad_tol:
                    if cfg.level_shift > 0.0:
                        _, _, c_a_u, p_a_u, p_orth_a_u, _ = _diagonalize_spin_fock(
                            f_a, ortho, n_alpha
                        )
                        _, _, c_b_u, p_b_u, p_orth_b_u, _ = _diagonalize_spin_fock(
                            f_b, ortho, n_beta
                        )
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
                    if is_start_chosen:
                        p_start = (p_orth_a, p_orth_b)
                    returned = orbitals_of_densities()
                    is_out_of_order = can_move_down()
                    if (
                        returned is not None
                        and not is_out_of_order
                        and rms_d1 <= cfg.density_tol
                        and de1 <= cfg.energy_tol
                        and tr_err <= cfg.density_tol
                        and is_vxc_settled(p_a_u, p_b_u)
                    ):
                        converged = True
                        break
                    if is_out_of_order:
                        held, held_energy = current_state(), e_tot
                    if is_out_of_order or (
                        cfg.level_shift > 0.0 and rms_d1 > cfg.density_tol
                    ):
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
            if fp32_lr is not None:
                fp32_lr.close()
            if fp32_jk is not None:
                fp32_jk.close()

    if converged:
        assert returned is not None
        (eps_a, c_a, c_orth_occ_a_f), (eps_b, c_b, c_orth_occ_b_f) = returned
        p_a_f, p_b_f = p_a, p_b
    else:
        eps_a, c_a, _, p_a_f, _, c_orth_occ_a_f = _diagonalize_spin_fock(f_a, ortho, n_alpha)
        eps_b, c_b, _, p_b_f, _, c_orth_occ_b_f = _diagonalize_spin_fock(f_b, ortho, n_beta)
    # `run_uks` explains unconverged runs with a steep potential itself.
    if converged or not has_steep_vxc:
        _warn_about_left_state(
            "RI-UKS",
            None if _is_tentative(initial_guess) else p_left,
            p_left if p_start is None and is_start_chosen else p_start,
            (p_orth_a, p_orth_b),
            converged=converged,
            stacklevel=4,
        )
    s_squared, spin_contamination, multiplicity = _compute_spin_diagnostics(
        c_orth_occ_a_f,
        c_orth_occ_b_f,
        n_alpha,
        n_beta,
    )
    is_checked = has_steep_vxc and cfg.density_floor < _SOFT_CHECK_DENSITY_FLOOR
    moved = 0.0 if is_checked else None
    if converged and is_checked:
        _, v_soft_a, v_soft_b, _ = build_vxc(p_a_f, p_b_f, _SOFT_CHECK_DENSITY_FLOOR)
        moved = _softened_moved_electrons(
            (v_xc_a, v_xc_b), (v_soft_a, v_soft_b), (eps_a, eps_b), (c_a, c_b), (n_alpha, n_beta)
        )
    prov = _extract_provenance(integrals)
    result = UKSResult(
        converged=converged,
        iterations=iterations,
        total_energy=e_tot,
        electronic_energy=e_elec,
        nuclear_repulsion_energy=e_nuc,
        one_electron_energy=e_1e,
        coulomb_energy=e_j,
        exact_exchange_energy=e_x_hf,
        xc_energy=e_xc,
        integrated_electrons=n_elec_int,
        functional=spec.name,
        grid_level=grid.level,
        grid_points=grid.n_grid,
        mo_energies_alpha=eps_a,
        mo_energies_beta=eps_b,
        mo_coefficients_alpha=c_a,
        mo_coefficients_beta=c_b,
        density_matrix_alpha=p_a_f,
        density_matrix_beta=p_b_f,
        overlap_matrix=overlap,
        fock_matrix_alpha=f_a,
        fock_matrix_beta=f_b,
        vxc_matrix_alpha=v_xc_a,
        vxc_matrix_beta=v_xc_b,
        n_alpha=n_alpha,
        n_beta=n_beta,
        n_mo=n_mo,
        spin=resolved_spin,
        s_squared=s_squared,
        spin_contamination=spin_contamination,
        multiplicity=multiplicity,
        # Pure functionals build no exchange, so an Ozaki request runs no Ozaki product.
        backend_used=(
            "cpu" if resolved_backend == "ozaki" and not gemm_infos else resolved_backend
        ),
        grid_backend_used=resolved_grid_backend,
        gemm_info=tuple(gemm_infos),
        max_diis_error=max_err,
        geometry_fingerprint=prov.geometry_fingerprint,
        basis_fingerprint=prov.basis_fingerprint,
        aux_basis_fingerprint=prov.aux_basis_fingerprint,
        geometry_basis_fingerprint=prov.geometry_basis_fingerprint,
        electronic_embedding_fingerprint=prov.electronic_embedding_fingerprint,
        core_hamiltonian_fingerprint=prov.core_hamiltonian_fingerprint,
        eri_schwarz_tol=prov.eri_schwarz_tol,
        ks_model=KSModel.from_inputs(spec, cfg.density_floor, grid),
        eri_precision=prov.eri_precision,
    )
    return result, moved


def run_ri_uks(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    functional: str | FunctionalSpec | None = None,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    config: UKSConfig | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
    initial_density_alpha: np.ndarray | None = None,
    initial_density_beta: np.ndarray | None = None,
) -> UKSResult:
    """Build RI integrals, molecular grid, and run open-shell RI-UKS SCF.

    Supports semilocal (`LDA`, `PBE`, `BLYP`), global hybrid (`PBE0`, `B3LYP`),
    and range-separated hybrid (`CAM-B3LYP`) functionals with optional QM/MM
    electrostatic embedding via `PointChargeField`.

    Args:
        system: Target `MolecularSystem` in Bohr with any valid ``spin >= 0``.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        functional: Optional functional name or `FunctionalSpec` overriding
            ``config.functional``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            the bundled ``jkfit`` pairing for ``basis``.
        grid: Optional pre-built `MolecularGrid`. Built automatically at
            ``grid_level`` when omitted.
        grid_level: Optional quadrature grid level overriding
            ``config.grid_level`` when ``grid`` is omitted.
        config: Optional `UKSConfig`. Uses defaults when omitted.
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
            Defaults to ``"auto"``.
        initial_density_alpha: Optional symmetric ``(n_ao, n_ao)`` initial
            alpha density matrix. Must be paired with ``initial_density_beta``.
            See `run_uks` for how a state reached this way is treated.
        initial_density_beta: Optional symmetric ``(n_ao, n_ao)`` initial beta
            density matrix. Must be paired with ``initial_density_alpha``.

    Returns:
        Frozen `UKSResult` with converged energies, spin diagnostics, orbitals,
        potentials, and provenance metadata.

    Raises:
        ValueError: If only one of ``initial_density_alpha`` and
            ``initial_density_beta`` is provided, or if any input is invalid.
        RuntimeError: If an explicit GPU backend is requested on an unsupported
            host.
    """

    cfg = UKSConfig() if config is None else config
    if not isinstance(cfg, UKSConfig):
        msg = f"config must be a UKSConfig instance, got {type(cfg).__name__}"
        raise ValueError(msg)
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

    if grid is not None and grid_level is not None:
        msg = "pass either grid or grid_level, not both"
        raise ValueError(msg)
    spec = resolve_functional(cfg.functional if functional is None else functional)
    orb_basis, scf_aux = _resolve_bases_for_driver(system, basis, aux_basis, spherical)
    mol_grid = (
        build_molecular_grid(system, level=cfg.grid_level if grid_level is None else grid_level)
        if grid is None
        else grid
    )
    integrals = build_ri_integrals(
        system,
        orb_basis,
        aux_basis=scf_aux,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        point_charges=point_charges,
    )
    b_lr: np.ndarray | None = None
    if spec.lr_exchange_beta != 0.0:
        b_lr = build_ri_b_lr_tensor(
            orb_basis,
            scf_aux,
            spec.range_sep_omega_bohr_inv,
            lindep=lindep,
            pair_screen_tol=pair_screen_tol,
        )
    result = run_uks(
        integrals,
        orb_basis,
        mol_grid,
        spin=system.spin,
        functional=spec,
        b_tensor_lr=b_lr,
        config=cfg,
        initial_density=init_pair,
    )
    return result if grid is not None else _drop_rebuildable_grid(result)
