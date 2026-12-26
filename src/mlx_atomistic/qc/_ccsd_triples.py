"""Closed-shell perturbative triples (T) engine for RI-CCSD in float64."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import scipy.linalg

_TRIPLES_OVVV_CAP_BYTES = 64 << 20
_SEMICANON_OFFDIAG_TOL = 1e-12


def _rotation_block_size(n_aux: int, n_o: int, n_v: int) -> int:
    bytes_per_p = max(1, 8 * (n_o**2 + n_o * n_v + n_v**2))
    return max(1, min(n_aux, _TRIPLES_OVVV_CAP_BYTES // bytes_per_p))


def _ovvv_cache_plan(n_o: int, n_v: int) -> tuple[int, bool, int]:
    slice_bytes = max(1, 8 * n_v**3)
    return (
        slice_bytes,
        n_o * slice_bytes <= _TRIPLES_OVVV_CAP_BYTES,
        max(3, _TRIPLES_OVVV_CAP_BYTES // slice_bytes),
    )


def _triples_workspace_bytes(
    n_aux: int, n_o: int, n_v: int, *, has_ovov: bool, rotate: bool
) -> int:
    """Estimate new arrays above the caller's live MO factors and amplitudes."""
    doubles = (n_o * n_v) ** 2
    ooov = n_o**3 * n_v
    fock = 6 * (n_o**2 + n_v**2) + 4 * n_o * n_v + n_o + n_v
    rotated = rotation = 0
    if rotate:
        factor_values = n_o**2 + n_o * n_v + n_v**2
        rotated = doubles + n_aux * factor_values
        rotation = max(
            4 * doubles,
            rotated + 3 * _rotation_block_size(n_aux, n_o, n_v) * factor_values,
        )

    slice_bytes, cache_all, cache_limit = _ovvv_cache_plan(n_o, n_v)
    # In LRU mode, the next slice is allocated before the oldest is evicted.
    cache_peak = n_o if cache_all else min(n_o, cache_limit + 1)
    ovov = 0 if has_ovov and not rotate else doubles
    build_ooov = 8 * (rotated + 2 * ooov)
    loop = 8 * (rotated + ooov + doubles + ovov + n_aux * n_v)
    loop += (cache_peak + 8) * slice_bytes  # Energy cube, summands and denominator work.
    return 8 * fock + max(8 * rotation, build_ooov, loop)


def _rotate_t2_mo(
    t2: np.ndarray,
    u_o: np.ndarray,
    u_v: np.ndarray,
) -> np.ndarray:
    """Transform doubles amplitudes ``t2[i, j, a, b]`` into a rotated MO basis."""

    out = np.ascontiguousarray(
        np.einsum("ip,jq,ar,bs,ijab->pqrs", u_o, u_o, u_v, u_v, t2, optimize=True),
        dtype=np.float64,
    )
    return 0.5 * out + 0.5 * out.transpose(1, 0, 3, 2)


def _rotate_b_three_center(
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    u_o: np.ndarray,
    u_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate MO three-center RI blocks by orthogonal matrices ``u_o`` and ``u_v``."""

    n_aux, n_o, n_v = b_ov.shape
    b_oo_rot = np.empty((n_aux, n_o, n_o), dtype=np.float64)
    b_ov_rot = np.empty((n_aux, n_o, n_v), dtype=np.float64)
    b_vv_rot = np.empty((n_aux, n_v, n_v), dtype=np.float64)

    # Chunk along auxiliary index to keep scratch bounded.
    p_blk = _rotation_block_size(n_aux, n_o, n_v)
    u_o_t = np.ascontiguousarray(u_o.T)
    u_v_t = np.ascontiguousarray(u_v.T)

    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        oo_blk = np.matmul(u_o_t, np.matmul(b_oo[p0:p1], u_o))
        b_oo_rot[p0:p1] = 0.5 * oo_blk + 0.5 * oo_blk.transpose(0, 2, 1)
        del oo_blk
        b_ov_rot[p0:p1] = np.matmul(u_o_t, np.matmul(b_ov[p0:p1], u_v))
        vv_blk = np.matmul(u_v_t, np.matmul(b_vv[p0:p1], u_v))
        b_vv_rot[p0:p1] = 0.5 * vv_blk + 0.5 * vv_blk.transpose(0, 2, 1)
        del vv_blk

    return b_oo_rot, b_ov_rot, b_vv_rot


def _semicanonicalize_for_triples(
    t1: np.ndarray,
    t2: np.ndarray,
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    f_oo: np.ndarray,
    f_vv: np.ndarray,
    f_ov: np.ndarray,
    ovov: np.ndarray | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Ensure active occupied and virtual Fock blocks are diagonal for (T)."""

    f_oo_sym = 0.5 * f_oo + 0.5 * f_oo.T
    f_vv_sym = 0.5 * f_vv + 0.5 * f_vv.T
    off_oo = float(np.max(np.abs(f_oo_sym - np.diag(np.diag(f_oo_sym)))))
    off_vv = float(np.max(np.abs(f_vv_sym - np.diag(np.diag(f_vv_sym)))))

    if off_oo <= _SEMICANON_OFFDIAG_TOL and off_vv <= _SEMICANON_OFFDIAG_TOL:
        eps_o = np.ascontiguousarray(np.diag(f_oo_sym), dtype=np.float64)
        eps_v = np.ascontiguousarray(np.diag(f_vv_sym), dtype=np.float64)
        return t1, t2, b_oo, b_ov, b_vv, eps_o, eps_v, f_ov, ovov

    eps_o, u_o = scipy.linalg.eigh(f_oo_sym, check_finite=False)
    eps_v, u_v = scipy.linalg.eigh(f_vv_sym, check_finite=False)
    if min(t1.shape) <= 1:
        return t1, t2, b_oo, b_ov, b_vv, eps_o, eps_v, f_ov, ovov
    t1_rot = np.ascontiguousarray(u_o.T @ t1 @ u_v, dtype=np.float64)
    t2_rot = _rotate_t2_mo(t2, u_o, u_v)
    f_ov_rot = np.ascontiguousarray(u_o.T @ f_ov @ u_v, dtype=np.float64)
    b_oo_rot, b_ov_rot, b_vv_rot = _rotate_b_three_center(b_oo, b_ov, b_vv, u_o, u_v)
    return t1_rot, t2_rot, b_oo_rot, b_ov_rot, b_vv_rot, eps_o, eps_v, f_ov_rot, None


def compute_triples_from_mo(
    t1: np.ndarray,
    t2: np.ndarray,
    b_oo: np.ndarray,
    b_ov: np.ndarray,
    b_vv: np.ndarray,
    f_oo: np.ndarray,
    f_vv: np.ndarray,
    f_ov: np.ndarray,
    *,
    ovov: np.ndarray | None = None,
) -> float:
    """Compute the closed-shell perturbative triples correction ``E_(T)``.

    Implements the spin-free Raghavachari et al. (1989) and non-Brillouin
    Watts, Gauss, and Bartlett (1993) ``(T)`` correction using three-center RI
    factors without allocating any ``(v, v, v, v)`` tensor. When the active
    ``f_oo`` or ``f_vv`` Fock blocks contain off-diagonal entries above
    ``1e-12``, amplitudes and RI tensors are rotated to the semicanonical basis
    so ``E_(T)`` remains invariant under active occupied-occupied and
    virtual-virtual orbital rotations.

    Args:
        t1: Converged singles amplitudes ``(n_occ_act, n_virt)``.
        t2: Converged doubles amplitudes ``(n_occ_act, n_occ_act, n_virt, n_virt)``.
        b_oo: Active occupied-occupied RI factor ``(n_aux, n_occ_act, n_occ_act)``.
        b_ov: Active occupied-virtual RI factor ``(n_aux, n_occ_act, n_virt)``.
        b_vv: Active virtual-virtual RI factor ``(n_aux, n_virt, n_virt)``.
        f_oo: Active occupied-occupied MO Fock matrix ``(n_occ_act, n_occ_act)``.
        f_vv: Active virtual-virtual MO Fock matrix ``(n_virt, n_virt)``.
        f_ov: Active occupied-virtual MO Fock matrix ``(n_occ_act, n_virt)``.
        ovov: Optional precomputed ``(ia|jb)`` tensor of shape
            ``(n_occ_act, n_virt, n_occ_act, n_virt)``.

    Returns:
        Perturbative triples correlation energy ``E_(T)`` in Hartree.

    Raises:
        ValueError: If semicanonical occupied-virtual orbital energy gaps are
            non-positive or non-finite.
    """

    n_o, n_v = t1.shape
    if n_o == 0 or n_v == 0:
        return 0.0

    (
        t1_s,
        t2_s,
        b_oo_s,
        b_ov_s,
        b_vv_s,
        eps_o,
        eps_v,
        f_ov_s,
        ovov_s,
    ) = _semicanonicalize_for_triples(t1, t2, b_oo, b_ov, b_vv, f_oo, f_vv, f_ov, ovov)

    if not (np.all(np.isfinite(eps_o)) and np.all(np.isfinite(eps_v))):
        msg = "semicanonical orbital energies must be finite for (T)"
        raise ValueError(msg)
    if float(np.max(eps_o)) >= float(np.min(eps_v)):
        msg = "RI-CCSD(T) requires strictly positive active virtual-occupied energy gaps"
        raise ValueError(msg)

    # Closed-shell triple excitations vanish identically by Pauli exclusion
    # unless at least two active occupied and two virtual spatial orbitals exist.
    if n_o <= 1 or n_v <= 1:
        return 0.0

    n_aux = b_ov_s.shape[0]
    # Build (o, o, o, v) and (o, v, o, v) MO integrals via BLAS DGEMM.
    b_oo_2d = np.ascontiguousarray(b_oo_s.reshape(n_aux, n_o * n_o))
    b_ov_2d = np.ascontiguousarray(b_ov_s.reshape(n_aux, n_o * n_v))
    # ooov[j, l, i, a] = (jl|ia) -> store as ooov_ji[j, i, a, l] for fast GEMM.
    ooov_raw = (b_oo_2d.T @ b_ov_2d).reshape(n_o, n_o, n_o, n_v)
    ooov_ji = np.ascontiguousarray(ooov_raw.transpose(0, 2, 3, 1))
    del ooov_raw, b_oo_2d, b_oo_s

    ovov_arr = (
        (b_ov_2d.T @ b_ov_2d).reshape(n_o, n_v, n_o, n_v) if ovov_s is None else ovov_s
    )

    # Pre-transpose t2 once and reuse a zero-copy view for both contractions:
    # t2_dc[k, j] = t2[k, j].T of shape (n_v, n_v) -> (d, c)
    # t2_lbc[k] = t2_dc[k].reshape(n_o, n_v * n_v) -> (l, b, c)
    t2_dc = np.ascontiguousarray(t2_s.transpose(0, 1, 3, 2))
    t2_lbc = t2_dc.reshape(n_o, n_o, n_v * n_v)

    # Precompute G_i[a, b, d] = (ia|bd) if total fits within 64 MiB, else use a
    # bounded LRU cache (minimum 3 slices so (i, j, k) never thrash inside a triple).
    b_vv_2d = np.ascontiguousarray(b_vv_s.reshape(n_aux, n_v * n_v))
    ovvv_full: np.ndarray | None = None
    ovvv_cache: OrderedDict[int, np.ndarray] = OrderedDict()
    _, cache_all, max_cached_slices = _ovvv_cache_plan(n_o, n_v)

    if cache_all:
        ovvv_full = (b_ov_2d.T @ b_vv_2d).reshape(n_o, n_v * n_v, n_v)

    def get_ovvv_2d(occ_idx: int) -> np.ndarray:
        if ovvv_full is not None:
            return ovvv_full[occ_idx]
        cached = ovvv_cache.get(occ_idx)
        if cached is not None:
            ovvv_cache.move_to_end(occ_idx)
            return cached
        b_i = np.ascontiguousarray(b_ov_s[:, occ_idx, :].T)
        g_i = (b_i @ b_vv_2d).reshape(n_v * n_v, n_v)
        ovvv_cache[occ_idx] = g_i
        if len(ovvv_cache) > max_cached_slices:
            ovvv_cache.popitem(last=False)
        return g_i

    def build_w_part(p: int, q: int, r: int) -> np.ndarray:
        # w_part[a, b, c] = sum_d (pa|bd) t2[r, q, c, d] - sum_l (ql|pa) t2[r, l, c, b]
        g_p = get_ovvv_2d(p)
        p1 = (g_p @ t2_dc[r, q]).reshape(n_v, n_v, n_v)
        p2 = (ooov_ji[q, p] @ t2_lbc[r]).reshape(n_v, n_v, n_v)
        return p1 - p2

    e_vvv = eps_v[:, None, None] + eps_v[None, :, None] + eps_v[None, None, :]
    has_f_ov = bool(np.max(np.abs(f_ov_s)) > 0.0)
    e_triples = 0.0

    for i in range(n_o):
        for j in range(i + 1):
            for k in range(j + 1):
                if i == j == k:
                    continue

                if i == j:
                    p_iik = build_w_part(i, i, k)
                    p_iki = build_w_part(i, k, i)
                    p_kii = build_w_part(k, i, i)
                    w_abc = (
                        p_iik
                        + p_iik.transpose(1, 0, 2)
                        + p_iki.transpose(0, 2, 1)
                        + p_iki.transpose(2, 0, 1)
                        + p_kii.transpose(1, 2, 0)
                        + p_kii.transpose(2, 1, 0)
                    )
                    del p_iik, p_iki, p_kii
                    mult = 1.0
                elif j == k:
                    p_ijj = build_w_part(i, j, j)
                    p_jij = build_w_part(j, i, j)
                    p_jji = build_w_part(j, j, i)
                    w_abc = (
                        p_ijj
                        + p_ijj.transpose(0, 2, 1)
                        + p_jij.transpose(1, 0, 2)
                        + p_jij.transpose(1, 2, 0)
                        + p_jji.transpose(2, 0, 1)
                        + p_jji.transpose(2, 1, 0)
                    )
                    del p_ijj, p_jij, p_jji
                    mult = 1.0
                else:
                    w_abc = (
                        build_w_part(i, j, k)
                        + build_w_part(i, k, j).transpose(0, 2, 1)
                        + build_w_part(j, i, k).transpose(1, 0, 2)
                        + build_w_part(j, k, i).transpose(2, 0, 1)
                        + build_w_part(k, i, j).transpose(1, 2, 0)
                        + build_w_part(k, j, i).transpose(2, 1, 0)
                    )
                    mult = 2.0

                v_abc = (
                    ovov_arr[i, :, j, :][:, :, None] * t1_s[k][None, None, :]
                    + ovov_arr[i, :, k, :][:, None, :] * t1_s[j][None, :, None]
                    + ovov_arr[j, :, k, :][None, :, :] * t1_s[i][:, None, None]
                )
                if has_f_ov:
                    v_abc = (
                        v_abc
                        + f_ov_s[i][:, None, None] * t2_s[j, k][None, :, :]
                        + f_ov_s[j][None, :, None] * t2_s[i, k][:, None, :]
                        + f_ov_s[k][None, None, :] * t2_s[i, j][:, :, None]
                    )

                x_abc = w_abc + v_abc
                del v_abc
                z_abc = (
                    4.0 * x_abc
                    + x_abc.transpose(1, 2, 0)
                    + x_abc.transpose(2, 0, 1)
                    - 2.0 * x_abc.transpose(1, 0, 2)
                    - 2.0 * x_abc.transpose(2, 1, 0)
                    - 2.0 * x_abc.transpose(0, 2, 1)
                )
                del x_abc
                denom = (eps_o[i] + eps_o[j] + eps_o[k]) - e_vvv
                e_triples += mult * float(np.sum((w_abc * z_abc) / denom))
                del w_abc, z_abc, denom

    return float(e_triples)
