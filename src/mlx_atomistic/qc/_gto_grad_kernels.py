"""Vectorized float64 analytic McMurchie-Davidson GTO integral derivative kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Literal

import numpy as np

from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _TWO_PI_5_2,
    _ao_indices_for_shell_chunk,
    _build_single_center_cart_h,
    _check_finite_array,
    _contraction_primitives,
    _coulomb_r_tensor,
    _gaussian_pair_decay,
    _hermite_e_1d,
    _shell_slice_chunks,
    _transform_2d_block,
    _tuv_add_table,
    _tuv_count,
    _tuv_index_map,
    _tuv_list,
)
from mlx_atomistic.qc._spherical import cart_exponents, cart_to_sph_matrix, n_cart
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.integrals import _as_real_f64_contiguous, _validate_basis_matches_system
from mlx_atomistic.qc.molecule import MolecularSystem

_ERI3C_GRAD_SCRATCH_CAP_BYTES = 64 << 20
_ERI2C_GRAD_SCRATCH_CAP_BYTES = 32 << 20
_NUC_GRAD_SCRATCH_CAP_BYTES = 32 << 20
# Each packed entry needs at most two FP64 values and one flat index at once.
_GAMMA_GATHER_ENTRIES = 32_768


@dataclass(frozen=True)
class _GradSubShell:
    """Single-contraction shell view carrying parent atom index and AO slice."""

    atom_index: int
    ang: int
    center: np.ndarray
    exponents: np.ndarray
    eff_coeffs: np.ndarray
    ao_start: int
    ao_stop: int
    spherical: bool


class _ThreeCenterPairs:
    """AO offsets and symmetry factors for one screened shell-pair chunk."""

    def __init__(
        self, subs: list[_GradSubShell], pairs: list[tuple[int, int]], n_ao: int
    ) -> None:
        # Every pair in a chunk has the same angular momenta and contraction widths.
        first, second = (subs[i] for i in pairs[0])
        a = np.array([subs[i].ao_start for i, _ in pairs], dtype=np.intp)
        b = np.array([subs[j].ao_start for _, j in pairs], dtype=np.intp)
        left = a[:, None, None] + np.arange(first.ao_stop - first.ao_start)[None, :, None]
        right = b[:, None, None] + np.arange(second.ao_stop - second.ao_start)[None, None, :]
        self.forward = (left * n_ao + right).ravel()
        self.reverse = (right * n_ao + left).ravel()
        self.weight = np.array([1.0 if i == j else 2.0 for i, j in pairs])

    def gather(self, gamma: np.ndarray, auxiliary: np.ndarray, chunk_bytes: int) -> np.ndarray:
        """Pack (shell pair, AO product, auxiliary) without copying full AO planes."""
        # The public entry points already ensure a C-contiguous FP64 density.
        flat = gamma.reshape(-1)
        offsets = auxiliary * (gamma.shape[1] * gamma.shape[2])
        width = self.forward.size
        out = np.empty((width, auxiliary.size), dtype=np.float64)
        limit = max(1, min(_GAMMA_GATHER_ENTRIES, chunk_bytes // 32))
        step = max(1, limit // width)
        for p in range(0, width, limit):
            sl = slice(p, p + limit)
            for q in range(0, offsets.size, step):
                base = offsets[q : q + step, None]
                values = flat[base + self.forward[sl]]
                values += flat[base + self.reverse[sl]]
                out[sl, q : q + step] = values.T
                del values
        packed = out.reshape(self.weight.size, -1, auxiliary.size)
        packed *= 0.5
        packed *= self.weight[:, None, None]
        return packed


@dataclass(frozen=True)
class _AuxGradLGroup:
    """Flattened auxiliary primitives grouped by angular momentum with atom indices."""

    ang: int
    spherical: bool
    n_func: int
    subshells: tuple[_GradSubShell, ...]
    prim_starts: np.ndarray
    ao_starts: np.ndarray
    atom_indices: np.ndarray
    exponents: np.ndarray
    centers: np.ndarray
    eff_coeffs: np.ndarray
    sph_scale_bra: np.ndarray | None
    sph_scale_ket: np.ndarray | None
    cart_h_bra: np.ndarray | None
    cart_h_ket: np.ndarray | None


def _expand_basis_grad(basis: BasisSet) -> list[_GradSubShell]:
    """Split general-contraction shells into single-contraction subshells."""

    subshells: list[_GradSubShell] = []
    offset = 0
    for sh in basis.shells:
        ang = sh.angular_momentum
        n_func = sh.n_functions_per_contraction
        for col in range(sh.n_contractions):
            exponents, eff_c = _contraction_primitives(sh, col)
            subshells.append(
                _GradSubShell(
                    atom_index=sh.atom_index,
                    ang=ang,
                    center=sh.center_bohr,
                    exponents=exponents,
                    eff_coeffs=eff_c,
                    ao_start=offset,
                    ao_stop=offset + n_func,
                    spherical=sh.spherical,
                )
            )
            offset += n_func
    return subshells


def _group_shell_pairs_by_l_grad(
    subs: list[_GradSubShell],
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Group upper-triangular shell pairs canonicalized so ``l_left <= l_right``."""

    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    n_sub = len(subs)
    for i in range(n_sub):
        li = subs[i].ang
        for j in range(i, n_sub):
            lj = subs[j].ang
            if li <= lj:
                buckets.setdefault((li, lj), []).append((i, j))
            else:
                buckets.setdefault((lj, li), []).append((j, i))
    return buckets


def _group_aux_by_l_grad(subs: list[_GradSubShell], *, spherical: bool) -> list[_AuxGradLGroup]:
    by_l: dict[int, list[_GradSubShell]] = {}
    for sh in subs:
        by_l.setdefault(sh.ang, []).append(sh)

    groups: list[_AuxGradLGroup] = []
    for ang in sorted(by_l):
        shells = tuple(by_l[ang])
        n_func = (2 * ang + 1) if spherical else n_cart(ang)
        starts: list[int] = []
        ao_starts: list[int] = []
        atom_indices: list[int] = []
        exp_list: list[np.ndarray] = []
        cen_list: list[np.ndarray] = []
        coef_list: list[np.ndarray] = []
        cursor = 0
        for sh in shells:
            starts.append(cursor)
            ao_starts.append(sh.ao_start)
            atom_indices.append(sh.atom_index)
            n_p = sh.exponents.size
            cursor += n_p
            exp_list.append(sh.exponents)
            cen_list.append(np.broadcast_to(sh.center, (n_p, 3)))
            coef_list.append(sh.eff_coeffs)

        exps = np.concatenate(exp_list)
        centers = np.ascontiguousarray(np.concatenate(cen_list, axis=0), dtype=np.float64)
        eff_c = np.concatenate(coef_list)
        if spherical:
            with np.errstate(**_IGNORE_FP):
                scale_bra = eff_c * np.power(2.0 * exps, -ang)
            if not np.all(np.isfinite(scale_bra)):
                msg = "auxiliary spherical shell scaling overflowed to non-finite values"
                raise ValueError(msg)
            sign_ket = -1.0 if (ang & 1) else 1.0
            scale_ket = scale_bra * sign_ket
            cart_h_bra = None
            cart_h_ket = None
        else:
            scale_bra = None
            scale_ket = None
            with np.errstate(**_IGNORE_FP):
                cart_h_bra = _build_single_center_cart_h(ang, exps, eff_c, apply_ket_sign=False)
                cart_h_ket = _build_single_center_cart_h(ang, exps, eff_c, apply_ket_sign=True)
            if not np.all(np.isfinite(cart_h_bra)) or not np.all(np.isfinite(cart_h_ket)):
                msg = "auxiliary Cartesian Hermite table overflowed to non-finite values"
                raise ValueError(msg)

        groups.append(
            _AuxGradLGroup(
                ang=ang,
                spherical=spherical,
                n_func=n_func,
                subshells=shells,
                prim_starts=np.asarray(starts, dtype=np.intp),
                ao_starts=np.asarray(ao_starts, dtype=np.intp),
                atom_indices=np.asarray(atom_indices, dtype=np.intp),
                exponents=exps,
                centers=centers,
                eff_coeffs=eff_c,
                sph_scale_bra=scale_bra,
                sph_scale_ket=scale_ket,
                cart_h_bra=cart_h_bra,
                cart_h_ket=cart_h_ket,
            )
        )
    return groups


@lru_cache(maxsize=256)
def _tuv_add_table_shifted(
    l_bra: int,
    l_ket: int,
    axis: int,
    *,
    bra_exact_deg: bool,
    ket_exact_deg: bool,
) -> np.ndarray:
    """Return index table mapping ``(tuv_bra, tuv_ket) -> tuv_total + e_axis``."""

    bra_triples = cart_exponents(l_bra) if bra_exact_deg else _tuv_list(l_bra)
    ket_triples = cart_exponents(l_ket) if ket_exact_deg else _tuv_list(l_ket)
    tot_map = _tuv_index_map(l_bra + l_ket + 1)
    dx = 1 if axis == 0 else 0
    dy = 1 if axis == 1 else 0
    dz = 1 if axis == 2 else 0
    table = np.empty((len(bra_triples), len(ket_triples)), dtype=np.intp)
    for ib, (tb, ub, vb) in enumerate(bra_triples):
        for ik, (tk, uk, vk) in enumerate(ket_triples):
            table[ib, ik] = tot_map[(tb + tk + dx, ub + uk + dy, vb + vk + dz)]
    table.setflags(write=False)
    return table


def _resolve_n_atoms(bases: tuple[BasisSet, ...], n_atoms: int | None) -> int:
    max_atom = max(sh.atom_index for b in bases for sh in b.shells)
    if n_atoms is None:
        return max_atom + 1
    if isinstance(n_atoms, bool) or not isinstance(n_atoms, (int, np.integer)):
        msg = f"n_atoms must be a positive integer or None, got {n_atoms!r}"
        raise ValueError(msg)
    n_val = int(n_atoms)
    if n_val <= max_atom:
        msg = f"n_atoms ({n_val}) must exceed maximum shell atom_index ({max_atom})"
        raise ValueError(msg)
    return n_val


def _aux_grad_screening_log_scale(
    aux_subs: list[_GradSubShell],
    max_gamma_abs: float,
) -> float:
    """Return a conservative log scale for auxiliary derivatives and ``gamma_3c``."""

    max_log = 0.0
    log_two_pi_5_2 = math.log(_TWO_PI_5_2)
    log_gamma = math.log(max(1.0, max_gamma_abs)) if math.isfinite(max_gamma_abs) else math.inf
    if not math.isfinite(log_gamma):
        return math.inf
    with np.errstate(**_IGNORE_FP):
        for sh in aux_subs:
            abs_c = np.abs(sh.eff_coeffs)
            nz = abs_c > 0.0
            if not np.any(nz):
                continue
            q = sh.exponents[nz]
            # Include one extra derivative power of max(1, 2*q) for aux-center shifts.
            log_q_term = (
                log_two_pi_5_2
                + np.log(abs_c[nz])
                - 1.5 * np.log(q)
                + np.maximum(0.0, np.log(2.0 * q))
                + log_gamma
            )
            if sh.ang > 0:
                log_q_term = log_q_term + sh.ang * np.maximum(0.0, -np.log(2.0 * q))
            local_max = float(np.max(log_q_term))
            if not math.isfinite(local_max):
                return math.inf
            if local_max > max_log:
                max_log = local_max
    return max_log


def _collect_ao_pair_batch_grad(
    subs: list[_GradSubShell],
    pairs: list[tuple[int, int]],
    l_a: int,
    l_b: int,
    *,
    screen_tol: float,
    log_aux_scale: float = 0.0,
) -> tuple[
    list[tuple[int, int]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Flatten primitive pairs with exponents ``(alpha, beta)`` for derivative kernels."""

    kept_pairs: list[tuple[int, int]] = []
    starts: list[int] = []
    alpha_chunks: list[np.ndarray] = []
    beta_chunks: list[np.ndarray] = []
    p_chunks: list[np.ndarray] = []
    p_pos_chunks: list[np.ndarray] = []
    pa_chunks: list[np.ndarray] = []
    pb_chunks: list[np.ndarray] = []
    k_chunks: list[np.ndarray] = []
    c_chunks: list[np.ndarray] = []

    cursor = 0
    l_sum = l_a + l_b + 1
    do_screen = screen_tol > 0.0 and math.isfinite(log_aux_scale)
    log_tol = math.log(screen_tol) if do_screen else -math.inf

    for idx_a, idx_b in pairs:
        sa = subs[idx_a]
        sb = subs[idx_b]
        alpha = sa.exponents[:, None]
        beta = sb.exponents[None, :]
        with np.errstate(**_IGNORE_FP):
            p = (alpha + beta).ravel()
        if not np.all(np.isfinite(p)) or bool(np.any(p <= 0.0)):
            msg = "combined primitive exponents overflowed to non-finite values"
            raise ValueError(msg)
        alpha_f = np.broadcast_to(alpha, (sa.exponents.size, sb.exponents.size)).ravel()
        beta_f = np.broadcast_to(beta, (sa.exponents.size, sb.exponents.size)).ravel()
        ab = sa.center - sb.center
        r_norm = math.hypot(float(ab[0]), float(ab[1]), float(ab[2]))
        mu_r2, k_ab = _gaussian_pair_decay(alpha_f, beta_f, p, r_norm)
        with np.errstate(**_IGNORE_FP):
            c_ab = (sa.eff_coeffs[:, None] * sb.eff_coeffs[None, :]).ravel()

        if do_screen:
            with np.errstate(**_IGNORE_FP):
                log_env = (
                    -mu_r2
                    + np.log(np.maximum(1.0, np.abs(c_ab)))
                    + np.log(np.maximum(1.0, 2.0 * math.pi / p))
                    + np.log(np.maximum(1.0, 2.0 * alpha_f))
                    + np.log(np.maximum(1.0, 2.0 * beta_f))
                    + l_sum * math.log(max(1.0, r_norm))
                    + l_sum * np.maximum(0.0, -np.log(2.0 * p))
                    + log_aux_scale
                )
            mask = (log_env >= log_tol) | np.isnan(log_env)
            if not np.any(mask):
                continue
            p = p[mask]
            k_ab = k_ab[mask]
            c_ab = c_ab[mask]
            alpha_f = alpha_f[mask]
            beta_f = beta_f[mask]

        with np.errstate(**_IGNORE_FP):
            p_pos = (
                (alpha_f / p)[:, None] * sa.center[None, :]
                + (beta_f / p)[:, None] * sb.center[None, :]
            )
        pa = p_pos - sa.center[None, :]
        pb = p_pos - sb.center[None, :]

        kept_pairs.append((idx_a, idx_b))
        starts.append(cursor)
        cursor += p.shape[0]
        alpha_chunks.append(alpha_f)
        beta_chunks.append(beta_f)
        p_chunks.append(p)
        p_pos_chunks.append(p_pos)
        pa_chunks.append(pa)
        pb_chunks.append(pb)
        k_chunks.append(k_ab)
        c_chunks.append(c_ab)

    if not kept_pairs:
        empty = np.empty(0, dtype=np.float64)
        empty3 = np.empty((0, 3), dtype=np.float64)
        return (
            [],
            np.empty(0, dtype=np.intp),
            empty,
            empty,
            empty,
            empty3,
            empty3,
            empty3,
            empty,
            empty,
        )

    return (
        kept_pairs,
        np.asarray(starts, dtype=np.intp),
        np.concatenate(alpha_chunks),
        np.concatenate(beta_chunks),
        np.concatenate(p_chunks),
        np.concatenate(p_pos_chunks, axis=0),
        np.concatenate(pa_chunks, axis=0),
        np.concatenate(pb_chunks, axis=0),
        np.concatenate(k_chunks),
        np.concatenate(c_chunks),
    )


def _build_pair_e3d_and_grad_small(
    l_a: int,
    l_b: int,
    alpha_f: np.ndarray,
    beta_f: np.ndarray,
    p: np.ndarray,
    pa: np.ndarray,
    pb: np.ndarray,
    *,
    spherical_a: bool,
    spherical_b: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``E_3d`` and smaller-exponent center derivative ``dE_3d/d(A or B)``.

    Differentiates the bra center ``A`` on primitives with ``alpha <= beta``
    and the ket center ``B`` on primitives with ``alpha > beta`` to eliminate
    catastrophic cancellation in ``2*alpha*E[i+1,j] - i*E[i-1,j]`` when
    ``alpha >> beta``.

    Returns:
        Tuple ``(e_3d, e_3d_dsmall, mask_bra)`` where ``e_3d`` has shape
        ``(n_pairs, n_ab, n_tuv(l_a + l_b))``, ``e_3d_dsmall`` has shape
        ``(3, n_pairs, n_ab, n_tuv(l_a + l_b + 1))``, and ``mask_bra`` is a
        boolean ``(n_pairs,)`` mask indicating where ``e_3d_dsmall`` holds
        ``d/dA`` (``True``) versus ``d/dB`` (``False``).
    """

    n_pairs = p.shape[0]
    l_ab = l_a + l_b
    exps_a = cart_exponents(l_a)
    exps_b = cart_exponents(l_b)
    na_c = len(exps_a)
    nb_c = len(exps_b)
    tuvs = _tuv_list(l_ab)
    tuvs1 = _tuv_list(l_ab + 1)
    n_tuv = len(tuvs)
    n_tuv1 = len(tuvs1)

    mask_bra = alpha_f <= beta_f
    mask_ket = ~mask_bra
    e_cart = np.zeros((na_c, nb_c, n_tuv, n_pairs), dtype=np.float64)
    e_cart_ds = np.zeros((3, na_c, nb_c, n_tuv1, n_pairs), dtype=np.float64)

    with np.errstate(**_IGNORE_FP):
        if np.any(mask_bra):
            p_a = p[mask_bra]
            pa_a = pa[mask_bra]
            pb_a = pb[mask_bra]
            n_bra = p_a.shape[0]
            ex = _hermite_e_1d(l_a + 1, l_b, p_a, pa_a[:, 0], pb_a[:, 0])
            ey = _hermite_e_1d(l_a + 1, l_b, p_a, pa_a[:, 1], pb_a[:, 1])
            ez = _hermite_e_1d(l_a + 1, l_b, p_a, pa_a[:, 2], pb_a[:, 2])

            two_alpha = 2.0 * alpha_f[mask_bra]
            dx = np.empty((l_a + 1, l_b + 1, l_ab + 2, n_bra), dtype=np.float64)
            dy = np.empty((l_a + 1, l_b + 1, l_ab + 2, n_bra), dtype=np.float64)
            dz = np.empty((l_a + 1, l_b + 1, l_ab + 2, n_bra), dtype=np.float64)
            for i in range(l_a + 1):
                dx[i] = two_alpha * ex[i + 1]
                dy[i] = two_alpha * ey[i + 1]
                dz[i] = two_alpha * ez[i + 1]
                if i >= 1:
                    fi = float(i)
                    dx[i] -= fi * ex[i - 1]
                    dy[i] -= fi * ey[i - 1]
                    dz[i] -= fi * ez[i - 1]

            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    mx, my, mz = ax + bx, ay + by, az + bz
                    for it, (tx, ty, tz) in enumerate(tuvs):
                        if tx <= mx and ty <= my and tz <= mz:
                            e_cart[ia, ib, it, mask_bra] = (
                                ex[ax, bx, tx] * ey[ay, by, ty] * ez[az, bz, tz]
                            )
                    for it, (tx, ty, tz) in enumerate(tuvs1):
                        if tx <= mx + 1 and ty <= my and tz <= mz:
                            e_cart_ds[0, ia, ib, it, mask_bra] = (
                                dx[ax, bx, tx] * ey[ay, by, ty] * ez[az, bz, tz]
                            )
                        if tx <= mx and ty <= my + 1 and tz <= mz:
                            e_cart_ds[1, ia, ib, it, mask_bra] = (
                                ex[ax, bx, tx] * dy[ay, by, ty] * ez[az, bz, tz]
                            )
                        if tx <= mx and ty <= my and tz <= mz + 1:
                            e_cart_ds[2, ia, ib, it, mask_bra] = (
                                ex[ax, bx, tx] * ey[ay, by, ty] * dz[az, bz, tz]
                            )

        if np.any(mask_ket):
            p_k = p[mask_ket]
            pa_k = pa[mask_ket]
            pb_k = pb[mask_ket]
            n_ket = p_k.shape[0]
            ex = _hermite_e_1d(l_a, l_b + 1, p_k, pa_k[:, 0], pb_k[:, 0])
            ey = _hermite_e_1d(l_a, l_b + 1, p_k, pa_k[:, 1], pb_k[:, 1])
            ez = _hermite_e_1d(l_a, l_b + 1, p_k, pa_k[:, 2], pb_k[:, 2])

            two_beta = 2.0 * beta_f[mask_ket]
            dx = np.empty((l_a + 1, l_b + 1, l_ab + 2, n_ket), dtype=np.float64)
            dy = np.empty((l_a + 1, l_b + 1, l_ab + 2, n_ket), dtype=np.float64)
            dz = np.empty((l_a + 1, l_b + 1, l_ab + 2, n_ket), dtype=np.float64)
            for j in range(l_b + 1):
                dx[:, j] = two_beta * ex[:, j + 1]
                dy[:, j] = two_beta * ey[:, j + 1]
                dz[:, j] = two_beta * ez[:, j + 1]
                if j >= 1:
                    fj = float(j)
                    dx[:, j] -= fj * ex[:, j - 1]
                    dy[:, j] -= fj * ey[:, j - 1]
                    dz[:, j] -= fj * ez[:, j - 1]

            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    mx, my, mz = ax + bx, ay + by, az + bz
                    for it, (tx, ty, tz) in enumerate(tuvs):
                        if tx <= mx and ty <= my and tz <= mz:
                            e_cart[ia, ib, it, mask_ket] = (
                                ex[ax, bx, tx] * ey[ay, by, ty] * ez[az, bz, tz]
                            )
                    for it, (tx, ty, tz) in enumerate(tuvs1):
                        if tx <= mx + 1 and ty <= my and tz <= mz:
                            e_cart_ds[0, ia, ib, it, mask_ket] = (
                                dx[ax, bx, tx] * ey[ay, by, ty] * ez[az, bz, tz]
                            )
                        if tx <= mx and ty <= my + 1 and tz <= mz:
                            e_cart_ds[1, ia, ib, it, mask_ket] = (
                                ex[ax, bx, tx] * dy[ay, by, ty] * ez[az, bz, tz]
                            )
                        if tx <= mx and ty <= my and tz <= mz + 1:
                            e_cart_ds[2, ia, ib, it, mask_ket] = (
                                ex[ax, bx, tx] * ey[ay, by, ty] * dz[az, bz, tz]
                            )

        e_cur = e_cart
        ds_cur = e_cart_ds
        if spherical_a and l_a >= 2:
            ca = cart_to_sph_matrix(l_a)
            e_cur = np.tensordot(ca, e_cur, axes=([1], [0]))
            ds_cur = np.tensordot(ca, ds_cur, axes=([1], [1])).transpose(1, 0, 2, 3, 4)
        if spherical_b and l_b >= 2:
            cb = cart_to_sph_matrix(l_b)
            e_cur = np.tensordot(cb, e_cur, axes=([1], [1])).transpose(1, 0, 2, 3)
            ds_cur = np.tensordot(cb, ds_cur, axes=([1], [2])).transpose(1, 2, 0, 3, 4)

        n_fa, n_fb = e_cur.shape[0], e_cur.shape[1]
        e_3d = np.ascontiguousarray(
            e_cur.reshape(n_fa * n_fb, n_tuv, n_pairs).transpose(2, 0, 1)
        )
        e_3d_ds = np.ascontiguousarray(
            ds_cur.reshape(3, n_fa * n_fb, n_tuv1, n_pairs).transpose(0, 3, 1, 2)
        )

    _check_finite_array(e_3d, "hermite_e3d")
    _check_finite_array(e_3d_ds, "hermite_e3d_grad")
    return e_3d, e_3d_ds, mask_bra


def nuclear_repulsion_gradient(system: MolecularSystem) -> np.ndarray:
    """Compute the analytical nuclear-nuclear repulsion gradient in Hartree/bohr.

    Args:
        system: Validated `MolecularSystem` in Bohr.

    Returns:
        Contiguous float64 array of shape ``(n_atoms, 3)`` with exact zero sum.

    Raises:
        ValueError: If ``system`` is invalid or gradient entries are non-finite.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    n_atoms = system.n_atoms
    grad = np.zeros((n_atoms, 3), dtype=np.float64)
    if n_atoms < 2:
        return grad

    coords = system.positions_bohr
    z = np.asarray(system.atomic_numbers, dtype=np.float64)
    iu, ju = np.triu_indices(n_atoms, k=1)
    with np.errstate(**_IGNORE_FP):
        deltas = coords[iu] - coords[ju]
        dists = np.linalg.norm(deltas, axis=1)
        unit = deltas / dists[:, None]
        mag = (z[iu] * z[ju] / dists) / dists
        pair_grad = -mag[:, None] * unit
    _check_finite_array(pair_grad, "nuclear_repulsion_gradient")
    np.add.at(grad, iu, pair_grad)
    np.add.at(grad, ju, -pair_grad)
    _check_finite_array(grad, "nuclear_repulsion_gradient")
    return grad


def _eval_overlap_grad_bucket(
    subs: list[_GradSubShell],
    pairs: list[tuple[int, int]],
    l_a: int,
    l_b: int,
    *,
    spherical: bool,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Evaluate bra-center overlap derivatives ``(n_sp, 3, n_fa, n_fb)`` without cancellation."""

    kept, starts, alpha_all, beta_all, p, _, pa, pb, k_ab, c_ab = _collect_ao_pair_batch_grad(
        subs,
        pairs,
        l_a,
        l_b,
        screen_tol=0.0,
    )
    if not kept:
        return [], np.empty((0, 3, 0, 0), dtype=np.float64)

    exps_a = cart_exponents(l_a)
    exps_b = cart_exponents(l_b)
    na_c, nb_c = len(exps_a), len(exps_b)
    ds_prim = np.empty((p.shape[0], 3, na_c, nb_c), dtype=np.float64)

    with np.errstate(**_IGNORE_FP):
        pref = c_ab * k_ab * np.power(math.pi / p, 1.5)
        mask_ket = alpha_all >= beta_all

        if np.any(mask_ket):
            p_k = p[mask_ket]
            pa_k = pa[mask_ket]
            pb_k = pb[mask_ket]
            pref_k = pref[mask_ket]
            two_beta = 2.0 * beta_all[mask_ket]
            ex_k = _hermite_e_1d(l_a, l_b + 1, p_k, pa_k[:, 0], pb_k[:, 0])[:, :, 0, :]
            ey_k = _hermite_e_1d(l_a, l_b + 1, p_k, pa_k[:, 1], pb_k[:, 1])[:, :, 0, :]
            ez_k = _hermite_e_1d(l_a, l_b + 1, p_k, pa_k[:, 2], pb_k[:, 2])[:, :, 0, :]
            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    sx = ex_k[ax, bx]
                    sy = ey_k[ay, by]
                    sz = ez_k[az, bz]
                    dsx = two_beta * ex_k[ax, bx + 1]
                    if bx >= 1:
                        dsx = dsx - float(bx) * ex_k[ax, bx - 1]
                    dsy = two_beta * ey_k[ay, by + 1]
                    if by >= 1:
                        dsy = dsy - float(by) * ey_k[ay, by - 1]
                    dsz = two_beta * ez_k[az, bz + 1]
                    if bz >= 1:
                        dsz = dsz - float(bz) * ez_k[az, bz - 1]
                    # Negate ket derivative to obtain bra derivative (dS/dA = -dS/dB).
                    ds_prim[mask_ket, 0, ia, ib] = -pref_k * dsx * sy * sz
                    ds_prim[mask_ket, 1, ia, ib] = -pref_k * sx * dsy * sz
                    ds_prim[mask_ket, 2, ia, ib] = -pref_k * sx * sy * dsz

        mask_bra = ~mask_ket
        if np.any(mask_bra):
            p_b = p[mask_bra]
            pa_b = pa[mask_bra]
            pb_b = pb[mask_bra]
            pref_b = pref[mask_bra]
            two_alpha = 2.0 * alpha_all[mask_bra]
            ex_b = _hermite_e_1d(l_a + 1, l_b, p_b, pa_b[:, 0], pb_b[:, 0])[:, :, 0, :]
            ey_b = _hermite_e_1d(l_a + 1, l_b, p_b, pa_b[:, 1], pb_b[:, 1])[:, :, 0, :]
            ez_b = _hermite_e_1d(l_a + 1, l_b, p_b, pa_b[:, 2], pb_b[:, 2])[:, :, 0, :]
            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    sx = ex_b[ax, bx]
                    sy = ey_b[ay, by]
                    sz = ez_b[az, bz]
                    dsx = two_alpha * ex_b[ax + 1, bx]
                    if ax >= 1:
                        dsx = dsx - float(ax) * ex_b[ax - 1, bx]
                    dsy = two_alpha * ey_b[ay + 1, by]
                    if ay >= 1:
                        dsy = dsy - float(ay) * ey_b[ay - 1, by]
                    dsz = two_alpha * ez_b[az + 1, bz]
                    if az >= 1:
                        dsz = dsz - float(az) * ez_b[az - 1, bz]
                    ds_prim[mask_bra, 0, ia, ib] = pref_b * dsx * sy * sz
                    ds_prim[mask_bra, 1, ia, ib] = pref_b * sx * dsy * sz
                    ds_prim[mask_bra, 2, ia, ib] = pref_b * sx * sy * dsz

        ds_shell = np.add.reduceat(ds_prim, starts, axis=0)
        ds_shell = _transform_2d_block(
            ds_shell,
            l_a,
            l_b,
            spherical_a=spherical,
            spherical_b=spherical,
        )
    _check_finite_array(ds_shell, "overlap_gradient")
    return kept, ds_shell


def _eval_kinetic_grad_bucket(
    subs: list[_GradSubShell],
    pairs: list[tuple[int, int]],
    l_a: int,
    l_b: int,
    *,
    spherical: bool,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Evaluate bra-center kinetic derivatives ``(n_sp, 3, n_fa, n_fb)`` without cancellation."""

    kept, starts, alpha_all, beta_all, p, _, pa, pb, k_ab, c_ab = _collect_ao_pair_batch_grad(
        subs,
        pairs,
        l_a,
        l_b,
        screen_tol=0.0,
    )
    if not kept:
        return [], np.empty((0, 3, 0, 0), dtype=np.float64)

    exps_a = cart_exponents(l_a)
    exps_b = cart_exponents(l_b)
    na_c, nb_c = len(exps_a), len(exps_b)
    dt_prim = np.empty((p.shape[0], 3, na_c, nb_c), dtype=np.float64)

    with np.errstate(**_IGNORE_FP):
        pref = c_ab * k_ab * np.power(math.pi / p, 1.5)
        mask_ket = alpha_all >= beta_all

        if np.any(mask_ket):
            p_k = p[mask_ket]
            beta_k = beta_all[mask_ket]
            pa_k = pa[mask_ket]
            pb_k = pb[mask_ket]
            pref_k = pref[mask_ket]
            two_beta_k = 2.0 * beta_k
            two_beta_sq = 2.0 * beta_k * beta_k
            ex_k = _hermite_e_1d(l_a, l_b + 3, p_k, pa_k[:, 0], pb_k[:, 0])[:, :, 0, :]
            ey_k = _hermite_e_1d(l_a, l_b + 3, p_k, pa_k[:, 1], pb_k[:, 1])[:, :, 0, :]
            ez_k = _hermite_e_1d(l_a, l_b + 3, p_k, pa_k[:, 2], pb_k[:, 2])[:, :, 0, :]

            def _t1_ket(e1d: np.ndarray, a_idx: int, b_idx: int) -> np.ndarray:
                val = beta_k * (2 * b_idx + 1) * e1d[a_idx, b_idx] - two_beta_sq * e1d[
                    a_idx, b_idx + 2
                ]
                if b_idx >= 2:
                    val = val - (0.5 * b_idx * (b_idx - 1)) * e1d[a_idx, b_idx - 2]
                return val

            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    sx, sy, sz = ex_k[ax, bx], ey_k[ay, by], ez_k[az, bz]
                    tx = _t1_ket(ex_k, ax, bx)
                    ty = _t1_ket(ey_k, ay, by)
                    tz = _t1_ket(ez_k, az, bz)
                    dsx = two_beta_k * ex_k[ax, bx + 1]
                    dtx = two_beta_k * _t1_ket(ex_k, ax, bx + 1)
                    if bx >= 1:
                        dsx = dsx - float(bx) * ex_k[ax, bx - 1]
                        dtx = dtx - float(bx) * _t1_ket(ex_k, ax, bx - 1)
                    dsy = two_beta_k * ey_k[ay, by + 1]
                    dty = two_beta_k * _t1_ket(ey_k, ay, by + 1)
                    if by >= 1:
                        dsy = dsy - float(by) * ey_k[ay, by - 1]
                        dty = dty - float(by) * _t1_ket(ey_k, ay, by - 1)
                    dsz = two_beta_k * ez_k[az, bz + 1]
                    dtz = two_beta_k * _t1_ket(ez_k, az, bz + 1)
                    if bz >= 1:
                        dsz = dsz - float(bz) * ez_k[az, bz - 1]
                        dtz = dtz - float(bz) * _t1_ket(ez_k, az, bz - 1)
                    # Negate ket derivative to obtain bra derivative (dT/dA = -dT/dB).
                    dt_prim[mask_ket, 0, ia, ib] = -pref_k * (
                        dtx * sy * sz + dsx * ty * sz + dsx * sy * tz
                    )
                    dt_prim[mask_ket, 1, ia, ib] = -pref_k * (
                        tx * dsy * sz + sx * dty * sz + sx * dsy * tz
                    )
                    dt_prim[mask_ket, 2, ia, ib] = -pref_k * (
                        tx * sy * dsz + sx * ty * dsz + sx * sy * dtz
                    )

        mask_bra = ~mask_ket
        if np.any(mask_bra):
            p_b = p[mask_bra]
            alpha_b = alpha_all[mask_bra]
            pa_b = pa[mask_bra]
            pb_b = pb[mask_bra]
            pref_b = pref[mask_bra]
            two_alpha_b = 2.0 * alpha_b
            two_alpha_sq = 2.0 * alpha_b * alpha_b
            ex_b = _hermite_e_1d(l_a + 3, l_b, p_b, pa_b[:, 0], pb_b[:, 0])[:, :, 0, :]
            ey_b = _hermite_e_1d(l_a + 3, l_b, p_b, pa_b[:, 1], pb_b[:, 1])[:, :, 0, :]
            ez_b = _hermite_e_1d(l_a + 3, l_b, p_b, pa_b[:, 2], pb_b[:, 2])[:, :, 0, :]

            def _t1_bra(e1d: np.ndarray, a_idx: int, b_idx: int) -> np.ndarray:
                val = alpha_b * (2 * a_idx + 1) * e1d[a_idx, b_idx] - two_alpha_sq * e1d[
                    a_idx + 2, b_idx
                ]
                if a_idx >= 2:
                    val = val - (0.5 * a_idx * (a_idx - 1)) * e1d[a_idx - 2, b_idx]
                return val

            for ia, (ax, ay, az) in enumerate(exps_a):
                for ib, (bx, by, bz) in enumerate(exps_b):
                    sx, sy, sz = ex_b[ax, bx], ey_b[ay, by], ez_b[az, bz]
                    tx = _t1_bra(ex_b, ax, bx)
                    ty = _t1_bra(ey_b, ay, by)
                    tz = _t1_bra(ez_b, az, bz)
                    dsx = two_alpha_b * ex_b[ax + 1, bx]
                    dtx = two_alpha_b * _t1_bra(ex_b, ax + 1, bx)
                    if ax >= 1:
                        dsx = dsx - float(ax) * ex_b[ax - 1, bx]
                        dtx = dtx - float(ax) * _t1_bra(ex_b, ax - 1, bx)
                    dsy = two_alpha_b * ey_b[ay + 1, by]
                    dty = two_alpha_b * _t1_bra(ey_b, ay + 1, by)
                    if ay >= 1:
                        dsy = dsy - float(ay) * ey_b[ay - 1, by]
                        dty = dty - float(ay) * _t1_bra(ey_b, ay - 1, by)
                    dsz = two_alpha_b * ez_b[az + 1, bz]
                    dtz = two_alpha_b * _t1_bra(ez_b, az + 1, bz)
                    if az >= 1:
                        dsz = dsz - float(az) * ez_b[az - 1, bz]
                        dtz = dtz - float(az) * _t1_bra(ez_b, az - 1, bz)
                    dt_prim[mask_bra, 0, ia, ib] = pref_b * (
                        dtx * sy * sz + dsx * ty * sz + dsx * sy * tz
                    )
                    dt_prim[mask_bra, 1, ia, ib] = pref_b * (
                        tx * dsy * sz + sx * dty * sz + sx * dsy * tz
                    )
                    dt_prim[mask_bra, 2, ia, ib] = pref_b * (
                        tx * sy * dsz + sx * ty * dsz + sx * sy * dtz
                    )

        dt_shell = np.add.reduceat(dt_prim, starts, axis=0)
        dt_shell = _transform_2d_block(
            dt_shell,
            l_a,
            l_b,
            spherical_a=spherical,
            spherical_b=spherical,
        )
    _check_finite_array(dt_shell, "kinetic_gradient")
    return kept, dt_shell


def compute_1e_gradient_matrices(
    system: MolecularSystem,
    basis: BasisSet,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dense one-electron integral derivative matrices ``(dS, dT, dV)``.

    Intended for small-molecule finite-difference verification and diagnostics.
    Production gradients should use `contract_1e_gradients` to avoid dense
    ``(n_atoms, 3, n_ao, n_ao)`` storage.

    Args:
        system: Target `MolecularSystem` in Bohr.
        basis: Validated `BasisSet` matching ``system``.

    Returns:
        Tuple ``(dS, dT, dV)``, each of shape ``(n_atoms, 3, n_ao, n_ao)`` in
        float64 atomic units.
    """

    _validate_basis_matches_system(system, basis, "basis")
    subs = _expand_basis_grad(basis)
    n_atoms = system.n_atoms
    n_ao = basis.n_ao
    ds = np.zeros((n_atoms, 3, n_ao, n_ao), dtype=np.float64)
    dt = np.zeros((n_atoms, 3, n_ao, n_ao), dtype=np.float64)
    dv = np.zeros((n_atoms, 3, n_ao, n_ao), dtype=np.float64)

    z_arr = np.asarray(system.atomic_numbers, dtype=np.float64)
    coords = system.positions_bohr
    buckets = _group_shell_pairs_by_l_grad(subs)

    for (l_a, l_b), pairs in buckets.items():
        # Overlap and kinetic derivatives (skip same-atom pairs where d/dA + d/dB == 0).
        diff_atom_pairs = [
            (ia, ib) for ia, ib in pairs if subs[ia].atom_index != subs[ib].atom_index
        ]
        if diff_atom_pairs:
            kept_s, ds_shell = _eval_overlap_grad_bucket(
                subs, diff_atom_pairs, l_a, l_b, spherical=basis.spherical
            )
            kept_t, dt_shell = _eval_kinetic_grad_bucket(
                subs, diff_atom_pairs, l_a, l_b, spherical=basis.spherical
            )
            for k_sp, (ia_sh, ib_sh) in enumerate(kept_s):
                sa, sb = subs[ia_sh], subs[ib_sh]
                blk_s = ds_shell[k_sp]
                ds[sa.atom_index, :, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] += blk_s
                ds[sa.atom_index, :, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] += (
                    blk_s.transpose(0, 2, 1)
                )
                ds[sb.atom_index, :, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] -= blk_s
                ds[sb.atom_index, :, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] -= (
                    blk_s.transpose(0, 2, 1)
                )
            for k_sp, (ia_sh, ib_sh) in enumerate(kept_t):
                sa, sb = subs[ia_sh], subs[ib_sh]
                blk_t = dt_shell[k_sp]
                dt[sa.atom_index, :, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] += blk_t
                dt[sa.atom_index, :, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] += (
                    blk_t.transpose(0, 2, 1)
                )
                dt[sb.atom_index, :, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] -= blk_t
                dt[sb.atom_index, :, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop] -= (
                    blk_t.transpose(0, 2, 1)
                )

        # Nuclear attraction derivative: Pulay bra/ket plus Hellmann-Feynman operator term.
        l_ab = l_a + l_b
        n_tuv1 = _tuv_count(l_ab + 1)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        shift_idx = [
            _tuv_add_table_shifted(l_ab, 0, axis, bra_exact_deg=False, ket_exact_deg=True)[:, 0]
            for axis in range(3)
        ]

        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        bytes_per_pp = max(
            1,
            24 * n_tuv1 * max(1, n_atoms) + 32 * n_ca * n_cb * n_tuv1,
        )
        max_pp = max(1, _NUC_GRAD_SCRATCH_CAP_BYTES // bytes_per_pp)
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

            kept, starts, alpha_all, beta_all, p, p_pos, pa, pb, k_ab, c_ab = (
                _collect_ao_pair_batch_grad(subs, chunk_pairs, l_a, l_b, screen_tol=0.0)
            )
            if not kept:
                continue
            n_p = p.shape[0]
            e_3d, e_3d_ds, mask_bra = _build_pair_e3d_and_grad_small(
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
            with np.errstate(**_IGNORE_FP):
                pref = (2.0 * math.pi / p) * k_ab * c_ab

            # Accumulate sum_C (-Z_C) R^0(p, P - C) and per-nucleus +Z_C R^0_{t+e_g}.
            r_nuc_sum = np.zeros((n_tuv1, n_p), dtype=np.float64)
            dv_c_shell = np.zeros((len(kept), n_atoms, 3, n_fa, n_fb), dtype=np.float64)
            dv_c_sum_prim = np.zeros((3, n_p, n_fa, n_fb), dtype=np.float64)
            atom_chunk = max(1, _NUC_GRAD_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv1 * n_p))
            for a0 in range(0, n_atoms, atom_chunk):
                a1 = min(n_atoms, a0 + atom_chunk)
                ba = a1 - a0
                disp = (p_pos[:, None, :] - coords[None, a0:a1, :]).reshape(n_p * ba, 3)
                rho = np.repeat(p, ba)
                r_blk = _coulomb_r_tensor(l_ab + 1, rho, disp).reshape(n_tuv1, n_p, ba)
                with np.errstate(**_IGNORE_FP):
                    r_nuc_sum -= np.tensordot(r_blk, z_arr[a0:a1], axes=([2], [0]))
                    # Hellmann-Feynman: d(-Z_C R_{tuv}(P - C))/dC_g = +Z_C R_{tuv + e_g}.
                    for axis in range(3):
                        r_shift = r_blk[shift_idx[axis]]  # (n_tuv, n_p, ba)
                        r_weighted = (
                            r_shift * pref[None, :, None] * z_arr[None, None, a0:a1]
                        )  # (n_tuv, n_p, ba)
                        v_hf_prim = np.einsum(
                            "pmt,tpa->pma",
                            e_3d,
                            r_weighted,
                        ).reshape(n_p, n_fa, n_fb, ba)
                        dv_c_sum_prim[axis] += np.sum(v_hf_prim, axis=3)
                        v_hf_sh = np.add.reduceat(v_hf_prim, starts, axis=0)
                        dv_c_shell[:, a0:a1, axis, :, :] = v_hf_sh.transpose(0, 3, 1, 2)

            with np.errstate(**_IGNORE_FP):
                r_nuc_sum *= pref[None, :]
                dv_small_prim = np.einsum("gpmt,tp->gpm", e_3d_ds, r_nuc_sum).reshape(
                    3, n_p, n_fa, n_fb
                )
                dv_a_prim = np.where(
                    mask_bra[None, :, None, None],
                    dv_small_prim,
                    -(dv_small_prim + dv_c_sum_prim),
                )
                dv_a_shell = np.add.reduceat(dv_a_prim, starts, axis=1).transpose(1, 0, 2, 3)

            for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                sa, sb = subs[ia_sh], subs[ib_sh]
                blk_a = dv_a_shell[k_sp]  # (3, n_fa, n_fb)
                blk_c_all = dv_c_shell[k_sp]  # (n_atoms, 3, n_fa, n_fb)
                blk_b = -(blk_a + np.sum(blk_c_all, axis=0))

                dv[sa.atom_index, :, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] += blk_a
                dv[sb.atom_index, :, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] += blk_b
                dv[:, :, sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop] += blk_c_all
                if ia_sh != ib_sh:
                    dv[
                        sa.atom_index, :, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop
                    ] += blk_a.transpose(0, 2, 1)
                    dv[
                        sb.atom_index, :, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop
                    ] += blk_b.transpose(0, 2, 1)
                    dv[
                        :, :, sb.ao_start : sb.ao_stop, sa.ao_start : sa.ao_stop
                    ] += blk_c_all.transpose(0, 1, 3, 2)

    _check_finite_array(ds, "overlap_gradient")
    _check_finite_array(dt, "kinetic_gradient")
    _check_finite_array(dv, "nuclear_gradient")
    return ds, dt, dv


def contract_1e_gradients(
    system: MolecularSystem,
    basis: BasisSet,
    density: np.ndarray,
    energy_weighted_density: np.ndarray,
) -> np.ndarray:
    """Contract one-electron and Pulay overlap integral derivatives with densities.

    Computes ``Tr(D * d(T + V)/dR) - Tr(W * dS/dR)`` on the fly per shell-pair
    chunk without materializing ``(n_atoms, 3, n_ao, n_ao)`` tensors.

    Args:
        system: Target `MolecularSystem` in Bohr.
        basis: Validated `BasisSet` matching ``system``.
        density: Symmetric AO density matrix ``D`` of shape ``(n_ao, n_ao)``.
        energy_weighted_density: Symmetric AO energy-weighted density matrix
            ``W`` of shape ``(n_ao, n_ao)``.

    Returns:
        Contiguous float64 gradient array of shape ``(n_atoms, 3)`` in
        Hartree/bohr.
    """

    _validate_basis_matches_system(system, basis, "basis")
    return _contract_1e_gradients(
        system.positions_bohr,
        np.asarray(system.atomic_numbers, dtype=np.float64),
        basis,
        density,
        energy_weighted_density,
    )


def _contract_1e_gradients(
    site_positions: np.ndarray,
    nuclear_charges: np.ndarray,
    basis: BasisSet,
    density: np.ndarray,
    energy_weighted_density: np.ndarray,
) -> np.ndarray:
    """Contract the one-electron derivatives with one nuclear charge for each basis site.

    A site with charge zero attracts no electrons. Its basis functions still move, so
    its row keeps the overlap, kinetic and Pulay terms.
    """

    subs = _expand_basis_grad(basis)
    n_atoms = int(site_positions.shape[0])
    n_ao = basis.n_ao
    d_raw = _as_real_f64_contiguous(density, "density")
    w_raw = _as_real_f64_contiguous(energy_weighted_density, "energy_weighted_density")
    if d_raw.shape != (n_ao, n_ao) or w_raw.shape != (n_ao, n_ao):
        msg = f"density and energy_weighted_density must have shape {(n_ao, n_ao)}"
        raise ValueError(msg)
    _check_finite_array(d_raw, "density")
    _check_finite_array(w_raw, "energy_weighted_density")
    d_mat = np.ascontiguousarray(0.5 * d_raw + 0.5 * d_raw.T, dtype=np.float64)
    w_mat = np.ascontiguousarray(0.5 * w_raw + 0.5 * w_raw.T, dtype=np.float64)

    grad = np.zeros((n_atoms, 3), dtype=np.float64)
    nuclei = np.flatnonzero(nuclear_charges)
    z_arr = nuclear_charges[nuclei]
    coords = site_positions[nuclei]
    n_nuclei = int(nuclei.size)
    buckets = _group_shell_pairs_by_l_grad(subs)

    for (l_a, l_b), pairs in buckets.items():
        # 1. Overlap (-W) and kinetic (+D) contributions (skip same-atom pairs).
        diff_atom_pairs = [
            (ia, ib) for ia, ib in pairs if subs[ia].atom_index != subs[ib].atom_index
        ]
        if diff_atom_pairs:
            kept_s, ds_shell = _eval_overlap_grad_bucket(
                subs, diff_atom_pairs, l_a, l_b, spherical=basis.spherical
            )
            kept_t, dt_shell = _eval_kinetic_grad_bucket(
                subs, diff_atom_pairs, l_a, l_b, spherical=basis.spherical
            )
            for k_sp, (ia_sh, ib_sh) in enumerate(kept_s):
                sa, sb = subs[ia_sh], subs[ib_sh]
                w_blk = w_mat[sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop]
                contrib = -2.0 * np.einsum("ab,gab->g", w_blk, ds_shell[k_sp])
                grad[sa.atom_index] += contrib
                grad[sb.atom_index] -= contrib
            for k_sp, (ia_sh, ib_sh) in enumerate(kept_t):
                sa, sb = subs[ia_sh], subs[ib_sh]
                d_blk = d_mat[sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop]
                contrib = 2.0 * np.einsum("ab,gab->g", d_blk, dt_shell[k_sp])
                grad[sa.atom_index] += contrib
                grad[sb.atom_index] -= contrib

        # 2. Nuclear attraction (+D): Pulay bra/ket plus Hellmann-Feynman operator term.
        l_ab = l_a + l_b
        n_tuv1 = _tuv_count(l_ab + 1)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        n_ab = n_fa * n_fb
        shift_idx = [
            _tuv_add_table_shifted(l_ab, 0, axis, bra_exact_deg=False, ket_exact_deg=True)[:, 0]
            for axis in range(3)
        ]

        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        bytes_per_pp = max(
            1,
            24 * n_tuv1 * max(1, n_nuclei) + 32 * n_ca * n_cb * n_tuv1,
        )
        max_pp = max(1, _NUC_GRAD_SCRATCH_CAP_BYTES // bytes_per_pp)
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

            kept, starts, alpha_all, beta_all, p, p_pos, pa, pb, k_ab, c_ab = (
                _collect_ao_pair_batch_grad(subs, chunk_pairs, l_a, l_b, screen_tol=0.0)
            )
            if not kept:
                continue
            n_p = p.shape[0]
            n_sp = len(kept)
            e_3d, e_3d_ds, mask_bra = _build_pair_e3d_and_grad_small(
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

            # Gather weighted density blocks per shell pair and expand to primitives.
            d_sp = np.empty((n_sp, n_ab), dtype=np.float64)
            counts = np.empty(n_sp, dtype=np.intp)
            for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                sa, sb = subs[ia_sh], subs[ib_sh]
                weight = 1.0 if ia_sh == ib_sh else 2.0
                d_sp[k_sp] = weight * d_mat[
                    sa.ao_start : sa.ao_stop, sb.ao_start : sb.ao_stop
                ].ravel()
                p_end = int(starts[k_sp + 1]) if k_sp + 1 < n_sp else n_p
                counts[k_sp] = p_end - int(starts[k_sp])
            d_prim = np.repeat(d_sp, counts, axis=0)  # (n_p, n_ab)

            with np.errstate(**_IGNORE_FP):
                pref = (2.0 * math.pi / p) * k_ab * c_ab
                # Contract density into E_3d and dE_3d/d(small) along the AO-pair axis once.
                ed_prim = np.einsum("pm,pmt->pt", d_prim, e_3d) * pref[:, None]  # (n_p, n_tuv)
                eds_prim = (
                    np.einsum("pm,gpmt->gpt", d_prim, e_3d_ds) * pref[None, :, None]
                )  # (3, n_p, n_tuv1)

            r_nuc_sum = np.zeros((n_tuv1, n_p), dtype=np.float64)
            g_c_sum_per_prim = np.zeros((n_p, 3), dtype=np.float64)
            atom_chunk = max(1, _NUC_GRAD_SCRATCH_CAP_BYTES // max(1, 24 * n_tuv1 * n_p))
            for a0 in range(0, n_nuclei, atom_chunk):
                a1 = min(n_nuclei, a0 + atom_chunk)
                ba = a1 - a0
                disp = (p_pos[:, None, :] - coords[None, a0:a1, :]).reshape(n_p * ba, 3)
                rho = np.repeat(p, ba)
                r_blk = _coulomb_r_tensor(l_ab + 1, rho, disp).reshape(n_tuv1, n_p, ba)
                with np.errstate(**_IGNORE_FP):
                    r_nuc_sum -= np.tensordot(r_blk, z_arr[a0:a1], axes=([2], [0]))
                    for axis in range(3):
                        r_shift = r_blk[shift_idx[axis]]  # (n_tuv, n_p, ba)
                        # contrib_pa[p, a] = sum_t ed_prim[p, t] * Z_a * r_shift[t, p, a]
                        contrib_pa = np.einsum("pt,tpa->pa", ed_prim, r_shift) * z_arr[None, a0:a1]
                        grad[nuclei[a0:a1], axis] += np.sum(contrib_pa, axis=0)
                        g_c_sum_per_prim[:, axis] += np.sum(contrib_pa, axis=1)

            with np.errstate(**_IGNORE_FP):
                g_small_prim = np.einsum("gpt,tp->pg", eds_prim, r_nuc_sum)  # (n_p, 3)
                g_a_prim = np.where(
                    mask_bra[:, None],
                    g_small_prim,
                    -(g_small_prim + g_c_sum_per_prim),
                )
            g_a_sh = np.add.reduceat(g_a_prim, starts, axis=0)  # (n_sp, 3)
            g_c_sh = np.add.reduceat(g_c_sum_per_prim, starts, axis=0)  # (n_sp, 3)
            g_b_sh = -(g_a_sh + g_c_sh)
            for k_sp, (ia_sh, ib_sh) in enumerate(kept):
                grad[subs[ia_sh].atom_index] += g_a_sh[k_sp]
                grad[subs[ib_sh].atom_index] += g_b_sh[k_sp]

    _check_finite_array(grad, "one_electron_gradient")
    return grad


def contract_eri_2c_gradient(
    aux_basis: BasisSet,
    gamma_2c: np.ndarray,
    *,
    n_atoms: int | None = None,
) -> np.ndarray:
    """Contract two-center Coulomb metric derivatives ``sum_{P,Q} gamma[P,Q] dJ_{PQ}/dR``.

    Uses the exact single-center Hermite shift identity for arbitrary spherical
    or Cartesian auxiliary shells.

    Args:
        aux_basis: Auxiliary `BasisSet` instance.
        gamma_2c: Symmetric float64 matrix of shape ``(n_aux, n_aux)``.
        n_atoms: Optional atom count. Inferred from ``aux_basis`` when omitted.

    Returns:
        Contiguous float64 gradient array of shape ``(n_atoms, 3)`` in
        Hartree/bohr with exact zero sum across atoms.
    """

    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    n_aux = aux_basis.n_ao
    g2_raw = _as_real_f64_contiguous(gamma_2c, "gamma_2c")
    if g2_raw.shape != (n_aux, n_aux):
        msg = f"gamma_2c must have shape {(n_aux, n_aux)}, got {g2_raw.shape}"
        raise ValueError(msg)
    _check_finite_array(g2_raw, "gamma_2c")
    g2 = np.ascontiguousarray(0.5 * g2_raw + 0.5 * g2_raw.T, dtype=np.float64)

    n_at = _resolve_n_atoms((aux_basis,), n_atoms)
    grad = np.zeros((n_at, 3), dtype=np.float64)
    subs = _expand_basis_grad(aux_basis)
    groups = _group_aux_by_l_grad(subs, spherical=aux_basis.spherical)

    for gi_idx, gp in enumerate(groups):
        lp = gp.ang
        n_fp = gp.n_func
        for gj_idx in range(gi_idx, len(groups)):
            gq = groups[gj_idx]
            lq = gq.ang
            n_fq = gq.n_func
            l_tot = lp + lq + 1
            n_tuv_tot = _tuv_count(l_tot)

            if aux_basis.spherical:
                r_g_elems = n_cart(lp) * n_cart(lq)
            else:
                r_g_elems = _tuv_count(lp) * _tuv_count(lq) + n_fp * _tuv_count(lq)
            bytes_per_pair = max(1, 24 * n_tuv_tot + 16 * r_g_elems)
            max_pairs = max(1, _ERI2C_GRAD_SCRATCH_CAP_BYTES // bytes_per_pair)
            side = max(1, int(math.sqrt(max_pairs)))
            p_chunks = _shell_slice_chunks(gp.prim_starts, gp.exponents.size, side)
            q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, side)

            add_idx_axes = [
                _tuv_add_table_shifted(
                    lp,
                    lq,
                    axis,
                    bra_exact_deg=aux_basis.spherical,
                    ket_exact_deg=aux_basis.spherical,
                )
                for axis in range(3)
            ]
            if aux_basis.spherical:
                c_p = cart_to_sph_matrix(lp)
                c_q = cart_to_sph_matrix(lq)

            for p_sh0, p_sh1, pp0, pp1 in p_chunks:
                n_pp = pp1 - pp0
                n_psh = p_sh1 - p_sh0
                p_rel_starts = gp.prim_starts[p_sh0:p_sh1] - pp0
                p_ao_idx = _ao_indices_for_shell_chunk(gp.ao_starts[p_sh0:p_sh1], n_fp)
                p_atoms = gp.atom_indices[p_sh0:p_sh1]
                exp_p = gp.exponents[pp0:pp1]
                cen_p = gp.centers[pp0:pp1]

                for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                    if gi_idx == gj_idx and q_sh1 <= p_sh0:
                        continue
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    q_atoms = gq.atom_indices[q_sh0:q_sh1]
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    # Diagonal chunk visits both (P, Q) and (Q, P), off-diagonal needs 2x.
                    weight = 1.0 if (gi_idx == gj_idx and p_sh0 == q_sh0) else 2.0
                    g_sub = weight * g2[np.ix_(p_ao_idx, q_ao_idx)].reshape(
                        n_psh, n_fp, n_qsh, n_fq
                    )

                    alpha = exp_p[:, None]
                    beta = exp_q[None, :]
                    with np.errstate(**_IGNORE_FP):
                        p_sum = alpha + beta
                        rho = (alpha / p_sum) * beta
                        pref = _TWO_PI_5_2 / (alpha * beta * np.sqrt(p_sum))
                    if (
                        not np.all(np.isfinite(p_sum))
                        or not np.all(np.isfinite(rho))
                        or not np.all(np.isfinite(pref))
                    ):
                        msg = "two-center ERI gradient prefactor overflowed to non-finite values"
                        raise ValueError(msg)

                    disp = (cen_p[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho.ravel(), disp).reshape(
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
                            r_scaled = r_tot * scale[None, :, :]
                        else:
                            assert gp.cart_h_bra is not None and gq.cart_h_ket is not None
                            r_scaled = r_tot * pref[None, :, :]
                            hp = gp.cart_h_bra[pp0:pp1]
                            hq = gq.cart_h_ket[qp0:qp1]

                        for axis in range(3):
                            r_g = r_scaled[add_idx_axes[axis]]
                            if aux_basis.spherical:
                                if lp >= 2:
                                    r_g = np.tensordot(c_p, r_g, axes=([1], [0]))
                                if lq >= 2:
                                    r_g = np.tensordot(c_q, r_g, axes=([1], [1])).transpose(
                                        1, 0, 2, 3
                                    )
                                dj_blk = np.add.reduceat(r_g, p_rel_starts, axis=2)
                                dj_blk = np.add.reduceat(dj_blk, q_rel_starts, axis=3)
                            else:
                                tmp = np.einsum("pmk,klpq->mlpq", hp, r_g)
                                dj_prim = np.einsum("qnl,mlpq->mnpq", hq, tmp)
                                dj_blk = np.add.reduceat(dj_prim, p_rel_starts, axis=2)
                                dj_blk = np.add.reduceat(dj_blk, q_rel_starts, axis=3)

                            # dj_blk has shape (n_fp, n_fq, n_psh, n_qsh).
                            # Contract with g_sub (n_psh, n_fp, n_qsh, n_fq) -> (n_psh, n_qsh).
                            pair_c = np.einsum("pmqn,mnpq->pq", g_sub, dj_blk)
                            np.add.at(grad[:, axis], p_atoms, np.sum(pair_c, axis=1))
                            np.add.at(grad[:, axis], q_atoms, -np.sum(pair_c, axis=0))

    _check_finite_array(grad, "eri_2c_gradient")
    return grad


def _sum_pair_primitives(values: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    """Sum a contiguous slab of primitive pairs for each contracted AO pair."""
    if len(spans) == values.shape[0]:
        return values
    # Reduce across whole rows. A column-wise reduceat repeatedly traverses
    # the long stride between primitives for every auxiliary component.
    out = np.empty((len(spans), *values.shape[1:]), dtype=values.dtype)
    for row, (start, stop) in enumerate(spans):
        if stop == start + 1:
            out[row] = values[start]
        else:
            np.add.reduce(values[start:stop], axis=0, out=out[row])
    return out


def contract_eri_3c_gradient(
    basis: BasisSet,
    aux_basis: BasisSet,
    gamma_3c: np.ndarray,
    *,
    pair_screen_tol: float = 1e-15,
    n_atoms: int | None = None,
    backend: Literal["auto", "cpu", "metal"] = "auto",
) -> np.ndarray:
    """Contract three-center ERI derivatives ``sum_{P,mu,nu} gamma[P,mu,nu] d(P|mu nu)/dR``.

    Contracts ``gamma_3c`` on the fly per shell-pair chunk without materializing
    a dense ``(3, n_aux, n_ao, n_ao)`` derivative tensor. Uses exact
    translational invariance for the ket AO center derivative so total force
    sums to zero to machine precision.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        gamma_3c: Float64 tensor of shape ``(n_aux, n_ao, n_ao)`` symmetric in
            the last two axes.
        pair_screen_tol: Tight primitive-pair screening threshold. Defaults to
            ``1e-15``. Set to ``0.0`` to disable screening.
        n_atoms: Optional atom count. Inferred from ``basis`` and ``aux_basis``
            when omitted.
        backend: Execution backend, one of ``"auto"``, ``"cpu"``, or
            ``"metal"``. Defaults to ``"auto"``.

    Returns:
        Contiguous float64 gradient array of shape ``(n_atoms, 3)`` in
        Hartree/bohr.

    Raises:
        ValueError: If any argument is invalid or produces non-finite values.
        RuntimeError: If ``backend="metal"`` is requested without an available
            Apple Silicon Metal GPU.
    """

    from mlx_atomistic.qc._grad_metal import (
        contract_eri_3c_gradient_metal,
        resolve_grad_backend,
        validate_grad_backend,
    )

    backend_req = validate_grad_backend(backend)
    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    if isinstance(pair_screen_tol, bool) or not isinstance(
        pair_screen_tol, (int, float, np.number)
    ):
        msg = f"pair_screen_tol must be a nonnegative finite real number, got {pair_screen_tol!r}"
        raise ValueError(msg)
    if isinstance(pair_screen_tol, (complex, np.complexfloating)):
        msg = "pair_screen_tol must be real-valued"
        raise ValueError(msg)
    screen_tol = float(pair_screen_tol)
    if not np.isfinite(screen_tol) or screen_tol < 0.0:
        msg = f"pair_screen_tol must be finite and nonnegative, got {screen_tol!r}"
        raise ValueError(msg)

    n_ao = basis.n_ao
    n_aux = aux_basis.n_ao
    g3 = _as_real_f64_contiguous(gamma_3c, "gamma_3c")
    if g3.shape != (n_aux, n_ao, n_ao):
        msg = f"gamma_3c must have shape {(n_aux, n_ao, n_ao)}, got {g3.shape}"
        raise ValueError(msg)
    _check_finite_array(g3, "gamma_3c")

    n_at = _resolve_n_atoms((basis, aux_basis), n_atoms)
    resolved_backend = resolve_grad_backend(backend_req, n_ao=n_ao, n_aux=n_aux)
    if resolved_backend == "metal":
        return contract_eri_3c_gradient_metal(
            basis,
            aux_basis,
            g3,
            pair_screen_tol=screen_tol,
            n_atoms=n_at,
        )

    grad = np.zeros((n_at, 3), dtype=np.float64)

    ao_subs = _expand_basis_grad(basis)
    aux_subs = _expand_basis_grad(aux_basis)
    ao_buckets = _group_shell_pairs_by_l_grad(ao_subs)
    aux_groups = _group_aux_by_l_grad(aux_subs, spherical=aux_basis.spherical)

    max_g3 = 0.0
    if screen_tol > 0.0:
        for p0 in range(0, n_aux, 64):
            blk_max = float(np.max(np.abs(g3[p0 : p0 + 64])))
            if blk_max > max_g3:
                max_g3 = blk_max
    log_aux_scale = (
        _aux_grad_screening_log_scale(aux_subs, max_g3) if screen_tol > 0.0 else 0.0
    )

    for (l_a, l_b), pairs in ao_buckets.items():
        l_ab = l_a + l_b
        n_tuv_ab1 = _tuv_count(l_ab + 1)
        n_fa = (2 * l_a + 1) if basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if basis.spherical else n_cart(l_b)
        n_ab = n_fa * n_fb

        (
            kept_all,
            starts_all,
            alpha_all,
            beta_all,
            p_all,
            p_pos_all,
            pa_all,
            pb_all,
            k_all,
            c_all,
        ) = _collect_ao_pair_batch_grad(
            ao_subs,
            pairs,
            l_a,
            l_b,
            screen_tol=screen_tol,
            log_aux_scale=log_aux_scale,
        )
        if not kept_all:
            continue

        n_pp_total = p_all.shape[0]
        n_ca = n_cart(l_a)
        n_cb = n_cart(l_b)
        max_pp_e = max(
            1,
            _ERI3C_GRAD_SCRATCH_CAP_BYTES // max(1, 48 * (n_ca * n_cb + n_ab) * n_tuv_ab1),
        )
        ao_chunks = _shell_slice_chunks(starts_all, n_pp_total, min(max_pp_e, 256))
        shifted_bra = [
            _tuv_add_table_shifted(l_ab, 0, axis, bra_exact_deg=False, ket_exact_deg=True)[:, 0]
            for axis in range(3)
        ]

        for sp0, sp1, pp0, pp1 in ao_chunks:
            n_pp = pp1 - pp0
            n_sp = sp1 - sp0
            bounds = (starts_all[sp0:sp1] - pp0).tolist() + [n_pp]
            spans = list(pairwise(bounds))
            chunk_kept = kept_all[sp0:sp1]
            alpha_c = alpha_all[pp0:pp1]
            beta_c = beta_all[pp0:pp1]
            p_c = p_all[pp0:pp1]
            p_pos_c = p_pos_all[pp0:pp1]
            pa_c = pa_all[pp0:pp1]
            pb_c = pb_all[pp0:pp1]
            with np.errstate(**_IGNORE_FP):
                kc_ab = k_all[pp0:pp1] * c_all[pp0:pp1]

            e_3d, e_3d_ds, mask_bra = _build_pair_e3d_and_grad_small(
                l_a,
                l_b,
                alpha_c,
                beta_c,
                p_c,
                pa_c,
                pb_c,
                spherical_a=basis.spherical,
                spherical_b=basis.spherical,
            )
            atoms_a = np.array([ao_subs[ia].atom_index for ia, _ in chunk_kept], dtype=np.intp)
            atoms_b = np.array([ao_subs[ib].atom_index for _, ib in chunk_kept], dtype=np.intp)

            shell_pairs = _ThreeCenterPairs(ao_subs, chunk_kept, n_ao)
            for gq in aux_groups:
                lq = gq.ang
                n_fq = gq.n_func
                l_tot = l_ab + lq + 1
                n_tuv_tot = _tuv_count(l_tot)

                r_g_per_q = (
                    16 * n_tuv_ab1 * n_cart(lq)
                    if aux_basis.spherical
                    else 8 * n_tuv_ab1 * _tuv_count(lq)
                )
                bytes_per_q = max(
                    1,
                    (24 * n_tuv_tot + r_g_per_q + 8 * (n_tuv_ab1 + n_ab) * n_fq) * n_pp,
                )
                max_q = max(1, _ERI3C_GRAD_SCRATCH_CAP_BYTES // bytes_per_q)
                q_chunks = _shell_slice_chunks(gq.prim_starts, gq.exponents.size, max_q)

                add_idx_bra = _tuv_add_table(l_ab + 1, lq, ket_exact_deg=aux_basis.spherical)
                if aux_basis.spherical:
                    c_q = cart_to_sph_matrix(lq)
                    n_cq = c_q.shape[1]
                    assert gq.sph_scale_ket is not None
                else:
                    assert gq.cart_h_ket is not None

                for q_sh0, q_sh1, qp0, qp1 in q_chunks:
                    n_qp = qp1 - qp0
                    n_qsh = q_sh1 - q_sh0
                    q_rel_starts = gq.prim_starts[q_sh0:q_sh1] - qp0
                    q_ao_idx = _ao_indices_for_shell_chunk(gq.ao_starts[q_sh0:q_sh1], n_fq)
                    q_atoms = gq.atom_indices[q_sh0:q_sh1]
                    exp_q = gq.exponents[qp0:qp1]
                    cen_q = gq.centers[qp0:qp1]

                    # The CPU reduction traverses shells inside each auxiliary component.
                    q_columns = q_ao_idx.reshape(n_qsh, n_fq).T.ravel()
                    g_chunk = shell_pairs.gather(
                        g3, q_columns, _ERI3C_GRAD_SCRATCH_CAP_BYTES
                    ).reshape(n_sp, n_ab, n_fq, n_qsh)

                    with np.errstate(**_IGNORE_FP):
                        pq_sum = p_c[:, None] + exp_q[None, :]
                        rho = (p_c[:, None] / pq_sum) * exp_q[None, :]
                        pref = (
                            (_TWO_PI_5_2 * kc_ab[:, None])
                            / (p_c[:, None] * exp_q[None, :] * np.sqrt(pq_sum))
                        )
                    if (
                        not np.all(np.isfinite(pq_sum))
                        or not np.all(np.isfinite(rho))
                        or not np.all(np.isfinite(pref))
                    ):
                        msg = "three-center ERI gradient prefactor overflowed to non-finite values"
                        raise ValueError(msg)

                    disp = (p_pos_c[:, None, :] - cen_q[None, :, :]).reshape(n_pp * n_qp, 3)
                    r_tot = _coulomb_r_tensor(l_tot, rho.ravel(), disp).reshape(
                        n_tuv_tot, n_pp, n_qp
                    )
                    del disp, rho, pq_sum

                    with np.errstate(**_IGNORE_FP):
                        if aux_basis.spherical:
                            assert gq.sph_scale_ket is not None
                            r_tot *= (pref * gq.sph_scale_ket[None, qp0:qp1])[None, :, :]
                        else:
                            assert gq.cart_h_ket is not None
                            r_tot *= pref[None, :, :]
                            hq = gq.cart_h_ket[qp0:qp1]

                        # Keep just the projected rows through the three axis contractions.
                        r_g_bra = r_tot[add_idx_bra]
                        del r_tot, pref
                        if aux_basis.spherical:
                            if lq >= 2:
                                r_g_2d = np.ascontiguousarray(
                                    r_g_bra.transpose(1, 0, 2, 3)
                                ).reshape(n_cq, n_tuv_ab1 * n_pp * n_qp)
                                del r_g_bra
                                r_sph = (c_q @ r_g_2d).reshape(n_fq, n_tuv_ab1, n_pp, n_qp)
                                del r_g_2d
                                r_for_bra = np.ascontiguousarray(
                                    r_sph.transpose(2, 1, 0, 3)
                                ).reshape(n_pp, n_tuv_ab1, n_fq * n_qp)
                                del r_sph
                            else:
                                r_for_bra = np.ascontiguousarray(
                                    r_g_bra.transpose(2, 0, 1, 3)
                                ).reshape(n_pp, n_tuv_ab1, n_fq * n_qp)
                                del r_g_bra
                        else:
                            r_sph = np.einsum("qmk,tkpq->ptmq", hq, r_g_bra)
                            del r_g_bra
                            r_for_bra = np.ascontiguousarray(r_sph).reshape(
                                n_pp, n_tuv_ab1, n_fq * n_qp
                            )
                            del r_sph

                        for axis in range(3):
                            # Smaller-exponent AO center derivative (d/dA on mask_bra, d/dB else):
                            deri_small_pp = np.matmul(e_3d_ds[axis], r_for_bra).reshape(
                                n_pp, n_ab, n_fq, n_qp
                            )

                            # The ket projection is independent of the bra index. Its
                            # order l_ab + 1 already includes all three shifted rows
                            # needed for d/dC_axis = -R[tuv + e_axis].
                            r_for_aux = np.take(r_for_bra, shifted_bra[axis], axis=1)
                            np.negative(r_for_aux, out=r_for_aux)

                            deri_aux_pp = np.matmul(e_3d, r_for_aux).reshape(
                                n_pp, n_ab, n_fq, n_qp
                            )
                            del r_for_aux
                            deri_bra_pp = np.where(
                                mask_bra[:, None, None, None],
                                deri_small_pp,
                                -(deri_small_pp + deri_aux_pp),
                            )
                            del deri_small_pp

                            deri_bra_sp = _sum_pair_primitives(deri_bra_pp, spans)
                            deri_aux_sp = _sum_pair_primitives(deri_aux_pp, spans)
                            del deri_bra_pp, deri_aux_pp
                            if n_qsh < n_qp:
                                deri_bra_sp = np.add.reduceat(deri_bra_sp, q_rel_starts, axis=3)
                                deri_aux_sp = np.add.reduceat(deri_aux_sp, q_rel_starts, axis=3)
                            d_bra = np.einsum("smfq,smfq->sq", g_chunk, deri_bra_sp)
                            d_aux = np.einsum("smfq,smfq->sq", g_chunk, deri_aux_sp)
                            del deri_bra_sp, deri_aux_sp

                            # Ket AO center derivative by exact translational invariance.
                            d_ket = -(d_bra + d_aux)
                            np.add.at(grad[:, axis], atoms_a, np.sum(d_bra, axis=1))
                            np.add.at(grad[:, axis], q_atoms, np.sum(d_aux, axis=0))
                            np.add.at(grad[:, axis], atoms_b, np.sum(d_ket, axis=1))
                    del g_chunk, r_for_bra

    _check_finite_array(grad, "eri_3c_gradient")
    return grad
