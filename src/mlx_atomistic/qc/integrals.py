"""Resolution-of-the-identity integral containers and factor builders."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np
import scipy.linalg

from mlx_atomistic._ozaki.policy import MAX_WORKSPACE
from mlx_atomistic.qc import _dispatch
from mlx_atomistic.qc._backend import (
    ensure_ozaki_available,
    max_width_for_ozaki,
    ozaki_operands_safe,
)
from mlx_atomistic.qc._eri_metal import (
    _DEFAULT_CHUNK_BYTES,
    _FP32_SAFE_COEFF_MAX,
    _FP32_SAFE_COORD_MAX,
    MAX_METAL_L_TOT,
    _compute_aux_subshell_schwarz_bounds,
    _compute_subshell_schwarz_bounds,
    _fp32_safe_array,
    _fp32_safe_exponents,
    _tuv_degrees,
    can_use_metal_eri_3c,
    compute_eri_3c_metal,
)
from mlx_atomistic.qc._gto_kernels import (
    _IGNORE_FP,
    _TWO_PI_5_2,
    _aux_screening_log_scale,
    _build_pair_e3d,
    _collect_ao_pair_batch,
    _expand_basis,
    _group_aux_by_l,
    _group_shell_pairs_by_l,
    _shell_slice_chunks,
    _tuv_count,
    compute_eri_2c_matrix,
    compute_eri_3c_tensor,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
)
from mlx_atomistic.qc._mp2_metal import contract_ri_b_metal
from mlx_atomistic.qc._spherical import n_cart
from mlx_atomistic.qc._validation import (
    _validate_optional_fingerprint,
    _validate_optional_schwarz_tol,
    compute_basis_fingerprint,
    compute_core_hamiltonian_fingerprint,
    compute_electronic_embedding_fingerprint,
    compute_geometry_basis_fingerprint,
    compute_geometry_fingerprint,
)
from mlx_atomistic.qc.basis import BasisSet, default_aux_basis, load_basis
from mlx_atomistic.qc.embedding import (
    PointChargeField,
    compute_point_charge_attraction,
    nuclear_mm_repulsion_energy,
)
from mlx_atomistic.qc.molecule import MolecularSystem

_SYMMETRY_TOL = 1e-10
_CHECK_CHUNK = 64
_CENTER_MATCH_TOL = 1e-12


def _as_real_f64_contiguous(
    value: np.ndarray,
    name: str,
    *,
    copy: bool = False,
) -> np.ndarray:
    if np.iscomplexobj(value):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {arr.dtype}"
        raise ValueError(msg)
    if copy:
        return np.array(arr, dtype=np.float64, copy=True, order="C")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _symmetrize_matrix(matrix: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(0.5 * matrix + 0.5 * matrix.T, dtype=np.float64)


def _check_matrix_finite_and_symmetric(
    matrix: np.ndarray,
    name: str,
    *,
    tol: float = _SYMMETRY_TOL,
) -> None:
    if not np.all(np.isfinite(matrix)):
        msg = f"{name} must contain only finite values"
        raise ValueError(msg)
    with np.errstate(over="ignore", invalid="ignore"):
        asym = float(np.max(np.abs(matrix - matrix.T)))
    if not np.isfinite(asym) or asym > tol:
        msg = f"{name} must be symmetric within {tol:.1e}, got max asymmetry {asym:.3e}"
        raise ValueError(msg)


def _check_chunked_finite_and_symmetric(
    tensor: np.ndarray,
    name: str,
    *,
    tol: float = _SYMMETRY_TOL,
    chunk: int = _CHECK_CHUNK,
) -> float:
    n_aux = tensor.shape[0]
    max_asym = 0.0
    for p0 in range(0, n_aux, chunk):
        blk = tensor[p0 : p0 + chunk]
        if not np.all(np.isfinite(blk)):
            msg = f"{name} must contain only finite values"
            raise ValueError(msg)
        with np.errstate(over="ignore", invalid="ignore"):
            asym = float(np.max(np.abs(blk - blk.transpose(0, 2, 1))))
        if not np.isfinite(asym) or asym > tol:
            msg = f"{name} slices must be symmetric within {tol:.1e}, got {asym:.3e}"
            raise ValueError(msg)
        if asym > max_asym:
            max_asym = asym
    return max_asym


def _symmetrize_tensor_inplace(tensor: np.ndarray, *, chunk: int = _CHECK_CHUNK) -> None:
    n_aux = tensor.shape[0]
    for p0 in range(0, n_aux, chunk):
        blk = tensor[p0 : p0 + chunk]
        sym = 0.5 * blk + 0.5 * blk.transpose(0, 2, 1)
        tensor[p0 : p0 + chunk] = sym


def _validate_overlap_psd(overlap: np.ndarray) -> None:
    with np.errstate(over="ignore", invalid="ignore"):
        s_evals = scipy.linalg.eigvalsh(overlap, check_finite=False)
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


def _validate_nonneg_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a real nonnegative number, got {value!r}"
        raise ValueError(msg)
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    out = float(value)
    if not np.isfinite(out) or out < 0.0:
        msg = f"{name} must be finite and nonnegative, got {value!r}"
        raise ValueError(msg)
    return out


def _ozaki_b_contraction_safe(proj: np.ndarray, eri_2d: np.ndarray) -> bool:
    """Return True when Ozaki-II pre-rounding is numerically safe for ``proj @ eri_2d``."""

    n_aux = int(proj.shape[1])
    try:
        max_width = max_width_for_ozaki(n_aux, target_prefix=18)
    except ValueError:
        return False
    return ozaki_operands_safe(proj, eri_2d, max_width=max_width, shared=False)


def _eri_3c_executes_fp32_bucket(
    orb_basis: BasisSet,
    aux: BasisSet,
    *,
    pair_screen_tol: float,
    schwarz_tol: float,
) -> bool:
    """Return True when at least one active 3c-ERI bucket actually executes in Metal FP32.

    Mirrors the exact per-bucket angular-momentum, Schwarz screening, primitive
    pair screening, and FP32 range checks inside `compute_eri_3c_metal`,
    short-circuiting on the first bucket eligible for Metal FP32 execution.
    """

    if not can_use_metal_eri_3c(orb_basis, aux):
        return False

    ao_subs = _expand_basis(orb_basis)
    aux_subs = _expand_basis(aux)
    all_centers = np.array(
        [sh.center for sh in ao_subs] + [sh.center for sh in aux_subs],
        dtype=np.float64,
    )
    origin = np.mean(all_centers, axis=0)

    q_pair_sub: np.ndarray | None = None
    q_aux_sub: np.ndarray | None = None
    max_q_aux = math.inf
    if schwarz_tol > 0.0:
        q_pair_sub = _compute_subshell_schwarz_bounds(ao_subs, spherical=orb_basis.spherical)
        q_aux_sub = _compute_aux_subshell_schwarz_bounds(aux_subs, spherical=aux.spherical)
        max_q_aux = float(np.max(q_aux_sub))
        if max_q_aux == 0.0:
            return False

    ao_buckets = _group_shell_pairs_by_l(ao_subs)
    aux_groups = _group_aux_by_l(aux_subs, spherical=aux.spherical)
    aux_sub_idx_map = {id(sh): idx for idx, sh in enumerate(aux_subs)}
    log_aux_scale = _aux_screening_log_scale(aux_subs) if pair_screen_tol > 0.0 else 0.0

    aux_prepared: list[
        tuple[
            object,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
        ]
    ] = []
    for gq in aux_groups:
        lq = gq.ang
        cen_shifted = np.ascontiguousarray(gq.centers - origin[None, :], dtype=np.float64)
        sub_indices = np.array(
            [aux_sub_idx_map[id(sh)] for sh in gq.subshells],
            dtype=np.intp,
        )
        if aux.spherical:
            sign_ket = -1.0 if (lq & 1) else 1.0
            with np.errstate(**_IGNORE_FP):
                q_scale_eff = np.ascontiguousarray(
                    _TWO_PI_5_2
                    * sign_ket
                    * gq.eff_coeffs
                    * np.power(2.0 * gq.exponents, -0.5 * lq)
                    / (gq.exponents * np.sqrt(gq.exponents)),
                    dtype=np.float64,
                )
            cart_h_eff = None
        else:
            assert gq.cart_h_ket is not None
            degs_q = _tuv_degrees(lq)
            with np.errstate(**_IGNORE_FP):
                q_fac = (
                    _TWO_PI_5_2
                    * np.power(2.0 * gq.exponents[:, None], 0.5 * degs_q[None, :])
                    / (gq.exponents * np.sqrt(gq.exponents))[:, None]
                )
                cart_h_eff = np.ascontiguousarray(
                    gq.cart_h_ket * q_fac[:, None, :],
                    dtype=np.float64,
                )
            q_scale_eff = None
        aux_prepared.append((gq, cen_shifted, sub_indices, q_scale_eff, cart_h_eff))

    chunk_cap = _DEFAULT_CHUNK_BYTES
    for (l_a, l_b), pairs in ao_buckets.items():
        if q_pair_sub is not None:
            active_pairs = [
                (ia, ib) for ia, ib in pairs if q_pair_sub[ia, ib] * max_q_aux >= schwarz_tol
            ]
            if not active_pairs:
                continue
            active_pairs.sort(
                key=lambda pair: float(q_pair_sub[pair[0], pair[1]]),
                reverse=True,
            )
        else:
            active_pairs = pairs

        l_ab = l_a + l_b
        n_tuv_ab = _tuv_count(l_ab)
        degs_ab = _tuv_degrees(l_ab)
        n_fa = (2 * l_a + 1) if orb_basis.spherical else n_cart(l_a)
        n_fb = (2 * l_b + 1) if orb_basis.spherical else n_cart(l_b)
        n_ab = n_fa * n_fb

        kept_all, starts_all, p_all, p_pos_all, pa_all, pb_all, k_all, c_all = (
            _collect_ao_pair_batch(
                ao_subs,
                active_pairs,
                l_a,
                l_b,
                screen_tol=pair_screen_tol,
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
            chunk_cap // max(1, 16 * (n_ca * n_cb + n_ab) * n_tuv_ab),
        )
        ao_chunks = _shell_slice_chunks(starts_all, n_pp_total, min(max_pp_e, 512))

        for sp0, sp1, pp0, pp1 in ao_chunks:
            chunk_kept = kept_all[sp0:sp1]
            p_c = p_all[pp0:pp1]
            p_pos_c = np.ascontiguousarray(
                p_pos_all[pp0:pp1] - origin[None, :],
                dtype=np.float64,
            )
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
                spherical_a=orb_basis.spherical,
                spherical_b=orb_basis.spherical,
            )
            with np.errstate(**_IGNORE_FP):
                scale_ab = (
                    (kc_ab / (p_c * np.sqrt(p_c)))[:, None]
                    * np.power(2.0 * p_c[:, None], 0.5 * degs_ab[None, :])
                )
                e_3d_eff = np.ascontiguousarray(e_3d * scale_ab[:, None, :], dtype=np.float64)

            ao_fp32_ok = (
                _fp32_safe_array(e_3d_eff, max_limit=_FP32_SAFE_COEFF_MAX)
                and _fp32_safe_exponents(p_c)
                and _fp32_safe_array(p_pos_c, max_limit=_FP32_SAFE_COORD_MAX)
            )
            if not ao_fp32_ok:
                continue

            max_q_chunk = (
                max(float(q_pair_sub[ia, ib]) for ia, ib in chunk_kept)
                if q_pair_sub is not None
                else math.inf
            )

            for gq_obj, cen_shifted, sub_indices, q_scale_full, cart_h_full in aux_prepared:
                gq = gq_obj
                if l_ab + gq.ang > MAX_METAL_L_TOT:
                    continue
                if q_aux_sub is not None:
                    keep_mask = (max_q_chunk * q_aux_sub[sub_indices]) >= schwarz_tol
                    if not np.any(keep_mask):
                        continue
                    all_kept = bool(np.all(keep_mask))
                else:
                    keep_mask = None
                    all_kept = True

                if all_kept:
                    exp_q_act = gq.exponents
                    cen_q_act = cen_shifted
                    q_scale_act = q_scale_full
                    cart_h_act = cart_h_full
                else:
                    assert keep_mask is not None
                    kept_q_idx = np.flatnonzero(keep_mask)
                    prim_slices: list[slice] = []
                    n_sh_gq = len(gq.subshells)
                    for s_i in kept_q_idx:
                        idx_i = int(s_i)
                        qp_a = int(gq.prim_starts[idx_i])
                        qp_b = (
                            int(gq.prim_starts[idx_i + 1])
                            if idx_i + 1 < n_sh_gq
                            else gq.exponents.size
                        )
                        prim_slices.append(slice(qp_a, qp_b))
                    exp_q_act = np.concatenate([gq.exponents[sl] for sl in prim_slices])
                    cen_q_act = np.ascontiguousarray(
                        np.concatenate([cen_shifted[sl] for sl in prim_slices], axis=0),
                        dtype=np.float64,
                    )
                    q_scale_act = (
                        np.concatenate([q_scale_full[sl] for sl in prim_slices])
                        if q_scale_full is not None
                        else None
                    )
                    cart_h_act = (
                        np.ascontiguousarray(
                            np.concatenate([cart_h_full[sl] for sl in prim_slices], axis=0),
                            dtype=np.float64,
                        )
                        if cart_h_full is not None
                        else None
                    )

                aux_fp32_ok = (
                    _fp32_safe_exponents(exp_q_act)
                    and _fp32_safe_array(cen_q_act, max_limit=_FP32_SAFE_COORD_MAX)
                    and (
                        q_scale_act is None
                        or _fp32_safe_array(q_scale_act, max_limit=_FP32_SAFE_COEFF_MAX)
                    )
                    and (
                        cart_h_act is None
                        or _fp32_safe_array(cart_h_act, max_limit=_FP32_SAFE_COEFF_MAX)
                    )
                )
                if aux_fp32_ok:
                    return True
    return False


def _fp32_contraction_operands_safe(proj: np.ndarray, eri: np.ndarray) -> bool:
    """Return True when both contraction operands sit safely in normal float32 range."""

    with np.errstate(over="ignore", invalid="ignore"):
        proj_max = float(np.max(np.abs(proj))) if proj.size else 0.0
        eri_max = float(np.max(np.abs(eri))) if eri.size else 0.0
    return (
        np.isfinite(proj_max)
        and np.isfinite(eri_max)
        and 1e-15 <= proj_max <= 1e15
        and 1e-15 <= eri_max <= 1e15
    )


def build_ri_b_tensor(
    metric_2c: np.ndarray,
    eri_3c: np.ndarray,
    *,
    lindep: float = 1e-12,
    backend: Literal["auto", "cpu", "metal"] = "auto",
    precision: Literal["fp64", "fp32"] = "fp64",
) -> np.ndarray:
    """Build the three-center RI factor ``B = J^{-1/2} (P|mu nu)`` in float64.

    Uses lower Cholesky factorization and a triangular solve as the fast path.
    Falls back to symmetric eigendecomposition when ``metric_2c`` is indefinite,
    singular, or ill-conditioned relative to ``lindep``. When Metal GPU
    contraction is enabled and conditioning guards pass, accelerates the
    projector contraction on Metal GPU.

    Args:
        metric_2c: Symmetric two-center metric of shape ``(n_aux, n_aux)``.
        eri_3c: Three-center electron repulsion integrals of shape
            ``(n_aux, n_ao, n_ao)`` with symmetric ``(n_ao, n_ao)`` slices.
        lindep: Eigenvalue cutoff used by the eigendecomposition fallback and
            Cholesky conditioning guard. Defaults to ``1e-12``.
        backend: Execution backend for the RI projector contraction, ``"auto"``,
            ``"cpu"``, or ``"metal"``. Defaults to ``"auto"``.
        precision: Contraction precision, ``"fp64"`` or ``"fp32"``. Defaults to
            ``"fp64"``.

    Returns:
        Contiguous float64 array ``B`` with shape ``(n_aux_eff, n_ao, n_ao)``.

    Raises:
        ValueError: If inputs have invalid shapes, non-finite values, asymmetry
            above ``1e-10``, negative ``lindep``, invalid ``backend`` or
            ``precision``, or no eigenvalues above ``lindep``.
        RuntimeError: If ``backend="metal"`` is requested when an Apple Silicon
            Metal GPU (or Apple10 Ozaki-II for ``precision="fp64"``) is
            unavailable.
    """

    lindep_val = _validate_nonneg_real(lindep, "lindep")
    if not isinstance(backend, str) or backend not in ("auto", "cpu", "metal"):
        msg = f"backend must be 'auto', 'cpu', or 'metal', got {backend!r}"
        raise ValueError(msg)
    if not isinstance(precision, str) or precision not in ("fp64", "fp32"):
        msg = f"precision must be 'fp64' or 'fp32', got {precision!r}"
        raise ValueError(msg)
    if backend == "metal" and not mx.metal.is_available():
        msg = "build_ri_b_tensor backend='metal' requires Apple Silicon Metal GPU"
        raise RuntimeError(msg)

    j2c = _as_real_f64_contiguous(metric_2c, "metric_2c")
    eri = _as_real_f64_contiguous(eri_3c, "eri_3c")
    if j2c.ndim != 2 or j2c.shape[0] != j2c.shape[1] or j2c.shape[0] < 1:
        msg = f"metric_2c must have square shape (n_aux, n_aux) with n_aux >= 1, got {j2c.shape}"
        raise ValueError(msg)
    n_aux = j2c.shape[0]
    if eri.ndim != 3 or eri.shape[0] != n_aux or eri.shape[1] != eri.shape[2] or eri.shape[1] < 1:
        msg = (
            f"eri_3c must have shape ({n_aux}, n_ao, n_ao) with n_ao >= 1, got {eri.shape}"
        )
        raise ValueError(msg)
    n_ao = eri.shape[1]

    _check_matrix_finite_and_symmetric(j2c, "metric_2c")
    _check_chunked_finite_and_symmetric(eri, "eri_3c")
    j2c_sym = _symmetrize_matrix(j2c)
    eri_2d = eri.reshape(n_aux, n_ao * n_ao)

    ozaki_ok = False
    use_metal = False
    if backend == "metal":
        if precision == "fp64":
            ensure_ozaki_available(workspace=MAX_WORKSPACE)
            ozaki_ok = True
        else:
            ozaki_ok = _dispatch._auto_host(MAX_WORKSPACE) is not None
        use_metal = True
    elif backend == "auto":
        if (
            os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() != "cpu"
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
            and n_aux * n_ao * n_ao >= 1_000_000
        ):
            ozaki_ok = _dispatch._auto_host(MAX_WORKSPACE) is not None
            use_metal = ozaki_ok if precision == "fp64" else True
    ozaki_min_dim = 0 if backend == "metal" else 256
    ozaki_min_ops = 0 if backend == "metal" else 2**31

    with np.errstate(over="ignore", invalid="ignore"):
        anorm = float(np.max(np.sum(np.abs(j2c_sym), axis=0)))
        eri_max = float(np.max(np.abs(eri_2d))) if eri_2d.size else 0.0
    eri_fp32_ok = np.isfinite(eri_max) and 1e-15 <= eri_max <= 1e15
    use_eigh = (
        not np.isfinite(anorm)
        or anorm <= 0.0
        or bool(np.any(np.diag(j2c_sym) <= 0.0))
    )
    b_2d: np.ndarray | None = None
    if not use_eigh:
        try:
            chol = scipy.linalg.cholesky(j2c_sym, lower=True, check_finite=False)
        except scipy.linalg.LinAlgError:
            use_eigh = True
        else:
            rcond, info = scipy.linalg.lapack.dpocon(chol, anorm, uplo="L")
            diag_chol = np.diag(chol)
            if (
                info != 0
                or not np.isfinite(rcond)
                or rcond <= 1e-13
                or (
                    lindep_val > 0.0
                    and (
                        rcond * anorm <= 10.0 * lindep_val
                        or bool(np.any(diag_chol <= np.sqrt(lindep_val)))
                    )
                )
            ):
                use_eigh = True
            else:
                if use_metal:
                    use_chol_inv_fp32 = precision == "fp32" and rcond >= 1e-3 and eri_fp32_ok
                    ozaki_chol_worth = (
                        n_aux >= ozaki_min_dim
                        and 2 * n_aux * n_aux * (n_ao * n_ao) >= ozaki_min_ops
                    )
                    # Keep backend="auto", precision="fp64" Cholesky on backward-stable
                    # solve_triangular. Reserve explicit L^{-1} @ E via Ozaki for
                    # well-conditioned explicit backend="metal" requests.
                    use_chol_inv_fp64 = (
                        backend == "metal"
                        and ozaki_ok
                        and ozaki_chol_worth
                        and rcond >= 1e-4
                        and (precision == "fp64" or not use_chol_inv_fp32)
                    )
                    if use_chol_inv_fp32 or use_chol_inv_fp64:
                        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                            chol_inv = scipy.linalg.solve_triangular(
                                chol,
                                np.eye(n_aux, dtype=np.float64),
                                lower=True,
                                check_finite=False,
                            )
                        if np.all(np.isfinite(chol_inv)):
                            fp32_ready = use_chol_inv_fp32 and _fp32_contraction_operands_safe(
                                chol_inv, eri_2d
                            )
                            fp64_ready = (
                                not fp32_ready
                                and backend == "metal"
                                and ozaki_ok
                                and ozaki_chol_worth
                                and rcond >= 1e-4
                                and _ozaki_b_contraction_safe(chol_inv, eri_2d)
                            )
                            if fp32_ready or fp64_ready:
                                contract_prec: Literal["fp64", "fp32"] = (
                                    "fp32" if fp32_ready else "fp64"
                                )
                                b_2d = contract_ri_b_metal(
                                    chol_inv,
                                    eri_2d,
                                    precision=contract_prec,
                                    min_dim=ozaki_min_dim,
                                    min_ops=ozaki_min_ops,
                                )
                                if not np.all(np.isfinite(b_2d)):
                                    b_2d = None
                if b_2d is None:
                    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                        b_2d = scipy.linalg.solve_triangular(
                            chol,
                            eri_2d,
                            lower=True,
                            check_finite=False,
                        )
                if not np.all(np.isfinite(b_2d)):
                    use_eigh = True
                    b_2d = None

    if use_eigh or b_2d is None:
        with np.errstate(over="ignore", invalid="ignore"):
            evals, evecs = scipy.linalg.eigh(j2c_sym, check_finite=False)
        if not np.all(np.isfinite(evals)):
            msg = "metric_2c eigendecomposition produced non-finite eigenvalues"
            raise ValueError(msg)
        keep = evals > lindep_val
        if not np.any(keep):
            msg = f"all metric_2c eigenvalues fall at or below lindep={lindep_val:.3e}"
            raise ValueError(msg)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            evals_kept = evals[keep]
            inv_sqrt = 1.0 / np.sqrt(evals_kept)
            projector = inv_sqrt[:, None] * evecs[:, keep].T
            if use_metal:
                eval_ratio = float(np.min(evals_kept) / np.max(evals_kept))
                if (
                    precision == "fp32"
                    and np.isfinite(eval_ratio)
                    and eval_ratio >= 1e-3
                    and _fp32_contraction_operands_safe(projector, eri_2d)
                ):
                    b_2d = contract_ri_b_metal(projector, eri_2d, precision="fp32")
                    if not np.all(np.isfinite(b_2d)):
                        b_2d = projector @ eri_2d
                elif ozaki_ok and _ozaki_b_contraction_safe(projector, eri_2d):
                    b_2d = contract_ri_b_metal(
                        projector,
                        eri_2d,
                        precision="fp64",
                        min_dim=ozaki_min_dim,
                        min_ops=ozaki_min_ops,
                    )
                else:
                    b_2d = projector @ eri_2d
            else:
                b_2d = projector @ eri_2d

    b_tensor = np.ascontiguousarray(b_2d.reshape(-1, n_ao, n_ao), dtype=np.float64)
    if not np.all(np.isfinite(b_tensor)):
        msg = "build_ri_b_tensor produced non-finite values"
        raise ValueError(msg)
    _symmetrize_tensor_inplace(b_tensor)
    return b_tensor


def _validate_one_electron_and_scalars(
    overlap_in: np.ndarray,
    kinetic_in: np.ndarray,
    nuclear_in: np.ndarray,
    nuclear_repulsion_energy: float,
    n_electrons: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    overlap_raw = _as_real_f64_contiguous(overlap_in, "overlap")
    kinetic_raw = _as_real_f64_contiguous(kinetic_in, "kinetic")
    nuclear_raw = _as_real_f64_contiguous(nuclear_in, "nuclear")

    if (
        overlap_raw.ndim != 2
        or overlap_raw.shape[0] != overlap_raw.shape[1]
        or overlap_raw.shape[0] < 1
    ):
        msg = (
            "overlap must have square shape (n_ao, n_ao) with n_ao >= 1, "
            f"got {overlap_raw.shape}"
        )
        raise ValueError(msg)
    n_ao = overlap_raw.shape[0]
    if kinetic_raw.shape != (n_ao, n_ao):
        msg = f"kinetic must have shape {(n_ao, n_ao)}, got {kinetic_raw.shape}"
        raise ValueError(msg)
    if nuclear_raw.shape != (n_ao, n_ao):
        msg = f"nuclear must have shape {(n_ao, n_ao)}, got {nuclear_raw.shape}"
        raise ValueError(msg)

    _check_matrix_finite_and_symmetric(overlap_raw, "overlap")
    _check_matrix_finite_and_symmetric(kinetic_raw, "kinetic")
    _check_matrix_finite_and_symmetric(nuclear_raw, "nuclear")

    overlap = _symmetrize_matrix(overlap_raw)
    kinetic = _symmetrize_matrix(kinetic_raw)
    nuclear = _symmetrize_matrix(nuclear_raw)
    _validate_overlap_psd(overlap)
    overlap.setflags(write=False)
    kinetic.setflags(write=False)
    nuclear.setflags(write=False)

    if isinstance(nuclear_repulsion_energy, bool) or not isinstance(
        nuclear_repulsion_energy, (int, float, np.number)
    ):
        msg = (
            "nuclear_repulsion_energy must be a finite real number, "
            f"got {nuclear_repulsion_energy!r}"
        )
        raise ValueError(msg)
    if isinstance(nuclear_repulsion_energy, (complex, np.complexfloating)):
        msg = "nuclear_repulsion_energy must be real-valued"
        raise ValueError(msg)
    e_nuc = float(nuclear_repulsion_energy)
    if not np.isfinite(e_nuc):
        msg = f"nuclear_repulsion_energy must be finite, got {e_nuc!r}"
        raise ValueError(msg)

    if isinstance(n_electrons, bool) or not isinstance(n_electrons, (int, np.integer)):
        msg = f"n_electrons must be an integer, got {n_electrons!r}"
        raise ValueError(msg)
    n_elec = int(n_electrons)
    if n_elec < 1:
        msg = f"n_electrons must be at least 1, got {n_elec}"
        raise ValueError(msg)

    return overlap, kinetic, nuclear, e_nuc, n_elec


@dataclass(frozen=True)
class RIIntegrals:
    """One-electron and three-center RI integrals in float64 atomic units.

    All integral arrays stored on an instance are defensively copied,
    symmetrized, and marked read-only.

    Attributes:
        overlap: Read-only symmetric positive-semidefinite AO overlap matrix of
            shape ``(n_ao, n_ao)``.
        kinetic: Read-only symmetric AO kinetic energy matrix of shape
            ``(n_ao, n_ao)``.
        nuclear: Read-only symmetric AO nuclear attraction matrix of shape
            ``(n_ao, n_ao)``.
        b_tensor: Read-only three-center RI factor for SCF of shape
            ``(n_aux, n_ao, n_ao)``.
        nuclear_repulsion_energy: Nuclear-nuclear repulsion energy in Hartree.
        n_electrons: Total number of electrons.
        b_tensor_mp2: Optional read-only RI factor dedicated to MP2 of shape
            ``(n_aux_mp2, n_ao, n_ao)``.
        point_charges: Optional `PointChargeField` already embedded in
            ``nuclear`` and ``nuclear_repulsion_energy``.
        eri_precision: Precision used when evaluating the three-center ERIs
            that formed ``b_tensor`` (``"fp64"`` or ``"fp32"``). Defaults to
            ``"fp64"``.
        geometry_fingerprint: Optional SHA-256 fingerprint binding nuclear
            species and coordinates in Bohr.
        basis_fingerprint: Optional SHA-256 fingerprint binding the orbital
            basis shells.
        aux_basis_fingerprint: Optional SHA-256 fingerprint binding the SCF
            auxiliary basis shells.
        aux_basis_mp2_fingerprint: Optional SHA-256 fingerprint binding a
            distinct MP2 auxiliary basis when ``b_tensor_mp2`` is populated.
        geometry_basis_fingerprint: Optional SHA-256 fingerprint binding
            molecular geometry and orbital basis together.
        electronic_embedding_fingerprint: SHA-256 fingerprint capturing the
            electronic point-charge field independent of ``include_nuc_mm``.
        core_hamiltonian_fingerprint: SHA-256 fingerprint binding the
            one-electron overlap, kinetic, and nuclear attraction matrices.
        eri_schwarz_tol: Optional applied Cauchy-Schwarz screening threshold
            for SCF three-center ERIs (``0.0`` when unscreened, ``None`` when
            unknown on manually built containers).
        eri_schwarz_tol_mp2: Optional applied Cauchy-Schwarz screening
            threshold for separate MP2 three-center ERIs when ``b_tensor_mp2``
            is populated.
    """

    overlap: np.ndarray
    kinetic: np.ndarray
    nuclear: np.ndarray
    b_tensor: np.ndarray
    nuclear_repulsion_energy: float
    n_electrons: int
    b_tensor_mp2: np.ndarray | None = None
    point_charges: PointChargeField | None = None
    eri_precision: Literal["fp64", "fp32"] = "fp64"
    geometry_fingerprint: str | None = None
    basis_fingerprint: str | None = None
    aux_basis_fingerprint: str | None = None
    aux_basis_mp2_fingerprint: str | None = None
    geometry_basis_fingerprint: str | None = None
    electronic_embedding_fingerprint: str | None = None
    core_hamiltonian_fingerprint: str | None = None
    eri_schwarz_tol: float | None = None
    eri_schwarz_tol_mp2: float | None = None

    def __post_init__(self) -> None:
        if self.point_charges is not None and not isinstance(
            self.point_charges, PointChargeField
        ):
            msg = (
                "point_charges must be a PointChargeField or None, "
                f"got {type(self.point_charges).__name__}"
            )
            raise ValueError(msg)
        if self.eri_precision not in ("fp64", "fp32"):
            msg = f"eri_precision must be 'fp64' or 'fp32', got {self.eri_precision!r}"
            raise ValueError(msg)
        overlap, kinetic, nuclear, e_nuc, n_elec = _validate_one_electron_and_scalars(
            self.overlap,
            self.kinetic,
            self.nuclear,
            self.nuclear_repulsion_energy,
            self.n_electrons,
        )
        n_ao = overlap.shape[0]
        b_tensor = _as_real_f64_contiguous(self.b_tensor, "b_tensor", copy=True)
        if (
            b_tensor.ndim != 3
            or b_tensor.shape[0] < 1
            or b_tensor.shape[1:] != (n_ao, n_ao)
        ):
            msg = (
                f"b_tensor must have shape (n_aux, {n_ao}, {n_ao}) with n_aux >= 1, "
                f"got {b_tensor.shape}"
            )
            raise ValueError(msg)
        _check_chunked_finite_and_symmetric(b_tensor, "b_tensor")
        _symmetrize_tensor_inplace(b_tensor)
        b_tensor.setflags(write=False)

        b_mp2: np.ndarray | None = None
        if self.b_tensor_mp2 is not None:
            b_mp2 = _as_real_f64_contiguous(self.b_tensor_mp2, "b_tensor_mp2", copy=True)
            if b_mp2.ndim != 3 or b_mp2.shape[0] < 1 or b_mp2.shape[1:] != (n_ao, n_ao):
                msg = (
                    f"b_tensor_mp2 must have shape (n_aux_mp2, {n_ao}, {n_ao}) with "
                    f"n_aux_mp2 >= 1, got {b_mp2.shape}"
                )
                raise ValueError(msg)
            _check_chunked_finite_and_symmetric(b_mp2, "b_tensor_mp2")
            _symmetrize_tensor_inplace(b_mp2)
            b_mp2.setflags(write=False)

        geom_fp = _validate_optional_fingerprint(
            self.geometry_fingerprint, "geometry_fingerprint"
        )
        basis_fp = _validate_optional_fingerprint(
            self.basis_fingerprint, "basis_fingerprint"
        )
        aux_fp = _validate_optional_fingerprint(
            self.aux_basis_fingerprint, "aux_basis_fingerprint"
        )
        aux_mp2_fp = _validate_optional_fingerprint(
            self.aux_basis_mp2_fingerprint, "aux_basis_mp2_fingerprint"
        )
        geom_basis_fp = _validate_optional_fingerprint(
            self.geometry_basis_fingerprint, "geometry_basis_fingerprint"
        )
        emb_fp = compute_electronic_embedding_fingerprint(self.point_charges)
        hcore_fp = compute_core_hamiltonian_fingerprint(overlap, kinetic, nuclear)
        eri_s_tol = _validate_optional_schwarz_tol(
            self.eri_schwarz_tol, "eri_schwarz_tol"
        )
        eri_s_tol_mp2 = _validate_optional_schwarz_tol(
            self.eri_schwarz_tol_mp2, "eri_schwarz_tol_mp2"
        )

        object.__setattr__(self, "overlap", overlap)
        object.__setattr__(self, "kinetic", kinetic)
        object.__setattr__(self, "nuclear", nuclear)
        object.__setattr__(self, "b_tensor", b_tensor)
        object.__setattr__(self, "nuclear_repulsion_energy", e_nuc)
        object.__setattr__(self, "n_electrons", n_elec)
        object.__setattr__(self, "b_tensor_mp2", b_mp2)
        object.__setattr__(self, "point_charges", self.point_charges)
        object.__setattr__(self, "eri_precision", self.eri_precision)
        object.__setattr__(self, "geometry_fingerprint", geom_fp)
        object.__setattr__(self, "basis_fingerprint", basis_fp)
        object.__setattr__(self, "aux_basis_fingerprint", aux_fp)
        object.__setattr__(self, "aux_basis_mp2_fingerprint", aux_mp2_fp)
        object.__setattr__(self, "geometry_basis_fingerprint", geom_basis_fp)
        object.__setattr__(self, "electronic_embedding_fingerprint", emb_fp)
        object.__setattr__(self, "core_hamiltonian_fingerprint", hcore_fp)
        object.__setattr__(self, "eri_schwarz_tol", eri_s_tol)
        object.__setattr__(self, "eri_schwarz_tol_mp2", eri_s_tol_mp2)

    @property
    def has_point_charges(self) -> bool:
        """Return whether classical MM point charges are embedded in these integrals."""

        return self.point_charges is not None

    @property
    def n_ao(self) -> int:
        """Return the number of atomic orbital basis functions."""

        return int(self.overlap.shape[0])

    @property
    def n_aux(self) -> int:
        """Return the number of SCF auxiliary basis functions."""

        return int(self.b_tensor.shape[0])

    @property
    def n_aux_mp2(self) -> int:
        """Return the number of auxiliary basis functions used for MP2."""

        if self.b_tensor_mp2 is not None:
            return int(self.b_tensor_mp2.shape[0])
        return int(self.b_tensor.shape[0])

    @classmethod
    def from_metric(
        cls,
        overlap: np.ndarray,
        kinetic: np.ndarray,
        nuclear: np.ndarray,
        metric_2c: np.ndarray,
        eri_3c: np.ndarray,
        *,
        nuclear_repulsion_energy: float,
        n_electrons: int,
        lindep: float = 1e-12,
        metric_2c_mp2: np.ndarray | None = None,
        eri_3c_mp2: np.ndarray | None = None,
        point_charges: PointChargeField | None = None,
        eri_precision: Literal["fp64", "fp32"] = "fp64",
        eri_schwarz_tol: float | None = None,
        eri_schwarz_tol_mp2: float | None = None,
    ) -> RIIntegrals:
        """Construct `RIIntegrals` by factoring raw two- and three-center integrals.

        Args:
            overlap: AO overlap matrix ``(n_ao, n_ao)``.
            kinetic: AO kinetic energy matrix ``(n_ao, n_ao)``.
            nuclear: AO nuclear attraction matrix ``(n_ao, n_ao)``.
            metric_2c: Two-center metric matrix for SCF ``(n_aux, n_aux)``.
            eri_3c: Three-center integrals for SCF ``(n_aux, n_ao, n_ao)``.
            nuclear_repulsion_energy: Nuclear repulsion energy in Hartree.
            n_electrons: Total number of electrons.
            lindep: Eigenvalue cutoff passed to `build_ri_b_tensor`.
            metric_2c_mp2: Optional two-center metric matrix for MP2.
            eri_3c_mp2: Optional three-center integrals for MP2.
            point_charges: Optional `PointChargeField` already embedded in
                ``nuclear`` and ``nuclear_repulsion_energy``.
            eri_precision: Precision tag recording how ``eri_3c`` was evaluated
                (``"fp64"`` or ``"fp32"``). Defaults to ``"fp64"``.
            eri_schwarz_tol: Optional applied Cauchy-Schwarz screening
                threshold for ``eri_3c`` (``0.0`` when unscreened).
            eri_schwarz_tol_mp2: Optional applied Cauchy-Schwarz screening
                threshold for ``eri_3c_mp2`` when supplied.

        Returns:
            A validated `RIIntegrals` instance.

        Raises:
            ValueError: If only one of ``metric_2c_mp2`` and ``eri_3c_mp2`` is
                supplied, or if any integral validation fails.
        """

        if point_charges is not None and not isinstance(point_charges, PointChargeField):
            msg = (
                "point_charges must be a PointChargeField or None, "
                f"got {type(point_charges).__name__}"
            )
            raise ValueError(msg)
        if eri_precision not in ("fp64", "fp32"):
            msg = f"eri_precision must be 'fp64' or 'fp32', got {eri_precision!r}"
            raise ValueError(msg)
        eri_s_tol = _validate_optional_schwarz_tol(eri_schwarz_tol, "eri_schwarz_tol")
        eri_s_tol_mp2 = _validate_optional_schwarz_tol(
            eri_schwarz_tol_mp2, "eri_schwarz_tol_mp2"
        )
        if (metric_2c_mp2 is None) != (eri_3c_mp2 is None):
            msg = "metric_2c_mp2 and eri_3c_mp2 must both be provided or both be None"
            raise ValueError(msg)

        ovlp, kin, nuc, e_nuc, n_elec = _validate_one_electron_and_scalars(
            overlap,
            kinetic,
            nuclear,
            nuclear_repulsion_energy,
            n_electrons,
        )
        n_ao = ovlp.shape[0]
        eri_arr = np.asarray(eri_3c)
        if eri_arr.ndim != 3 or eri_arr.shape[1:] != (n_ao, n_ao):
            msg = (
                f"eri_3c must have shape (n_aux, {n_ao}, {n_ao}) matching overlap, "
                f"got {eri_arr.shape}"
            )
            raise ValueError(msg)
        if eri_3c_mp2 is not None:
            eri_mp2_arr = np.asarray(eri_3c_mp2)
            if eri_mp2_arr.ndim != 3 or eri_mp2_arr.shape[1:] != (n_ao, n_ao):
                msg = (
                    f"eri_3c_mp2 must have shape (n_aux_mp2, {n_ao}, {n_ao}) matching "
                    f"overlap, got {eri_mp2_arr.shape}"
                )
                raise ValueError(msg)

        b_tensor = build_ri_b_tensor(metric_2c, eri_3c, lindep=lindep)
        b_tensor.setflags(write=False)
        b_tensor_mp2: np.ndarray | None = None
        if metric_2c_mp2 is not None and eri_3c_mp2 is not None:
            b_tensor_mp2 = build_ri_b_tensor(metric_2c_mp2, eri_3c_mp2, lindep=lindep)
            b_tensor_mp2.setflags(write=False)

        emb_fp = compute_electronic_embedding_fingerprint(point_charges)
        hcore_fp = compute_core_hamiltonian_fingerprint(ovlp, kin, nuc)

        instance = object.__new__(cls)
        object.__setattr__(instance, "overlap", ovlp)
        object.__setattr__(instance, "kinetic", kin)
        object.__setattr__(instance, "nuclear", nuc)
        object.__setattr__(instance, "b_tensor", b_tensor)
        object.__setattr__(instance, "nuclear_repulsion_energy", e_nuc)
        object.__setattr__(instance, "n_electrons", n_elec)
        object.__setattr__(instance, "b_tensor_mp2", b_tensor_mp2)
        object.__setattr__(instance, "point_charges", point_charges)
        object.__setattr__(instance, "eri_precision", eri_precision)
        object.__setattr__(instance, "geometry_fingerprint", None)
        object.__setattr__(instance, "basis_fingerprint", None)
        object.__setattr__(instance, "aux_basis_fingerprint", None)
        object.__setattr__(instance, "aux_basis_mp2_fingerprint", None)
        object.__setattr__(instance, "geometry_basis_fingerprint", None)
        object.__setattr__(instance, "electronic_embedding_fingerprint", emb_fp)
        object.__setattr__(instance, "core_hamiltonian_fingerprint", hcore_fp)
        object.__setattr__(instance, "eri_schwarz_tol", eri_s_tol)
        object.__setattr__(instance, "eri_schwarz_tol_mp2", eri_s_tol_mp2)
        return instance


def _validate_basis_matches_system(
    system: MolecularSystem,
    basis: BasisSet,
    name: str,
) -> None:
    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if not isinstance(basis, BasisSet):
        msg = f"{name} must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    n_atoms = system.n_atoms
    covered_atoms: set[int] = set()
    for idx, sh in enumerate(basis.shells):
        if sh.atom_index >= n_atoms:
            msg = (
                f"{name}.shells[{idx}].atom_index ({sh.atom_index}) exceeds "
                f"system.n_atoms ({n_atoms})"
            )
            raise ValueError(msg)
        expected = system.positions_bohr[sh.atom_index]
        diff = float(np.max(np.abs(sh.center_bohr - expected)))
        if diff > _CENTER_MATCH_TOL:
            msg = (
                f"{name}.shells[{idx}].center_bohr disagrees with "
                f"system.positions_bohr[{sh.atom_index}] by {diff:.3e} Bohr"
            )
            raise ValueError(msg)
        covered_atoms.add(sh.atom_index)
    if len(covered_atoms) != n_atoms:
        missing = sorted(set(range(n_atoms)) - covered_atoms)
        msg = f"{name} does not cover all atoms in system (missing atom indices: {missing})"
        raise ValueError(msg)


def compute_overlap(basis: BasisSet) -> np.ndarray:
    """Compute the symmetric float64 AO overlap matrix ``S``.

    Args:
        basis: Validated `BasisSet` instance.

    Returns:
        Contiguous symmetric float64 matrix of shape ``(n_ao, n_ao)``.

    Raises:
        ValueError: If ``basis`` is not a `BasisSet`.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    return compute_overlap_matrix(basis)


def compute_kinetic(basis: BasisSet) -> np.ndarray:
    """Compute the symmetric float64 AO kinetic energy matrix ``T``.

    Args:
        basis: Validated `BasisSet` instance.

    Returns:
        Contiguous symmetric float64 matrix of shape ``(n_ao, n_ao)`` in Hartree.

    Raises:
        ValueError: If ``basis`` is not a `BasisSet`.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    return compute_kinetic_matrix(basis)


def compute_nuclear_attraction(system: MolecularSystem, basis: BasisSet) -> np.ndarray:
    """Compute the symmetric float64 AO nuclear attraction matrix ``V``.

    Args:
        system: `MolecularSystem` supplying nuclear charges and coordinates.
        basis: `BasisSet` bound to ``system``.

    Returns:
        Contiguous symmetric float64 matrix of shape ``(n_ao, n_ao)`` in Hartree.

    Raises:
        ValueError: If ``system`` or ``basis`` is invalid or mismatched.
    """

    _validate_basis_matches_system(system, basis, "basis")
    return compute_nuclear_matrix(system.atomic_numbers, system.positions_bohr, basis)


def compute_eri_2c(aux_basis: BasisSet) -> np.ndarray:
    """Compute the symmetric float64 two-center Coulomb metric ``(P|Q)``.

    Args:
        aux_basis: Auxiliary `BasisSet` instance.

    Returns:
        Contiguous symmetric float64 matrix of shape ``(n_aux, n_aux)``.

    Raises:
        ValueError: If ``aux_basis`` is not a `BasisSet`.
    """

    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    return compute_eri_2c_matrix(aux_basis)


def compute_eri_3c(
    basis: BasisSet,
    aux_basis: BasisSet,
    *,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    precision: Literal["fp64", "fp32"] = "fp64",
    backend: Literal["auto", "cpu", "metal"] = "auto",
) -> np.ndarray:
    """Compute the three-center ERI tensor ``(P|mu nu)`` on CPU or Metal GPU.

    Defaults to exact float64 CPU evaluation. When ``precision="fp32"`` and
    ``backend`` is ``"auto"`` or ``"metal"``, dispatches to the parallel Metal
    3-center kernel with Schwarz screening only when both an Apple Silicon
    Metal GPU is available and ``mx.default_device() == mx.gpu``. Under a CPU
    default device, unavailable Metal, or angular momenta above the Metal
    ceiling, both ``"auto"`` and ``"metal"`` fall back cleanly to exact float64
    CPU evaluation. This differs from `compute_point_charge_attraction`, where
    ``backend="metal"`` streams directly on ``mx.gpu`` and raises
    `RuntimeError` if Metal is unavailable.

    Args:
        basis: Orbital `BasisSet` instance.
        aux_basis: Auxiliary `BasisSet` instance.
        pair_screen_tol: Tight primitive-pair overlap screening threshold.
            Defaults to ``1e-15``. Set to ``0.0`` to disable screening.
        schwarz_tol: Cauchy-Schwarz shell-triple screening threshold used on
            the Metal path. Defaults to ``1e-12``. Set to ``0.0`` to disable
            Schwarz screening.
        precision: Integral evaluation precision, ``"fp64"`` or ``"fp32"``.
            Defaults to ``"fp64"``.
        backend: Execution backend, ``"auto"``, ``"cpu"``, or ``"metal"``.
            Defaults to ``"auto"``.

    Returns:
        Contiguous float64 tensor of shape ``(n_aux, n_ao, n_ao)``.

    Raises:
        ValueError: If ``basis``, ``aux_basis``, ``pair_screen_tol``,
            ``schwarz_tol``, ``precision``, or ``backend`` is invalid.
    """

    if not isinstance(basis, BasisSet):
        msg = f"basis must be a BasisSet, got {type(basis).__name__}"
        raise ValueError(msg)
    if not isinstance(aux_basis, BasisSet):
        msg = f"aux_basis must be a BasisSet, got {type(aux_basis).__name__}"
        raise ValueError(msg)
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    schwarz_val = _validate_nonneg_real(schwarz_tol, "schwarz_tol")
    if precision not in ("fp64", "fp32"):
        msg = f"precision must be 'fp64' or 'fp32', got {precision!r}"
        raise ValueError(msg)
    if backend not in ("auto", "cpu", "metal"):
        msg = f"backend must be 'auto', 'cpu', or 'metal', got {backend!r}"
        raise ValueError(msg)

    if backend == "cpu" or precision == "fp64":
        return compute_eri_3c_tensor(basis, aux_basis, pair_screen_tol=screen_tol)
    if can_use_metal_eri_3c(basis, aux_basis):
        return compute_eri_3c_metal(
            basis,
            aux_basis,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val,
            precision="fp32",
        )
    return compute_eri_3c_tensor(basis, aux_basis, pair_screen_tol=screen_tol)


def build_ri_integrals(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    aux_basis_mp2: str | BasisSet | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
    point_charges: PointChargeField | None = None,
) -> RIIntegrals:
    """Build complete float64 RI integrals directly from geometry and basis names.

    Evaluates one-electron ``S``, ``T``, ``V`` matrices and density-fitting
    three-center ``B = J^{-1/2} (P|mu nu)`` factors autonomously with no
    external quantum chemistry engine. The ``spherical`` option applies to the
    orbital basis when ``basis`` is given as a name. String auxiliary basis
    names always use their canonical spherical convention, and custom auxiliary
    angular conventions can be supplied via a pre-built `BasisSet`.

    When ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
    ERIs follow `compute_eri_3c` (requiring ``mx.default_device() == mx.gpu``
    and falling back to float64 CPU otherwise), whereas point-charge embedding
    integrals follow `compute_point_charge_attraction` (streaming explicitly on
    ``mx.gpu`` and raising `RuntimeError` if Metal is unavailable). The
    resulting `RIIntegrals.eri_precision` attribute records whether Metal FP32
    three-center ERIs were actually used.

    Args:
        system: Target `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` bound to ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            ``default_aux_basis(basis_name, role="jkfit")`` when omitted.
        aux_basis_mp2: Optional MP2 auxiliary basis name or `BasisSet`. Reuses
            ``b_tensor`` without duplicate work when omitted or identical to
            ``aux_basis``.
        spherical: Optional spherical/Cartesian override for the orbital basis.
        lindep: Eigenvalue threshold passed to `build_ri_b_tensor`.
            Defaults to ``1e-12``.
        pair_screen_tol: Primitive-pair screening tolerance passed to
            `compute_eri_3c`. Defaults to ``1e-15``.
        schwarz_tol: Cauchy-Schwarz shell-triple screening threshold forwarded
            to `compute_eri_3c` when using Metal FP32 evaluation. Defaults to
            ``1e-12``.
        eri_precision: Three-center ERI evaluation precision, ``"fp64"`` or
            ``"fp32"``. Defaults to ``"fp64"``.
        eri_backend: Execution backend for three-center ERIs and point-charge
            embedding integrals, ``"auto"``, ``"cpu"``, or ``"metal"``.
            Defaults to ``"auto"``.
        point_charges: Optional classical `PointChargeField` for QM/MM
            electrostatic embedding. Adds ``V_mm`` into ``nuclear`` and
            nuclear-MM repulsion into ``nuclear_repulsion_energy`` when
            ``point_charges.include_nuc_mm`` is ``True``.

    Returns:
        Validated, immutable `RIIntegrals` ready for `run_rhf`, `run_uhf`,
        `run_rimp2`, and `run_riump2`.

    Raises:
        ValueError: If ``system``, basis names, pre-built basis coordinates,
            ``spherical``, ``lindep``, ``pair_screen_tol``, ``schwarz_tol``,
            ``eri_precision``, ``eri_backend``, or ``point_charges`` are
            invalid.
        RuntimeError: If ``eri_precision="fp32"`` and ``eri_backend="metal"``
            are requested with ``point_charges`` when an Apple Silicon Metal
            GPU is unavailable.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if spherical is not None and not isinstance(spherical, bool):
        msg = f"spherical must be a bool or None, got {spherical!r}"
        raise ValueError(msg)
    if point_charges is not None and not isinstance(point_charges, PointChargeField):
        msg = (
            "point_charges must be a PointChargeField or None, "
            f"got {type(point_charges).__name__}"
        )
        raise ValueError(msg)
    lindep_val = _validate_nonneg_real(lindep, "lindep")
    screen_tol = _validate_nonneg_real(pair_screen_tol, "pair_screen_tol")
    schwarz_val = _validate_nonneg_real(schwarz_tol, "schwarz_tol")
    if not isinstance(eri_precision, str) or eri_precision not in ("fp64", "fp32"):
        msg = f"eri_precision must be 'fp64' or 'fp32', got {eri_precision!r}"
        raise ValueError(msg)
    if not isinstance(eri_backend, str) or eri_backend not in ("auto", "cpu", "metal"):
        msg = f"eri_backend must be 'auto', 'cpu', or 'metal', got {eri_backend!r}"
        raise ValueError(msg)

    if isinstance(basis, str):
        orb_basis = load_basis(system, basis, spherical=spherical)
    elif isinstance(basis, BasisSet):
        if spherical is not None and basis.spherical != spherical:
            msg = (
                f"spherical={spherical} conflicts with pre-built basis.spherical="
                f"{basis.spherical}"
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

    mp2_aux: BasisSet | None
    if aux_basis_mp2 is None:
        mp2_aux = None
    elif isinstance(aux_basis_mp2, str):
        mp2_aux = load_basis(system, aux_basis_mp2)
    elif isinstance(aux_basis_mp2, BasisSet):
        _validate_basis_matches_system(system, aux_basis_mp2, "aux_basis_mp2")
        mp2_aux = aux_basis_mp2
    else:
        msg = (
            "aux_basis_mp2 must be a basis name string, BasisSet, or None, "
            f"got {type(aux_basis_mp2).__name__}"
        )
        raise ValueError(msg)

    overlap = compute_overlap_matrix(orb_basis)
    kinetic = compute_kinetic_matrix(orb_basis)
    nuclear = compute_nuclear_matrix(system.atomic_numbers, system.positions_bohr, orb_basis)
    e_nuc_total = system.nuclear_repulsion_energy
    if point_charges is not None:
        emb_backend = "cpu" if eri_precision == "fp64" else eri_backend
        e_nuc_total = e_nuc_total + nuclear_mm_repulsion_energy(system, point_charges)
        if point_charges.n_charges > 0:
            nuclear = nuclear + compute_point_charge_attraction(
                point_charges,
                orb_basis,
                backend=emb_backend,
            )
        elif emb_backend == "metal":
            compute_point_charge_attraction(
                point_charges,
                orb_basis,
                backend=emb_backend,
            )
    ovlp, kin, nuc, e_nuc, n_elec = _validate_one_electron_and_scalars(
        overlap,
        kinetic,
        nuclear,
        e_nuc_total,
        system.n_electrons,
    )

    gpu_default = (
        os.environ.get("MLX_ATOMISTIC_DEVICE", "").strip().lower() != "cpu"
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    )

    def _resolve_b_opts(
        used_fp32: bool,
    ) -> tuple[Literal["auto", "cpu", "metal"], Literal["fp64", "fp32"]]:
        if not gpu_default or eri_backend == "cpu":
            return "cpu", "fp64"
        if used_fp32:
            return eri_backend, "fp32"
        if eri_backend == "metal":
            return (
                "metal" if _dispatch._auto_host(MAX_WORKSPACE) is not None else "cpu",
                "fp64",
            )
        return "auto", "fp64"

    used_fp32_scf = (
        eri_precision == "fp32"
        and eri_backend != "cpu"
        and _eri_3c_executes_fp32_bucket(
            orb_basis,
            scf_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val,
        )
    )
    b_backend_scf, b_prec_scf = _resolve_b_opts(used_fp32_scf)
    j2c_scf = compute_eri_2c_matrix(scf_aux)
    eri3c_scf = compute_eri_3c(
        orb_basis,
        scf_aux,
        pair_screen_tol=screen_tol,
        schwarz_tol=schwarz_val,
        precision=eri_precision,
        backend=eri_backend,
    )
    b_tensor = build_ri_b_tensor(
        j2c_scf,
        eri3c_scf,
        lindep=lindep_val,
        backend=b_backend_scf,
        precision=b_prec_scf,
    )
    b_tensor.setflags(write=False)
    del j2c_scf, eri3c_scf

    b_tensor_mp2: np.ndarray | None = None
    used_fp32_mp2 = False
    if mp2_aux is not None and mp2_aux.shells != scf_aux.shells:
        used_fp32_mp2 = (
            eri_precision == "fp32"
            and eri_backend != "cpu"
            and _eri_3c_executes_fp32_bucket(
                orb_basis,
                mp2_aux,
                pair_screen_tol=screen_tol,
                schwarz_tol=schwarz_val,
            )
        )
        b_backend_mp2, b_prec_mp2 = _resolve_b_opts(used_fp32_mp2)
        j2c_mp2 = compute_eri_2c_matrix(mp2_aux)
        eri3c_mp2 = compute_eri_3c(
            orb_basis,
            mp2_aux,
            pair_screen_tol=screen_tol,
            schwarz_tol=schwarz_val,
            precision=eri_precision,
            backend=eri_backend,
        )
        b_tensor_mp2 = build_ri_b_tensor(
            j2c_mp2,
            eri3c_mp2,
            lindep=lindep_val,
            backend=b_backend_mp2,
            precision=b_prec_mp2,
        )
        b_tensor_mp2.setflags(write=False)
        del j2c_mp2, eri3c_mp2

    actual_eri_precision: Literal["fp64", "fp32"] = (
        "fp32" if (used_fp32_scf or used_fp32_mp2) else "fp64"
    )
    scf_entered_metal = (
        eri_precision == "fp32"
        and eri_backend != "cpu"
        and can_use_metal_eri_3c(orb_basis, scf_aux)
    )
    eri_s_tol_scf = float(schwarz_val) if (scf_entered_metal and schwarz_val > 0.0) else 0.0
    eri_s_tol_mp2: float | None = None
    if b_tensor_mp2 is not None and mp2_aux is not None:
        mp2_entered_metal = (
            eri_precision == "fp32"
            and eri_backend != "cpu"
            and can_use_metal_eri_3c(orb_basis, mp2_aux)
        )
        eri_s_tol_mp2 = float(schwarz_val) if (mp2_entered_metal and schwarz_val > 0.0) else 0.0
    geom_fp = compute_geometry_fingerprint(system)
    basis_fp = compute_basis_fingerprint(orb_basis)
    aux_fp = compute_basis_fingerprint(scf_aux)
    aux_mp2_fp = (
        compute_basis_fingerprint(mp2_aux)
        if b_tensor_mp2 is not None and mp2_aux is not None
        else None
    )
    geom_basis_fp = compute_geometry_basis_fingerprint(system, orb_basis)
    emb_fp = compute_electronic_embedding_fingerprint(point_charges)
    hcore_fp = compute_core_hamiltonian_fingerprint(ovlp, kin, nuc)

    instance = object.__new__(RIIntegrals)
    object.__setattr__(instance, "overlap", ovlp)
    object.__setattr__(instance, "kinetic", kin)
    object.__setattr__(instance, "nuclear", nuc)
    object.__setattr__(instance, "b_tensor", b_tensor)
    object.__setattr__(instance, "nuclear_repulsion_energy", e_nuc)
    object.__setattr__(instance, "n_electrons", n_elec)
    object.__setattr__(instance, "b_tensor_mp2", b_tensor_mp2)
    object.__setattr__(instance, "point_charges", point_charges)
    object.__setattr__(instance, "eri_precision", actual_eri_precision)
    object.__setattr__(instance, "geometry_fingerprint", geom_fp)
    object.__setattr__(instance, "basis_fingerprint", basis_fp)
    object.__setattr__(instance, "aux_basis_fingerprint", aux_fp)
    object.__setattr__(instance, "aux_basis_mp2_fingerprint", aux_mp2_fp)
    object.__setattr__(instance, "geometry_basis_fingerprint", geom_basis_fp)
    object.__setattr__(instance, "electronic_embedding_fingerprint", emb_fp)
    object.__setattr__(instance, "core_hamiltonian_fingerprint", hcore_fp)
    object.__setattr__(instance, "eri_schwarz_tol", eri_s_tol_scf)
    object.__setattr__(instance, "eri_schwarz_tol_mp2", eri_s_tol_mp2)
    return instance
