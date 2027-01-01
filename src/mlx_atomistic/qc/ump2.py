"""Open-shell RI-UMP2 correlation energy solver in float64 and Metal FP32."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, blas_provider
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._backend import (
    bounded_qc_allocator,
    ensure_metal_fp32_available,
    ensure_ozaki_available,
    max_width_for_ozaki,
    round_rows_for_ozaki,
)
from mlx_atomistic.qc._dispatch import (
    ozaki_correlation_channel_safe,
    ozaki_opposite_spin_safe,
    plan_auto_correlation,
    resident_factor_bytes,
)
from mlx_atomistic.qc._mp2_metal import _build_b_iap_ozaki
from mlx_atomistic.qc._ump2_metal import (
    _build_spin_b_iap_metal,
    run_rimp2_mlx_fp32,
    run_rimp2_ozaki_metal,
    run_riump2_os_mlx_fp32,
    run_riump2_os_ozaki_metal,
)
from mlx_atomistic.qc._validation import (
    validate_scf_identity,
    validate_scf_integrals_pair,
)
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.embedding import PointChargeField, nuclear_mm_repulsion_energy
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _check_matrix_finite_and_symmetric,
    _correlation_factor,
    build_ri_integrals,
)
from mlx_atomistic.qc.molecule import _CHEMCORE_ORBITALS, MolecularSystem
from mlx_atomistic.qc.uhf import UHFConfig, UHFResult, run_uhf

RIUMP2Backend = Literal["cpu", "ozaki", "mlx_fp32"]

__all__ = [
    "RIUMP2Backend",
    "RIUMP2Config",
    "RIUMP2Result",
    "run_ri_ump2",
    "run_riump2",
]

_UMP2_HALF_TRANSFORM_CAP_BYTES = 64 << 20
_UMP2_TILE_CAP_BYTES = 64 << 20
_UMP2_OZAKI_TILE_CAP_BYTES = 128 << 20
_UMP2_FP32_TILE_CAP_BYTES = 64 << 20
_SEMICANON_OFFDIAG_TOL = 1e-12
_ORTHO_TOL = 1e-8
_MATCH_TOL = 1e-10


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


def _require_finite_real_scalar(value: object, name: str) -> float:
    if isinstance(value, (complex, np.complexfloating)):
        msg = f"{name} must be real-valued"
        raise ValueError(msg)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    try:
        out = float(value)
    except OverflowError as exc:
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg) from exc
    if not np.isfinite(out):
        msg = f"{name} must be finite, got {value!r}"
        raise ValueError(msg)
    return out


@dataclass(frozen=True)
class RIUMP2Config:
    """Configuration for open-shell RI-UMP2 correlation calculations.

    Attributes:
        n_frozen: Explicit number of lowest core orbitals to freeze in both
            alpha and beta spin channels. Must satisfy ``n_frozen <= n_beta``.
        frozen_core: If ``True``, freeze core orbitals using ``system`` atomic
            numbers matching PySCF ``chemcore``. Cannot be combined with
            ``n_frozen > 0``.
        block_size: Optional occupied-orbital tile size for pair-batched
            contractions. Automatically bounded to keep tiles within 64 MiB
            when ``None``.
        allow_unconverged: If ``True``, allow evaluating doubles-only
            semicanonical RI-UMP2 (without a non-Brillouin singles term) on an
            unconverged `UHFResult` for diagnostics. Defaults to ``False``.
        backend: The default ``"auto"`` chooses CPU or Ozaki-II for all active
            spin channels using tile sizes, energy gaps and available Metal memory.
            ``"cpu"`` uses float64 BLAS. ``"ozaki"`` can pre-round transformed
            integrals before binary64 dots and double-float GPU reduction.
            Explicit ``"mlx_fp32"`` uses mixed-precision Metal FP32 GEMM.
        ozaki_workspace_bytes: Metal workspace cap in bytes for Ozaki-II GEMMs.
        ozaki_target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        ozaki_min_dim: Minimum matrix dimension for Ozaki-II dispatch.
        ozaki_min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II dispatch.
    """

    n_frozen: int = 0
    frozen_core: bool = False
    block_size: int | None = None
    allow_unconverged: bool = False
    backend: Literal["auto", RIUMP2Backend] = "auto"
    ozaki_workspace_bytes: int = MAX_WORKSPACE
    ozaki_target_prefix: Literal[16, 18] = 18
    ozaki_min_dim: int = 256
    ozaki_min_ops: int = 2**31

    def __post_init__(self) -> None:
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        frozen_core = _require_bool(self.frozen_core, "frozen_core")
        allow_unconverged = _require_bool(self.allow_unconverged, "allow_unconverged")
        if frozen_core and n_frozen > 0:
            msg = "frozen_core=True cannot be combined with n_frozen > 0"
            raise ValueError(msg)
        block_size: int | None = None
        if self.block_size is not None:
            blk = _require_nonneg_int(self.block_size, "block_size")
            if blk < 1:
                msg = f"block_size must be at least 1, got {blk}"
                raise ValueError(msg)
            block_size = blk
        if not isinstance(self.backend, str) or self.backend not in (
            "auto", "cpu", "ozaki", "mlx_fp32"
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

        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "frozen_core", frozen_core)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "allow_unconverged", allow_unconverged)
        object.__setattr__(self, "ozaki_workspace_bytes", workspace)
        object.__setattr__(self, "ozaki_target_prefix", target_prefix)
        object.__setattr__(self, "ozaki_min_dim", min_dim)
        object.__setattr__(self, "ozaki_min_ops", min_ops)


@dataclass(frozen=True)
class RIUMP2Result:
    """Result container for an open-shell RI-UMP2 correlation calculation.

    Attributes:
        alpha_alpha_energy: Same-spin alpha-alpha correlation energy in Hartree.
        beta_beta_energy: Same-spin beta-beta correlation energy in Hartree.
        same_spin_energy: Total same-spin energy ``E_aa + E_bb`` in Hartree.
        opposite_spin_energy: Opposite-spin alpha-beta correlation energy in Hartree.
        correlation_energy: Total UMP2 correlation energy ``E_ss + E_os`` in Hartree.
        total_energy: Total energy ``E_UHF + E_corr`` in Hartree.
        n_frozen: Number of frozen core orbitals per spin channel.
        n_alpha_active: Number of correlated alpha occupied orbitals.
        n_beta_active: Number of correlated beta occupied orbitals.
        n_virt_alpha: Number of alpha virtual orbitals.
        n_virt_beta: Number of beta virtual orbitals.
        backend_used: Resolved backend (``"cpu"``, ``"ozaki"``, or
            ``"mlx_fp32"``).
        gemm_info: Recorded GEMM routing metadata from GPU tile contractions.
    """

    alpha_alpha_energy: float
    beta_beta_energy: float
    same_spin_energy: float
    opposite_spin_energy: float
    correlation_energy: float
    total_energy: float
    n_frozen: int
    n_alpha_active: int
    n_beta_active: int
    n_virt_alpha: int
    n_virt_beta: int
    backend_used: RIUMP2Backend = "cpu"
    gemm_info: tuple[GemmInfo, ...] = ()

    def __post_init__(self) -> None:
        e_aa = _require_finite_real_scalar(self.alpha_alpha_energy, "alpha_alpha_energy")
        e_bb = _require_finite_real_scalar(self.beta_beta_energy, "beta_beta_energy")
        e_ss = _require_finite_real_scalar(self.same_spin_energy, "same_spin_energy")
        e_os = _require_finite_real_scalar(self.opposite_spin_energy, "opposite_spin_energy")
        e_corr = _require_finite_real_scalar(self.correlation_energy, "correlation_energy")
        e_tot = _require_finite_real_scalar(self.total_energy, "total_energy")
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        n_alpha_active = _require_nonneg_int(self.n_alpha_active, "n_alpha_active")
        n_beta_active = _require_nonneg_int(self.n_beta_active, "n_beta_active")
        n_virt_alpha = _require_nonneg_int(self.n_virt_alpha, "n_virt_alpha")
        n_virt_beta = _require_nonneg_int(self.n_virt_beta, "n_virt_beta")
        if not isinstance(self.backend_used, str) or self.backend_used not in (
            "cpu",
            "ozaki",
            "mlx_fp32",
        ):
            msg = (
                "backend_used must be 'cpu', 'ozaki', or 'mlx_fp32', "
                f"got {self.backend_used!r}"
            )
            raise ValueError(msg)
        if not isinstance(self.gemm_info, tuple) or not all(
            isinstance(item, GemmInfo) for item in self.gemm_info
        ):
            msg = "gemm_info must be a tuple of GemmInfo instances"
            raise ValueError(msg)

        object.__setattr__(self, "alpha_alpha_energy", e_aa)
        object.__setattr__(self, "beta_beta_energy", e_bb)
        object.__setattr__(self, "same_spin_energy", e_ss)
        object.__setattr__(self, "opposite_spin_energy", e_os)
        object.__setattr__(self, "correlation_energy", e_corr)
        object.__setattr__(self, "total_energy", e_tot)
        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "n_alpha_active", n_alpha_active)
        object.__setattr__(self, "n_beta_active", n_beta_active)
        object.__setattr__(self, "n_virt_alpha", n_virt_alpha)
        object.__setattr__(self, "n_virt_beta", n_virt_beta)
        object.__setattr__(self, "backend_used", self.backend_used)
        object.__setattr__(self, "gemm_info", self.gemm_info)


def _semicanonicalize_spin_channel(
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    fock_ao: np.ndarray,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ensure active occupied and virtual Fock blocks are diagonal for one spin."""

    n_occ = c_occ.shape[1]
    n_vir = c_vir.shape[1]
    if n_occ == 0 or n_vir == 0:
        return (
            c_occ,
            c_vir,
            np.empty((n_occ,), dtype=np.float64),
            np.empty((n_vir,), dtype=np.float64),
        )

    f_oo = np.ascontiguousarray(c_occ.T @ fock_ao @ c_occ, dtype=np.float64)
    f_oo = 0.5 * f_oo + 0.5 * f_oo.T
    f_vv = np.ascontiguousarray(c_vir.T @ fock_ao @ c_vir, dtype=np.float64)
    f_vv = 0.5 * f_vv + 0.5 * f_vv.T
    if not (np.all(np.isfinite(f_oo)) and np.all(np.isfinite(f_vv))):
        msg = f"{label} active MO Fock matrices contain non-finite values"
        raise ValueError(msg)

    off_oo = float(np.max(np.abs(f_oo - np.diag(np.diag(f_oo)))))
    off_vv = float(np.max(np.abs(f_vv - np.diag(np.diag(f_vv)))))

    if off_oo <= _SEMICANON_OFFDIAG_TOL:
        eps_o = np.ascontiguousarray(np.diag(f_oo), dtype=np.float64)
        c_occ_sc = c_occ
    else:
        eps_o, u_o = scipy.linalg.eigh(f_oo, check_finite=False)
        c_occ_sc = np.ascontiguousarray(c_occ @ u_o, dtype=np.float64)

    if off_vv <= _SEMICANON_OFFDIAG_TOL:
        eps_v = np.ascontiguousarray(np.diag(f_vv), dtype=np.float64)
        c_vir_sc = c_vir
    else:
        eps_v, u_v = scipy.linalg.eigh(f_vv, check_finite=False)
        c_vir_sc = np.ascontiguousarray(c_vir @ u_v, dtype=np.float64)

    if not (np.all(np.isfinite(eps_o)) and np.all(np.isfinite(eps_v))):
        msg = f"{label} semicanonical orbital energies must be finite"
        raise ValueError(msg)
    if float(np.max(eps_o)) >= float(np.min(eps_v)):
        msg = (
            f"RI-UMP2 requires strictly positive active {label} virtual-occupied "
            "energy denominators"
        )
        raise ValueError(msg)
    return c_occ_sc, c_vir_sc, eps_o, eps_v


def _build_spin_b_iap(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    *,
    symmetrize_chunks: bool = False,
) -> np.ndarray:
    """Transform AO three-center tensor into ``(n_occ_act, n_virt, n_aux)`` order."""

    n_aux, n_ao, _ = b_tensor.shape
    n_occ = c_occ.shape[1]
    n_vir = c_vir.shape[1]
    b_iap = np.empty((n_occ, n_vir, n_aux), dtype=np.float64, order="C")
    bytes_per_p = max(1, 16 * n_ao * n_ao if symmetrize_chunks else 8 * n_ao * n_occ)
    p_blk = max(1, min(n_aux, _UMP2_HALF_TRANSFORM_CAP_BYTES // bytes_per_p))
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        b_blk = b_tensor[p0:p1]
        if symmetrize_chunks:
            b_blk = 0.5 * b_blk + 0.5 * b_blk.transpose(0, 2, 1)
        tmp_pui = (b_blk.reshape(bp * n_ao, n_ao) @ c_occ).reshape(bp, n_ao, n_occ)
        tmp_piu = np.ascontiguousarray(tmp_pui.transpose(0, 2, 1)).reshape(bp * n_occ, n_ao)
        b_pia = (tmp_piu @ c_vir).reshape(bp, n_occ, n_vir)
        b_iap[:, :, p0:p1] = b_pia.transpose(1, 2, 0)
    return b_iap


def _select_tile_sizes(
    n_occ_a: int,
    n_virt_a: int,
    n_occ_b: int,
    n_virt_b: int,
    block_override: int | None,
) -> tuple[int, int]:
    if block_override is not None:
        return min(block_override, max(1, n_occ_a)), min(block_override, max(1, n_occ_b))
    max_elems = max(1, _UMP2_TILE_CAP_BYTES // 8)
    # Keep bi * bj * n_va * n_vb <= max_elems whenever a single (1, 1) pair fits.
    max_side = max(1, int(np.sqrt(max_elems)))
    ba = max(1, min(n_occ_a, max_side // max(1, n_virt_a)))
    bb = max(1, min(n_occ_b, max_side // max(1, n_virt_b)))
    max_pairs = max(1, max_elems // (max(1, n_virt_a) * max(1, n_virt_b)))
    if ba * bb > max_pairs:
        if ba > 1:
            ba = max(1, min(ba, max_pairs // bb))
        if ba * bb > max_pairs and bb > 1:
            bb = max(1, min(bb, max_pairs // ba))
    return ba, bb


def _select_backend_tile_sizes(
    n_occ_a: int,
    n_virt_a: int,
    n_occ_b: int,
    n_virt_b: int,
    n_aux: int,
    *,
    block_override: int | None,
    backend: RIUMP2Backend,
    workspace: int,
    target_prefix: Literal[16, 18],
    recommended_bytes: int | None,
    same_spin: bool = False,
) -> tuple[int, int]:
    if block_override is not None:
        return min(block_override, max(1, n_occ_a)), min(block_override, max(1, n_occ_b))
    if backend == "cpu":
        return _select_tile_sizes(n_occ_a, n_virt_a, n_occ_b, n_virt_b, None)

    cap_bytes = (
        _UMP2_FP32_TILE_CAP_BYTES if backend == "mlx_fp32" else _UMP2_OZAKI_TILE_CAP_BYTES
    )
    elem_bytes = 4 if backend == "mlx_fp32" else 8
    max_elems = max(1, cap_bytes // elem_bytes)
    max_side = max(1, int(np.sqrt(max_elems)))
    ba = max(1, min(n_occ_a, max_side // max(1, n_virt_a)))
    bb = max(1, min(n_occ_b, max_side // max(1, n_virt_b)))
    max_pairs = max(1, max_elems // (max(1, n_virt_a) * max(1, n_virt_b)))
    if ba * bb > max_pairs:
        if ba > 1:
            ba = max(1, min(ba, max_pairs // bb))
        if ba * bb > max_pairs and bb > 1:
            bb = max(1, min(bb, max_pairs // ba))

    if backend != "ozaki":
        return ba, bb

    eff_budget = min(workspace, MAX_WORKSPACE)
    if recommended_bytes is not None:
        eff_budget = min(eff_budget, recommended_bytes // 10)

    def fits(cand_a: int, cand_b: int) -> bool:
        m = cand_a * n_virt_a
        n = cand_b * n_virt_b
        inp = input_usage(m, n, n_aux, False, shared=False).peak_bytes
        tile = tile_usage(m, n, n_aux, (target_prefix,)).peak_bytes
        return inp + tile <= eff_budget

    if same_spin:
        blk = min(ba, bb)
        while blk > 1 and not fits(blk, blk):
            blk -= 1
        return blk, blk

    while (ba > 1 or bb > 1) and not fits(ba, bb):
        if ba > 1 and (bb == 1 or ba * n_virt_a >= bb * n_virt_b):
            ba -= 1
        elif bb > 1:
            bb -= 1
    return ba, bb


def _preround_b_iap_inplace(
    b_iap: np.ndarray,
    *,
    max_width: int,
    row_chunk: int = 2048,
) -> None:
    flat = b_iap.reshape(-1, b_iap.shape[2])
    n_rows, n_aux = flat.shape
    rc = min(n_rows, row_chunk)
    preround_bytes = (8 if flat.dtype == np.dtype(np.float64) else 16) * rc * n_aux + 32 * rc
    if preround_bytes > _UMP2_OZAKI_TILE_CAP_BYTES:
        _admission.admit(additional_bytes=int(preround_bytes))
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(n_rows, r0 + row_chunk)
        flat[r0:r1] = round_rows_for_ozaki(flat[r0:r1], max_width=max_width)


def _has_ozaki_eligible_same_spin_block(
    n_occ: int,
    n_virt: int,
    n_aux: int,
    block_size: int,
    *,
    min_dim: int,
    min_ops: int,
) -> bool:
    for i0 in range(0, n_occ, block_size):
        bi = min(n_occ, i0 + block_size) - i0
        m = bi * n_virt
        for j0 in range(i0, n_occ, block_size):
            bj = min(n_occ, j0 + block_size) - j0
            n = bj * n_virt
            if min(m, n, n_aux) >= min_dim and 2 * m * n * n_aux >= min_ops:
                return True
    return False


def _has_ozaki_eligible_os_block(
    n_oa: int,
    n_va: int,
    n_ob: int,
    n_vb: int,
    n_aux: int,
    block_a: int,
    block_b: int,
    *,
    min_dim: int,
    min_ops: int,
) -> bool:
    for i0 in range(0, n_oa, block_a):
        bi = min(n_oa, i0 + block_a) - i0
        m = bi * n_va
        for j0 in range(0, n_ob, block_b):
            bj = min(n_ob, j0 + block_b) - j0
            n = bj * n_vb
            if min(m, n, n_aux) >= min_dim and 2 * m * n * n_aux >= min_ops:
                return True
    return False


def _accumulate_same_spin_mp2(
    b_iap: np.ndarray,
    eps_occ: np.ndarray,
    eps_vir: np.ndarray,
    *,
    block_size: int,
) -> float:
    """Compute exact antisymmetrized same-spin MP2 energy via upper-triangle tiles."""

    n_occ, n_vir, n_aux = b_iap.shape
    if n_occ <= 1 or n_vir <= 1:
        return 0.0

    eps_vv = eps_vir[:, None] + eps_vir[None, :]
    e_ss = 0.0
    for i0 in range(0, n_occ, block_size):
        i1 = min(n_occ, i0 + block_size)
        bi = i1 - i0
        b_i = b_iap[i0:i1].reshape(bi * n_vir, n_aux)
        for j0 in range(i0, n_occ, block_size):
            j1 = min(n_occ, j0 + block_size)
            bj = j1 - j0
            if i0 == j0 and bi <= 1:
                continue
            b_j = b_i if i0 == j0 else b_iap[j0:j1].reshape(bj * n_vir, n_aux)
            g_blk = (b_i @ b_j.T).reshape(bi, n_vir, bj, n_vir)
            for ii in range(bi):
                gi = i0 + ii
                j_start = ii + 1 if i0 == j0 else 0
                for jj in range(j_start, bj):
                    gj = j0 + jj
                    iajb = g_blk[ii, :, jj, :]
                    asym = iajb - iajb.T
                    denom = (eps_occ[gi] + eps_occ[gj]) - eps_vv
                    e_ss += 0.5 * float(np.sum((asym * asym) / denom))
    return float(e_ss)


def _accumulate_opposite_spin_mp2(
    b_iap_a: np.ndarray,
    b_iap_b: np.ndarray,
    eps_occ_a: np.ndarray,
    eps_vir_a: np.ndarray,
    eps_occ_b: np.ndarray,
    eps_vir_b: np.ndarray,
    *,
    block_a: int,
    block_b: int,
) -> float:
    """Compute exact opposite-spin alpha-beta MP2 energy via rectangular tiles."""

    n_oa, n_va, n_aux = b_iap_a.shape
    n_ob, n_vb, _ = b_iap_b.shape
    if n_oa == 0 or n_ob == 0 or n_va == 0 or n_vb == 0:
        return 0.0

    eps_vv = eps_vir_a[:, None] + eps_vir_b[None, :]
    e_os = 0.0
    for i0 in range(0, n_oa, block_a):
        i1 = min(n_oa, i0 + block_a)
        bi = i1 - i0
        b_i = b_iap_a[i0:i1].reshape(bi * n_va, n_aux)
        for j0 in range(0, n_ob, block_b):
            j1 = min(n_ob, j0 + block_b)
            bj = j1 - j0
            b_j = b_iap_b[j0:j1].reshape(bj * n_vb, n_aux)
            g_blk = (b_i @ b_j.T).reshape(bi, n_va, bj, n_vb)
            for ii in range(bi):
                ei = eps_occ_a[i0 + ii]
                for jj in range(bj):
                    iajb = g_blk[ii, :, jj, :]
                    denom = (ei + eps_occ_b[j0 + jj]) - eps_vv
                    e_os += float(np.sum((iajb * iajb) / denom))
    return float(e_os)


def _validate_uhf_and_resolve_b(
    uhf: UHFResult,
    integrals: RIIntegrals | None,
    b_tensor: np.ndarray | None,
    *,
    allow_unconverged: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    if not isinstance(uhf, UHFResult):
        msg = f"uhf must be a UHFResult instance, got {type(uhf).__name__}"
        raise ValueError(msg)
    if not uhf.converged and not allow_unconverged:
        msg = "RI-UMP2 requires a converged UHFResult (or allow_unconverged=True)"
        raise ValueError(msg)

    n_ao = int(uhf.mo_coefficients_alpha.shape[0])
    n_mo = int(uhf.n_mo)
    n_elec = uhf.n_alpha + uhf.n_beta

    _check_matrix_finite_and_symmetric(uhf.overlap_matrix, "uhf.overlap_matrix")
    _check_matrix_finite_and_symmetric(uhf.fock_matrix_alpha, "uhf.fock_matrix_alpha")
    _check_matrix_finite_and_symmetric(uhf.fock_matrix_beta, "uhf.fock_matrix_beta")
    overlap = 0.5 * uhf.overlap_matrix + 0.5 * uhf.overlap_matrix.T
    f_a = np.ascontiguousarray(
        0.5 * uhf.fock_matrix_alpha + 0.5 * uhf.fock_matrix_alpha.T,
        dtype=np.float64,
    )
    f_b = np.ascontiguousarray(
        0.5 * uhf.fock_matrix_beta + 0.5 * uhf.fock_matrix_beta.T,
        dtype=np.float64,
    )

    eye_mo = np.eye(n_mo, dtype=np.float64)
    for c_mo, label in (
        (uhf.mo_coefficients_alpha, "mo_coefficients_alpha"),
        (uhf.mo_coefficients_beta, "mo_coefficients_beta"),
    ):
        ortho_err = float(np.max(np.abs(c_mo.T @ overlap @ c_mo - eye_mo)))
        if not np.isfinite(ortho_err) or ortho_err > _ORTHO_TOL:
            msg = (
                f"uhf.{label} must be orthonormal under uhf.overlap_matrix "
                f"(max error {ortho_err:.3e} > {_ORTHO_TOL:.1e})"
            )
            raise ValueError(msg)

    if integrals is not None:
        if not isinstance(integrals, RIIntegrals):
            msg = f"integrals must be an RIIntegrals instance, got {type(integrals).__name__}"
            raise ValueError(msg)
        if integrals.n_ao != n_ao:
            msg = f"integrals.n_ao ({integrals.n_ao}) does not match uhf AO count ({n_ao})"
            raise ValueError(msg)
        if integrals.n_electrons != n_elec:
            msg = (
                f"integrals.n_electrons ({integrals.n_electrons}) does not match "
                f"uhf.n_alpha + uhf.n_beta ({n_elec})"
            )
            raise ValueError(msg)
        ov_diff = float(np.max(np.abs(integrals.overlap - overlap)))
        if ov_diff > _MATCH_TOL:
            msg = (
                "integrals.overlap does not match uhf.overlap_matrix "
                f"(max diff {ov_diff:.3e} > {_MATCH_TOL:.1e})"
            )
            raise ValueError(msg)
        nuc_diff = abs(float(integrals.nuclear_repulsion_energy) - uhf.nuclear_repulsion_energy)
        if nuc_diff > _MATCH_TOL:
            msg = (
                "integrals.nuclear_repulsion_energy does not match uhf.nuclear_repulsion_energy "
                f"(diff {nuc_diff:.3e} > {_MATCH_TOL:.1e})"
            )
            raise ValueError(msg)

    if b_tensor is not None:
        resolved, symmetrize = _correlation_factor(b_tensor, n_ao)
        return (
            uhf.mo_coefficients_alpha,
            uhf.mo_coefficients_beta,
            f_a,
            f_b,
            resolved,
            symmetrize,
        )

    if integrals is None:
        msg = "either integrals or b_tensor must be provided"
        raise ValueError(msg)

    selected = integrals.b_tensor_mp2 if integrals.b_tensor_mp2 is not None else integrals.b_tensor
    return uhf.mo_coefficients_alpha, uhf.mo_coefficients_beta, f_a, f_b, selected, False


def _run_riump2_impl(
    uhf: UHFResult,
    integrals: RIIntegrals | None = None,
    *,
    b_tensor: np.ndarray | None = None,
    system: MolecularSystem | None = None,
    config: RIUMP2Config | None = None,
    point_charges: PointChargeField | None = None,
    profile: dict[str, object] | None = None,
) -> RIUMP2Result:
    cfg = RIUMP2Config() if config is None else config
    if not isinstance(cfg, RIUMP2Config):
        msg = f"config must be an RIUMP2Config instance, got {type(cfg).__name__}"
        raise ValueError(msg)
    if point_charges is not None and not isinstance(point_charges, PointChargeField):
        msg = (
            "point_charges must be a PointChargeField or None, "
            f"got {type(point_charges).__name__}"
        )
        raise ValueError(msg)
    if integrals is not None and point_charges is not None:
        if integrals.point_charges is None:
            msg = (
                "point_charges cannot be passed alongside unembedded integrals. "
                "Build integrals with point_charges or omit point_charges."
            )
            raise ValueError(msg)
        if integrals.point_charges != point_charges:
            msg = "point_charges does not match integrals.point_charges"
            raise ValueError(msg)

    c_a_all, c_b_all, f_a, f_b, resolved_b, symmetrize_chunks = _validate_uhf_and_resolve_b(
        uhf,
        integrals,
        b_tensor,
        allow_unconverged=cfg.allow_unconverged,
    )
    n_elec = uhf.n_alpha + uhf.n_beta

    resolved_pc = (
        integrals.point_charges
        if integrals is not None and integrals.point_charges is not None
        else point_charges
    )

    if system is not None:
        if not isinstance(system, MolecularSystem):
            msg = f"system must be a MolecularSystem instance, got {type(system).__name__}"
            raise ValueError(msg)
        if system.n_electrons != n_elec:
            msg = (
                f"system.n_electrons ({system.n_electrons}) does not match "
                f"uhf.n_alpha + uhf.n_beta ({n_elec})"
            )
            raise ValueError(msg)
        if system.spin != uhf.spin:
            msg = f"system.spin ({system.spin}) does not match uhf.spin ({uhf.spin})"
            raise ValueError(msg)
        expected_e_nuc = system.nuclear_repulsion_energy
        if resolved_pc is not None:
            expected_e_nuc = expected_e_nuc + nuclear_mm_repulsion_energy(
                system, resolved_pc
            )
        nuc_diff = abs(expected_e_nuc - uhf.nuclear_repulsion_energy)
        if nuc_diff > _MATCH_TOL:
            msg = (
                "system.nuclear_repulsion_energy does not match uhf.nuclear_repulsion_energy "
                f"(diff {nuc_diff:.3e} > {_MATCH_TOL:.1e})"
            )
            raise ValueError(msg)

    if integrals is not None:
        validate_scf_integrals_pair(
            uhf,
            integrals,
            system=system,
            point_charges=point_charges,
            check_embedding=point_charges is not None,
            check_aux_basis=False,
            context="uhf",
        )
    else:
        validate_scf_identity(
            uhf,
            system=system,
            point_charges=point_charges,
            check_embedding=point_charges is not None,
            context="uhf",
        )

    if cfg.frozen_core:
        if system is None:
            msg = "system must be provided when frozen_core=True"
            raise ValueError(msg)
        n_frozen = sum(_CHEMCORE_ORBITALS[z] for z in system.atomic_numbers)
    else:
        n_frozen = cfg.n_frozen

    if n_frozen < 0 or n_frozen > uhf.n_beta:
        msg = f"n_frozen ({n_frozen}) must lie in [0, uhf.n_beta ({uhf.n_beta})]"
        raise ValueError(msg)

    n_mo = uhf.n_mo
    n_alpha_active = uhf.n_alpha - n_frozen
    n_beta_active = uhf.n_beta - n_frozen
    n_virt_alpha = n_mo - uhf.n_alpha
    n_virt_beta = n_mo - uhf.n_beta

    c_occ_a_raw = np.ascontiguousarray(c_a_all[:, n_frozen : uhf.n_alpha], dtype=np.float64)
    c_vir_a_raw = np.ascontiguousarray(c_a_all[:, uhf.n_alpha : n_mo], dtype=np.float64)
    c_occ_b_raw = np.ascontiguousarray(c_b_all[:, n_frozen : uhf.n_beta], dtype=np.float64)
    c_vir_b_raw = np.ascontiguousarray(c_b_all[:, uhf.n_beta : n_mo], dtype=np.float64)

    c_occ_a, c_vir_a, eps_oa, eps_va = _semicanonicalize_spin_channel(
        c_occ_a_raw,
        c_vir_a_raw,
        f_a,
        "alpha",
    )
    c_occ_b, c_vir_b, eps_ob, eps_vb = _semicanonicalize_spin_channel(
        c_occ_b_raw,
        c_vir_b_raw,
        f_b,
        "beta",
    )

    need_alpha_b = (n_alpha_active >= 2 and n_virt_alpha >= 2) or (
        n_alpha_active >= 1 and n_virt_alpha >= 1 and n_beta_active >= 1 and n_virt_beta >= 1
    )
    need_beta_b = (n_beta_active >= 2 and n_virt_beta >= 2) or (
        n_alpha_active >= 1 and n_virt_alpha >= 1 and n_beta_active >= 1 and n_virt_beta >= 1
    )
    n_aux = int(resolved_b.shape[0])
    channels = []
    if need_alpha_b:
        channels.append((n_alpha_active, n_virt_alpha))
    if need_beta_b:
        channels.append((n_beta_active, n_virt_beta))
    if channels:
        _memory.admit_mp2(
            tuple(channels),
            n_aux,
            cfg.block_size,
            max_tile_bytes=max(
                _UMP2_TILE_CAP_BYTES, _UMP2_FP32_TILE_CAP_BYTES, _UMP2_OZAKI_TILE_CAP_BYTES
            ),
        )

    host = None
    fp32_working_set: int | None = None
    if cfg.backend == "ozaki":
        host = ensure_ozaki_available(workspace=cfg.ozaki_workspace_bytes)
    elif cfg.backend == "mlx_fp32":
        fp32_working_set = ensure_metal_fp32_available()

    e_aa = 0.0
    e_bb = 0.0
    e_os = 0.0
    gemm_infos: list[GemmInfo] = []
    planner_checked = False

    if cfg.backend != "mlx_fp32":
        t_b = time.perf_counter()
        if cfg.backend == "ozaki" and (need_alpha_b or need_beta_b):
            with bounded_qc_allocator():
                b_iap_a = (
                    _build_b_iap_ozaki(
                        resolved_b,
                        c_occ_a,
                        c_vir_a,
                        symmetrize_chunks=symmetrize_chunks,
                        workspace=cfg.ozaki_workspace_bytes,
                        target_prefix=cfg.ozaki_target_prefix,
                        min_dim=cfg.ozaki_min_dim,
                        min_ops=cfg.ozaki_min_ops,
                    )
                    if need_alpha_b
                    else None
                )
                b_iap_b = (
                    _build_b_iap_ozaki(
                        resolved_b,
                        c_occ_b,
                        c_vir_b,
                        symmetrize_chunks=symmetrize_chunks,
                        workspace=cfg.ozaki_workspace_bytes,
                        target_prefix=cfg.ozaki_target_prefix,
                        min_dim=cfg.ozaki_min_dim,
                        min_ops=cfg.ozaki_min_ops,
                    )
                    if need_beta_b
                    else None
                )
        else:
            b_iap_a = (
                _build_spin_b_iap(resolved_b, c_occ_a, c_vir_a, symmetrize_chunks=symmetrize_chunks)
                if need_alpha_b
                else None
            )
            b_iap_b = (
                _build_spin_b_iap(resolved_b, c_occ_b, c_vir_b, symmetrize_chunks=symmetrize_chunks)
                if need_beta_b
                else None
            )
        if profile is not None:
            profile["b_iap_transform_s"] = time.perf_counter() - t_b

        if cfg.backend == "auto":
            host, block = plan_auto_correlation(
                cfg, n_aux, ((b_iap_a, eps_oa, eps_va), (b_iap_b, eps_ob, eps_vb)),
                resident_bytes=resident_factor_bytes(integrals, resolved_b),
            )
            planner_checked = host is not None
            cfg = replace(cfg, backend="ozaki" if planner_checked else "cpu", block_size=block)

    if cfg.backend == "cpu":
        t_c = time.perf_counter()
        if b_iap_a is not None and n_alpha_active >= 2 and n_virt_alpha >= 2:
            blk_a, _ = _select_tile_sizes(
                n_alpha_active,
                n_virt_alpha,
                n_alpha_active,
                n_virt_alpha,
                cfg.block_size,
            )
            e_aa = _accumulate_same_spin_mp2(b_iap_a, eps_oa, eps_va, block_size=blk_a)

        if b_iap_b is not None and n_beta_active >= 2 and n_virt_beta >= 2:
            blk_b, _ = _select_tile_sizes(
                n_beta_active,
                n_virt_beta,
                n_beta_active,
                n_virt_beta,
                cfg.block_size,
            )
            e_bb = _accumulate_same_spin_mp2(b_iap_b, eps_ob, eps_vb, block_size=blk_b)

        if (
            b_iap_a is not None
            and b_iap_b is not None
            and n_alpha_active >= 1
            and n_beta_active >= 1
            and n_virt_alpha >= 1
            and n_virt_beta >= 1
        ):
            blk_a, blk_b = _select_tile_sizes(
                n_alpha_active,
                n_virt_alpha,
                n_beta_active,
                n_virt_beta,
                cfg.block_size,
            )
            e_os = _accumulate_opposite_spin_mp2(
                b_iap_a,
                b_iap_b,
                eps_oa,
                eps_va,
                eps_ob,
                eps_vb,
                block_a=blk_a,
                block_b=blk_b,
            )
        if profile is not None:
            profile["prepack_s"] = 0.0
            profile["contract_reduce_s"] = time.perf_counter() - t_c
    elif cfg.backend == "ozaki":
        assert host is not None
        do_aa = b_iap_a is not None and n_alpha_active >= 2 and n_virt_alpha >= 2
        do_bb = b_iap_b is not None and n_beta_active >= 2 and n_virt_beta >= 2
        do_os = (
            b_iap_a is not None
            and b_iap_b is not None
            and n_alpha_active >= 1
            and n_beta_active >= 1
            and n_virt_alpha >= 1
            and n_virt_beta >= 1
        )

        blk_aa = (
            _select_backend_tile_sizes(
                n_alpha_active,
                n_virt_alpha,
                n_alpha_active,
                n_virt_alpha,
                n_aux,
                block_override=cfg.block_size,
                backend="ozaki",
                workspace=cfg.ozaki_workspace_bytes,
                target_prefix=cfg.ozaki_target_prefix,
                recommended_bytes=host.recommended_bytes,
                same_spin=True,
            )[0]
            if do_aa
            else 1
        )
        blk_bb = (
            _select_backend_tile_sizes(
                n_beta_active,
                n_virt_beta,
                n_beta_active,
                n_virt_beta,
                n_aux,
                block_override=cfg.block_size,
                backend="ozaki",
                workspace=cfg.ozaki_workspace_bytes,
                target_prefix=cfg.ozaki_target_prefix,
                recommended_bytes=host.recommended_bytes,
                same_spin=True,
            )[0]
            if do_bb
            else 1
        )
        blk_os_a, blk_os_b = (
            _select_backend_tile_sizes(
                n_alpha_active,
                n_virt_alpha,
                n_beta_active,
                n_virt_beta,
                n_aux,
                block_override=cfg.block_size,
                backend="ozaki",
                workspace=cfg.ozaki_workspace_bytes,
                target_prefix=cfg.ozaki_target_prefix,
                recommended_bytes=host.recommended_bytes,
                same_spin=False,
            )
            if do_os
            else (1, 1)
        )

        safe_a = safe_b = safe_os = True
        if not planner_checked:
            safe_a = True if b_iap_a is None else ozaki_correlation_channel_safe(
                b_iap_a,
                eps_oa,
                eps_va,
                target_prefix=cfg.ozaki_target_prefix,
                allow_zero=True,
            )
            safe_b = True if b_iap_b is None else ozaki_correlation_channel_safe(
                b_iap_b,
                eps_ob,
                eps_vb,
                target_prefix=cfg.ozaki_target_prefix,
                allow_zero=True,
            )
            safe_os = (
                ozaki_opposite_spin_safe(
                    b_iap_a,
                    b_iap_b,
                    target_prefix=cfg.ozaki_target_prefix,
                )
                if (do_os and safe_a and safe_b and b_iap_a is not None and b_iap_b is not None)
                else False
            )
        use_oz_aa = do_aa and safe_a
        use_oz_bb = do_bb and safe_b
        use_oz_os = do_os and safe_a and safe_b and safe_os

        # Run any CPU fallback channels before in-place pre-rounding mutates b_iap.
        if do_aa and not use_oz_aa:
            assert b_iap_a is not None
            blk_a_cpu, _ = _select_tile_sizes(
                n_alpha_active,
                n_virt_alpha,
                n_alpha_active,
                n_virt_alpha,
                cfg.block_size,
            )
            e_aa = _accumulate_same_spin_mp2(b_iap_a, eps_oa, eps_va, block_size=blk_a_cpu)
            gemm_infos.append(
                GemmInfo("blas", "dynamic range exceeds ozaki headroom", blas=blas_provider())
            )
        if do_bb and not use_oz_bb:
            assert b_iap_b is not None
            blk_b_cpu, _ = _select_tile_sizes(
                n_beta_active,
                n_virt_beta,
                n_beta_active,
                n_virt_beta,
                cfg.block_size,
            )
            e_bb = _accumulate_same_spin_mp2(b_iap_b, eps_ob, eps_vb, block_size=blk_b_cpu)
            gemm_infos.append(
                GemmInfo("blas", "dynamic range exceeds ozaki headroom", blas=blas_provider())
            )
        if do_os and not use_oz_os:
            assert b_iap_a is not None and b_iap_b is not None
            blk_a_cpu, blk_b_cpu = _select_tile_sizes(
                n_alpha_active,
                n_virt_alpha,
                n_beta_active,
                n_virt_beta,
                cfg.block_size,
            )
            e_os = _accumulate_opposite_spin_mp2(
                b_iap_a,
                b_iap_b,
                eps_oa,
                eps_va,
                eps_ob,
                eps_vb,
                block_a=blk_a_cpu,
                block_b=blk_b_cpu,
            )
            gemm_infos.append(
                GemmInfo("blas", "dynamic range exceeds ozaki headroom", blas=blas_provider())
            )

        elig_aa = use_oz_aa and _has_ozaki_eligible_same_spin_block(
            n_alpha_active,
            n_virt_alpha,
            n_aux,
            blk_aa,
            min_dim=cfg.ozaki_min_dim,
            min_ops=cfg.ozaki_min_ops,
        )
        elig_bb = use_oz_bb and _has_ozaki_eligible_same_spin_block(
            n_beta_active,
            n_virt_beta,
            n_aux,
            blk_bb,
            min_dim=cfg.ozaki_min_dim,
            min_ops=cfg.ozaki_min_ops,
        )
        elig_os = use_oz_os and _has_ozaki_eligible_os_block(
            n_alpha_active,
            n_virt_alpha,
            n_beta_active,
            n_virt_beta,
            n_aux,
            blk_os_a,
            blk_os_b,
            min_dim=cfg.ozaki_min_dim,
            min_ops=cfg.ozaki_min_ops,
        )
        prepack_s = 0.0
        if elig_aa or elig_bb or elig_os:
            t_r = time.perf_counter()
            max_width = max_width_for_ozaki(n_aux, target_prefix=cfg.ozaki_target_prefix)
            if b_iap_a is not None and (elig_aa or elig_os):
                _preround_b_iap_inplace(b_iap_a, max_width=max_width)
            if b_iap_b is not None and (elig_bb or elig_os):
                _preround_b_iap_inplace(b_iap_b, max_width=max_width)
            prepack_s = time.perf_counter() - t_r
        if profile is not None:
            profile["prepack_s"] = prepack_s

        t_c = time.perf_counter()
        if use_oz_aa or use_oz_bb or use_oz_os:
            with bounded_qc_allocator():
                if use_oz_aa:
                    assert b_iap_a is not None
                    _, e_ss_a, infos_aa = run_rimp2_ozaki_metal(
                        b_iap_a,
                        eps_oa,
                        eps_va,
                        block_size=blk_aa,
                        target_prefix=cfg.ozaki_target_prefix,
                        workspace=cfg.ozaki_workspace_bytes,
                        min_dim=cfg.ozaki_min_dim,
                        min_ops=cfg.ozaki_min_ops,
                        host=host,
                    )
                    e_aa = 0.5 * e_ss_a
                    gemm_infos.extend(infos_aa)
                if use_oz_bb:
                    assert b_iap_b is not None
                    _, e_ss_b, infos_bb = run_rimp2_ozaki_metal(
                        b_iap_b,
                        eps_ob,
                        eps_vb,
                        block_size=blk_bb,
                        target_prefix=cfg.ozaki_target_prefix,
                        workspace=cfg.ozaki_workspace_bytes,
                        min_dim=cfg.ozaki_min_dim,
                        min_ops=cfg.ozaki_min_ops,
                        host=host,
                    )
                    e_bb = 0.5 * e_ss_b
                    gemm_infos.extend(infos_bb)
                if use_oz_os:
                    assert b_iap_a is not None and b_iap_b is not None
                    e_os, infos_os = run_riump2_os_ozaki_metal(
                        b_iap_a,
                        b_iap_b,
                        eps_oa,
                        eps_va,
                        eps_ob,
                        eps_vb,
                        block_a=blk_os_a,
                        block_b=blk_os_b,
                        target_prefix=cfg.ozaki_target_prefix,
                        workspace=cfg.ozaki_workspace_bytes,
                        min_dim=cfg.ozaki_min_dim,
                        min_ops=cfg.ozaki_min_ops,
                        host=host,
                    )
                    gemm_infos.extend(infos_os)
        if profile is not None:
            profile["contract_reduce_s"] = time.perf_counter() - t_c
    else:
        n_spin_tensors = int(need_alpha_b) + int(need_beta_b)
        resident_total_cap = (
            min(512 << 20, fp32_working_set // 4)
            if fp32_working_set is not None and fp32_working_set > 0
            else (512 << 20)
        )
        per_spin_cap = resident_total_cap // max(1, n_spin_tensors)
        with bounded_qc_allocator():
            b_iap_a = None
            b_iap_b = None
            try:
                t_b = time.perf_counter()
                b_iap_a = (
                    _build_spin_b_iap_metal(
                        resolved_b,
                        c_occ_a,
                        c_vir_a,
                        symmetrize_chunks=symmetrize_chunks,
                        return_gpu=True,
                        resident_cap_bytes=per_spin_cap,
                    )
                    if need_alpha_b
                    else None
                )
                b_iap_b = (
                    _build_spin_b_iap_metal(
                        resolved_b,
                        c_occ_b,
                        c_vir_b,
                        symmetrize_chunks=symmetrize_chunks,
                        return_gpu=True,
                        resident_cap_bytes=per_spin_cap,
                    )
                    if need_beta_b
                    else None
                )
                if profile is not None:
                    profile["b_iap_transform_s"] = time.perf_counter() - t_b
                    profile["prepack_s"] = 0.0
                t_c = time.perf_counter()

                if b_iap_a is not None and n_alpha_active >= 2 and n_virt_alpha >= 2:
                    blk_aa, _ = _select_backend_tile_sizes(
                        n_alpha_active,
                        n_virt_alpha,
                        n_alpha_active,
                        n_virt_alpha,
                        n_aux,
                        block_override=cfg.block_size,
                        backend="mlx_fp32",
                        workspace=cfg.ozaki_workspace_bytes,
                        target_prefix=cfg.ozaki_target_prefix,
                        recommended_bytes=None,
                        same_spin=True,
                    )
                    _, e_ss_a, infos_aa = run_rimp2_mlx_fp32(
                        b_iap_a,
                        eps_oa,
                        eps_va,
                        block_size=blk_aa,
                        working_set_bytes=fp32_working_set,
                    )
                    e_aa = 0.5 * e_ss_a
                    gemm_infos.extend(infos_aa)

                if b_iap_b is not None and n_beta_active >= 2 and n_virt_beta >= 2:
                    blk_bb, _ = _select_backend_tile_sizes(
                        n_beta_active,
                        n_virt_beta,
                        n_beta_active,
                        n_virt_beta,
                        n_aux,
                        block_override=cfg.block_size,
                        backend="mlx_fp32",
                        workspace=cfg.ozaki_workspace_bytes,
                        target_prefix=cfg.ozaki_target_prefix,
                        recommended_bytes=None,
                        same_spin=True,
                    )
                    _, e_ss_b, infos_bb = run_rimp2_mlx_fp32(
                        b_iap_b,
                        eps_ob,
                        eps_vb,
                        block_size=blk_bb,
                        working_set_bytes=fp32_working_set,
                    )
                    e_bb = 0.5 * e_ss_b
                    gemm_infos.extend(infos_bb)

                if (
                    b_iap_a is not None
                    and b_iap_b is not None
                    and n_alpha_active >= 1
                    and n_beta_active >= 1
                    and n_virt_alpha >= 1
                    and n_virt_beta >= 1
                ):
                    blk_os_a, blk_os_b = _select_backend_tile_sizes(
                        n_alpha_active,
                        n_virt_alpha,
                        n_beta_active,
                        n_virt_beta,
                        n_aux,
                        block_override=cfg.block_size,
                        backend="mlx_fp32",
                        workspace=cfg.ozaki_workspace_bytes,
                        target_prefix=cfg.ozaki_target_prefix,
                        recommended_bytes=None,
                        same_spin=False,
                    )
                    e_os, infos_os = run_riump2_os_mlx_fp32(
                        b_iap_a,
                        b_iap_b,
                        eps_oa,
                        eps_va,
                        eps_ob,
                        eps_vb,
                        block_a=blk_os_a,
                        block_b=blk_os_b,
                        working_set_bytes=fp32_working_set,
                    )
                    gemm_infos.extend(infos_os)
                if profile is not None:
                    profile["contract_reduce_s"] = time.perf_counter() - t_c
            finally:
                b_iap_a = None
                b_iap_b = None

    e_ss = e_aa + e_bb
    e_corr = e_ss + e_os
    return RIUMP2Result(
        alpha_alpha_energy=e_aa,
        beta_beta_energy=e_bb,
        same_spin_energy=e_ss,
        opposite_spin_energy=e_os,
        correlation_energy=e_corr,
        total_energy=uhf.total_energy + e_corr,
        n_frozen=n_frozen,
        n_alpha_active=n_alpha_active,
        n_beta_active=n_beta_active,
        n_virt_alpha=n_virt_alpha,
        n_virt_beta=n_virt_beta,
        backend_used=cfg.backend,
        gemm_info=tuple(gemm_infos),
    )


def run_riump2(
    uhf: UHFResult,
    integrals: RIIntegrals | None = None,
    *,
    b_tensor: np.ndarray | None = None,
    system: MolecularSystem | None = None,
    config: RIUMP2Config | None = None,
    point_charges: PointChargeField | None = None,
) -> RIUMP2Result:
    """Compute the open-shell RI-UMP2 correlation energy on CPU or Metal GPU.

    Supports exact CPU float64, Apple10 Ozaki-II FP64, and Metal FP32 backends
    via ``RIUMP2Config.backend``. Transforms the three-center factor into
    separate alpha and beta active ``(n_occ_act, n_virt, n_aux)`` blocks
    (semicanonicalizing non-diagonal active Fock blocks when needed) and
    contracts occupied tile pairs without allocating any four-index
    ``(ia|jb)`` tensor.

    Args:
        uhf: Converged `UHFResult` (or unconverged if
            ``config.allow_unconverged=True``).
        integrals: Optional `RIIntegrals` supplying ``b_tensor_mp2`` (preferred)
            or ``b_tensor``.
        b_tensor: Optional explicit three-center factor ``(n_aux, n_ao, n_ao)``
            overriding ``integrals``.
        system: Optional `MolecularSystem` required when
            ``config.frozen_core=True`` and validated against electron count
            and spin when provided.
        config: Optional `RIUMP2Config`. Uses default all-electron settings
            when omitted.
        point_charges: Optional classical `PointChargeField` used to validate
            nuclear-MM repulsion energy when ``system`` is provided without
            embedded ``integrals``. Must match ``integrals.point_charges`` if
            both are supplied.

    Returns:
        Frozen `RIUMP2Result` with spin-resolved ``E_aa``, ``E_bb``, ``E_ss``,
        ``E_os``, total correlation, and total UMP2 energies.

    Raises:
        ValueError: If UHF is unconverged (unless allowed), frozen-core count
            exceeds ``n_beta``, integral, system, or point-charge metadata
            mismatch, or active virtual-occupied energy denominators are
            non-positive.
        RuntimeError: If ``config.backend="ozaki"`` or
            ``config.backend="mlx_fp32"`` is requested on an unsupported host.
    """
    return _run_riump2_impl(
        uhf,
        integrals,
        b_tensor=b_tensor,
        system=system,
        config=config,
        point_charges=point_charges,
        profile=None,
    )


def run_ri_ump2(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    aux_basis_mp2: str | BasisSet | None = None,
    uhf_config: UHFConfig | None = None,
    ump2_config: RIUMP2Config | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
) -> RIUMP2Result:
    """Build RI integrals and run open-shell RI-UMP2 with optional MM embedding.

    Args:
        system: Target `MolecularSystem` in Bohr with any valid ``spin >= 0``.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            the bundled ``jkfit`` pairing for ``basis`` when omitted.
        aux_basis_mp2: Optional MP2 auxiliary basis name or `BasisSet`. Reuses
            ``aux_basis`` when omitted or identical.
        uhf_config: Optional `UHFConfig` for the underlying RI-UHF step.
        ump2_config: Optional `RIUMP2Config` for the RI-UMP2 correlation step.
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
            Defaults to ``"auto"``. Follows `build_ri_integrals`: when
            ``eri_precision="fp32"`` and ``eri_backend="metal"``, three-center
            Metal ERIs require ``mx.default_device() == mx.gpu`` and fall back
            to float64 CPU otherwise, whereas point-charge embedding streams
            directly on ``mx.gpu`` and raises `RuntimeError` if Metal is
            unavailable.

    Returns:
        Frozen `RIUMP2Result` with spin-resolved correlation and total energies.

    Raises:
        ValueError: If any input is invalid, UHF fails to converge (unless
            ``ump2_config.allow_unconverged=True``), or active orbital
            denominators are non-positive.
        RuntimeError: If a GPU backend is requested on an unsupported host.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    integrals = build_ri_integrals(
        system,
        basis,
        aux_basis=aux_basis,
        aux_basis_mp2=aux_basis_mp2,
        spherical=spherical,
        lindep=lindep,
        pair_screen_tol=pair_screen_tol,
        schwarz_tol=schwarz_tol,
        eri_precision=eri_precision,
        eri_backend=eri_backend,
        point_charges=point_charges,
    )
    uhf = run_uhf(integrals, spin=system.spin, config=uhf_config)
    return run_riump2(uhf, integrals, system=system, config=ump2_config)
