"""Closed-shell RI-MP2 correlation energy solver in float64."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import numpy as np

from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc._backend import (
    QCGemmBackend,
    bounded_qc_allocator,
    ensure_ozaki_available,
    max_width_for_ozaki,
    qc_gemm,
    round_rows_for_ozaki,
)
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _as_real_f64_contiguous,
    _check_chunked_finite_and_symmetric,
)
from mlx_atomistic.qc.molecule import _CHEMCORE_ORBITALS, MolecularSystem
from mlx_atomistic.qc.rhf import RHFResult

_MP2_HOST_TILE_CAP_BYTES = 128 << 20
_MP2_HALF_TRANSFORM_CAP_BYTES = 64 << 20


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    if value < 0:
        msg = f"{name} must be nonnegative, got {value}"
        raise ValueError(msg)
    return value


@dataclass(frozen=True)
class RIMP2Config:
    """Configuration for closed-shell RI-MP2 correlation calculations.

    Attributes:
        n_frozen: Explicit number of lowest occupied orbitals to freeze.
        frozen_core: If ``True``, freeze core orbitals using ``system`` atomic
            numbers matching PySCF ``chemcore``. Cannot be combined with
            ``n_frozen > 0``.
        block_size: Optional occupied-orbital tile size. Automatically selected
            when ``None`` to keep tile buffers within workspace budgets.
        backend: GEMM backend for ``(ia|jb)`` tile contractions, ``"cpu"`` or
            ``"ozaki"``.
        ozaki_workspace_bytes: Metal workspace cap in bytes for Ozaki-II GEMMs.
        ozaki_target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        ozaki_min_dim: Minimum matrix dimension for Ozaki-II dispatch.
        ozaki_min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II dispatch.
    """

    n_frozen: int = 0
    frozen_core: bool = False
    block_size: int | None = None
    backend: QCGemmBackend = "cpu"
    ozaki_workspace_bytes: int = MAX_WORKSPACE
    ozaki_target_prefix: Literal[16, 18] = 18
    ozaki_min_dim: int = 256
    ozaki_min_ops: int = 2**31

    def __post_init__(self) -> None:
        n_frozen = _require_nonneg_int(self.n_frozen, "n_frozen")
        if not isinstance(self.frozen_core, bool):
            msg = f"frozen_core must be a bool, got {self.frozen_core!r}"
            raise ValueError(msg)
        if self.frozen_core and n_frozen > 0:
            msg = "frozen_core=True cannot be combined with n_frozen > 0"
            raise ValueError(msg)
        block_size: int | None = None
        if self.block_size is not None:
            if isinstance(self.block_size, bool) or not isinstance(self.block_size, int):
                msg = f"block_size must be a positive integer or None, got {self.block_size!r}"
                raise ValueError(msg)
            if self.block_size < 1:
                msg = f"block_size must be at least 1, got {self.block_size}"
                raise ValueError(msg)
            block_size = self.block_size
        if self.backend not in ("cpu", "ozaki"):
            msg = f"backend must be 'cpu' or 'ozaki', got {self.backend!r}"
            raise ValueError(msg)
        if self.ozaki_target_prefix not in (16, 18):
            msg = f"ozaki_target_prefix must be 16 or 18, got {self.ozaki_target_prefix!r}"
            raise ValueError(msg)
        workspace = _require_nonneg_int(self.ozaki_workspace_bytes, "ozaki_workspace_bytes")
        min_dim = _require_nonneg_int(self.ozaki_min_dim, "ozaki_min_dim")
        min_ops = _require_nonneg_int(self.ozaki_min_ops, "ozaki_min_ops")

        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "ozaki_workspace_bytes", workspace)
        object.__setattr__(self, "ozaki_min_dim", min_dim)
        object.__setattr__(self, "ozaki_min_ops", min_ops)


@dataclass(frozen=True)
class RIMP2Result:
    """Result container for a closed-shell RI-MP2 correlation calculation.

    Attributes:
        correlation_energy: Total MP2 correlation energy ``E_OS + E_SS`` in Hartree.
        total_energy: ``E_RHF + E_corr`` in Hartree.
        same_spin_energy: Same-spin correlation component in Hartree.
        opposite_spin_energy: Opposite-spin correlation component in Hartree.
        n_frozen: Number of frozen core occupied orbitals.
        n_occ_active: Number of correlated occupied orbitals.
        n_virt: Number of virtual orbitals.
        backend_used: Requested GEMM backend (``"cpu"`` or ``"ozaki"``).
        gemm_info: Recorded GEMM routing metadata from tile contractions.
    """

    correlation_energy: float
    total_energy: float
    same_spin_energy: float
    opposite_spin_energy: float
    n_frozen: int
    n_occ_active: int
    n_virt: int
    backend_used: QCGemmBackend
    gemm_info: tuple[GemmInfo, ...]


def _select_mp2_block_size(
    n_occ_active: int,
    n_virt: int,
    n_aux: int,
    *,
    backend: QCGemmBackend,
    workspace: int,
    target_prefix: Literal[16, 18],
    recommended_bytes: int | None,
) -> int:
    max_m_host = int(np.sqrt(_MP2_HOST_TILE_CAP_BYTES // 8))
    upper = max(1, min(n_occ_active, max_m_host // max(1, n_virt)))
    if backend != "ozaki":
        return upper

    eff_budget = min(workspace, MAX_WORKSPACE)
    if recommended_bytes is not None:
        eff_budget = min(eff_budget, recommended_bytes // 10)

    def fits(block: int) -> bool:
        m = block * n_virt
        inp = input_usage(m, m, n_aux, False, shared=False).peak_bytes
        tile = tile_usage(m, m, n_aux, (target_prefix,)).peak_bytes
        return inp + tile <= eff_budget

    best = 1
    for candidate in range(2, upper + 1):
        if fits(candidate):
            best = candidate
        else:
            break
    return best


def _build_b_iap(
    b_tensor: np.ndarray,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
) -> np.ndarray:
    n_aux, n_ao, _ = b_tensor.shape
    n_occ_active = c_occ.shape[1]
    n_virt = c_vir.shape[1]
    b_iap = np.empty((n_occ_active, n_virt, n_aux), dtype=np.float64, order="C")
    bytes_per_p = max(1, 8 * n_ao * n_occ_active)
    p_blk = max(1, min(n_aux, _MP2_HALF_TRANSFORM_CAP_BYTES // bytes_per_p))
    for p0 in range(0, n_aux, p_blk):
        p1 = min(n_aux, p0 + p_blk)
        bp = p1 - p0
        tmp_pui = (b_tensor[p0:p1].reshape(bp * n_ao, n_ao) @ c_occ).reshape(
            bp, n_ao, n_occ_active
        )
        tmp_piu = np.ascontiguousarray(tmp_pui.transpose(0, 2, 1)).reshape(
            bp * n_occ_active, n_ao
        )
        b_pia = (tmp_piu @ c_vir).reshape(bp, n_occ_active, n_virt)
        b_iap[:, :, p0:p1] = b_pia.transpose(1, 2, 0)
    return b_iap


def _preround_b_iap_inplace(
    b_iap: np.ndarray,
    *,
    max_width: int,
    row_chunk: int = 2048,
) -> None:
    flat = b_iap.reshape(-1, b_iap.shape[2])
    n_rows = flat.shape[0]
    for r0 in range(0, n_rows, row_chunk):
        r1 = min(n_rows, r0 + row_chunk)
        flat[r0:r1] = round_rows_for_ozaki(flat[r0:r1], max_width=max_width)


def _has_ozaki_eligible_block(
    n_occ_active: int,
    n_virt: int,
    n_aux: int,
    block_size: int,
    *,
    min_dim: int,
    min_ops: int,
) -> bool:
    for i0 in range(0, n_occ_active, block_size):
        bi = min(n_occ_active, i0 + block_size) - i0
        m = bi * n_virt
        for j0 in range(i0, n_occ_active, block_size):
            bj = min(n_occ_active, j0 + block_size) - j0
            n = bj * n_virt
            if min(m, n, n_aux) >= min_dim and 2 * m * n * n_aux >= min_ops:
                return True
    return False


def _resolve_b_tensor(
    integrals: RIIntegrals | None,
    b_tensor: np.ndarray | None,
    n_ao: int,
) -> np.ndarray:
    if b_tensor is not None:
        resolved = _as_real_f64_contiguous(b_tensor, "b_tensor")
        if resolved.ndim != 3 or resolved.shape[0] < 1 or resolved.shape[1:] != (n_ao, n_ao):
            msg = (
                f"b_tensor must have shape (n_aux, {n_ao}, {n_ao}) with n_aux >= 1, "
                f"got {resolved.shape}"
            )
            raise ValueError(msg)
        _check_chunked_finite_and_symmetric(resolved, "b_tensor")
        return resolved
    if integrals is None:
        msg = "either integrals or b_tensor must be provided"
        raise ValueError(msg)
    if integrals.n_ao != n_ao:
        msg = f"integrals.n_ao ({integrals.n_ao}) does not match rhf AO count ({n_ao})"
        raise ValueError(msg)
    return integrals.b_tensor_mp2 if integrals.b_tensor_mp2 is not None else integrals.b_tensor


def run_rimp2(
    rhf: RHFResult,
    integrals: RIIntegrals | None = None,
    *,
    b_tensor: np.ndarray | None = None,
    system: MolecularSystem | None = None,
    config: RIMP2Config | None = None,
) -> RIMP2Result:
    """Compute the closed-shell RI-MP2 correlation energy in float64.

    Transforms the three-center factor into C-contiguous ``(n_occ_act, n_virt,
    n_aux)`` order and contracts upper-triangular occupied blocks without
    materializing the full four-index ``(ia|jb)`` tensor.

    Args:
        rhf: Converged canonical `RHFResult`.
        integrals: Optional `RIIntegrals` supplying ``b_tensor_mp2`` (preferred)
            or ``b_tensor``.
        b_tensor: Optional explicit three-center factor ``(n_aux, n_ao, n_ao)``
            that overrides ``integrals``.
        system: Optional `MolecularSystem` required when
            ``config.frozen_core=True``.
        config: Optional `RIMP2Config`. Uses default CPU settings when omitted.

    Returns:
        `RIMP2Result` containing opposite-spin, same-spin, total correlation,
        and total MP2 energies together with GEMM routing metadata.

    Raises:
        ValueError: If frozen-core settings, integral shapes, orbital counts, or
            HOMO-LUMO energy denominators are invalid.
        RuntimeError: If ``backend="ozaki"`` is requested on an unsupported host.
    """

    cfg = RIMP2Config() if config is None else config
    host = (
        ensure_ozaki_available(workspace=cfg.ozaki_workspace_bytes)
        if cfg.backend == "ozaki"
        else None
    )

    n_ao = int(rhf.mo_coefficients.shape[0])
    n_mo = int(rhf.n_mo)
    n_occ = int(rhf.n_occ)
    if n_ao < 1 or n_mo < 1 or n_occ < 0 or n_occ > n_mo:
        msg = f"invalid orbital counts: n_ao={n_ao}, n_mo={n_mo}, n_occ={n_occ}"
        raise ValueError(msg)
    if rhf.mo_coefficients.shape != (n_ao, n_mo) or rhf.orbital_energies.shape != (n_mo,):
        msg = "rhf orbital arrays have inconsistent shapes"
        raise ValueError(msg)
    mo_raw = np.asarray(rhf.mo_coefficients)
    eps_raw = np.asarray(rhf.orbital_energies)
    if np.iscomplexobj(mo_raw) or mo_raw.dtype == np.bool_:
        msg = "rhf.mo_coefficients must be a real numeric array"
        raise ValueError(msg)
    if np.iscomplexobj(eps_raw) or eps_raw.dtype == np.bool_:
        msg = "rhf.orbital_energies must be a real numeric array"
        raise ValueError(msg)
    if not (np.all(np.isfinite(mo_raw)) and np.all(np.isfinite(eps_raw))):
        msg = "rhf orbital arrays must contain only finite values"
        raise ValueError(msg)

    if cfg.frozen_core:
        if system is None:
            msg = "system must be provided when frozen_core=True"
            raise ValueError(msg)
        if system.n_electrons != 2 * n_occ:
            msg = (
                f"system.n_electrons ({system.n_electrons}) does not match "
                f"2 * rhf.n_occ ({2 * n_occ})"
            )
            raise ValueError(msg)
        n_frozen = sum(_CHEMCORE_ORBITALS[z] for z in system.atomic_numbers)
    else:
        n_frozen = cfg.n_frozen

    if n_frozen < 0 or n_frozen > n_occ:
        msg = f"n_frozen ({n_frozen}) must lie in [0, rhf.n_occ ({n_occ})]"
        raise ValueError(msg)

    resolved_b = _resolve_b_tensor(integrals, b_tensor, n_ao)
    n_aux = int(resolved_b.shape[0])
    n_occ_active = n_occ - n_frozen
    n_virt = n_mo - n_occ

    if n_occ_active == 0 or n_virt == 0:
        return RIMP2Result(
            correlation_energy=0.0,
            total_energy=float(rhf.total_energy),
            same_spin_energy=0.0,
            opposite_spin_energy=0.0,
            n_frozen=n_frozen,
            n_occ_active=n_occ_active,
            n_virt=n_virt,
            backend_used=cfg.backend,
            gemm_info=(),
        )

    eps_occ = np.asarray(rhf.orbital_energies[n_frozen:n_occ], dtype=np.float64)
    eps_vir = np.asarray(rhf.orbital_energies[n_occ:n_mo], dtype=np.float64)
    if not (np.all(np.isfinite(eps_occ)) and np.all(np.isfinite(eps_vir))):
        msg = "orbital_energies must contain only finite values"
        raise ValueError(msg)
    if float(np.max(eps_occ)) >= float(np.min(eps_vir)):
        msg = "RI-MP2 requires strictly positive virtual-occupied energy denominators"
        raise ValueError(msg)

    c_occ = np.ascontiguousarray(rhf.mo_coefficients[:, n_frozen:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(rhf.mo_coefficients[:, n_occ:n_mo], dtype=np.float64)
    b_iap = _build_b_iap(resolved_b, c_occ, c_vir)

    if cfg.block_size is None:
        block_size = _select_mp2_block_size(
            n_occ_active,
            n_virt,
            n_aux,
            backend=cfg.backend,
            workspace=cfg.ozaki_workspace_bytes,
            target_prefix=cfg.ozaki_target_prefix,
            recommended_bytes=None if host is None else host.recommended_bytes,
        )
    else:
        block_size = min(cfg.block_size, n_occ_active)

    pre_rounded = False
    if cfg.backend == "ozaki" and _has_ozaki_eligible_block(
        n_occ_active,
        n_virt,
        n_aux,
        block_size,
        min_dim=cfg.ozaki_min_dim,
        min_ops=cfg.ozaki_min_ops,
    ):
        max_width = max_width_for_ozaki(n_aux, target_prefix=cfg.ozaki_target_prefix)
        _preround_b_iap_inplace(b_iap, max_width=max_width)
        pre_rounded = True

    e_os = 0.0
    e_ss = 0.0
    gemm_infos: list[GemmInfo] = []
    eps_vv = eps_vir[:, None] + eps_vir[None, :]

    allocator_ctx = bounded_qc_allocator() if cfg.backend == "ozaki" else nullcontext()
    with allocator_ctx:
        for i0 in range(0, n_occ_active, block_size):
            i1 = min(n_occ_active, i0 + block_size)
            bi = i1 - i0
            b_i = b_iap[i0:i1].reshape(bi * n_virt, n_aux)
            for j0 in range(i0, n_occ_active, block_size):
                j1 = min(n_occ_active, j0 + block_size)
                bj = j1 - j0
                b_j = b_i if i0 == j0 else b_iap[j0:j1].reshape(bj * n_virt, n_aux)
                i_flat, info = qc_gemm(
                    b_i,
                    b_j,
                    op_a="N",
                    op_b="T",
                    backend=cfg.backend,
                    workspace=cfg.ozaki_workspace_bytes,
                    target_prefix=cfg.ozaki_target_prefix,
                    min_dim=cfg.ozaki_min_dim,
                    min_ops=cfg.ozaki_min_ops,
                    pre_rounded=pre_rounded,
                )
                gemm_infos.append(info)
                i_block = i_flat.reshape(bi, n_virt, bj, n_virt)
                for li in range(bi):
                    gi = i0 + li
                    lj_start = li if i0 == j0 else 0
                    ei = float(eps_occ[gi])
                    for lj in range(lj_start, bj):
                        gj = j0 + lj
                        iajb = i_block[li, :, lj, :]
                        denom = (ei + float(eps_occ[gj])) - eps_vv
                        t_os = iajb / denom
                        weight = 1.0 if gi == gj else 2.0
                        e_os += weight * float(np.sum(iajb * t_os))
                        if gi < gj:
                            e_ss += weight * float(np.sum((iajb - iajb.T) * t_os))

    e_corr = e_os + e_ss
    return RIMP2Result(
        correlation_energy=e_corr,
        total_energy=float(rhf.total_energy) + e_corr,
        same_spin_energy=e_ss,
        opposite_spin_energy=e_os,
        n_frozen=n_frozen,
        n_occ_active=n_occ_active,
        n_virt=n_virt,
        backend_used=cfg.backend,
        gemm_info=tuple(gemm_infos),
    )
