"""Closed-shell RI-MP2 correlation energy solver in float64 and Metal FP32."""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, SLAB_K, blas_provider
from mlx_atomistic._ozaki.workspace import input_usage, tile_usage
from mlx_atomistic.qc import _memory
from mlx_atomistic.qc._backend import (
    bounded_qc_allocator,
    ensure_metal_fp32_available,
    ensure_ozaki_available,
    max_width_for_ozaki,
    ozaki_effective_budget,
    qc_gemm,
    round_rows_for_ozaki,
)
from mlx_atomistic.qc._dispatch import (
    ozaki_correlation_channel_safe,
    plan_auto_correlation,
    resident_factor_bytes,
)
from mlx_atomistic.qc._mp2_metal import (
    _build_b_iap_ozaki,
    _cpu_accumulate_block,
    run_rimp2_mlx_fp32,
    run_rimp2_ozaki_metal,
)
from mlx_atomistic.qc._ump2_metal import _build_spin_b_iap_metal
from mlx_atomistic.qc._validation import (
    validate_scf_identity,
    validate_scf_integrals_pair,
)
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _correlation_factor,
    build_ri_integrals,
)
from mlx_atomistic.qc.molecule import _CHEMCORE_ORBITALS, MolecularSystem
from mlx_atomistic.qc.rhf import RHFConfig, RHFResult, run_rhf

RIMP2Backend = Literal["cpu", "ozaki", "mlx_fp32"]

_MP2_CPU_TILE_CAP_BYTES = 64 << 20
_MP2_OZAKI_TILE_CAP_BYTES = 128 << 20
_MP2_FP32_TILE_CAP_BYTES = 64 << 20
_MP2_HALF_TRANSFORM_CAP_BYTES = 64 << 20


def _require_nonneg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a nonnegative integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 0:
        msg = f"{name} must be nonnegative, got {out}"
        raise ValueError(msg)
    return out


@dataclass(frozen=True)
class RIMP2Config:
    """Configuration for closed-shell RI-MP2 correlation calculations.

    Attributes:
        n_frozen: Explicit number of lowest occupied orbitals to freeze.
        frozen_core: If ``True``, freeze core orbitals using ``system`` atomic
            numbers matching PySCF ``chemcore``. Cannot be combined with
            ``n_frozen > 0``.
        block_size: Optional occupied-orbital tile size. Automatically selected
            when ``None`` to keep tile buffers within cache and workspace
            budgets.
        backend: The default ``"auto"`` chooses CPU or Ozaki-II after checking
            active orbitals, tile sizes, energy gaps and available Metal memory.
            ``"mlx_fp32"`` is opt-in. ``"cpu"`` uses float64 BLAS. ``"ozaki"`` can
            pre-round transformed integrals to fit the modulus budget. Its
            prepacked Metal path rounds each dot once to binary64 and uses a
            double-float GPU reduction. ``"mlx_fp32"`` uses mixed-precision Metal FP32
            GEMM with double-float GPU accumulation (typically around ``1e-6``
            Hartree vs float64 CPU, three orders of magnitude tighter than
            chemical accuracy ``1.6e-3`` Hartree).
        ozaki_workspace_bytes: Metal workspace cap in bytes for Ozaki-II GEMMs.
        ozaki_target_prefix: CRT modulus prefix target, ``16`` or ``18``.
        ozaki_min_dim: Minimum matrix dimension for Ozaki-II dispatch.
        ozaki_min_ops: Minimum ``2*m*n*k`` flop count for Ozaki-II dispatch.
    """

    n_frozen: int = 0
    frozen_core: bool = False
    block_size: int | None = None
    backend: Literal["auto", RIMP2Backend] = "auto"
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
            if isinstance(self.block_size, bool) or not isinstance(
                self.block_size, (int, np.integer)
            ):
                msg = f"block_size must be a positive integer or None, got {self.block_size!r}"
                raise ValueError(msg)
            blk = int(self.block_size)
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
            or self.ozaki_target_prefix not in (16, 18)
        ):
            msg = f"ozaki_target_prefix must be 16 or 18, got {self.ozaki_target_prefix!r}"
            raise ValueError(msg)
        workspace = _require_nonneg_int(self.ozaki_workspace_bytes, "ozaki_workspace_bytes")
        min_dim = _require_nonneg_int(self.ozaki_min_dim, "ozaki_min_dim")
        min_ops = _require_nonneg_int(self.ozaki_min_ops, "ozaki_min_ops")

        object.__setattr__(self, "n_frozen", n_frozen)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "ozaki_workspace_bytes", workspace)
        object.__setattr__(self, "ozaki_target_prefix", int(self.ozaki_target_prefix))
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
        backend_used: Resolved backend (``"cpu"``, ``"ozaki"``, or ``"mlx_fp32"``).
        gemm_info: Recorded GEMM routing metadata from tile contractions.
    """

    correlation_energy: float
    total_energy: float
    same_spin_energy: float
    opposite_spin_energy: float
    n_frozen: int
    n_occ_active: int
    n_virt: int
    backend_used: RIMP2Backend
    gemm_info: tuple[GemmInfo, ...]


def _select_mp2_block_size(
    n_occ_active: int,
    n_virt: int,
    n_aux: int,
    *,
    backend: RIMP2Backend,
    workspace: int,
    target_prefix: Literal[16, 18],
    recommended_bytes: int | None,
) -> int:
    if backend == "cpu":
        max_m_cpu = int(np.sqrt(_MP2_CPU_TILE_CAP_BYTES // 8))
        return max(1, min(n_occ_active, max_m_cpu // max(1, n_virt)))
    if backend == "mlx_fp32":
        max_m_fp32 = int(np.sqrt(_MP2_FP32_TILE_CAP_BYTES // 4))
        return max(1, min(n_occ_active, max_m_fp32 // max(1, n_virt)))

    max_m_host = int(np.sqrt(_MP2_OZAKI_TILE_CAP_BYTES // 8))
    upper = max(1, min(n_occ_active, max_m_host // max(1, n_virt)))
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
    *,
    symmetrize_chunks: bool = False,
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
        b_blk = b_tensor[p0:p1]
        if symmetrize_chunks:
            b_blk = 0.5 * b_blk + 0.5 * b_blk.transpose(0, 2, 1)
        tmp_pui = (b_blk.reshape(bp * n_ao, n_ao) @ c_occ).reshape(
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
    n_rows, n_aux = flat.shape
    rc = min(n_rows, row_chunk)
    preround_bytes = (8 if flat.dtype == np.dtype(np.float64) else 16) * rc * n_aux + 32 * rc
    if preround_bytes > _MP2_OZAKI_TILE_CAP_BYTES:
        _admission.admit(additional_bytes=int(preround_bytes))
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
    n_occ: int,
) -> tuple[np.ndarray, bool]:
    if integrals is not None:
        if integrals.n_ao != n_ao:
            msg = f"integrals.n_ao ({integrals.n_ao}) does not match rhf AO count ({n_ao})"
            raise ValueError(msg)
        if integrals.n_electrons != 2 * n_occ:
            msg = (
                f"integrals.n_electrons ({integrals.n_electrons}) does not match "
                f"2 * rhf.n_occ ({2 * n_occ})"
            )
            raise ValueError(msg)
    if b_tensor is not None:
        return _correlation_factor(b_tensor, n_ao)
    if integrals is None:
        msg = "either integrals or b_tensor must be provided"
        raise ValueError(msg)
    selected = integrals.b_tensor_mp2 if integrals.b_tensor_mp2 is not None else integrals.b_tensor
    return selected, False


def _require_hartree_fock_reference(rhf: object) -> None:
    """Refuse a record that is not a converged RHF state with a finite energy."""

    if not isinstance(rhf, RHFResult):
        msg = f"rhf must be an RHFResult instance, got {type(rhf).__name__}"
        raise ValueError(msg)
    if not isinstance(rhf.converged, bool | np.bool_) or not rhf.converged:
        msg = "RI-MP2 requires a converged RHFResult"
        raise ValueError(msg)
    if np.iscomplexobj(rhf.total_energy) or not np.isfinite(rhf.total_energy):
        msg = f"rhf.total_energy must be finite and real, got {rhf.total_energy!r}"
        raise ValueError(msg)


def _run_rimp2_impl(
    rhf: RHFResult,
    integrals: RIIntegrals | None = None,
    *,
    b_tensor: np.ndarray | None = None,
    system: MolecularSystem | None = None,
    config: RIMP2Config | None = None,
    profile: dict[str, object] | None = None,
) -> RIMP2Result:
    _require_hartree_fock_reference(rhf)
    cfg = RIMP2Config() if config is None else config
    host = None
    fp32_working_set: int | None = None
    if cfg.backend == "ozaki":
        host = ensure_ozaki_available(workspace=cfg.ozaki_workspace_bytes)
    elif cfg.backend == "mlx_fp32":
        fp32_working_set = ensure_metal_fp32_available()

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
    if (
        np.iscomplexobj(mo_raw)
        or mo_raw.dtype == np.bool_
        or not np.issubdtype(mo_raw.dtype, np.number)
    ):
        msg = "rhf.mo_coefficients must be a real numeric array"
        raise ValueError(msg)
    if (
        np.iscomplexobj(eps_raw)
        or eps_raw.dtype == np.bool_
        or not np.issubdtype(eps_raw.dtype, np.number)
    ):
        msg = "rhf.orbital_energies must be a real numeric array"
        raise ValueError(msg)
    if not (np.all(np.isfinite(mo_raw)) and np.all(np.isfinite(eps_raw))):
        msg = "rhf orbital arrays must contain only finite values"
        raise ValueError(msg)

    if system is not None:
        if not isinstance(system, MolecularSystem):
            msg = f"system must be a MolecularSystem, got {type(system).__name__}"
            raise ValueError(msg)
        if system.spin != 0 or system.n_electrons % 2 != 0:
            msg = (
                "closed-shell RI-MP2 requires spin == 0 and an even electron count, "
                f"got spin={system.spin}, n_electrons={system.n_electrons}"
            )
            raise ValueError(msg)
        if system.n_electrons != 2 * n_occ:
            msg = (
                f"system.n_electrons ({system.n_electrons}) does not match "
                f"2 * rhf.n_occ ({2 * n_occ})"
            )
            raise ValueError(msg)

    if cfg.frozen_core:
        if system is None:
            msg = "system must be provided when frozen_core=True"
            raise ValueError(msg)
        n_frozen = sum(_CHEMCORE_ORBITALS[z] for z in system.atomic_numbers)
    else:
        n_frozen = cfg.n_frozen

    if n_frozen < 0 or n_frozen > n_occ:
        msg = f"n_frozen ({n_frozen}) must lie in [0, rhf.n_occ ({n_occ})]"
        raise ValueError(msg)

    resolved_b, symmetrize_chunks = _resolve_b_tensor(integrals, b_tensor, n_ao, n_occ)
    if integrals is not None:
        validate_scf_integrals_pair(
            rhf,
            integrals,
            system=system,
            check_embedding=False,
            check_aux_basis=False,
            context="rhf",
        )
    elif system is not None:
        validate_scf_identity(
            rhf,
            system=system,
            check_embedding=False,
            context="rhf",
        )
    n_aux = int(resolved_b.shape[0])
    n_occ_active = n_occ - n_frozen
    n_virt = n_mo - n_occ

    if n_occ_active == 0 or n_virt == 0:
        if profile is not None:
            profile["b_iap_transform_s"] = 0.0
            profile["prepack_s"] = 0.0
            profile["contract_reduce_s"] = 0.0
        return RIMP2Result(
            correlation_energy=0.0,
            total_energy=float(rhf.total_energy),
            same_spin_energy=0.0,
            opposite_spin_energy=0.0,
            n_frozen=n_frozen,
            n_occ_active=n_occ_active,
            n_virt=n_virt,
            backend_used="cpu" if cfg.backend == "auto" else cfg.backend,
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

    _memory.admit_mp2(
        ((n_occ_active, n_virt),),
        n_aux,
        cfg.block_size,
        max_tile_bytes=max(
            _MP2_CPU_TILE_CAP_BYTES, _MP2_FP32_TILE_CAP_BYTES, _MP2_OZAKI_TILE_CAP_BYTES
        ),
    )
    c_occ = np.ascontiguousarray(rhf.mo_coefficients[:, n_frozen:n_occ], dtype=np.float64)
    c_vir = np.ascontiguousarray(rhf.mo_coefficients[:, n_occ:n_mo], dtype=np.float64)

    if cfg.backend == "mlx_fp32":
        if cfg.block_size is None:
            block_size = _select_mp2_block_size(
                n_occ_active,
                n_virt,
                n_aux,
                backend="mlx_fp32",
                workspace=cfg.ozaki_workspace_bytes,
                target_prefix=cfg.ozaki_target_prefix,
                recommended_bytes=None,
            )
        else:
            block_size = min(cfg.block_size, n_occ_active)
        if profile is not None:
            profile["block_size"] = block_size
        resident_cap = (
            min(512 << 20, fp32_working_set // 4)
            if fp32_working_set is not None and fp32_working_set > 0
            else (512 << 20)
        )
        with bounded_qc_allocator():
            b_iap_gpu: np.ndarray | mx.array | None = None
            try:
                t_b = time.perf_counter()
                b_iap_gpu = _build_spin_b_iap_metal(
                    resolved_b,
                    c_occ,
                    c_vir,
                    symmetrize_chunks=symmetrize_chunks,
                    return_gpu=True,
                    resident_cap_bytes=resident_cap,
                )
                if profile is not None:
                    profile["b_iap_transform_s"] = time.perf_counter() - t_b
                e_os, e_ss, gemm_infos = run_rimp2_mlx_fp32(
                    b_iap_gpu,
                    eps_occ,
                    eps_vir,
                    block_size=block_size,
                    working_set_bytes=fp32_working_set,
                    profile=profile,
                )
            finally:
                b_iap_gpu = None
    else:
        t_b = time.perf_counter()
        if cfg.backend == "ozaki":
            with bounded_qc_allocator():
                b_iap = _build_b_iap_ozaki(
                    resolved_b,
                    c_occ,
                    c_vir,
                    symmetrize_chunks=symmetrize_chunks,
                    workspace=cfg.ozaki_workspace_bytes,
                    target_prefix=cfg.ozaki_target_prefix,
                    min_dim=cfg.ozaki_min_dim,
                    min_ops=cfg.ozaki_min_ops,
                )
        else:
            b_iap = _build_b_iap(resolved_b, c_occ, c_vir, symmetrize_chunks=symmetrize_chunks)
        b_iap_transform_s = time.perf_counter() - t_b
        if profile is not None:
            profile["b_iap_transform_s"] = b_iap_transform_s

        planner_checked = False
        if cfg.backend == "auto":
            host, block = plan_auto_correlation(
                cfg, n_aux, ((b_iap, eps_occ, eps_vir),),
                resident_bytes=resident_factor_bytes(integrals, resolved_b),
            )
            planner_checked = host is not None
            cfg = replace(cfg, backend="ozaki" if planner_checked else "cpu", block_size=block)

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
        if profile is not None:
            profile["block_size"] = block_size

        ozaki_safe = True
        if cfg.backend == "ozaki" and not planner_checked:
            ozaki_safe = ozaki_correlation_channel_safe(
                b_iap,
                eps_occ,
                eps_vir,
                target_prefix=cfg.ozaki_target_prefix,
                allow_zero=True,
            )

        if cfg.backend == "ozaki" and ozaki_safe and n_aux <= SLAB_K:
            assert host is not None
            prepack_round_s = 0.0
            if _has_ozaki_eligible_block(
                n_occ_active,
                n_virt,
                n_aux,
                block_size,
                min_dim=cfg.ozaki_min_dim,
                min_ops=cfg.ozaki_min_ops,
            ):
                t_r = time.perf_counter()
                max_width = max_width_for_ozaki(n_aux, target_prefix=cfg.ozaki_target_prefix)
                _preround_b_iap_inplace(b_iap, max_width=max_width)
                prepack_round_s = time.perf_counter() - t_r
            if profile is not None:
                profile["prepack_s"] = prepack_round_s
            with bounded_qc_allocator():
                e_os, e_ss, gemm_infos = run_rimp2_ozaki_metal(
                    b_iap,
                    eps_occ,
                    eps_vir,
                    block_size=block_size,
                    target_prefix=cfg.ozaki_target_prefix,
                    workspace=cfg.ozaki_workspace_bytes,
                    min_dim=cfg.ozaki_min_dim,
                    min_ops=cfg.ozaki_min_ops,
                    host=host,
                    profile=profile,
                )
        else:
            use_ozaki_fallback = cfg.backend == "ozaki" and ozaki_safe
            pre_rounded = False
            prepack_round_s = 0.0
            if use_ozaki_fallback and _has_ozaki_eligible_block(
                n_occ_active,
                n_virt,
                n_aux,
                block_size,
                min_dim=cfg.ozaki_min_dim,
                min_ops=cfg.ozaki_min_ops,
            ):
                assert host is not None
                max_m = min(n_occ_active, block_size) * n_virt
                eff = ozaki_effective_budget(cfg.ozaki_workspace_bytes, host.recommended_bytes)
                inp = input_usage(max_m, max_m, n_aux, False, shared=False).peak_bytes
                tile = tile_usage(max_m, max_m, n_aux, (cfg.ozaki_target_prefix,)).peak_bytes
                _admission.admit(
                    additional_bytes=int(32 * n_virt**2 + 8 * max_m**2 + min(eff, inp + tile))
                )
                t_r = time.perf_counter()
                max_width = max_width_for_ozaki(n_aux, target_prefix=cfg.ozaki_target_prefix)
                _preround_b_iap_inplace(b_iap, max_width=max_width)
                prepack_round_s = time.perf_counter() - t_r
                pre_rounded = True

            e_os = 0.0
            e_ss = 0.0
            gemm_infos = []
            eps_vv = eps_vir[:, None] + eps_vir[None, :]
            iajb_buf = np.empty((n_virt, n_virt), dtype=np.float64)
            denom_buf = np.empty((n_virt, n_virt), dtype=np.float64)
            t_buf = np.empty((n_virt, n_virt), dtype=np.float64)

            allocator_ctx = bounded_qc_allocator() if use_ozaki_fallback else nullcontext()
            t_c = time.perf_counter()
            with allocator_ctx:
                for i0 in range(0, n_occ_active, block_size):
                    i1 = min(n_occ_active, i0 + block_size)
                    bi = i1 - i0
                    b_i = b_iap[i0:i1].reshape(bi * n_virt, n_aux)
                    for j0 in range(i0, n_occ_active, block_size):
                        j1 = min(n_occ_active, j0 + block_size)
                        bj = j1 - j0
                        b_j = b_i if i0 == j0 else b_iap[j0:j1].reshape(bj * n_virt, n_aux)
                        if cfg.backend == "ozaki" and not ozaki_safe:
                            i_flat = np.asarray(b_i @ b_j.T, dtype=np.float64)
                            info = GemmInfo(
                                "blas",
                                "dynamic range exceeds ozaki headroom",
                                blas=blas_provider(),
                            )
                        else:
                            i_flat, info = qc_gemm(
                                b_i,
                                b_j,
                                op_a="N",
                                op_b="T",
                                backend="ozaki" if use_ozaki_fallback else "cpu",
                                workspace=cfg.ozaki_workspace_bytes,
                                target_prefix=cfg.ozaki_target_prefix,
                                min_dim=cfg.ozaki_min_dim,
                                min_ops=cfg.ozaki_min_ops,
                                pre_rounded=pre_rounded,
                            )
                        gemm_infos.append(info)
                        d_os, d_ss = _cpu_accumulate_block(
                            i_flat,
                            eps_occ,
                            eps_vv,
                            i0=i0,
                            j0=j0,
                            bi=bi,
                            bj=bj,
                            n_virt=n_virt,
                            iajb_buf=iajb_buf,
                            denom_buf=denom_buf,
                            t_buf=t_buf,
                        )
                        del i_flat  # Release any exported MLX result before the next block.
                        e_os += d_os
                        e_ss += d_ss
            if profile is not None:
                profile["prepack_s"] = prepack_round_s
                profile["contract_reduce_s"] = time.perf_counter() - t_c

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


def run_rimp2(
    rhf: RHFResult,
    integrals: RIIntegrals | None = None,
    *,
    b_tensor: np.ndarray | None = None,
    system: MolecularSystem | None = None,
    config: RIMP2Config | None = None,
) -> RIMP2Result:
    """Compute the closed-shell RI-MP2 correlation energy.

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
        config: Optional `RIMP2Config`. Uses automatic dispatch when omitted.

    Returns:
        Opposite-spin, same-spin, total correlation, and total MP2 energies
            together with GEMM routing metadata.

    Raises:
        ValueError: If ``rhf`` is not a converged `RHFResult` with a finite
            energy, or if frozen-core settings, integral shapes, electron
            counts, orbital counts, or HOMO-LUMO energy denominators are
            invalid. Kohn-Sham results are not a Hartree-Fock reference.
        RuntimeError: If ``backend="ozaki"`` or ``backend="mlx_fp32"`` is
            requested on an unsupported host.
    """

    return _run_rimp2_impl(
        rhf,
        integrals,
        b_tensor=b_tensor,
        system=system,
        config=config,
        profile=None,
    )


def run_ri_mp2(
    system: MolecularSystem,
    basis: str | BasisSet,
    *,
    aux_basis: str | BasisSet | None = None,
    aux_basis_mp2: str | BasisSet | None = None,
    rhf_config: RHFConfig | None = None,
    mp2_config: RIMP2Config | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    lindep: float = 1e-12,
    pair_screen_tol: float = 1e-15,
    schwarz_tol: float = 1e-12,
    eri_precision: Literal["fp64", "fp32"] = "fp64",
    eri_backend: Literal["auto", "cpu", "metal"] = "auto",
) -> RIMP2Result:
    """Build RI integrals and run closed-shell RI-MP2 with optional MM embedding.

    Args:
        system: Closed-shell `MolecularSystem` in Bohr.
        basis: Orbital basis name or pre-built `BasisSet` matching ``system``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`. Defaults to
            the bundled ``jkfit`` pairing for ``basis`` when omitted.
        aux_basis_mp2: Optional MP2 auxiliary basis name or `BasisSet`. Reuses
            ``aux_basis`` when omitted or identical.
        rhf_config: Optional `RHFConfig` for the underlying RI-RHF step.
        mp2_config: Optional `RIMP2Config` for the RI-MP2 correlation step.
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
        Frozen `RIMP2Result` with opposite-spin, same-spin, correlation, and
        total RI-MP2 energies.

    Raises:
        ValueError: If ``system`` is open-shell, any input is invalid, or the
            underlying RI-RHF calculation fails to converge.
        RuntimeError: If a GPU backend is requested on an unsupported host.
    """

    if not isinstance(system, MolecularSystem):
        msg = f"system must be a MolecularSystem, got {type(system).__name__}"
        raise ValueError(msg)
    if system.spin != 0 or system.n_electrons % 2 != 0:
        msg = (
            "closed-shell RI-MP2 requires spin == 0 and an even electron count, "
            f"got spin={system.spin}, n_electrons={system.n_electrons}"
        )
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
    rhf = run_rhf(integrals, config=rhf_config)
    if not rhf.converged:
        msg = (
            f"RI-RHF failed to converge in {rhf.iterations} iterations "
            f"(max_diis_error={rhf.max_diis_error:.3e})"
        )
        raise ValueError(msg)
    return run_rimp2(rhf, integrals, system=system, config=mp2_config)
