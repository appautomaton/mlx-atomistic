"""Scoped CPU float64 and Metal FP32 RI Coulomb and exchange linear-response helpers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc._backend import bounded_qc_cache
from mlx_atomistic.qc._mp2_metal import _fp32_padded_extent, _supports_mpp_fp32
from mlx_atomistic.qc._ump2_metal import _gpu_gemm_fp32_nn, _gpu_gemm_fp32_nt

__all__ = [
    "RICPUResponseExecutor",
    "RIMetalFP32ResponseExecutor",
    "ResponseTelemetry",
]

_DEFAULT_RESPONSE_WORKSPACE_BYTES: int = 64 << 20
_DEFAULT_METAL_RESPONSE_WORKSPACE_BYTES: int = 512 << 20
# AO matrices that live at the same time besides the slabs. One matrix: the result, a stage, the
# symmetrized input and a contiguous copy. A spin pair: two results, a stage, two symmetrized
# inputs and their sum.
_FIXED_AO: int = 4
_FIXED_AO_SPIN_PAIR: int = 6
_DEFAULT_METAL_SLAB_CAP_BYTES: int = 64 << 20
_DEFAULT_METAL_CACHE_CAP_BYTES: int = 64 << 20
# Allowance for Metal allocation rounding on the MPP exchange route. MLX rounds a buffer up to
# a 16 KiB page and may reuse a cached buffer that is one page larger, so a buffer exceeds its
# array by less than two pages. At most eight arrays are live in an exchange product: two
# tensors or slabs, two AO matrices, two operand copies, the transposed product, and either the
# raw product or the result. The ninth entry covers the kernel constants.
_METAL_MPP_ROUNDING_BYTES: int = 9 * 2 * 16_384


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(msg)
    out = int(value)
    if out < 1:
        msg = f"{name} must be at least 1, got {out}"
        raise ValueError(msg)
    return out


def _require_finite_weight(value: object, name: str) -> float:
    if isinstance(value, (bool, complex, np.complexfloating)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    if not isinstance(value, (int, float, np.number)):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    out = float(value)
    if not math.isfinite(out):
        msg = f"{name} must be finite, got {out!r}"
        raise ValueError(msg)
    return out


def _inspect_ri_tensor(
    tensor: object,
    name: str,
    *,
    expected_n_ao: int | None = None,
) -> tuple[np.ndarray, int, int, bool, bool]:
    """Validate an RI three-index tensor slice-by-slice without full copies."""

    if np.iscomplexobj(tensor):
        msg = f"{name} must contain real numeric values"
        raise ValueError(msg)
    arr = np.asarray(tensor)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {arr.dtype}"
        raise ValueError(msg)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2] or arr.shape[1] < 1:
        msg = f"{name} must have shape (n_aux, n_ao, n_ao) with n_ao >= 1, got {arr.shape}"
        raise ValueError(msg)
    n_aux = int(arr.shape[0])
    n_ao = int(arr.shape[1])
    if expected_n_ao is not None and n_ao != expected_n_ao:
        msg = f"{name} AO dimension ({n_ao}) does not match b_scf ({expected_n_ao})"
        raise ValueError(msg)

    is_ao_sym = True
    for p in range(n_aux):
        mat = arr[p]
        if not bool(np.isfinite(mat).all()):
            msg = f"{name} contains non-finite values"
            raise ValueError(msg)
        if is_ao_sym and not bool(np.array_equal(mat, mat.T)):
            is_ao_sym = False

    is_native_c_f64 = bool(arr.dtype == np.float64 and arr.flags.c_contiguous)
    return arr, n_aux, n_ao, is_native_c_f64, is_ao_sym


def _validate_ao_perturbation(matrix_ao: object, n_ao: int, name: str) -> np.ndarray:
    """Validate an AO perturbation matrix without forcing a contiguous copy."""

    if np.iscomplexobj(matrix_ao):
        msg = f"{name} must contain real numeric values"
        raise ValueError(msg)
    arr = np.asarray(matrix_ao)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        msg = f"{name} must contain real numeric values, got dtype {arr.dtype}"
        raise ValueError(msg)
    if arr.shape != (n_ao, n_ao):
        msg = f"{name} must have shape {(n_ao, n_ao)}, got {arr.shape}"
        raise ValueError(msg)
    if not bool(np.isfinite(arr).all()):
        msg = f"{name} contains non-finite values"
        raise ValueError(msg)
    return arr


def _symmetrize_into(buf: np.ndarray, arr: np.ndarray) -> np.ndarray:
    np.copyto(buf, arr, casting="unsafe")
    buf += arr.T
    buf *= 0.5
    return buf


def cpu_response_budget(n_ao: int, cap_bytes: int, *, spin_pair: bool = False) -> int:
    """Return ``cap_bytes``, raised if it cannot hold one auxiliary slice of any RI tensor.

    `RICPUResponseExecutor` refuses such a cap. Callers that must also run a very large basis
    raise it here. One slice needs at most three AO matrices next to the fixed ones.
    """

    fixed = _FIXED_AO_SPIN_PAIR if spin_pair else _FIXED_AO
    return max(cap_bytes, 8 * ((fixed + 3) * n_ao * n_ao + 1))


@dataclass(frozen=True)
class ResponseTelemetry:
    """Memory and slab-traversal counters for scoped RI response executors.

    ``peak_live_bytes`` and ``live_owned_bytes`` add up array payloads. They are
    not physical bounds, because allocators round buffers up.
    """

    workspace_budget_bytes: int
    peak_live_bytes: int
    live_owned_bytes: int
    scf_is_resident: bool
    lr_is_resident: bool
    scf_slab_size: int
    lr_slab_size: int
    repack_bytes: int
    action_count: int
    scf_slab_visits: int
    lr_slab_visits: int
    j_contractions: int
    k_contractions: int
    klr_contractions: int
    allocated_channels: tuple[str, ...]
    backend_used: Literal["cpu", "mlx_fp32"] = "cpu"


class RICPUResponseExecutor:
    """Scoped CPU float64 RI Coulomb and exchange executor for CPKS and TDA.

    Borrows contiguous float64 ``b_scf`` and optional ``b_lr`` tensors without
    copying, streams non-contiguous inputs slab-by-slab inside
    ``workspace_budget_bytes``, and reuses one lazily allocated scratch pool
    across repeated calls. Each ``apply`` call traverses ``b_scf`` at most once
    for combined ``(J, K)`` and accumulates directly into a single output
    matrix. ``spin_pair=True`` reserves memory for ``apply_spin_pair``.
    """

    def __init__(
        self,
        b_scf: np.ndarray,
        b_lr: np.ndarray | None = None,
        *,
        workspace_budget_bytes: int = _DEFAULT_RESPONSE_WORKSPACE_BYTES,
        spin_pair: bool = False,
    ) -> None:
        budget = _require_positive_int(workspace_budget_bytes, "workspace_budget_bytes")
        scf_arr, n_aux, n_ao, scf_native, scf_ao_sym = _inspect_ri_tensor(b_scf, "b_scf")

        has_b_lr = b_lr is not None
        if has_b_lr:
            lr_arr, n_aux_lr, _, lr_native, lr_ao_sym = _inspect_ri_tensor(
                b_lr, "b_lr", expected_n_ao=n_ao
            )
        else:
            lr_arr = None
            n_aux_lr = 0
            lr_native = True
            lr_ao_sym = True

        ao_mat_bytes = 8 * n_ao * n_ao
        if n_aux == 0 and n_aux_lr == 0:
            out_bytes = (2 if spin_pair else 1) * ao_mat_bytes
            if budget < out_bytes:
                msg = (
                    f"workspace_budget_bytes ({budget}) is below minimum output matrix size "
                    f"({out_bytes} bytes) for n_ao={n_ao}"
                )
                raise ValueError(msg)
            scf_slab_size = 0
            lr_slab_size = 0
            planned = out_bytes
        else:
            fixed_ao_bytes = (_FIXED_AO_SPIN_PAIR if spin_pair else _FIXED_AO) * ao_mat_bytes
            all_ao_sym = (scf_ao_sym or n_aux == 0) and (lr_ao_sym or n_aux_lr == 0)
            exch_words_per_p = 1 if all_ao_sym else 2
            needs_stream_repack = (n_aux > 0 and not scf_native) or (
                n_aux_lr > 0 and not lr_native
            )
            repack_words_per_p = 1 if needs_stream_repack else 0
            coul_bytes_per_p = 8 if n_aux > 0 else 0
            per_p_bytes = (exch_words_per_p + repack_words_per_p) * ao_mat_bytes + coul_bytes_per_p
            min_required = fixed_ao_bytes + per_p_bytes
            if budget < min_required:
                msg = (
                    f"workspace_budget_bytes ({budget}) is below minimum simultaneous working "
                    f"set ({min_required} bytes) for n_ao={n_ao}"
                )
                raise ValueError(msg)
            p_max = (budget - fixed_ao_bytes) // per_p_bytes
            scf_slab_size = min(n_aux, p_max) if n_aux > 0 else 0
            lr_slab_size = min(n_aux_lr, p_max) if n_aux_lr > 0 else 0
            planned = fixed_ao_bytes + per_p_bytes * max(scf_slab_size, lr_slab_size)

        _admission.admit(additional_bytes=planned)
        self._n_ao = n_ao
        self._n_aux = n_aux
        self._n_aux_lr = n_aux_lr
        self._has_b_lr = has_b_lr
        self._scf_ao_sym = scf_ao_sym
        self._lr_ao_sym = lr_ao_sym
        self._scf_is_resident = scf_native or n_aux == 0
        self._lr_is_resident = (not has_b_lr) or lr_native or n_aux_lr == 0
        self._b_scf: np.ndarray | None = scf_arr
        self._b_lr: np.ndarray | None = lr_arr
        self._workspace_budget_bytes = budget
        self._scf_slab_size = scf_slab_size
        self._lr_slab_size = lr_slab_size
        self._max_slab_size = max(scf_slab_size, lr_slab_size)
        self._spin_pair = spin_pair
        self._closed = False

        self._owned_persistent_bytes = 0
        self._peak_live_bytes = 0
        self._m_sym_buf: np.ndarray | None = None
        self._m_gen_buf: np.ndarray | None = None
        self._m_beta_buf: np.ndarray | None = None
        self._m_total_buf: np.ndarray | None = None
        self._stage_ao: np.ndarray | None = None
        self._v_buf: np.ndarray | None = None
        self._work_bm_flat: np.ndarray | None = None
        self._work_bmt_flat: np.ndarray | None = None
        self._slab_repack_buf: np.ndarray | None = None
        self._allocated_channels: list[str] = []

        self._repack_bytes = 0
        self._action_count = 0
        self._scf_slab_visits = 0
        self._lr_slab_visits = 0
        self._j_contractions = 0
        self._k_contractions = 0
        self._klr_contractions = 0

    @property
    def is_closed(self) -> bool:
        """Return whether the executor has released its workspace."""

        return self._closed

    @property
    def live_owned_bytes(self) -> int:
        """Return bytes currently owned by reusable scratch buffers."""

        return self._owned_persistent_bytes

    @property
    def telemetry(self) -> ResponseTelemetry:
        """Return an immutable snapshot of memory and slab-traversal counters."""

        return ResponseTelemetry(
            workspace_budget_bytes=self._workspace_budget_bytes,
            peak_live_bytes=self._peak_live_bytes,
            live_owned_bytes=self._owned_persistent_bytes,
            scf_is_resident=self._scf_is_resident,
            lr_is_resident=self._lr_is_resident,
            scf_slab_size=self._scf_slab_size,
            lr_slab_size=self._lr_slab_size,
            repack_bytes=self._repack_bytes,
            action_count=self._action_count,
            scf_slab_visits=self._scf_slab_visits,
            lr_slab_visits=self._lr_slab_visits,
            j_contractions=self._j_contractions,
            k_contractions=self._k_contractions,
            klr_contractions=self._klr_contractions,
            allocated_channels=tuple(self._allocated_channels),
            backend_used="cpu",
        )

    def release_scratch(self) -> None:
        """Free the scratch buffers and keep the checked tensors for later calls.

        Use it before other large allocations. The next ``apply`` allocates its buffers again.
        """

        self._m_sym_buf = None
        self._m_gen_buf = None
        self._m_beta_buf = None
        self._m_total_buf = None
        self._stage_ao = None
        self._v_buf = None
        self._work_bm_flat = None
        self._work_bmt_flat = None
        self._slab_repack_buf = None
        self._owned_persistent_bytes = 0

    def close(self) -> None:
        """Release all borrowed views and owned scratch buffers deterministically."""

        self._closed = True
        self._b_scf = None
        self._b_lr = None
        self.release_scratch()

    def __enter__(self) -> RICPUResponseExecutor:
        if self._closed:
            msg = "cannot enter a closed RICPUResponseExecutor"
            raise RuntimeError(msg)
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _alloc_owned(self, shape: int | tuple[int, ...], *, out_bytes: int) -> np.ndarray:
        n_elem = shape if isinstance(shape, int) else math.prod(shape)
        add_bytes = 8 * int(n_elem)
        projected = self._owned_persistent_bytes + add_bytes + out_bytes
        if projected > self._workspace_budget_bytes:
            msg = (
                f"simultaneous response workspace ({projected} bytes) would exceed "
                f"workspace_budget_bytes ({self._workspace_budget_bytes})"
            )
            raise ValueError(msg)
        buf = np.empty(shape, dtype=np.float64)
        self._owned_persistent_bytes += int(buf.nbytes)
        self._peak_live_bytes = max(
            self._peak_live_bytes, self._owned_persistent_bytes + out_bytes
        )
        return buf

    def _ensure_stage_ao(self, *, out_bytes: int) -> np.ndarray:
        if self._stage_ao is None:
            self._stage_ao = self._alloc_owned((self._n_ao, self._n_ao), out_bytes=out_bytes)
        return self._stage_ao

    def _prepare_m_sym(self, arr: np.ndarray, *, out_bytes: int) -> np.ndarray:
        if self._m_sym_buf is None:
            self._m_sym_buf = self._alloc_owned((self._n_ao, self._n_ao), out_bytes=out_bytes)
        return _symmetrize_into(self._m_sym_buf, arr)

    def _prepare_m_general(self, arr: np.ndarray, *, out_bytes: int) -> np.ndarray:
        if arr.dtype == np.float64 and arr.flags.c_contiguous:
            return arr
        if self._m_gen_buf is None:
            self._m_gen_buf = self._alloc_owned((self._n_ao, self._n_ao), out_bytes=out_bytes)
        np.copyto(self._m_gen_buf, arr, casting="unsafe")
        return self._m_gen_buf

    def _ensure_coulomb(self, *, out_bytes: int) -> np.ndarray:
        if self._v_buf is None:
            self._v_buf = self._alloc_owned(max(1, self._scf_slab_size), out_bytes=out_bytes)
            if "coulomb" not in self._allocated_channels:
                self._allocated_channels.append("coulomb")
        return self._v_buf

    def _ensure_exchange(
        self, *, needs_transpose: bool, out_bytes: int
    ) -> tuple[np.ndarray, np.ndarray | None]:
        slab_elems = max(1, self._max_slab_size) * self._n_ao * self._n_ao
        if self._work_bm_flat is None:
            self._work_bm_flat = self._alloc_owned(slab_elems, out_bytes=out_bytes)
            if "exchange" not in self._allocated_channels:
                self._allocated_channels.append("exchange")
        if needs_transpose and self._work_bmt_flat is None:
            self._work_bmt_flat = self._alloc_owned(slab_elems, out_bytes=out_bytes)
        return self._work_bm_flat, self._work_bmt_flat

    def _get_slab(self, *, is_lr: bool, p0: int, p1: int, out_bytes: int) -> np.ndarray:
        src = self._b_lr if is_lr else self._b_scf
        assert src is not None
        resident = self._lr_is_resident if is_lr else self._scf_is_resident
        if resident:
            return src[p0:p1]
        bp = p1 - p0
        n_ao = self._n_ao
        if self._slab_repack_buf is None:
            self._slab_repack_buf = self._alloc_owned(
                max(1, self._max_slab_size) * n_ao * n_ao, out_bytes=out_bytes
            )
        repack_view = self._slab_repack_buf[: bp * n_ao * n_ao].reshape(bp, n_ao, n_ao)
        np.copyto(repack_view, src[p0:p1], casting="unsafe")
        self._repack_bytes += int(repack_view.nbytes)
        return repack_view

    def _contract_exchange_slab(
        self,
        b_blk: np.ndarray,
        m_exch: np.ndarray,
        scale: float,
        out_ao: np.ndarray,
        stage_ao: np.ndarray,
        work_bm_flat: np.ndarray,
        work_bmt_flat: np.ndarray | None,
        *,
        b_ao_sym: bool,
        is_lr: bool,
    ) -> None:
        bp = int(b_blk.shape[0])
        n_ao = self._n_ao
        n_blk_elems = bp * n_ao * n_ao
        b_2d = b_blk.reshape(bp * n_ao, n_ao)
        if b_ao_sym:
            work1_3d = work_bm_flat[:n_blk_elems].reshape(bp, n_ao, n_ao)
            np.matmul(m_exch, b_blk, out=work1_3d)
            np.dot(b_2d.T, work1_3d.reshape(bp * n_ao, n_ao), out=stage_ao)
        else:
            assert work_bmt_flat is not None
            work1_2d = work_bm_flat[:n_blk_elems].reshape(bp * n_ao, n_ao)
            np.dot(b_2d, m_exch, out=work1_2d)
            work2_3d = work_bmt_flat[:n_blk_elems].reshape(n_ao, bp, n_ao)
            np.copyto(work2_3d, work1_2d.reshape(bp, n_ao, n_ao).transpose(1, 0, 2))
            np.dot(work2_3d.reshape(n_ao, bp * n_ao), b_2d, out=stage_ao)
        stage_ao *= scale
        out_ao += stage_ao
        if is_lr:
            self._klr_contractions += 1
        else:
            self._k_contractions += 1

    def apply(
        self,
        matrix_ao: np.ndarray,
        *,
        symmetric: bool,
        c_j: float = 0.0,
        c_k: float = 0.0,
        c_klr: float = 0.0,
    ) -> np.ndarray:
        """Accumulate ``c_j * J + c_k * K + c_klr * K_lr`` in one RI traversal.

        When ``symmetric`` is ``True``, ``matrix_ao`` is symmetrized as
        ``M = 0.5 * (matrix_ao + matrix_ao.T)`` for all terms and the output is
        symmetrized. When ``symmetric`` is ``False``, Coulomb contracts
        ``0.5 * (matrix_ao + matrix_ao.T)`` while full and long-range exchange
        contract the nonsymmetric ``matrix_ao`` directly.
        """

        if self._closed:
            msg = "cannot call apply() on a closed RICPUResponseExecutor"
            raise RuntimeError(msg)
        if not isinstance(symmetric, bool):
            msg = f"symmetric must be a bool, got {symmetric!r}"
            raise ValueError(msg)
        w_j = _require_finite_weight(c_j, "c_j")
        w_k = _require_finite_weight(c_k, "c_k")
        w_klr = _require_finite_weight(c_klr, "c_klr")
        if w_klr != 0.0 and not self._has_b_lr:
            msg = "c_klr is nonzero, pass b_lr to RICPUResponseExecutor or set c_klr=0.0"
            raise ValueError(msg)

        raw_m = _validate_ao_perturbation(matrix_ao, self._n_ao, "matrix_ao")
        out_bytes = 8 * self._n_ao * self._n_ao
        if self._owned_persistent_bytes + out_bytes > self._workspace_budget_bytes:
            msg = (
                f"output allocation ({self._owned_persistent_bytes + out_bytes} bytes) "
                f"exceeds workspace_budget_bytes ({self._workspace_budget_bytes})"
            )
            raise ValueError(msg)
        out_ao = np.zeros((self._n_ao, self._n_ao), dtype=np.float64)
        self._peak_live_bytes = max(self._peak_live_bytes, self._owned_persistent_bytes + out_bytes)
        self._action_count += 1

        if w_j == 0.0 and w_k == 0.0 and w_klr == 0.0:
            return out_ao

        m_sym: np.ndarray | None = None
        if symmetric or w_j != 0.0:
            m_sym = self._prepare_m_sym(raw_m, out_bytes=out_bytes)

        m_exch: np.ndarray | None = None
        has_nonzero_exch = False
        if w_k != 0.0 or w_klr != 0.0:
            if symmetric:
                assert m_sym is not None
                m_exch = m_sym
            else:
                m_exch = self._prepare_m_general(raw_m, out_bytes=out_bytes)
            has_nonzero_exch = bool(np.any(m_exch))

        need_j = (w_j != 0.0) and (self._n_aux > 0) and (m_sym is not None) and bool(np.any(m_sym))
        need_k = (w_k != 0.0) and (self._n_aux > 0) and has_nonzero_exch
        need_klr = (w_klr != 0.0) and (self._n_aux_lr > 0) and has_nonzero_exch

        stage_ao: np.ndarray | None = None
        v_buf: np.ndarray | None = None
        work_bm_flat: np.ndarray | None = None
        work_bmt_flat: np.ndarray | None = None

        if need_j:
            stage_ao = self._ensure_stage_ao(out_bytes=out_bytes)
            v_buf = self._ensure_coulomb(out_bytes=out_bytes)

        if need_k or need_klr:
            stage_ao = self._ensure_stage_ao(out_bytes=out_bytes)
            need_tr = (need_k and not self._scf_ao_sym) or (need_klr and not self._lr_ao_sym)
            work_bm_flat, work_bmt_flat = self._ensure_exchange(
                needs_transpose=need_tr, out_bytes=out_bytes
            )

        if need_j or need_k:
            assert stage_ao is not None
            m_flat = m_sym.ravel() if m_sym is not None else None
            n_ao2 = self._n_ao * self._n_ao
            step = self._scf_slab_size
            for p0 in range(0, self._n_aux, step):
                p1 = min(self._n_aux, p0 + step)
                b_blk = self._get_slab(is_lr=False, p0=p0, p1=p1, out_bytes=out_bytes)
                self._scf_slab_visits += 1
                if need_j:
                    assert v_buf is not None and m_flat is not None
                    bp = int(b_blk.shape[0])
                    b_s = b_blk.reshape(bp, n_ao2)
                    v_view = v_buf[:bp]
                    np.dot(b_s, m_flat, out=v_view)
                    np.dot(v_view, b_s, out=stage_ao.ravel())
                    if self._scf_ao_sym:
                        stage_ao *= w_j
                        out_ao += stage_ao
                    else:
                        stage_ao *= 0.5 * w_j
                        out_ao += stage_ao
                        out_ao += stage_ao.T
                    self._j_contractions += 1
                if need_k:
                    assert work_bm_flat is not None and m_exch is not None
                    self._contract_exchange_slab(
                        b_blk,
                        m_exch,
                        w_k,
                        out_ao,
                        stage_ao,
                        work_bm_flat,
                        work_bmt_flat,
                        b_ao_sym=self._scf_ao_sym,
                        is_lr=False,
                    )

        if need_klr:
            assert stage_ao is not None and work_bm_flat is not None and m_exch is not None
            step_lr = self._lr_slab_size
            for p0 in range(0, self._n_aux_lr, step_lr):
                p1 = min(self._n_aux_lr, p0 + step_lr)
                b_lr_blk = self._get_slab(is_lr=True, p0=p0, p1=p1, out_bytes=out_bytes)
                self._lr_slab_visits += 1
                self._contract_exchange_slab(
                    b_lr_blk,
                    m_exch,
                    w_klr,
                    out_ao,
                    stage_ao,
                    work_bm_flat,
                    work_bmt_flat,
                    b_ao_sym=self._lr_ao_sym,
                    is_lr=True,
                )

        if symmetric and stage_ao is not None:
            np.copyto(stage_ao, out_ao.T)
            out_ao += stage_ao
            out_ao *= 0.5
        return out_ao

    def apply_spin_pair(
        self, matrix_a: np.ndarray, matrix_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``J(Ma + Mb) - K(Ma)`` and ``J(Ma + Mb) - K(Mb)`` in one RI traversal.

        Both inputs and both results are symmetrized. The RI slices must be symmetric, as
        `RIIntegrals` stores them. Open the executor with ``spin_pair=True``. Non-finite
        entries are not refused here. They reach the result, so an iterative solver can react
        to them.
        """

        if self._closed:
            msg = "cannot call apply_spin_pair() on a closed RICPUResponseExecutor"
            raise RuntimeError(msg)
        if not self._spin_pair:
            msg = "open RICPUResponseExecutor with spin_pair=True to call apply_spin_pair()"
            raise ValueError(msg)
        n_ao = self._n_ao
        for name, matrix in (("matrix_a", matrix_a), ("matrix_b", matrix_b)):
            if matrix.shape != (n_ao, n_ao):
                msg = f"{name} must have shape {(n_ao, n_ao)}, got {matrix.shape}"
                raise ValueError(msg)

        if self._m_gen_buf is not None:
            # Only ``apply`` uses this copy, and the spin-pair budget has no room for it.
            self._owned_persistent_bytes -= int(self._m_gen_buf.nbytes)
            self._m_gen_buf = None
        out_a = np.zeros((n_ao, n_ao), dtype=np.float64)
        out_b = np.zeros((n_ao, n_ao), dtype=np.float64)
        out_bytes = 2 * int(out_a.nbytes)
        self._peak_live_bytes = max(self._peak_live_bytes, self._owned_persistent_bytes + out_bytes)
        self._action_count += 1
        has_a, has_b = bool(np.any(matrix_a)), bool(np.any(matrix_b))
        if self._n_aux == 0 or not (has_a or has_b):
            return out_a, out_b

        spins: list[tuple[np.ndarray, np.ndarray]] = []
        if has_a:
            spins.append((self._prepare_m_sym(matrix_a, out_bytes=out_bytes), out_a))
        if has_b:
            if self._m_beta_buf is None:
                self._m_beta_buf = self._alloc_owned((n_ao, n_ao), out_bytes=out_bytes)
            spins.append((_symmetrize_into(self._m_beta_buf, matrix_b), out_b))
        m_total = spins[0][0]
        if len(spins) == 2:
            if self._m_total_buf is None:
                self._m_total_buf = self._alloc_owned((n_ao, n_ao), out_bytes=out_bytes)
            m_total = np.add(spins[0][0], spins[1][0], out=self._m_total_buf)
        stage_ao = self._ensure_stage_ao(out_bytes=out_bytes)
        v_buf = self._ensure_coulomb(out_bytes=out_bytes)
        work_bm_flat, work_bmt_flat = self._ensure_exchange(
            needs_transpose=not self._scf_ao_sym, out_bytes=out_bytes
        )

        for p0 in range(0, self._n_aux, self._scf_slab_size):
            p1 = min(self._n_aux, p0 + self._scf_slab_size)
            b_blk = self._get_slab(is_lr=False, p0=p0, p1=p1, out_bytes=out_bytes)
            self._scf_slab_visits += 1
            b_2d = b_blk.reshape(p1 - p0, n_ao * n_ao)
            v_view = np.dot(b_2d, m_total.ravel(), out=v_buf[: p1 - p0])
            np.dot(v_view, b_2d, out=stage_ao.ravel())
            out_a += stage_ao
            out_b += stage_ao
            self._j_contractions += 1
            for m_spin, out_spin in spins:
                self._contract_exchange_slab(
                    b_blk,
                    m_spin,
                    -1.0,
                    out_spin,
                    stage_ao,
                    work_bm_flat,
                    work_bmt_flat,
                    b_ao_sym=self._scf_ao_sym,
                    is_lr=False,
                )
        for out in (out_a, out_b):
            np.copyto(stage_ao, out.T)
            out += stage_ao
            out *= 0.5
        return out_a, out_b


def _exchange_uses_mpp(n_ao: int) -> bool:
    """Return whether both exchange products of ``n_ao`` orbitals take the padded MPP kernel.

    The hardware check reads the default device, so it runs under the GPU stream
    that ``apply`` uses. A CPU default device would otherwise hide the route.
    """

    if n_ao < 64:
        return False
    with mx.stream(mx.gpu):
        return _supports_mpp_fp32()


def _exchange_slab_bytes(n_ao: int, bp: int, *, mpp: bool) -> int:
    """Return peak FP32 bytes of one exchange slab beyond the fixed AO matrices.

    The fixed set already holds the ``(n_ao, n_ao)`` result and its host copy.
    A resident slab is a view, so its own bytes are a margin in this bound.
    The MPP kernel pads by copying a whole operand, and it also copies a
    transposed operand that needs no padding. The bound ignores the element
    limit above which the GEMM helpers leave the MPP kernel, because that
    fallback needs less memory.
    """

    rows = bp * n_ao
    slab = 4 * rows * n_ao
    if not mpp:
        return 3 * slab
    padded_rows = _fp32_padded_extent(rows)
    padded_ao = _fp32_padded_extent(n_ao)
    # B @ M: slab, padded slab, packed M, padded product, transposed product.
    lhs_copy = 4 * padded_rows * n_ao if padded_rows != rows else 0
    first = 2 * slab + lhs_copy + 4 * padded_ao * n_ao + 4 * padded_rows * padded_ao
    # (B @ M).T @ B: slab, transposed product, padded copy of it, packed slab, padded result.
    lhs_copy = 4 * padded_ao * rows if padded_ao != n_ao else 0
    second = 2 * slab + lhs_copy + 4 * padded_ao * rows + 4 * (padded_ao**2 - n_ao**2)
    return max(first, second)


def _slab_workspace_bytes(
    n_ao: int, n_aux: int, n_aux_lr: int, slab_size: int, *, streamed: bool, mpp: bool
) -> int:
    """Return peak bytes of slab passes that visit at most ``slab_size`` auxiliaries.

    Tail slabs count on their own, because a short slab that needs padding can
    exceed a longer slab that does not.
    """

    exchange = 0
    for n_total in (n_aux, n_aux_lr):
        if n_total > 0:
            full = min(n_total, slab_size)
            for bp in (full, n_total % full or full):
                exchange = max(exchange, _exchange_slab_bytes(n_ao, bp, mpp=mpp))
    host_stage = 4 * slab_size * n_ao * n_ao if streamed else 0
    return exchange + host_stage + (8 * slab_size if n_aux > 0 else 0)


def _largest_slab_size(
    n_ao: int, n_aux: int, n_aux_lr: int, avail_bytes: int, *, streamed: bool, mpp: bool
) -> int:
    """Return the largest slab size whose passes fit ``avail_bytes``, or 1."""

    # The unpadded cost per auxiliary bounds the search from above. The padded cost is not
    # monotonic in the slab size, so the search steps down instead of bisecting.
    per_aux = (4 if streamed else 3) * 4 * n_ao * n_ao + (8 if n_aux > 0 else 0)
    size = min(max(n_aux, n_aux_lr), avail_bytes // per_aux)
    while size > 1 and (
        _slab_workspace_bytes(n_ao, n_aux, n_aux_lr, size, streamed=streamed, mpp=mpp)
        > avail_bytes
    ):
        size -= 1
    return max(1, size)


class RIMetalFP32ResponseExecutor:
    """Scoped Metal FP32 RI Coulomb and exchange executor for CPKS and TDA.

    Uses exact IEEE-754 float32 Metal GEMM helpers to evaluate combined
    ``c_j * J + c_k * K + c_klr * K_lr`` contractions in float64-accumulated
    slabs inside ``workspace_budget_bytes``. Resident FP32 copies of ``b_scf``
    and ``b_lr`` are uploaded lazily on first use of each channel, and tensors
    that do not fit within the workspace budget stream slab-by-slab through one
    reusable host staging buffer.

    The budget covers the arrays that this executor allocates. From 64 orbitals
    on the MPP kernel, the plan also reserves a fixed allowance for Metal
    allocation rounding. Other routes count array payloads only. The budget
    excludes the borrowed input tensors, Python objects, memory of other
    operators, and the process-global MLX buffer cache. The executor lowers the
    cache limit to the unplanned part of the budget, but MLX can hold one freed
    buffer above that limit until its next allocation.
    """

    def __init__(
        self,
        b_scf: np.ndarray,
        b_lr: np.ndarray | None = None,
        *,
        workspace_budget_bytes: int = _DEFAULT_METAL_RESPONSE_WORKSPACE_BYTES,
        slab_cap_bytes: int = _DEFAULT_METAL_SLAB_CAP_BYTES,
    ) -> None:
        if not mx.metal.is_available():
            msg = "RIMetalFP32ResponseExecutor requires an Apple Silicon Metal GPU"
            raise RuntimeError(msg)

        budget = _require_positive_int(workspace_budget_bytes, "workspace_budget_bytes")
        slab_cap = _require_positive_int(slab_cap_bytes, "slab_cap_bytes")
        scf_arr, n_aux, n_ao, _, scf_ao_sym = _inspect_ri_tensor(b_scf, "b_scf")

        has_b_lr = b_lr is not None
        if has_b_lr:
            lr_arr, n_aux_lr, _, _, lr_ao_sym = _inspect_ri_tensor(
                b_lr, "b_lr", expected_n_ao=n_ao
            )
        else:
            lr_arr = None
            n_aux_lr = 0
            lr_ao_sym = True

        ao_f32 = 4 * n_ao * n_ao
        ao_f64 = 8 * n_ao * n_ao
        mpp = _exchange_uses_mpp(n_ao)
        rounding_bytes = _METAL_MPP_ROUNDING_BYTES if mpp else 0
        fixed_bytes = 36 * n_ao * n_ao + rounding_bytes

        scf_fp32 = n_aux * ao_f32
        scf_is_resident = (n_aux == 0) or (
            2 * scf_fp32 + ao_f64 + rounding_bytes <= budget
            and scf_fp32
            + fixed_bytes
            + _slab_workspace_bytes(n_ao, n_aux, n_aux_lr, 1, streamed=n_aux_lr > 0, mpp=mpp)
            <= budget
        )
        lr_fp32 = n_aux_lr * ao_f32
        scf_res_bytes = scf_fp32 if scf_is_resident else 0
        lr_is_resident = (
            (not has_b_lr)
            or (n_aux_lr == 0)
            or (
                scf_res_bytes + 2 * lr_fp32 + ao_f64 + rounding_bytes <= budget
                and scf_res_bytes
                + lr_fp32
                + fixed_bytes
                + _slab_workspace_bytes(
                    n_ao, n_aux, n_aux_lr, 1, streamed=not scf_is_resident, mpp=mpp
                )
                <= budget
            )
        )

        if n_aux == 0 and n_aux_lr == 0:
            if budget < ao_f64:
                msg = (
                    f"workspace_budget_bytes ({budget}) is below minimum output matrix size "
                    f"({ao_f64} bytes) for n_ao={n_ao}"
                )
                raise ValueError(msg)
            scf_slab_size = 0
            lr_slab_size = 0
            planned_active = ao_f64
        else:
            res_plan = scf_res_bytes + (lr_fp32 if (has_b_lr and lr_is_resident) else 0)
            needs_stream = (n_aux > 0 and not scf_is_resident) or (
                n_aux_lr > 0 and not lr_is_resident
            )
            min_req = (
                res_plan
                + fixed_bytes
                + _slab_workspace_bytes(n_ao, n_aux, n_aux_lr, 1, streamed=needs_stream, mpp=mpp)
            )
            if budget < min_req:
                msg = (
                    f"workspace_budget_bytes ({budget}) is below minimum simultaneous working "
                    f"set ({min_req} bytes) for n_ao={n_ao}"
                )
                raise ValueError(msg)
            avail = min(slab_cap, budget - res_plan - fixed_bytes)
            p_max = _largest_slab_size(
                n_ao, n_aux, n_aux_lr, avail, streamed=needs_stream, mpp=mpp
            )
            scf_slab_size = min(n_aux, p_max)
            lr_slab_size = min(n_aux_lr, p_max)
            planned_active = (
                res_plan
                + fixed_bytes
                + _slab_workspace_bytes(
                    n_ao, n_aux, n_aux_lr, p_max, streamed=needs_stream, mpp=mpp
                )
            )

        self._n_ao = n_ao
        self._n_aux = n_aux
        self._n_aux_lr = n_aux_lr
        self._has_b_lr = has_b_lr
        self._scf_ao_sym = scf_ao_sym
        self._lr_ao_sym = lr_ao_sym
        self._scf_is_resident = scf_is_resident
        self._lr_is_resident = lr_is_resident
        self._b_scf: np.ndarray | None = scf_arr
        self._b_lr: np.ndarray | None = lr_arr
        self._b_scf_gpu: mx.array | None = None
        self._b_lr_gpu: mx.array | None = None
        self._workspace_budget_bytes = budget
        self._scf_slab_size = scf_slab_size
        self._lr_slab_size = lr_slab_size
        self._max_slab_size = max(scf_slab_size, lr_slab_size)
        self._exchange_mpp = mpp
        self._rounding_bytes = rounding_bytes
        self._closed = False

        self._owned_persistent_bytes = 0
        self._peak_live_bytes = 0
        self._m_sym_buf: np.ndarray | None = None
        self._m_f32_stage: np.ndarray | None = None
        self._slab_f32_host: np.ndarray | None = None
        self._allocated_channels: list[str] = []

        self._repack_bytes = 0
        self._action_count = 0
        self._scf_slab_visits = 0
        self._lr_slab_visits = 0
        self._j_contractions = 0
        self._k_contractions = 0
        self._klr_contractions = 0

        self._gemm_nn: Callable[[mx.array, mx.array], mx.array] = _gpu_gemm_fp32_nn
        self._gemm_nt: Callable[[mx.array, mx.array], mx.array] = _gpu_gemm_fp32_nt

        # Resident uploads briefly hold a host staging copy. They precede
        # slab work and the long-range upload follows the full-range upload.
        lr_res_bytes = lr_fp32 if lr_is_resident else 0
        staging = max(2 * scf_res_bytes, scf_res_bytes + 2 * lr_res_bytes)
        if staging:
            planned_active = max(planned_active, staging + ao_f64 + rounding_bytes)
        _admission.admit(additional_bytes=planned_active)
        cache_cap = min(_DEFAULT_METAL_CACHE_CAP_BYTES, max(0, budget - planned_active))
        self._cache_scope = bounded_qc_cache(cache_cap)
        self._cache_scope.__enter__()

    @property
    def is_closed(self) -> bool:
        """Return whether the executor has released its workspace."""

        return self._closed

    @property
    def live_owned_bytes(self) -> int:
        """Return bytes currently owned by resident tensors and reusable host scratch."""

        return self._owned_persistent_bytes

    @property
    def telemetry(self) -> ResponseTelemetry:
        """Return an immutable snapshot of memory and slab-traversal counters."""

        return ResponseTelemetry(
            workspace_budget_bytes=self._workspace_budget_bytes,
            peak_live_bytes=self._peak_live_bytes,
            live_owned_bytes=self._owned_persistent_bytes,
            scf_is_resident=self._scf_is_resident,
            lr_is_resident=self._lr_is_resident,
            scf_slab_size=self._scf_slab_size,
            lr_slab_size=self._lr_slab_size,
            repack_bytes=self._repack_bytes,
            action_count=self._action_count,
            scf_slab_visits=self._scf_slab_visits,
            lr_slab_visits=self._lr_slab_visits,
            j_contractions=self._j_contractions,
            k_contractions=self._k_contractions,
            klr_contractions=self._klr_contractions,
            allocated_channels=tuple(self._allocated_channels),
            backend_used="mlx_fp32",
        )

    def close(self) -> None:
        """Release all host and Metal references and restore the MLX cache limit."""

        if self._closed:
            return
        try:
            self._closed = True
            self._b_scf = None
            self._b_lr = None
            self._b_scf_gpu = None
            self._b_lr_gpu = None
            self._m_sym_buf = None
            self._m_f32_stage = None
            self._slab_f32_host = None
            self._owned_persistent_bytes = 0
        finally:
            self._cache_scope.__exit__(None, None, None)

    def __enter__(self) -> RIMetalFP32ResponseExecutor:
        if self._closed:
            msg = "cannot enter a closed RIMetalFP32ResponseExecutor"
            raise RuntimeError(msg)
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _record_live(self, live_bytes: int) -> None:
        if live_bytes > self._peak_live_bytes:
            self._peak_live_bytes = live_bytes

    def _alloc_host_owned(
        self,
        shape: int | tuple[int, ...],
        dtype: np.dtype[np.floating],
        *,
        out_bytes: int,
    ) -> np.ndarray:
        n_elem = shape if isinstance(shape, int) else math.prod(shape)
        add_bytes = int(dtype.itemsize) * int(n_elem)
        projected = self._owned_persistent_bytes + add_bytes + out_bytes
        if projected > self._workspace_budget_bytes:
            msg = (
                f"simultaneous response workspace ({projected} bytes) would exceed "
                f"workspace_budget_bytes ({self._workspace_budget_bytes})"
            )
            raise ValueError(msg)
        buf = np.empty(shape, dtype=dtype)
        self._owned_persistent_bytes += int(buf.nbytes)
        self._record_live(self._owned_persistent_bytes + out_bytes)
        return buf

    def _release_host_scratch(self) -> None:
        for attr in ("_m_sym_buf", "_m_f32_stage", "_slab_f32_host"):
            buf = getattr(self, attr)
            if buf is not None:
                self._owned_persistent_bytes -= int(buf.nbytes)
                setattr(self, attr, None)

    def _ensure_m_sym_buf(self, *, out_bytes: int) -> np.ndarray:
        if self._m_sym_buf is None:
            self._m_sym_buf = self._alloc_host_owned(
                (self._n_ao, self._n_ao), np.dtype(np.float64), out_bytes=out_bytes
            )
        return self._m_sym_buf

    def _ensure_m_f32_stage(self, *, out_bytes: int) -> np.ndarray:
        if self._m_f32_stage is None:
            self._m_f32_stage = self._alloc_host_owned(
                (self._n_ao, self._n_ao), np.dtype(np.float32), out_bytes=out_bytes
            )
        return self._m_f32_stage

    def _ensure_slab_f32_host(self, *, out_bytes: int) -> np.ndarray:
        if self._slab_f32_host is None:
            n_elems = max(1, self._max_slab_size) * self._n_ao * self._n_ao
            self._slab_f32_host = self._alloc_host_owned(
                n_elems, np.dtype(np.float32), out_bytes=out_bytes
            )
        return self._slab_f32_host

    def _fill_m_sym(self, raw_m: np.ndarray, *, out_bytes: int) -> np.ndarray:
        buf = self._ensure_m_sym_buf(out_bytes=out_bytes)
        np.copyto(buf, raw_m, casting="unsafe")
        buf += raw_m.T
        buf *= 0.5
        return buf

    def _ensure_resident_gpu(self, *, is_lr: bool, out_bytes: int) -> mx.array:
        existing = self._b_lr_gpu if is_lr else self._b_scf_gpu
        if existing is not None:
            return existing
        src = self._b_lr if is_lr else self._b_scf
        assert src is not None
        n_aux = self._n_aux_lr if is_lr else self._n_aux
        tensor_fp32_bytes = 4 * n_aux * self._n_ao * self._n_ao
        array_budget = self._workspace_budget_bytes - self._rounding_bytes
        if self._owned_persistent_bytes + 2 * tensor_fp32_bytes + out_bytes > array_budget:
            self._release_host_scratch()
        if (
            not is_lr
            and self._b_lr_gpu is not None
            and self._owned_persistent_bytes + 2 * tensor_fp32_bytes + out_bytes
            > array_budget
        ):
            lr_bytes = 4 * self._n_aux_lr * self._n_ao * self._n_ao
            self._b_lr_gpu = None
            self._owned_persistent_bytes -= lr_bytes
        upload_peak = self._owned_persistent_bytes + 2 * tensor_fp32_bytes + out_bytes
        if upload_peak > array_budget:
            msg = (
                f"resident FP32 upload staging ({upload_peak + self._rounding_bytes} bytes) "
                f"would exceed workspace_budget_bytes ({self._workspace_budget_bytes})"
            )
            raise ValueError(msg)
        self._record_live(upload_peak)
        tmp_f32 = np.ascontiguousarray(src, dtype=np.float32)
        gpu_arr = mx.array(tmp_f32, dtype=mx.float32)
        mx.eval(gpu_arr)
        del tmp_f32
        self._owned_persistent_bytes += tensor_fp32_bytes
        self._repack_bytes += tensor_fp32_bytes
        self._record_live(self._owned_persistent_bytes + out_bytes)
        if is_lr:
            self._b_lr_gpu = gpu_arr
        else:
            self._b_scf_gpu = gpu_arr
        return gpu_arr

    def _get_slab_gpu(self, *, is_lr: bool, p0: int, p1: int, out_bytes: int) -> mx.array:
        resident = self._lr_is_resident if is_lr else self._scf_is_resident
        if resident:
            gpu_src = self._b_lr_gpu if is_lr else self._b_scf_gpu
            assert gpu_src is not None
            n_total = self._n_aux_lr if is_lr else self._n_aux
            if p0 == 0 and p1 == n_total:
                return gpu_src
            return gpu_src[p0:p1]

        src = self._b_lr if is_lr else self._b_scf
        assert src is not None
        bp = p1 - p0
        n_ao = self._n_ao
        host_buf = self._ensure_slab_f32_host(out_bytes=out_bytes)
        stage_view = host_buf[: bp * n_ao * n_ao].reshape(bp, n_ao, n_ao)
        np.copyto(stage_view, src[p0:p1], casting="unsafe")
        b_blk = mx.array(stage_view, dtype=mx.float32)
        mx.eval(b_blk)
        self._repack_bytes += int(stage_view.nbytes)
        return b_blk

    def _release_product_buffers(self) -> None:
        """Wait until Metal has released the temporaries of a finished product.

        ``mx.eval`` returns when the result is ready, which can be before the
        command buffer drops its temporaries. The next product would then
        allocate on top of them. Only the MPP route plans with exact copies, so
        other routes skip the wait.
        """

        if self._exchange_mpp:
            mx.synchronize(mx.default_stream(mx.gpu))

    def _contract_exchange_slab(
        self,
        b_blk: mx.array,
        m_exch_gpu: mx.array,
        scale: float,
        out_ao: np.ndarray,
        decode_buf: np.ndarray,
        *,
        symmetric: bool,
        is_lr: bool,
        base_live_bytes: int,
    ) -> None:
        bp = int(b_blk.shape[0])
        n_ao = self._n_ao
        ao_f32 = 4 * n_ao * n_ao
        b_2d = mx.reshape(b_blk, (bp * n_ao, n_ao))
        bm_2d = (
            self._gemm_nt(b_2d, m_exch_gpu)
            if symmetric
            else self._gemm_nn(b_2d, m_exch_gpu)
        )
        bm_t = mx.reshape(
            mx.contiguous(mx.transpose(mx.reshape(bm_2d, (bp, n_ao, n_ao)), (1, 0, 2))),
            (n_ao, bp * n_ao),
        )
        mx.eval(bm_t)
        del bm_2d
        self._release_product_buffers()
        k_blk = self._gemm_nn(bm_t, b_2d)
        mx.eval(k_blk)
        slab_bytes = _exchange_slab_bytes(n_ao, bp, mpp=self._exchange_mpp)
        self._record_live(base_live_bytes + slab_bytes + 2 * ao_f32)
        np.copyto(decode_buf, np.asarray(k_blk, dtype=np.float32), casting="unsafe")
        del b_2d, bm_t, k_blk
        self._release_product_buffers()
        decode_buf *= scale
        out_ao += decode_buf
        if is_lr:
            self._klr_contractions += 1
        else:
            self._k_contractions += 1

    def apply(
        self,
        matrix_ao: np.ndarray,
        *,
        symmetric: bool,
        c_j: float = 0.0,
        c_k: float = 0.0,
        c_klr: float = 0.0,
    ) -> np.ndarray:
        """Accumulate ``c_j * J + c_k * K + c_klr * K_lr`` on Metal FP32.

        When ``symmetric`` is ``True``, ``matrix_ao`` is symmetrized as
        ``M = 0.5 * (matrix_ao + matrix_ao.T)`` for all terms and the float64
        output is symmetrized. When ``symmetric`` is ``False``, Coulomb
        contracts ``0.5 * (matrix_ao + matrix_ao.T)`` while full and long-range
        exchange contract the nonsymmetric ``matrix_ao`` directly.
        """

        if self._closed:
            msg = "cannot call apply() on a closed RIMetalFP32ResponseExecutor"
            raise RuntimeError(msg)
        if not isinstance(symmetric, bool):
            msg = f"symmetric must be a bool, got {symmetric!r}"
            raise ValueError(msg)
        w_j = _require_finite_weight(c_j, "c_j")
        w_k = _require_finite_weight(c_k, "c_k")
        w_klr = _require_finite_weight(c_klr, "c_klr")
        if w_klr != 0.0 and not self._has_b_lr:
            msg = "c_klr is nonzero, pass b_lr to RIMetalFP32ResponseExecutor or set c_klr=0.0"
            raise ValueError(msg)

        raw_m = _validate_ao_perturbation(matrix_ao, self._n_ao, "matrix_ao")
        n_ao = self._n_ao
        n_ao2 = n_ao * n_ao
        ao_f32 = 4 * n_ao2
        out_bytes = 8 * n_ao2
        if self._owned_persistent_bytes + out_bytes > self._workspace_budget_bytes:
            msg = (
                f"output allocation ({self._owned_persistent_bytes + out_bytes} bytes) "
                f"exceeds workspace_budget_bytes ({self._workspace_budget_bytes})"
            )
            raise ValueError(msg)
        out_ao = np.zeros((n_ao, n_ao), dtype=np.float64)
        self._record_live(self._owned_persistent_bytes + out_bytes)
        self._action_count += 1

        if (w_j == 0.0 and w_k == 0.0 and w_klr == 0.0) or not bool(np.any(raw_m)):
            return out_ao

        j_scale = 0.0
        if symmetric or w_j != 0.0:
            m_sym = self._fill_m_sym(raw_m, out_bytes=out_bytes)
            j_scale = float(np.max(np.abs(m_sym)))

        k_scale = 0.0
        if w_k != 0.0 or w_klr != 0.0:
            if symmetric:
                k_scale = j_scale
            elif raw_m.dtype in (np.float64, np.float32):
                k_scale = float(np.max(np.abs(raw_m)))
            else:
                k_scale = float(np.max(np.abs(raw_m.astype(np.float64, copy=False))))

        need_j = (w_j != 0.0) and (self._n_aux > 0) and (j_scale > 0.0)
        need_k = (w_k != 0.0) and (self._n_aux > 0) and (k_scale > 0.0)
        need_klr = (w_klr != 0.0) and (self._n_aux_lr > 0) and (k_scale > 0.0)
        if not (need_j or need_k or need_klr):
            return out_ao

        if need_j and "coulomb" not in self._allocated_channels:
            self._allocated_channels.append("coulomb")
        if (need_k or need_klr) and "exchange" not in self._allocated_channels:
            self._allocated_channels.append("exchange")

        with mx.stream(mx.gpu):
            if (need_j or need_k) and self._scf_is_resident:
                self._ensure_resident_gpu(is_lr=False, out_bytes=out_bytes)
            if need_klr and self._lr_is_resident:
                self._ensure_resident_gpu(is_lr=True, out_bytes=out_bytes)

            if (symmetric or need_j) and self._m_sym_buf is None:
                self._fill_m_sym(raw_m, out_bytes=out_bytes)

            decode_buf = self._ensure_m_sym_buf(out_bytes=out_bytes)
            stage_f32 = self._ensure_m_f32_stage(out_bytes=out_bytes)

            m_row_gpu: mx.array | None = None
            m_exch_gpu: mx.array | None = None
            m_gpu_bytes = 0

            if need_k or need_klr:
                if symmetric:
                    decode_buf /= k_scale
                    np.copyto(stage_f32, decode_buf, casting="unsafe")
                    m_exch_gpu = mx.array(stage_f32, dtype=mx.float32)
                    mx.eval(m_exch_gpu)
                    m_gpu_bytes = ao_f32
                    if need_j:
                        m_row_gpu = mx.reshape(m_exch_gpu, (1, n_ao2))
                        j_scale = k_scale
                else:
                    if need_j:
                        decode_buf /= j_scale
                        np.copyto(stage_f32, decode_buf, casting="unsafe")
                        m_row_gpu = mx.reshape(mx.array(stage_f32, dtype=mx.float32), (1, n_ao2))
                        mx.eval(m_row_gpu)
                        m_gpu_bytes += ao_f32
                    np.copyto(decode_buf, raw_m, casting="unsafe")
                    decode_buf /= k_scale
                    np.copyto(stage_f32, decode_buf, casting="unsafe")
                    m_exch_gpu = mx.array(stage_f32, dtype=mx.float32)
                    mx.eval(m_exch_gpu)
                    m_gpu_bytes += ao_f32
            elif need_j:
                decode_buf /= j_scale
                np.copyto(stage_f32, decode_buf, casting="unsafe")
                m_row_gpu = mx.reshape(mx.array(stage_f32, dtype=mx.float32), (1, n_ao2))
                mx.eval(m_row_gpu)
                m_gpu_bytes = ao_f32

            if need_j or need_k:
                step = self._scf_slab_size
                for p0 in range(0, self._n_aux, step):
                    p1 = min(self._n_aux, p0 + step)
                    bp = p1 - p0
                    b_blk = self._get_slab_gpu(is_lr=False, p0=p0, p1=p1, out_bytes=out_bytes)
                    self._scf_slab_visits += 1
                    base_live = self._owned_persistent_bytes + out_bytes + m_gpu_bytes
                    if need_j:
                        assert m_row_gpu is not None
                        b_flat = mx.reshape(b_blk, (bp, n_ao2))
                        v_q = self._gemm_nt(b_flat, m_row_gpu)
                        v_q_t = mx.contiguous(mx.transpose(v_q))
                        j_blk = self._gemm_nn(v_q_t, b_flat)
                        mx.eval(j_blk)
                        self._record_live(base_live + bp * ao_f32 + 8 * bp + 2 * ao_f32)
                        np.copyto(
                            decode_buf,
                            np.asarray(j_blk, dtype=np.float32).reshape(n_ao, n_ao),
                            casting="unsafe",
                        )
                        del b_flat, v_q, v_q_t, j_blk
                        self._release_product_buffers()
                        if self._scf_ao_sym:
                            decode_buf *= w_j * j_scale
                            out_ao += decode_buf
                        else:
                            decode_buf *= 0.5 * w_j * j_scale
                            out_ao += decode_buf
                            out_ao += decode_buf.T
                        self._j_contractions += 1
                    if need_k:
                        assert m_exch_gpu is not None
                        self._contract_exchange_slab(
                            b_blk,
                            m_exch_gpu,
                            w_k * k_scale,
                            out_ao,
                            decode_buf,
                            symmetric=symmetric,
                            is_lr=False,
                            base_live_bytes=base_live,
                        )
                    del b_blk

            if need_klr:
                assert m_exch_gpu is not None
                step_lr = self._lr_slab_size
                for p0 in range(0, self._n_aux_lr, step_lr):
                    p1 = min(self._n_aux_lr, p0 + step_lr)
                    b_lr_blk = self._get_slab_gpu(is_lr=True, p0=p0, p1=p1, out_bytes=out_bytes)
                    self._lr_slab_visits += 1
                    base_live = self._owned_persistent_bytes + out_bytes + m_gpu_bytes
                    self._contract_exchange_slab(
                        b_lr_blk,
                        m_exch_gpu,
                        w_klr * k_scale,
                        out_ao,
                        decode_buf,
                        symmetric=symmetric,
                        is_lr=True,
                        base_live_bytes=base_live,
                    )
                    del b_lr_blk

            del m_row_gpu, m_exch_gpu

        if symmetric:
            np.copyto(decode_buf, out_ao.T)
            out_ao += decode_buf
            out_ao *= 0.5
        return out_ao
