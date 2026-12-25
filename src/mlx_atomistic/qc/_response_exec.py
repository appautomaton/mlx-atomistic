"""Scoped CPU float64 RI Coulomb and exchange linear-response helper."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "RICPUResponseExecutor",
    "ResponseTelemetry",
]

_DEFAULT_RESPONSE_WORKSPACE_BYTES: int = 64 << 20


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


@dataclass(frozen=True)
class ResponseTelemetry:
    """Memory and slab-traversal counters for `RICPUResponseExecutor`."""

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


class RICPUResponseExecutor:
    """Scoped CPU float64 RI Coulomb and exchange executor for CPKS and TDA.

    Borrows contiguous float64 ``b_scf`` and optional ``b_lr`` tensors without
    copying, streams non-contiguous inputs slab-by-slab inside
    ``workspace_budget_bytes``, and reuses one lazily allocated scratch pool
    across repeated calls. Each ``apply`` call traverses ``b_scf`` at most once
    for combined ``(J, K)`` and accumulates directly into a single output
    matrix.
    """

    def __init__(
        self,
        b_scf: np.ndarray,
        b_lr: np.ndarray | None = None,
        *,
        workspace_budget_bytes: int = _DEFAULT_RESPONSE_WORKSPACE_BYTES,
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
            if budget < ao_mat_bytes:
                msg = (
                    f"workspace_budget_bytes ({budget}) is below minimum output matrix size "
                    f"({ao_mat_bytes} bytes) for n_ao={n_ao}"
                )
                raise ValueError(msg)
            scf_slab_size = 0
            lr_slab_size = 0
        else:
            # Reserve 4 * (8 * n_ao^2) for simultaneously live AO matrices:
            # returned out_ao + _stage_ao + _m_sym_buf + optional _m_gen_buf.
            fixed_ao_bytes = 4 * ao_mat_bytes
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
        self._closed = False

        self._owned_persistent_bytes = 0
        self._peak_live_bytes = 0
        self._m_sym_buf: np.ndarray | None = None
        self._m_gen_buf: np.ndarray | None = None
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
        )

    def close(self) -> None:
        """Release all borrowed views and owned scratch buffers deterministically."""

        if self._closed:
            return
        self._closed = True
        self._b_scf = None
        self._b_lr = None
        self._m_sym_buf = None
        self._m_gen_buf = None
        self._stage_ao = None
        self._v_buf = None
        self._work_bm_flat = None
        self._work_bmt_flat = None
        self._slab_repack_buf = None
        self._owned_persistent_bytes = 0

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
        buf = self._m_sym_buf
        np.copyto(buf, arr, casting="unsafe")
        buf += arr.T
        buf *= 0.5
        return buf

    def _prepare_m_general(self, arr: np.ndarray, *, out_bytes: int) -> np.ndarray:
        if arr.dtype == np.float64 and arr.flags.c_contiguous:
            return arr
        if self._m_gen_buf is None:
            self._m_gen_buf = self._alloc_owned((self._n_ao, self._n_ao), out_bytes=out_bytes)
        np.copyto(self._m_gen_buf, arr, casting="unsafe")
        return self._m_gen_buf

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
            if self._v_buf is None:
                self._v_buf = self._alloc_owned(max(1, self._scf_slab_size), out_bytes=out_bytes)
                if "coulomb" not in self._allocated_channels:
                    self._allocated_channels.append("coulomb")
            v_buf = self._v_buf

        if need_k or need_klr:
            stage_ao = self._ensure_stage_ao(out_bytes=out_bytes)
            slab_elems = max(1, self._max_slab_size) * self._n_ao * self._n_ao
            if self._work_bm_flat is None:
                self._work_bm_flat = self._alloc_owned(slab_elems, out_bytes=out_bytes)
                if "exchange" not in self._allocated_channels:
                    self._allocated_channels.append("exchange")
            need_tr = (need_k and not self._scf_ao_sym) or (need_klr and not self._lr_ao_sym)
            if need_tr and self._work_bmt_flat is None:
                self._work_bmt_flat = self._alloc_owned(slab_elems, out_bytes=out_bytes)
            work_bm_flat = self._work_bm_flat
            work_bmt_flat = self._work_bmt_flat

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
