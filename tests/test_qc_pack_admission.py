"""Small CPU-only structural admission checks for RI-MP2 and RI-UMP2 pack boundaries."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, qc
from mlx_atomistic._ozaki import GemmInfo
from mlx_atomistic._ozaki.policy import MAX_WORKSPACE, SLAB_K, Hardware
from mlx_atomistic.qc import _dispatch, _mp2_metal, _ump2_metal, mp2, ump2

_HOST = Hardware("darwin", True, True, 26, 32 << 30)
_SMALL_OZ = {"block_size": 1, "ozaki_min_dim": 0, "ozaki_min_ops": 0}


class _Buf:
    def __init__(self, nbytes: int, shape: tuple[int, ...] = ()) -> None:
        self.nbytes, self.shape = int(nbytes), shape


def _ri(n_ao: int = 5, n_aux: int = 8, n_electrons: int = 4) -> qc.RIIntegrals:
    # Keep the repulsion small next to the orbital gap for any n_aux, so that SCF converges.
    scale = 0.05 * np.sqrt(8 / n_aux)
    raw = scale * np.random.default_rng(7).standard_normal((n_aux, n_ao, n_ao))
    b_sym = np.ascontiguousarray(0.5 * (raw + raw.transpose(0, 2, 1)), dtype=np.float64)
    return qc.RIIntegrals(
        np.eye(n_ao), np.diag(np.linspace(-1.5, 1.2, n_ao)), np.zeros((n_ao, n_ao)),
        b_sym, 0.0, n_electrons, b_tensor_mp2=b_sym,
    )


@pytest.fixture
def calls(monkeypatch):
    seen: list[int] = []

    def record(p=0, *, additional_bytes=0, **k):
        seen.append(additional_bytes)
        return 1 << 30

    monkeypatch.setattr(_admission, "admit", record)
    return seen


def test_ozaki_pack_charges_actual_stripe_once_not_cap(monkeypatch, calls):
    def fake_pack(b_2d, *, padded_m, depth, planes, column=False):
        m, k = b_2d.shape
        shape = (planes, depth, padded_m) if column else (planes, padded_m, depth)
        return _mp2_metal._PackedOzakiBlock(
            _Buf(planes * padded_m * depth, shape), _Buf(4 * padded_m, (padded_m,)),
            m, padded_m, 40, planes, 8 * m * k + 12 * m,
        )

    for mod in (_mp2_metal, _ump2_metal):
        monkeypatch.setattr(mod.mx, "stream", lambda _dev: nullcontext())
        monkeypatch.setattr(mod.mx, "eval", lambda *args: None)
        monkeypatch.setattr(mod, "_split_f64_to_df_gpu", lambda a: _Buf(8 * a.size))
        monkeypatch.setattr(mod, "_pack_ozaki_block", fake_pack)
        monkeypatch.setattr(mod._ozaki_metal, "kernel", lambda _n: lambda **kw: (_Buf(64),))
        monkeypatch.setattr(mod, "_sum_partials_host", lambda _p: (-0.01, -0.005))
    monkeypatch.setattr(_mp2_metal, "_transpose_ozaki_planes", lambda lhs: _Buf(lhs.nbytes))
    monkeypatch.setattr(_mp2_metal, "_dispatch_mp2_reduce", lambda *a, **k: _Buf(64))
    monkeypatch.setattr(_ump2_metal, "_dispatch_ump2_os_reduce", lambda *a, **k: _Buf(64))

    b_iap, eps_o, eps_v = np.ones((6, 4, 64)), np.full(6, -0.5), np.full(4, 0.5)
    kw = {"target_prefix": 18, "workspace": MAX_WORKSPACE, "min_dim": 0, "min_ops": 0}
    _mp2_metal.run_rimp2_ozaki_metal(b_iap, eps_o, eps_v, block_size=2, host=_HOST, **kw)
    _mp2_metal.run_rimp2_ozaki_metal(
        b_iap, eps_o, eps_v, block_size=2, host=_HOST, _pack_cap_bytes=1, **kw
    )
    _ump2_metal.run_riump2_os_ozaki_metal(
        b_iap[:4], b_iap[:2], eps_o[:4], eps_v, eps_o[:2], eps_v,
        block_a=2, block_b=2, host=_HOST, **kw,
    )
    blk_ret = 18 * 64 * 64 + 4 * 64
    assert len(calls) == 3 and 3 * blk_ret < calls[1] < calls[0] < (1 << 20)
    assert 3 * blk_ret < calls[2] < (1 << 20)


def test_fp32_pack_views_outer_cpu_mpp_probe_and_prealloc_denial(monkeypatch, calls):
    active_dev = ["cpu"]
    mpp_dispatches: list[int] = []

    @contextmanager
    def fake_stream(dev):
        assert dev == mx.gpu
        prev, active_dev[0] = active_dev[0], "gpu"
        try:
            yield
        finally:
            active_dev[0] = prev

    def fake_mpp(rm: int):
        def launch(**kw):
            mpp_dispatches.append(rm)
            sh = kw["output_shapes"][0]
            return (_Buf(4 * sh[0] * sh[1], sh),)

        return launch

    for mod in (_mp2_metal, _ump2_metal):
        monkeypatch.setattr(mod.mx, "stream", fake_stream)
        monkeypatch.setattr(mod.mx, "eval", lambda *args: None)
        monkeypatch.setattr(mod, "_split_f64_to_df_gpu", lambda a: _Buf(8 * a.size))
        monkeypatch.setattr(mod, "_sum_partials_host", lambda _p: (-0.01, -0.005))
        monkeypatch.setattr(mod, "_mpp_fp32_kernel", fake_mpp)
    monkeypatch.setattr(_mp2_metal, "_mp2_gpu_matmul_fp32", lambda a, b: _Buf(4 * a.shape[0]))
    monkeypatch.setattr(_ump2_metal, "_gpu_matmul_fp32", lambda a, b: _Buf(4 * a.shape[0]))
    monkeypatch.setattr(_mp2_metal, "_dispatch_mp2_reduce", lambda *a, **k: _Buf(64))
    monkeypatch.setattr(_ump2_metal, "_dispatch_ump2_os_reduce", lambda *a, **k: _Buf(64))

    eps_o, eps_v = np.full(6, -0.5), np.full(4, 0.5)
    gpu_b, host_b = mx.ones((6, 4, 64), dtype=mx.float32), np.ones((6, 4, 64), dtype=np.float64)
    monkeypatch.setattr(
        mx, "default_device", lambda: SimpleNamespace(type=getattr(mx.DeviceType, active_dev[0]))
    )
    monkeypatch.setattr(_mp2_metal, "_supports_mpp_fp32_gpu", lambda: False)
    _mp2_metal.run_rimp2_mlx_fp32(gpu_b, eps_o, eps_v, block_size=2, working_set_bytes=16 << 30)
    _mp2_metal.run_rimp2_mlx_fp32(host_b, eps_o, eps_v, block_size=2, working_set_bytes=16 << 30)
    assert len(calls) == 2 and not mpp_dispatches
    assert 0 < calls[0] < 4 * 6 * 4 * 64 < calls[1] < (1 << 20)

    # Only the inner GPU stream can select the exact FP32 MPP path.
    calls.clear()
    monkeypatch.setattr(_mp2_metal, "_supports_mpp_fp32_gpu", lambda: True)
    assert not _mp2_metal._supports_mpp_fp32()
    _mp2_metal.run_rimp2_mlx_fp32(gpu_b, eps_o, eps_v, block_size=2, working_set_bytes=16 << 30)
    _ump2_metal.run_riump2_os_mlx_fp32(
        gpu_b[:4], host_b[:2], eps_o[:4], eps_v, eps_o[:2], eps_v,
        block_a=2, block_b=2, working_set_bytes=1 << 30,
    )
    assert active_dev[0] == "cpu" and len(calls) == 2 and len(mpp_dispatches) == 8
    assert calls[0] > 3 * (4 * 64 * 64) and calls[1] > 3 * (4 * 64 * 64)

    denied: list[int] = []

    def deny_admit(p=0, *, additional_bytes=0, **k):
        denied.append(additional_bytes)
        raise MemoryError("denied")

    def no_alloc(*_a, **_k):
        pytest.fail("device allocation before admission")

    for mod in (_mp2_metal, _ump2_metal):
        monkeypatch.setattr(mod, "_split_f64_to_df_gpu", no_alloc)
        monkeypatch.setattr(mod.mx, "eval", no_alloc)
    monkeypatch.setattr(mx, "contiguous", no_alloc)
    monkeypatch.setattr(mx, "pad", no_alloc)
    monkeypatch.setattr(_admission, "admit", deny_admit)
    with pytest.raises(MemoryError, match="denied"):
        _mp2_metal.run_rimp2_mlx_fp32(gpu_b, eps_o, eps_v, block_size=2, working_set_bytes=1 << 30)
    with pytest.raises(MemoryError, match="denied"):
        _ump2_metal.run_riump2_os_mlx_fp32(
            gpu_b[:4], host_b[:2], eps_o[:4], eps_v, eps_o[:2], eps_v,
            block_a=2, block_b=2, working_set_bytes=1 << 30,
        )
    assert active_dev[0] == "cpu" and denied == calls


def test_auto_ozaki_refuses_without_silent_cpu_shift(monkeypatch):
    ri = _ri()
    rhf = qc.run_rhf(ri, config=qc.RHFConfig(backend="cpu"))
    uhf = qc.run_uhf(ri, spin=2, config=qc.UHFConfig(backend="cpu"))
    monkeypatch.setattr(_dispatch, "_auto_host", lambda workspace: (_HOST, 24 << 30))
    monkeypatch.setattr(_dispatch, "_MIN_CORRELATION_ROWS", 1)
    for mod in (mp2, ump2):
        monkeypatch.setattr(mod, "bounded_qc_allocator", nullcontext)
    monkeypatch.setattr(_mp2_metal.mx, "stream", lambda _d: pytest.fail("entered GPU stream"))
    monkeypatch.setattr(_ump2_metal.mx, "stream", lambda _d: pytest.fail("entered GPU stream"))
    for solver, scf_res, cfg in (
        (qc.run_rimp2, rhf, qc.RIMP2Config(backend="auto", **_SMALL_OZ)),
        (qc.run_riump2, uhf, qc.RIUMP2Config(backend="auto", **_SMALL_OZ)),
    ):
        seen = [0]

        def deny_pack(p=0, *, additional_bytes=0, _s=seen, **k):
            _s[0] += 1
            if _s[0] == 2:
                raise _admission._Denied("pack denied", shortfall=additional_bytes, reclaimable=0)
            return 1 << 30

        monkeypatch.setattr(_admission, "admit", deny_pack)
        with pytest.raises(MemoryError, match="pack denied"):
            solver(scf_res, ri, config=cfg)


def test_multislab_ozaki_fallback_charges_workspace_once(monkeypatch, calls):
    ri_ms = _ri(n_ao=2, n_aux=SLAB_K + 64, n_electrons=2)
    rhf_ms = qc.run_rhf(ri_ms, config=qc.RHFConfig(backend="cpu"))
    assert rhf_ms.converged
    calls.clear()
    patch = monkeypatch.setattr
    patch(mp2, "ensure_ozaki_available", lambda workspace: _HOST)
    patch(mp2, "bounded_qc_allocator", nullcontext)
    patch(mp2, "_build_b_iap_ozaki", lambda b, co, cv, **k: mp2._build_b_iap(b, co, cv))
    patch(mp2, "qc_gemm", lambda a, b, **k: (np.asarray(a @ b.T), GemmInfo("gpu", "s")))
    qc.run_rimp2(rhf_ms, ri_ms, config=qc.RIMP2Config(backend="ozaki", **_SMALL_OZ))
    assert len(calls) == 2 and 0 < calls[1] < (128 << 20) < MAX_WORKSPACE
