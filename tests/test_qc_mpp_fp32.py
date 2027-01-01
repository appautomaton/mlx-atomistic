"""QC FP32 MPP capability, exactness and stream selection."""

from contextlib import nullcontext
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.qc import _excited_metal, _grad_metal, _mp2_metal, _response_exec, _ump2_metal


@pytest.fixture(autouse=True)
def cold_probe():
    probe = _mp2_metal._supports_mpp_fp32_gpu
    probe.cache_clear()
    yield
    probe.cache_clear()


@pytest.fixture
def simulated_metal(monkeypatch):
    monkeypatch.setattr(_mp2_metal, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(_mp2_metal.platform, "mac_ver", lambda: ("26.0", (), ""))
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(
        mx, "device_info", lambda *_: pytest.fail("queried GPU identity"), raising=False
    )
    monkeypatch.setattr(mx, "stream", lambda dev: nullcontext())
    grants = []
    monkeypatch.setattr(
        _admission, "admit", lambda *, additional_bytes: grants.append(additional_bytes)
    )
    return grants


@pytest.mark.parametrize("bad_rows", [None, 64, 128])
def test_mpp_decision_is_shared_and_checks_every_tile(monkeypatch, simulated_metal, bad_rows):
    launches = []

    def kernel(rows):
        def launch(**kwargs):
            assert simulated_metal and kwargs["stream"] == mx.gpu
            launches.append(rows)
            lhs, rhs, dims = kwargs["inputs"]
            assert dims.tolist() == [rows, 64, 64, 0, 0, 0, 0, 0]
            result = np.asarray(lhs) @ np.asarray(rhs).T
            if rows == bad_rows:
                result[-1, -1] = 64.0
            return (mx.array(result),)

        return launch

    monkeypatch.setattr(_mp2_metal, "_mpp_fp32_kernel", kernel)
    assert not _mp2_metal._supports_mpp_fp32()  # Outer CPU default must stay cold.
    assert not launches and not simulated_metal
    expected = bad_rows is None
    assert _grad_metal._supports_mpp_fp32_gpu() is expected
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))
    assert _ump2_metal._supports_mpp_fp32() is expected
    assert _excited_metal._supports_mpp_fp32() is expected
    assert _response_exec._exchange_uses_mpp(65) is expected
    assert launches == ([64] if bad_rows == 64 else [64, 128])
    assert len(simulated_metal) == 1 and 80 << 10 < simulated_metal[0] < 1 << 20

    if not expected:
        # A precise alternative stays usable. Never fall through to TF32.
        a = mx.ones((64, 64))
        monkeypatch.setattr(_grad_metal, "_gpu_matmul_uses_tf32", lambda: False)
        assert _grad_metal._gpu_matmul_fp32_nt(a, a)[0, 0].item() == 64.0
        monkeypatch.setattr(_grad_metal, "_gpu_matmul_uses_tf32", lambda: True)
        monkeypatch.setattr(_grad_metal, "_gpu_block_mm_is_exact_fp32", lambda: False)
        with pytest.raises(RuntimeError, match="MLX_ENABLE_TF32=0"):
            _grad_metal._gpu_matmul_fp32_nt(a, a)


@pytest.mark.parametrize(("available", "major"), [(False, "26"), (True, "15"), (True, "")])
def test_mpp_unavailable_stays_cold(monkeypatch, simulated_metal, available, major):
    monkeypatch.setattr(mx.metal, "is_available", lambda: available)
    monkeypatch.setattr(_mp2_metal.platform, "mac_ver", lambda: (major, (), ""))
    assert not _mp2_metal._supports_mpp_fp32_gpu()
    assert not simulated_metal


def test_mpp_probe_propagates_admission_and_execution_failures(monkeypatch, simulated_metal):
    def deny(**_):
        raise MemoryError("denied")

    def fail(_):
        raise RuntimeError("command buffer failed")

    monkeypatch.setattr(_mp2_metal, "_mpp_fp32_kernel", fail)
    with monkeypatch.context() as patch:
        patch.setattr(_admission, "admit", deny)
        with pytest.raises(MemoryError, match="denied"):
            _mp2_metal._supports_mpp_fp32_gpu()
    with pytest.raises(RuntimeError, match="command buffer failed"):
        _mp2_metal._supports_mpp_fp32_gpu()
    assert len(simulated_metal) == 1


@pytest.mark.gpu
def test_mpp_fp32_real_tiles_under_cpu_default(monkeypatch):
    """Evaluate both real production tiles with a dot that TF32 rounds to 128."""
    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    launches = []
    kernel = _mp2_metal._mpp_fp32_kernel

    def observe(rows):
        def launch(**kwargs):
            assert mx.default_device() == mx.gpu and kwargs["stream"] == mx.gpu
            launches.append(rows)
            return kernel(rows)(**kwargs)

        return launch

    for module in (_mp2_metal, _ump2_metal, _excited_metal):
        monkeypatch.setattr(module, "_mpp_fp32_kernel", observe)
    with mx.stream(mx.cpu):
        assert not _mp2_metal._supports_mpp_fp32()
        if not _response_exec._exchange_uses_mpp(65):
            pytest.skip("Exact FP32 Metal 4 MPP unavailable")
        assert launches == [64, 128]
        with mx.stream(mx.gpu):
            rhs = mx.ones((64, 128), dtype=mx.float32)
            for rows, product in (
                (64, _ump2_metal._gpu_gemm_fp32_nt),
                (128, _excited_metal.gpu_matmul_nt_fp32),
            ):
                lhs = mx.full((rows, 128), 1.0 + 2.0**-12, dtype=mx.float32)
                result = product(lhs, rhs)
                mx.eval(result)
                np.testing.assert_array_equal(np.asarray(result), 128.03125)
        assert launches == [64, 128, 64, 128]
        assert not _mp2_metal._supports_mpp_fp32()
