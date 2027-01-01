"""CPU dispatch, capacity and signed accumulator proof gates."""

import itertools
import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic._ozaki import gemm
from mlx_atomistic._ozaki.policy import (
    HEADROOM,
    MODULI,
    SLAB_K,
    Hardware,
    blas_provider,
    choose_prefix,
    max_safe_k,
    metal_rejection,
    validate_shape,
    workspace_bytes,
)

_HOST = Hardware("darwin", True, True, 27, 32 << 30)


def test_import_and_cpu_product_do_not_initialize_mlx():
    code = """
import sys
import numpy as np
from mlx_atomistic._ozaki import gemm
a = np.ones((2, 2))
for mode in ('ordinary', 'certified'):
    assert (gemm(a, a, precision=mode) == 2).all()
assert 'mlx.core' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=15)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"system": "linux"}, "non-Apple host"),
        ({"gpu_stream": False}, "CPU stream"),
        ({"metal": False}, "Metal 4 unavailable"),
        ({"macos_major": 15}, "Metal 4 unavailable"),
        ({"recommended_bytes": None}, "unknown memory budget"),
        ({"recommended_bytes": 1024}, "workspace limit"),
        ({}, "Metal execution not validated"),
    ],
)
def test_g0_conservative_hardware_dispatch(changes, reason):
    assert metal_rejection(replace(_HOST, **changes), 1024, 1024, 1024) == reason


def test_g0_shape_and_scratch_limits():
    assert metal_rejection(_HOST, 64, 64, 8192) == "small product"
    assert metal_rejection(_HOST, 65536, 65536, 64) == "index range"
    assert metal_rejection(_HOST, 1024, 1024, 1024, workspace=0) == "workspace limit"
    assert workspace_bytes(1024, 1024, 1024, 16) == 68 << 20
    assert workspace_bytes(9, 7, SLAB_K + 1, 22) == workspace_bytes(9, 7, SLAB_K, 22)
    with pytest.raises(OverflowError):
        validate_shape(2**32, 2**32, 1, 8)
    with pytest.raises(ValueError):
        validate_shape(-1, 1, 2, 8)
    with pytest.raises(ValueError):
        workspace_bytes(3, 4, 5, 17)


def test_g0_cpu_blas_views_and_promotion():
    x = np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::-2]
    y = np.broadcast_to(np.array([1.25, 3.5]), (3, 2))
    for backend in ("auto", "cpu"):
        result, info = gemm(x, y, backend=backend, return_info=True)
        assert info.route == "blas"
        assert info.blas == blas_provider()
        assert result.dtype == np.float64
        np.testing.assert_array_equal(result, x.astype(np.float64) @ y)
    assert info.reason == "explicit CPU"


@pytest.mark.parametrize("name", ["accelerate", "openblas"])
def test_g0_report_actual_provider(monkeypatch, name):
    config = {"Build Dependencies": {"blas": {"name": name}}}
    monkeypatch.setattr(np.__config__, "CONFIG", config, raising=False)
    assert blas_provider() == name


@pytest.mark.parametrize(("m", "k", "n"), [(0, 4, 2), (4, 0, 2), (2, 4, 0)])
def test_g0_empty_rectangles(m, k, n):
    result, info = gemm(np.empty((m, k)), np.empty((k, n), np.complex64), return_info=True)
    assert info.route == "empty"
    assert result.dtype == np.complex128
    np.testing.assert_array_equal(result, np.zeros((m, n), np.complex128))


def test_g0_bad_requests_fail_before_arithmetic():
    x = np.ones((2, 2))
    with pytest.raises(RuntimeError, match="GPU"):
        gemm(x, x, backend="gpu")
    for kwargs in (
        {"workspace": -1},
        {"workspace": True},
        {"op_b": "X"},
        {"precision": "low"},
        {"backend": "X"},
    ):
        with pytest.raises(ValueError):
            gemm(x, x, **kwargs)
    with pytest.raises(ValueError, match="dimensions"):
        gemm(x, x[:1])
    with pytest.raises(ValueError, match="two-dimensional"):
        gemm(x[0], x)
    with pytest.raises(TypeError):
        gemm(x.astype(int), x)
    for stride in (1, 64, -64):
        unsafe = np.lib.stride_tricks.as_strided(x, (2, 2), (stride, 8))
        with pytest.raises(ValueError, match="stride"):
            gemm(unsafe, x)


def test_prefix_budgets_and_escalation():
    assert len(MODULI) == 22
    assert all(math.gcd(x, y) == 1 for x, y in itertools.combinations(MODULI, 2))
    assert HEADROOM == {7: 54, 8: 62, 14: 108, 16: 124, 18: 139, 20: 153, 22: 168}
    assert choose_prefix(1, 1, 1) == 16
    assert choose_prefix(53, 53, 4, allow_14=True) == 14
    assert choose_prefix(53, 53, 5, allow_14=True) == 16
    for prefix, following in ((16, 18), (18, 20), (20, 22), (22, None)):
        bits = HEADROOM[prefix] - 53 - 16
        assert choose_prefix(bits, 53, SLAB_K) == prefix
        assert choose_prefix(bits, 53, SLAB_K + 1) == following


@pytest.mark.parametrize("modulus", MODULI)
def test_g3_sharp_int32_bound(modulus):
    bound = max_safe_k(modulus)
    product = (modulus // 2) ** 2
    limit = 2**31 - 1
    assert (bound - 1) * product < bound * product <= limit < (bound + 1) * product
    assert bound >= SLAB_K
    if modulus == 256:
        assert bound == 131_071
        assert (bound + 1) * product == 2**31
    if modulus == 255:
        assert bound == 133_144


def test_lazy_int8_pipeline_selection_preserves_inputs_and_real_failures(monkeypatch):
    """Only a rejected cooperative pipeline may retry, once, on the other GPU kernel."""
    import mlx.core as mx

    from mlx_atomistic._ozaki import metal

    events = []
    pending = object()
    error = (
        "[metal::Device] Unable to load kernel custom_kernel_ozaki_tile_int8_t_int8_t_int32_t\n"
        "error: unsupported deferred-static-alloca-size function body in cooperative_tensor"
    )

    def mpp(**kwargs):
        events.append(("mpp", kwargs))
        return (pending,)

    def portable(spec):
        assert spec == metal.portable_product(metal.TILE)

        def run(**kwargs):
            events.append(("portable", kwargs))
            return ("integer result",)

        return run

    def evaluate(value):
        assert value is pending
        events.append("eval")
        raise RuntimeError(error)

    monkeypatch.setattr(mx, "eval", evaluate)
    monkeypatch.setattr(metal, "kernel", portable)
    launch = metal._int8_launch(metal.TILE, mpp)
    first, second = {"inputs": [1], "stream": mx.gpu}, {"inputs": [2], "stream": mx.gpu}
    assert launch(**first) == launch(**second) == ("integer result",)
    assert events == [("mpp", first), "eval", ("portable", first), ("portable", second)]

    for message in (error.replace("ozaki_tile", "ozaki_pack"), "command buffer failed"):
        events.clear()
        error = message
        with pytest.raises(RuntimeError) as exc:
            metal._int8_launch(metal.TILE, mpp)(**first)
        assert str(exc.value) == message
        assert events == [("mpp", first), "eval"]

    events.clear()
    monkeypatch.setattr(mx, "eval", lambda *_: events.append("eval"))
    launch = metal._int8_launch(metal.TILE, mpp)
    assert launch(**first) == launch(**second) == (pending,)
    assert events == [("mpp", first), "eval", ("mpp", second)]
