"""Precision and working-set checks for ADC(2) self-energy contractions."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.qc import _excited_metal as kernels
from tests.helpers.metal import metal_device


@pytest.mark.parametrize(("rows", "width"), [(5, 256), (77, 320)])
@pytest.mark.parametrize("count_tail", [(0, -1), (0, 0), (0, 1), (1, 0), (3, 13)])
def test_self_energy_product_tiles_have_an_unpadded_tail(monkeypatch, rows, width, count_tail):
    count, extra = count_tail
    k = (1 + count) * width + extra
    rng = np.random.default_rng(184)
    a, b = rng.normal(size=(2, rows, k)).astype(np.float32)
    shapes = []

    def product(left, right):
        assert left.shape == right.shape
        shapes.append(left.shape)
        return mx.matmul(left, mx.swapaxes(right, -1, -2))

    monkeypatch.setattr(kernels, "gpu_matmul_nt_fp32", product)
    actual = kernels._self_energy_product(mx.array(a), mx.array(b))
    np.testing.assert_allclose(np.asarray(actual), a.astype(float) @ b.T, atol=4e-4, rtol=1e-5)
    full, tail = divmod(k, width)
    expected = (
        [(rows, k)] if k <= width else [(full, rows, width)] + ([(rows, tail)] if tail else [])
    )
    assert shapes == expected
    assert sum(s[0] * s[1] ** 2 for s in shapes if len(s) == 3) <= a.size // 4


@pytest.mark.gpu
def test_long_self_energy_keeps_small_same_sign_products(monkeypatch):
    # One large term per row followed by many products below half its FP32 ULP.
    # Include the last partial tile and check the entire off-diagonal matrix.
    rows, k = 13, 262_157
    rng = np.random.default_rng(341)
    a = rng.uniform(0.5, 1.0, (rows, k)).astype(np.float32) * 2**-12
    a[:, 0] = 1.0
    b = -a * np.linspace(0.8, 1.2, rows, dtype=np.float32)[:, None]
    reference = a.astype(np.float64) @ b.astype(np.float64).T
    with metal_device(monkeypatch):
        result = kernels._self_energy_product(mx.array(a), mx.array(b))
        mx.eval(result)
        mx.synchronize()
        np.testing.assert_allclose(np.asarray(result), reference, atol=2e-5, rtol=0)


@pytest.mark.gpu
def test_metal_self_energy_uses_both_reductions_including_last_slab(monkeypatch):
    """Compare the actual MP2 self-energy matrices to direct float64 contractions."""
    no, nv, aux = 5, 71, 13
    rng = np.random.default_rng(2026)
    oo = np.zeros((aux, no, no))
    vv = np.zeros((aux, nv, nv))
    ov = rng.standard_normal((aux, no, nv)) * 0.01
    occupied, virtual = -np.linspace(0.2, 0.9, no), np.linspace(0.1, 1.7, nv)
    gap = occupied[:, None] - virtual[None, :]
    g = np.einsum("pia,pjb->ijab", ov, ov)
    t = g / (gap[:, None, :, None] + gap[None, :, None, :])
    t = 2 * t - t.swapaxes(2, 3)
    ref_oo = -0.5 * np.einsum("ikcd,jkcd->ij", t, g)
    ref_vv = -0.5 * np.einsum("klac,klbc->ab", t, g)
    lengths = []
    original = kernels._self_energy_product

    def measure(a, b):
        lengths.append(a.shape)
        return original(a, b)

    monkeypatch.setattr(kernels, "_self_energy_product", measure)
    monkeypatch.setattr(kernels, "_ADC2_SLAB_CAP_BYTES", 2 * 4 * no * nv**2)
    eye = np.eye(no + nv)
    with (
        metal_device(monkeypatch),
        kernels.ClosedShellADC2MetalOps(
            eye[:, :no], eye[:, no:], occupied, virtual, oo, ov, vv, is_singlet=True
        ) as op,
    ):
        _, actual_oo, actual_vv = op.precompute_mp2_and_self_energies()
        mx.synchronize()
    assert lengths == [
        shape for slab in (2, 2, 1) for shape in ((no, slab * nv**2), (nv, slab * no * nv))
    ]
    np.testing.assert_allclose(actual_oo, ref_oo + ref_oo.T, atol=1e-8, rtol=2e-6)
    np.testing.assert_allclose(actual_vv, ref_vv + ref_vv.T, atol=1e-8, rtol=2e-6)
