"""Check compact band reductions against the complex128 reference."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.dft import PlaneWaveBasis, RealSpaceGrid, RuntimeObserver
from mlx_atomistic.dft import _rayleigh_metal as metal
from mlx_atomistic.dft._periodic_davidson_subspace import _rayleigh_quotients_float64
from tests.helpers.metal import metal_device


def _basis():
    return PlaneWaveBasis.from_reduced_kpoint(
        RealSpaceGrid((16, 16, 16), (12.0,) * 3),
        5.0, (0.25, 0.125, 0.0), lane_label="complex-rayleigh",
    )


def _quotients(basis, x, hx, observer):
    return _rayleigh_quotients_float64(
        basis._state_from_compact(mx.array(x)),
        basis._state_from_compact(mx.array(hx), kind="hamiltonian_action"),
        observer=observer,
    )


def _oracle(x, hx):
    return np.array([
        np.vdot(a, b).real / np.vdot(a, a).real
        for a, b in zip(x.astype(np.complex128), hx.astype(np.complex128), strict=True)
    ])


def test_cpu_rejects_a_zero_rayleigh_norm():
    basis = _basis()
    x = np.zeros((1, basis.active_count), np.complex64)
    with pytest.raises(ValueError, match="positive norms"):
        _quotients(basis, x, x, None)


@pytest.mark.gpu
def test_metal_rayleigh_keeps_product_sum_and_norm_low_words(monkeypatch):
    with metal_device(monkeypatch):
        basis = _basis()
        n = basis.active_count
        assert n > 256 and n % 256
        rng = np.random.default_rng(73)
        x, hx = (rng.normal(size=(2, 9, n)) + 1j * rng.normal(size=(2, 9, n))).astype(
            np.complex64
        )
        x[:4] = hx[:4] = 0
        x[0, 0], hx[0, 0] = 1j, 3j
        x[1, :2], hx[1, :2] = (1 + 2**-13, 1), (1 - 2**-13, -1)
        x[2, :2], hx[2, 0] = (1, 2**-13), 1
        x[3, [0, 128, -1]], hx[3, [0, 128, -1]] = (1, 1j, 1), (1, 2**-26 * 1j, -1)
        expected = _oracle(x, hx)
        observer = RuntimeObserver()
        transfers = []
        calls = []
        kernel = metal._rayleigh_kernel()
        asarray = np.asarray

        def dispatch(**kwargs):
            assert mx.default_device() == mx.gpu
            assert kwargs["inputs"][0].shape == (9, n)
            assert kwargs["inputs"][0].dtype == mx.complex64
            calls.append(kwargs["grid"])
            return kernel(**kwargs)

        def bridge(value, *args, **kwargs):
            if isinstance(value, mx.array):
                transfers.append(value.shape)
            return asarray(value, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(metal, "_rayleigh_kernel", lambda: dispatch)
            patch.setattr(np, "asarray", bridge)
            # Different row pitches and a non-unit column stride exercise the
            # slices produced by batched actions on differently sized bases.
            padded = mx.array(np.pad(x, ((0, 0), (0, 7))))[:, :n]
            interleaved = mx.array(np.repeat(hx, 2, axis=1))[:, 1::2]
            actual = _quotients(basis, padded, interleaved, observer)
        assert len(calls) == 1 and transfers == [(9, 8)]
        assert actual.dtype == np.float64
        np.testing.assert_array_equal(actual[:4], expected[:4])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        work = observer.snapshot()["work_counters"]
        assert work["cpu_bridge_calls"] == 1
        assert work["cpu_bridge_elements"] == 9 * 8
        assert work["device_materializations"] == 1


@pytest.mark.gpu
def test_rayleigh_fallback_reads_only_unsafe_bands_and_counts_both_stacks(monkeypatch):
    with metal_device(monkeypatch):
        basis = _basis()
        n = basis.active_count
        x = np.zeros((5, n), np.complex64)
        hx = np.zeros_like(x)
        x[0, 0], hx[0, 0] = 1, 3
        # The two-word tree can drop the unit term before cancellation.
        x[1, :8] = 1
        hx[1, :8] = (2**50, -(2**50), 1, 0, 2**26, -(2**26), 0, 0)
        x[2, 0], hx[2, 0] = 2j, -1j
        x[3, 0], hx[3, 0] = 1e-19, 2e-19
        # Four terms in thread zero fill both words before adding two ties.
        # Only the discarded-term bound catches this row.
        row = [0, 256, 512, 768, 1]
        x[4, row] = (1, 2**-10, 2**-22, 2**-22, 2**-5)
        hx[4, row] = (16, 2**-10, 2**-22, 2**-22, -512)
        observer = RuntimeObserver()
        transfers = []
        asarray = np.asarray

        def bridge(value, *args, **kwargs):
            if isinstance(value, mx.array):
                transfers.append(value.shape)
            return asarray(value, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(np, "asarray", bridge)
            actual = _quotients(basis, x, hx, observer)
        np.testing.assert_array_equal(actual[:4], (3, 0.125, -0.5, 2))
        assert actual[4] == (2**-20 + 2**-43) / (1 + 2**-10 + 2**-20 + 2**-43)
        assert transfers == [(5, 8), (3, n), (3, n)]
        snapshot = observer.snapshot()
        assert snapshot["events"][-1]["cpu_fallback_bands"] == 3
        assert snapshot["work_counters"]["cpu_bridge_calls"] == 3
        assert snapshot["work_counters"]["cpu_bridge_elements"] == 40 + 6 * n
