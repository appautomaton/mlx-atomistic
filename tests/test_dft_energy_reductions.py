"""SCF scalar reductions on fixed input fields, without running an SCF solve."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.dft._periodic_scf_engine import _scf_grid_energies
from mlx_atomistic.dft.spin_gga import SpinXCResult
from mlx_atomistic.dft.xc import XCResult, _float64_grid_dot, _float64_grid_reductions


def _check_energy_reductions(monkeypatch, *, spin: bool, device: mx.Device):
    rng = np.random.default_rng(5802)
    host = rng.normal(size=(6, 3, 5, 7)).astype(np.float32)
    density, hartree, energy, potential, up, down = map(mx.array, host)
    dv = 0.0137
    if spin:
        xc = SpinXCResult("spin", energy, mx.stack([potential, -potential]), mx.sum(energy))
        products = ((up, xc.up_potential), (down, xc.down_potential))
    else:
        xc = XCResult("unpolarized", energy, potential, mx.sum(energy))
        products = ((density, potential),)

    def dot(a, b):
        return np.dot(a.astype(np.float64).ravel(), b.astype(np.float64).ravel()) * dv

    reference = (
        0.5 * dot(host[0], host[1]),
        np.sum(host[2], dtype=np.float64) * dv,
        dot(host[4], host[3]) + dot(host[5], -host[3]) if spin else dot(host[0], host[3]),
    )
    evaluations = []
    evaluate = mx.eval
    asarray = np.asarray

    def observe(*arrays):
        assert mx.default_device() == device
        assert all(a.size == 1 for a in arrays)
        evaluations.append(len(arrays))
        return evaluate(*arrays)

    def no_grid_transfer(value, *args, **kwargs):
        if isinstance(value, mx.array):
            pytest.fail("an ordinary float32 field was transferred to NumPy")
        return asarray(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(mx, "eval", observe)
        patch.setattr(np, "asarray", no_grid_transfer)
        independent = (
            0.5 * _float64_grid_dot(density, hartree, dv),
            xc.total_energy_float64(dv),
            sum(_float64_grid_dot(a, b, dv) for a, b in products),
        )
        assert len(evaluations) == (4 if spin else 3)
        evaluations.clear()
        grouped = _scf_grid_energies(
            density, hartree, xc, dv, spin_densities=(up, down) if spin else None
        )
        assert len(evaluations) == 1
    assert grouped == independent
    np.testing.assert_allclose(grouped, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("spin", [False, True])
def test_scf_grid_energies_share_one_evaluation(monkeypatch, spin):
    _check_energy_reductions(monkeypatch, spin=spin, device=mx.Device(mx.cpu, 0))


@pytest.mark.gpu
def test_scf_energy_reductions_metal(monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    device = mx.Device(mx.gpu, 0)
    with mx.stream(device):
        for spin in (False, True):
            _check_energy_reductions(monkeypatch, spin=spin, device=device)


@pytest.mark.parametrize("scale", [1e-19, 1e17])
def test_range_guard_falls_back_only_for_the_unsafe_product(monkeypatch, scale):
    field = mx.array([1.0, 2.0, 3.0], dtype=mx.float32)
    unsafe = mx.full((3,), scale, dtype=mx.float32)
    expected = 3.0 * float(np.float32(scale)) ** 2
    transfers = []
    asarray = np.asarray

    def track(value, *args, **kwargs):
        if isinstance(value, mx.array):
            assert value is unsafe
            transfers.append(value)
        return asarray(value, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", track)
    integral, product, fallback = _float64_grid_reductions(
        1.0, (field, None), (field, field), (unsafe, unsafe)
    )
    assert integral == 6.0 and product == 14.0
    assert fallback == pytest.approx(expected, rel=1e-14, abs=0)
    assert len(transfers) == 2


def test_scf_custom_xc_result_keeps_its_integration_rule():
    class CustomXC(XCResult):
        def total_energy_float64(self, dv=None):
            return 37.0 * dv

    field = mx.array([2.0, 3.0], dtype=mx.float32)
    result = CustomXC("custom", field, field, mx.sum(field))
    assert _scf_grid_energies(field, field, result, 0.5) == (3.25, 18.5, 6.5)
