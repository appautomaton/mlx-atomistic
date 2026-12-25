"""Check the isolated MgO precision diagnostic against independent Fourier sums."""

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import diagnose_mgo_metal_precision

    return diagnose_mgo_metal_precision


def test_cpu_check_uses_each_bands_eigenvalue_and_complex_projectors(probe):
    rng = np.random.default_rng(482)
    grid = np.zeros((8, 3, 4, 5), dtype=complex)
    ids = np.array([0, 1, 5, 20, 33, 41, 56, 59])
    grid.reshape(8, -1)[:, ids] = np.eye(8)
    kinetic = np.arange(8) * 0.25
    beta = rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))
    d = np.array([[0.4, 0.1], [0.1, -0.7]])
    layout = SimpleNamespace(_active_flat_indices_np=ids, _active_kinetic_energies=kinetic)
    point = SimpleNamespace(
        basis=SimpleNamespace(_layout=layout),
        eigen=SimpleNamespace(coefficients=grid, eigenvalues=kinetic + 2.0),
    )
    op = SimpleNamespace(_projectors_compact=lambda: beta, _flattened_coupling=d)
    expected = np.linalg.norm(beta.T @ d @ beta.conj(), axis=0)
    np.testing.assert_allclose(probe._residuals(point, op, 2.0), expected, atol=1e-12, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("grid", [(8, 8, 8), (5, 6, 7)])
def test_compensated_local_action_and_density_match_complex128(grid):
    from mlx_atomistic.dft._compensated_fourier import compensated_local_pair

    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    rng = np.random.default_rng(60)
    shape = (2, 2, *grid)
    z = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    v = rng.normal(size=(2, 1, *grid)).astype(np.float32)
    axes = (-3, -2, -1)
    orbitals = np.fft.ifftn(z.astype(complex), axes=axes)
    action = np.fft.fftn(orbitals * v, axes=axes)
    with mx.stream(mx.gpu):
        raw, psi = compensated_local_pair(mx.array(z), mx.array(v))
        mx.eval(raw, psi)
        np.testing.assert_allclose(np.asarray(psi), orbitals, atol=4e-8, rtol=0)
        np.testing.assert_allclose(np.asarray(raw) / np.prod(grid), action, atol=1e-6, rtol=0)
