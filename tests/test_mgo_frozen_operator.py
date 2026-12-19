"""Check the dense diagnostic against independent position-space application."""

from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("bad_coupling", [False, True])
def test_dense_operator_matches_fft_and_separable_action(monkeypatch, bad_coupling):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from diagnose_mgo_frozen_operator import _dense_hamiltonian

    rng = np.random.default_rng(9)
    g = np.array([[0, 0, 0], [1, -1, 2], [-2, 0, -1], [1, 2, -1]])
    idx = tuple(g.T)
    v = rng.normal(size=(5, 6, 7))
    kinetic = rng.random(len(g))
    beta = rng.normal(size=(2, len(g))) + 1j * rng.normal(size=(2, len(g)))
    coupling = np.array([[1.0, 0.3], [0.4 if bad_coupling else 0.3, -1.0]])
    if bad_coupling:
        with pytest.raises(ValueError, match="Hermitian"):
            _dense_hamiltonian(g, kinetic, v, beta, coupling)
        return

    h = _dense_hamiltonian(g, kinetic, v, beta, coupling)
    coeff = rng.normal(size=len(g)) + 1j * rng.normal(size=len(g))
    grid = np.zeros(v.shape, dtype=complex)
    grid[idx] = coeff
    local = np.fft.fftn(v * np.fft.ifftn(grid))[idx]
    nonlocal_term = beta.T @ (coupling @ (beta.conj() @ coeff))
    np.testing.assert_allclose(h @ coeff, kinetic * coeff + local + nonlocal_term, atol=1e-12)
