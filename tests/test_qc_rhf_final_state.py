"""Check that a converged RHF result describes one electronic state."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.mp2 import run_rimp2
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf


def test_converged_result_keeps_the_state_that_converged() -> None:
    """Verify fluoride beside a distant proton at the default tolerances.

    The electron pair on fluorine lies above the empty proton level. The lowest orbitals of
    the converged Fock matrix therefore hold that pair on hydrogen, which is another state.
    """

    system = MolecularSystem.from_positions(
        ["F", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 15.0]], unit="bohr"
    )
    ints = build_ri_integrals(system, "sto-3g", eri_backend="cpu")
    config = RHFConfig(backend="cpu")
    with pytest.warns(RuntimeWarning, match="occupied orbital above an empty one"):
        result = run_rhf(ints, config=config)
    assert result.converged is True

    # Rebuild every quantity from the returned orbitals alone.
    c, n = result.mo_coefficients, result.n_occ
    density = 2.0 * c[:, :n] @ c[:, :n].T
    h_core = ints.kinetic + ints.nuclear
    b = ints.b_tensor
    coulomb = np.einsum("P,Pmn->mn", np.einsum("Pmn,mn->P", b, density), b)
    half = np.einsum("Pmn,ni->Pmi", b, c[:, :n])
    exchange = np.einsum("Pmi,Pni->mn", half, half)
    fock = h_core + coulomb - exchange
    energy = ints.nuclear_repulsion_energy + 0.5 * np.sum(density * (h_core + fock))

    np.testing.assert_allclose(c.T @ ints.overlap @ c, np.eye(result.n_mo), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(result.density_matrix, density, rtol=0.0, atol=1e-10)
    assert abs(result.total_energy - energy) < 1e-9
    np.testing.assert_allclose(result.fock_matrix, fock, rtol=0.0, atol=1e-8)
    # Only the orbital gradient may remain, within the requested threshold.
    fock_mo = c.T @ fock @ c - np.diag(result.orbital_energies)
    assert float(np.max(np.abs(fock_mo[n:, :n]))) <= config.grad_tol
    fock_mo[n:, :n] = fock_mo[:n, n:] = 0.0
    assert float(np.max(np.abs(fock_mo))) < 1e-8

    # The empty level below the occupied one leaves no valid MP2 denominators.
    assert result.orbital_energies[n - 1] > result.orbital_energies[n]
    with pytest.raises(ValueError, match="strictly positive virtual-occupied"):
        run_rimp2(result, ints)


def test_leaving_a_given_stationary_state_is_reported() -> None:
    """Verify two distant hydrogen atoms with both electrons placed on the first one."""

    system = MolecularSystem.from_positions(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 18.0]], unit="bohr"
    )
    ints = build_ri_integrals(system, "sto-3g", eri_backend="cpu")
    start = np.diag([2.0, 0.0])
    with (
        pytest.warns(RuntimeWarning, match="occupied orbital above an empty one"),
        pytest.warns(RuntimeWarning, match="did not keep the stationary state"),
    ):
        result = run_rhf(ints, config=RHFConfig(backend="cpu"), initial_density=start)
    assert result.converged
    np.testing.assert_allclose(result.density_matrix, np.diag([0.0, 2.0]), rtol=0.0, atol=1e-6)
