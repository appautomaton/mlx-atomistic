"""Check that a converged molecular RKS or UKS result describes one electronic state."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_atomistic.qc import mol_ks
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    RKSResult,
    UKSConfig,
    UKSResult,
    run_ri_uks,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_ks_grad import run_uks_gradient
from mlx_atomistic.qc.mol_xc import build_vxc_matrix_uks, resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem

_WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.43, 1.108], [0.0, -1.43, 1.108]], 0, 0)
_AMINO = (["N", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.52, 1.2], [0.0, -1.52, 1.2]], 0, 1)
_HYDROXYL = (["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.834]], 0, 1)
_LOOSE = {"energy_tol": 1e-4, "density_tol": 1e-4, "grad_tol": 1e-4}


def _inputs(symbols: list[str], positions: list[list[float]], charge: int, spin: int):
    mol = MolecularSystem.from_positions(
        symbols, positions, unit="bohr", charge=charge, spin=spin
    )
    basis = load_basis(mol, "sto-3g")
    grid = build_molecular_grid(mol, level="coarse", n_radial=25, angular_degree=11)
    return mol, build_ri_integrals(mol, basis, eri_backend="cpu"), basis, grid


def _spin_states(result: RKSResult | UKSResult) -> list[tuple[np.ndarray, ...]]:
    """Return coefficients, energies, density, Fock and XC matrix of each spin."""

    if isinstance(result, RKSResult):
        state = (
            result.mo_coefficients,
            result.orbital_energies,
            0.5 * result.density_matrix,
            result.fock_matrix,
            result.vxc_matrix,
        )
        return [state, state]
    return [
        (
            result.mo_coefficients_alpha,
            result.mo_energies_alpha,
            result.density_matrix_alpha,
            result.fock_matrix_alpha,
            result.vxc_matrix_alpha,
        ),
        (
            result.mo_coefficients_beta,
            result.mo_energies_beta,
            result.density_matrix_beta,
            result.fock_matrix_beta,
            result.vxc_matrix_beta,
        ),
    ]


@pytest.mark.parametrize(
    ("molecule", "functional", "restricted", "level_shift"),
    [
        (_WATER, "b3lyp", True, 0.0),
        (_AMINO, "b3lyp", False, 0.0),
        (_AMINO, "blyp", False, 0.3),
        (_HYDROXYL, "pbe", False, 0.0),
    ],
)
def test_converged_result_is_the_state_of_its_orbitals(
    molecule: tuple, functional: str, restricted: bool, level_shift: float
) -> None:
    """Rebuild energy, Fock and XC matrices from the orbitals alone, at loose thresholds."""

    mol, ints, basis, grid = _inputs(*molecule)
    if restricted:
        config = RKSConfig(backend="cpu", **_LOOSE)
        result = run_rks(ints, basis, grid, functional=functional, config=config)
        n_occ = (result.n_occ, result.n_occ)
    else:
        config = UKSConfig(backend="cpu", level_shift=level_shift, **_LOOSE)
        result = run_uks(
            ints, basis, grid, spin=mol.spin, functional=functional, config=config
        )
        n_occ = (result.n_alpha, result.n_beta)
    assert result.converged is True

    states = _spin_states(result)
    occupied = [state[0][:, :n] for state, n in zip(states, n_occ, strict=True)]
    densities = [c @ c.T for c in occupied]
    total = densities[0] + densities[1]
    b = ints.b_tensor
    h_core = ints.kinetic + ints.nuclear
    coulomb = np.einsum("P,Pmn->mn", np.einsum("Pmn,mn->P", b, total), b)
    e_xc, *v_xc, _ = build_vxc_matrix_uks(basis, grid, *densities, functional)
    energy = ints.nuclear_repulsion_energy + e_xc
    energy += np.sum(total * h_core) + 0.5 * np.sum(total * coulomb)
    alpha = resolve_functional(functional).hf_exchange_alpha
    for state, c_occ, density, v, n in zip(states, occupied, densities, v_xc, n_occ, strict=True):
        c, eps, density_stored, fock_stored, v_stored = state
        half = np.einsum("Pmn,ni->Pmi", b, c_occ)
        exchange = alpha * np.einsum("Pmi,Pni->mn", half, half)
        energy -= 0.5 * np.sum(density * exchange)
        fock = h_core + coulomb - exchange + v
        np.testing.assert_allclose(density_stored, density, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(v_stored, v, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(fock_stored, fock, rtol=0.0, atol=1e-8)
        # Only the orbital gradient may remain, within the requested threshold.
        fock_mo = c.T @ fock @ c - np.diag(eps)
        assert float(np.max(np.abs(fock_mo[n:, :n]))) <= 2.0 * _LOOSE["grad_tol"]
        fock_mo[n:, :n] = fock_mo[:n, n:] = 0.0
        assert float(np.max(np.abs(fock_mo))) < 1e-8
    assert abs(result.total_energy - energy) < 1e-9


@pytest.mark.parametrize(
    ("symbols", "charge", "functional"),
    [(["F", "H"], 0, "lda"), (["He", "Ne"], 1, "lda"), (["He", "Ne"], 1, "blyp")],
)
def test_electron_on_the_wrong_fragment_is_not_converged(
    symbols: list[str], charge: int, functional: str
) -> None:
    """Verify fragments where every integer charge has an empty orbital below an occupied one.

    The orbital gradient still vanishes, because the fragments do not overlap. Such a run used
    to report success with orbitals whose energy differs from the returned one by 0.1 to 0.3 Ha.
    """

    positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]]
    _, ints, basis, grid = _inputs(symbols, positions, charge, charge)
    if charge:
        config = UKSConfig(backend="cpu", **_LOOSE)
        result = run_uks(ints, basis, grid, spin=1, functional=functional, config=config)
    else:
        config = RKSConfig(backend="cpu", **_LOOSE)
        result = run_rks(ints, basis, grid, functional=functional, config=config)
    assert result.converged is False


def test_orbitals_of_density_keep_the_density_and_check_its_order() -> None:
    """Verify rotation invariance, the occupation order and rejection of other densities."""

    rng = np.random.default_rng(3)
    ortho = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    levels = np.array([-3.0, -1.0, -1.0, 0.5, 0.5, 2.0])
    fock = ortho @ np.diag(levels) @ ortho.T

    def solve(p_orth: np.ndarray, n_occ: int, tol: float = 1e-8):
        return mol_ks._orbitals_of_density(fock, ortho, p_orth, n_occ, tol)

    for n_occ in range(7):
        # Rotating occupied orbitals among themselves does not change the state.
        occupied = np.eye(6)[:, :n_occ]
        if n_occ:
            occupied = occupied @ np.linalg.qr(rng.normal(size=(n_occ, n_occ)))[0]
        p_orth = occupied @ occupied.T
        eps, c, c_orth_occ = solve(p_orth, n_occ)
        np.testing.assert_allclose(eps, levels, atol=1e-12)
        np.testing.assert_allclose(c_orth_occ @ c_orth_occ.T, p_orth, atol=1e-12)
        np.testing.assert_allclose(c.T @ c, np.eye(6), atol=1e-12)
        np.testing.assert_allclose(c.T @ fock @ c, np.diag(eps), atol=1e-12)

    # Level 3 is occupied instead of level 2, which is 1.5 Ha lower.
    excited = np.diag([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    assert solve(excited, 3) is None
    assert solve(excited, 3, tol=1.6) is not None
    # Either of two degenerate levels may be occupied.
    assert solve(np.diag([1.0, 0.0, 1.0, 0.0, 0.0, 0.0]), 2) is not None
    assert solve(np.diag([1.0, 0.5, 0.5, 0.0, 0.0, 0.0]), 2) is None
    assert solve(np.diag([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]), 3) is None


def test_uks_gradient_solves_for_the_spin_of_the_molecule() -> None:
    """Verify triplet H2, where the default spin of `run_uks` would give the singlet."""

    mol, ints, basis, grid = _inputs(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], 0, 2)
    config = UKSConfig(functional="lda", backend="cpu")
    triplet = run_ri_uks(mol, basis, grid=grid, config=config, eri_backend="cpu")
    singlet = run_uks(ints, basis, grid, config=config)
    assert (triplet.spin, singlet.spin) == (2, 0)
    assert triplet.total_energy - singlet.total_energy > 0.1
    for integrals in (None, ints):
        gradient = run_uks_gradient(
            mol, basis, grid=grid, integrals=integrals, uks_config=config, backend="cpu"
        )
        assert abs(gradient.total_energy - triplet.total_energy) < 1e-8
        assert abs(gradient.s_squared - 2.0) < 1e-8
