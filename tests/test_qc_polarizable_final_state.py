"""Check that a converged polarizable RHF result is one state with its own induced dipoles."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest

from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.polarizable_embedding import (
    PolarizableSiteField,
    run_polarizable_ri_rhf,
)
from mlx_atomistic.qc.rhf import RHFConfig

_WATER = (["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.43, 1.108], [0.0, -1.43, 1.108]])
_WATER_SITES = ([[0.4, 5.2, 0.4], [1.4, 6.2, -0.3], [-4.8, -1.5, 2.0]], [-0.7, 0.35, 0.35])
_SEPARATED = (["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 18.0]])
_SEPARATED_SITES = ([[0.0, 4.0, 0.5], [3.0, -4.0, -1.0]], [0.4, -0.1])


def _direct_dipoles(sites: PolarizableSiteField, field: np.ndarray) -> np.ndarray:
    """Solve for the induced dipoles with a dense matrix written from the Thole tensor."""

    n = sites.n_sites
    alpha = sites.polarizabilities_bohr3
    matrix = np.zeros((n, 3, n, 3))
    for i in range(n):
        matrix[i, :, i, :] = np.eye(3) / alpha[i]
        for j in range(n):
            if i == j:
                continue
            d = sites.positions_bohr[i] - sites.positions_bohr[j]
            r = np.linalg.norm(d)
            v = sites.thole_damping * r**3 / np.sqrt(alpha[i] * alpha[j])
            damp_e = 1.0 - np.exp(-v)
            damp_t = 1.0 - (1.0 + v) * np.exp(-v)
            matrix[i, :, j, :] = damp_e * np.eye(3) / r**3 - 3.0 * damp_t * np.outer(d, d) / r**5
    return np.linalg.solve(matrix.reshape(3 * n, 3 * n), field.ravel()).reshape(n, 3)


@pytest.mark.parametrize(
    ("molecule", "sites", "is_separated"),
    [(_WATER, _WATER_SITES, False), (_SEPARATED, _SEPARATED_SITES, True)],
    ids=["water", "separated"],
)
def test_converged_result_is_the_state_of_its_orbitals(
    molecule: tuple, sites: tuple, is_separated: bool
) -> None:
    """Rebuild fields, dipoles, Fock matrix and energies from the orbitals alone.

    The separated pair is stationary with both electrons on either atom, and the occupied level
    then lies above the empty one. Such a run used to return the energies, dipoles and Fock
    matrix of one charge state with the orbitals of the other.
    """

    system = MolecularSystem.from_positions(*molecule, unit="bohr")
    basis = load_basis(system, "sto-3g")
    positions, charges = sites
    field = PolarizableSiteField(positions, charges, [8.0, 5.0, 6.5][: len(charges)])
    config = RHFConfig(backend="cpu")
    inversion = pytest.warns(RuntimeWarning, match="occupied orbital above an empty one")
    with inversion if is_separated else nullcontext():
        result = run_polarizable_ri_rhf(
            system, basis, polarizable_field=field, rhf_config=config, eri_backend="cpu"
        )
    assert result.converged is True
    rhf = result.rhf
    n_occ = rhf.n_occ
    c = rhf.mo_coefficients
    density = 2.0 * c[:, :n_occ] @ c[:, :n_occ].T
    np.testing.assert_allclose(rhf.density_matrix, density, rtol=0.0, atol=1e-12)
    overlap_mo = c.T @ rhf.overlap_matrix @ c
    np.testing.assert_allclose(overlap_mo, np.eye(rhf.n_mo), rtol=0.0, atol=1e-12)

    to_nuclei = field.positions_bohr[:, None, :] - system.positions_bohr[None, :, :]
    inverse_cube = np.asarray(system.atomic_numbers) / np.linalg.norm(to_nuclei, axis=2) ** 3
    qm_field = np.einsum("mA,mAa->ma", inverse_cube, to_nuclei)
    qm_field += np.einsum("maij,ij->ma", result.electric_field_integrals, density)
    total_field = qm_field + result.permanent_mm_field_au
    dipoles = _direct_dipoles(field, total_field)
    reaction = -np.einsum("ma,maij->ij", dipoles, result.electric_field_integrals)
    np.testing.assert_allclose(result.qm_field_au, qm_field, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(result.total_field_au, total_field, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(result.induced_dipoles_au, dipoles, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(result.reaction_field_matrix, reaction, rtol=0.0, atol=1e-7)

    ints = build_ri_integrals(
        system, basis, point_charges=field.to_point_charge_field(), eri_backend="cpu"
    )
    b = ints.b_tensor
    h_core = ints.kinetic + ints.nuclear
    coulomb = np.einsum("P,Pmn->mn", np.einsum("Pmn,mn->P", b, density), b)
    half = np.einsum("Pmn,ni->Pmi", b, c[:, :n_occ])
    fock = h_core + coulomb - np.einsum("Pmi,Pni->mn", half, half)
    unpolarized = 0.5 * np.sum(density * (h_core + fock)) + ints.nuclear_repulsion_energy
    polarization = -0.5 * np.sum(dipoles * total_field)
    fock += reaction
    np.testing.assert_allclose(rhf.fock_matrix, fock, rtol=0.0, atol=1e-7)
    fock_mo = c.T @ fock @ c - np.diag(rhf.orbital_energies)
    assert float(np.max(np.abs(fock_mo))) < 1e-7

    # The energies are stationary, so their error is second order in the orbital gradient.
    assert abs(result.unpolarized_rhf_energy - unpolarized) < 1e-8
    assert abs(result.polarization_energy - polarization) < 1e-8
    assert abs(result.total_energy - unpolarized - polarization) < 1e-10
    electronic = result.total_energy - ints.nuclear_repulsion_energy
    assert abs(rhf.electronic_energy - electronic) < 1e-12
    assert rhf.total_energy == result.total_energy
    if is_separated:
        assert rhf.orbital_energies[0] > rhf.orbital_energies[1]
