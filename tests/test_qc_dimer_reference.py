"""Rigid water and hydrogen fluoride interaction curve compared with live PySCF.

Both programs run density-fitted RHF with def2-SVP and def2-svp-jkfit. PySCF receives only the
geometry and the basis names. It builds its own integrals, orbitals and forces.

The interaction energy is ``E(AB) - E(A) - E(B)`` with the fragments frozen. Each fragment uses only
its own basis functions, so basis set superposition error (BSSE) stays in the result. A positive
radial force on hydrogen fluoride pushes the fragments apart.

The test checks agreement between two programs for one method and basis. RHF has no dispersion, and
this basis is small, so the curve is not a chemically accurate hydrogen bond.
"""

from __future__ import annotations

import importlib
import io

import numpy as np
import pytest

from mlx_atomistic.qc import MolecularSystem, run_rhf_gradient

_BASIS, _AUX_BASIS = "def2-svp", "def2-svp-jkfit"

# The tilted axis gives every Cartesian component a share of the radial force.
_ROTATION = np.array([[2.0, -2.0, -1.0], [1.0, 2.0, -2.0], [2.0, 1.0, 2.0]]) / 3.0
_AXIS = _ROTATION[:, 0]

# All lengths are in bohr. Hydrogen fluoride donates its hydrogen to the oxygen of water, and the
# separation is the distance from oxygen to fluorine.
_WATER = (
    ("O", "H", "H"),
    np.array([[0.0, 0.0, 0.0], [-1.107, 1.430, 0.0], [-1.107, -1.430, 0.0]]) @ _ROTATION.T,
)
_HF = (("F", "H"), np.array([[0.0, 0.0, 0.0], [-1.733, 0.0, 0.0]]) @ _ROTATION.T)
_SEPARATIONS = (4.1, 4.9, 6.0)

# Other tests hold each total energy and gradient component to 1e-10. Three energies enter an
# interaction energy, and two atoms with three components enter a radial force.
_ENERGY_TOL = 3e-10
_FORCE_TOL = 4e-10
# The central difference has an error of about 1e-8 hartree/bohr at this step.
_STEP, _DIFFERENCE_TOL = 1e-3, 1e-7


def _shifted_hf(separation):
    symbols, positions = _HF
    return symbols, positions + separation * _AXIS


def _dimer(separation):
    symbols, positions = _shifted_hf(separation)
    return _WATER[0] + symbols, np.vstack([_WATER[1], positions])


def _interaction_curve(solve):
    """Return the separate energy, interaction energies and radial forces for one program."""
    separate = solve(*_WATER)[0] + solve(*_HF)[0]
    energies, radial_forces = [], []
    for separation in _SEPARATIONS:
        energy, forces = solve(*_dimer(separation))
        energies.append(energy - separate)
        radial_forces.append(forces[len(_WATER[0]) :].sum(axis=0) @ _AXIS)
    return separate, np.array(energies), np.array(radial_forces)


def _solve_native(symbols, positions):
    system = MolecularSystem.from_positions(symbols, positions, unit="bohr")
    result = run_rhf_gradient(system, _BASIS, aux_basis=_AUX_BASIS, backend="cpu")
    return result.total_energy, result.forces


@pytest.fixture
def pyscf_rhf(monkeypatch):
    """Return a converged PySCF mean field for given atoms without writing any file."""
    pytest.importorskip("pyscf")
    gto, scf, lib, h5py = (
        importlib.import_module(name) for name in ("pyscf.gto", "pyscf.scf", "pyscf.lib", "h5py")
    )

    def refuse_file(*args, **kwargs):
        raise AssertionError("PySCF tried to create a temporary file")

    monkeypatch.setattr(scf.hf, "MUTE_CHKFILE", True)
    monkeypatch.setattr(lib, "H5TmpFile", lambda: h5py.File(io.BytesIO(), "w"))
    monkeypatch.setattr(lib, "NamedTemporaryFile", refuse_file)

    def solve(symbols, positions):
        atoms = list(zip(symbols, positions.tolist(), strict=True))
        molecule = gto.M(atom=atoms, basis=_BASIS, unit="Bohr", verbose=0)
        mean_field = scf.RHF(molecule).density_fit(auxbasis=_AUX_BASIS)
        # Rounding moves the total energy by about 5e-13 between late iterations, so a tighter
        # energy threshold would stop by chance. The orbital gradient decides convergence.
        mean_field.conv_tol = 1e-12
        mean_field.conv_tol_grad = 1e-10
        mean_field.max_cycle = 150
        mean_field.kernel()
        assert mean_field.converged
        return mean_field

    return solve


@pytest.mark.reference
def test_rigid_water_hf_interaction_curve_matches_pyscf(pyscf_rhf):
    def solve_reference(symbols, positions):
        mean_field = pyscf_rhf(symbols, positions)
        return mean_field.e_tot, -mean_field.nuc_grad_method().kernel()

    separate, expected_energies, expected_forces = _interaction_curve(solve_reference)
    # The curve crosses zero before the force does, so neither sign can stand in for the other.
    np.testing.assert_array_equal(np.sign(expected_energies), [1.0, -1.0, -1.0])
    np.testing.assert_array_equal(np.sign(expected_forces), [1.0, 1.0, -1.0])
    assert min(np.abs(expected_energies).min(), np.abs(expected_forces).min()) > 1e-3

    _, energies, forces = _interaction_curve(_solve_native)
    np.testing.assert_allclose(energies, expected_energies, rtol=0.0, atol=_ENERGY_TOL)
    np.testing.assert_allclose(forces, expected_forces, rtol=0.0, atol=_FORCE_TOL)

    # PySCF energies alone fix the sign and projection of the force at the middle separation.
    middle = _SEPARATIONS[1]
    below, above = (pyscf_rhf(*_dimer(middle + step)).e_tot for step in (-_STEP, _STEP))
    assert abs(forces[1] + (above - below) / (2.0 * _STEP)) <= _DIFFERENCE_TOL

    # Giving each fragment the basis of the whole dimer lowers the separate energy by the BSSE.
    # That is far outside the tolerance, so a silent change of convention cannot pass.
    separate_in_dimer_basis = 0.0
    for real, ghost in ((_WATER, _shifted_hf(middle)), (_shifted_hf(middle), _WATER)):
        symbols = real[0] + tuple(f"ghost-{symbol}" for symbol in ghost[0])
        positions = np.vstack([real[1], ghost[1]])
        separate_in_dimer_basis += pyscf_rhf(symbols, positions).e_tot
    assert separate - separate_in_dimer_basis > 1e-3
