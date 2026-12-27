"""Density-fitting error of a counterpoise interaction energy, measured with PySCF.

The package always fits the Coulomb and exchange integrals. PySCF can also contract the exact
four-center integrals, so it supplies the energies without fitting. All calculations share the
geometry, the orbital basis and the grid points, which leaves fitting as the only difference.

Every fitting error here is the fitted value minus the exact one. The numbers belong to one small
basis and a coarse grid. They say nothing about the accuracy of the functional.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from mlx_atomistic.qc import MolecularSystem, build_molecular_grid
from mlx_atomistic.qc.counterpoise import compute_counterpoise_interaction

_BASIS, _AUX_BASIS = "def2-svp", "def2-svp-jkfit"

# Both programs fit with the same functions, so their total energies agree closely. Three of them
# enter an interaction energy.
_TOTAL_TOL, _INTERACTION_TOL = 1e-9, 3e-9
# Fitting shifts a total energy by far more than that, so exact integrals cannot pass as fitted.
_SMALLEST_SHIFT, _LARGEST_SHIFT = 1e-6, 1e-4
# This is 0.05 kcal/mol. A larger fitting error would matter next to the choice of basis.
_INTERACTION_LIMIT = 0.05 / 627.5094740631


@pytest.mark.reference
def test_fitting_error_of_a_counterpoise_energy_is_small_and_negative_in_each_total(monkeypatch):
    pytest.importorskip("pyscf")
    dft, gto, lib, scf = (
        importlib.import_module(f"pyscf.{name}") for name in ("dft", "gto", "lib", "scf")
    )

    def refuse_file(*args, **kwargs):
        raise AssertionError("PySCF tried to create a temporary file")

    monkeypatch.setattr(scf.hf, "MUTE_CHKFILE", True)
    monkeypatch.setattr(lib, "H5TmpFile", refuse_file)
    monkeypatch.setattr(lib, "NamedTemporaryFile", refuse_file)

    # Hydrogen fluoride donates its hydrogen to the oxygen of water. Lengths are in bohr.
    water = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [-1.107, 1.430, 0.0], [-1.107, -1.430, 0.0]]
    )
    fluoride = MolecularSystem.from_positions(["F", "H"], [[4.9, 0.0, 0.0], [3.167, 0.0, 0.0]])
    symbols = water.symbols + fluoride.symbols
    positions = np.vstack([water.positions_bohr, fluoride.positions_bohr])
    dimer = MolecularSystem.from_positions(symbols, positions)
    grid = build_molecular_grid(dimer, level="coarse", n_radial=20, angular_degree=11)

    def solve(ghosts, *, fitted):
        atoms = [
            (f"ghost-{symbol}" if index in ghosts else symbol, position)
            for index, (symbol, position) in enumerate(
                zip(symbols, positions.tolist(), strict=True)
            )
        ]
        molecule = gto.M(atom=atoms, basis=_BASIS, unit="Bohr", verbose=0)
        mean_field = dft.RKS(molecule, xc="b3lyp5")
        if fitted:
            mean_field = mean_field.density_fit(auxbasis=_AUX_BASIS)
        mean_field.grids.coords = np.array(grid.coords_bohr)
        mean_field.grids.weights = np.array(grid.weights)
        mean_field.conv_tol, mean_field.conv_tol_grad = 1e-11, 1e-8
        energy = mean_field.kernel()
        assert mean_field.converged
        # Only the exact calculation keeps four-center integrals.
        assert isinstance(mean_field._eri, np.ndarray) is not fitted
        assert hasattr(mean_field, "with_df") is fitted
        return energy

    # The other fragment keeps its orbital and fitting functions, but no nuclei or electrons.
    species = (), (3, 4), (0, 1, 2)
    fitted, exact = (
        np.array([solve(ghosts, fitted=flag) for ghosts in species]) for flag in (True, False)
    )
    result = compute_counterpoise_interaction(
        water, fluoride, _BASIS, aux_basis=_AUX_BASIS, functional="b3lyp", grid=grid
    )
    native = np.array([result.dimer_energy, result.fragment_a_energy, result.fragment_b_energy])
    np.testing.assert_allclose(native, fitted, rtol=0.0, atol=_TOTAL_TOL)
    interaction = np.array([1.0, -1.0, -1.0])
    assert result.interaction_energy == pytest.approx(interaction @ fitted, abs=_INTERACTION_TOL)

    # At a fixed density, fitting lowers the Coulomb energy and raises the exchange energy. B3LYP
    # has only a fifth of the exact exchange, and here each total ends up below the exact one.
    # Most of that shift cancels in the interaction energy.
    shift = native - exact
    assert np.all((shift > -_LARGEST_SHIFT) & (shift < -_SMALLEST_SHIFT))
    interaction_shift = result.interaction_energy - interaction @ exact
    assert abs(interaction_shift) < min(_INTERACTION_LIMIT, 0.5 * abs(shift[0]))
