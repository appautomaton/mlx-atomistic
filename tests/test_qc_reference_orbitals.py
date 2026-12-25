"""Check that RI-CIS and RI-TDA gradients follow a state whatever orbitals its reference has."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.excited import run_ri_cis
from mlx_atomistic.qc.excited_grad import run_ri_cis_gradient
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, run_rks
from mlx_atomistic.qc.mol_tda_grad import run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import run_ri_tda
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFConfig, run_rhf
from mlx_atomistic.qc.state_tracking import StateTrackingError

_ATOMS = ["O", "H", "H"]
_START = np.array([[0.0, 0.0, 0.0], [0.0, 1.43, 1.108], [0.0, -1.43, 1.108]])
_NEXT = _START + np.array([[0.0, 0.0, 0.01], [0.0, 0.02, 0.0], [0.01, 0.0, 0.0]])
_N_OCC = 5
# Orbital signs decide between these two states, which mix the same two excitations.
_STATE, _PARTNER = 4, 5


def _water(positions: np.ndarray) -> MolecularSystem:
    return MolecularSystem.from_positions(_ATOMS, positions, unit="bohr")


@dataclass(frozen=True)
class _Case:
    """One method with its SCF and six singlets at a geometry."""

    scf_name: str
    system: MolecularSystem
    scf: Any
    roots: Any
    run: Callable[..., Any]

    def gradient(self, reference: Any, scf: Any = None, **options: Any) -> Any:
        """Follow ``_STATE`` on the stored SCF and roots of this geometry."""

        supplied = {f"{self.scf_name}_result": self.scf}
        supplied["cis_result" if self.scf_name == "rhf" else "tda_result"] = self.roots
        if scf is not None:
            options[f"reference_{self.scf_name}"] = scf
        return self.run(
            self.system,
            options.pop("basis", "sto-3g"),
            state_index=_STATE,
            backend="cpu",
            reference_amplitudes=reference,
            **{**supplied, **options},
        )


def _solve(method: str, positions: np.ndarray) -> _Case:
    system = _water(positions)
    basis = load_basis(system, "sto-3g")
    ints = build_ri_integrals(system, basis, eri_backend="cpu")
    if method == "cis":
        rhf = run_rhf(ints, config=RHFConfig(energy_tol=1e-12, density_tol=1e-10))
        roots = run_ri_cis(rhf, ints, n_roots=6, backend="cpu")
        return _Case("rhf", system, rhf, roots, run_ri_cis_gradient)
    grid = build_molecular_grid(system, level="coarse")
    rks = run_rks(ints, basis, grid, functional="pbe0", config=RKSConfig(backend="cpu"))
    roots = run_ri_tda(
        rks, ints, system=system, basis=basis, n_roots=6, backend="cpu", grid_backend="cpu"
    )
    return _Case("rks", system, rks, roots, run_ri_tda_gradient)


@pytest.fixture(scope="module", params=["cis", "tda"])
def cases(request) -> tuple[_Case, _Case]:
    """The same method at the first and at the next geometry."""

    return _solve(request.param, _START), _solve(request.param, _NEXT)


def _change_orbitals(case: _Case, order: list[int], signs: np.ndarray) -> tuple[Any, Any]:
    """Return an equally valid SCF result and its roots for reordered and signed orbitals."""

    amplitudes = case.roots.amplitudes * signs[:_N_OCC, None] * signs[_N_OCC:]
    virtual = [k - _N_OCC for k in order[_N_OCC:]]
    return (
        replace(case.scf, mo_coefficients=(case.scf.mo_coefficients * signs)[:, order]),
        replace(case.roots, amplitudes=amplitudes[:, order[:_N_OCC]][:, :, virtual]),
    )


def test_orbital_signs_and_order_of_the_reference_keep_the_state(cases) -> None:
    """Verify an occupied sign, then a virtual sign with reversed orbitals, after a move."""

    start, moved = cases
    keep = list(range(_N_OCC + 2))
    occupied, virtual = (np.where(np.arange(7) == k, -1.0, 1.0) for k in (2, 5))
    for order, signs in ((keep, occupied), ([4, 3, 2, 1, 0, 6, 5], virtual)):
        scf, roots = _change_orbitals(start, order, signs)
        after = moved.gradient(roots.amplitudes, scf, reference_system=start.system)
        assert after.state_index == _STATE
        assert after.tracking_result.assigned_overlaps[_STATE - 1] > 0.99
    # The signs are only a test because they mislead a gradient that does not know the orbitals.
    _, roots = _change_orbitals(start, keep, occupied)
    assert start.gradient(roots).state_index == _PARTNER


def test_reference_scf_does_not_change_energy_or_gradient(cases) -> None:
    """Verify that the reference orbitals only select the state."""

    start, moved = cases
    # A basis object is centered on the current geometry and must also work for the reference.
    basis = load_basis(moved.system, "sto-3g")
    plain = moved.gradient(None, basis=basis)
    tracked = moved.gradient(start.roots, start.scf, reference_system=start.system, basis=basis)
    assert tracked.total_energy == plain.total_energy
    np.testing.assert_allclose(tracked.gradient, plain.gradient, rtol=0.0, atol=1e-13)


def test_warning_only_if_the_reference_can_have_other_orbitals(cases) -> None:
    """Verify which references need their SCF result."""

    start, moved = cases
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        start.gradient(start.roots)
        moved.gradient(start.roots, start.scf, reference_system=start.system)
        if start.scf_name == "rhf":
            start.gradient(start.roots.amplitudes)
    text = f"SCF result behind the amplitudes as reference_{start.scf_name}"
    with pytest.warns(RuntimeWarning, match=text) as record:
        moved.gradient(start.roots)
    assert record[0].filename == __file__
    if start.scf_name == "rhf":
        # Bare amplitudes are trusted next to an SCF result, but not if the gradient solves one.
        with pytest.warns(RuntimeWarning, match=text):
            start.gradient(start.roots.amplitudes, n_roots=6, rhf_result=None, cis_result=None)


def test_reference_that_does_not_fit_is_refused(cases) -> None:
    """Verify wrong geometries, wrong SCF results and missing arguments."""

    start, moved = cases
    name = f"reference_{start.scf_name}"
    with pytest.raises(ValueError, match=f"{name}.overlap_matrix disagrees with system"):
        moved.gradient(start.roots, start.scf)
    with pytest.raises(ValueError, match="overlap_matrix disagrees with reference_system"):
        moved.gradient(start.roots, start.scf, reference_system=moved.system)
    with pytest.raises(ValueError, match=f"ground_energy does not match {name}.total_energy"):
        moved.gradient(start.roots, moved.scf)
    with pytest.raises(ValueError, match=f"{name} must be a converged"):
        start.gradient(start.roots, replace(start.scf, converged=False))
    with pytest.raises(ValueError, match=f"{name} must be an R"):
        start.gradient(start.roots, start.roots)
    with pytest.raises(ValueError, match=f"{name} requires reference_amplitudes"):
        start.gradient(None, start.scf)
    with pytest.raises(ValueError, match=f"reference_system requires {name}"):
        start.gradient(start.roots, reference_system=start.system)
    other = MolecularSystem.from_positions(["H", "O", "H"], _START, unit="bohr")
    with pytest.raises(ValueError, match="must have the atoms, charge and spin"):
        start.gradient(start.roots, start.scf, reference_system=other)
    # Orbitals of a molecule elsewhere in space do not overlap, so no state can be assigned.
    far = _water(_START + 4.0)
    with pytest.raises(StateTrackingError):
        start.gradient(start.roots, start.scf, reference_system=far)


def test_reference_scf_must_use_the_functional_of_the_gradient() -> None:
    """Verify bare amplitudes, which carry no functional themselves."""

    case = _solve("tda", _START)
    model = case.scf.ks_model
    other = replace(model, functional=replace(model.functional, hf_exchange_alpha=0.5))
    with pytest.raises(ValueError, match="^reference_rks .* with other parameters"):
        case.gradient(case.roots.amplitudes, replace(case.scf, ks_model=other))
