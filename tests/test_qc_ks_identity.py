"""Tests that response solvers use the Kohn-Sham model of their SCF reference."""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

import mlx_atomistic.qc.mol_tddft as mol_tddft
from mlx_atomistic.qc._ks_identity import KSModel, compute_grid_fingerprint
from mlx_atomistic.qc.basis import BasisSet, load_basis
from mlx_atomistic.qc.integrals import RIIntegrals, build_ri_integrals
from mlx_atomistic.qc.mol_grids import MolecularGrid, build_molecular_grid
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    RKSResult,
    UKSConfig,
    UKSResult,
    run_ri_rks,
    run_ri_uks,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_tddft import run_ri_sftda, run_ri_tda, run_ri_tddft, run_ri_utda
from mlx_atomistic.qc.mol_xc import FunctionalSpec, resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem

# PBE0 with twice its exact exchange, under the registered name.
_CUSTOM_PBE0 = replace(resolve_functional("pbe0"), hf_exchange_alpha=0.5, pbe_x_weight=0.5)


@dataclass(frozen=True)
class _Case:
    """One response solver and a small molecule for it."""

    solver: Callable[..., Any]
    system: MolecularSystem
    basis: BasisSet
    integrals: RIIntegrals
    grid: MolecularGrid

    def scf(
        self,
        functional: str | FunctionalSpec,
        grid: MolecularGrid | None = None,
        *,
        density_floor: float = 1e-15,
    ) -> RKSResult | UKSResult:
        grid = self.grid if grid is None else grid
        args = (self.integrals, self.basis, grid)
        options = {"backend": "cpu", "density_floor": density_floor}
        if self.system.spin == 0:
            result = run_rks(*args, functional=functional, config=RKSConfig(**options))
        else:
            config = UKSConfig(**options)
            result = run_uks(*args, spin=self.system.spin, functional=functional, config=config)
        assert result.converged
        return result

    def respond(self, reference: RKSResult | UKSResult, **options: Any) -> tuple[Any, list[str]]:
        """Return the two lowest roots and the messages of any warnings."""

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = self.solver(
                reference,
                self.integrals,
                system=self.system,
                basis=self.basis,
                n_roots=2,
                **options,
            )
        assert result.converged
        assert all(w.category is RuntimeWarning and w.filename == __file__ for w in caught)
        return result, [str(w.message) for w in caught]


@pytest.fixture(scope="module")
def molecules() -> dict[str, tuple[MolecularSystem, BasisSet, RIIntegrals, MolecularGrid]]:
    """Return water and triplet CH2 with a small nonstandard grid labelled ``coarse``."""

    water = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.43, 1.107], [0.0, -1.43, 1.107]], unit="bohr"
    )
    methylene = MolecularSystem.from_positions(
        ["C", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.87, 0.82], [0.0, -1.87, 0.82]],
        spin=2,
        unit="bohr",
    )
    out = {}
    for name, system in (("closed", water), ("open", methylene)):
        basis = load_basis(system, "sto-3g")
        grid = build_molecular_grid(system, level="coarse", n_radial=12, angular_degree=7)
        out[name] = (system, basis, build_ri_integrals(system, basis), grid)
    return out


@pytest.fixture(
    params=[
        ("closed", run_ri_tda),
        ("closed", run_ri_tddft),
        ("open", run_ri_utda),
        ("open", run_ri_sftda),
    ],
    ids=["tda", "tddft", "utda", "sftda"],
)
def case(request: pytest.FixtureRequest, molecules) -> _Case:
    shell, solver = request.param
    return _Case(solver, *molecules[shell])


def _fail_if_called(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("the solve has started")


def test_omitted_functional_keeps_custom_parameters(case: _Case) -> None:
    """Verify a custom functional is not replaced by the registered one of the same name."""

    scf = case.scf(_CUSTOM_PBE0)
    omitted, messages = case.respond(scf)
    explicit, explicit_messages = case.respond(scf, functional=_CUSTOM_PBE0)
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted.excitation_energies, explicit.excitation_energies)
    assert omitted.scf_model == omitted.response_model == scf.ks_model
    assert omitted.response_model.functional == _CUSTOM_PBE0

    # The registered name stays available as an explicit override.
    standard, messages = case.respond(scf, functional="pbe0")
    assert len(messages) == 1
    assert "functional 'pbe0' with other parameters" in messages[0]
    assert np.min(np.abs(standard.excitation_energies - omitted.excitation_energies)) > 0.05
    assert standard.scf_model.functional == _CUSTOM_PBE0
    assert standard.response_model.functional == resolve_functional("pbe0")
    assert standard != omitted

    # A name outside the registry works, and only parameters decide what a mismatch is.
    renamed = replace(_CUSTOM_PBE0, name="half-and-half")
    from_renamed, messages = case.respond(case.scf(renamed))
    assert messages == []
    assert from_renamed.functional == "half-and-half"
    np.testing.assert_array_equal(from_renamed.excitation_energies, omitted.excitation_energies)
    assert case.respond(scf, functional=renamed)[1] == []


def test_omitted_grid_is_the_scf_grid(case: _Case) -> None:
    """Verify a nonstandard grid is used without a copy, and other grids are reported."""

    scf = case.scf("lda")
    assert scf.ks_model.grid is case.grid
    omitted, messages = case.respond(scf)
    explicit, explicit_messages = case.respond(scf, grid=case.grid)
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted.excitation_energies, explicit.excitation_energies)
    # Response results record the grid and do not hold its arrays.
    assert omitted.scf_model == omitted.response_model == scf.ks_model
    assert omitted.scf_model.grid is None and omitted.response_model.grid is None

    standard = build_molecular_grid(case.system, level="coarse")
    reweighted = replace(case.grid, weights=1.01 * case.grid.weights)
    assert (reweighted.level, reweighted.n_grid) == (case.grid.level, case.grid.n_grid)
    for other in (standard, reweighted):
        result, messages = case.respond(scf, grid=other)
        assert len(messages) == 1 and "another grid" in messages[0]
        assert np.max(np.abs(result.excitation_energies - omitted.excitation_energies)) > 1e-6
        assert result.scf_model == scf.ks_model
        assert result.response_model.grid_fingerprint == compute_grid_fingerprint(other)

    # An equal grid in another object is the same quadrature, whatever its label.
    relabelled = replace(case.grid, level="fine")
    assert case.respond(scf, grid=relabelled)[1] == []

    # A grid of another geometry is an error on its own and not also a mismatch.
    shifted = replace(case.system, positions_bohr=case.system.positions_bohr + 0.1)
    moved = build_molecular_grid(shifted, level="coarse")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="built for a different geometry"):
            case.solver(scf, case.integrals, system=case.system, basis=case.basis, grid=moved)


def test_grid_fingerprint_covers_points_weights_and_atoms(molecules) -> None:
    """Verify every array that defines a moving quadrature changes the fingerprint."""

    grid = molecules["closed"][3]
    variants = [
        grid,
        replace(grid, coords_bohr=grid.coords_bohr + 1e-12),
        replace(grid, weights=grid.weights * (1.0 + 1e-12)),
        replace(grid, atom_indices=grid.atom_indices[::-1]),
    ]
    assert len({compute_grid_fingerprint(variant) for variant in variants}) == len(variants)
    assert compute_grid_fingerprint(replace(grid, level="fine")) == compute_grid_fingerprint(grid)


def test_omitted_density_floor_is_the_scf_floor(case: _Case) -> None:
    """Verify an explicit default floor is an override and an omitted one is not."""

    scf = case.scf("lda", density_floor=1e-3)
    omitted, messages = case.respond(scf)
    explicit, explicit_messages = case.respond(scf, density_floor=1e-3)
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted.excitation_energies, explicit.excitation_energies)

    default, messages = case.respond(scf, density_floor=1e-15)
    assert len(messages) == 1 and "density_floor 1e-15 instead of 0.001" in messages[0]
    assert np.max(np.abs(default.excitation_energies - omitted.excitation_energies)) > 1e-5
    assert default.scf_model.density_floor == 1e-3
    assert default.response_model.density_floor == 1e-15


def test_driver_built_grid_is_rebuilt_and_checked(case: _Case) -> None:
    """Verify the SCF drivers store no grid arrays and the solvers find the same grid."""

    if case.system.spin == 0:
        scf = run_ri_rks(case.system, case.basis, functional="lda", grid_level="coarse")
    else:
        scf = run_ri_uks(case.system, case.basis, functional="lda", grid_level="coarse")
    assert scf.ks_model.grid is None
    grid = build_molecular_grid(case.system, level="coarse")
    assert scf.ks_model.grid_fingerprint == compute_grid_fingerprint(grid)
    omitted, messages = case.respond(scf)
    explicit, explicit_messages = case.respond(scf, grid=grid)
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted.excitation_energies, explicit.excitation_energies)


def test_unrecoverable_scf_grid_is_an_error_only_when_omitted(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify a grid that nobody asked for stops the solver, and an explicit one does not."""

    scf = case.scf("lda")
    other = replace(case.grid, weights=1.01 * case.grid.weights)
    altered = replace(scf, ks_model=replace(scf.ks_model, grid=other))
    # Without the reference, the standard grid of the same level is the only candidate.
    not_standard = replace(scf, ks_model=scf.ks_model.without_grid())
    with monkeypatch.context() as patch:
        patch.setattr(mol_tddft, "_transform_b_mo_block", _fail_if_called)
        patch.setattr(mol_tddft, "davidson_eigensolver", _fail_if_called)
        for changed, source in (
            (altered, "ks_model.grid is not the grid that the SCF used"),
            (not_standard, "grid_level is not the grid that the SCF used"),
        ):
            with pytest.raises(ValueError, match=f"{source}. Pass the SCF grid as grid"):
                case.respond(changed)
            # Another explicit method does not excuse a grid that nobody chose.
            with pytest.raises(ValueError, match=source):
                case.respond(changed, functional="blyp")

    # The error says what to do. The SCF grid then gives the original result.
    expected, _ = case.respond(scf)
    for changed in (altered, not_standard):
        recovered, messages = case.respond(changed, grid=case.grid)
        assert messages == []
        np.testing.assert_array_equal(recovered.excitation_energies, expected.excitation_energies)
        overridden, messages = case.respond(changed, grid=other)
        assert len(messages) == 1 and "another grid" in messages[0]
        assert overridden.scf_model != overridden.response_model


def test_result_without_model_keeps_the_old_defaults(case: _Case) -> None:
    """Verify a stored result from before the model was recorded, whose origin is unknown."""

    scf = case.scf(_CUSTOM_PBE0, density_floor=1e-4)
    old_state = {name: value for name, value in vars(scf).items() if name != "ks_model"}
    legacy = object.__new__(type(scf))
    legacy.__dict__.update(old_state)
    assert legacy.ks_model is None

    omitted, messages = case.respond(legacy)
    explicit, explicit_messages = case.respond(
        legacy,
        functional="pbe0",
        grid=build_molecular_grid(case.system, level="coarse"),
        density_floor=1e-15,
    )
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted.excitation_energies, explicit.excitation_energies)
    assert omitted.scf_model is None
    assert omitted.response_model.functional == resolve_functional("pbe0")
    assert omitted.response_model.density_floor == 1e-15


def test_edited_labels_are_rejected(case: _Case) -> None:
    """Verify a label that disagrees with the recorded model is not ignored."""

    scf = case.scf("lda")
    for edited in (
        replace(scf, functional="pbe"),
        replace(scf, grid_level="fine"),
        replace(scf, grid_points=scf.grid_points + 1),
    ):
        with pytest.raises(ValueError, match="does not match .*_result.ks_model"):
            case.respond(edited)


def test_hartree_fock_has_no_grid_or_floor(case: _Case) -> None:
    """Verify options that a functional does not use are neither recorded nor compared."""

    scf = case.scf("hf", density_floor=1e-3)
    assert scf.ks_model == KSModel(resolve_functional("hf"))
    standard = build_molecular_grid(case.system, level="coarse")
    result, messages = case.respond(scf, grid=standard, density_floor=1e-6)
    assert messages == []
    assert result.response_model == scf.ks_model


def test_models_take_part_in_equality_and_pickling(case: _Case) -> None:
    """Verify results with equal arrays and different models differ, and pickles keep both."""

    scf = case.scf("lda")
    result, _ = case.respond(scf)
    for original in (scf, result):
        restored = pickle.loads(pickle.dumps(original))
        assert restored == original
    assert scf != replace(scf, ks_model=None)
    assert result != replace(result, scf_model=None)
    assert result != replace(result, response_model=None)
    # A restored nonstandard grid still serves omitted arguments.
    again, messages = case.respond(pickle.loads(pickle.dumps(scf)))
    assert messages == []
    np.testing.assert_array_equal(again.excitation_energies, result.excitation_energies)
