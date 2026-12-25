"""Tests that RI-TDA gradients use the Kohn-Sham model of supplied SCF and TDA results."""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc import mol_ks_grad, mol_tda_grad, mol_tddft
from mlx_atomistic.qc.basis import BasisSet, default_aux_basis, load_basis
from mlx_atomistic.qc.integrals import RIIntegrals, build_ri_integrals
from mlx_atomistic.qc.mol_grids import MolecularGrid, build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, RKSResult, build_ri_b_lr_tensor, run_rks
from mlx_atomistic.qc.mol_tda_grad import run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import TDDFTResult, run_ri_tda
from mlx_atomistic.qc.mol_xc import resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem

# PBE0 with twice its exact exchange, under the registered name.
_CUSTOM_PBE0 = replace(resolve_functional("pbe0"), hf_exchange_alpha=0.5, pbe_x_weight=0.5)
_FLOOR = 1e-9
_POSITIONS = np.array([[0.0, 0.0, 0.0], [0.0, 1.5, 1.1], [0.0, -1.4, 1.2]])


def _water(shift: float = 0.0) -> MolecularSystem:
    positions = _POSITIONS.copy()
    positions[1, 1] += shift
    return MolecularSystem.from_positions(["O", "H", "H"], positions, unit="bohr")


def _config(density_floor: float) -> RKSConfig:
    return RKSConfig(
        backend="cpu",
        energy_tol=1e-12,
        density_tol=1e-10,
        grad_tol=1e-10,
        density_floor=density_floor,
    )


class _Case:
    """Water with a custom functional, a nonstandard grid and a nonstandard floor."""

    def __init__(self, shift: float = 0.0) -> None:
        self.system = _water(shift)
        self.basis: BasisSet = load_basis(self.system, "sto-3g")
        self.integrals: RIIntegrals = build_ri_integrals(self.system, self.basis)
        # It carries the label "coarse" but not the points of that level.
        self.grid: MolecularGrid = build_molecular_grid(
            self.system, level="coarse", n_radial=12, angular_degree=7
        )
        self.rks: RKSResult = self.scf()
        self.tda: TDDFTResult = self.solve_tda()

    def scf(self, functional: Any = _CUSTOM_PBE0, floor: float = _FLOOR) -> RKSResult:
        return run_rks(
            self.integrals, self.basis, self.grid, functional=functional, config=_config(floor)
        )

    def solve_tda(self, rks: RKSResult | None = None, **options: Any) -> TDDFTResult:
        return run_ri_tda(
            self.rks if rks is None else rks,
            self.integrals,
            system=self.system,
            basis=self.basis,
            tol=1e-10,
            **options,
        )

    def gradient(self, **options: Any) -> np.ndarray:
        return run_ri_tda_gradient(
            self.system,
            self.basis,
            integrals=self.integrals,
            backend="cpu",
            grid_backend="cpu",
            **options,
        ).gradient


@pytest.fixture(scope="module")
def case() -> _Case:
    return _Case()


@pytest.fixture(scope="module")
def expected(case: _Case) -> np.ndarray:
    """Gradient that runs its own SCF with every option given."""

    return case.gradient(functional=_CUSTOM_PBE0, grid=case.grid, rks_config=_config(_FLOOR))


def test_gradient_inherits_the_model_of_the_scf(case: _Case, expected: np.ndarray) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        from_rks = case.gradient(rks_result=case.rks)
        from_both = case.gradient(rks_result=case.rks, tda_result=case.tda)
    np.testing.assert_allclose(from_rks, expected, atol=1e-8)
    np.testing.assert_allclose(from_both, expected, atol=1e-8)


def test_gradient_inherits_the_model_of_a_tda_result(case: _Case, expected: np.ndarray) -> None:
    from_tda = case.gradient(tda_result=case.tda, grid=case.grid)
    np.testing.assert_allclose(from_tda, expected, atol=1e-8)
    with pytest.raises(ValueError, match="of tda_result used another Kohn-Sham model.*grid"):
        case.gradient(tda_result=case.tda)


@pytest.mark.parametrize(
    ("options", "difference"),
    [
        ({"functional": "pbe0"}, "functional 'pbe0' with other parameters"),
        ({"rks_config": _config(1e-15)}, "density_floor 1e-15"),
    ],
)
def test_options_that_contradict_the_scf_are_rejected(
    case: _Case, options: dict[str, Any], difference: str
) -> None:
    with pytest.raises(ValueError, match=f"rks_result solves another.*{difference}"):
        case.gradient(rks_result=case.rks, **options)


@pytest.mark.parametrize("override", ["functional", "density_floor", "grid"])
def test_tda_of_another_model_is_rejected(case: _Case, override: str) -> None:
    """The floor and the grid change the roots so little that only the record shows it."""

    grid = replace(case.grid, weights=case.grid.weights * (1.0 + 1e-13))
    value = {"functional": "pbe0", "density_floor": 1e-15, "grid": grid}[override]
    with pytest.warns(RuntimeWarning, match="another Kohn-Sham model"):
        mixed = case.solve_tda(**{override: value})
    with pytest.raises(ValueError, match="response kernel of tda_result used another"):
        case.gradient(rks_result=case.rks, tda_result=mixed)


def test_tda_from_an_scf_of_another_model_is_rejected(case: _Case) -> None:
    """The response matches the gradient, but the orbitals came from another floor."""

    with pytest.warns(RuntimeWarning, match="another Kohn-Sham model"):
        mixed = case.solve_tda(case.scf(floor=1e-15), density_floor=_FLOOR)
    with pytest.raises(ValueError, match="SCF reference of tda_result used another"):
        case.gradient(rks_result=case.rks, tda_result=mixed)


def test_explicit_grid_reaches_the_scf_model_check(
    case: _Case, expected: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    check = mol_ks_grad.require_scf_model

    def spy(*args: Any, **kwargs: Any) -> bool:
        calls.append(kwargs["is_grid_omitted"])
        return check(*args, **kwargs)

    monkeypatch.setattr(mol_ks_grad, "require_scf_model", spy)
    rounded = replace(case.grid, coords_bohr=case.grid.coords_bohr.astype(np.float32))
    with pytest.warns(RuntimeWarning, match="grid does not have the points"):
        gradient = case.gradient(rks_result=case.rks, grid=rounded)
    assert calls == [False]
    np.testing.assert_allclose(gradient, expected, atol=1e-5)


def test_results_without_a_model_keep_the_old_behavior(case: _Case) -> None:
    grid = build_molecular_grid(case.system, level="coarse")
    rks = run_rks(case.integrals, case.basis, grid, functional="pbe0", config=_config(1e-15))
    tda = case.solve_tda(rks)
    recorded = case.gradient(rks_result=rks, tda_result=tda)
    old = case.gradient(
        rks_result=replace(rks, ks_model=None),
        tda_result=replace(tda, scf_model=None, response_model=None),
    )
    np.testing.assert_array_equal(old, recorded)


def test_name_of_the_tda_functional_matters_only_without_a_model(
    case: _Case, expected: np.ndarray
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        renamed = case.solve_tda(functional=replace(_CUSTOM_PBE0, name="other"))
        gradient = case.gradient(rks_result=case.rks, tda_result=renamed)
    np.testing.assert_allclose(gradient, expected, atol=1e-8)

    edited = replace(renamed, functional="pbe0")
    legacy = replace(renamed, scf_model=None, response_model=None)
    for result, message in ((edited, "response_model"), (legacy, "requested functional")):
        with pytest.raises(ValueError, match=f"tda_result.functional.*{message}"):
            case.gradient(rks_result=case.rks, tda_result=result)


def test_tracking_reference_of_another_geometry_is_accepted(case: _Case) -> None:
    """A reference has the grid of its own geometry and only selects the root."""

    moved = _Case(shift=0.02)
    assert not moved.tda.response_model.has_grid_of(case.tda.response_model)
    tracked = moved.gradient(rks_result=moved.rks, reference_amplitudes=case.tda)
    np.testing.assert_allclose(tracked, moved.gradient(rks_result=moved.rks), atol=1e-8)


def test_only_a_long_range_factor_built_here_skips_the_solver_check(
    case: _Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tracking onto the highest solved root makes the gradient solve the roots twice."""

    calls = {"solves": 0, "checks": 0}
    solve, metric = mol_tda_grad.run_ri_tda, mol_tddft.compute_eri_2c_lr

    def spy_solve(*args: Any, **kwargs: Any) -> TDDFTResult:
        calls["solves"] += 1
        return solve(*args, **kwargs)

    def spy_metric(*args: Any, **kwargs: Any) -> np.ndarray:
        calls["checks"] += 1
        return metric(*args, **kwargs)

    monkeypatch.setattr(mol_tda_grad, "run_ri_tda", spy_solve)
    monkeypatch.setattr(mol_tddft, "compute_eri_2c_lr", spy_metric)
    options = {
        "functional": "cam-b3lyp",
        "grid": case.grid,
        "rks_config": _config(1e-15),
        "n_roots": 2,
    }
    # Its amplitudes refer to the orbitals of an SCF with the same inputs.
    upper = run_ri_tda_gradient(
        case.system,
        case.basis,
        integrals=case.integrals,
        backend="cpu",
        grid_backend="cpu",
        state_index=2,
        **options,
    )

    calls.update(solves=0, checks=0)
    tracked = case.gradient(reference_amplitudes=upper.state_amplitudes, **options)
    assert calls == {"solves": 2, "checks": 0}
    np.testing.assert_allclose(tracked, upper.gradient, atol=1e-8)

    aux = load_basis(case.system, default_aux_basis("sto-3g", role="jkfit"))
    omega = resolve_functional("cam-b3lyp").range_sep_omega_bohr_inv
    calls.update(solves=0, checks=0)
    supplied = build_ri_b_lr_tensor(case.basis, aux, omega)
    same = case.gradient(
        reference_amplitudes=upper.state_amplitudes, b_tensor_lr=supplied, **options
    )
    assert calls == {"solves": 2, "checks": 2}
    np.testing.assert_allclose(same, upper.gradient, atol=1e-8)
    # The number of kept auxiliary vectors differs for the first one, and only the values for the
    # second.
    for wrong in (omega + 0.1, 1.0001 * omega):
        with pytest.raises(ValueError, match="b_tensor_lr .*does not match"):
            case.gradient(b_tensor_lr=build_ri_b_lr_tensor(case.basis, aux, wrong), **options)
