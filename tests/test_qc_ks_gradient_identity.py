"""Tests that ground-state gradients use the Kohn-Sham model of a supplied SCF result."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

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
from mlx_atomistic.qc.mol_ks_grad import run_rks_gradient, run_uks_gradient
from mlx_atomistic.qc.mol_xc import FunctionalSpec, resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem

# PBE0 with twice its exact exchange, under the registered name.
_CUSTOM_PBE0 = replace(resolve_functional("pbe0"), hf_exchange_alpha=0.5, pbe_x_weight=0.5)


def _small_grid(system: MolecularSystem) -> MolecularGrid:
    """Return a nonstandard grid that carries the label ``coarse``."""

    return build_molecular_grid(system, level="coarse", n_radial=12, angular_degree=7)


@dataclass(frozen=True)
class _Case:
    """A small molecule with the SCF and gradient functions for its spin."""

    system: MolecularSystem
    basis: BasisSet
    integrals: RIIntegrals
    grid: MolecularGrid

    @property
    def is_closed(self) -> bool:
        return self.system.spin == 0

    def config(self, density_floor: float = 1e-15) -> RKSConfig | UKSConfig:
        cls = RKSConfig if self.is_closed else UKSConfig
        return cls(backend="cpu", density_floor=density_floor)

    def scf(
        self,
        functional: str | FunctionalSpec,
        *,
        density_floor: float = 1e-15,
        grid: MolecularGrid | None = None,
    ) -> RKSResult | UKSResult:
        args = (self.integrals, self.basis, self.grid if grid is None else grid)
        config = self.config(density_floor)
        if self.is_closed:
            return run_rks(*args, functional=functional, config=config)
        return run_uks(*args, spin=self.system.spin, functional=functional, config=config)

    def gradient(
        self,
        result: RKSResult | UKSResult | None,
        *,
        system: MolecularSystem | None = None,
        config: RKSConfig | UKSConfig | None = None,
        **options: Any,
    ) -> tuple[np.ndarray, list[str]]:
        """Return the gradient and the messages of any warnings."""

        run: Callable[..., Any] = run_rks_gradient if self.is_closed else run_uks_gradient
        prefix = "rks" if self.is_closed else "uks"
        moved = system is not None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = run(
                system if moved else self.system,
                "sto-3g" if moved else self.basis,
                integrals=None if moved else self.integrals,
                backend="cpu",
                **{f"{prefix}_result": result, f"{prefix}_config": config},
                **options,
            )
        assert all(w.category is RuntimeWarning and w.filename == __file__ for w in caught)
        return out.gradient, [str(w.message) for w in caught]


@pytest.fixture(scope="module")
def cases() -> dict[str, _Case]:
    water = MolecularSystem.from_positions(
        ["O", "H", "H"], [[0.0, 0.0, 0.0], [0.0, 1.5, 1.1], [0.0, -1.4, 1.2]], unit="bohr"
    )
    methylene = MolecularSystem.from_positions(
        ["C", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 1.9, 0.8], [0.0, -1.8, 0.9]],
        spin=2,
        unit="bohr",
    )
    out = {}
    for name, system in (("rks", water), ("uks", methylene)):
        basis = load_basis(system, "sto-3g")
        out[name] = _Case(
            system, basis, build_ri_integrals(system, basis), _small_grid(system)
        )
    return out


@pytest.fixture(params=["rks", "uks"])
def case(request: pytest.FixtureRequest, cases: dict[str, _Case]) -> _Case:
    return cases[request.param]


def test_omitted_functional_keeps_custom_parameters(case: _Case) -> None:
    """Verify a custom functional is not looked up again by its registered name."""

    scf = case.scf(_CUSTOM_PBE0)
    omitted, messages = case.gradient(scf)
    explicit, explicit_messages = case.gradient(scf, functional=_CUSTOM_PBE0, grid=case.grid)
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted, explicit)
    # The name does not matter, only the parameters do.
    renamed, messages = case.gradient(scf, functional=replace(_CUSTOM_PBE0, name="other"))
    assert messages == []
    np.testing.assert_array_equal(renamed, omitted)

    step = 1e-3
    energies = []
    for sign in (1.0, -1.0):
        positions = case.system.positions_bohr.copy()
        positions[1, 2] += sign * step
        moved = replace(case.system, positions_bohr=positions)
        driver = run_ri_rks if case.is_closed else run_ri_uks
        energies.append(
            driver(
                moved,
                "sto-3g",
                functional=_CUSTOM_PBE0,
                grid=_small_grid(moved),
                config=case.config(),
            ).total_energy
        )
    slope = (energies[0] - energies[1]) / (2.0 * step)
    assert abs(omitted[1, 2] - slope) < 1e-5

    # The standard functional, and a change far below the residual limit, are both refused.
    for other in ("pbe0", replace(_CUSTOM_PBE0, hf_exchange_alpha=0.5 + 1e-7)):
        with pytest.raises(ValueError, match="functional 'pbe0' with other parameters"):
            case.gradient(scf, functional=other)


def test_omitted_density_floor_is_the_scf_floor(case: _Case) -> None:
    """Verify the floor of the SCF is used, and a config that contradicts it is refused."""

    scf = case.scf("lda", density_floor=1e-3)
    omitted, messages = case.gradient(scf)
    explicit, explicit_messages = case.gradient(scf, config=case.config(1e-3))
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted, explicit)
    with pytest.raises(ValueError, match="density_floor 1e-15 instead of 0.001"):
        case.gradient(scf, config=case.config())


def test_omitted_grid_is_the_scf_grid(case: _Case) -> None:
    """Verify an omitted grid is recovered or refused, and an explicit one is judged."""

    scf = case.scf("lda")
    omitted, messages = case.gradient(scf)
    explicit, explicit_messages = case.gradient(scf, grid=case.grid)
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted, explicit)

    reweighted = replace(case.grid, weights=(1.0 + 1e-9) * case.grid.weights)
    altered = replace(scf, ks_model=replace(scf.ks_model, grid=reweighted))
    lost = replace(scf, ks_model=scf.ks_model.without_grid())
    for result, source in ((altered, "ks_model.grid"), (lost, "grid_level")):
        with pytest.raises(ValueError, match=f"{source} is not the grid that the SCF used"):
            case.gradient(result)
        recovered, messages = case.gradient(result, grid=case.grid)
        assert messages == []
        np.testing.assert_array_equal(recovered, omitted)

    # Passed on purpose, nearly the same grid is reported, and a different one fails the
    # residual check as before.
    near, messages = case.gradient(scf, grid=reweighted)
    assert len(messages) == 1 and "points and weights that" in messages[0]
    np.testing.assert_allclose(near, omitted, rtol=0.0, atol=1e-6)
    with pytest.raises(ValueError, match="max Fock residual"):
        case.gradient(scf, grid=replace(case.grid, weights=1.01 * case.grid.weights))


def test_grid_points_must_keep_their_atoms(case: _Case) -> None:
    """Verify swapped owners are refused, which change the gradient but not the Fock matrix."""

    scf = case.scf("lda")
    owners = case.grid.atom_indices.copy()
    owners[case.grid.atom_indices == 0] = 1
    owners[case.grid.atom_indices == 1] = 0
    swapped = replace(case.grid, atom_indices=owners)
    assert case.scf("lda", grid=swapped).total_energy == scf.total_energy
    # The SCF grid itself is not needed to notice.
    for result in (scf, replace(scf, ks_model=scf.ks_model.without_grid())):
        with pytest.raises(ValueError, match="assigns points to other atoms"):
            case.gradient(result, grid=swapped)

    # Rounded coordinates move the points and keep their owners.
    positions = case.system.positions_bohr.astype(np.float32).astype(np.float64)
    rounded = _small_grid(replace(case.system, positions_bohr=positions))
    assert not np.array_equal(rounded.coords_bohr, case.grid.coords_bohr)
    near, messages = case.gradient(scf, grid=rounded)
    assert len(messages) == 1 and "points and weights that" in messages[0]
    np.testing.assert_allclose(near, case.gradient(scf)[0], rtol=0.0, atol=1e-6)


def test_standard_grid_is_rebuilt(case: _Case) -> None:
    """Verify a driver result, which stores no grid, needs no options at all."""

    driver = run_ri_rks if case.is_closed else run_ri_uks
    scf = driver(
        case.system, case.basis, functional="lda", grid_level="coarse", config=case.config()
    )
    assert scf.ks_model.grid is None
    omitted, messages = case.gradient(scf)
    explicit, explicit_messages = case.gradient(scf, functional="lda", grid_level="coarse")
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted, explicit)


def test_result_of_another_geometry_is_not_blamed_on_the_grid(case: _Case) -> None:
    """Verify the existing geometry checks still speak first."""

    moved = replace(case.system, positions_bohr=1.001 * case.system.positions_bohr)
    scf = case.scf("lda")
    with pytest.raises(ValueError, match="built for a different geometry"):
        case.gradient(scf, system=moved)
    lost = replace(scf, ks_model=scf.ks_model.without_grid())
    with pytest.raises(ValueError, match="nuclear_repulsion_energy|does not match grid"):
        case.gradient(lost, system=moved)


def test_unknown_model_keeps_the_old_defaults_and_checks(case: _Case) -> None:
    """Verify a result without a model is still resolved by name and judged by its residual."""

    legacy = replace(case.scf(_CUSTOM_PBE0), ks_model=None)
    with pytest.raises(ValueError, match="max Fock residual"):
        case.gradient(legacy, grid=case.grid)
    explicit, messages = case.gradient(legacy, functional=_CUSTOM_PBE0, grid=case.grid)
    assert messages == []
    np.testing.assert_array_equal(explicit, case.gradient(case.scf(_CUSTOM_PBE0))[0])


def test_fresh_scf_uses_only_its_own_options(case: _Case) -> None:
    """Verify a gradient without a result takes its model from the arguments and config."""

    config = replace(
        case.config(1e-4), functional=_CUSTOM_PBE0, energy_tol=1e-12, grad_tol=1e-10
    )
    fresh, messages = case.gradient(None, grid=case.grid, config=config)
    assert messages == []
    supplied, _ = case.gradient(case.scf(_CUSTOM_PBE0, density_floor=1e-4))
    np.testing.assert_allclose(fresh, supplied, rtol=0.0, atol=1e-6)


def test_grid_labels_yield_to_the_recorded_model(case: _Case) -> None:
    """Verify level and size count only if the model cannot show that the grid is the same."""

    # Hartree-Fock never used the nonstandard grid, so an omitted one need not match.
    scf = case.scf("hf")
    omitted, messages = case.gradient(scf)
    explicit, explicit_messages = case.gradient(scf, grid=case.grid)
    assert messages == explicit_messages == []
    np.testing.assert_array_equal(omitted, explicit)
    with pytest.raises(ValueError, match="does not match grid"):
        case.gradient(replace(scf, ks_model=None))

    scf = case.scf("lda")
    relabelled = replace(case.grid, level="fine")
    same, messages = case.gradient(scf, grid=relabelled)
    assert messages == []
    np.testing.assert_array_equal(same, case.gradient(scf)[0])
    standard = build_molecular_grid(case.system, level="coarse")
    for result, grid in ((replace(scf, ks_model=None), relabelled), (scf, standard)):
        with pytest.raises(ValueError, match="does not match grid"):
            case.gradient(result, grid=grid)


def test_edited_labels_are_rejected(case: _Case) -> None:
    """Verify a label that disagrees with the recorded model is not ignored."""

    scf = case.scf("lda")
    for edited in (replace(scf, functional="pbe"), replace(scf, grid_level="fine")):
        with pytest.raises(ValueError, match="does not match .*_result.ks_model"):
            case.gradient(edited)
