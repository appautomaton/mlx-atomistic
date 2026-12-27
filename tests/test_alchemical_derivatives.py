"""Coupling derivatives against closed forms, an exact partition and differences of the energy."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling import (
    AlchemicalState,
    COMRestraintPotential,
    evaluate_alchemical_derivatives,
    evaluate_alchemical_u_kn,
    integrate_mean_derivatives,
)
from mlx_atomistic.enhanced_sampling import _alchemical_ukn as module
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology

_NAMES = ("lambda_electrostatics", "lambda_lj", "lambda_restraints")
_EDGE = 8.0


def _nonbonded(sigma, epsilon, charges, **options) -> NonbondedPotential:
    return NonbondedPotential(
        **{
            "sigma": sigma,
            "epsilon": epsilon,
            "charges": charges,
            "coulomb_constant": 1.0,
            "cutoff": 3.0,
            "lj_shift": False,
            "electrostatics": "pme",
            "pme_config": PMEConfig(
                mesh_shape=(12, 12, 12),
                alpha=0.6,
                real_cutoff=3.0,
                background_policy="uniform_neutralizing_plasma",
            ),
            **options,
        }
    )


def _pair(distances, *, epsilon=0.0, charges=(0.0, 0.0), kbt=1.0, **options) -> dict[str, object]:
    """Return the arguments for one alchemical site at these distances from another one."""

    frames = np.zeros((len(distances), 2, 3))
    frames[:, 1, 0] = distances
    settings = {
        name: options.pop(name)
        for name in ("softcore_alpha", "annihilate_electrostatics", "annihilate_sterics")
        if name in options
    }
    return {
        "frames_positions": frames,
        "frames_cells": Cell.cubic(_EDGE),
        "base_force_terms": [_nonbonded([1.0] * 2, [epsilon] * 2, list(charges), **options)],
        "alchemical_atoms": [0],
        "kbt": kbt,
        **settings,
    }


def _beutler(distance, coupling: float) -> tuple[np.ndarray, np.ndarray]:
    """Return energy and slope for unit size and a depth of 1/4, from the written formula."""

    x = 1.0 / (np.asarray(distance) ** 6 + 0.5 * (1.0 - coupling) ** 2)
    # The offset shrinks with the coupling, which raises x.
    slope = x**2 - x + coupling * (2.0 * x - 1.0) * x**2 * (1.0 - coupling)
    return coupling * (x**2 - x), slope


def test_mean_slopes_integrate_to_the_exact_free_energy():
    distances = np.array([0.875, 1.0, 1.25, 1.75])
    inputs = _pair(distances, epsilon=0.25)
    nodes = 0.5 * (1.0 + np.polynomial.legendre.leggauss(12)[0])
    means = []
    for node in nodes:
        state = AlchemicalState(0.0, node)
        energy, slope = _beutler(distances, node)
        np.testing.assert_allclose(
            evaluate_alchemical_u_kn(states=[state], **inputs)[0], energy, atol=1e-12
        )
        found = evaluate_alchemical_derivatives(state=state, couplings=["lambda_lj"], **inputs)
        assert found.shape == (1, 4)
        np.testing.assert_allclose(found[0], slope, rtol=1e-12)
        populations = np.exp(-energy) / np.sum(np.exp(-energy))
        means.append(populations @ found[0])
    # Four equally likely configurations have an exact partition function.
    exact = -math.log(np.sum(np.exp(-_beutler(distances, 1.0)[0])) / 4.0)
    assert exact == pytest.approx(0.18863333708714, abs=1e-13)
    integral = integrate_mean_derivatives(nodes, means, start=0.0, end=1.0)
    assert integral.free_energy_difference == pytest.approx(exact, abs=1e-8)


def test_shift_and_switch_enter_the_slope_like_the_energy():
    distances = np.array([1.1, 2.6, 2.9])
    for coupling in (0.0, 0.3, 1.0):
        state = AlchemicalState(0.0, coupling)
        slope = _beutler(distances, coupling)[1]
        shifted = evaluate_alchemical_derivatives(
            state=state, **_pair(distances, epsilon=0.25, lj_shift=True)
        )
        np.testing.assert_allclose(shifted[1], slope - _beutler(3.0, coupling)[1], rtol=1e-11)
        switched = evaluate_alchemical_derivatives(
            state=state, **_pair(distances, epsilon=0.25, switch_distance=2.5)
        )
        t = np.clip((distances - 2.5) / 0.5, 0.0, 1.0)
        fade = 1.0 - 10.0 * t**3 + 15.0 * t**4 - 6.0 * t**5
        np.testing.assert_allclose(switched[1], slope * fade, rtol=1e-11)


@pytest.mark.parametrize("coupling", [0.0, 0.25, 1.0])
def test_lone_ion_has_the_known_lattice_energy(coupling):
    # A charge in a cube with a uniform background. The real sum, the waves, the self term and
    # the background combine to the lattice constant 2.8372974795 of the cube.
    charge, kbt = 1.5, 2.0
    inputs = _pair([2.0], charges=(charge, 0.0), kbt=kbt)
    lattice = -(charge**2) * 2.8372974795 / (2.0 * _EDGE)
    slope = evaluate_alchemical_derivatives(
        state=AlchemicalState(coupling, 0.0), ewald_reciprocal_tolerance=1e-15, **inputs
    )
    assert slope[0, 0] == pytest.approx(2.0 * coupling * lattice / kbt, abs=1e-9)
    # Without spheres and without a restraint the other slopes are zero.
    np.testing.assert_array_equal(slope[1:], 0.0)


def _mixture(*, annihilate: bool, **options) -> dict[str, object]:
    """Return a charged system with a ligand of three sites and every kind of declared pair."""

    grid = np.stack(np.meshgrid(*[[0.6, 2.4]] * 3, indexing="ij"), axis=-1).reshape(-1, 3)[:7]
    frames = grid + np.random.default_rng(5).uniform(-0.3, 0.3, (2, 7, 3))
    # One site is given in another periodic copy.
    frames[1, 4] += [8.0, -16.0, 0.0]
    nonbonded = _nonbonded(
        [1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 1.0],
        [0.2, 0.3, 0.1, 0.25, 0.2, 0.15, 0.3],
        [0.5, -0.3, 0.2, 0.4, -0.6, 0.3, 0.1],
        topology=Topology.from_sequences(
            n_atoms=7, exclusions=[(0, 1), (2, 3)], one_four_pairs=[(0, 2), (1, 5)]
        ),
        coulomb_one_four_scale=0.8,
        lj_one_four_scale=0.5,
        exception_pairs=[(1, 2), (0, 4)],
        exception_charge_products=[0.07, -0.11],
        exception_sigma=[1.05, 0.95],
        exception_epsilon=[0.12, 0.21],
        **options,
    )
    return {
        "frames_positions": frames,
        "frames_cells": Cell.cubic(_EDGE),
        "base_force_terms": [nonbonded],
        "alchemical_atoms": [0, 1, 2],
        "restraint": COMRestraintPotential(
            [5, 6], [0, 1, 2], masses=[1.0, 2.0, 3.0, 1.0, 1.0, 4.0, 1.0], spring_constant=1.7
        ),
        "kbt": 2.5,
        "annihilate_electrostatics": annihilate,
        "annihilate_sterics": annihilate,
    }


@pytest.mark.parametrize("annihilate", [False, True], ids=["decouple", "annihilate"])
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"lj_shift": True}, id="shift"),
        pytest.param({"switch_distance": 2.2}, id="switch"),
        pytest.param({"use_dispersion_correction": True}, id="dispersion"),
    ],
)
def test_slopes_equal_differences_of_the_public_energy(annihilate, options):
    inputs = _mixture(annihilate=annihilate, **options)
    step = 1e-4
    # An interior point, and both ends of each coupling with a one-sided difference.
    for state, offsets, factors in (
        (AlchemicalState(0.4, 0.65, 0.3), (-1, 1), (-0.5, 0.5)),
        (AlchemicalState(0.0, 0.0, 0.0), (0, 1, 2), (-1.5, 2.0, -0.5)),
        (AlchemicalState(1.0, 1.0, 1.0), (0, -1, -2), (1.5, -2.0, 0.5)),
    ):
        found = evaluate_alchemical_derivatives(state=state, **inputs)
        assert found.shape == (3, 2)
        for row, name in enumerate(_NAMES):
            energies = evaluate_alchemical_u_kn(
                states=[
                    replace(state, **{name: getattr(state, name) + offset * step})
                    for offset in offsets
                ],
                **inputs,
            )
            expected = np.asarray(factors) @ energies / step
            np.testing.assert_allclose(found[row], expected, rtol=1e-6, atol=1e-7)
            assert np.max(np.abs(found[row])) > 1e-3
        # Any selection keeps its order and its values.
        chosen = ["lambda_restraints", "lambda_electrostatics"]
        np.testing.assert_array_equal(
            evaluate_alchemical_derivatives(state=state, couplings=chosen, **inputs), found[[2, 0]]
        )


def test_restraint_slope_is_its_energy_at_full_strength():
    restraint = COMRestraintPotential([1], [0], masses=[1.0, 1.0], spring_constant=2.0)
    inputs = _pair([1.5, 7.0], kbt=0.5)
    for coupling in (0.0, 0.7):
        slope = evaluate_alchemical_derivatives(
            state=AlchemicalState(0.0, 0.0, coupling), restraint=restraint, **inputs
        )
        # The second pair is one unit apart through the face of the cell.
        np.testing.assert_allclose(slope[2], [1.5**2 / 0.5, 1.0 / 0.5], rtol=1e-14)


def test_soft_contacts_have_a_slope_where_the_energy_vanishes():
    inputs = _pair([0.0], epsilon=0.25)
    for coupling in (0.0, 0.5):
        slope = evaluate_alchemical_derivatives(state=AlchemicalState(0.0, coupling), **inputs)
        assert slope[1, 0] == pytest.approx(_beutler(0.0, coupling)[1], rel=1e-13)
    assert _beutler(0.0, 0.0) == (0.0, 2.0)


@pytest.mark.parametrize(
    ("state", "options", "atoms", "interaction"),
    [
        # The energy is zero at zero coupling, but it is infinite for any larger value.
        pytest.param((0.0, 0.5), {"charges": (1.0, -1.0)}, [0], "Coulomb", id="charges-off"),
        pytest.param(
            (0.0, 0.5),
            {"charges": (1.0, 1.0), "annihilate_electrostatics": True},
            [0, 1],
            "Coulomb",
            id="annihilated-charges-off",
        ),
        pytest.param((0.0, 1.0), {"epsilon": 1.0}, [0], "Lennard-Jones", id="spheres-on"),
        pytest.param(
            (0.0, 0.0),
            {"epsilon": 1.0, "softcore_alpha": 0.0},
            [0],
            "Lennard-Jones",
            id="no-soft-core",
        ),
        pytest.param(
            (0.0, 0.0),
            {"epsilon": 1.0, "softcore_alpha": 0.0, "annihilate_sterics": True},
            [0, 1],
            "Lennard-Jones",
            id="annihilated-spheres-without-soft-core",
        ),
    ],
)
def test_contacts_with_an_infinite_slope_are_refused(state, options, atoms, interaction):
    state = AlchemicalState(*state)
    contact = {**_pair([1.5, 0.0], **options), "alchemical_atoms": atoms}
    with pytest.raises(ValueError, match=f"atoms 0 and 1 coincide in frame 1.*{interaction}"):
        evaluate_alchemical_derivatives(state=state, **contact)
    # The slope of the other interaction does not need these terms.
    other = "lambda_lj" if interaction == "Coulomb" else "lambda_electrostatics"
    kept = evaluate_alchemical_derivatives(state=state, couplings=[other], **contact)
    np.testing.assert_array_equal(kept, 0.0)
    apart = {**_pair([1.5, 0.5], **options), "alchemical_atoms": atoms}
    assert np.all(np.isfinite(evaluate_alchemical_derivatives(state=state, **apart)))


def test_canceled_charge_contacts_keep_a_finite_slope():
    options = {
        "charges": (1.0, -1.0),
        "topology": Topology.from_sequences(n_atoms=2, one_four_pairs=[(0, 1)]),
        "coulomb_one_four_scale": 0.0,
    }
    for coupling in (0.0, 0.5):
        state = AlchemicalState(coupling, 0.0)
        contact, near = (
            evaluate_alchemical_derivatives(state=state, **_pair([distance], **options))[0, 0]
            for distance in (0.0, 1e-6)
        )
        assert contact == pytest.approx(near, abs=1e-9)
        assert abs(contact) > 0.1


def _record_requests(monkeypatch, *, refuse: bool = False) -> list[int]:
    requests: list[int] = []

    def admit(*, additional_bytes: int) -> None:
        requests.append(additional_bytes)
        if refuse:
            raise MemoryError("refused")

    monkeypatch.setattr(_admission, "admit", admit)
    return requests


def test_all_slopes_take_one_pass_and_unrequested_terms_none(monkeypatch):
    requests = _record_requests(monkeypatch)
    slabs, waves, restrained = [], [], []
    search, build = module._minimum_image_fp64, module._build_reciprocal_grid_fp64
    energy = COMRestraintPotential._prepared_energy_fp64

    def record_search(displacements, cell):
        if displacements.ndim == 3:
            slabs.append(displacements.shape[:2])
        return search(displacements, cell)

    def record_build(*args, **kwargs):
        grid = build(*args, **kwargs)
        waves.append(grid.weights.size)
        return grid

    def record_energy(self, *args):
        restrained.append(1)
        return energy(self, *args)

    monkeypatch.setattr(module, "_minimum_image_fp64", record_search)
    monkeypatch.setattr(module, "_build_reciprocal_grid_fp64", record_build)
    monkeypatch.setattr(COMRestraintPotential, "_prepared_energy_fp64", record_energy)
    inputs = _mixture(annihilate=False)

    def count(couplings, state=AlchemicalState(0.0, 0.0, 0.0)):  # noqa: B008
        for record in (requests, slabs, waves, restrained):
            record.clear()
        evaluate_alchemical_derivatives(state=state, couplings=couplings, **inputs)
        return len(requests), len(slabs), waves[0] > 0, len(restrained)

    # Two frames with one slab each. Requests do not depend on the couplings.
    assert count(_NAMES) == (2, 2, True, 1)
    assert count(_NAMES, AlchemicalState(0.5, 0.5, 0.5)) == (2, 2, True, 1)
    assert count(["lambda_electrostatics"]) == (2, 2, True, 0)
    assert count(["lambda_lj"], AlchemicalState(1.0, 0.5, 1.0)) == (2, 2, False, 0)
    assert count(["lambda_restraints"], AlchemicalState(1.0, 1.0, 1.0)) == (2, 0, False, 1)


class _Unread:
    """A small batch with a shape that fails when its values are read."""

    def __init__(self, *shape: int) -> None:
        self.shape = shape

    def __array__(self, *args, **kwargs):
        raise AssertionError("values were read before the memory request")


def test_refused_memory_comes_before_any_input(monkeypatch):
    requests = _record_requests(monkeypatch, refuse=True)
    inputs = {**_pair([1.0], epsilon=0.25), "frames_positions": _Unread(4, 2, 3)}
    for cells in (_Unread(4, 3), Cell.cubic(_EDGE)):
        with pytest.raises(MemoryError, match="refused"):
            evaluate_alchemical_derivatives(
                state=AlchemicalState(0.5, 0.5), **{**inputs, "frames_cells": cells}
            )
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("changes", "error", "message"),
    [
        ({"couplings": "lambda_lj"}, TypeError, "sequence of AlchemicalState field names"),
        ({"couplings": []}, ValueError, "distinct names"),
        ({"couplings": ["lambda_lj", "lambda_lj"]}, ValueError, "distinct names"),
        ({"couplings": ["lambda_sterics"]}, ValueError, "distinct names"),
        ({"state": [AlchemicalState()]}, TypeError, "state must be an AlchemicalState"),
        ({"kbt": 0.0}, ValueError, "kbt"),
    ],
)
def test_unsuitable_requests_are_refused(changes, error, message):
    inputs = {**_pair([1.0], epsilon=0.25), "state": AlchemicalState(), **changes}
    with pytest.raises(error, match=message):
        evaluate_alchemical_derivatives(**inputs)
