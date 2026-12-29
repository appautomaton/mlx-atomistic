"""Check a distance umbrella against the original nonbonded model, including at k=0."""

from dataclasses import asdict, replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.enhanced_sampling import DistanceCV, HarmonicCVBiasPotential
from mlx_atomistic.force_evaluation import _energy_forces_from_terms
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.prep import build_mlx_simulation_bundle, configure_prepared_pme
from mlx_atomistic.prep.io import synthetic_prepared_system
from mlx_atomistic.topology import Topology
from mlx_atomistic.units import MDUnitSystem


def _bundle(*, pme, bond_k=None):
    source = synthetic_prepared_system()
    # The two sites straddle the x face of a 24 Å box. The minimum image is (-3, 1, 0).
    coordinates = np.array([[1, 2, 3], [22, 3, 3]], dtype=np.float32)
    prepared = replace(
        source,
        metadata=replace(source.metadata, units=asdict(MDUnitSystem())),
        positions=coordinates,
        reference_positions=coordinates.copy(),
        charges=np.array([0.125, -0.125], dtype=np.float32),
        sigma=np.array([2.5, 3.5], dtype=np.float32),
        epsilon=np.array([0.25, 1.0], dtype=np.float32),
        cell_lengths=np.full(3, 24.0, dtype=np.float32),
        bonds=source.bonds[:0] if bond_k is None else source.bonds,
        bond_k=np.array([] if bond_k is None else [bond_k], dtype=np.float32),
        bond_length=np.array([] if bond_k is None else [3.5], dtype=np.float32),
    )
    if pme:
        prepared = configure_prepared_pme(prepared, grid_shape=(12, 12, 12))
    return build_mlx_simulation_bundle(prepared)


def _evaluate(bundle, *extra):
    energy, forces = _energy_forces_from_terms(
        bundle.system.positions, (*bundle.force_terms, *extra), cell=bundle.system.cell, pairs=None
    )
    assert mx.default_device() == mx.cpu
    assert energy.dtype == forces.dtype == mx.float32
    return float(energy), np.asarray(forces, dtype=np.float64)


def _reference(coulomb_constant, k):
    """FP64 energy and forces of the isolated pair and the spring separately."""

    delta = np.array([-3.0, 1.0, 0.0])
    r = np.linalg.norm(delta)
    s6 = (3.0 / r) ** 6
    lj = 4 * 0.5 * (s6**2 - s6)
    coulomb = -coulomb_constant * 0.125**2 / r
    derivative = (24 * 0.5 * (s6 - 2 * s6**2) - coulomb) / r
    directions = np.stack([delta, -delta]) / r
    return (lj + coulomb, derivative * directions), (
        0.5 * k * (r - 3.5) ** 2,
        k * (r - 3.5) * directions,
    )


@pytest.mark.parametrize("pme", [False, True])
@pytest.mark.parametrize("k", [0.0, 12.0])
def test_checked_bias_preserves_the_full_periodic_pair_and_adds_only_the_spring(pme, k):
    bundle = _bundle(pme=pme)
    (term,) = bundle.force_terms
    assert term.electrostatics == ("pme" if pme else "cutoff")
    if pme:
        assert term.pme_plan is not None
    topology = term.topology
    assert topology is bundle.system.topology
    base_e, base_f = _evaluate(bundle)
    (pair_e, pair_f), (bias_e, bias_f) = _reference(term.coulomb_constant, k)
    assert base_e != 0 and np.linalg.norm(base_f) > 0
    if not pme:
        np.testing.assert_allclose(base_e, pair_e, rtol=3e-6)
        np.testing.assert_allclose(base_f, pair_f, rtol=3e-6, atol=2e-6)

    bias = HarmonicCVBiasPotential.for_nonbonded_distance(
        (1, 0), nonbonded=term, center=3.5, spring_constant=k
    )
    assert isinstance(bias.cv, DistanceCV)
    energy, forces = _evaluate(bundle, bias)
    np.testing.assert_allclose(energy - base_e, bias_e, atol=3e-6)
    np.testing.assert_allclose(forces - base_f, bias_f, atol=3e-6)
    if k == 0:
        assert energy == base_e
        np.testing.assert_array_equal(forces, base_f)
    assert term.topology is topology and not topology.exclusion_set
    assert not topology.bonds.size and not term.exception_pairs.size

    # Adding the same spring as a bond instead drops exactly the ordinary
    # interaction, including the PME exclusion correction for this pair.
    injected = _bundle(pme=pme, bond_k=k)
    wrong_e, wrong_f = _evaluate(injected)
    np.testing.assert_allclose(energy - wrong_e, pair_e, atol=1e-5)
    np.testing.assert_allclose(forces - wrong_f, pair_f, atol=1e-5)
    wrong_term = next(t for t in injected.force_terms if isinstance(t, NonbondedPotential))
    assert wrong_term.topology.exclusion_set == {(0, 1)}
    with pytest.raises(ValueError, match=r"\(0, 1\).*excluded.*umbrella bond.*zero strength"):
        HarmonicCVBiasPotential.for_nonbonded_distance(
            (1, 0), nonbonded=wrong_term, center=3.5, spring_constant=k
        )
    # A deliberate restraint on an actual bonded pair remains legal.
    deliberate = HarmonicCVBiasPotential(DistanceCV((0, 1)), center=3.5, spring_constant=k)
    restrained_e, restrained_f = _evaluate(injected, deliberate)
    np.testing.assert_allclose(restrained_e - wrong_e, bias_e, atol=3e-6)
    np.testing.assert_allclose(restrained_f - wrong_f, bias_f, atol=3e-6)


def _term(**options):
    return NonbondedPotential(
        charges=[0.25, -0.25, 0.0], sigma=[1.0] * 3, epsilon=[0.5] * 3, **options
    )


@pytest.mark.parametrize(
    ("topology", "options", "reason"),
    [
        ({"exclusions": [(1, 0)]}, {}, "excluded"),
        ({"nonbonded_exception_pairs": [(0, 1)]}, {}, "excluded"),
        ({"one_four_pairs": [(1, 0)]}, {"lj_one_four_scale": 0.5}, "1-4 scaling"),
        ({"one_four_pairs": [(0, 1)]}, {"coulomb_one_four_scale": 0.8}, "1-4 scaling"),
        (
            {},
            dict(
                exception_pairs=[(1, 0)],
                exception_charge_products=[-0.03],
                exception_sigma=[1.0],
                exception_epsilon=[0.1],
            ),
            "nonbonded exception",
        ),
        ({}, dict(nbfix_pairs=[(1, 0)], nbfix_sigma=[1.2], nbfix_epsilon=[0.25]), "NBFIX"),
        (
            {},
            dict(
                atom_types=["B", "C", "A"],
                nbfix_type_pairs=[("C", "B")],
                nbfix_type_sigma=[1.2],
                nbfix_type_epsilon=[0.25],
            ),
            "atom-type NBFIX",
        ),
    ],
)
def test_only_the_requested_pair_is_checked_on_lazy_topology(
    monkeypatch, topology, options, reason
):
    def forbidden(*args, **kwargs):
        pytest.fail("setup must not enumerate nonbonded pairs")

    monkeypatch.setattr(Topology, "_materialize_nonbonded_pairs", forbidden)
    monkeypatch.setattr(Topology, "nonbonded_pairs", forbidden)
    top = Topology.from_sequences(n_atoms=3, eager_nonbonded_pair_limit=0, **topology)
    term = _term(topology=top, **options)
    make = HarmonicCVBiasPotential.for_nonbonded_distance
    with pytest.raises(ValueError, match=reason) as caught:
        make((1, 0), nonbonded=term, center=1.0, spring_constant=0.0)
    assert ("remove any added umbrella bond" in str(caught.value)) == (reason == "excluded")
    make((0, 2), nonbonded=term, center=1.0, spring_constant=1.0)
    assert top.nonbonded_pair_policy == "lazy"


@pytest.mark.parametrize("parameter", ["lambda_lj", "lambda_electrostatics"])
def test_global_scaling_changes_an_ordinary_pair_and_requires_explicit_bias(parameter):
    # Only the first pair lies within the cutoff, with no topology or exceptions.
    positions = mx.array([[0, 0, 0], [1.5, 0, 0], [9, 0, 0]], dtype=mx.float32)
    term = _term(**{parameter: 0.5})
    base_e, base_f = term.energy_forces(positions)
    full_e, full_f = _term().energy_forces(positions)
    assert float(base_e) != pytest.approx(float(full_e))
    assert not np.allclose(base_f, full_f)
    with pytest.raises(ValueError, match=rf"{parameter}=0\.5.*DistanceCV") as caught:
        HarmonicCVBiasPotential.for_nonbonded_distance(
            (0, 1), nonbonded=term, center=1.0, spring_constant=0.0
        )
    assert "umbrella bond" not in str(caught.value)

    deliberate = HarmonicCVBiasPotential(DistanceCV((0, 1)), center=1.0, spring_constant=2.0)
    energy, forces = _energy_forces_from_terms(positions, (term, deliberate), cell=None, pairs=None)
    assert float(energy - base_e) == pytest.approx(0.25, abs=1e-6)
    np.testing.assert_allclose(forces - base_f, [[1, 0, 0], [-1, 0, 0], [0, 0, 0]], atol=1e-6)


def test_pair_policy_is_explicit_and_indices_are_checked_before_narrowing():
    top = Topology.from_sequences(
        n_atoms=3, bonds=[(0, 1)], exclude_bonds=False, one_four_pairs=[(0, 2)]
    )
    term = _term(topology=top)
    make = HarmonicCVBiasPotential.for_nonbonded_distance
    for pair in ((0, 1), (0, 2)):  # The bond is included and both 1-4 scales are unity.
        make(pair, nonbonded=term, center=1.0, spring_constant=1.0)
    for pair in ((0, 0), (-1, 0), (0, 3), (0, 2**32 + 1), (False, 1), (0, 1.5), (0,)):
        with pytest.raises(ValueError, match="pair"):
            make(pair, nonbonded=term, center=1.0, spring_constant=1.0)
    with pytest.raises(TypeError, match="NonbondedPotential"):
        make((0, 2), nonbonded=top, center=1.0, spring_constant=1.0)
