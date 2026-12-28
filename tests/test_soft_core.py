from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential, SoftCoreNonbondedPotential
from mlx_atomistic.neighbors import NeighborBlocks, build_neighbor_list
from mlx_atomistic.nonbonded import EwaldReferenceConfig
from mlx_atomistic.prep.io import save_prepared_system, synthetic_prepared_system
from mlx_atomistic.topology import Topology


def test_soft_core_nonbonded_is_finite_at_overlap():
    positions = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    term = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.2, 0.2],
        charges=[1.0, -1.0],
        cutoff=None,
        lj_shift=False,
        lambda_lj=0.5,
        lambda_electrostatics=0.5,
    )

    energy, forces, derivatives = term.energy_forces_dlambda(positions)

    assert np.isfinite(float(np.asarray(energy)))
    assert np.all(np.isfinite(np.asarray(forces)))
    assert np.isfinite(float(np.asarray(derivatives["lambda_lj"])))
    assert np.isfinite(float(np.asarray(derivatives["lambda_electrostatics"])))


def test_soft_core_endpoint_matches_hard_core_nonbonded():
    positions = np.asarray([[0.0, 0.0, 0.0], [1.35, 0.2, 0.0]], dtype=np.float32)
    kwargs = {
        "sigma": [1.0, 1.2],
        "epsilon": [0.3, 0.4],
        "charges": [0.7, -0.5],
        "cutoff": None,
        "lj_shift": False,
    }
    hard = NonbondedPotential(**kwargs)
    soft_endpoint = NonbondedPotential(
        **kwargs,
        lambda_lj=1.0,
        lambda_electrostatics=1.0,
    )

    hard_energy, hard_forces = hard.energy_forces(positions)
    soft_energy, soft_forces = soft_endpoint.energy_forces(positions)

    np.testing.assert_allclose(np.asarray(soft_energy), np.asarray(hard_energy), atol=1e-7)
    np.testing.assert_allclose(np.asarray(soft_forces), np.asarray(hard_forces), atol=1e-7)


def test_soft_core_dlambda_matches_finite_difference():
    positions = np.asarray([[0.0, 0.0, 0.0], [1.4, 0.1, 0.0]], dtype=np.float32)
    kwargs = {
        "sigma": [1.0, 1.1],
        "epsilon": [0.25, 0.35],
        "charges": [0.6, -0.4],
        "cutoff": None,
        "lj_shift": False,
    }
    term = NonbondedPotential(
        **kwargs,
        lambda_lj=0.6,
        lambda_electrostatics=0.7,
    )
    _, _, derivatives = term.energy_forces_dlambda(positions)

    delta = 1e-3
    lj_plus = NonbondedPotential(
        **kwargs,
        lambda_lj=0.6 + delta,
        lambda_electrostatics=0.7,
    ).energy_forces(positions)[0]
    lj_minus = NonbondedPotential(
        **kwargs,
        lambda_lj=0.6 - delta,
        lambda_electrostatics=0.7,
    ).energy_forces(positions)[0]
    coulomb_plus = NonbondedPotential(
        **kwargs,
        lambda_lj=0.6,
        lambda_electrostatics=0.7 + delta,
    ).energy_forces(positions)[0]
    coulomb_minus = NonbondedPotential(
        **kwargs,
        lambda_lj=0.6,
        lambda_electrostatics=0.7 - delta,
    ).energy_forces(positions)[0]

    np.testing.assert_allclose(
        np.asarray(derivatives["lambda_lj"]),
        (np.asarray(lj_plus) - np.asarray(lj_minus)) / (2.0 * delta),
        atol=2e-4,
    )
    np.testing.assert_allclose(
        np.asarray(derivatives["lambda_electrostatics"]),
        (np.asarray(coulomb_plus) - np.asarray(coulomb_minus)) / (2.0 * delta),
        atol=2e-4,
    )


@pytest.mark.parametrize("distance", [1.5, 3.5])
@pytest.mark.parametrize("component", ["lambda_lj", "lambda_electrostatics"])
def test_shifted_cutoff_exception_has_continuous_endpoint(distance, component):
    # An explicit exception applies at its own distance even beyond the cutoff.
    x = mx.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
    term = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.2, 0.2],
        charges=[1.0, -1.0],
        coulomb_constant=1.0,
        cutoff=3.0,
        switch_distance=2.0,
        lj_shift=True,
        coulomb_shift=True,
        exception_pairs=[(0, 1)],
        exception_charge_products=[-1.0],
        exception_sigma=[1.0],
        exception_epsilon=[0.2],
    )
    energy, _, derivatives = term.energy_forces_dlambda(x)
    inv_r6 = distance**-6
    lj = 0.8 * (inv_r6**2 - inv_r6)
    coulomb = -1.0 / distance
    expected = lj if component == "lambda_lj" else coulomb
    np.testing.assert_allclose(energy, lj + coulomb, atol=1e-7)
    np.testing.assert_allclose(derivatives[component], expected, atol=1e-7)

    # One-sided finite difference tests what a trajectory sees as lambda reaches 1.
    step = 0.002
    near = replace(term, **{component: 1.0 - step})
    inner = replace(term, **{component: 1.0 - 2.0 * step})
    slope = (
        3 * float(energy) - 4 * float(near.energy_forces(x)[0]) + float(inner.energy_forces(x)[0])
    ) / (2 * step)
    np.testing.assert_allclose(slope, expected, atol=1e-4)


def test_soft_core_nonbonded_wrapper_delegates_lambda_derivatives():
    base = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.2, 0.2],
        charges=[1.0, -1.0],
        cutoff=None,
        lj_shift=False,
    )
    wrapped = SoftCoreNonbondedPotential(base, lambda_lj=0.5, lambda_electrostatics=0.75)
    positions = np.asarray([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float32)

    energy, forces, derivatives = wrapped.energy_forces_dlambda(positions)

    assert wrapped.potential.lambda_lj == 0.5
    assert wrapped.potential.lambda_electrostatics == 0.75
    assert np.isfinite(float(np.asarray(energy)))
    assert np.all(np.isfinite(np.asarray(forces)))
    assert set(derivatives) == {"lambda_lj", "lambda_electrostatics"}


def test_default_component_energies_do_not_include_lambda_derivatives():
    term = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.2, 0.2],
        charges=[1.0, -1.0],
        cutoff=None,
        lj_shift=False,
    )
    positions = np.asarray([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float32)

    _, _, components = term.energy_forces_with_components(positions)

    assert set(components) == {"lj", "coulomb"}


def test_artifact_accepts_lambda_scaled_nonbonded_term(tmp_path):
    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            "production_force_field": False,
            "supported_terms": ["lambda_scaled_nonbonded"],
            "required_terms": ["lambda_scaled_nonbonded"],
            "unsupported_terms": [],
        },
    )
    prepared = replace(
        prepared,
        metadata=metadata,
        bonds=np.empty((0, 2), dtype=np.int32),
        bond_k=np.asarray([], dtype=np.float32),
        bond_length=np.asarray([], dtype=np.float32),
    )
    save_prepared_system(prepared, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=False)
    artifact.metadata["lambda_lj"] = 0.5
    artifact.metadata["lambda_electrostatics"] = 0.5
    _, terms, _ = build_mlx_system_from_artifact(artifact)

    assert isinstance(terms[-1], SoftCoreNonbondedPotential)
    assert terms[-1].potential.lambda_lj == 0.5
    assert terms[-1].potential.lambda_electrostatics == 0.5


def test_artifact_reads_soft_core_lj_term_scoped_lambda_metadata(tmp_path):
    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        compatibility_report={
            "production_force_field": False,
            "supported_terms": ["soft_core_lj"],
            "required_terms": ["soft_core_lj"],
            "unsupported_terms": [],
        },
    )
    prepared = replace(
        prepared,
        metadata=metadata,
        bonds=np.empty((0, 2), dtype=np.int32),
        bond_k=np.asarray([], dtype=np.float32),
        bond_length=np.asarray([], dtype=np.float32),
    )
    save_prepared_system(prepared, tmp_path)

    artifact = load_prepared_mlx_artifact(tmp_path, require_production=False)
    artifact.metadata["soft_core_lj"] = {
        "lambda_lj": 0.25,
        "lambda_electrostatics": 0.75,
    }
    _, terms, _ = build_mlx_system_from_artifact(artifact)

    assert isinstance(terms[-1], SoftCoreNonbondedPotential)
    assert terms[-1].potential.lambda_lj == 0.25
    assert terms[-1].potential.lambda_electrostatics == 0.75


def test_energy_forces_dlambda_fails_closed_for_non_cutoff_electrostatics():
    term = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.0, 0.0],
        charges=[1.0, -1.0],
        cutoff=5.0,
        electrostatics="ewald_reference",
        ewald_config=EwaldReferenceConfig(alpha=0.25, real_cutoff=5.0, reciprocal_cutoff=1),
    )

    with pytest.raises(ValueError, match="dU/dlambda.*cutoff electrostatics"):
        term.energy_forces_dlambda(
            np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        )


@pytest.mark.parametrize(("lambda_lj", "lambda_coulomb"), [(0.5, 1.0), (1.0, 0.5), (0.5, 0.3)])
@pytest.mark.parametrize("distance", [0.6, 1.1, 1.7])
def test_soft_core_energy_and_force_match_the_published_formula(
    distance, lambda_lj, lambda_coulomb
):
    """Compare with the soft-core formulas in FP64, differentiated numerically."""

    epsilon, sigma, charge_product = 0.3, 1.1, 0.6 * -0.4

    def reference(r):
        shape = 0.5 * (1.0 - lambda_lj) ** 2 + (r / sigma) ** 6
        lennard_jones = 4.0 * epsilon * lambda_lj * (1.0 / shape**2 - 1.0 / shape)
        softened = np.sqrt(r**2 + 0.5 * (1.0 - lambda_coulomb) ** 2)
        return lennard_jones + lambda_coulomb * charge_product / softened

    term = NonbondedPotential(
        sigma=[sigma, sigma],
        epsilon=[epsilon, epsilon],
        charges=[0.6, -0.4],
        cutoff=None,
        lj_shift=False,
        lambda_lj=lambda_lj,
        lambda_electrostatics=lambda_coulomb,
    )
    assert term.has_soft_core
    direction = np.array([2.0, -1.0, 2.0]) / 3.0
    positions = np.stack([np.zeros(3), distance * direction]).astype(np.float32)
    energy, forces = term.energy_forces(positions)
    step = 1.0e-5
    slope = (reference(distance + step) - reference(distance - step)) / (2.0 * step)
    assert float(np.asarray(energy)) == pytest.approx(reference(distance), rel=2.0e-5)
    expected = np.stack([slope * direction, -slope * direction])
    np.testing.assert_allclose(np.asarray(forces), expected, rtol=0.0, atol=3.0e-5 * abs(slope))


@pytest.mark.parametrize(("lambda_lj", "lambda_coulomb"), [(0.55, 0.7), (1.0, 1.0)])
@pytest.mark.parametrize("switch_distance", [None, 1.8])
@pytest.mark.parametrize("cell_kind", ["none", "orthorhombic", "triclinic"])
@pytest.mark.parametrize("with_exceptions", [False, True])
def test_energy_forces_dlambda_compile_vmap_and_pairs_parity(
    lambda_lj, lambda_coulomb, switch_distance, cell_kind, with_exceptions
):
    positions = mx.array(
        [[0.0, 0.0, 0.0], [1.25, 0.15, 0.0], [0.2, 1.45, 0.3], [1.6, 1.35, -0.2]],
        dtype=mx.float32,
    )
    shifted = positions + mx.array(
        [[0.0, 0.0, 0.0], [0.08, -0.04, 0.02], [-0.05, 0.06, -0.03], [0.03, 0.02, 0.05]],
        dtype=mx.float32,
    )
    batch = mx.stack([positions, shifted])
    cell = {
        "none": None,
        "orthorhombic": Cell.cubic(8.0),
        "triclinic": Cell([[8.0, 0.0, 0.0], [1.2, 8.0, 0.0], [0.4, 0.8, 8.0]]),
    }[cell_kind]
    exception_kwargs = (
        dict(
            exception_pairs=[(0, 1)],
            exception_charge_products=[-0.12],
            exception_sigma=[1.05],
            exception_epsilon=[0.18],
        )
        if with_exceptions
        else {}
    )
    term = NonbondedPotential(
        sigma=[1.0, 1.1, 0.95, 1.05],
        epsilon=[0.2, 0.3, 0.25, 0.15],
        charges=[0.6, -0.4, 0.3, -0.5],
        cutoff=2.4,
        switch_distance=switch_distance,
        lj_shift=True,
        coulomb_shift=True,
        lambda_lj=lambda_lj,
        lambda_electrostatics=lambda_coulomb,
        **exception_kwargs,
    )
    explicit_pairs = mx.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=mx.int32)
    blocks = NeighborBlocks(
        left=explicit_pairs[:, 0:1],
        right=explicit_pairs[:, 1:2],
        valid_mask=mx.ones((explicit_pairs.shape[0], 1), dtype=mx.bool_),
        block_size=1,
        candidate_count=int(explicit_pairs.shape[0]),
        compact_pair_count=int(explicit_pairs.shape[0]),
    )

    eager_e, eager_f, eager_d = term.energy_forces_dlambda(positions, cell=cell)
    ef_e, ef_f = term.energy_forces(positions, cell=cell)
    np.testing.assert_allclose(np.asarray(eager_e), np.asarray(ef_e), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(eager_f), np.asarray(ef_f), atol=1e-5, rtol=1e-5)

    for candidate in (
        term.energy_forces_dlambda(positions, cell=cell, pairs=explicit_pairs),
        term.energy_forces_dlambda(positions, cell=cell, pairs=blocks),
        mx.compile(lambda pos: term.energy_forces_dlambda(pos, cell=cell))(positions),
        mx.compile(
            lambda pos: term.energy_forces_dlambda(pos, cell=cell, pairs=explicit_pairs)
        )(positions),
    ):
        cand_e, cand_f, cand_d = candidate
        np.testing.assert_allclose(np.asarray(cand_e), np.asarray(eager_e), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(cand_f), np.asarray(eager_f), atol=1e-5, rtol=1e-5)
        for key in ("lambda_lj", "lambda_electrostatics"):
            np.testing.assert_allclose(
                np.asarray(cand_d[key]), np.asarray(eager_d[key]), atol=1e-5, rtol=1e-5
            )

    second_e, second_f, second_d = term.energy_forces_dlambda(shifted, cell=cell)
    for fn in (
        mx.vmap(lambda pos: term.energy_forces_dlambda(pos, cell=cell)),
        mx.compile(mx.vmap(lambda pos: term.energy_forces_dlambda(pos, cell=cell))),
        mx.vmap(lambda pos: term.energy_forces_dlambda(pos, cell=cell, pairs=explicit_pairs)),
        mx.compile(
            mx.vmap(lambda pos: term.energy_forces_dlambda(pos, cell=cell, pairs=explicit_pairs))
        ),
    ):
        v_e, v_f, v_d = fn(batch)
        np.testing.assert_allclose(
            np.asarray(v_e),
            np.asarray([eager_e, second_e]),
            atol=1e-5,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(v_f),
            np.asarray(mx.stack([eager_f, second_f])),
            atol=1e-5,
            rtol=1e-5,
        )
        for key in ("lambda_lj", "lambda_electrostatics"):
            np.testing.assert_allclose(
                np.asarray(v_d[key]),
                np.asarray([eager_d[key], second_d[key]]),
                atol=1e-5,
                rtol=1e-5,
            )


def test_soft_core_wrapper_energy_forces_dlambda_compiles_and_vmaps():
    base = NonbondedPotential(
        sigma=[1.0, 1.1, 0.95],
        epsilon=[0.2, 0.3, 0.25],
        charges=[0.6, -0.4, -0.2],
        cutoff=2.5,
        switch_distance=1.9,
        exception_pairs=[(0, 1)],
        exception_charge_products=[-0.1],
        exception_sigma=[1.05],
        exception_epsilon=[0.15],
    )
    wrapped = SoftCoreNonbondedPotential(base, lambda_lj=0.5, lambda_electrostatics=0.75)
    positions = mx.array(
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 1.5, 0.1]],
        dtype=mx.float32,
    )
    delta = mx.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=mx.float32)
    batch = mx.stack([positions, positions + delta])
    cell = Cell.cubic(8.0)

    ref_e, ref_f, ref_d = wrapped.energy_forces_dlambda(positions, cell=cell)
    c_e, c_f, c_d = mx.compile(lambda pos: wrapped.energy_forces_dlambda(pos, cell=cell))(positions)
    v_e, v_f, v_d = mx.compile(
        mx.vmap(lambda pos: wrapped.energy_forces_dlambda(pos, cell=cell))
    )(batch)

    np.testing.assert_allclose(np.asarray(c_e), np.asarray(ref_e), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c_f), np.asarray(ref_f), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(v_e[0]), np.asarray(ref_e), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(v_f[0]), np.asarray(ref_f), atol=1e-5, rtol=1e-5)
    for key in ("lambda_lj", "lambda_electrostatics"):
        np.testing.assert_allclose(
            np.asarray(c_d[key]), np.asarray(ref_d[key]), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(v_d[key][0]), np.asarray(ref_d[key]), atol=1e-5, rtol=1e-5
        )

    # Empty explicit pair list still returns valid batched shapes and exception terms.
    empty_pairs = mx.zeros((0, 2), dtype=mx.int32)
    empty_e, empty_f, empty_d = mx.vmap(
        lambda pos: wrapped.energy_forces_dlambda(pos, cell=cell, pairs=empty_pairs)
    )(batch)
    assert empty_e.shape == (2,)
    assert empty_f.shape == (2, 3, 3)
    assert empty_d["lambda_lj"].shape == (2,)
    assert empty_d["lambda_electrostatics"].shape == (2,)

    # Real neighbor-list NeighborBlocks also matches explicit pairs.
    nl = build_neighbor_list(positions, cell, cutoff=2.5, backend="mlx_cell_blocks")
    nb_e, nb_f, nb_d = wrapped.energy_forces_dlambda(positions, cell=cell, pairs=nl.interactions)
    np.testing.assert_allclose(np.asarray(nb_e), np.asarray(ref_e), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(nb_f), np.asarray(ref_f), atol=1e-5, rtol=1e-5)
    for key in ("lambda_lj", "lambda_electrostatics"):
        np.testing.assert_allclose(
            np.asarray(nb_d[key]), np.asarray(ref_d[key]), atol=1e-5, rtol=1e-5
        )


def test_energy_forces_dlambda_empty_pairs_without_exceptions_preserves_batch_shapes():
    single = NonbondedPotential(
        sigma=[1.0],
        epsilon=[0.2],
        charges=[0.5],
        cutoff=2.5,
        lambda_lj=0.5,
        lambda_electrostatics=0.5,
    )
    pos1 = mx.array([[0.1, 0.2, 0.3]], dtype=mx.float32)
    batch1 = mx.stack([pos1, pos1 + 0.5, pos1 + 1.0])

    for fn in (
        single.energy_forces_dlambda,
        mx.compile(single.energy_forces_dlambda),
    ):
        e, f, d = fn(pos1)
        assert e.shape == () and float(np.asarray(e)) == 0.0
        assert f.shape == (1, 3) and np.all(np.asarray(f) == 0.0)
        assert d["lambda_lj"].shape == () and float(np.asarray(d["lambda_lj"])) == 0.0
        assert (
            d["lambda_electrostatics"].shape == ()
            and float(np.asarray(d["lambda_electrostatics"])) == 0.0
        )

    for fn in (
        mx.vmap(single.energy_forces_dlambda),
        mx.compile(mx.vmap(single.energy_forces_dlambda)),
    ):
        e, f, d = fn(batch1)
        assert e.shape == (3,) and np.all(np.asarray(e) == 0.0)
        assert f.shape == (3, 1, 3) and np.all(np.asarray(f) == 0.0)
        assert d["lambda_lj"].shape == (3,) and np.all(np.asarray(d["lambda_lj"]) == 0.0)
        assert d["lambda_electrostatics"].shape == (3,) and np.all(
            np.asarray(d["lambda_electrostatics"]) == 0.0
        )

    three = NonbondedPotential(
        sigma=[1.0, 1.0, 1.0],
        epsilon=[0.2, 0.2, 0.2],
        charges=[0.5, -0.5, 0.0],
        cutoff=2.5,
        lambda_lj=0.5,
        lambda_electrostatics=0.5,
    )
    pos3 = mx.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]], dtype=mx.float32)
    batch3 = mx.stack([pos3, pos3 + 0.2])
    empty_pairs = mx.zeros((0, 2), dtype=mx.int32)

    for fn in (
        mx.vmap(lambda pos: three.energy_forces_dlambda(pos, pairs=empty_pairs)),
        mx.compile(mx.vmap(lambda pos: three.energy_forces_dlambda(pos, pairs=empty_pairs))),
    ):
        e, f, d = fn(batch3)
        assert e.shape == (2,) and np.all(np.asarray(e) == 0.0)
        assert f.shape == (2, 3, 3) and np.all(np.asarray(f) == 0.0)
        assert d["lambda_lj"].shape == (2,) and np.all(np.asarray(d["lambda_lj"]) == 0.0)
        assert d["lambda_electrostatics"].shape == (2,) and np.all(
            np.asarray(d["lambda_electrostatics"]) == 0.0
        )


def test_energy_forces_dlambda_topology_nbfix_and_unbounded_cutoff():
    positions = mx.array(
        [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.2, 1.4, 0.2], [1.5, 1.3, -0.1]],
        dtype=mx.float32,
    )
    batch = mx.stack([positions, positions + mx.array([0.05, -0.02, 0.01], dtype=mx.float32)])
    eager_topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        dihedrals=[(0, 1, 2, 3)],
        exclude_bonds=True,
    )
    topo_term = NonbondedPotential(
        sigma=[1.0, 1.1, 0.95, 1.05],
        epsilon=[0.2, 0.3, 0.25, 0.15],
        charges=[0.6, -0.4, 0.3, -0.5],
        cutoff=2.5,
        topology=eager_topology,
        lj_one_four_scale=0.5,
        coulomb_one_four_scale=0.8333333,
        lambda_lj=0.6,
        lambda_electrostatics=0.7,
    )
    ref_e, ref_f, ref_d = topo_term.energy_forces_dlambda(positions)
    ef_e, ef_f = topo_term.energy_forces(positions)
    np.testing.assert_allclose(np.asarray(ref_e), np.asarray(ef_e), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(ref_f), np.asarray(ef_f), atol=1e-5, rtol=1e-5)
    c_e, c_f, c_d = mx.compile(topo_term.energy_forces_dlambda)(positions)
    v_e, v_f, v_d = mx.compile(mx.vmap(topo_term.energy_forces_dlambda))(batch)
    np.testing.assert_allclose(np.asarray(c_e), np.asarray(ref_e), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c_f), np.asarray(ref_f), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(v_e[0]), np.asarray(ref_e), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(v_f[0]), np.asarray(ref_f), atol=1e-5, rtol=1e-5)
    for key in ("lambda_lj", "lambda_electrostatics"):
        np.testing.assert_allclose(
            np.asarray(c_d[key]), np.asarray(ref_d[key]), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(v_d[key][0]), np.asarray(ref_d[key]), atol=1e-5, rtol=1e-5
        )

    # Lazy topology fails closed when pairs=None and succeeds with explicit pairs.
    lazy_topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1)],
        dihedrals=[(0, 1, 2, 3)],
        exclude_bonds=True,
        eager_nonbonded_pair_limit=0,
    )
    lazy_term = NonbondedPotential(
        sigma=[1.0, 1.1, 0.95, 1.05],
        epsilon=[0.2, 0.3, 0.25, 0.15],
        charges=[0.6, -0.4, 0.3, -0.5],
        cutoff=2.5,
        topology=lazy_topology,
        lj_one_four_scale=0.5,
        coulomb_one_four_scale=0.8333333,
        lambda_lj=0.6,
        lambda_electrostatics=0.7,
    )
    with pytest.raises(
        ValueError,
        match="lazy topology requires a runtime nonbonded pair provider",
    ):
        lazy_term.energy_forces_dlambda(positions)
    explicit_pairs = mx.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=mx.int32)
    le, lf, ld = mx.compile(
        mx.vmap(lambda pos: lazy_term.energy_forces_dlambda(pos, pairs=explicit_pairs))
    )(batch)
    np.testing.assert_allclose(np.asarray(le[0]), np.asarray(ref_e), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(lf[0]), np.asarray(ref_f), atol=1e-5, rtol=1e-5)
    for key in ("lambda_lj", "lambda_electrostatics"):
        np.testing.assert_allclose(
            np.asarray(ld[key][0]), np.asarray(ref_d[key]), atol=1e-5, rtol=1e-5
        )

    # NBFIX overrides and cutoff=None trace and match eager energy_forces.
    for extra in (
        dict(
            cutoff=2.5,
            nbfix_pairs=[(0, 2)],
            nbfix_sigma=[1.25],
            nbfix_epsilon=[0.4],
        ),
        dict(cutoff=None, lj_shift=False, coulomb_shift=False),
    ):
        term = NonbondedPotential(
            sigma=[1.0, 1.1, 0.95, 1.05],
            epsilon=[0.2, 0.3, 0.25, 0.15],
            charges=[0.6, -0.4, 0.3, -0.5],
            lambda_lj=0.55,
            lambda_electrostatics=0.65,
            **extra,
        )
        e0, f0, d0 = term.energy_forces_dlambda(positions)
        e_ref, f_ref = term.energy_forces(positions)
        np.testing.assert_allclose(np.asarray(e0), np.asarray(e_ref), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(f0), np.asarray(f_ref), atol=1e-5, rtol=1e-5)
        ev, fv, dv = mx.compile(mx.vmap(term.energy_forces_dlambda))(batch)
        np.testing.assert_allclose(np.asarray(ev[0]), np.asarray(e0), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(fv[0]), np.asarray(f0), atol=1e-5, rtol=1e-5)
        for key in ("lambda_lj", "lambda_electrostatics"):
            np.testing.assert_allclose(
                np.asarray(dv[key][0]), np.asarray(d0[key]), atol=1e-5, rtol=1e-5
            )


@pytest.mark.gpu
@pytest.mark.parametrize(("lambda_lj", "lambda_coulomb"), [(0.55, 0.7), (1.0, 1.0)])
def test_energy_forces_dlambda_metal_parity_eager_compiled_and_vmapped(
    monkeypatch, lambda_lj, lambda_coulomb
):
    from tests.helpers.metal import metal_device

    positions_np = np.asarray(
        [[0.0, 0.0, 0.0], [1.25, 0.15, 0.0], [0.2, 1.45, 0.3], [1.6, 1.35, -0.2]],
        dtype=np.float32,
    )
    shifted_np = positions_np + np.asarray(
        [[0.0, 0.0, 0.0], [0.08, -0.04, 0.02], [-0.05, 0.06, -0.03], [0.03, 0.02, 0.05]],
        dtype=np.float32,
    )
    term_kwargs = dict(
        sigma=[1.0, 1.1, 0.95, 1.05],
        epsilon=[0.2, 0.3, 0.25, 0.15],
        charges=[0.6, -0.4, 0.3, -0.5],
        cutoff=2.4,
        switch_distance=1.8,
        lj_shift=True,
        coulomb_shift=True,
        lambda_lj=lambda_lj,
        lambda_electrostatics=lambda_coulomb,
        exception_pairs=[(0, 1)],
        exception_charge_products=[-0.12],
        exception_sigma=[1.05],
        exception_epsilon=[0.18],
    )
    cpu_cell = Cell.cubic(8.0)
    cpu_term = NonbondedPotential(**term_kwargs)
    cpu_e0, cpu_f0, cpu_d0 = cpu_term.energy_forces_dlambda(mx.array(positions_np), cell=cpu_cell)
    cpu_e1, cpu_f1, cpu_d1 = cpu_term.energy_forces_dlambda(mx.array(shifted_np), cell=cpu_cell)
    cpu_ref = (
        np.asarray([cpu_e0, cpu_e1], dtype=np.float32),
        np.asarray(mx.stack([cpu_f0, cpu_f1]), dtype=np.float32),
        {
            key: np.asarray([cpu_d0[key], cpu_d1[key]], dtype=np.float32)
            for key in ("lambda_lj", "lambda_electrostatics")
        },
    )

    with metal_device(monkeypatch):
        gpu_cell = Cell.cubic(8.0)
        gpu_term = NonbondedPotential(**term_kwargs)
        gpu_pos = mx.array(positions_np)
        gpu_batch = mx.array(np.stack([positions_np, shifted_np]))
        explicit_pairs = mx.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=mx.int32)

        for label, result in (
            ("eager", gpu_term.energy_forces_dlambda(gpu_pos, cell=gpu_cell)),
            (
                "compiled",
                mx.compile(lambda pos: gpu_term.energy_forces_dlambda(pos, cell=gpu_cell))(
                    gpu_pos
                ),
            ),
            (
                "compiled_pairs",
                mx.compile(
                    lambda pos: gpu_term.energy_forces_dlambda(
                        pos, cell=gpu_cell, pairs=explicit_pairs
                    )
                )(gpu_pos),
            ),
        ):
            e, f, d = result
            mx.eval(e, f, d["lambda_lj"], d["lambda_electrostatics"])
            np.testing.assert_allclose(
                np.asarray(e), cpu_ref[0][0], atol=2e-5, rtol=2e-5, err_msg=label
            )
            np.testing.assert_allclose(
                np.asarray(f), cpu_ref[1][0], atol=2e-5, rtol=2e-5, err_msg=label
            )
            for key in ("lambda_lj", "lambda_electrostatics"):
                np.testing.assert_allclose(
                    np.asarray(d[key]), cpu_ref[2][key][0], atol=2e-5, rtol=2e-5, err_msg=label
                )

        for label, fn in (
            ("vmap", mx.vmap(lambda pos: gpu_term.energy_forces_dlambda(pos, cell=gpu_cell))),
            (
                "compiled_vmap",
                mx.compile(
                    mx.vmap(lambda pos: gpu_term.energy_forces_dlambda(pos, cell=gpu_cell))
                ),
            ),
        ):
            ve, vf, vd = fn(gpu_batch)
            mx.eval(ve, vf, vd["lambda_lj"], vd["lambda_electrostatics"])
            np.testing.assert_allclose(
                np.asarray(ve), cpu_ref[0], atol=2e-5, rtol=2e-5, err_msg=label
            )
            np.testing.assert_allclose(
                np.asarray(vf), cpu_ref[1], atol=2e-5, rtol=2e-5, err_msg=label
            )
            for key in ("lambda_lj", "lambda_electrostatics"):
                np.testing.assert_allclose(
                    np.asarray(vd[key]), cpu_ref[2][key], atol=2e-5, rtol=2e-5, err_msg=label
                )


@pytest.mark.parametrize("exception", [False, True])
@pytest.mark.parametrize("softened", ["lj", "electrostatics"])
def test_overlap_masks_only_the_hard_component_during_staged_decoupling(exception, softened):
    kwargs = {}
    if exception:
        kwargs.update(
            exception_pairs=[(0, 1)],
            exception_sigma=[1.0],
            exception_epsilon=[0.2],
            exception_charge_products=[-1.0],
        )
    term = NonbondedPotential(
        [1., 1.], [0.2, 0.2], [1., -1.],
        cutoff=None, lj_shift=False, coulomb_constant=1.0,
        lambda_lj=0.5 if softened == "lj" else 1.0,
        lambda_electrostatics=0.5 if softened == "electrostatics" else 1.0,
        **kwargs,
    )
    positions = mx.zeros((2, 3))
    # At lambda=0.5 the two soft denominators are both 0.5*(1-0.5)^2.
    # The hard component uses the same zero-distance mask as at (1, 1).
    expected_lj = 0.4 * (8**2 - 8) if softened == "lj" else 0.0
    expected_coul = -0.5 / np.sqrt(0.125) if softened == "electrostatics" else 0.0
    energy, forces, d = term.energy_forces_dlambda(positions)
    np.testing.assert_allclose(energy, expected_lj + expected_coul, rtol=1e-6)
    np.testing.assert_array_equal(forces, np.zeros((2, 3)))
    np.testing.assert_allclose(d["lambda_lj"], 236.8 if softened == "lj" else 0, rtol=1e-6)
    np.testing.assert_allclose(
        d["lambda_electrostatics"],
        -2.0 / np.sqrt(0.125) if softened == "electrostatics" else 0,
        rtol=1e-6,
    )
