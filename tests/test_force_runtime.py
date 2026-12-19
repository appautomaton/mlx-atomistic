import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell
from mlx_atomistic.force_runtime import _ExclusiveRouteProfiler, _PreparedForcePipeline
from mlx_atomistic.neighbors import NeighborListManager


class _FallbackTerm:
    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        return mx.sum(positions * 0.0), -2.0 * positions


class _PreparedTerm:
    def __init__(self):
        self.prepare_calls = 0
        self.force_calls = 0

    def _prepare_force_binding(self, cell, pairs):
        self.prepare_calls += 1
        return (cell, pairs)

    def _forces_from_binding(self, positions, binding):
        self.force_calls += 1
        cell, pairs = binding
        assert cell is not None
        assert pairs is not None
        return mx.ones_like(positions)


def test_prepared_pipeline_preserves_generic_force_fallback():
    positions = mx.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    pipeline = _PreparedForcePipeline.prepare(
        (_FallbackTerm(),),
        cell=None,
    )

    forces = pipeline.bind(None).forces(positions)

    np.testing.assert_allclose(np.asarray(forces), -2.0 * np.asarray(positions))


def test_prepared_pipeline_accumulates_multiple_force_terms():
    positions = mx.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    pipeline = _PreparedForcePipeline.prepare(
        (_FallbackTerm(), _FallbackTerm()),
        cell=None,
    )

    forces = pipeline.bind(None).forces(positions)

    np.testing.assert_allclose(np.asarray(forces), -4.0 * np.asarray(positions))


def test_prepared_pipeline_profiles_real_aggregation_without_noop_redistribution():
    positions = mx.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    profiler = _ExclusiveRouteProfiler()
    pipeline = _PreparedForcePipeline.prepare(
        (_FallbackTerm(), _FallbackTerm()),
        cell=None,
        route_profiler=profiler,
    )

    forces = pipeline.bind(None).forces(positions)
    mx.eval(forces)
    routes = profiler.report()["routes"]

    assert routes["force_term_aggregation"]["count"] == 1
    assert "virtual_site_force_redistribution" not in routes
    assert "force_aggregation" not in routes


def test_prepared_pipeline_binds_once_per_neighbor_generation():
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    cell = Cell.cubic(6.0)
    manager = NeighborListManager(cell, cutoff=1.5, skin=0.4)
    first_list = manager.update(positions)
    term = _PreparedTerm()
    pipeline = _PreparedForcePipeline.prepare((term,), cell=cell)

    first = pipeline.bind(first_list)
    repeated = pipeline.bind(first_list)
    first_forces = repeated.forces(mx.array(positions))

    moved = positions.copy()
    moved[0, 0] += 0.21
    second_list = manager.update(moved)
    second = pipeline.bind(second_list)
    second_forces = second.forces(mx.array(moved))

    assert repeated is first
    assert second is not first
    assert term.prepare_calls == 2
    assert term.force_calls == 2
    np.testing.assert_array_equal(np.asarray(first_forces), np.ones_like(positions))
    np.testing.assert_array_equal(np.asarray(second_forces), np.ones_like(positions))


def test_bound_pipeline_splits_pme_and_bonded_forces_across_neighbor_changes():
    from mlx_atomistic.forcefields import (
        HarmonicAnglePotential,
        HarmonicBondPotential,
        NonbondedPotential,
    )
    from mlx_atomistic.pme import PMEConfig

    cell = Cell.cubic(12.0)
    positions = mx.array(
        [
            [1.0, 1.0, 1.0],
            [2.1, 1.05, 1.0],
            [2.5, 2.1, 1.2],
            [6.0, 6.2, 5.8],
        ],
        dtype=mx.float32,
    )
    bond = HarmonicBondPotential([(0, 1), (1, 2)], k=[300.0, 250.0], length=[1.1, 1.2])
    angle = HarmonicAnglePotential([(0, 1, 2)], k=[50.0], angle=[1.9])
    pme_term = NonbondedPotential(
        sigma=[3.0, 3.0, 3.0, 3.2],
        epsilon=[0.1, 0.1, 0.1, 0.15],
        charges=[0.5, -0.5, 0.25, -0.25],
        cutoff=4.0,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(12, 12, 12), alpha=0.35, real_cutoff=4.0),
    ).bind_pme_plan(cell)

    inner_manager = NeighborListManager(cell, cutoff=4.0, skin=0.5)
    outer_manager = NeighborListManager(cell, cutoff=4.0, skin=1.5)
    inner_list = inner_manager.update(positions)
    outer_list = outer_manager.update(positions)

    pipeline = _PreparedForcePipeline.prepare((bond, angle, pme_term), cell=cell)
    inner_bound = pipeline.bind(inner_list)
    outer_bound = pipeline.bind(outer_list)

    assert inner_bound.has_split_forces is True
    assert outer_bound.has_split_forces is True
    assert inner_bound._split_signature == outer_bound._split_signature

    indep_inner, dep_inner = inner_bound.split_forces(positions)
    full_inner = inner_bound.forces(positions)
    np.testing.assert_allclose(
        np.asarray(indep_inner + dep_inner),
        np.asarray(full_inner),
        rtol=1.0e-5,
        atol=1.0e-5,
    )

    # Reusing the neighbor-independent half with a newly bound neighbor list
    # (outer promotion or rebuild at the same positions) matches full forces.
    dep_outer = outer_bound.neighbor_dependent_forces(positions)
    full_outer = outer_bound.forces(positions)
    np.testing.assert_allclose(
        np.asarray(indep_inner + dep_outer),
        np.asarray(full_outer),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(pipeline.forces_with_neighbors(positions, outer_list)),
        np.asarray(full_outer),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_bound_pipeline_has_split_forces_only_when_both_partitions_present():
    from mlx_atomistic.forcefields import HarmonicBondPotential

    bond_only = _PreparedForcePipeline.prepare(
        (HarmonicBondPotential([(0, 1)], k=10.0, length=1.0),),
        cell=None,
    ).bind(None)
    assert bond_only.has_neighbor_independent_forces is True
    assert bond_only.has_neighbor_dependent_forces is False
    assert bond_only.has_split_forces is False

    dependent_only = _PreparedForcePipeline.prepare(
        (_FallbackTerm(),),
        cell=None,
    ).bind(None)
    assert dependent_only.has_neighbor_independent_forces is False
    assert dependent_only.has_neighbor_dependent_forces is True
    assert dependent_only.has_split_forces is False

    mixed = _PreparedForcePipeline.prepare(
        (HarmonicBondPotential([(0, 1)], k=10.0, length=1.0), _FallbackTerm()),
        cell=None,
    ).bind(None)
    assert mixed.has_split_forces is True


def test_split_capabilities_are_inspected_once_per_neighbor_binding(monkeypatch):
    import mlx_atomistic.force_runtime as runtime

    calls = []
    supports_split = runtime._binding_supports_split

    def record(term, binding):
        calls.append(term)
        return supports_split(term, binding)

    monkeypatch.setattr(runtime, "_binding_supports_split", record)
    cell = Cell.cubic(10.0)
    pipeline = _PreparedForcePipeline.prepare((_FallbackTerm(),), cell=cell)
    manager = NeighborListManager(cell, cutoff=3.0, skin=0.5)
    for distance in (1.0, 2.0):
        positions = mx.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
        binding = pipeline.bind(manager.update(positions))
        assert binding.has_neighbor_dependent_forces
        assert not binding.has_neighbor_independent_forces
        assert not binding.has_split_forces
    assert len(calls) == 2


def test_bonded_potentials_preserve_mlx_autograd_for_parameters():
    from mlx_atomistic.forcefields import (
        HarmonicAnglePotential,
        HarmonicBondPotential,
        PeriodicDihedralPotential,
        PositionalRestraintPotential,
        RBDihedralPotential,
    )

    positions = mx.array(
        [
            [0.0, 0.0, 0.0],
            [1.3, 0.0, 0.0],
            [1.3, 1.1, 0.0],
            [1.3, 1.1, 1.2],
        ],
        dtype=mx.float32,
    )

    def bond_energy_k(k):
        return HarmonicBondPotential([(0, 1)], k=k, length=1.0).potential_energy(positions)

    def bond_energy_r0(r0):
        return HarmonicBondPotential([(0, 1)], k=5.0, length=r0).potential_energy(positions)

    grad_k_scalar = mx.grad(bond_energy_k)(mx.array(5.0, dtype=mx.float32))
    grad_k_vec = mx.grad(bond_energy_k)(mx.array([5.0], dtype=mx.float32))
    grad_r0 = mx.grad(bond_energy_r0)(mx.array([1.0], dtype=mx.float32))

    # r = 1.3, r0 = 1.0 => dE/dk = 0.5 * (0.3)^2 = 0.045, dE/dr0 = -k * (r - r0) = -1.5
    np.testing.assert_allclose(float(grad_k_scalar), 0.5 * 0.3 * 0.3, atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(grad_k_vec), [0.5 * 0.3 * 0.3], atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(grad_r0), [-1.5], atol=1.0e-5)

    def angle_energy_k(k):
        return HarmonicAnglePotential([(0, 1, 2)], k=k, angle=1.0).potential_energy(positions)

    grad_angle_k = float(mx.grad(angle_energy_k)(mx.array(2.0, dtype=mx.float32)))
    expected_theta = 0.5 * np.pi
    np.testing.assert_allclose(grad_angle_k, 0.5 * (expected_theta - 1.0) ** 2, atol=1.0e-5)

    def dihedral_energy_k(k):
        return PeriodicDihedralPotential(
            [(0, 1, 2, 3)],
            k=k,
            periodicity=1.0,
            phase=0.0,
        ).potential_energy(positions)

    grad_dihedral_k = float(mx.grad(dihedral_energy_k)(mx.array(2.0, dtype=mx.float32)))
    assert np.isfinite(grad_dihedral_k)
    assert grad_dihedral_k > 0.0

    def rb_energy_c0(c0):
        return RBDihedralPotential(
            [(0, 1, 2, 3)],
            c0=c0,
            c1=0.0,
            c2=0.0,
            c3=0.0,
            c4=0.0,
            c5=0.0,
        ).potential_energy(positions)

    np.testing.assert_allclose(float(mx.grad(rb_energy_c0)(mx.array(1.0))), 1.0, atol=1.0e-6)

    ref = mx.zeros_like(positions)

    def restraint_energy_k(k):
        return PositionalRestraintPotential(
            ref,
            [False, True, False, False],
            k=k,
        ).potential_energy(positions)

    np.testing.assert_allclose(
        float(mx.grad(restraint_energy_k)(mx.array(2.0))),
        0.5 * 1.3 * 1.3,
        atol=1.0e-5,
    )


def test_bound_pipeline_forwards_base_forces_epilogue_to_split_term():
    from mlx_atomistic.force_runtime import _ExclusiveRouteProfiler
    from mlx_atomistic.forcefields import HarmonicBondPotential

    class _EpilogueSplitTerm:
        name = "epilogue_split"
        _supports_base_forces_epilogue = True

        def __init__(self) -> None:
            self.base_forces_calls: list[bool] = []

        def _prepare_force_binding(self, cell, pairs):
            del cell, pairs
            return ("binding",)

        def _neighbor_independent_forces_from_binding(
            self,
            positions,
            binding,
            *,
            include_sparse_corrections=True,
            base_forces=None,
        ):
            del binding, include_sparse_corrections
            self.base_forces_calls.append(base_forces is not None)
            indep = mx.ones_like(positions) * 2.0
            return indep if base_forces is None else base_forces + indep

        def _neighbor_dependent_forces_from_binding(self, positions, binding):
            del binding
            return mx.ones_like(positions) * 3.0

        def _forces_from_binding(self, positions, binding):
            del binding
            return mx.ones_like(positions) * 5.0

    positions = mx.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=mx.float32)
    bond = HarmonicBondPotential([(0, 1)], k=10.0, length=1.0)
    term = _EpilogueSplitTerm()
    pipeline = _PreparedForcePipeline.prepare((bond, term), cell=None)
    bound = pipeline.bind(None)
    indep, dep = bound.split_forces(positions)
    full = bound.forces(positions)

    assert term.base_forces_calls == [True]
    np.testing.assert_allclose(
        np.asarray(indep + dep),
        np.asarray(full),
        rtol=1e-6,
        atol=1e-6,
    )

    profiled_pipeline = _PreparedForcePipeline.prepare(
        (bond, term),
        cell=None,
        route_profiler=_ExclusiveRouteProfiler(),
    )
    profiled_bound = profiled_pipeline.bind(None)
    profiled_indep = profiled_bound.neighbor_independent_forces(positions)
    assert term.base_forces_calls == [True, False]
    np.testing.assert_allclose(
        np.asarray(profiled_indep),
        np.asarray(indep),
        rtol=1e-6,
        atol=1e-6,
    )


def test_fused_bonded_binding_caches_flattened_buffers_and_counts():
    from mlx_atomistic.charmm_terms import CHARMMCMAPPotential
    from mlx_atomistic.forcefields import (
        HarmonicAnglePotential,
        HarmonicBondPotential,
        ImproperDihedralPotential,
        PeriodicDihedralPotential,
        _FusedBondedForceBinding,
        _FusedSparsePMECorrectionBinding,
    )

    bond = HarmonicBondPotential([(0, 1), (1, 2)], k=[10.0, 20.0], length=[1.0, 1.1])
    angle = HarmonicAnglePotential([(0, 1, 2)], k=[5.0], angle=[1.5])
    dihedral = PeriodicDihedralPotential((), k=0.0, periodicity=1.0, phase=0.0)
    improper = ImproperDihedralPotential((), k=0.0, periodicity=1.0, phase=0.0)
    cmap = CHARMMCMAPPotential((), np.zeros((1, 4, 4), dtype=np.float32), ())
    binding = _FusedBondedForceBinding(
        term_indices=frozenset({0, 1}),
        box_lengths=mx.array([10.0, 10.0, 10.0], dtype=mx.float32),
        bond=bond,
        angle=angle,
        dihedral=dihedral,
        improper=improper,
        cmap=cmap,
    )
    corrections = _FusedSparsePMECorrectionBinding(
        pairs=mx.array([[0, 2]], dtype=mx.int32),
        charge_products=mx.array([-0.25], dtype=mx.float32),
        lj_sigma=mx.array([0.3], dtype=mx.float32),
        lj_epsilon=mx.array([0.1], dtype=mx.float32),
        coulomb_constant=138.935458,
    )

    assert binding._bond_atoms_flat.shape == (4,)
    assert binding._angle_atoms_flat.shape == (3,)
    assert binding._base_total == 3
    assert corrections.pairs_flat.shape == (2,)
    assert corrections.pair_count == 1
    assert corrections.coulomb_array.shape == (1,)
