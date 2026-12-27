from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import (
    MLXCompatibilityError,
    build_mlx_system_from_artifact,
    load_prepared_mlx_artifact,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.md import LangevinThermostat, SimulationConfig, simulate_npt, simulate_nvt
from mlx_atomistic.prep.io import load_prepared_system, save_prepared_system
from mlx_atomistic.prep.schema import (
    ARTIFACT_VERSION,
    PreparedSystem,
    PreparedSystemMetadata,
    empty_indices,
)
from mlx_atomistic.topology import Topology
from mlx_atomistic.virtual_sites import (
    TIP4P_EW_HOH_ANGLE_DEGREES,
    TIP4P_EW_OH_DISTANCE_ANGSTROM,
    TIP4P_EW_OM_DISTANCE_ANGSTROM,
    LocalCoordinates,
    OutOfPlane,
    ThreeParticleAverage,
    TwoParticleAverage,
    VirtualSiteManager,
    compute_virtual_site_positions,
    redistribute_virtual_site_force,
    tip4p_ew_reference_positions,
    tip4p_ew_virtual_site,
)


class TestTwoParticleAverage:
    def test_midpoint(self):
        site = TwoParticleAverage(particle1=0, particle2=1, weight1=0.5, weight2=0.5)
        positions = mx.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=mx.float32
        )
        result = site.compute_position(positions)
        expected = mx.array([1.0, 0.0, 0.0], dtype=mx.float32)
        np.testing.assert_allclose(np.asarray(result), np.asarray(expected), atol=1e-6)

    def test_weighted_average(self):
        site = TwoParticleAverage(particle1=0, particle2=1, weight1=0.3, weight2=0.7)
        positions = mx.array(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=mx.float32
        )
        result = site.compute_position(positions)
        expected = mx.array([7.0, 0.0, 0.0], dtype=mx.float32)
        np.testing.assert_allclose(np.asarray(result), np.asarray(expected), atol=1e-6)

    def test_parent_atoms(self):
        site = TwoParticleAverage(particle1=2, particle2=5, weight1=1.0, weight2=0.0)
        assert site.parent_atoms == (2, 5)

    def test_rejects_negative_indices(self):
        with pytest.raises(ValueError, match="non-negative"):
            TwoParticleAverage(particle1=-1, particle2=1, weight1=0.5, weight2=0.5)

    def test_rejects_same_particles(self):
        with pytest.raises(ValueError, match="distinct"):
            TwoParticleAverage(particle1=0, particle2=0, weight1=0.5, weight2=0.5)


class TestThreeParticleAverage:
    def test_equal_weights(self):
        site = ThreeParticleAverage(
            particle1=0, particle2=1, particle3=2,
            weight1=1.0 / 3, weight2=1.0 / 3, weight3=1.0 / 3,
        )
        positions = mx.array(
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
            dtype=mx.float32,
        )
        result = site.compute_position(positions)
        expected = mx.array([1.0, 1.0, 0.0], dtype=mx.float32)
        np.testing.assert_allclose(np.asarray(result), np.asarray(expected), atol=1e-6)

    def test_parent_atoms(self):
        site = ThreeParticleAverage(
            particle1=0, particle2=1, particle3=2,
            weight1=1.0, weight2=0.0, weight3=0.0,
        )
        assert site.parent_atoms == (0, 1, 2)

    def test_rejects_non_distinct(self):
        with pytest.raises(ValueError, match="distinct"):
            ThreeParticleAverage(
                particle1=0, particle2=0, particle3=1,
                weight1=0.5, weight2=0.3, weight3=0.2,
            )


class TestOutOfPlane:
    def test_planar_molecule(self):
        positions = mx.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=mx.float32,
        )
        site = OutOfPlane(
            particle1=0, particle2=1, particle3=2,
            weight1=0.0, weight2=0.0, weight3=0.0,
            distance=1.0,
        )
        result = site.compute_position(positions)
        assert abs(float(result[2])) > 0.5

    def test_parent_atoms(self):
        site = OutOfPlane(
            particle1=0, particle2=1, particle3=2,
            weight1=0.0, weight2=0.0, weight3=0.0,
            distance=0.5,
        )
        assert site.parent_atoms == (0, 1, 2)


class TestLocalCoordinates:
    def test_zero_offsets_at_origin(self):
        positions = mx.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=mx.float32,
        )
        site = LocalCoordinates(
            particle1=0, particle2=1, particle3=2,
            weight1=1.0, weight2=0.0, weight3=0.0,
            local_x=0.0, local_y=0.0, local_z=0.0,
        )
        result = site.compute_position(positions)
        np.testing.assert_allclose(np.asarray(result), [0.0, 0.0, 0.0], atol=1e-6)

    def test_x_offset_along_bond(self):
        positions = mx.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=mx.float32,
        )
        site = LocalCoordinates(
            particle1=0, particle2=1, particle3=2,
            weight1=1.0, weight2=0.0, weight3=0.0,
            local_x=0.5, local_y=0.0, local_z=0.0,
        )
        result = site.compute_position(positions)
        np.testing.assert_allclose(np.asarray(result)[0], 0.5, atol=1e-6)

    def test_z_offset_perpendicular(self):
        positions = mx.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=mx.float32,
        )
        site = LocalCoordinates(
            particle1=0, particle2=1, particle3=2,
            weight1=1.0, weight2=0.0, weight3=0.0,
            local_x=0.0, local_y=0.0, local_z=1.0,
        )
        result = site.compute_position(positions)
        assert abs(float(result[2])) > 0.9


class TestComputeVirtualSitePositions:
    def test_empty(self):
        result = compute_virtual_site_positions((), mx.array([[0.0, 0.0, 0.0]], dtype=mx.float32))
        assert np.asarray(result).shape == (0, 3)

    def test_multiple_sites(self):
        positions = mx.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            dtype=mx.float32,
        )
        sites = (
            TwoParticleAverage(particle1=0, particle2=1, weight1=0.5, weight2=0.5),
            ThreeParticleAverage(
                particle1=0, particle2=1, particle3=2,
                weight1=1.0 / 3, weight2=1.0 / 3, weight3=1.0 / 3,
            ),
        )
        result = compute_virtual_site_positions(sites, positions)
        assert np.asarray(result).shape == (2, 3)
        np.testing.assert_allclose(np.asarray(result[0]), [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(
            np.asarray(result[1]), [2.0 / 3, 2.0 / 3, 0.0], atol=1e-5
        )


class TestVirtualSiteForceRedistribution:
    def test_linear_site_force_redistributes_to_parent_atoms(self):
        site = TwoParticleAverage(particle1=0, particle2=1, weight1=0.25, weight2=0.75)
        manager = VirtualSiteManager((site,), n_real_atoms=2)
        positions = mx.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            dtype=mx.float32,
        )
        extended_positions = manager.extend_positions(positions)
        forces = mx.array(
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [-4.0, 8.0, 2.0]],
            dtype=mx.float32,
        )

        redistributed = manager.redistribute_forces(forces, extended_positions)

        expected = np.asarray(
            [[0.0, 2.0, 0.5], [-3.0, 8.0, 1.5]],
            dtype=np.float32,
        )
        np.testing.assert_allclose(np.asarray(redistributed), expected, atol=1e-6)


class _VirtualQuadraticForce:
    name = "virtual_quadratic"
    supports_virial = True

    def __init__(self, target):
        self.target = mx.array(target, dtype=mx.float32)

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        displacement = positions[2] - self.target
        energy = 0.5 * mx.sum(displacement * displacement)
        forces = mx.zeros_like(positions).at[2].add(-displacement)
        return energy, forces


class _VirtualXEnergy:
    name = "virtual_x"
    supports_virial = True

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        return positions[2, 0], mx.zeros_like(positions)


def _tip4p_prepared_system() -> PreparedSystem:
    positions = tip4p_ew_reference_positions()
    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source={"kind": "test"},
        selections={"atom_count": 4, "hydrogen_count": 2, "water_atom_count": 4},
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="tip4p_ew_test",
        compatibility_report={
            "engine": "mlx_atomistic",
            "production_force_field": True,
            "hydrogens_present": True,
            "hydrogen_count": 2,
            "water_present": True,
            "supported_terms": ["virtual_site", "nonbonded_lj_coulomb"],
            "required_terms": ["virtual_site", "nonbonded_lj_coulomb"],
            "unsupported_terms": [],
            "rejected_terms": [],
            "virtual_sites_present": True,
            "water_model": "tip4p_ew",
            "term_counts": {"virtual_site": 1},
        },
    )
    return PreparedSystem(
        metadata=metadata,
        symbols=np.asarray(["O", "H", "H", "M"], dtype=str),
        atom_names=np.asarray(["O", "H1", "H2", "M"], dtype=str),
        atom_types=np.asarray(["OW", "HW", "HW", "MW"], dtype=str),
        residue_names=np.asarray(["WAT", "WAT", "WAT", "WAT"], dtype=str),
        residue_ids=np.asarray([1, 1, 1, 1], dtype=np.int32),
        chain_ids=np.asarray(["A", "A", "A", "A"], dtype=str),
        positions=positions,
        velocities=np.zeros_like(positions, dtype=np.float32),
        masses=np.asarray([15.999, 1.008, 1.008, 0.0], dtype=np.float32),
        charges=np.asarray([0.0, 0.52422, 0.52422, -1.04844], dtype=np.float32),
        sigma=np.asarray([3.16435, 1.0, 1.0, 1.0], dtype=np.float32),
        epsilon=np.asarray([0.680946, 0.0, 0.0, 0.0], dtype=np.float32),
        bonds=empty_indices(2),
        bond_k=np.asarray([], dtype=np.float32),
        bond_length=np.asarray([], dtype=np.float32),
        angles=empty_indices(3),
        angle_k=np.asarray([], dtype=np.float32),
        angle_theta=np.asarray([], dtype=np.float32),
        dihedrals=empty_indices(4),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=empty_indices(2),
        ligand_mask=np.zeros((4,), dtype=bool),
        receptor_mask=np.zeros((4,), dtype=bool),
        restraint_mask=np.zeros((4,), dtype=bool),
        reference_positions=positions.copy(),
        virtual_site_parent_atoms=np.asarray([[0, 1, 2, 3]], dtype=np.int32),
        virtual_site_weights=np.asarray(
            [[0.78664654, 0.10667673, 0.10667673, 0.0]],
            dtype=np.float32,
        ),
        virtual_site_types=np.asarray(["tip4p_ew"], dtype=str),
    )


def _interleaved_tip4p():
    """One rigid water across a box edge, with the M site between O and H1."""
    base = _tip4p_prepared_system()
    order = np.array([0, 3, 1, 2])
    constraints = np.array([[0, 2], [0, 3], [2, 3]], dtype=np.int32)
    xyz = base.positions[order]
    distances = np.linalg.norm(xyz[constraints[:, 0]] - xyz[constraints[:, 1]], axis=1)
    positions = (xyz + np.array([9.95, 5.0, 5.0], dtype=np.float32)) % 10
    fields = {
        name: values[order]
        for name, values in vars(base).items()
        if isinstance(values, np.ndarray) and values.shape[:1] == (4,)
    }
    fields.update(
        positions=positions,
        reference_positions=positions.copy(),
        cell_lengths=np.full(3, 10.0, dtype=np.float32),
        water_mask=np.ones(4, dtype=bool),
        molecule_ids=np.zeros(4, dtype=np.int32),
        charges=np.zeros(4, dtype=np.float32),
        virtual_site_parent_atoms=np.array([[0, 2, 3, 1]], dtype=np.int32),
        constraints=constraints,
        constraint_distance=distances,
    )
    return replace(base, **fields)


@pytest.mark.parametrize("method", ["steepest_descent", "l-bfgs", "conjugate_gradient"])
def test_minimizer_uses_one_periodic_site_geometry_for_pairs_and_force(method):
    from mlx_atomistic.minimize import minimize_energy
    from mlx_atomistic.neighbors import NeighborListManager

    cell = Cell.cubic(10)
    manager = VirtualSiteManager((tip4p_ew_virtual_site(0, 1, 2),), n_real_atoms=3)
    neighbors = NeighborListManager(cell, cutoff=3.0, skin=0.5)
    real = _interleaved_tip4p().positions[[0, 2, 3]]
    seen = []

    class SiteWell:
        def energy_forces(self, positions, cell, pairs):
            assert pairs is not None and positions.shape == (4, 3)
            seen.append(np.asarray(positions[3]))
            displacement = cell.minimum_image(positions[3] - positions[0])
            forces = mx.zeros_like(positions).at[3].add(-displacement)
            forces = forces.at[0].add(displacement)
            return 0.5 * mx.sum(displacement**2), forces

    result = minimize_energy(
        real, SiteWell(), cell=cell, virtual_sites=manager, neighbor_manager=neighbors,
        max_steps=1, method=method, record_trajectory=True,
    )
    assert result.positions.shape == (3, 3)
    np.testing.assert_allclose(
        seen[0], [9.95 + TIP4P_EW_OM_DISTANCE_ANGSTROM, 5.0, 5.0], atol=2e-6,
    )
    np.testing.assert_allclose(
        np.asarray(result.forces_history[0]).sum(axis=0), np.zeros(3), atol=1e-6,
    )
    assert neighbors.reference_positions.shape == (4, 3)


def test_rigid_water_startup_keeps_neighbor_layout_and_uses_constraint_dof(monkeypatch):
    from mlx_atomistic.constraints import SettleWaterConstraints
    from mlx_atomistic.neighbors import NeighborListManager
    from mlx_atomistic.prep import runner

    prepared = _interleaved_tip4p()
    # The declared force cutoff must match the short neighbor list below.
    metadata = replace(prepared.metadata, protocol_metadata={"nonbonded": {"cutoff": 3.0}})
    prepared = replace(prepared, metadata=metadata)
    bundle = runner.build_mlx_simulation_bundle(prepared, require_production=True)
    assert isinstance(bundle.constraints, SettleWaterConstraints)
    neighbors = NeighborListManager(bundle.system.cell, cutoff=3.0, skin=0.5)
    monkeypatch.setattr(runner, "_production_neighbor_manager", lambda *a, **k: neighbors)
    captured = {}

    def capture_output(target, result, **kwargs):
        captured.update(kwargs["metadata"])

    monkeypatch.setattr(runner, "_save_trajectory", capture_output)
    result = runner.run_mlx(
        prepared, steps=1, minimize_steps=1, equilibration_steps=0, temperature=300.0,
        out="in-memory.npz",
        require_production=True, retain_diagnostics=True, sample_interval=1, restraint_k=0.0,
    )
    # Three real atoms, three distance constraints, and removal of center-of-mass motion.
    assert float(result.temperature[0]) == pytest.approx(300.0, abs=2e-4)
    assert not result.pressure_measured and not result.virial_measured
    assert captured["pressure_diagnostics"] is False
    assert captured["pressure_diagnostics_reason"] == (
        "disabled_virtual_sites_without_molecular_pressure"
    )
    assert neighbors.reference_positions.shape == (4, 3)
    assert result.final_state.positions.shape == (3, 3)


def test_virtual_site_pressure_requires_all_parents_to_move_as_a_group():
    from mlx_atomistic.md import MonteCarloBarostat
    from mlx_atomistic.prep import simulation_from_prepared
    from mlx_atomistic.simulation import Simulation

    with pytest.raises(ValueError, match="all parents of each virtual site"):
        simulation_from_prepared(_interleaved_tip4p(), pressure_diagnostics=True)

    positions = mx.array([[1.0, 1.0, 1.0], [1.25, 1.0, 1.0]])
    manager = VirtualSiteManager((TwoParticleAverage(0, 1, 0.25, 0.75),), n_real_atoms=2)
    with pytest.raises(ValueError, match="all parents of each virtual site"):
        Simulation(
            positions, mx.zeros_like(positions), cell=Cell.cubic(8.0), virtual_sites=manager,
            barostat=MonteCarloBarostat(), molecule_ids=[0, 1], pressure_diagnostics=True,
        )

    # A grouped finite strain translates the parent center and rebuilds the site.
    observed = []
    session = Simulation(
        positions, mx.zeros_like(positions), cell=Cell.cubic(8.0), virtual_sites=manager,
        force_terms=_VirtualXEnergy(), barostat=MonteCarloBarostat(), molecule_ids=[0, 0],
        pressure_diagnostics=True,
    )
    session.run(0, reporters=(observed.append,))
    initial = next(event for event in observed if event.event_type == "diagnostic")
    assert float(initial.virial_tensor[0, 0]) == pytest.approx(-1.125, abs=1e-4)


def test_analytic_virial_cannot_ignore_virtual_sites():
    from mlx_atomistic.md import configurational_virial_tensor

    positions = mx.array(_interleaved_tip4p().positions[[0, 2, 3]])
    manager = VirtualSiteManager((tip4p_ew_virtual_site(0, 1, 2),), n_real_atoms=3)
    with pytest.raises(ValueError, match="analytic virial does not support virtual sites"):
        configurational_virial_tensor(
            positions, mx.zeros_like(positions), (_VirtualXEnergy(),),
            cell=Cell.cubic(10), pairs=None, virtual_sites=manager, virial_mode="analytic",
        )


def test_prepared_session_minimizes_and_exports_only_integrated_water_atoms():
    from mlx_atomistic import RetentionPolicy
    from mlx_atomistic.io import load_npz_trajectory
    from mlx_atomistic.prep import simulation_from_prepared

    sim = simulation_from_prepared(
        _interleaved_tip4p(), sample_interval=1, restraint_k=0.0,
        retention=RetentionPolicy.strict(max_bytes=4096),
    )
    assert sim.minimize(max_steps=1).positions.shape == (3, 3)
    sim.run(1)
    output = BytesIO()
    sim.export(output, fmt="npz")
    output.seek(0)
    record = load_npz_trajectory(output)
    assert record.symbols == ("O", "H", "H")
    assert record.sampled_positions.shape == (2, 3, 3)


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_staged_water_restores_prepared_order_and_streams_real_atoms(monkeypatch, ensemble):
    from mlx_atomistic._session.retention import estimate_export_bytes
    from mlx_atomistic.io import StreamingDCDReporter, read_dcd_frames
    from mlx_atomistic.prep import cli
    from mlx_atomistic.trajectory_adapters import _frame_topology

    prepared = _interleaved_tip4p()
    dcd = BytesIO()
    monkeypatch.setattr(
        cli, "StreamingDCDReporter", lambda target, **kwargs: StreamingDCDReporter(dcd, **kwargs)
    )
    budget = estimate_export_bytes("dcd", n_atoms=3, n_frames=2, has_cell=True).estimated_bytes
    result = cli.run_staged_protocol(
        prepared,
        config=cli.StagedProtocolConfig(
            ensemble=ensemble, minimize_steps=1, heat_steps=1, equil_steps=1, production_steps=1,
            sample_interval=1, diagnostic_interval=1, restraint_k=0.0,
        ),
        dcd_out="water.dcd", max_trajectory_bytes=budget,
    )
    assert len(dcd.getvalue()) == budget
    assert result.checkpoint.metadata["atom_count"] == 3
    assert not result.production_result.pressure_measured
    assert not result.production_result.virial_measured
    final = result.final_prepared
    final.validate()
    assert final.symbols.tolist() == ["O", "M", "H", "H"]
    real = np.asarray(result.production_result.final_state.positions)
    np.testing.assert_array_equal(final.positions[[0, 2, 3]], real)
    cell = Cell(final.cell_matrix if final.cell_matrix.size else final.cell_lengths)
    expected = tip4p_ew_virtual_site(0, 1, 2).compute_position(mx.array(real), cell=cell)
    np.testing.assert_allclose(final.positions[1], np.asarray(expected), atol=2e-6)
    dcd.seek(0)
    assert read_dcd_frames(dcd).positions.shape == (2, 3, 3)
    assert _frame_topology(final).atom_names.tolist() == ["O", "H1", "H2"]


def test_water_xtc_and_npz_match_real_atom_order(monkeypatch):
    from mlx_atomistic import trajectory_adapters
    from mlx_atomistic.prep import runner

    prepared = _interleaved_tip4p()
    xtc = []
    symbols = []

    class Writer:
        def __init__(self, path, mode):
            assert (path, mode) == ("water.xtc", "w")

        def write(self, xyz, **kwargs):
            xtc.append(xyz.copy())

        def close(self):
            pass

    monkeypatch.setattr(
        trajectory_adapters, "_import_mdtraj",
        lambda: SimpleNamespace(formats=SimpleNamespace(XTCTrajectoryFile=Writer)),
    )
    monkeypatch.setattr(
        runner, "_save_trajectory",
        lambda target, result, **kwargs: symbols.extend(kwargs["symbols"]),
    )
    result = runner.run_mlx(
        prepared, steps=1, sample_interval=1, minimize_steps=0, equilibration_steps=0,
        out="water.npz", xtc_out="water.xtc", restraint_k=0.0,
    )
    assert symbols == ["O", "H", "H"]
    np.testing.assert_allclose(
        np.concatenate(xtc), np.asarray(result.sampled_positions) / 10, atol=1e-6
    )


class TestVirtualSiteMDIntegration:
    def test_simulate_nvt_redistributes_virtual_site_forces_to_real_atoms(self):
        site = TwoParticleAverage(particle1=0, particle2=1, weight1=0.25, weight2=0.75)
        manager = VirtualSiteManager((site,), n_real_atoms=2)
        config = SimulationConfig(steps=0, pressure_diagnostics=False, virtual_sites=manager)
        positions = mx.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=mx.float32)
        velocities = mx.zeros_like(positions)

        result = simulate_nvt(
            positions,
            velocities,
            force_terms=_VirtualQuadraticForce([1.0, -2.0, 0.5]),
            config=config,
            thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
        )

        np.testing.assert_allclose(
            np.asarray(result.final_state.forces),
            [[-0.125, -0.5, 0.125], [-0.375, -1.5, 0.375]],
            atol=1e-6,
        )
        assert np.asarray(result.sampled_positions).shape == (1, 2, 3)

    def test_simulate_nvt_reconstructs_virtual_site_positions_each_timestep(self):
        site = TwoParticleAverage(particle1=0, particle2=1, weight1=0.5, weight2=0.5)
        manager = VirtualSiteManager((site,), n_real_atoms=2)
        config = SimulationConfig(
            dt=0.1,
            steps=1,
            diagnostic_interval=1,
            pressure_diagnostics=False,
            virtual_sites=manager,
        )
        positions = mx.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=mx.float32)
        velocities = mx.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=mx.float32)

        result = simulate_nvt(
            positions,
            velocities,
            force_terms=_VirtualXEnergy(),
            config=config,
            thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=1),
        )

        np.testing.assert_allclose(np.asarray(result.potential_energy[-1]), 1.2, atol=1e-6)
        assert np.asarray(result.final_state.positions).shape == (2, 3)

    def test_simulate_nvt_and_npt_signatures_do_not_expose_virtual_sites(self):
        import inspect

        assert "virtual_sites" not in inspect.signature(simulate_nvt).parameters
        assert "virtual_sites" not in inspect.signature(simulate_npt).parameters


class TestTip4pLikeConfiguration:
    """Test virtual-site position reconstruction for a TIP4P-like water model.

    TIP4P places the negative charge site M along the bisector of the H-O-H
    angle, displaced from the oxygen toward the hydrogens. The M site is
    modeled as a ThreeParticleAverage with weights chosen so that the site
    falls at a known position along the bisector.
    """

    def test_tip4p_m_site_on_bisector(self):
        oh_distance = 0.9572
        hoh_angle_deg = 104.52

        hoh_angle_rad = np.radians(hoh_angle_deg)
        half_angle = hoh_angle_rad / 2.0

        oxygen_pos = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
        h1_pos = np.asarray(
            [oh_distance * np.cos(half_angle), oh_distance * np.sin(half_angle), 0.0],
            dtype=np.float32,
        )
        h2_pos = np.asarray(
            [oh_distance * np.cos(half_angle), -oh_distance * np.sin(half_angle), 0.0],
            dtype=np.float32,
        )

        positions = mx.array(np.stack([oxygen_pos, h1_pos, h2_pos]), dtype=mx.float32)

        m_site = ThreeParticleAverage(
            particle1=0, particle2=1, particle3=2,
            weight1=0.7869, weight2=0.1066, weight3=0.1066,
        )
        m_pos = np.asarray(m_site.compute_position(positions), dtype=np.float64)

        bisector = (h1_pos + h2_pos) / 2.0 - oxygen_pos
        bisector_unit = bisector / np.linalg.norm(bisector)

        m_vec = m_pos - np.asarray(oxygen_pos, dtype=np.float64)
        m_along = np.dot(m_vec, bisector_unit)
        m_perp = m_vec - m_along * bisector_unit
        assert np.linalg.norm(m_perp) < 1e-5

        assert m_along > 0

    def test_tip4p_m_site_exact_weights(self):
        oh_distance = 0.9572
        hoh_angle_deg = 104.52
        d_om = 0.15

        hoh_angle_rad = np.radians(hoh_angle_deg)
        half_angle = hoh_angle_rad / 2.0

        oxygen_pos = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
        h1_pos = np.asarray(
            [oh_distance * np.cos(half_angle), oh_distance * np.sin(half_angle), 0.0],
            dtype=np.float32,
        )
        h2_pos = np.asarray(
            [oh_distance * np.cos(half_angle), -oh_distance * np.sin(half_angle), 0.0],
            dtype=np.float32,
        )

        bisector_dir = (h1_pos + h2_pos) / 2.0 - oxygen_pos
        bisector_unit = bisector_dir / np.linalg.norm(bisector_dir)
        target_m = oxygen_pos + d_om * bisector_unit

        w2 = w3 = d_om / (2.0 * oh_distance * np.cos(half_angle))
        w1 = 1.0 - 2.0 * w2

        m_site = ThreeParticleAverage(
            particle1=0, particle2=1, particle3=2,
            weight1=float(w1), weight2=float(w2), weight3=float(w3),
        )
        positions = mx.array(np.stack([oxygen_pos, h1_pos, h2_pos]), dtype=mx.float32)
        m_pos = np.asarray(m_site.compute_position(positions), dtype=np.float32)
        np.testing.assert_allclose(m_pos, target_m, atol=1e-5)

    def test_tip4p_ew_factory_matches_model_geometry(self):
        positions = tip4p_ew_reference_positions()
        site = tip4p_ew_virtual_site(0, 1, 2)

        oh1 = np.linalg.norm(positions[1] - positions[0])
        oh2 = np.linalg.norm(positions[2] - positions[0])
        angle = np.degrees(
            np.arccos(
                np.dot(positions[1] - positions[0], positions[2] - positions[0])
                / (oh1 * oh2)
            )
        )
        m_pos = np.asarray(site.compute_position(mx.array(positions[:3])), dtype=np.float32)

        np.testing.assert_allclose(oh1, TIP4P_EW_OH_DISTANCE_ANGSTROM, atol=1e-6)
        np.testing.assert_allclose(oh2, TIP4P_EW_OH_DISTANCE_ANGSTROM, atol=1e-6)
        np.testing.assert_allclose(angle, TIP4P_EW_HOH_ANGLE_DEGREES, atol=1e-5)
        np.testing.assert_allclose(
            np.linalg.norm(m_pos - positions[0]),
            TIP4P_EW_OM_DISTANCE_ANGSTROM,
            atol=1e-6,
        )
        np.testing.assert_allclose(m_pos, positions[3], atol=1e-6)

    def test_tip4p_virtual_site_arrays_survive_prepared_system_round_trip(self, tmp_path):
        positions = tip4p_ew_reference_positions()
        parent_atoms = np.asarray([[0, 1, 2, 3]], dtype=np.int32)
        weights = np.asarray([[0.78664654, 0.10667673, 0.10667673, 0.0]], dtype=np.float32)
        site_types = np.asarray(["tip4p_ew"], dtype=str)
        metadata = PreparedSystemMetadata(
            artifact_version=ARTIFACT_VERSION,
            source={"kind": "test"},
            selections={"atom_count": 4, "hydrogen_count": 2},
            units={
                "coordinates": "angstrom",
                "mass": "dalton",
                "charge": "elementary_charge",
                "energy": "kilojoule_per_mole",
                "time": "picosecond",
                "temperature": "kelvin",
            },
            parameter_source="tip4p_ew_test",
            compatibility_report={
                "engine": "mlx_atomistic",
                "supported_terms": ["virtual_site"],
                "required_terms": ["virtual_site"],
                "unsupported_terms": [],
                "rejected_terms": [],
                "virtual_sites_present": True,
                "water_model": "tip4p_ew",
            },
        )
        prepared = PreparedSystem(
            metadata=metadata,
            symbols=np.asarray(["O", "H", "H", "M"], dtype=str),
            atom_names=np.asarray(["O", "H1", "H2", "M"], dtype=str),
            atom_types=np.asarray(["OW", "HW", "HW", "MW"], dtype=str),
            residue_names=np.asarray(["WAT", "WAT", "WAT", "WAT"], dtype=str),
            residue_ids=np.asarray([1, 1, 1, 1], dtype=np.int32),
            chain_ids=np.asarray(["A", "A", "A", "A"], dtype=str),
            positions=positions,
            velocities=np.zeros_like(positions, dtype=np.float32),
            masses=np.asarray([15.999, 1.008, 1.008, 0.0], dtype=np.float32),
            charges=np.asarray([0.0, 0.52422, 0.52422, -1.04844], dtype=np.float32),
            sigma=np.asarray([3.16435, 1.0, 1.0, 1.0], dtype=np.float32),
            epsilon=np.asarray([0.680946, 0.0, 0.0, 0.0], dtype=np.float32),
            bonds=empty_indices(2),
            bond_k=np.asarray([], dtype=np.float32),
            bond_length=np.asarray([], dtype=np.float32),
            angles=empty_indices(3),
            angle_k=np.asarray([], dtype=np.float32),
            angle_theta=np.asarray([], dtype=np.float32),
            dihedrals=empty_indices(4),
            dihedral_k=np.asarray([], dtype=np.float32),
            dihedral_periodicity=np.asarray([], dtype=np.float32),
            dihedral_phase=np.asarray([], dtype=np.float32),
            nonbonded_pairs=empty_indices(2),
            ligand_mask=np.zeros((4,), dtype=bool),
            receptor_mask=np.zeros((4,), dtype=bool),
            restraint_mask=np.zeros((4,), dtype=bool),
            reference_positions=positions.copy(),
            virtual_site_parent_atoms=parent_atoms,
            virtual_site_weights=weights,
            virtual_site_types=site_types,
        )

        save_prepared_system(prepared, tmp_path)
        reloaded = load_prepared_system(tmp_path)

        np.testing.assert_array_equal(reloaded.virtual_site_parent_atoms, parent_atoms)
        np.testing.assert_allclose(reloaded.virtual_site_weights, weights, atol=1e-7)
        np.testing.assert_array_equal(reloaded.virtual_site_types, site_types)

    def test_tip4p_artifact_load_validates_virtual_site_arrays(self, tmp_path):
        prepared = _tip4p_prepared_system()
        broken = PreparedSystem(
            **{
                **prepared.__dict__,
                "virtual_site_parent_atoms": empty_indices(4),
                "virtual_site_weights": np.empty((0, 4), dtype=np.float32),
                "virtual_site_types": np.asarray([], dtype=str),
            }
        )

        save_prepared_system(broken, tmp_path)

        with pytest.raises(MLXCompatibilityError, match="at least one virtual site"):
            load_prepared_mlx_artifact(tmp_path, require_production=True)

    def test_tip4p_artifact_build_exposes_real_atoms_and_virtual_site_manager(self, tmp_path):
        prepared = _tip4p_prepared_system()
        save_prepared_system(prepared, tmp_path)

        artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
        system, _, _ = build_mlx_system_from_artifact(artifact)

        assert system.atom_count == 3
        assert np.asarray(system.positions).shape == (3, 3)
        assert np.asarray(system.masses).shape == (3,)
        assert system.virtual_sites is not None
        assert system.virtual_sites.n_real_atoms == 3
        assert system.virtual_sites.n_virtual_sites == 1

    def test_runner_propagates_artifact_virtual_sites_to_simulation_config(self, monkeypatch):
        from mlx_atomistic.prep import runner

        captured = {}

        def fake_simulate_nvt(*args, **kwargs):
            captured["config"] = kwargs["config"]
            return object()

        monkeypatch.setattr(runner, "_simulate_nvt", fake_simulate_nvt)

        runner.run_mlx(
            _tip4p_prepared_system(),
            steps=0,
            minimize_steps=0,
            equilibration_steps=0,
            require_production=True,
        )

        assert captured["config"].virtual_sites is not None
        assert captured["config"].virtual_sites.n_virtual_sites == 1


class TestTopologyVirtualSites:
    def test_default_virtual_sites(self):
        topology = Topology.from_sequences(n_atoms=3)
        assert topology.virtual_sites == ()
        assert topology.virtual_site_types == ()

    def test_virtual_sites_stored(self):
        site = TwoParticleAverage(particle1=0, particle2=1, weight1=0.5, weight2=0.5)
        topology = Topology.from_sequences(
            n_atoms=3,
            virtual_sites=[site],
            virtual_site_types=["two_particle_average"],
        )
        assert len(topology.virtual_sites) == 1
        assert topology.virtual_site_types == ("two_particle_average",)

    def test_virtual_site_types_length_mismatch(self):
        site = TwoParticleAverage(particle1=0, particle2=1, weight1=0.5, weight2=0.5)
        with pytest.raises(ValueError, match="same length"):
            Topology.from_sequences(
                n_atoms=3,
                virtual_sites=[site],
                virtual_site_types=["a", "b"],
            )

    def test_backward_compatible_no_virtual_sites(self):
        topology = Topology(n_atoms=3, bonds=[(0, 1)])
        assert topology.virtual_sites == ()
        assert topology.virtual_site_types == ()


class TestPeriodicVirtualSiteReconstruction:
    def test_tip4p_boundary_straddling_water_reconstructs_m_site_via_minimum_image(self):
        cell = Cell.cubic(10.0)
        ideal = tip4p_ew_reference_positions()
        # Shift oxygen near the +x box wall so both hydrogens wrap across x=10 to x~0.5.
        shift = np.asarray([9.95, 5.0, 5.0], dtype=np.float32)
        unwrapped_real = ideal[:3] + shift
        wrapped_real = np.asarray(cell.wrap(mx.array(unwrapped_real)), dtype=np.float32)
        assert float(wrapped_real[0, 0]) > 9.0
        assert float(wrapped_real[1, 0]) < 1.0
        assert float(wrapped_real[2, 0]) < 1.0

        site = tip4p_ew_virtual_site(0, 1, 2)
        manager = VirtualSiteManager((site,), n_real_atoms=3)
        expected_om = ideal[3] - ideal[0]

        m_periodic = site.compute_position(mx.array(wrapped_real), cell=cell)
        om_periodic = np.asarray(
            cell.minimum_image(m_periodic - mx.array(wrapped_real[0])),
            dtype=np.float32,
        )
        np.testing.assert_allclose(om_periodic, expected_om, atol=1.0e-5)
        np.testing.assert_allclose(
            np.linalg.norm(om_periodic),
            TIP4P_EW_OM_DISTANCE_ANGSTROM,
            atol=1.0e-5,
        )

        # Without periodic reconstruction, the wrapped parents misplace the M site.
        m_nonperiodic = site.compute_position(mx.array(wrapped_real))
        om_nonperiodic = np.asarray(
            cell.minimum_image(m_nonperiodic - mx.array(wrapped_real[0])),
            dtype=np.float32,
        )
        assert np.linalg.norm(om_nonperiodic) > 1.0

        stacked = compute_virtual_site_positions((site,), mx.array(wrapped_real), cell=cell)
        extended = manager.extend_positions(mx.array(wrapped_real), cell=cell)
        reconstructed = manager.reconstruct_positions(
            mx.concatenate([mx.array(wrapped_real), mx.zeros((1, 3), dtype=mx.float32)], axis=0),
            cell=cell,
        )
        np.testing.assert_allclose(np.asarray(stacked[0]), np.asarray(m_periodic), atol=1.0e-6)
        np.testing.assert_allclose(np.asarray(extended[3]), np.asarray(m_periodic), atol=1.0e-6)
        np.testing.assert_allclose(
            np.asarray(reconstructed[3]),
            np.asarray(m_periodic),
            atol=1.0e-6,
        )

    def test_periodic_two_particle_out_of_plane_and_local_coordinates_and_forces(self):
        cell = Cell.cubic(10.0)
        unwrapped = np.asarray(
            [[9.8, 5.0, 5.0], [10.8, 5.0, 5.0], [9.8, 6.0, 5.0]],
            dtype=np.float32,
        )
        wrapped = np.asarray(cell.wrap(mx.array(unwrapped)), dtype=np.float32)

        two = TwoParticleAverage(particle1=0, particle2=1, weight1=0.25, weight2=0.75)
        oop = OutOfPlane(
            particle1=0,
            particle2=1,
            particle3=2,
            weight1=0.5,
            weight2=0.25,
            weight3=0.25,
            distance=0.4,
        )
        local = LocalCoordinates(
            particle1=0,
            particle2=1,
            particle3=2,
            weight1=0.5,
            weight2=0.25,
            weight3=0.25,
            local_x=0.2,
            local_y=-0.1,
            local_z=0.3,
        )

        for site in (two, oop, local):
            unwrapped_pos = site.compute_position(mx.array(unwrapped))
            wrapped_pos = site.compute_position(mx.array(wrapped), cell=cell)
            np.testing.assert_allclose(
                np.asarray(cell.minimum_image(wrapped_pos - unwrapped_pos)),
                np.zeros((3,), dtype=np.float32),
                atol=1.0e-5,
            )

        # Verify VJP force redistribution under periodic cell matches unwrapped VJP.
        vs_force = mx.array([0.3, -0.7, 1.1], dtype=mx.float32)
        for site in (oop, local):
            manager = VirtualSiteManager((site,), n_real_atoms=3)
            unwrapped_ext = manager.extend_positions(mx.array(unwrapped))
            wrapped_ext = manager.extend_positions(mx.array(wrapped), cell=cell)
            forces = mx.zeros((4, 3), dtype=mx.float32).at[3].add(vs_force)
            expected_real = manager.redistribute_forces(forces, unwrapped_ext)
            periodic_real = manager.redistribute_forces(forces, wrapped_ext, cell=cell)
            np.testing.assert_allclose(
                np.asarray(periodic_real),
                np.asarray(expected_real),
                atol=1.0e-5,
            )

    def test_simulate_nvt_periodic_virtual_site_matches_interior_water(self):
        class PeriodicProbeForce:
            name = "periodic_probe"
            supports_virial = True

            def energy_forces(self, positions, cell=None, pairs=None):
                del pairs
                # Distance between O (index 0) and M site (index 3) via minimum image.
                delta = positions[3] - positions[0]
                if cell is not None:
                    delta = cell.minimum_image(delta)
                energy = 0.5 * mx.sum(delta * delta)
                forces = mx.zeros_like(positions)
                forces = forces.at[3].add(-delta)
                forces = forces.at[0].add(delta)
                return energy, forces

        cell = Cell.cubic(10.0)
        ideal = tip4p_ew_reference_positions()
        interior_real = ideal[:3] + np.asarray([3.0, 5.0, 5.0], dtype=np.float32)
        boundary_real = np.asarray(
            cell.wrap(mx.array(ideal[:3] + np.asarray([9.95, 5.0, 5.0], dtype=np.float32))),
            dtype=np.float32,
        )
        manager = VirtualSiteManager((tip4p_ew_virtual_site(0, 1, 2),), n_real_atoms=3)
        config = SimulationConfig(steps=0, pressure_diagnostics=False, virtual_sites=manager)
        thermostat = LangevinThermostat(temperature=0.0, friction=0.0, seed=1)

        interior_result = simulate_nvt(
            interior_real,
            np.zeros_like(interior_real),
            cell=cell,
            force_terms=PeriodicProbeForce(),
            config=config,
            thermostat=thermostat,
        )
        boundary_result = simulate_nvt(
            boundary_real,
            np.zeros_like(boundary_real),
            cell=cell,
            force_terms=PeriodicProbeForce(),
            config=config,
            thermostat=thermostat,
        )

        np.testing.assert_allclose(
            np.asarray(boundary_result.potential_energy),
            np.asarray(interior_result.potential_energy),
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            np.asarray(boundary_result.final_state.forces),
            np.asarray(interior_result.final_state.forces),
            atol=1.0e-6,
        )


class TestVectorizedVirtualSiteManager:
    @staticmethod
    def _reference_positions_and_forces(sites, positions, forces, cell=None):
        n_real = int(positions.shape[0])
        ref_vs_pos = mx.stack([site.compute_position(positions, cell=cell) for site in sites])
        ref_extended = mx.concatenate([positions, ref_vs_pos], axis=0)
        ref_real_forces = forces[:n_real]
        for idx, site in enumerate(sites):
            contributions = redistribute_virtual_site_force(
                site,
                ref_extended,
                forces[n_real + idx],
                cell=cell,
            )
            for parent_idx, parent_force in contributions.items():
                ref_real_forces = ref_real_forces.at[parent_idx].add(parent_force)
        return ref_extended, ref_real_forces

    @pytest.mark.parametrize(
        "cell",
        [
            None,
            Cell.orthorhombic([9.0, 10.0, 11.0]),
            Cell.triclinic([[10.0, 0.0, 0.0], [2.5, 9.0, 0.0], [1.0, 1.5, 9.5]]),
        ],
    )
    def test_mixed_families_and_shared_parents_match_single_site_reference(
        self,
        cell,
        monkeypatch,
    ):
        rng = np.random.default_rng(123)
        # Cluster atoms near a periodic corner so parents straddle box boundaries.
        base_positions = np.asarray(
            [
                [8.9, 0.2, 0.3],
                [9.9, 0.4, -0.1],
                [8.7, 1.3, 0.5],
                [9.1, -0.4, 1.2],
                [4.0, 5.0, 6.0],
                [5.1, 5.2, 6.1],
                [4.2, 6.1, 5.7],
                [3.6, 4.7, 7.1],
            ],
            dtype=np.float32,
        )
        real_positions = (
            cell.wrap(mx.array(base_positions)) if cell is not None else mx.array(base_positions)
        )
        # Interleave all 4 families, including shared-parent lone pairs on atoms
        # (0, 1, 2) and non-unit weight sums.
        sites = (
            TwoParticleAverage(particle1=0, particle2=1, weight1=0.35, weight2=0.65),
            OutOfPlane(
                particle1=0,
                particle2=1,
                particle3=2,
                weight1=0.6,
                weight2=0.2,
                weight3=0.2,
                distance=0.35,
            ),
            OutOfPlane(
                particle1=0,
                particle2=1,
                particle3=2,
                weight1=0.5,
                weight2=0.3,
                weight3=0.1,
                distance=-0.42,
            ),
            ThreeParticleAverage(
                particle1=4,
                particle2=5,
                particle3=6,
                weight1=0.78664654,
                weight2=0.10667673,
                weight3=0.10667673,
            ),
            LocalCoordinates(
                particle1=0,
                particle2=1,
                particle3=2,
                weight1=0.7,
                weight2=0.15,
                weight3=0.15,
                local_x=0.25,
                local_y=-0.18,
                local_z=0.31,
            ),
            LocalCoordinates(
                particle1=1,
                particle2=2,
                particle3=3,
                weight1=0.4,
                weight2=0.25,
                weight3=0.25,
                local_x=-0.12,
                local_y=0.34,
                local_z=-0.22,
            ),
            TwoParticleAverage(particle1=5, particle2=7, weight1=0.2, weight2=0.6),
            ThreeParticleAverage(
                particle1=0,
                particle2=2,
                particle3=3,
                weight1=0.5,
                weight2=0.25,
                weight3=0.25,
            ),
        )
        forces = mx.array(
            rng.normal(size=(len(base_positions) + len(sites), 3)).astype(np.float32)
        )
        ref_extended, ref_real_forces = self._reference_positions_and_forces(
            sites,
            real_positions,
            forces,
            cell=cell,
        )
        mx.eval(ref_extended, ref_real_forces)

        manager = VirtualSiteManager(sites, n_real_atoms=len(base_positions))

        def fail_grad(*args, **kwargs):
            raise AssertionError("Vectorized VirtualSiteManager must not invoke mx.grad")

        monkeypatch.setattr(mx, "grad", fail_grad)

        batched_extended = manager.extend_positions(real_positions, cell=cell)
        stale_full = mx.concatenate(
            [real_positions, mx.zeros((len(sites), 3), dtype=mx.float32)],
            axis=0,
        )
        batched_reconstructed = manager.reconstruct_positions(stale_full, cell=cell)
        batched_vs_only = compute_virtual_site_positions(sites, real_positions, cell=cell)
        batched_real_forces = manager.redistribute_forces(forces, batched_extended, cell=cell)
        mx.eval(
            batched_extended,
            batched_reconstructed,
            batched_vs_only,
            batched_real_forces,
        )

        np.testing.assert_allclose(
            np.asarray(batched_extended),
            np.asarray(ref_extended),
            atol=1.0e-6,
            rtol=1.0e-6,
        )
        np.testing.assert_allclose(
            np.asarray(batched_reconstructed),
            np.asarray(ref_extended),
            atol=1.0e-6,
            rtol=1.0e-6,
        )
        np.testing.assert_allclose(
            np.asarray(batched_vs_only),
            np.asarray(ref_extended[len(base_positions) :]),
            atol=1.0e-6,
            rtol=1.0e-6,
        )
        np.testing.assert_allclose(
            np.asarray(batched_real_forces),
            np.asarray(ref_real_forces),
            atol=1.0e-6,
            rtol=1.0e-6,
        )

    def test_single_family_out_of_plane_and_local_coordinates_fast_paths(self, monkeypatch):
        cell = Cell.orthorhombic([10.0, 10.0, 10.0])
        positions = cell.wrap(
            mx.array(
                [
                    [9.8, 1.0, 2.0],
                    [10.8, 1.2, 1.9],
                    [9.7, 2.1, 2.3],
                    [3.0, 4.0, 5.0],
                    [4.2, 4.1, 5.2],
                    [3.1, 5.2, 4.8],
                ],
                dtype=mx.float32,
            )
        )
        forces = mx.array(
            [
                [0.1, -0.2, 0.3],
                [-0.4, 0.5, -0.1],
                [0.2, 0.1, -0.3],
                [-0.1, 0.3, 0.2],
                [0.5, -0.4, 0.1],
                [-0.2, 0.2, 0.4],
                [1.2, -0.7, 0.9],
                [-0.8, 1.1, -0.5],
            ],
            dtype=mx.float32,
        )
        for sites in (
            (
                OutOfPlane(0, 1, 2, 0.6, 0.2, 0.2, 0.3),
                OutOfPlane(3, 4, 5, 0.5, 0.25, 0.25, -0.4),
            ),
            (
                LocalCoordinates(0, 1, 2, 0.6, 0.2, 0.2, 0.2, -0.1, 0.3),
                LocalCoordinates(3, 4, 5, 0.5, 0.25, 0.25, -0.2, 0.3, -0.1),
            ),
        ):
            ref_ext, ref_f = self._reference_positions_and_forces(
                sites,
                positions,
                forces,
                cell=cell,
            )
            mx.eval(ref_ext, ref_f)

            manager = VirtualSiteManager(sites, n_real_atoms=6)
            with monkeypatch.context() as scoped:
                scoped.setattr(
                    mx,
                    "grad",
                    lambda *args, **kwargs: (_ for _ in ()).throw(
                        AssertionError("must not call mx.grad")
                    ),
                )
                ext = manager.extend_positions(positions, cell=cell)
                out_f = manager.redistribute_forces(forces, ext, cell=cell)
                mx.eval(ext, out_f)
            np.testing.assert_allclose(np.asarray(ext), np.asarray(ref_ext), atol=1.0e-6)
            np.testing.assert_allclose(np.asarray(out_f), np.asarray(ref_f), atol=1.0e-6)

    def test_1024_tip4p_waters_batched_reconstruction_and_redistribution(self):
        n_waters = 1024
        ideal = tip4p_ew_reference_positions()
        rng = np.random.default_rng(7)
        cell = Cell.cubic(32.0)
        offsets = rng.uniform(0.0, 32.0, size=(n_waters, 1, 3)).astype(np.float32)
        unwrapped_real = (offsets + ideal[:3][None, :, :]).reshape((-1, 3))
        wrapped_real = cell.wrap(mx.array(unwrapped_real))
        sites = tuple(
            tip4p_ew_virtual_site(3 * i, 3 * i + 1, 3 * i + 2) for i in range(n_waters)
        )
        manager = VirtualSiteManager(sites, n_real_atoms=3 * n_waters)
        assert manager._three_particle is not None
        assert manager._three_particle.is_contiguous_all
        assert manager._three_particle.unit_weight_sum

        extended = manager.extend_positions(wrapped_real, cell=cell)
        forces = mx.array(
            rng.normal(size=(4 * n_waters, 3)).astype(np.float32)
        )
        redistributed = manager.redistribute_forces(forces, extended, cell=cell)
        mx.eval(extended, redistributed)

        # Every water's O-M vector matches the ideal TIP4P-Ew geometry.
        oxygen_pos = extended[0 : 3 * n_waters : 3]
        m_pos = extended[3 * n_waters :]
        om = np.asarray(cell.minimum_image(m_pos - oxygen_pos), dtype=np.float32)
        expected_om = np.broadcast_to(ideal[3] - ideal[0], (n_waters, 3))
        np.testing.assert_allclose(om, expected_om, atol=1.0e-5)

        # Total force across real atoms equals total force across real + virtual sites.
        total_before = np.sum(np.asarray(forces, dtype=np.float64), axis=0)
        total_after = np.sum(np.asarray(redistributed, dtype=np.float64), axis=0)
        np.testing.assert_allclose(total_after, total_before, atol=1.0e-3)
