"""Tests for Bernetti-Bussi C-rescale barostat in simulate_npt."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import CRescaleBarostat
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
from mlx_atomistic.io import load_simulation_checkpoint, save_simulation_checkpoint
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    SimulationConfig,
    analytic_configurational_virial_tensor,
    kinetic_pressure_tensor,
    simulate_npt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology
from tests.helpers.metal import metal_device


def _small_nonbonded_fluid(
    *,
    cell: Cell,
    use_pme: bool = True,
    n_grid: int = 3,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, NonbondedPotential]:
    """Build a small periodic nonbonded system with analytic 3x3 virial support."""

    rng = np.random.default_rng(seed)
    H = np.asarray(cell.matrix, dtype=np.float64)
    fracs = []
    for ix in range(n_grid):
        for iy in range(n_grid):
            for iz in range(n_grid):
                fracs.append([(ix + 0.5) / n_grid, (iy + 0.5) / n_grid, (iz + 0.5) / n_grid])
    n_atoms = len(fracs)
    frac_arr = np.asarray(fracs, dtype=np.float64) + rng.uniform(-0.04, 0.04, size=(n_atoms, 3))
    pos = (frac_arr @ H).astype(np.float32)
    vel = rng.normal(0.0, 0.6, size=(n_atoms, 3)).astype(np.float32)
    vel -= vel.mean(axis=0, keepdims=True)
    masses = np.ones((n_atoms,), dtype=np.float32)
    if use_pme:
        charges = np.array([0.4 if i % 2 == 0 else -0.4 for i in range(n_atoms)], dtype=np.float32)
        charges[-1] -= float(np.sum(charges))
        cutoff = 3.2
        term = NonbondedPotential(
            sigma=np.full((n_atoms,), 1.0, dtype=np.float32),
            epsilon=np.full((n_atoms,), 0.4, dtype=np.float32),
            charges=charges,
            cutoff=cutoff,
            lj_shift=True,
            electrostatics="pme",
            pme_config=PMEConfig(
                mesh_shape=(12, 12, 12),
                alpha=0.35,
                real_cutoff=cutoff,
                assignment_order=4,
            ),
        )
    else:
        term = NonbondedPotential(
            sigma=np.full((n_atoms,), 1.0, dtype=np.float32),
            epsilon=np.full((n_atoms,), 0.4, dtype=np.float32),
            charges=np.zeros((n_atoms,), dtype=np.float32),
            cutoff=3.0,
            lj_shift=True,
            electrostatics="cutoff",
        )
    return pos, vel, masses, term


def test_crescale_barostat_parameter_validation():
    """Verify invalid CRescaleBarostat hyperparameters fail closed."""

    with pytest.raises(ValueError, match="pressure"):
        CRescaleBarostat(pressure=-1.0)
    with pytest.raises(ValueError, match="temperature"):
        CRescaleBarostat(temperature=0.0)
    with pytest.raises(ValueError, match="tau_p"):
        CRescaleBarostat(tau_p=0.0)
    with pytest.raises(ValueError, match="compressibility"):
        CRescaleBarostat(compressibility=-1e-4)
    with pytest.raises(ValueError, match="interval"):
        CRescaleBarostat(interval=0)
    with pytest.raises(ValueError, match="mode"):
        CRescaleBarostat(mode="unknown")
    with pytest.raises(ValueError, match="enabled axis"):
        CRescaleBarostat(mode="anisotropic", axes=(False, False, False))
    with pytest.raises(ValueError, match="normal_axis"):
        CRescaleBarostat(mode="membrane", membrane_plane="xy", normal_axis="x")

    semi = CRescaleBarostat(mode="semi_isotropic")
    assert semi.mode == "membrane"
    assert semi.membrane_plane == "xy"
    assert semi.normal_axis == "z"


def test_crescale_barostat_fails_closed_for_aperiodic_or_non_analytic_virial_terms():
    """Verify CRescaleBarostat rejects aperiodic boxes and terms lacking analytic virial."""

    pos = np.array([[1.0, 1.0, 1.0], [2.5, 1.0, 1.0]], dtype=np.float32)
    vel = np.zeros_like(pos)
    cell = Cell.cubic(8.0)
    barostat = CRescaleBarostat(pressure=0.1, temperature=1.0, tau_p=1.0, compressibility=0.05)

    with pytest.raises(ValueError, match="periodic cell"):
        simulate_npt(pos, vel, cell=None, barostat=barostat)

    with pytest.raises(ValueError, match="lj"):
        simulate_npt(
            pos,
            vel,
            cell=cell,
            force_terms=LennardJonesPotential(cutoff=2.5),
            barostat=barostat,
            config=SimulationConfig(dt=0.001, steps=2),
        )

    class _NoAnalyticVirialTerm:
        name = "custom_no_virial"
        supports_virial = True
        analytic_virial_supported = False

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            return mx.array(0.0, dtype=positions.dtype), mx.zeros_like(positions)

    with pytest.raises(ValueError, match="custom_no_virial"):
        simulate_npt(
            pos,
            vel,
            cell=cell,
            force_terms=_NoAnalyticVirialTerm(),
            barostat=barostat,
            config=SimulationConfig(dt=0.001, steps=2),
        )


@pytest.mark.parametrize(
    ("mode", "axes"),
    [
        ("isotropic", (True, True, True)),
        ("membrane", (True, True, True)),
        ("anisotropic", (True, False, True)),
    ],
)
def test_crescale_exact_single_step_bernetti_bussi_cell_and_velocity_scaling(
    mode: str,
    axes: tuple[bool, bool, bool],
):
    """Verify exact single-step Bernetti-Bussi SDE scale factors and canonical velocity scaling."""

    cell = Cell.orthorhombic([8.0, 9.0, 10.0])
    pos = np.array([[1.0, 1.0, 1.0], [2.4, 1.5, 1.2]], dtype=np.float32)
    vel = np.array([[0.8, -0.5, 0.3], [-0.4, 0.7, -0.2]], dtype=np.float32)
    masses = np.array([1.0, 2.0], dtype=np.float32)
    term = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.2, 0.2],
        charges=[0.0, 0.0],
        cutoff=3.5,
        lj_shift=True,
        electrostatics="cutoff",
    )
    dt = 0.002
    barostat = CRescaleBarostat(
        pressure=0.05,
        temperature=1.2,
        tau_p=0.5,
        compressibility=0.2,
        mode=mode,
        axes=axes,
        interval=1,
        seed=17,
    )

    # Zero-friction Langevin does pure Velocity Verlet before the barostat step.
    result = simulate_npt(
        pos,
        vel,
        masses=masses,
        cell=cell,
        force_terms=(term,),
        config=SimulationConfig(dt=dt, steps=1, sample_interval=1, diagnostic_interval=1),
        thermostat=LangevinThermostat(temperature=0.0, friction=0.0, seed=5),
        barostat=barostat,
    )

    assert result.barostat_attempts == 1
    assert result.barostat_accepted == 1
    assert result.barostat_metadata["family"] == "c_rescale"
    assert result.barostat_metadata["mode"] == mode

    # Independently reproduce the exact pre-barostat VV state and Bernetti-Bussi draw.
    e0, f0 = term.energy_forces(mx.array(pos), cell)
    mx.eval(e0, f0)
    f0_np = np.asarray(f0, dtype=np.float32)
    v_half = vel + 0.5 * dt * (f0_np / masses[:, None])
    x_pre = pos + dt * v_half
    _, f_pre = term.energy_forces(mx.array(x_pre), cell)
    mx.eval(f_pre)
    v_pre = v_half + 0.5 * dt * (np.asarray(f_pre, dtype=np.float32) / masses[:, None])

    w_pre = analytic_configurational_virial_tensor(
        mx.array(x_pre),
        f_pre,
        (term,),
        cell=cell,
        pairs=None,
        masses=mx.array(masses),
    )
    k_pre = kinetic_pressure_tensor(mx.array(v_pre), mx.array(masses))
    volume = float(np.asarray(cell.volume))
    p_tensor = np.asarray((k_pre + w_pre) / volume, dtype=np.float64)

    rng = np.random.default_rng(17)
    beta_t = barostat.compressibility
    tau_p = barostat.tau_p
    p0 = barostat.pressure
    kbt = barostat.temperature
    if mode == "isotropic":
        p_inst = float(np.trace(p_tensor) / 3.0)
        d_log = -(beta_t * dt / (3.0 * tau_p)) * (p0 - p_inst) + math.sqrt(
            2.0 * kbt * beta_t * dt / (9.0 * volume * tau_p)
        ) * float(rng.standard_normal())
        expected_scales = np.array([math.exp(d_log)] * 3, dtype=np.float64)
    elif mode == "membrane":
        p_plane = 0.5 * (p_tensor[0, 0] + p_tensor[1, 1])
        p_norm = p_tensor[2, 2]
        d_plane = -(beta_t * dt / (3.0 * tau_p)) * (p0 - p_plane) + math.sqrt(
            kbt * beta_t * dt / (3.0 * volume * tau_p)
        ) * float(rng.standard_normal())
        d_norm = -(beta_t * dt / (3.0 * tau_p)) * (p0 - p_norm) + math.sqrt(
            2.0 * kbt * beta_t * dt / (3.0 * volume * tau_p)
        ) * float(rng.standard_normal())
        expected_scales = np.array(
            [math.exp(d_plane), math.exp(d_plane), math.exp(d_norm)],
            dtype=np.float64,
        )
    else:
        expected_scales = np.ones((3,), dtype=np.float64)
        for ax in range(3):
            if not axes[ax]:
                continue
            d_ax = -(beta_t * dt / (3.0 * tau_p)) * (p0 - p_tensor[ax, ax]) + math.sqrt(
                2.0 * kbt * beta_t * dt / (3.0 * volume * tau_p)
            ) * float(rng.standard_normal())
            expected_scales[ax] = math.exp(d_ax)

    actual_scales = np.asarray(result.final_cell.lengths, dtype=np.float64) / np.asarray(
        cell.lengths, dtype=np.float64
    )
    np.testing.assert_allclose(actual_scales, expected_scales, rtol=1e-6, atol=1e-6)
    if mode == "anisotropic":
        assert actual_scales[1] == pytest.approx(1.0, abs=1e-7)
    np.testing.assert_allclose(
        np.asarray(result.final_state.velocities, dtype=np.float64),
        v_pre.astype(np.float64) / expected_scales[None, :],
        rtol=1e-5,
        atol=1e-6,
    )


def test_crescale_molecular_com_scaling_preserves_rigid_bonds_and_internal_velocities():
    """Verify molecular COM position and velocity scaling keeps intramolecular geometry rigid."""

    cell = Cell.orthorhombic([10.0, 10.0, 10.0])
    pos = np.array(
        [
            [2.0, 2.0, 2.0],
            [3.2, 2.0, 2.0],
            [6.0, 6.0, 6.0],
            [6.0, 7.2, 6.0],
        ],
        dtype=np.float32,
    )
    vel = np.array(
        [
            [0.3, 0.2, 0.1],
            [0.3, -0.2, 0.1],
            [-0.2, 0.4, -0.1],
            [0.2, 0.4, -0.1],
        ],
        dtype=np.float32,
    )
    masses = np.ones((4,), dtype=np.float32)
    molecule_ids = np.array([0, 0, 1, 1], dtype=np.int32)
    constraints = DistanceConstraints([(0, 1), (2, 3)], distances=[1.2, 1.2], max_iterations=12)
    topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1), (2, 3)],
        exclusions=[(0, 1), (2, 3)],
    )
    term = NonbondedPotential(
        sigma=[1.0] * 4,
        epsilon=[0.2] * 4,
        charges=[0.0] * 4,
        cutoff=4.0,
        lj_shift=True,
        electrostatics="cutoff",
        topology=topology,
    )

    result = simulate_npt(
        pos,
        vel,
        masses=masses,
        cell=cell,
        force_terms=(term,),
        constraints=constraints,
        molecule_ids=molecule_ids,
        config=SimulationConfig(dt=0.002, steps=6, sample_interval=2, diagnostic_interval=2),
        thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=9),
        barostat=CRescaleBarostat(
            pressure=0.05,
            temperature=1.0,
            tau_p=0.5,
            compressibility=0.1,
            mode="anisotropic",
            axes=(True, True, True),
            interval=2,
            seed=21,
        ),
    )

    final_pos = np.asarray(result.final_state.positions, dtype=np.float64)
    bond0 = np.linalg.norm(final_pos[1] - final_pos[0])
    bond1 = np.linalg.norm(final_pos[3] - final_pos[2])
    np.testing.assert_allclose([bond0, bond1], [1.2, 1.2], atol=1e-4)
    max_err = float(
        np.asarray(constraints.max_error(result.final_state.positions, result.final_cell))
    )
    assert max_err < 1e-4


@pytest.mark.parametrize("mode", ["isotropic", "membrane", "anisotropic"])
def test_crescale_npt_equilibration_orthorhombic_and_triclinic_pme(mode: str):
    """Verify C-rescale equilibrates orthorhombic and triclinic PME boxes stably."""

    # Compressed box (high initial pressure) should expand under low target pressure.
    H_tri = np.array(
        [
            [8.2, 0.0, 0.0],
            [0.8, 8.0, 0.0],
            [0.4, -0.5, 7.8],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(H_tri) if mode == "isotropic" else Cell.orthorhombic([8.2, 8.2, 8.2])
    pos, vel, masses, term = _small_nonbonded_fluid(cell=cell, use_pme=True, n_grid=3, seed=13)
    neighbor_backend = "periodic_cell_list" if not cell.is_orthorhombic else "mlx_cell_pairs"
    mgr = NeighborListManager(cell, cutoff=3.2, skin=0.4, backend=neighbor_backend)

    result = simulate_npt(
        pos,
        vel,
        masses=masses,
        cell=cell,
        force_terms=(term,),
        neighbor_manager=mgr,
        config=SimulationConfig(
            dt=0.002,
            steps=15,
            sample_interval=5,
            diagnostic_interval=5,
            pressure_diagnostics=True,
        ),
        thermostat=LangevinThermostat(temperature=1.0, friction=1.5, seed=17),
        barostat=CRescaleBarostat(
            pressure=0.01,
            temperature=1.0,
            tau_p=0.5,
            compressibility=0.05,
            mode=mode,
            interval=5,
            seed=29,
        ),
    )

    assert result.barostat_attempts == 3
    assert result.barostat_accepted == 3
    assert np.all(np.isfinite(np.asarray(result.volume)))
    assert np.all(np.isfinite(np.asarray(result.pressure)))
    assert np.all(np.isfinite(np.asarray(result.final_state.positions)))
    assert np.all(np.isfinite(np.asarray(result.final_state.velocities)))
    assert result.final_force_terms[0].pme_plan is not None
    # Verify cell actually responded and PME plan rebound to the final cell.
    vol_start = float(np.asarray(result.volume)[0])
    vol_end = float(np.asarray(result.volume)[-1])
    assert vol_end != pytest.approx(vol_start)
    result.final_force_terms[0].pme_plan.validate(result.final_cell)


def test_crescale_checkpoint_restart_is_bit_reproducible_and_fails_closed_on_mismatch(tmp_path):
    """Verify C-rescale checkpoint save/resume reproduces an uninterrupted run bit-for-bit."""

    cell = Cell.orthorhombic([9.0, 9.0, 9.0])
    pos, vel, masses, term = _small_nonbonded_fluid(cell=cell, use_pme=True, n_grid=3, seed=31)
    bond = HarmonicBondPotential([(0, 1)], k=20.0, length=1.8)
    thermostat = LangevinThermostat(temperature=1.0, friction=1.0, seed=41)
    barostat = CRescaleBarostat(
        pressure=0.05,
        temperature=1.0,
        tau_p=0.8,
        compressibility=0.04,
        mode="isotropic",
        interval=3,
        seed=53,
    )

    mgr_full = NeighborListManager(cell, cutoff=3.2, skin=0.4, backend="mlx_cell_pairs")
    full = simulate_npt(
        pos,
        vel,
        masses=masses,
        cell=cell,
        force_terms=(bond, term),
        neighbor_manager=mgr_full,
        config=SimulationConfig(dt=0.002, steps=12, sample_interval=3, diagnostic_interval=3),
        thermostat=thermostat,
        barostat=barostat,
    )

    mgr_part1 = NeighborListManager(cell, cutoff=3.2, skin=0.4, backend="mlx_cell_pairs")
    part1 = simulate_npt(
        pos,
        vel,
        masses=masses,
        cell=cell,
        force_terms=(bond, term),
        neighbor_manager=mgr_part1,
        config=SimulationConfig(dt=0.002, steps=6, sample_interval=3, diagnostic_interval=3),
        thermostat=thermostat,
        barostat=barostat,
    )

    ckpt_path = tmp_path / "crescale_ckpt.npz"
    save_simulation_checkpoint(
        ckpt_path,
        part1.final_state,
        cell=part1.final_cell,
        barostat=part1.barostat_metadata,
        force_terms=["bond", "nonbonded"],
    )
    ckpt = load_simulation_checkpoint(ckpt_path)
    assert ckpt.barostat["family"] == "c_rescale"
    assert ckpt.barostat["attempts"] == 2

    resumed_cell = Cell(ckpt.cell)
    mgr_part2 = NeighborListManager(resumed_cell, cutoff=3.2, skin=0.4, backend="mlx_cell_pairs")
    part2 = simulate_npt(
        ckpt.positions,
        ckpt.velocities,
        masses=ckpt.masses,
        cell=resumed_cell,
        force_terms=(bond, term.bind_pme_plan(resumed_cell)),
        neighbor_manager=mgr_part2,
        config=SimulationConfig(
            dt=0.002,
            steps=6,
            initial_step=ckpt.step,
            initial_time=ckpt.time,
            sample_interval=3,
            diagnostic_interval=3,
        ),
        thermostat=thermostat,
        barostat=barostat,
        barostat_state=ckpt.barostat,
        _resume_forces=ckpt.forces,
    )

    np.testing.assert_array_equal(
        np.asarray(part2.final_state.positions),
        np.asarray(full.final_state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(part2.final_state.velocities),
        np.asarray(full.final_state.velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(part2.final_cell.matrix),
        np.asarray(full.final_cell.matrix),
    )
    assert part2.barostat_attempts == full.barostat_attempts
    assert part2.barostat_accepted == full.barostat_accepted
    assert part2.barostat_metadata["final_pme_plan_fingerprints"] == (
        full.barostat_metadata["final_pme_plan_fingerprints"]
    )

    # Mismatched barostat family or hyperparameters must fail closed on resume.
    with pytest.raises(ValueError, match="family"):
        simulate_npt(
            ckpt.positions,
            ckpt.velocities,
            masses=ckpt.masses,
            cell=resumed_cell,
            force_terms=(bond, term.bind_pme_plan(resumed_cell)),
            config=SimulationConfig(
                dt=0.002,
                steps=3,
                initial_step=ckpt.step,
                initial_time=ckpt.time,
            ),
            thermostat=thermostat,
            barostat=MonteCarloBarostat(pressure=0.05, temperature=1.0, interval=3, seed=53),
            barostat_state=ckpt.barostat,
        )
    with pytest.raises(ValueError, match="tau_p"):
        simulate_npt(
            ckpt.positions,
            ckpt.velocities,
            masses=ckpt.masses,
            cell=resumed_cell,
            force_terms=(bond, term.bind_pme_plan(resumed_cell)),
            config=SimulationConfig(
                dt=0.002,
                steps=3,
                initial_step=ckpt.step,
                initial_time=ckpt.time,
            ),
            thermostat=thermostat,
            barostat=CRescaleBarostat(
                pressure=0.05,
                temperature=1.0,
                tau_p=1.5,
                compressibility=0.04,
                mode="isotropic",
                interval=3,
                seed=53,
            ),
            barostat_state=ckpt.barostat,
        )


@pytest.mark.gpu
def test_crescale_barostat_metal_parity_with_cpu(monkeypatch):
    """Verify CRescaleBarostat + PME on Metal matches CPU trajectory closely."""

    def unexpected_purge():
        pytest.fail("pressure updates must reuse the enclosing MD allocator")

    monkeypatch.setattr(mx, "clear_cache", unexpected_purge)
    cell = Cell.orthorhombic([8.5, 8.5, 8.5])
    pos, vel, masses, term = _small_nonbonded_fluid(cell=cell, use_pme=True, n_grid=3, seed=71)
    barostat = CRescaleBarostat(
        pressure=0.05,
        temperature=1.0,
        tau_p=0.6,
        compressibility=0.05,
        mode="isotropic",
        interval=2,
        seed=19,
    )
    thermostat = LangevinThermostat(temperature=1.0, friction=1.0, seed=11)
    cfg = SimulationConfig(dt=0.002, steps=6, sample_interval=2, diagnostic_interval=2)

    cpu_res = simulate_npt(
        pos,
        vel,
        masses=masses,
        cell=cell,
        force_terms=(term,),
        config=cfg,
        thermostat=thermostat,
        barostat=barostat,
    )
    cpu_vol = np.asarray(cpu_res.volume, dtype=np.float64)
    cpu_pos = np.asarray(cpu_res.final_state.positions, dtype=np.float64)

    with metal_device(monkeypatch):
        gpu_cell = Cell.orthorhombic([8.5, 8.5, 8.5])
        _, _, _, gpu_term = _small_nonbonded_fluid(cell=gpu_cell, use_pme=True, n_grid=3, seed=71)
        gpu_res = simulate_npt(
            pos,
            vel,
            masses=masses,
            cell=gpu_cell,
            force_terms=(gpu_term,),
            config=cfg,
            thermostat=thermostat,
            barostat=barostat,
        )
        gpu_vol = np.asarray(gpu_res.volume, dtype=np.float64)
        gpu_pos = np.asarray(gpu_res.final_state.positions, dtype=np.float64)

    np.testing.assert_allclose(gpu_vol, cpu_vol, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gpu_pos, cpu_pos, rtol=5e-4, atol=5e-4)


def test_crescale_extreme_pressure_overflow_raises_value_error():
    """Verify extreme unminimized pressure raises ValueError instead of OverflowError."""

    from mlx_atomistic.md import _crescale_scale_factors

    rng = np.random.default_rng(7)
    huge_pressure = np.diag([1.0e12, 1.0e12, 1.0e12])
    for mode in ("isotropic", "membrane", "anisotropic"):
        barostat = CRescaleBarostat(
            pressure=0.0,
            temperature=1.0,
            tau_p=0.1,
            compressibility=1.0,
            mode=mode,
            interval=1,
            seed=1,
        )
        with pytest.raises(ValueError, match="overflowed"):
            _crescale_scale_factors(
                barostat,
                rng,
                pressure_tensor_np=huge_pressure,
                volume=100.0,
                dt_eff=0.1,
                boltzmann_constant=1.0,
            )


@pytest.mark.parametrize("mode", ["membrane", "anisotropic"])
def test_crescale_triclinic_membrane_anisotropic_and_constraint_molecule_guards(mode: str):
    """Verify C-rescale fails closed on uncovered constraints and runs with molecular coverage."""

    H_tri = np.array(
        [
            [8.4, 0.0, 0.0],
            [0.7, 8.2, 0.0],
            [0.3, -0.4, 8.0],
        ],
        dtype=np.float32,
    )
    cell = Cell.triclinic(H_tri)
    pos, vel, masses, term = _small_nonbonded_fluid(cell=cell, use_pme=True, n_grid=3, seed=19)
    pos_np = np.asarray(pos, dtype=np.float32).copy()
    d01 = pos_np[1] - pos_np[0]
    target_length = float(np.linalg.norm(d01))
    constraints = DistanceConstraints([(0, 1)], distances=[target_length], max_iterations=12)
    mgr = NeighborListManager(cell, cutoff=3.2, skin=0.4, backend="periodic_cell_list")
    barostat = (
        CRescaleBarostat(
            pressure=0.02,
            temperature=1.0,
            tau_p=0.6,
            compressibility=0.05,
            mode="membrane",
            membrane_plane="xy",
            normal_axis="z",
            interval=2,
            seed=23,
        )
        if mode == "membrane"
        else CRescaleBarostat(
            pressure=0.02,
            temperature=1.0,
            tau_p=0.6,
            compressibility=0.05,
            mode="anisotropic",
            axes=(True, True, False),
            interval=2,
            seed=23,
        )
    )

    # 1. Fail closed when constraints are present with molecule_ids=None.
    with pytest.raises(ValueError, match="molecule_ids covering all constrained bonds"):
        simulate_npt(
            pos_np,
            vel,
            masses=masses,
            cell=cell,
            force_terms=(term,),
            neighbor_manager=mgr,
            constraints=constraints,
            molecule_ids=None,
            config=SimulationConfig(dt=0.002, steps=2, sample_interval=2, diagnostic_interval=2),
            thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=13),
            barostat=barostat,
        )

    # 2. Fail closed when a constrained bond crosses two different molecule_ids.
    n_atoms = int(pos_np.shape[0])
    cross_mol_ids = np.arange(n_atoms, dtype=np.int32)
    with pytest.raises(ValueError, match="molecule_ids covering all constrained bonds"):
        simulate_npt(
            pos_np,
            vel,
            masses=masses,
            cell=cell,
            force_terms=(term,),
            neighbor_manager=mgr,
            constraints=constraints,
            molecule_ids=cross_mol_ids,
            config=SimulationConfig(dt=0.002, steps=2, sample_interval=2, diagnostic_interval=2),
            thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=13),
            barostat=barostat,
        )

    # 3. Valid molecular-constrained C-rescale NPT when molecule_ids covers the constrained dimer.
    covered_mol_ids = np.concatenate(
        [np.array([0, 0], dtype=np.int32), np.arange(1, n_atoms - 1, dtype=np.int32)]
    )
    result = simulate_npt(
        pos_np,
        vel,
        masses=masses,
        cell=cell,
        force_terms=(term,),
        neighbor_manager=mgr,
        constraints=constraints,
        molecule_ids=covered_mol_ids,
        config=SimulationConfig(dt=0.002, steps=6, sample_interval=2, diagnostic_interval=2),
        thermostat=LangevinThermostat(temperature=1.0, friction=1.0, seed=13),
        barostat=barostat,
    )

    assert result.barostat_attempts == 3
    assert result.barostat_accepted == 3
    assert np.all(np.isfinite(np.asarray(result.final_state.positions)))
    assert np.all(np.isfinite(np.asarray(result.final_state.velocities)))
    max_err = float(
        np.asarray(constraints.max_error(result.final_state.positions, result.final_cell))
    )
    assert max_err < 1e-4
    # Verify constraint velocity orthogonality r_01 . v_01 ~ 0.
    r01 = np.asarray(
        result.final_cell.minimum_image(
            result.final_state.positions[1] - result.final_state.positions[0]
        ),
        dtype=np.float64,
    )
    v01 = np.asarray(
        result.final_state.velocities[1] - result.final_state.velocities[0],
        dtype=np.float64,
    )
    assert abs(float(np.dot(r01, v01))) < 1e-4
    final_H = np.asarray(result.final_cell.matrix, dtype=np.float64)
    if mode == "anisotropic":
        # Fixed z column must stay unchanged.
        np.testing.assert_allclose(
            final_H[:, 2],
            H_tri[:, 2].astype(np.float64),
            rtol=0.0,
            atol=1e-6,
        )
    else:
        # In xy membrane mode, x and y columns scale identically.
        rx = final_H[0, 0] / float(H_tri[0, 0])
        ry = final_H[1, 1] / float(H_tri[1, 1])
        assert rx == pytest.approx(ry, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("barostat", [None, CRescaleBarostat(interval=1)])
def test_session_uses_full_analytic_pressure_when_supported(monkeypatch, barostat):
    import mlx_atomistic.md as md
    from mlx_atomistic.simulation import Simulation

    cell = Cell.cubic(8.5)
    pos, vel, masses, term = _small_nonbonded_fluid(cell=cell, n_grid=2, use_pme=True)
    observed = []

    def record(event):
        if event.event_type == "diagnostic":
            observed.append(np.asarray(event.virial_tensor))

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected finite difference pressure oracle")

    monkeypatch.setattr(md, "finite_difference_configurational_virial_oracle", forbidden)
    session = Simulation(
        pos, vel, masses=masses, cell=cell, force_terms=term,
        thermostat=LangevinThermostat(temperature=1.0, seed=11),
        barostat=barostat, sample_interval=1, pressure_diagnostics=True,
    )
    session.run(1, reporters=(record,))
    assert len(observed) == 2
    expected = term.bind_pme_plan(cell).analytic_virial_tensor(
        mx.array(pos), cell=cell, pairs=None, masses=mx.array(masses), molecule_ids=None
    )
    np.testing.assert_allclose(observed[0], np.asarray(expected), atol=1e-5, rtol=1e-5)
    assert np.any(np.abs(np.triu(observed[0], 1)) > 1e-7)


def test_crescale_rebinds_one_tiled_pipeline_across_cell_changes(monkeypatch):
    import mlx_atomistic.md as md

    cell = Cell.cubic(8.5)
    pos, vel, masses, term = _small_nonbonded_fluid(cell=cell, n_grid=2, use_pme=False)
    pos[1] = pos[0] + np.asarray([1.2, 0.1, 0.1], dtype=np.float32)
    manager = NeighborListManager(cell, cutoff=3.0, skin=0.3, backend="mlx_cell_tiles")
    builds = []
    prepare = md._PreparedForcePipeline.prepare

    def count(*args, **kwargs):
        builds.append(kwargs["cell"])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(md._PreparedForcePipeline, "prepare", staticmethod(count))
    result = simulate_npt(
        pos, vel, masses=masses, cell=cell, force_terms=(term,),
        neighbor_manager=manager,
        config=SimulationConfig(dt=0.001, steps=2, sample_interval=2, diagnostic_interval=2),
        thermostat=LangevinThermostat(seed=11),
        barostat=CRescaleBarostat(interval=1, seed=17),
    )
    assert result.barostat_attempts == 2
    assert manager.cell is result.final_cell
    assert manager.neighbor_list.tiles is not None
    assert builds == [cell]
    _, expected = term.energy_forces(result.final_state.positions, cell=result.final_cell)
    assert float(mx.max(mx.abs(expected))) > 0.01
    np.testing.assert_allclose(result.final_state.forces, expected, atol=1e-6, rtol=1e-5)
