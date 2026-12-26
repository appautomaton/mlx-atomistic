"""Zero-disk tests for the interactive Simulation runtime and NVT hot continuation."""

from __future__ import annotations

import io
import json
import os
import sys
from contextlib import contextmanager

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic._session.carry as carry_mod
import mlx_atomistic.md as md_mod
import mlx_atomistic.steering as steering_mod
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import (
    HarmonicBondPotential,
    NonbondedPotential,
    PositionalRestraintPotential,
)
from mlx_atomistic.io import (
    load_npz_trajectory,
    load_simulation_checkpoint,
    read_dcd_frames,
)
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import (
    CRescaleBarostat,
    LangevinThermostat,
    MonteCarloBarostat,
    NoseHooverThermostat,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.simulation import RetentionPolicy, Simulation
from mlx_atomistic.units import MDUnitSystem


@contextmanager
def _forbid_filesystem_writes():
    """Fail if any code inside the context attempts to open a file for writing or make dirs."""

    active = True
    violations: list[str] = []

    def _hook(event: str, args: tuple) -> None:
        if not active:
            return
        if event == "open":
            path, mode, flags = args
            is_write_mode = isinstance(mode, str) and any(ch in mode for ch in "wax+")
            is_write_flag = isinstance(flags, int) and bool(
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
            )
            if is_write_mode or is_write_flag:
                violations.append(f"open({path!r}, mode={mode!r}, flags={flags!r})")
        elif event in {"os.mkdir", "os.makedirs"}:
            violations.append(f"{event}({args[0]!r})")

    sys.addaudithook(_hook)
    try:
        yield violations
    finally:
        active = False
    assert violations == [], f"unexpected filesystem writes: {violations}"


def _lj_periodic_fixture(*, n_atoms: int = 8):
    coords = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.1, 1.0, 1.0],
            [1.0, 3.0, 1.0],
            [2.1, 3.0, 1.0],
            [4.0, 1.0, 4.0],
            [5.1, 1.0, 4.0],
            [4.0, 3.0, 4.0],
            [5.1, 3.0, 4.0],
        ][:n_atoms],
        dtype=np.float32,
    )
    rng = np.random.default_rng(123)
    velocities = (0.05 * rng.normal(size=coords.shape)).astype(np.float32)
    masses = np.ones((n_atoms,), dtype=np.float32)
    cell = Cell.cubic(10.0)
    return coords, velocities, masses, cell


class _CountingConstraints:
    """Delegate DistanceConstraints while counting position projections."""

    def __init__(self, inner: DistanceConstraints) -> None:
        self._inner = inner
        self.apply_positions_calls = 0

    @property
    def pairs(self):
        return self._inner.pairs

    def apply_positions(self, positions, masses, cell=None):
        self.apply_positions_calls += 1
        return self._inner.apply_positions(positions, masses, cell)

    def apply_velocities(self, positions, velocities, masses, cell=None):
        return self._inner.apply_velocities(positions, velocities, masses, cell)

    def max_error(self, positions, cell=None):
        return self._inner.max_error(positions, cell)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def test_nvt_hot_continuation_misaligned_7_plus_6_matches_13_zero_writes() -> None:
    """7 + 6 steps with sample_interval=5 matches unbroken 13 steps with no step-7 insertion."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    pairs = np.array([[0, 1], [2, 3]], dtype=np.int32)
    bond_lengths = np.array([1.1, 1.1], dtype=np.float32)
    terms = (
        LennardJonesPotential(cutoff=4.0),
        HarmonicBondPotential(
            bonds=np.array([[4, 5]], dtype=np.int32),
            k=[50.0],
            length=[1.1],
        ),
    )
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024, retain_velocities=True)

    with _forbid_filesystem_writes():
        c_full = _CountingConstraints(DistanceConstraints(pairs=pairs, distances=bond_lengths))
        nbr_full = NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2)
        sim_full = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=19),
            constraints=c_full,
            neighbor_manager=nbr_full,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        seg_full = sim_full.run(13)

        c_split = _CountingConstraints(DistanceConstraints(pairs=pairs, distances=bond_lengths))
        nbr_split = NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2)
        sim_split = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=19),
            constraints=c_split,
            neighbor_manager=nbr_split,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        seg1 = sim_split.run(7)
        rebuilds_after_seg1 = nbr_split.rebuild_count
        proj_after_seg1 = c_split.apply_positions_calls
        assert seg1.end_step == 7
        np.testing.assert_array_equal(sim_split.frames.steps(), np.array([0, 5], dtype=np.int64))

        seg2 = sim_split.run(6)
        assert seg2.start_step == 7
        assert seg2.end_step == 13
        assert seg_full.end_step == 13

    # Exact same sampled steps [0, 5, 10] with no spurious step 7 frame (bit-exact).
    np.testing.assert_array_equal(sim_full.frames.steps(), np.array([0, 5, 10], dtype=np.int64))
    np.testing.assert_array_equal(sim_split.frames.steps(), sim_full.frames.steps())
    np.testing.assert_array_equal(sim_split.frames.positions(), sim_full.frames.positions())
    np.testing.assert_array_equal(sim_split.frames.velocities(), sim_full.frames.velocities())
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.positions),
        np.asarray(sim_full.state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.velocities),
        np.asarray(sim_full.state.velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.forces),
        np.asarray(sim_full.state.forces),
    )
    # Zero duplicate constraint projection or cold neighbor rebuild across the boundary.
    assert c_split.apply_positions_calls == c_full.apply_positions_calls
    assert proj_after_seg1 > 0
    assert nbr_split.rebuild_count == nbr_full.rebuild_count
    assert rebuilds_after_seg1 >= 1


def test_nvt_cold_checkpoint_roundtrip_uses_o1_prng_key_without_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory checkpoint serialize/load restores PRNG key in O(1) without _advance_prng_key."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    terms = (LennardJonesPotential(cutoff=4.0),)
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024, retain_velocities=True)

    with _forbid_filesystem_writes():
        sim_full = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=31),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        sim_full.run(13)

        sim1 = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=31),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        sim1.run(7)
        ckpt_stream = io.BytesIO()
        sim1.export(ckpt_stream, fmt="checkpoint")
        ckpt_stream.seek(0)
        loaded_ckpt = load_simulation_checkpoint(ckpt_stream)
        assert loaded_ckpt.prng_key is not None
        assert loaded_ckpt.prng_key.shape == (2,)
        assert loaded_ckpt.prng_key.dtype == np.uint32
        assert loaded_ckpt.thermostat["rng_step_offset"] == 7

        def _forbid_linear_advance(*args, **kwargs):
            raise AssertionError("O(1) PRNG key restore must not invoke _advance_prng_key")

        monkeypatch.setattr(md_mod, "_advance_prng_key", _forbid_linear_advance)
        import mlx_atomistic._session.carry as carry_mod

        monkeypatch.setattr(carry_mod, "_advance_prng_key", _forbid_linear_advance)

        sim2 = Simulation.from_checkpoint(
            loaded_ckpt,
            force_terms=terms,
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        sim2.run(6)

    # Combined frames across sim1 + sim2 equal sim_full bit-for-bit with no step-7 insertion.
    combined_steps = np.concatenate((sim1.frames.steps(), sim2.frames.steps()))
    combined_pos = np.concatenate((sim1.frames.positions(), sim2.frames.positions()), axis=0)
    np.testing.assert_array_equal(combined_steps, np.array([0, 5, 10], dtype=np.int64))
    np.testing.assert_array_equal(combined_pos, sim_full.frames.positions())
    np.testing.assert_array_equal(
        np.asarray(sim2.state.positions),
        np.asarray(sim_full.state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(sim2.state.velocities),
        np.asarray(sim_full.state.velocities),
    )


def test_nvt_compiled_block_reuse_and_hot_invalidation_for_temp_restraint_cell() -> None:
    """Compiled Langevin blocks reuse across segments and invalidate on temp/restraint/cell."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    lj = LennardJonesPotential(cutoff=4.0)
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024)

    with _forbid_filesystem_writes():
        # 1. Compiled block reuse across 7 + 6 matches continuous 13.
        sim_full = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=(lj,),
            thermostat=LangevinThermostat(temperature=0.4, friction=1.0, seed=41),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.5),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            block_size=4,
            retention=policy,
        )
        sim_full.run(13)

        sim_hot = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=(lj,),
            thermostat=LangevinThermostat(temperature=0.4, friction=1.0, seed=41),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.5),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            block_size=4,
            retention=policy,
        )
        sim_hot.run(7)
        exec_after_seg1 = sim_hot._carry.segment_carry.langevin_block_executor
        assert exec_after_seg1 is not None
        sim_hot.run(6)
        exec_after_seg2 = sim_hot._carry.segment_carry.langevin_block_executor
        assert exec_after_seg2 is exec_after_seg1
        np.testing.assert_array_equal(sim_hot.frames.steps(), np.array([0, 5, 10], dtype=np.int64))
        np.testing.assert_allclose(
            np.asarray(sim_hot.state.positions),
            np.asarray(sim_full.state.positions),
            atol=1e-6,
        )

        # 2. Temperature change invalidates compiled block noise_scale and keeps advancing PRNG.
        key_before_temp = np.asarray(sim_hot._carry.segment_carry.prng_key, dtype=np.uint32).copy()
        sim_hot.set_temperature(2.5)
        assert sim_hot._carry.segment_carry.langevin_block_executor is None
        sim_hot.run(4)
        exec_after_temp = sim_hot._carry.segment_carry.langevin_block_executor
        assert exec_after_temp is not None and exec_after_temp is not exec_after_seg2
        key_after_temp = np.asarray(sim_hot._carry.segment_carry.prng_key, dtype=np.uint32)
        assert not np.array_equal(key_before_temp, key_after_temp)
        assert sim_hot.checkpoint().thermostat["rng_step_offset"] == 17

        # Compare against a constant-temperature continuation to confirm new noise took effect.
        sim_full.run(4)
        assert not np.allclose(
            np.asarray(sim_hot.state.velocities),
            np.asarray(sim_full.state.velocities),
            atol=1e-4,
        )

        # 3. Restraint change invalidates cached forces and changes next-step forces immediately.
        forces_before_restraint = np.asarray(sim_hot.state.forces).copy()
        restraint = PositionalRestraintPotential(
            reference_positions=np.zeros_like(positions),
            mask=np.ones((positions.shape[0],), dtype=bool),
            k=25.0,
        )
        sim_hot.set_force_terms((lj, restraint))
        assert sim_hot._carry.boundary_valid is False
        assert sim_hot._carry.segment_carry.prepared_force_pipeline is None
        sim_hot.run(2)
        assert sim_hot._carry.boundary_valid is True
        assert sim_hot.step == 19
        assert not np.allclose(np.asarray(sim_hot.state.forces), forces_before_restraint, atol=1e-2)

        # 4. Cell change invalidates cached forces and updates neighbor cell cleanly.
        sim_hot.set_cell(Cell.cubic(11.0))
        assert sim_hot._carry.boundary_valid is False
        assert sim_hot._carry.neighbor_manager is not None
        assert sim_hot._carry.neighbor_manager.neighbor_list is None
        sim_hot.run(2)
        assert sim_hot.step == 21
        np.testing.assert_allclose(np.asarray(sim_hot.cell.lengths), [11.0, 11.0, 11.0], atol=1e-6)


def test_retention_modes_bounded_diagnostics_and_in_memory_exports() -> None:
    """Default mode retains 0 frames, strict/ring enforce budgets, exports round-trip in RAM."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    terms = (LennardJonesPotential(cutoff=4.0),)

    with _forbid_filesystem_writes():
        # Default RetentionPolicy.none(): zero frames, bounded diagnostics, export DCD fails closed.
        sim_none = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=7),
            dt=0.002,
            sample_interval=1,
            diagnostic_interval=1,
            retention=RetentionPolicy.none(max_diagnostic_records=4),
        )
        sim_none.run(12)
        assert sim_none.frames.retained_count == 0
        assert sim_none.frames.total_seen == 13
        assert sim_none.frames.dropped_frames == 13
        assert sim_none.diagnostics.total_records == 13
        assert sim_none.diagnostics.retained_records == 4
        assert sim_none.diagnostics.dropped_records == 9
        assert sim_none._carry.last_result is not None
        assert int(sim_none._carry.last_result.potential_energy.shape[0]) == 1
        with pytest.raises(ValueError, match="zero retained frames"):
            sim_none.export(io.BytesIO(), fmt="dcd")
        with pytest.raises(ValueError, match="zero retained frames"):
            sim_none.export(io.BytesIO(), fmt="npz")

        # Strict policy fails preflight before stepping if budget is exceeded.
        one_frame_bytes = 8 * 3 * 4 + 36 + 16
        sim_strict = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=7),
            dt=0.002,
            sample_interval=1,
            diagnostic_interval=1,
            retention=RetentionPolicy.strict(max_bytes=3 * one_frame_bytes),
        )
        with pytest.raises(MemoryError, match="strict frame retention"):
            sim_strict.run(5)
        assert sim_strict.step == 0

        # Ring policy keeps latest 3 frames chronologically and exports DCD/NPZ/JSON in RAM.
        sim_ring = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            symbols=("Ar",) * 8,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=7),
            dt=0.002,
            sample_interval=2,
            diagnostic_interval=2,
            retention=RetentionPolicy.ring(
                max_bytes=3 * (8 * 3 * 4 * 2 + 36 + 16),
                retain_velocities=True,
                max_diagnostic_records=3,
            ),
        )
        sim_ring.run(10)
        np.testing.assert_array_equal(sim_ring.frames.steps(), np.array([6, 8, 10], dtype=np.int64))
        assert sim_ring.frames.total_seen == 6
        assert sim_ring.frames.dropped_frames == 3

        dcd_est = sim_ring.estimate_export_bytes("dcd")
        assert dcd_est.frame_count == 3
        blocked_stream = io.BytesIO()
        with pytest.raises(MemoryError, match="exceeding budget"):
            sim_ring.export(blocked_stream, fmt="dcd", max_bytes=dcd_est.estimated_bytes - 1)
        assert blocked_stream.tell() == 0

        dcd_buf = io.BytesIO()
        dcd_info = sim_ring.export(dcd_buf, fmt="dcd", max_bytes=dcd_est.estimated_bytes)
        assert dcd_info["written_frames"] == 3
        assert dcd_info["dropped_frames"] == 3
        dcd_buf.seek(0)
        parsed_dcd = read_dcd_frames(dcd_buf)
        assert parsed_dcd.n_frames == 3
        np.testing.assert_allclose(parsed_dcd.positions, sim_ring.frames.positions(), atol=1e-6)

        npz_buf = io.BytesIO()
        npz_est = sim_ring.estimate_export_bytes("npz")
        sim_ring.export(npz_buf, fmt="npz", max_bytes=npz_est.estimated_bytes)
        npz_buf.seek(0)
        parsed_npz = load_npz_trajectory(npz_buf)
        assert parsed_npz.sampled_positions.shape == (3, 8, 3)
        assert parsed_npz.metadata["retention"]["dropped_frames"] == 3

        json_buf = io.StringIO()
        sim_ring.export(json_buf, fmt="json")
        parsed_summary = json.loads(json_buf.getvalue())
        assert parsed_summary["step"] == 10
        assert parsed_summary["frames"]["retained_frames"] == 3


def test_nose_hoover_hot_continuation_matches_continuous() -> None:
    """Nose-Hoover chain variables carry seamlessly across 7 + 6 vs 13 steps."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    terms = (LennardJonesPotential(cutoff=4.0),)
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024)

    with _forbid_filesystem_writes():
        sim_full = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=NoseHooverThermostat(temperature=0.5, relaxation_time=0.2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        sim_full.run(13)

        sim_split = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=NoseHooverThermostat(temperature=0.5, relaxation_time=0.2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        sim_split.run(7)
        sim_split.run(6)

    np.testing.assert_array_equal(sim_split.frames.steps(), np.array([0, 5, 10], dtype=np.int64))
    np.testing.assert_array_equal(sim_split.frames.positions(), sim_full.frames.positions())
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.velocities),
        np.asarray(sim_full.state.velocities),
    )


def test_checkpoint_restores_settings_validates_identities_and_handles_invalid_boundaries() -> None:
    """Cover t10n review blockers 1 & 2: dt/identity preservation and uninitialized/stale forces."""

    coords = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float32)
    vels = np.zeros_like(coords)
    lj_default = LennardJonesPotential()
    lj_custom = LennardJonesPotential(epsilon=2.5)
    thermo = LangevinThermostat(seed=11, temperature=0.5, friction=1.0)

    with _forbid_filesystem_writes():
        # 1. dt=0.002 preserved automatically by from_checkpoint; mismatched force_terms rejected.
        sim_full = Simulation(
            coords,
            vels,
            force_terms=(lj_default,),
            thermostat=thermo,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=RetentionPolicy.strict(max_bytes=64 * 1024),
        )
        sim_full.run(13)

        sim_a = Simulation(
            coords,
            vels,
            force_terms=(lj_default,),
            thermostat=thermo,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=RetentionPolicy.strict(max_bytes=64 * 1024),
        )
        sim_a.run(7)
        ckpt = sim_a.checkpoint()

        # Missing force_terms must fail (required keyword-only argument).
        with pytest.raises(TypeError):
            Simulation.from_checkpoint(ckpt)  # type: ignore[call-arg]
        # Mismatched custom force parameters or dt or constraints must fail closed.
        with pytest.raises(ValueError, match="force-term parameters"):
            Simulation.from_checkpoint(ckpt, force_terms=(lj_custom,))
        with pytest.raises(ValueError, match="dt"):
            Simulation.from_checkpoint(ckpt, force_terms=(lj_default,), dt=0.001)
        with pytest.raises(ValueError, match="constraints"):
            Simulation.from_checkpoint(
                ckpt,
                force_terms=(lj_default,),
                constraints=DistanceConstraints(pairs=[[0, 1]], distances=[1.1]),
            )

        # Restoring without explicit dt uses persisted dt=0.002 and matches bit-for-bit.
        sim_b = Simulation.from_checkpoint(
            ckpt,
            force_terms=(lj_default,),
            retention=RetentionPolicy.strict(max_bytes=64 * 1024),
        )
        assert sim_b.dt == pytest.approx(0.002)
        sim_b.run(6)
        assert sim_b.time == pytest.approx(sim_full.time, abs=1e-12)
        np.testing.assert_array_equal(
            np.asarray(sim_b.state.positions),
            np.asarray(sim_full.state.positions),
        )
        np.testing.assert_array_equal(
            np.asarray(sim_b.state.velocities),
            np.asarray(sim_full.state.velocities),
        )

        # 2a. Step-0 uninitialized checkpoint runs initial constraint projection and forces.
        c_orig = _CountingConstraints(DistanceConstraints(pairs=[[0, 1]], distances=[1.05]))
        c_res = _CountingConstraints(DistanceConstraints(pairs=[[0, 1]], distances=[1.05]))
        sim_zero_orig = Simulation(
            coords,
            vels,
            force_terms=(lj_default,),
            thermostat=thermo,
            constraints=c_orig,
            dt=0.002,
        )
        ckpt_zero = sim_zero_orig.checkpoint()
        assert ckpt_zero.metadata["session"]["initialized"] is False
        assert ckpt_zero.metadata["session"]["boundary_valid"] is False
        sim_zero_res = Simulation.from_checkpoint(
            ckpt_zero,
            force_terms=(lj_default,),
            constraints=c_res,
        )
        sim_zero_orig.run(1)
        sim_zero_res.run(1)
        assert c_res.apply_positions_calls == c_orig.apply_positions_calls
        np.testing.assert_array_equal(
            np.asarray(sim_zero_res.state.positions),
            np.asarray(sim_zero_orig.state.positions),
        )
        np.testing.assert_array_equal(
            np.asarray(sim_zero_res.state.forces),
            np.asarray(sim_zero_orig.state.forces),
        )

        # 2b. Checkpoint immediately after set_force_terms recomputes fresh forces on resume.
        sim_swap = Simulation(coords, vels, force_terms=(lj_default,), thermostat=thermo)
        sim_swap.run(3)
        sim_swap.set_force_terms((lj_custom,))
        ckpt_swap = sim_swap.checkpoint()
        assert ckpt_swap.metadata["session"]["initialized"] is True
        assert ckpt_swap.metadata["session"]["boundary_valid"] is False
        sim_swap_res = Simulation.from_checkpoint(ckpt_swap, force_terms=(lj_custom,))
        sim_swap.run(1)
        sim_swap_res.run(1)
        np.testing.assert_array_equal(
            np.asarray(sim_swap_res.state.positions),
            np.asarray(sim_swap.state.positions),
        )
        np.testing.assert_array_equal(
            np.asarray(sim_swap_res.state.forces),
            np.asarray(sim_swap.state.forces),
        )


def test_npz_hard_max_bytes_no_fake_pressure_and_chunked_dcd_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover t10n review blockers 3 & 4: hard NPZ ceiling, no fake zeros, zero-copy DCD export."""

    coords = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=np.float32)
    vels = np.zeros_like(coords)
    thermo = LangevinThermostat(seed=11, temperature=0.5, friction=1.0)

    with _forbid_filesystem_writes():
        sim = Simulation(
            coords,
            vels,
            force_terms=(LennardJonesPotential(),),
            thermostat=thermo,
            sample_interval=1,
            diagnostic_interval=1,
            retention=RetentionPolicy.strict(max_bytes=4096),
        )
        sim.run(2)
        assert sim.frames.allocated_bytes <= 4096

        # Hard ceiling: actual written bytes must never exceed max_bytes.
        full_buf = io.BytesIO()
        sim.export(full_buf, fmt="npz")
        actual_size = full_buf.tell()

        # Verify unmeasured pressure/virial tensors are NOT fabricated as fake zeros.
        full_buf.seek(0)
        with np.load(full_buf, allow_pickle=False) as raw_npz:
            assert "virial_tensor" not in raw_npz.files
            assert "pressure_tensor" not in raw_npz.files
            assert "pressure" not in raw_npz.files

        # Budget smaller than actual archive size must fail with 0 bytes written to target.
        tight_buf = io.BytesIO()
        with pytest.raises(MemoryError):
            sim.export(tight_buf, fmt="npz", max_bytes=actual_size - 1)
        assert tight_buf.tell() == 0

        # Estimate >= actual_size and succeeds under exact budget.
        est = sim.estimate_export_bytes("npz")
        assert est.estimated_bytes >= actual_size
        ok_buf = io.BytesIO()
        info = sim.export(ok_buf, fmt="npz", max_bytes=est.estimated_bytes)
        assert ok_buf.tell() == actual_size
        assert info["written_bytes"] == actual_size <= est.estimated_bytes

        # export_dcd streams directly from chunk views without copying via frames.positions().
        def _forbid_full_copy():
            raise AssertionError("export_dcd must stream chunk views instead of full copy")

        monkeypatch.setattr(sim.frames, "positions", _forbid_full_copy)
        dcd_buf = io.BytesIO()
        sim.export(dcd_buf, fmt="dcd")
        dcd_buf.seek(0)
        parsed = read_dcd_frames(dcd_buf)
        assert parsed.n_frames == 3


@pytest.mark.gpu
def test_nvt_hot_continuation_metal_gpu_parity() -> None:
    """Short Metal GPU check: 7 + 6 matches 13 bit-for-bit on Metal and agrees with CPU."""

    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    positions, velocities, masses, cell = _lj_periodic_fixture()
    terms = (LennardJonesPotential(cutoff=4.0),)
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024)

    def _run_on_device(device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with mx.stream(device):
            sim_full = Simulation(
                positions,
                velocities,
                masses=masses,
                cell=cell,
                force_terms=terms,
                thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=53),
                neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0),
                dt=0.002,
                sample_interval=5,
                diagnostic_interval=5,
                retention=policy,
            )
            sim_full.run(13)

            sim_split = Simulation(
                positions,
                velocities,
                masses=masses,
                cell=cell,
                force_terms=terms,
                thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=53),
                neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0),
                dt=0.002,
                sample_interval=5,
                diagnostic_interval=5,
                retention=policy,
            )
            sim_split.run(7)
            sim_split.run(6)
            return (
                sim_full.frames.positions(),
                sim_split.frames.positions(),
                np.asarray(sim_split.state.positions),
            )

    with _forbid_filesystem_writes():
        cpu_full, cpu_split, cpu_final = _run_on_device(mx.cpu)
        gpu_full, gpu_split, gpu_final = _run_on_device(mx.gpu)

    np.testing.assert_array_equal(gpu_split, gpu_full)
    np.testing.assert_array_equal(cpu_split, cpu_full)
    np.testing.assert_allclose(gpu_final, cpu_final, rtol=1e-4, atol=1e-4)


def test_npt_hot_continuation_misaligned_7_plus_6_matches_13_zero_writes() -> None:
    """NPT 7 + 6 matches unbroken 13 across accepted and rejected Monte Carlo barostat moves."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    pairs = np.array([[0, 1], [2, 3]], dtype=np.int32)
    bond_lengths = np.array([1.1, 1.1], dtype=np.float32)
    molecule_ids = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)
    terms = (
        LennardJonesPotential(cutoff=4.0),
        HarmonicBondPotential(
            bonds=np.array([[4, 5]], dtype=np.int32),
            k=[50.0],
            length=[1.1],
        ),
    )
    barostat = MonteCarloBarostat(
        pressure=0.05,
        temperature=0.5,
        interval=3,
        max_log_volume_scale=0.08,
        seed=1,
    )
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024, retain_velocities=True)

    with _forbid_filesystem_writes():
        c_full = _CountingConstraints(DistanceConstraints(pairs=pairs, distances=bond_lengths))
        nbr_full = NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2)
        sim_full = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=19),
            barostat=barostat,
            molecule_ids=molecule_ids,
            constraints=c_full,
            neighbor_manager=nbr_full,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        seg_full = sim_full.run(13)

        c_split = _CountingConstraints(DistanceConstraints(pairs=pairs, distances=bond_lengths))
        nbr_split = NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2)
        sim_split = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=19),
            barostat=barostat,
            molecule_ids=molecule_ids,
            constraints=c_split,
            neighbor_manager=nbr_split,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        barostat_rng_before = sim_split._carry.segment_carry.barostat_rng
        seg1 = sim_split.run(7)
        assert seg1.ensemble == "npt"
        assert seg1.end_step == 7
        np.testing.assert_array_equal(sim_split.frames.steps(), np.array([0, 5], dtype=np.int64))
        assert sim_split._carry.segment_carry.barostat_rng is barostat_rng_before

        seg2 = sim_split.run(6)
        assert seg2.start_step == 7
        assert seg2.end_step == 13
        assert seg_full.end_step == 13
        assert sim_split._carry.segment_carry.barostat_rng is barostat_rng_before

        summary_full = sim_full.summary()
        summary_split = sim_split.summary()
        json_buf = io.StringIO()
        sim_split.export(json_buf, fmt="json")
        parsed_json = json.loads(json_buf.getvalue())

    # Confirm both accepted and rejected moves happened on both sides of the split.
    history = summary_full["barostat_metadata"]["proposal_history"]
    pre_split_decisions = {rec["accepted"] for rec in history if rec["step"] <= 7}
    post_split_decisions = {rec["accepted"] for rec in history if rec["step"] > 7}
    assert pre_split_decisions == {0, 1}
    assert post_split_decisions == {0, 1}
    assert summary_split["barostat_attempts"] == summary_full["barostat_attempts"] == 4
    assert summary_split["barostat_accepted"] == summary_full["barostat_accepted"] == 2
    assert parsed_json["barostat_attempts"] == 4
    assert parsed_json["barostat_accepted"] == 2
    assert parsed_json["barostat_metadata"]["attempts"] == 4

    # Bit-exact parity across sampled steps, positions, velocities, cells, and final state.
    np.testing.assert_array_equal(sim_full.frames.steps(), np.array([0, 5, 10], dtype=np.int64))
    np.testing.assert_array_equal(sim_split.frames.steps(), sim_full.frames.steps())
    np.testing.assert_array_equal(sim_split.frames.positions(), sim_full.frames.positions())
    np.testing.assert_array_equal(sim_split.frames.velocities(), sim_full.frames.velocities())
    np.testing.assert_array_equal(sim_split.frames.cells(), sim_full.frames.cells())
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.positions),
        np.asarray(sim_full.state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.velocities),
        np.asarray(sim_full.state.velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.forces),
        np.asarray(sim_full.state.forces),
    )
    np.testing.assert_array_equal(
        np.asarray(sim_split.cell.matrix),
        np.asarray(sim_full.cell.matrix),
    )
    assert c_split.apply_positions_calls == c_full.apply_positions_calls
    assert nbr_split.rebuild_count == nbr_full.rebuild_count


def test_npt_cold_checkpoint_roundtrip_uses_o1_prng_key_without_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory NPT checkpoint round-trips barostat and restores PRNG key in O(1)."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    pairs = np.array([[0, 1], [2, 3]], dtype=np.int32)
    bond_lengths = np.array([1.1, 1.1], dtype=np.float32)
    molecule_ids = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)
    terms = (
        LennardJonesPotential(cutoff=4.0),
        HarmonicBondPotential(
            bonds=np.array([[4, 5]], dtype=np.int32),
            k=[50.0],
            length=[1.1],
        ),
    )
    barostat = MonteCarloBarostat(
        pressure=0.05,
        temperature=0.5,
        interval=3,
        max_log_volume_scale=0.08,
        seed=1,
    )
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024, retain_velocities=True)

    with _forbid_filesystem_writes():
        sim_full = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=19),
            barostat=barostat,
            molecule_ids=molecule_ids,
            constraints=DistanceConstraints(pairs=pairs, distances=bond_lengths),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        sim_full.run(13)

        sim1 = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=19),
            barostat=barostat,
            molecule_ids=molecule_ids,
            constraints=DistanceConstraints(pairs=pairs, distances=bond_lengths),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        sim1.run(7)
        ckpt_stream = io.BytesIO()
        sim1.export(ckpt_stream, fmt="checkpoint")
        ckpt_stream.seek(0)
        loaded_ckpt = load_simulation_checkpoint(ckpt_stream)

        assert loaded_ckpt.prng_key is not None
        assert loaded_ckpt.prng_key.shape == (2,)
        assert loaded_ckpt.prng_key.dtype == np.uint32
        assert loaded_ckpt.thermostat["rng_step_offset"] == 7
        assert loaded_ckpt.barostat["attempts"] == 2
        assert loaded_ckpt.barostat["accepted"] == 1
        assert "rng_state" in loaded_ckpt.barostat
        assert loaded_ckpt.cell_history_cursor == 1
        np.testing.assert_array_equal(loaded_ckpt.molecule_ids, molecule_ids)

        session_meta = loaded_ckpt.metadata["session"]
        assert session_meta["ensemble"] == "npt"
        assert session_meta["initialized"] is True
        assert session_meta["boundary_valid"] is True
        assert session_meta["dt"] == pytest.approx(0.002)
        assert session_meta["sample_interval"] == 5
        assert session_meta["diagnostic_interval"] == 5
        assert session_meta["has_constraints"] is True
        assert session_meta["constraint_pair_count"] == 2
        assert session_meta["has_virtual_sites"] is False
        assert session_meta["unit_system"] is None

        def _forbid_linear_advance(*args, **kwargs):
            raise AssertionError("O(1) PRNG key restore must not invoke _advance_prng_key")

        monkeypatch.setattr(md_mod, "_advance_prng_key", _forbid_linear_advance)
        monkeypatch.setattr(carry_mod, "_advance_prng_key", _forbid_linear_advance)

        # Session settings, barostat, and molecule_ids restore automatically from checkpoint.
        sim2 = Simulation.from_checkpoint(
            loaded_ckpt,
            force_terms=terms,
            constraints=DistanceConstraints(pairs=pairs, distances=bond_lengths),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            retention=policy,
        )
        assert sim2.ensemble == "npt"
        assert sim2.dt == pytest.approx(0.002)
        sim2.run(6)
        ckpt2 = sim2.checkpoint()
        ckpt_full = sim_full.checkpoint()

    combined_steps = np.concatenate((sim1.frames.steps(), sim2.frames.steps()))
    combined_pos = np.concatenate((sim1.frames.positions(), sim2.frames.positions()), axis=0)
    combined_cells = np.concatenate((sim1.frames.cells(), sim2.frames.cells()), axis=0)
    np.testing.assert_array_equal(combined_steps, np.array([0, 5, 10], dtype=np.int64))
    np.testing.assert_array_equal(combined_pos, sim_full.frames.positions())
    np.testing.assert_array_equal(combined_cells, sim_full.frames.cells())
    np.testing.assert_array_equal(
        np.asarray(sim2.state.positions),
        np.asarray(sim_full.state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(sim2.state.velocities),
        np.asarray(sim_full.state.velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(sim2.state.forces),
        np.asarray(sim_full.state.forces),
    )
    np.testing.assert_array_equal(
        np.asarray(sim2.cell.matrix),
        np.asarray(sim_full.cell.matrix),
    )
    assert sim2.summary()["barostat_attempts"] == sim_full.summary()["barostat_attempts"] == 4
    assert sim2.summary()["barostat_accepted"] == sim_full.summary()["barostat_accepted"] == 2
    assert ckpt2.cell_history_cursor == ckpt_full.cell_history_cursor == 2


def test_npt_invalidation_for_temperature_cell_force_terms_and_session_validation() -> None:
    """NPT invalidates compiled blocks on temp change and forces on cell or term edits."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    lj = LennardJonesPotential(cutoff=4.0)
    barostat = MonteCarloBarostat(
        pressure=0.05,
        temperature=0.5,
        interval=4,
        max_log_volume_scale=0.04,
        seed=3,
    )
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024)

    with _forbid_filesystem_writes():
        sim = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=(lj,),
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=41),
            barostat=barostat,
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.5),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            block_size=4,
            retention=policy,
        )
        sim.run(6)
        exec_before = sim._carry.segment_carry.langevin_block_executor
        assert exec_before is not None
        prng_before = np.asarray(sim._carry.segment_carry.prng_key, dtype=np.uint32).copy()
        baro_rng_obj = sim._carry.segment_carry.barostat_rng
        baro_state_before = dict(baro_rng_obj.bit_generator.state)

        # 1. set_temperature updates both thermostat and barostat and drops compiled blocks.
        sim.set_temperature(1.8)
        assert sim._carry.thermostat.temperature == pytest.approx(1.8)
        assert sim._carry.barostat.temperature == pytest.approx(1.8)
        assert sim._carry.segment_carry.langevin_block_executor is None
        assert sim._carry.boundary_valid is True
        assert sim._carry.segment_carry.barostat_rng is baro_rng_obj

        sim.run(4)
        assert sim._carry.segment_carry.langevin_block_executor is not None
        assert sim._carry.segment_carry.langevin_block_executor is not exec_before
        prng_after = np.asarray(sim._carry.segment_carry.prng_key, dtype=np.uint32)
        assert not np.array_equal(prng_after, prng_before)
        assert sim._carry.segment_carry.barostat_rng is baro_rng_obj
        assert dict(baro_rng_obj.bit_generator.state) != baro_state_before
        assert sim.summary()["barostat_metadata"]["temperature"] == pytest.approx(1.8)

        # 2. set_cell invalidates cached forces and rebuilds neighbor cell cleanly.
        sim.set_cell(Cell.cubic(11.0))
        assert sim._carry.boundary_valid is False
        assert sim._carry.segment_carry.boundary_forces is None
        assert sim._carry.segment_carry.prepared_force_pipeline is None
        assert sim._carry.segment_carry.langevin_block_executor is None
        assert sim._carry.neighbor_manager is not None
        assert sim._carry.neighbor_manager.neighbor_list is None
        sim.run(2)
        assert sim.step == 12
        assert sim._carry.boundary_valid is True

        # 3. set_force_terms invalidates cached forces and preserves boundary_valid=False in ckpt.
        forces_before = np.asarray(sim.state.forces).copy()
        bond = HarmonicBondPotential(
            bonds=np.array([[0, 1]], dtype=np.int32),
            k=[40.0],
            length=[1.5],
        )
        sim.set_force_terms((lj, bond))
        assert sim._carry.boundary_valid is False
        assert sim._carry.segment_carry.boundary_forces is None
        assert sim._carry.segment_carry.prepared_force_pipeline is None

        invalidated_ckpt = sim.checkpoint()
        assert invalidated_ckpt.metadata["session"]["boundary_valid"] is False
        resumed_invalid = Simulation.from_checkpoint(
            invalidated_ckpt,
            force_terms=(lj, bond),
            neighbor_manager=NeighborListManager(sim.cell, cutoff=4.0, skin=1.5),
            retention=policy,
        )
        assert resumed_invalid._carry.boundary_valid is False
        assert resumed_invalid._carry.segment_carry.boundary_forces is None
        resumed_invalid.run(2)
        assert resumed_invalid._carry.boundary_valid is True
        assert not np.allclose(np.asarray(resumed_invalid.state.forces), forces_before, atol=1e-2)

        # 4. Session validation failures on from_checkpoint.
        with pytest.raises(TypeError):
            Simulation.from_checkpoint(invalidated_ckpt)  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="force_terms must be provided explicitly"):
            Simulation.from_checkpoint(invalidated_ckpt, force_terms=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="do not match checkpoint force_terms"):
            Simulation.from_checkpoint(invalidated_ckpt, force_terms=(lj,))
        with pytest.raises(ValueError, match="dt="):
            Simulation.from_checkpoint(invalidated_ckpt, force_terms=(lj, bond), dt=0.005)
        with pytest.raises(ValueError, match="sample_interval="):
            Simulation.from_checkpoint(
                invalidated_ckpt,
                force_terms=(lj, bond),
                sample_interval=3,
            )
        with pytest.raises(ValueError, match="without a unit_system"):
            Simulation.from_checkpoint(
                invalidated_ckpt,
                force_terms=(lj, bond),
                unit_system=MDUnitSystem(),
            )


def test_steered_hot_continuation_misaligned_7_plus_6_matches_13_zero_writes() -> None:
    """Steered MD 7 + 6 matches unbroken 13 with continuous work, target, and protocol time."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    pairs = np.array([[2, 3]], dtype=np.int32)
    bond_lengths = np.array([1.1], dtype=np.float32)
    terms = (
        LennardJonesPotential(cutoff=4.0),
        HarmonicBondPotential(
            bonds=np.array([[4, 5]], dtype=np.int32),
            k=[50.0],
            length=[1.1],
        ),
    )
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024, retain_velocities=True)
    steer_kwargs = {
        "ligand_indices": [0, 1],
        "direction": [1.0, 0.0, 0.0],
        "target_start": 1.55,
        "target_velocity": 8.0,
        "bias_k": 35.0,
    }

    with _forbid_filesystem_writes():
        c_full = _CountingConstraints(DistanceConstraints(pairs=pairs, distances=bond_lengths))
        nbr_full = NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2)
        sim_full = Simulation.steered(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=29),
            constraints=c_full,
            neighbor_manager=nbr_full,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
            **steer_kwargs,
        )
        seg_full = sim_full.run(13)

        c_split = _CountingConstraints(DistanceConstraints(pairs=pairs, distances=bond_lengths))
        nbr_split = NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2)
        sim_split = Simulation.steered(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=29),
            constraints=c_split,
            neighbor_manager=nbr_split,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
            **steer_kwargs,
        )
        seg1 = sim_split.run(7)
        assert seg1.ensemble == "steered_nvt"
        assert seg1.end_step == 7
        np.testing.assert_array_equal(sim_split.frames.steps(), np.array([0, 5], dtype=np.int64))
        mid_steering = sim_split.summary()["steering"]
        assert mid_steering["protocol_time"] == pytest.approx(7 * 0.002)
        assert mid_steering["previous_target"] == pytest.approx(1.55 + 8.0 * 7 * 0.002)

        seg2 = sim_split.run(6)
        assert seg2.start_step == 7
        assert seg2.end_step == 13
        assert seg_full.end_step == 13

        summary_full = sim_full.summary()
        summary_split = sim_split.summary()
        json_buf = io.StringIO()
        sim_split.export(json_buf, fmt="json")
        parsed_json = json.loads(json_buf.getvalue())

    np.testing.assert_array_equal(sim_full.frames.steps(), np.array([0, 5, 10], dtype=np.int64))
    np.testing.assert_array_equal(sim_split.frames.steps(), sim_full.frames.steps())
    np.testing.assert_array_equal(sim_split.frames.positions(), sim_full.frames.positions())
    np.testing.assert_array_equal(sim_split.frames.velocities(), sim_full.frames.velocities())
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.positions),
        np.asarray(sim_full.state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.velocities),
        np.asarray(sim_full.state.velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(sim_split.state.forces),
        np.asarray(sim_full.state.forces),
    )
    assert summary_split["steering"] == summary_full["steering"]
    assert summary_split["steering"]["protocol_time"] == pytest.approx(13 * 0.002)
    assert summary_split["steering"]["previous_target"] == pytest.approx(1.55 + 8.0 * 13 * 0.002)
    assert summary_split["steering"]["accumulated_work"] != 0.0
    assert parsed_json["steering"] == summary_split["steering"]
    assert sim_split.diagnostics.total_records == sim_full.diagnostics.total_records == 3
    assert c_split.apply_positions_calls == c_full.apply_positions_calls
    assert nbr_split.rebuild_count == nbr_full.rebuild_count


def test_steered_cold_checkpoint_roundtrip_uses_o1_prng_key_without_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-memory steered checkpoint restores work, target, protocol time, and PRNG key in O(1)."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    pairs = np.array([[2, 3]], dtype=np.int32)
    bond_lengths = np.array([1.1], dtype=np.float32)
    terms = (LennardJonesPotential(cutoff=4.0),)
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024, retain_velocities=True)
    steer_kwargs = {
        "ligand_indices": [0, 1],
        "direction": [1.0, 0.0, 0.0],
        "target_start": 1.55,
        "target_velocity": 8.0,
        "bias_k": 35.0,
    }

    with _forbid_filesystem_writes():
        sim_full = Simulation.steered(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=37),
            constraints=DistanceConstraints(pairs=pairs, distances=bond_lengths),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
            **steer_kwargs,
        )
        sim_full.run(13)

        sim1 = Simulation.steered(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=37),
            constraints=DistanceConstraints(pairs=pairs, distances=bond_lengths),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
            **steer_kwargs,
        )
        sim1.run(7)
        ckpt_stream = io.BytesIO()
        sim1.export(ckpt_stream, fmt="checkpoint")
        ckpt_stream.seek(0)
        loaded_ckpt = load_simulation_checkpoint(ckpt_stream)

        assert loaded_ckpt.prng_key is not None
        assert loaded_ckpt.prng_key.shape == (2,)
        assert loaded_ckpt.prng_key.dtype == np.uint32
        assert loaded_ckpt.thermostat["rng_step_offset"] == 7
        assert loaded_ckpt.steering["protocol_time"] == pytest.approx(7 * 0.002)
        assert loaded_ckpt.steering["previous_target"] == pytest.approx(1.55 + 8.0 * 7 * 0.002)
        assert loaded_ckpt.steering["ligand_indices"] == [0, 1]
        assert loaded_ckpt.metadata["session"]["ensemble"] == "steered_nvt"
        assert loaded_ckpt.metadata["session"]["initialized"] is True
        assert loaded_ckpt.metadata["session"]["boundary_valid"] is True

        def _forbid_linear_advance(*args, **kwargs):
            raise AssertionError("O(1) PRNG key restore must not invoke _advance_prng_key")

        monkeypatch.setattr(md_mod, "_advance_prng_key", _forbid_linear_advance)
        monkeypatch.setattr(carry_mod, "_advance_prng_key", _forbid_linear_advance)
        monkeypatch.setattr(steering_mod, "_advance_prng_key", _forbid_linear_advance)

        # Steering protocol and session settings restore directly from checkpoint.
        sim2 = Simulation.from_checkpoint(
            loaded_ckpt,
            force_terms=terms,
            constraints=DistanceConstraints(pairs=pairs, distances=bond_lengths),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            retention=policy,
        )
        assert sim2.ensemble == "steered_nvt"
        assert sim2.dt == pytest.approx(0.002)
        sim2.run(6)

        # Verify invalidation and strict steering validation.
        with pytest.raises(ValueError, match="bias_k does not match"):
            Simulation.from_checkpoint(
                loaded_ckpt,
                force_terms=terms,
                constraints=DistanceConstraints(pairs=pairs, distances=bond_lengths),
                bias_k=99.0,
            )
        with pytest.raises(ValueError, match="requires distance constraints"):
            Simulation.from_checkpoint(loaded_ckpt, force_terms=terms)

        sim2.set_temperature(1.5)
        assert sim2._carry.thermostat.temperature == pytest.approx(1.5)
        sim2.set_cell(Cell.cubic(11.0))
        assert sim2._carry.boundary_valid is False
        sim2.set_force_terms(terms)
        assert sim2._carry.boundary_valid is False
        sim2.run(2)
        assert sim2.step == 15
        assert sim2._carry.boundary_valid is True

    combined_steps = np.concatenate((sim1.frames.steps(), sim2.frames.steps()[:1]))
    combined_pos = np.concatenate((sim1.frames.positions(), sim2.frames.positions()[:1]), axis=0)
    np.testing.assert_array_equal(combined_steps, np.array([0, 5, 10], dtype=np.int64))
    np.testing.assert_array_equal(combined_pos, sim_full.frames.positions())
    # Compare step-13 state before the post-parity invalidation steps by checking sim2's run(6)
    # against a fresh restore.
    with _forbid_filesystem_writes():
        sim2_exact = Simulation.from_checkpoint(
            loaded_ckpt,
            force_terms=terms,
            constraints=DistanceConstraints(pairs=pairs, distances=bond_lengths),
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            retention=policy,
        )
        sim2_exact.run(6)
    np.testing.assert_array_equal(
        np.asarray(sim2_exact.state.positions),
        np.asarray(sim_full.state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(sim2_exact.state.velocities),
        np.asarray(sim_full.state.velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(sim2_exact.state.forces),
        np.asarray(sim_full.state.forces),
    )
    assert sim2_exact.summary()["steering"] == sim_full.summary()["steering"]


def test_crescale_npt_and_uninitialized_checkpoint_roundtrip_zero_writes() -> None:
    """CRescale NPT matches 7 + 6 vs 13, and pre-step-0 checkpoints preserve initialized=False."""

    positions, velocities, masses, cell = _lj_periodic_fixture()
    n_atoms = int(positions.shape[0])
    terms = (
        NonbondedPotential(
            sigma=np.full((n_atoms,), 1.0, dtype=np.float32),
            epsilon=np.full((n_atoms,), 0.4, dtype=np.float32),
            charges=np.zeros((n_atoms,), dtype=np.float32),
            cutoff=4.0,
            lj_shift=True,
            electrostatics="cutoff",
        ),
    )
    barostat = CRescaleBarostat(
        pressure=0.05,
        temperature=0.5,
        tau_p=1.0,
        compressibility=1.0e-2,
        interval=3,
        seed=13,
    )
    policy = RetentionPolicy.strict(max_bytes=1024 * 1024, retain_velocities=True)

    with _forbid_filesystem_writes():
        sim_full = Simulation(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=23),
            barostat=barostat,
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        # Capture checkpoint BEFORE step 0 runs: initialized and boundary_valid must stay False.
        pre_buf = io.BytesIO()
        sim_full.export(pre_buf, fmt="checkpoint")
        pre_buf.seek(0)
        pre_ckpt = load_simulation_checkpoint(pre_buf)
        assert pre_ckpt.metadata["session"]["initialized"] is False
        assert pre_ckpt.metadata["session"]["boundary_valid"] is False

        sim_from_pre = Simulation.from_checkpoint(
            pre_ckpt,
            force_terms=terms,
            neighbor_manager=NeighborListManager(cell, cutoff=4.0, skin=1.0, check_interval=2),
            retention=policy,
        )
        assert sim_from_pre._carry.initialized is False
        assert sim_from_pre._carry.boundary_valid is False

        sim_full.run(13)
        sim_from_pre.run(7)
        sim_from_pre.run(6)

        # Also verify uninitialized steered checkpoint preserves initialized=False.
        steered_pre = Simulation.steered(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=terms,
            thermostat=LangevinThermostat(temperature=0.5, friction=1.0, seed=23),
            ligand_indices=[0, 1],
            direction=[1.0, 0.0, 0.0],
            target_start=1.55,
            target_velocity=4.0,
            bias_k=20.0,
            dt=0.002,
            sample_interval=5,
            diagnostic_interval=5,
            retention=policy,
        )
        steered_buf = io.BytesIO()
        steered_pre.export(steered_buf, fmt="checkpoint")
        steered_buf.seek(0)
        steered_ckpt = load_simulation_checkpoint(steered_buf)
        assert steered_ckpt.metadata["session"]["initialized"] is False
        assert steered_ckpt.metadata["session"]["boundary_valid"] is False
        steered_restored = Simulation.from_checkpoint(
            steered_ckpt,
            force_terms=terms,
            retention=policy,
        )
        assert steered_restored._carry.initialized is False
        assert steered_restored._carry.boundary_valid is False
        steered_pre.run(6)
        steered_restored.run(6)

    np.testing.assert_array_equal(sim_from_pre.frames.steps(), np.array([0, 5, 10], dtype=np.int64))
    np.testing.assert_array_equal(sim_from_pre.frames.positions(), sim_full.frames.positions())
    np.testing.assert_array_equal(sim_from_pre.frames.cells(), sim_full.frames.cells())
    np.testing.assert_array_equal(
        np.asarray(sim_from_pre.state.positions),
        np.asarray(sim_full.state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(sim_from_pre.cell.matrix),
        np.asarray(sim_full.cell.matrix),
    )
    assert sim_from_pre.summary()["barostat_attempts"] == 4
    assert sim_from_pre.summary()["barostat_accepted"] == 4
    np.testing.assert_array_equal(
        np.asarray(steered_restored.state.positions),
        np.asarray(steered_pre.state.positions),
    )
    assert steered_restored.summary()["steering"] == steered_pre.summary()["steering"]
