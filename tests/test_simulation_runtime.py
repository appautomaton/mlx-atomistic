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

import mlx_atomistic.md as md_mod
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import HarmonicBondPotential, PositionalRestraintPotential
from mlx_atomistic.io import (
    load_npz_trajectory,
    load_simulation_checkpoint,
    read_dcd_frames,
)
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import LangevinThermostat, NoseHooverThermostat
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.simulation import RetentionPolicy, Simulation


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
