"""Regression tests for streaming NPT bounded memory and versioned proposal-history resume."""

from __future__ import annotations

import copy
import gc
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import mlx_atomistic.md as md_mod
from mlx_atomistic import CRescaleBarostat
from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.io import load_simulation_checkpoint, read_dcd_frames
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    NVTResult,
    ReporterEvent,
    SimulationConfig,
    SimulationState,
    _restore_barostat_state,
    simulate_npt,
)
from mlx_atomistic.prep.io import synthetic_prepared_system
from mlx_atomistic.prep.runner import run_mlx


def _small_periodic_fluid(
    *,
    cell: Cell | None = None,
    n_grid: int = 2,
    seed: int = 19,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Cell, NonbondedPotential]:
    """Build a compact periodic cutoff fluid supporting both MC and C-rescale NPT."""

    box = Cell.cubic(7.0) if cell is None else cell
    rng = np.random.default_rng(seed)
    h_mat = np.asarray(box.matrix, dtype=np.float64)
    fracs = [
        [(ix + 0.5) / n_grid, (iy + 0.5) / n_grid, (iz + 0.5) / n_grid]
        for ix in range(n_grid)
        for iy in range(n_grid)
        for iz in range(n_grid)
    ]
    n_atoms = len(fracs)
    frac_arr = np.asarray(fracs, dtype=np.float64) + rng.uniform(-0.04, 0.04, size=(n_atoms, 3))
    positions = (frac_arr @ h_mat).astype(np.float32)
    velocities = rng.normal(0.0, 0.5, size=(n_atoms, 3)).astype(np.float32)
    velocities -= velocities.mean(axis=0, keepdims=True)
    masses = np.ones((n_atoms,), dtype=np.float32)
    force_term = NonbondedPotential(
        sigma=np.full((n_atoms,), 1.0, dtype=np.float32),
        epsilon=np.full((n_atoms,), 0.4, dtype=np.float32),
        charges=np.zeros((n_atoms,), dtype=np.float32),
        cutoff=2.8,
        lj_shift=True,
        electrostatics="cutoff",
    )
    return positions, velocities, masses, box, force_term


def _prepared_npt_fixture():
    """Build a compact periodic PME prepared system admitted for prep.runner NPT."""

    prepared = synthetic_prepared_system()
    metadata = replace(
        prepared.metadata,
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="npt_streaming_memory_fixture",
        pme_config={
            "mesh_shape": [8, 8, 8],
            "alpha": 0.35,
            "real_cutoff": 5.0,
            "assignment_order": 2,
            "charge_tolerance": 1e-5,
            "background_policy": "reject_non_neutral",
        },
        protocol_metadata={
            **prepared.metadata.protocol_metadata,
            "nonbonded": {"cutoff": 5.0},
        },
        compatibility_report={
            "production_force_field": True,
            "hydrogens_present": True,
            "hydrogen_count": 1,
            "supported_terms": [
                "harmonic_bond",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
                "distance_constraint",
                "pme_mesh_periodic_electrostatics",
            ],
            "required_terms": [
                "harmonic_bond",
                "nonbonded_lj_coulomb",
                "nonbonded_exception",
                "distance_constraint",
                "pme_mesh_periodic_electrostatics",
            ],
            "unsupported_terms": [],
            "electrostatics_model": "pme",
        },
    )
    positions = np.asarray(
        [[0.0, 0.0, 0.0], [1.25, 0.0, 0.0], [4.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    return replace(
        prepared,
        metadata=metadata,
        symbols=np.asarray(["H", "O", "C"], dtype=str),
        atom_names=np.asarray(["H1", "O1", "C1"], dtype=str),
        atom_types=np.asarray(["H", "O", "C"], dtype=str),
        residue_names=np.asarray(["LIG", "LIG", "LIG"], dtype=str),
        residue_ids=np.asarray([1, 1, 1], dtype=np.int32),
        chain_ids=np.asarray(["A", "A", "A"], dtype=str),
        positions=positions,
        velocities=np.zeros((3, 3), dtype=np.float32),
        masses=np.asarray([1.008, 15.999, 12.011], dtype=np.float32),
        charges=np.asarray([0.1, -0.1, 0.0], dtype=np.float32),
        sigma=np.asarray([3.0, 3.0, 3.4], dtype=np.float32),
        epsilon=np.asarray([0.001, 0.001, 0.001], dtype=np.float32),
        constraints=np.asarray([[0, 1]], dtype=np.int32),
        constraint_distance=np.asarray([1.25], dtype=np.float32),
        nonbonded_exception_pairs=np.asarray([[0, 1]], dtype=np.int32),
        nonbonded_exception_charge_product=np.asarray([0.0], dtype=np.float32),
        nonbonded_exception_sigma=np.asarray([0.0], dtype=np.float32),
        nonbonded_exception_epsilon=np.asarray([0.0], dtype=np.float32),
        ligand_mask=np.asarray([True, True, True]),
        receptor_mask=np.asarray([False, False, False]),
        restraint_mask=np.asarray([False, False, False]),
        reference_positions=positions.copy(),
        cell_lengths=np.asarray([12.0, 12.0, 12.0], dtype=np.float32),
        pme_mesh_shape=np.asarray([8, 8, 8], dtype=np.int32),
        pme_alpha=np.asarray([0.35], dtype=np.float32),
        pme_real_cutoff=np.asarray([5.0], dtype=np.float32),
        pme_assignment_order=np.asarray([2], dtype=np.int32),
        pme_charge_tolerance=np.asarray([1e-5], dtype=np.float32),
        pme_deconvolve_assignment=np.asarray([True], dtype=bool),
        pme_background_policy=np.asarray(["reject_non_neutral"], dtype=str),
        molecule_ids=np.zeros((3,), dtype=np.int32),
    )


def _snapshot_event(event: ReporterEvent) -> dict[str, Any]:
    """Capture an immutable NumPy snapshot of one ReporterEvent for exact parity checks."""

    return {
        "ensemble": event.ensemble,
        "event_type": event.event_type,
        "step": int(event.step),
        "time": float(event.time),
        "positions": np.asarray(event.state.positions).copy(),
        "velocities": np.asarray(event.state.velocities).copy(),
        "forces": np.asarray(event.state.forces).copy(),
        "cell": None if event.cell is None else np.asarray(event.cell.matrix).copy(),
        "volume": None if event.cell is None else float(np.asarray(event.cell.volume)),
        "potential_energy": (
            None
            if event.potential_energy is None
            else np.asarray(event.potential_energy).copy()
        ),
        "kinetic_energy": (
            None if event.kinetic_energy is None else np.asarray(event.kinetic_energy).copy()
        ),
        "total_energy": (
            None if event.total_energy is None else np.asarray(event.total_energy).copy()
        ),
        "temperature": (
            None if event.temperature is None else np.asarray(event.temperature).copy()
        ),
        "pressure": None if event.pressure is None else np.asarray(event.pressure).copy(),
        "barostat": copy.deepcopy(event.barostat),
    }


def _assert_event_snapshots_equal(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> None:
    assert len(left) == len(right)
    for lhs, rhs in zip(left, right, strict=True):
        assert lhs["ensemble"] == rhs["ensemble"]
        assert lhs["event_type"] == rhs["event_type"]
        assert lhs["step"] == rhs["step"]
        assert lhs["time"] == rhs["time"]
        assert lhs["volume"] == rhs["volume"]
        assert lhs["barostat"] == rhs["barostat"]
        for field in (
            "positions",
            "velocities",
            "forces",
            "cell",
            "potential_energy",
            "kinetic_energy",
            "total_energy",
            "temperature",
            "pressure",
        ):
            if lhs[field] is None:
                assert rhs[field] is None
            else:
                np.testing.assert_array_equal(lhs[field], rhs[field])


@pytest.mark.parametrize("barostat_kind", ["monte_carlo", "c_rescale"])
@pytest.mark.parametrize("steps", [20, 21])
def test_npt_streaming_matches_dense_bit_for_bit(
    barostat_kind: str,
    steps: int,
) -> None:
    """Streaming and dense NPT must match bit-for-bit across states, diagnostics, and events."""

    positions, velocities, masses, cell, force_term = _small_periodic_fluid()
    barostat: MonteCarloBarostat | CRescaleBarostat
    if barostat_kind == "monte_carlo":
        barostat = MonteCarloBarostat(
            pressure=0.2,
            temperature=0.8,
            interval=4,
            max_log_volume_scale=0.05,
            seed=31,
        )
    else:
        barostat = CRescaleBarostat(
            pressure=0.2,
            temperature=0.8,
            tau_p=1.0,
            compressibility=0.05,
            interval=4,
            seed=31,
        )
    thermostat = LangevinThermostat(temperature=0.8, friction=1.0, seed=13)
    dense_events: list[dict[str, Any]] = []
    streaming_events: list[dict[str, Any]] = []

    dense = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.002,
            steps=steps,
            sample_interval=2,
            diagnostic_interval=2,
            pressure_diagnostics=True,
            pressure_virial_mode="analytic",
            retain_sampled_frames=True,
        ),
        thermostat=thermostat,
        barostat=barostat,
        reporters=lambda ev: dense_events.append(_snapshot_event(ev)),
    )
    streaming = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.002,
            steps=steps,
            sample_interval=2,
            diagnostic_interval=2,
            pressure_diagnostics=True,
            pressure_virial_mode="analytic",
            retain_sampled_frames=False,
        ),
        thermostat=thermostat,
        barostat=barostat,
        reporters=lambda ev: streaming_events.append(_snapshot_event(ev)),
    )

    assert streaming.final_state.step == dense.final_state.step == steps
    assert streaming.final_state.time == dense.final_state.time
    for attr in ("positions", "velocities", "forces"):
        np.testing.assert_array_equal(
            np.asarray(getattr(streaming.final_state, attr)),
            np.asarray(getattr(dense.final_state, attr)),
        )
    np.testing.assert_array_equal(
        np.asarray(streaming.final_cell.matrix),
        np.asarray(dense.final_cell.matrix),
    )
    assert streaming.barostat_attempts == dense.barostat_attempts == 5
    assert streaming.barostat_accepted == dense.barostat_accepted

    for series_name in (
        "diagnostic_steps",
        "diagnostic_time",
        "potential_energy",
        "kinetic_energy",
        "total_energy",
        "temperature",
        "virial_tensor",
        "pressure_tensor",
        "pressure",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(streaming, series_name)),
            np.asarray(getattr(dense, series_name)),
        )

    _assert_event_snapshots_equal(streaming_events, dense_events)
    event_types = {ev["event_type"] for ev in streaming_events}
    assert event_types == {"sample", "diagnostic", "barostat"}

    # Verify boundary sample events received the post-barostat cell and state.
    barostat_by_step = {
        ev["step"]: ev for ev in streaming_events if ev["event_type"] == "barostat"
    }
    sample_by_step = {
        ev["step"]: ev for ev in streaming_events if ev["event_type"] == "sample"
    }
    for boundary_step, baro_ev in barostat_by_step.items():
        assert boundary_step in sample_by_step
        np.testing.assert_array_equal(sample_by_step[boundary_step]["cell"], baro_ev["cell"])
        np.testing.assert_array_equal(
            sample_by_step[boundary_step]["positions"],
            baro_ev["positions"],
        )

    n_atoms = positions.shape[0]
    expected_frames = int(dense.cell_matrix.shape[0])
    assert expected_frames == (11 if steps == 20 else 12)
    assert streaming.sampled_positions.shape == (0, n_atoms, 3)
    assert streaming.sampled_velocities.shape == (0, n_atoms, 3)
    assert streaming.sampled_steps.shape == (0,)
    assert streaming.sampled_time.shape == (0,)
    assert streaming.cell_matrix.shape == (0, 3, 3)
    assert streaming.cell_lengths.shape == (0, 3)
    assert streaming.volume.shape == (0,)
    assert streaming.barostat_metadata["sampled_frame_count"] == expected_frames
    assert dense.barostat_metadata["sampled_frame_count"] == expected_frames

    # Even with no user reporters registered, sampled_frame_count stays exact.
    streaming_silent = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.002,
            steps=steps,
            sample_interval=2,
            diagnostic_interval=2,
            pressure_diagnostics=True,
            pressure_virial_mode="analytic",
            retain_sampled_frames=False,
        ),
        thermostat=thermostat,
        barostat=barostat,
        reporters=None,
    )
    assert streaming_silent.barostat_metadata["sampled_frame_count"] == expected_frames


def test_simulation_config_max_barostat_proposal_history_validation() -> None:
    """SimulationConfig validates max_barostat_proposal_history strictly."""

    assert SimulationConfig().max_barostat_proposal_history is None
    assert SimulationConfig(max_barostat_proposal_history=0).max_barostat_proposal_history == 0
    assert (
        SimulationConfig(max_barostat_proposal_history=np.int64(12)).max_barostat_proposal_history
        == 12
    )
    assert isinstance(
        SimulationConfig(max_barostat_proposal_history=np.int64(12)).max_barostat_proposal_history,
        int,
    )
    for bad in (True, False, -1, 1.5, "8"):
        with pytest.raises(ValueError, match="max_barostat_proposal_history"):
            SimulationConfig(max_barostat_proposal_history=bad)  # type: ignore[arg-type]


def test_npt_streaming_releases_early_segment_states_and_bounds_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long streaming NPT frees early segment SimulationStates and bounds metadata."""

    positions, velocities, masses, cell, force_term = _small_periodic_fluid()
    barostat = MonteCarloBarostat(
        pressure=0.2,
        temperature=0.8,
        interval=1,
        max_log_volume_scale=0.02,
        seed=41,
    )
    thermostat = LangevinThermostat(temperature=0.8, friction=1.0, seed=43)

    observed_watermark_sizes: list[int] = []
    orig_forward = md_mod._forward_npt_segment_events

    def _spy_forward(*args, **kwargs):
        result = orig_forward(*args, **kwargs)
        watermark = kwargs["last_forwarded_step_by_type"]
        observed_watermark_sizes.append(len(watermark))
        return result

    monkeypatch.setattr(md_mod, "_forward_npt_segment_events", _spy_forward)

    early_state_refs: list[weakref.ReferenceType[SimulationState]] = []
    midrun_checks: dict[str, int] = {}

    def _spy_reporter(event: ReporterEvent) -> None:
        if event.event_type != "barostat":
            return
        if 1 <= event.step <= 20:
            early_state_refs.append(weakref.ref(event.state))
        elif event.step == 50:
            gc.collect()
            midrun_checks["alive_early_states_at_step_50"] = sum(
                1 for ref in early_state_refs if ref() is not None
            )
            midrun_checks["live_nvt_results_at_step_50"] = sum(
                1 for obj in gc.get_objects() if isinstance(obj, NVTResult)
            )

    res_cap8 = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.001,
            steps=60,
            sample_interval=1,
            diagnostic_interval=10,
            retain_sampled_frames=False,
            max_barostat_proposal_history=8,
        ),
        thermostat=thermostat,
        barostat=barostat,
        reporters=_spy_reporter,
    )

    assert len(early_state_refs) == 20
    assert midrun_checks["alive_early_states_at_step_50"] == 0
    assert midrun_checks["live_nvt_results_at_step_50"] <= 2
    assert len(observed_watermark_sizes) == 60
    assert max(observed_watermark_sizes) <= 2

    meta8 = res_cap8.barostat_metadata
    assert meta8["proposal_history_schema_version"] == 2
    assert meta8["proposal_history_mode"] == "bounded"
    assert meta8["proposal_history_max_entries"] == 8
    assert meta8["proposal_history_dropped_count"] == 52
    assert len(meta8["proposal_history"]) == 8
    assert [record["attempt"] for record in meta8["proposal_history"]] == list(range(53, 61))
    assert meta8["proposal_history"][-1]["attempt"] == 60
    assert meta8["sampled_frame_count"] == 61

    # Verify cap=0 discards retained history while still forwarding all barostat events.
    cap0_barostat_attempts: list[int] = []
    res_cap0 = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.001,
            steps=60,
            sample_interval=1,
            diagnostic_interval=10,
            retain_sampled_frames=False,
            max_barostat_proposal_history=0,
        ),
        thermostat=thermostat,
        barostat=barostat,
        reporters=lambda ev: (
            cap0_barostat_attempts.append(int(ev.barostat["attempt"]))
            if ev.event_type == "barostat"
            else None
        ),
    )
    meta0 = res_cap0.barostat_metadata
    assert meta0["proposal_history_schema_version"] == 2
    assert meta0["proposal_history_mode"] == "bounded"
    assert meta0["proposal_history_max_entries"] == 0
    assert meta0["proposal_history_dropped_count"] == 60
    assert meta0["proposal_history"] == []
    assert cap0_barostat_attempts == list(range(1, 61))
    np.testing.assert_array_equal(
        np.asarray(res_cap0.final_state.positions),
        np.asarray(res_cap8.final_state.positions),
    )

    # Default streaming cap is 256 when max_barostat_proposal_history is omitted.
    res_default_stream = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.001,
            steps=4,
            sample_interval=2,
            diagnostic_interval=2,
            retain_sampled_frames=False,
        ),
        thermostat=thermostat,
        barostat=barostat,
    )
    assert res_default_stream.barostat_metadata["proposal_history_mode"] == "bounded"
    assert res_default_stream.barostat_metadata["proposal_history_max_entries"] == 256
    assert res_default_stream.barostat_metadata["proposal_history_dropped_count"] == 0
    assert len(res_default_stream.barostat_metadata["proposal_history"]) == 4

    # Default retained mode keeps full proposal history for backward compatibility.
    res_default_dense = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.001,
            steps=4,
            sample_interval=2,
            diagnostic_interval=2,
            retain_sampled_frames=True,
        ),
        thermostat=thermostat,
        barostat=barostat,
    )
    assert res_default_dense.barostat_metadata["proposal_history_schema_version"] == 2
    assert res_default_dense.barostat_metadata["proposal_history_mode"] == "full"
    assert res_default_dense.barostat_metadata["proposal_history_max_entries"] is None
    assert res_default_dense.barostat_metadata["proposal_history_dropped_count"] == 0
    assert len(res_default_dense.barostat_metadata["proposal_history"]) == 4


@pytest.mark.parametrize("barostat_interval", [2, 4])
def test_runner_streaming_npt_checkpoint_resume_equivalence(
    tmp_path: Path,
    barostat_interval: int,
) -> None:
    """Split streaming NPT run via run_mlx matches uninterrupted run across state, DCD, cursor."""

    prepared = _prepared_npt_fixture()
    common: dict[str, Any] = {
        "retain_sampled_frames": False,
        "max_barostat_proposal_history": 4,
        "require_production": True,
        "sample_interval": 2,
        "diagnostic_interval": 2,
        "dt": 0.001,
        "temperature": 1.0,
        "friction": 0.1,
        "seed": 29,
        "pressure_atm": 1.0,
        "barostat_interval": barostat_interval,
        "barostat_mode": "isotropic",
        "barostat_axes": (True, True, True),
        "barostat_max_log_volume_scale": 0.001,
        "restraint_k": 0.0,
        "minimize_steps": 0,
        "equilibration_steps": 0,
        "eager_nonbonded_pair_limit": 0,
        "protocol_overrides": {
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "monte_carlo",
            "npt_barostat": True,
        },
    }

    cont_dcd = tmp_path / f"cont-bi{barostat_interval}.dcd"
    cont_ckpt = tmp_path / f"cont-bi{barostat_interval}.ckpt.npz"
    continuous = run_mlx(
        prepared,
        steps=20,
        dcd_out=cont_dcd,
        checkpoint_out=cont_ckpt,
        **common,
    )

    seg1_dcd = tmp_path / f"seg1-bi{barostat_interval}.dcd"
    seg1_ckpt = tmp_path / f"seg1-bi{barostat_interval}.ckpt.npz"
    seg2_dcd = tmp_path / f"seg2-bi{barostat_interval}.dcd"
    seg2_ckpt = tmp_path / f"seg2-bi{barostat_interval}.ckpt.npz"
    first = run_mlx(
        prepared,
        steps=10,
        dcd_out=seg1_dcd,
        checkpoint_out=seg1_ckpt,
        **common,
    )
    resumed = run_mlx(
        prepared,
        steps=10,
        dcd_out=seg2_dcd,
        checkpoint_out=seg2_ckpt,
        resume_checkpoint=seg1_ckpt,
        **common,
    )

    assert not (tmp_path / "trajectory.npz").exists()
    assert resumed.final_state.step == continuous.final_state.step == 20
    assert resumed.final_state.time == pytest.approx(continuous.final_state.time)
    for attr in ("positions", "velocities", "forces"):
        np.testing.assert_allclose(
            np.asarray(getattr(resumed.final_state, attr)),
            np.asarray(getattr(continuous.final_state, attr)),
            rtol=1e-6,
            atol=1e-6,
        )
    np.testing.assert_allclose(
        np.asarray(resumed.final_cell.matrix),
        np.asarray(continuous.final_cell.matrix),
        rtol=1e-6,
        atol=1e-6,
    )
    assert resumed.barostat_attempts == continuous.barostat_attempts
    assert resumed.barostat_accepted == continuous.barostat_accepted
    assert resumed.barostat_metadata["proposal_history_mode"] == "bounded"
    assert resumed.barostat_metadata["proposal_history_max_entries"] == 4
    assert (
        resumed.barostat_metadata["proposal_history_dropped_count"]
        == continuous.barostat_metadata["proposal_history_dropped_count"]
    )
    assert (
        resumed.barostat_metadata["proposal_history"]
        == continuous.barostat_metadata["proposal_history"]
    )
    assert resumed.barostat_metadata["rng_state"] == continuous.barostat_metadata["rng_state"]
    assert first.sampled_positions.shape[0] == 0
    assert resumed.sampled_positions.shape[0] == 0

    cont_ckpt_data = load_simulation_checkpoint(cont_ckpt)
    seg1_ckpt_data = load_simulation_checkpoint(seg1_ckpt)
    seg2_ckpt_data = load_simulation_checkpoint(seg2_ckpt)
    assert seg1_ckpt_data.cell_history_cursor == 5
    assert seg2_ckpt_data.cell_history_cursor == cont_ckpt_data.cell_history_cursor == 10

    dcd_cont = read_dcd_frames(cont_dcd)
    dcd_seg1 = read_dcd_frames(seg1_dcd)
    dcd_seg2 = read_dcd_frames(seg2_dcd)
    assert dcd_cont.n_frames == 11
    assert dcd_seg1.n_frames == 6
    assert dcd_seg2.n_frames == 6
    assert dcd_seg1.n_frames + dcd_seg2.n_frames - 1 == dcd_cont.n_frames
    combined_positions = np.concatenate((dcd_seg1.positions, dcd_seg2.positions[1:]), axis=0)
    np.testing.assert_allclose(combined_positions, dcd_cont.positions, rtol=1e-6, atol=1e-6)
    assert dcd_cont.unit_cell_lengths is not None
    assert dcd_seg1.unit_cell_lengths is not None
    assert dcd_seg2.unit_cell_lengths is not None
    combined_lengths = np.concatenate(
        (dcd_seg1.unit_cell_lengths, dcd_seg2.unit_cell_lengths[1:]),
        axis=0,
    )
    np.testing.assert_allclose(combined_lengths, dcd_cont.unit_cell_lengths, rtol=1e-6, atol=1e-6)
    assert dcd_cont.unit_cell_angles is not None
    assert dcd_seg1.unit_cell_angles is not None
    assert dcd_seg2.unit_cell_angles is not None
    combined_angles = np.concatenate(
        (dcd_seg1.unit_cell_angles, dcd_seg2.unit_cell_angles[1:]),
        axis=0,
    )
    np.testing.assert_allclose(combined_angles, dcd_cont.unit_cell_angles, rtol=1e-6, atol=1e-6)


def test_runner_max_barostat_proposal_history_validation_and_cursor_metadata(
    tmp_path: Path,
) -> None:
    """run_mlx validates max_barostat_proposal_history and advances NPZ cursor metadata."""

    from mlx_atomistic.io import load_npz_trajectory

    prepared = _prepared_npt_fixture()
    with pytest.raises(ValueError, match="max_barostat_proposal_history"):
        run_mlx(prepared, steps=2, max_barostat_proposal_history=-1)
    with pytest.raises(ValueError, match="max_barostat_proposal_history"):
        run_mlx(
            prepared,
            steps=2,
            max_barostat_proposal_history=True,  # type: ignore[arg-type]
        )

    out_npz = tmp_path / "stream-meta.npz"
    with pytest.raises(ValueError, match="out requires retain_sampled_frames=True"):
        run_mlx(
            prepared,
            out=out_npz,
            retain_sampled_frames=False,
            steps=2,
        )
    run_mlx(
        prepared,
        out=out_npz,
        retain_sampled_frames=True,
        max_barostat_proposal_history=4,
        require_production=True,
        steps=10,
        sample_interval=2,
        diagnostic_interval=2,
        dt=0.001,
        temperature=1.0,
        friction=0.1,
        seed=29,
        pressure_atm=1.0,
        barostat_interval=2,
        barostat_mode="isotropic",
        barostat_axes=(True, True, True),
        barostat_max_log_volume_scale=0.001,
        restraint_k=0.0,
        minimize_steps=0,
        equilibration_steps=0,
        eager_nonbonded_pair_limit=0,
        protocol_overrides={
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": "monte_carlo",
            "npt_barostat": True,
        },
    )
    record = load_npz_trajectory(out_npz)
    assert record.metadata["cell_history_cursor_start"] == 0
    assert record.metadata["cell_history_cursor_end"] == 5


def test_barostat_proposal_history_migration_and_tamper_guards() -> None:
    """Verify v1 compatibility, cross-cap resume transitions, and fail-closed tamper checks."""

    positions, velocities, masses, cell, force_term = _small_periodic_fluid()
    barostat = MonteCarloBarostat(
        pressure=0.2,
        temperature=0.8,
        interval=2,
        max_log_volume_scale=0.02,
        seed=51,
    )
    thermostat = LangevinThermostat(temperature=0.8, friction=1.0, seed=53)

    # Generate valid full and bounded barostat metadata states.
    dense_part1 = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(dt=0.001, steps=10, sample_interval=2, retain_sampled_frames=True),
        thermostat=thermostat,
        barostat=barostat,
    )
    bounded_part1 = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.001,
            steps=10,
            sample_interval=2,
            retain_sampled_frames=False,
            max_barostat_proposal_history=2,
        ),
        thermostat=thermostat,
        barostat=barostat,
    )
    assert bounded_part1.barostat_attempts == 5
    assert bounded_part1.barostat_metadata["proposal_history_dropped_count"] == 3
    assert [r["attempt"] for r in bounded_part1.barostat_metadata["proposal_history"]] == [4, 5]

    # Legacy v1 checkpoint without schema_version or mode keys restores cleanly when intact.
    legacy_v1 = copy.deepcopy(dense_part1.barostat_metadata)
    for key in (
        "proposal_history_schema_version",
        "proposal_history_mode",
        "proposal_history_max_entries",
        "proposal_history_dropped_count",
        "sampled_frame_count",
    ):
        legacy_v1.pop(key, None)
    restored_v1 = _restore_barostat_state(
        barostat,
        np.random.default_rng(barostat.seed),
        legacy_v1,
        current_volume=float(np.asarray(dense_part1.final_cell.volume)),
        molecule_count=positions.shape[0],
        center_of_mass_motion_interval=None,
    )
    assert restored_v1[0] == 5
    assert len(restored_v1[8]) == 5

    # Legacy v1 checkpoint with truncated proposal_history must still fail closed.
    truncated_v1 = copy.deepcopy(legacy_v1)
    truncated_v1["proposal_history"] = truncated_v1["proposal_history"][-2:]
    with pytest.raises(ValueError, match="proposal history does not match attempts"):
        _restore_barostat_state(
            barostat,
            np.random.default_rng(barostat.seed),
            truncated_v1,
            current_volume=float(np.asarray(dense_part1.final_cell.volume)),
            molecule_count=positions.shape[0],
            center_of_mass_motion_interval=None,
        )

    # Resuming a narrower bounded checkpoint (cap=2) with a wider cap (cap=6) succeeds and chains.
    widened_part2 = simulate_npt(
        bounded_part1.final_state.positions,
        bounded_part1.final_state.velocities,
        masses=masses,
        cell=bounded_part1.final_cell,
        force_terms=bounded_part1.final_force_terms,
        config=SimulationConfig(
            dt=0.001,
            steps=4,
            initial_step=bounded_part1.final_state.step,
            initial_time=bounded_part1.final_state.time,
            sample_interval=2,
            retain_sampled_frames=False,
            max_barostat_proposal_history=6,
        ),
        thermostat=replace(thermostat, rng_step_offset=bounded_part1.final_state.step),
        barostat=barostat,
        barostat_state=bounded_part1.barostat_metadata,
    )
    assert widened_part2.barostat_attempts == 7
    assert widened_part2.barostat_metadata["proposal_history_mode"] == "bounded"
    assert widened_part2.barostat_metadata["proposal_history_max_entries"] == 6
    assert widened_part2.barostat_metadata["proposal_history_dropped_count"] == 3
    assert [r["attempt"] for r in widened_part2.barostat_metadata["proposal_history"]] == [
        4,
        5,
        6,
        7,
    ]
    # The widened checkpoint itself must pass strict restoration validation.
    restored_widened = _restore_barostat_state(
        barostat,
        np.random.default_rng(barostat.seed),
        widened_part2.barostat_metadata,
        current_volume=float(np.asarray(widened_part2.final_cell.volume)),
        molecule_count=positions.shape[0],
        center_of_mass_motion_interval=None,
    )
    assert restored_widened[0] == 7
    assert [r["attempt"] for r in restored_widened[8]] == [4, 5, 6, 7]

    # Resuming a bounded checkpoint with dropped entries in retain_sampled_frames=True stays valid.
    resumed_dense_from_bounded = simulate_npt(
        bounded_part1.final_state.positions,
        bounded_part1.final_state.velocities,
        masses=masses,
        cell=bounded_part1.final_cell,
        force_terms=bounded_part1.final_force_terms,
        config=SimulationConfig(
            dt=0.001,
            steps=4,
            initial_step=bounded_part1.final_state.step,
            initial_time=bounded_part1.final_state.time,
            sample_interval=2,
            retain_sampled_frames=True,
        ),
        thermostat=replace(thermostat, rng_step_offset=bounded_part1.final_state.step),
        barostat=barostat,
        barostat_state=bounded_part1.barostat_metadata,
    )
    assert resumed_dense_from_bounded.barostat_metadata["proposal_history_mode"] == "bounded"
    assert resumed_dense_from_bounded.barostat_metadata["proposal_history_dropped_count"] == 3
    _restore_barostat_state(
        barostat,
        np.random.default_rng(barostat.seed),
        resumed_dense_from_bounded.barostat_metadata,
        current_volume=float(np.asarray(resumed_dense_from_bounded.final_cell.volume)),
        molecule_count=positions.shape[0],
        center_of_mass_motion_interval=None,
    )

    # Tampered bounded and full checkpoints must all fail closed with ValueError.
    base_bounded = copy.deepcopy(bounded_part1.barostat_metadata)
    tampered_cases: list[tuple[str, dict[str, Any]]] = []

    bad_sum = copy.deepcopy(base_bounded)
    bad_sum["proposal_history_dropped_count"] = 2
    tampered_cases.append(("dropped_plus_len_mismatch", bad_sum))

    bad_exceeds_cap = copy.deepcopy(base_bounded)
    bad_exceeds_cap["proposal_history_max_entries"] = 1
    tampered_cases.append(("exceeds_cap", bad_exceeds_cap))

    bad_empty_nonzero_cap = copy.deepcopy(base_bounded)
    bad_empty_nonzero_cap["proposal_history"] = []
    bad_empty_nonzero_cap["proposal_history_dropped_count"] = 5
    tampered_cases.append(("empty_with_positive_cap", bad_empty_nonzero_cap))

    bad_non_consecutive = copy.deepcopy(base_bounded)
    bad_non_consecutive["proposal_history"][0]["attempt"] = 3
    tampered_cases.append(("non_consecutive_attempt", bad_non_consecutive))

    bad_trailing_attempt = copy.deepcopy(base_bounded)
    bad_trailing_attempt["proposal_history"][0]["attempt"] = 3
    bad_trailing_attempt["proposal_history"][1]["attempt"] = 4
    tampered_cases.append(("wrong_trailing_attempt", bad_trailing_attempt))

    bad_bool_cap = copy.deepcopy(base_bounded)
    bad_bool_cap["proposal_history_max_entries"] = True
    tampered_cases.append(("bool_cap", bad_bool_cap))

    bad_bool_dropped = copy.deepcopy(base_bounded)
    bad_bool_dropped["proposal_history_dropped_count"] = False
    tampered_cases.append(("bool_dropped", bad_bool_dropped))

    bad_mode = copy.deepcopy(base_bounded)
    bad_mode["proposal_history_mode"] = "truncated"
    tampered_cases.append(("unknown_mode", bad_mode))

    bad_schema_version = copy.deepcopy(base_bounded)
    bad_schema_version["proposal_history_schema_version"] = 99
    tampered_cases.append(("unsupported_schema_version", bad_schema_version))

    bad_full_dropped = copy.deepcopy(dense_part1.barostat_metadata)
    bad_full_dropped["proposal_history_dropped_count"] = 1
    tampered_cases.append(("full_with_nonzero_dropped", bad_full_dropped))

    # Zero-cap resume with zero new attempts still emits a valid bounded checkpoint.
    cap0_part1 = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=force_term,
        config=SimulationConfig(
            dt=0.001,
            steps=6,
            sample_interval=2,
            retain_sampled_frames=False,
            max_barostat_proposal_history=0,
        ),
        thermostat=thermostat,
        barostat=barostat,
    )
    cap0_zero_steps = simulate_npt(
        cap0_part1.final_state.positions,
        cap0_part1.final_state.velocities,
        masses=masses,
        cell=cap0_part1.final_cell,
        force_terms=cap0_part1.final_force_terms,
        config=SimulationConfig(
            dt=0.001,
            steps=0,
            initial_step=cap0_part1.final_state.step,
            initial_time=cap0_part1.final_state.time,
            sample_interval=2,
            retain_sampled_frames=False,
            max_barostat_proposal_history=4,
        ),
        thermostat=replace(thermostat, rng_step_offset=cap0_part1.final_state.step),
        barostat=barostat,
        barostat_state=cap0_part1.barostat_metadata,
    )
    assert cap0_zero_steps.barostat_metadata["sampled_frame_count"] == 1
    assert cap0_zero_steps.barostat_metadata["proposal_history_max_entries"] == 0
    assert cap0_zero_steps.barostat_metadata["proposal_history_dropped_count"] == 3
    _restore_barostat_state(
        barostat,
        np.random.default_rng(barostat.seed),
        cap0_zero_steps.barostat_metadata,
        current_volume=float(np.asarray(cap0_zero_steps.final_cell.volume)),
        molecule_count=positions.shape[0],
        center_of_mass_motion_interval=None,
    )

    vol = float(np.asarray(bounded_part1.final_cell.volume))
    for _label, payload in tampered_cases:
        with pytest.raises(ValueError, match="proposal_history|proposal history"):
            _restore_barostat_state(
                barostat,
                np.random.default_rng(barostat.seed),
                payload,
                current_volume=vol,
                molecule_count=positions.shape[0],
                center_of_mass_motion_interval=None,
            )


def test_lazy_diagnostic_scalars_drain_at_evaluation_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All intermediate diagnostic mx.arrays drain at evaluation_interval without extra syncs."""

    import mlx.core as mx

    from mlx_atomistic.lj import LennardJonesPotential
    from mlx_atomistic.md import simulate_nve, simulate_nvt
    from mlx_atomistic.neighbors import NeighborListManager
    from mlx_atomistic.prep.replicas import _simulate_batched_nvt
    from mlx_atomistic.units import MDUnitSystem

    positions, velocities, masses, cell, force_term = _small_periodic_fluid()

    def _run_and_track_evals(runner_fn):
        evaluated_ids: set[int] = set()
        eval_calls = 0
        orig_eval = mx.eval

        def _spy_eval(*args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            for item in args:
                if isinstance(item, mx.array):
                    evaluated_ids.add(id(item))
            return orig_eval(*args, **kwargs)

        stacked_inputs: list[list[mx.array]] = []
        orig_stack = mx.stack

        def _spy_stack(arrays, *args, **kwargs):
            stacked_inputs.append([arr for arr in arrays if isinstance(arr, mx.array)])
            return orig_stack(arrays, *args, **kwargs)

        monkeypatch.setattr(mx, "eval", _spy_eval)
        monkeypatch.setattr(mx, "stack", _spy_stack)
        result = runner_fn()
        return result, evaluated_ids, eval_calls, stacked_inputs

    # 1. simulate_nve with diagnostic_interval=1, evaluation_interval=5, retain_sampled_frames=False
    nve_cfg = SimulationConfig(
        dt=0.002,
        steps=10,
        sample_interval=5,
        diagnostic_interval=1,
        evaluation_interval=5,
        pressure_diagnostics=True,
        pressure_virial_mode="analytic",
        retain_sampled_frames=False,
    )
    nve_res, nve_eval_ids, nve_eval_calls, nve_stacked = _run_and_track_evals(
        lambda: simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=force_term,
            config=nve_cfg,
        )
    )
    assert nve_res.potential_energy.shape == (11,)
    # Every stacked diagnostic series from steps 0..10 was evaluated before mx.stack.
    nve_diag_stacks = [group for group in nve_stacked if len(group) == 11]
    assert len(nve_diag_stacks) >= 7
    for group in nve_diag_stacks:
        for arr in group:
            assert id(arr) in nve_eval_ids
    # Compare runtime barrier sync count against diagnostic_interval=5: zero extra barriers.
    nve_sparse_res, _, _, _ = _run_and_track_evals(
        lambda: simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=force_term,
            config=replace(nve_cfg, diagnostic_interval=5),
        )
    )
    assert (
        nve_res.runtime_sync_report["runtime_sync_total_count"]
        == nve_sparse_res.runtime_sync_report["runtime_sync_total_count"]
    )
    # Without analytic virial host checks, even raw mx.eval count matches identically.
    nve_nop_cfg = replace(nve_cfg, pressure_diagnostics=False)
    _, _, nve_nop_dense_calls, _ = _run_and_track_evals(
        lambda: simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=force_term,
            config=nve_nop_cfg,
        )
    )
    _, _, nve_nop_sparse_calls, _ = _run_and_track_evals(
        lambda: simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=force_term,
            config=replace(nve_nop_cfg, diagnostic_interval=5),
        )
    )
    assert nve_nop_dense_calls == nve_nop_sparse_calls

    # 2. simulate_nvt per-step path
    thermostat = LangevinThermostat(temperature=0.8, friction=1.0, seed=11)
    nvt_res, nvt_eval_ids, _, nvt_stacked = _run_and_track_evals(
        lambda: simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=force_term,
            config=nve_cfg,
            thermostat=thermostat,
        )
    )
    assert nvt_res.potential_energy.shape == (11,)
    nvt_diag_stacks = [group for group in nvt_stacked if len(group) == 11]
    assert len(nvt_diag_stacks) >= 7
    for group in nvt_diag_stacks:
        for arr in group:
            assert id(arr) in nvt_eval_ids
    nvt_sparse_res, _, _, _ = _run_and_track_evals(
        lambda: simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=force_term,
            config=replace(nve_cfg, diagnostic_interval=5),
            thermostat=thermostat,
        )
    )
    assert (
        nvt_res.runtime_sync_report["runtime_sync_total_count"]
        == nvt_sparse_res.runtime_sync_report["runtime_sync_total_count"]
    )

    # 3. simulate_nvt compiled batched Langevin path (block_size=2)
    lj = LennardJonesPotential(cutoff=2.5)
    batched_cfg = SimulationConfig(
        dt=0.002,
        steps=10,
        sample_interval=5,
        diagnostic_interval=1,
        evaluation_interval=5,
        block_size=2,
        pressure_diagnostics=False,
        retain_sampled_frames=False,
    )
    batched_mgr = NeighborListManager(cell, cutoff=2.5, skin=0.6, backend="mlx_cell_pairs")
    batched_res, batched_eval_ids, _, batched_stacked = _run_and_track_evals(
        lambda: simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            neighbor_manager=batched_mgr,
            config=batched_cfg,
            thermostat=thermostat,
        )
    )
    assert batched_res.potential_energy.shape == (11,)
    assert not batched_res.virial_measured
    assert not batched_res.pressure_measured
    batched_diag_stacks = [group for group in batched_stacked if len(group) == 11]
    assert batched_diag_stacks
    assert all(arr.ndim == 0 for group in batched_diag_stacks for arr in group)
    for group in batched_diag_stacks:
        for arr in group:
            assert id(arr) in batched_eval_ids

    # 4. replicas._simulate_batched_nvt drains intermediate diagnostics at the 25-step barrier.
    class _ZeroForce:
        def energy_forces(self, pos, cell=None, pairs=None):
            del cell, pairs
            return mx.sum(pos[:, 0] * 0.0), mx.zeros_like(pos)

    rep_pos = np.repeat(positions[None, :, :], 2, axis=0)
    rep_vel = np.repeat(velocities[None, :, :], 2, axis=0)
    rep_res, rep_eval_ids, _, rep_stacked = _run_and_track_evals(
        lambda: _simulate_batched_nvt(
            rep_pos,
            rep_vel,
            masses=masses,
            cell=None,
            force_terms=(_ZeroForce(),),
            constraints=None,
            steps=10,
            dt=0.001,
            sample_interval=5,
            diagnostic_interval=1,
            temperature=300.0,
            friction=1.0,
            seed=7,
            unit_system=MDUnitSystem(),
            selected_replica=0,
        )
    )
    assert rep_res.potential_energy.shape == (11, 2)
    rep_diag_stacks = [group for group in rep_stacked if len(group) == 11]
    assert len(rep_diag_stacks) >= 6
    for group in rep_diag_stacks:
        for arr in group:
            assert id(arr) in rep_eval_ids


def test_crescale_speed_precomputed_reduction_silent_npt_and_float64_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify C-rescale force-only paths, hoisted reductions, silent NPT, and float64 accuracy."""

    import math

    import mlx.core as mx

    import mlx_atomistic._md_thermodynamics as thermo_mod

    # 1. CRescaleBarostat avoids unused boundary energy and post-barostat energy evaluations.
    class _CountingAnalyticTerm:
        name = "counting_analytic"
        supports_virial = True
        analytic_virial_supported = True

        def __init__(self) -> None:
            self.calls: list[str] = []

        def _runtime_forces(self, positions, *, cell=None, pairs=None):
            del cell, pairs
            self.calls.append("forces")
            return mx.zeros_like(positions)

        def _runtime_energy(self, positions, *, cell=None, pairs=None):
            del cell, pairs
            self.calls.append("energy")
            return mx.sum(positions * 0.0)

        def energy_forces(self, positions, cell=None, pairs=None):
            del cell, pairs
            self.calls.append("energy_forces")
            return mx.sum(positions * 0.0), mx.zeros_like(positions)

        def energy_forces_with_components(self, positions, cell=None, pairs=None):
            del cell, pairs
            self.calls.append("diagnostic")
            energy = mx.sum(positions * 0.0)
            return energy, mx.zeros_like(positions), {"zero": energy}

        def analytic_virial_tensor(
            self,
            positions,
            *,
            cell=None,
            pairs=None,
            masses=None,
            molecule_ids=None,
        ):
            del cell, pairs, masses, molecule_ids
            self.calls.append("virial")
            return mx.zeros((3, 3), dtype=positions.dtype)

    positions, velocities, masses, cell, force_term = _small_periodic_fluid()
    counting_term = _CountingAnalyticTerm()
    crescale = CRescaleBarostat(
        pressure=0.2,
        temperature=0.8,
        tau_p=1.0,
        compressibility=0.05,
        interval=3,
        seed=17,
    )
    thermostat = LangevinThermostat(temperature=0.8, friction=1.0, seed=13)
    simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=(counting_term,),
        config=SimulationConfig(
            dt=0.002,
            steps=3,
            sample_interval=3,
            diagnostic_interval=10,
            pressure_diagnostics=False,
            retain_sampled_frames=False,
        ),
        thermostat=thermostat,
        barostat=crescale,
        reporters=None,
    )
    assert "energy" not in counting_term.calls
    assert "energy_forces" not in counting_term.calls
    assert counting_term.calls.count("forces") == 4

    # 2. Precomputed barostat_topology.reduction skips CPU label grouping in kinetic pressure.
    orig_normalize = thermo_mod.normalize_molecule_ids
    thermo_normalize_calls = 0

    def _spy_normalize(*args, **kwargs):
        nonlocal thermo_normalize_calls
        thermo_normalize_calls += 1
        return orig_normalize(*args, **kwargs)

    monkeypatch.setattr(thermo_mod, "normalize_molecule_ids", _spy_normalize)
    n_atoms = positions.shape[0]
    poly_ids = np.repeat(np.arange(n_atoms // 2, dtype=np.int32), 2)
    for mol_ids in (None, poly_ids):
        simulate_npt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=force_term,
            molecule_ids=mol_ids,
            config=SimulationConfig(
                dt=0.002,
                steps=6,
                sample_interval=2,
                diagnostic_interval=2,
                pressure_diagnostics=True,
                pressure_virial_mode="analytic",
                retain_sampled_frames=False,
            ),
            thermostat=thermostat,
            barostat=crescale,
            reporters=None,
        )
    assert thermo_normalize_calls == 0

    # 3. Silent simulate_npt (reporters=None) skips _forward_npt_segment_events and keeps counts.
    def _forbid_forward(*_args, **_kwargs):
        raise AssertionError("_forward_npt_segment_events must not run when reporters=None")

    monkeypatch.setattr(md_mod, "_forward_npt_segment_events", _forbid_forward)
    for initial_step, steps, sample_interval, expected_count in (
        (0, 0, 2, 1),
        (0, 20, 2, 11),
        (0, 21, 2, 12),
        (10, 10, 3, 5),
    ):
        silent_res = simulate_npt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=force_term,
            config=SimulationConfig(
                dt=0.002,
                steps=steps,
                initial_step=initial_step,
                initial_time=initial_step * 0.002,
                sample_interval=sample_interval,
                diagnostic_interval=max(1, sample_interval),
                pressure_diagnostics=False,
                retain_sampled_frames=False,
            ),
            thermostat=thermostat,
            barostat=crescale,
            reporters=None,
        )
        assert silent_res.barostat_metadata["sampled_frame_count"] == expected_count

    # 4. Monatomic coordinate strain preserves unwrapped coordinates and 1e-5 float64 strain.
    topo_mono = md_mod._prepare_barostat_topology(
        None,
        particle_count=2,
        dtype=mx.float32,
        constraints=None,
    )
    unwrapped = mx.array([[1000.0, -500.0, 250.0], [1005.0, 502.0, -750.0]], dtype=mx.float32)
    src_ortho = Cell.orthorhombic([10.0, 10.0, 10.0])
    eps = 1.0e-5
    tgt_ortho = Cell.orthorhombic(
        [10.0 * (1.0 + eps), 10.0 * (1.0 - eps), 10.0 * (1.0 + 2.0 * eps)]
    )
    strained_ortho = np.asarray(
        md_mod._strained_positions_from_topology(
            unwrapped,
            source_cell=src_ortho,
            target_cell=tgt_ortho,
            masses=None,
            topology=topo_mono,
        ),
        dtype=np.float64,
    )
    m_ortho = np.linalg.solve(
        np.asarray(src_ortho.matrix, dtype=np.float64),
        np.asarray(tgt_ortho.matrix, dtype=np.float64),
    )
    expected_ortho = np.asarray(unwrapped, dtype=np.float64) @ m_ortho
    np.testing.assert_allclose(strained_ortho, expected_ortho, rtol=1e-6, atol=1e-4)

    src_tri = Cell.triclinic([[10.0, 0.0, 0.0], [1.2, 9.8, 0.0], [0.4, -0.6, 9.5]])
    tgt_tri = Cell.triclinic(
        np.asarray(src_tri.matrix, dtype=np.float64)
        * np.asarray([1.0 + eps, 1.0 - eps, 1.0 + 2.0 * eps])[None, :]
    )
    strained_tri = np.asarray(
        md_mod._strained_positions_from_topology(
            unwrapped,
            source_cell=src_tri,
            target_cell=tgt_tri,
            masses=None,
            topology=topo_mono,
        ),
        dtype=np.float64,
    )
    m_tri = np.linalg.solve(
        np.asarray(src_tri.matrix, dtype=np.float64),
        np.asarray(tgt_tri.matrix, dtype=np.float64),
    )
    expected_tri = np.asarray(unwrapped, dtype=np.float64) @ m_tri
    np.testing.assert_allclose(strained_tri, expected_tri, rtol=1e-6, atol=1e-4)

    # 5. _crescale_scale_velocities avoids float32 (1/s - 1) cancellation on tiny strains.
    vel_arr = mx.array([[1.5, -2.5, 0.75], [-0.5, 1.25, -1.75]], dtype=mx.float32)
    mass_arr = mx.array([1.0, 2.0], dtype=mx.float32)
    tiny_scales = (1.0 + 1.0e-5, 1.0 - 2.0e-5, 1.0 + 3.0e-5)
    factors64 = np.asarray(tiny_scales, dtype=np.float64)
    delta64 = (1.0 - factors64) / factors64
    scaled_mono = np.asarray(
        md_mod._crescale_scale_velocities(
            vel_arr,
            mass_arr,
            tiny_scales,
            topology=topo_mono,
            molecule_ids=None,
        ),
        dtype=np.float64,
    )
    vel64 = np.asarray(vel_arr, dtype=np.float64)
    np.testing.assert_allclose(
        scaled_mono - vel64,
        vel64 * delta64[None, :],
        rtol=5e-3,
        atol=1e-7,
    )
    topo_mol = md_mod._prepare_barostat_topology(
        np.array([0, 0], dtype=np.int32),
        particle_count=2,
        dtype=mx.float32,
        constraints=None,
    )
    scaled_mol = np.asarray(
        md_mod._crescale_scale_velocities(
            vel_arr,
            mass_arr,
            tiny_scales,
            topology=topo_mol,
            molecule_ids=np.array([0, 0], dtype=np.int32),
        ),
        dtype=np.float64,
    )
    com_v = (mass_arr[0].item() * vel64[0] + mass_arr[1].item() * vel64[1]) / 3.0
    np.testing.assert_allclose(
        scaled_mol - vel64,
        np.broadcast_to(com_v * delta64, vel64.shape),
        rtol=5e-3,
        atol=1e-7,
    )

    # 6. MC acceptance log1p matches exact float64 on tiny dV / V.
    v_old = 1024.0
    dv = 2.0**-30
    v_new = v_old + dv
    log_acc = md_mod._barostat_log_acceptance_probability(
        delta_energy=0.0,
        pressure=0.0,
        old_volume=v_old,
        new_volume=v_new,
        molecule_count=1000,
        beta=1.0,
        log_reverse_over_forward=0.0,
    )
    assert log_acc == pytest.approx(1000.0 * math.log1p(dv / v_old), rel=1e-14, abs=1e-22)

    # 7. C-rescale pressure tensor combines kinetic and virial in float64 to avoid cancellation.
    large_val = 200_000.0
    net_diag = 123.5
    box_vol = 1000.0

    class _CancelVirialTerm:
        name = "cancel_virial"
        supports_virial = True
        analytic_virial_supported = True

        def _runtime_forces(self, pos, *, cell=None, pairs=None):
            del cell, pairs
            return mx.zeros_like(pos)

        def energy_forces(self, pos, cell=None, pairs=None):
            del cell, pairs
            return mx.array(0.0, dtype=pos.dtype), mx.zeros_like(pos)

        def analytic_virial_tensor(
            self,
            pos,
            *,
            cell=None,
            pairs=None,
            masses=None,
            molecule_ids=None,
        ):
            del pos, cell, pairs, masses, molecule_ids
            return mx.diag(mx.array([net_diag - large_val] * 3, dtype=mx.float32))

    # Craft velocities whose float32 kinetic tensor diagonal is +200000.0.
    v_mag = math.sqrt(large_val)
    cancel_state = SimulationState(
        positions=mx.array([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]], dtype=mx.float32),
        velocities=mx.array([[v_mag, v_mag, v_mag], [0.0, 0.0, 0.0]], dtype=mx.float32),
        masses=mx.array([1.0, 1.0], dtype=mx.float32),
        forces=mx.zeros((2, 3), dtype=mx.float32),
        step=1,
        time=0.001,
    )
    cancel_cell = Cell.cubic(10.0)
    k_exact = np.asarray(
        thermo_mod.kinetic_pressure_tensor(cancel_state.velocities, cancel_state.masses),
        dtype=np.float64,
    )
    w_exact = np.diag(np.array([net_diag - large_val] * 3, dtype=np.float32)).astype(np.float64)
    expected_p = float(np.trace((k_exact + w_exact) / box_vol) / 3.0)
    _, _, _, _, _, extra = md_mod._apply_crescale_barostat_step(
        cancel_state,
        (_CancelVirialTerm(),),
        cancel_cell,
        barostat=CRescaleBarostat(
            pressure=0.0,
            temperature=1.0,
            tau_p=100.0,
            compressibility=1e-4,
            interval=1,
            seed=3,
        ),
        rng=np.random.default_rng(3),
        dt_eff=0.001,
        kinetic_energy_scale=1.0,
        boltzmann_constant=1.0,
        constraints=None,
    )
    assert extra["instantaneous_pressure"] == pytest.approx(expected_p, rel=1e-12, abs=1e-12)
