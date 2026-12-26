"""Zero-disk CPU float32 tests for sparse MD diagnostics and bounded retention."""

from __future__ import annotations

import csv
import gc
import io
import json
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic._md_thermodynamics as md_thermo
import mlx_atomistic.md as md
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.io import (
    RuntimeTraceReporter,
    ScalarLogReporter,
    StreamingDCDReporter,
    load_npz_trajectory,
    save_npz_trajectory,
    trajectory_record_from_result,
)
from mlx_atomistic.lj import LennardJonesPotential
from mlx_atomistic.md import (
    CRescaleBarostat,
    LangevinThermostat,
    MonteCarloBarostat,
    ReporterEvent,
    SimulationConfig,
    _NPTHotSegmentCarry,
    _simulate_npt,
    simulate_npt,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.steering import _simulate_steered_nvt


class _ZeroVirialTerm:
    """Analytic-virial force term whose configurational virial and forces are exact zero."""

    name = "zero_virial"
    supports_virial = True
    analytic_virial_supported = True
    supports_compile = False

    def __init__(self) -> None:
        self.component_calls = 0

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        del cell, pairs
        pos = as_mx_array(positions)
        zero = mx.array(0.0, dtype=pos.dtype)
        return zero, mx.zeros_like(pos)

    def component_energies(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> dict[str, mx.array]:
        del cell, pairs
        self.component_calls += 1
        pos = as_mx_array(positions)
        return {"zero_part": mx.array(0.0, dtype=pos.dtype)}

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell | None = None,
        pairs: object | None = None,
        masses: mx.array | None = None,
        molecule_ids: object | None = None,
    ) -> mx.array:
        del cell, pairs, masses, molecule_ids
        pos = as_mx_array(positions)
        return mx.zeros((3, 3), dtype=pos.dtype)


class _CountingComponentLJTerm:
    """LJ wrapper that exposes component_energies so tests can count per-term work."""

    name = "counting_lj"
    supports_virial = True
    analytic_virial_supported = False
    supports_compile = False

    def __init__(self, cutoff: float = 2.5) -> None:
        self._inner = LennardJonesPotential(cutoff=cutoff)
        self.component_calls = 0
        self.energy_forces_calls = 0

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        self.energy_forces_calls += 1
        return self._inner.energy_forces(positions, cell=cell, pairs=pairs)

    def component_energies(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> dict[str, mx.array]:
        self.component_calls += 1
        energy, _ = self._inner.energy_forces(positions, cell=cell, pairs=pairs)
        return {"lj_core": energy}

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell | None = None,
        pairs: object | None = None,
        masses: mx.array | None = None,
        molecule_ids: object | None = None,
    ) -> mx.array:
        return self._inner.analytic_virial_tensor(
            positions,
            cell=cell,
            pairs=pairs,
            masses=masses,
            molecule_ids=molecule_ids,
        )


def _pair_system() -> tuple[np.ndarray, np.ndarray, np.ndarray, Cell]:
    positions = np.asarray(
        [[1.0, 1.0, 1.0], [2.25, 1.0, 1.0], [1.0, 2.3, 1.0], [2.25, 2.3, 1.0]],
        dtype=np.float32,
    )
    velocities = np.asarray(
        [[0.05, -0.02, 0.01], [-0.05, 0.02, -0.01], [0.01, 0.03, -0.02], [-0.01, -0.03, 0.02]],
        dtype=np.float32,
    )
    masses = np.ones((4,), dtype=np.float32)
    cell = Cell.cubic(7.0)
    return positions, velocities, masses, cell


def _save_and_load_npz_in_memory(result, *, cell: Cell | None = None):
    buf = io.BytesIO()
    save_npz_trajectory(buf, result, cell=cell)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as raw:
        files = set(raw.files)
    buf.seek(0)
    record = load_npz_trajectory(buf)
    return files, record


@pytest.mark.parametrize("mode", ["nve", "nvt", "nvt_batched", "npt_mc", "npt_crescale"])
def test_unmeasured_pressure_is_none_on_events_and_omitted_in_npz(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    positions, velocities, masses, cell = _pair_system()
    lj = LennardJonesPotential(cutoff=2.5)
    pressure_helper_calls = 0
    orig_pressure_helper = md._pressure_diagnostics_from_virial

    def _spy_pressure_helper(*args, **kwargs):
        nonlocal pressure_helper_calls
        pressure_helper_calls += 1
        return orig_pressure_helper(*args, **kwargs)

    monkeypatch.setattr(md, "_pressure_diagnostics_from_virial", _spy_pressure_helper)

    raw_events: list[ReporterEvent] = []
    trace = RuntimeTraceReporter()
    csv_buf = io.StringIO()
    jsonl_buf = io.StringIO()
    csv_log = ScalarLogReporter(csv_buf, file_format="csv", flush_interval=1)
    jsonl_log = ScalarLogReporter(jsonl_buf, file_format="jsonl", flush_interval=1)
    reporters = (raw_events.append, trace, csv_log, jsonl_log)

    cfg = SimulationConfig(
        dt=0.001,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
        pressure_diagnostics=False,
        block_size=2 if mode == "nvt_batched" else 1,
    )
    thermostat = LangevinThermostat(temperature=0.5, friction=1.0, seed=17)

    if mode == "nve":
        result = simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            config=cfg,
            reporters=reporters,
        )
    elif mode == "nvt":
        result = simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            config=cfg,
            thermostat=thermostat,
            reporters=reporters,
        )
    elif mode == "nvt_batched":
        mgr = NeighborListManager(cell, cutoff=2.5, skin=0.6, backend="mlx_cell_pairs")
        result = simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            neighbor_manager=mgr,
            config=cfg,
            thermostat=thermostat,
            reporters=reporters,
        )
    elif mode == "npt_mc":
        result = simulate_npt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            config=cfg,
            thermostat=thermostat,
            barostat=MonteCarloBarostat(pressure=0.0, temperature=0.5, interval=2, seed=23),
            reporters=reporters,
        )
    else:
        result = simulate_npt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=_ZeroVirialTerm(),
            config=cfg,
            thermostat=thermostat,
            barostat=CRescaleBarostat(
                pressure=0.0,
                temperature=0.5,
                interval=2,
                tau_p=0.5,
                compressibility=1.0,
                seed=29,
            ),
            reporters=reporters,
        )

    assert pressure_helper_calls == 0
    assert result.virial_measured is False
    assert result.pressure_measured is False

    diag_events = [ev for ev in raw_events if ev.event_type == "diagnostic"]
    assert [ev.step for ev in diag_events] == [0, 2, 4]
    for ev in diag_events:
        assert ev.virial_tensor is None
        assert ev.pressure_tensor is None
        assert ev.pressure is None

    trace_diags = [row for row in trace.events if row["event_type"] == "diagnostic"]
    assert len(trace_diags) == 3
    assert all(row["pressure"] is None for row in trace_diags)

    csv_rows = list(csv.DictReader(io.StringIO(csv_buf.getvalue())))
    assert len(csv_rows) == 3
    assert all(row["pressure"] == "" for row in csv_rows)

    jsonl_rows = [json.loads(line) for line in jsonl_buf.getvalue().splitlines()]
    assert len(jsonl_rows) == 3
    assert all(row["pressure"] is None for row in jsonl_rows)

    # Low-level shape consumers still see finite zero shapes via O(1) broadcast views.
    assert result.virial_tensor.shape == (3, 3, 3)
    assert result.pressure_tensor.shape == (3, 3, 3)
    assert result.pressure.shape == (3,)
    np.testing.assert_array_equal(np.asarray(result.pressure), np.zeros((3,), dtype=np.float32))

    # NPZ archive omits unmeasured virial/pressure keys while record keeps shapes + flags.
    files, loaded = _save_and_load_npz_in_memory(result, cell=cell)
    assert "virial_tensor" not in files
    assert "pressure_tensor" not in files
    assert "pressure" not in files
    assert loaded.virial_measured is False
    assert loaded.pressure_measured is False
    assert loaded.virial_tensor is not None and loaded.virial_tensor.shape == (3, 3, 3)
    assert loaded.pressure_tensor is not None and loaded.pressure_tensor.shape == (3, 3, 3)
    assert loaded.pressure is not None and loaded.pressure.shape == (3,)

    in_mem_record = trajectory_record_from_result(result, cell=cell)
    assert in_mem_record.virial_measured is False
    assert in_mem_record.pressure_measured is False
    assert in_mem_record.pressure is not None and in_mem_record.pressure.shape == (3,)


@pytest.mark.parametrize("mode", ["nve", "nvt", "npt"])
def test_true_zero_pressure_remains_a_valid_measured_value(mode: str) -> None:
    positions = np.asarray([[1.0, 1.0, 1.0], [3.5, 1.0, 1.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    masses = np.ones((2,), dtype=np.float32)
    cell = Cell.cubic(8.0)
    term = _ZeroVirialTerm()

    raw_events: list[ReporterEvent] = []
    trace = RuntimeTraceReporter()
    csv_buf = io.StringIO()
    jsonl_buf = io.StringIO()
    csv_log = ScalarLogReporter(csv_buf, file_format="csv", flush_interval=1)
    jsonl_log = ScalarLogReporter(jsonl_buf, file_format="jsonl", flush_interval=1)
    reporters = (raw_events.append, trace, csv_log, jsonl_log)

    cfg = SimulationConfig(
        dt=0.001,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
        pressure_diagnostics=True,
        pressure_virial_mode="analytic",
    )
    thermostat = LangevinThermostat(temperature=0.0, friction=0.0, seed=5)
    if mode == "nve":
        result = simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=term,
            config=cfg,
            reporters=reporters,
        )
    elif mode == "nvt":
        result = simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=term,
            config=cfg,
            thermostat=thermostat,
            reporters=reporters,
        )
    else:
        result = simulate_npt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=term,
            config=cfg,
            thermostat=thermostat,
            barostat=MonteCarloBarostat(pressure=0.0, temperature=1.0, interval=2, seed=7),
            reporters=reporters,
        )

    assert result.virial_measured is True
    assert result.pressure_measured is True

    diag_events = [ev for ev in raw_events if ev.event_type == "diagnostic"]
    assert [ev.step for ev in diag_events] == [0, 2, 4]
    for ev in diag_events:
        assert ev.virial_tensor is not None
        assert ev.pressure_tensor is not None
        assert ev.pressure is not None
        assert float(np.asarray(ev.pressure)) == 0.0
        np.testing.assert_array_equal(
            np.asarray(ev.pressure_tensor),
            np.zeros((3, 3), dtype=np.float32),
        )

    trace_diags = [row for row in trace.events if row["event_type"] == "diagnostic"]
    assert [row["pressure"] for row in trace_diags] == [0.0, 0.0, 0.0]

    csv_rows = list(csv.DictReader(io.StringIO(csv_buf.getvalue())))
    assert [float(row["pressure"]) for row in csv_rows] == [0.0, 0.0, 0.0]

    jsonl_rows = [json.loads(line) for line in jsonl_buf.getvalue().splitlines()]
    assert [row["pressure"] for row in jsonl_rows] == [0.0, 0.0, 0.0]

    files, loaded = _save_and_load_npz_in_memory(result, cell=cell)
    assert {"virial_tensor", "pressure_tensor", "pressure"} <= files
    assert loaded.virial_measured is True
    assert loaded.pressure_measured is True
    np.testing.assert_array_equal(loaded.pressure, np.zeros((3,), dtype=np.float32))


def test_nonperiodic_pressure_diagnostics_measures_virial_but_not_pressure() -> None:
    positions, velocities, masses, _ = _pair_system()
    lj = LennardJonesPotential(cutoff=2.5)
    raw_events: list[ReporterEvent] = []
    cfg = SimulationConfig(
        dt=0.001,
        steps=2,
        sample_interval=2,
        diagnostic_interval=2,
        pressure_diagnostics=True,
    )
    result = simulate_nve(
        positions,
        velocities,
        masses=masses,
        cell=None,
        force_terms=lj,
        config=cfg,
        reporters=raw_events.append,
    )

    assert result.virial_measured is True
    assert result.pressure_measured is False
    diag_events = [ev for ev in raw_events if ev.event_type == "diagnostic"]
    assert len(diag_events) == 2
    for ev in diag_events:
        assert ev.virial_tensor is not None
        assert ev.pressure_tensor is None
        assert ev.pressure is None

    files, loaded = _save_and_load_npz_in_memory(result, cell=None)
    assert "virial_tensor" in files
    assert "pressure_tensor" not in files
    assert "pressure" not in files
    assert loaded.virial_measured is True
    assert loaded.pressure_measured is False


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt", "steered_nvt"])
def test_retain_diagnostics_false_bounds_history_and_matches_full_trajectory_bit_exact(
    ensemble: str,
) -> None:
    positions, velocities, masses, cell = _pair_system()
    lj = LennardJonesPotential(cutoff=2.5)
    thermostat = LangevinThermostat(temperature=0.6, friction=1.0, seed=31)
    barostat = MonteCarloBarostat(pressure=0.1, temperature=0.6, interval=3, seed=37)
    full_cfg = SimulationConfig(
        dt=0.001,
        steps=8,
        sample_interval=4,
        diagnostic_interval=2,
        pressure_diagnostics=False,
        retain_diagnostics=True,
    )
    sparse_cfg = replace(full_cfg, retain_diagnostics=False)

    full_events: list[ReporterEvent] = []
    sparse_events: list[ReporterEvent] = []

    def _run(cfg: SimulationConfig, sink: list[ReporterEvent]):
        if ensemble == "nve":
            return simulate_nve(
                positions,
                velocities,
                masses=masses,
                cell=cell,
                force_terms=lj,
                config=cfg,
                reporters=sink.append,
            )
        if ensemble == "nvt":
            return simulate_nvt(
                positions,
                velocities,
                masses=masses,
                cell=cell,
                force_terms=lj,
                config=cfg,
                thermostat=thermostat,
                reporters=sink.append,
            )
        if ensemble == "npt":
            return simulate_npt(
                positions,
                velocities,
                masses=masses,
                cell=cell,
                force_terms=lj,
                config=cfg,
                thermostat=thermostat,
                barostat=barostat,
                reporters=sink.append,
            )
        return _simulate_steered_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            ligand_indices=[0],
            direction=[1.0, 0.0, 0.0],
            target_start=1.0,
            target_velocity=0.1,
            k=2.0,
            config=cfg,
            thermostat=thermostat,
            reporters=sink.append,
        )

    full = _run(full_cfg, full_events)
    sparse = _run(sparse_cfg, sparse_events)

    assert np.asarray(full.diagnostic_steps).tolist() == [0, 2, 4, 6, 8]
    assert np.asarray(sparse.diagnostic_steps).tolist() == [8]
    assert np.asarray(sparse.diagnostic_time).shape == (1,)
    assert sparse.potential_energy_by_term == {}
    assert full.potential_energy_by_term

    # Reporter stream covers the exact same full diagnostic axis.
    full_diag_steps = [ev.step for ev in full_events if ev.event_type == "diagnostic"]
    sparse_diag_steps = [ev.step for ev in sparse_events if ev.event_type == "diagnostic"]
    assert full_diag_steps == sparse_diag_steps == [0, 2, 4, 6, 8]

    # Integration state is bit-for-bit identical.
    np.testing.assert_array_equal(
        np.asarray(sparse.final_state.positions),
        np.asarray(full.final_state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(sparse.final_state.velocities),
        np.asarray(full.final_state.velocities),
    )
    np.testing.assert_array_equal(
        np.asarray(sparse.final_state.forces),
        np.asarray(full.final_state.forces),
    )
    np.testing.assert_array_equal(
        np.asarray(sparse.potential_energy[-1]),
        np.asarray(full.potential_energy[-1]),
    )


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt", "steered_nvt"])
def test_term_component_energies_are_computed_only_on_demand(ensemble: str) -> None:
    positions, velocities, masses, cell = _pair_system()
    thermostat = LangevinThermostat(temperature=0.5, friction=1.0, seed=41)
    barostat = MonteCarloBarostat(pressure=0.0, temperature=0.5, interval=2, seed=43)
    sparse_cfg = SimulationConfig(
        dt=0.001,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
        pressure_diagnostics=False,
        retain_diagnostics=False,
    )

    def _run_with(term: _CountingComponentLJTerm, reporters, cfg: SimulationConfig):
        if ensemble == "nve":
            return simulate_nve(
                positions,
                velocities,
                masses=masses,
                cell=cell,
                force_terms=term,
                config=cfg,
                reporters=reporters,
            )
        if ensemble == "nvt":
            return simulate_nvt(
                positions,
                velocities,
                masses=masses,
                cell=cell,
                force_terms=term,
                config=cfg,
                thermostat=thermostat,
                reporters=reporters,
            )
        if ensemble == "npt":
            return simulate_npt(
                positions,
                velocities,
                masses=masses,
                cell=cell,
                force_terms=term,
                config=cfg,
                thermostat=thermostat,
                barostat=barostat,
                reporters=reporters,
            )
        return _simulate_steered_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=term,
            ligand_indices=[0],
            direction=[1.0, 0.0, 0.0],
            target_start=1.0,
            target_velocity=0.05,
            k=1.0,
            config=cfg,
            thermostat=thermostat,
            reporters=reporters,
        )

    # 1. No reporters + retain_diagnostics=False: zero component_energies calls.
    term_silent = _CountingComponentLJTerm()
    res_silent = _run_with(term_silent, None, sparse_cfg)
    assert term_silent.component_calls == 0
    assert res_silent.potential_energy_by_term == {}

    # 2. Reporters that do not consume energy_by_term (RuntimeTrace, CSV, DCD, custom opt-out).
    class _NoTermsReporter:
        _needs_energy_by_term = False

        def __init__(self) -> None:
            self.seen: list[dict[str, mx.array]] = []

        def __call__(self, event: ReporterEvent) -> None:
            if event.event_type == "diagnostic":
                self.seen.append(dict(event.energy_by_term))

    term_csv = _CountingComponentLJTerm()
    csv_buf = io.StringIO()
    dcd_buf = io.BytesIO()
    no_terms = _NoTermsReporter()
    reporters_no_terms = (
        RuntimeTraceReporter(),
        ScalarLogReporter(csv_buf, file_format="csv", flush_interval=1),
        StreamingDCDReporter(dcd_buf, cell=cell),
        no_terms,
    )
    res_csv = _run_with(term_csv, reporters_no_terms, sparse_cfg)
    assert term_csv.component_calls == 0
    assert res_csv.potential_energy_by_term == {}
    assert len(no_terms.seen) == 3
    assert all(payload == {} for payload in no_terms.seen)

    # 3. JSONL reporter with retain_diagnostics=False: computes components for stream,
    #    still keeps result.potential_energy_by_term empty.
    term_jsonl = _CountingComponentLJTerm()
    jsonl_buf = io.StringIO()
    jsonl_log = ScalarLogReporter(jsonl_buf, file_format="jsonl", flush_interval=1)
    res_jsonl = _run_with(term_jsonl, jsonl_log, sparse_cfg)
    assert term_jsonl.component_calls >= 3
    assert res_jsonl.potential_energy_by_term == {}
    jsonl_rows = [json.loads(line) for line in jsonl_buf.getvalue().splitlines()]
    assert [row["step"] for row in jsonl_rows] == [0, 2, 4]
    assert all("counting_lj.lj_core" in row["energy_by_term"] for row in jsonl_rows)

    # 4. retain_diagnostics=True keeps full per-term history.
    term_full = _CountingComponentLJTerm()
    res_full = _run_with(term_full, None, replace(sparse_cfg, retain_diagnostics=True))
    assert term_full.component_calls >= 3
    assert "counting_lj.lj_core" in res_full.potential_energy_by_term
    assert res_full.potential_energy_by_term["counting_lj.lj_core"].shape == (3,)

    # Trajectory remains bit-exact across silent, CSV, JSONL, and full runs.
    for other in (res_csv, res_jsonl, res_full):
        np.testing.assert_array_equal(
            np.asarray(res_silent.final_state.positions),
            np.asarray(other.final_state.positions),
        )


def test_npt_boundary_skips_per_term_evaluator_when_reporters_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NPT event routing propagates _needs_energy_by_term=False to inner NVT and boundaries."""

    positions, velocities, masses, cell = _pair_system()
    term = _CountingComponentLJTerm()
    thermostat = LangevinThermostat(temperature=0.5, friction=1.0, seed=47)
    barostat = MonteCarloBarostat(pressure=0.0, temperature=0.5, interval=2, seed=51)

    by_term_include_flags: list[bool] = []
    orig_by_term = md._energy_forces_by_term

    def _spy_by_term(*args, **kwargs):
        by_term_include_flags.append(bool(kwargs.get("include_components", True)))
        return orig_by_term(*args, **kwargs)

    monkeypatch.setattr(md, "_energy_forces_by_term", _spy_by_term)

    trace = RuntimeTraceReporter()
    csv_buf = io.StringIO()
    csv_log = ScalarLogReporter(csv_buf, file_format="csv", flush_interval=1)
    result = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=term,
        config=SimulationConfig(
            dt=0.001,
            steps=6,
            sample_interval=2,
            diagnostic_interval=2,
            pressure_diagnostics=False,
            retain_diagnostics=False,
        ),
        thermostat=thermostat,
        barostat=barostat,
        reporters=(trace, csv_log),
    )

    assert result.barostat_attempts == 3
    assert result.potential_energy_by_term == {}
    assert term.component_calls == 0
    assert all(flag is False for flag in by_term_include_flags)
    # Only initial step 0 enters _energy_forces_by_term (with include_components=False).
    # The 3 deferred barostat boundaries use energy-only evaluation without _energy_forces_by_term.
    assert len(by_term_include_flags) == 1


def test_npt_pressure_true_zero_with_retain_diagnostics_false_honors_reporter_term_demand() -> None:
    """Analytic true-zero pressure at NPT boundaries stays valid while terms stay on demand."""

    positions = np.asarray([[1.0, 1.0, 1.0], [3.5, 1.0, 1.0]], dtype=np.float32)
    velocities = np.zeros_like(positions)
    masses = np.ones((2,), dtype=np.float32)
    cell = Cell.cubic(8.0)
    cfg = SimulationConfig(
        dt=0.001,
        steps=4,
        sample_interval=2,
        diagnostic_interval=2,
        pressure_diagnostics=True,
        pressure_virial_mode="analytic",
        retain_diagnostics=False,
    )
    thermostat = LangevinThermostat(temperature=0.0, friction=0.0, seed=5)
    barostat = MonteCarloBarostat(pressure=0.0, temperature=1.0, interval=2, seed=7)

    term_csv = _ZeroVirialTerm()
    trace = RuntimeTraceReporter()
    res_csv = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=term_csv,
        config=cfg,
        thermostat=thermostat,
        barostat=barostat,
        reporters=trace,
    )
    assert term_csv.component_calls == 0
    assert res_csv.potential_energy_by_term == {}
    assert res_csv.virial_measured is True
    assert res_csv.pressure_measured is True
    assert [row["pressure"] for row in trace.events if row["event_type"] == "diagnostic"] == [
        0.0,
        0.0,
        0.0,
    ]

    term_jsonl = _ZeroVirialTerm()
    jsonl_buf = io.StringIO()
    jsonl_log = ScalarLogReporter(jsonl_buf, file_format="jsonl", flush_interval=1)
    res_jsonl = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=term_jsonl,
        config=cfg,
        thermostat=thermostat,
        barostat=barostat,
        reporters=jsonl_log,
    )
    assert term_jsonl.component_calls >= 3
    assert res_jsonl.potential_energy_by_term == {}
    jsonl_rows = [json.loads(line) for line in jsonl_buf.getvalue().splitlines()]
    assert [row["step"] for row in jsonl_rows] == [0, 2, 4]
    assert [row["pressure"] for row in jsonl_rows] == [0.0, 0.0, 0.0]
    assert all("zero_virial.zero_part" in row["energy_by_term"] for row in jsonl_rows)


@pytest.mark.parametrize("pressure_diagnostics", [False, True])
def test_npt_boundary_and_diagnostic_axis_parity_across_split_segments(
    pressure_diagnostics: bool,
) -> None:
    """Misaligned diagnostic_interval vs barostat.interval and 7+6 split stay exact."""

    positions, velocities, masses, cell = _pair_system()
    lj = LennardJonesPotential(cutoff=2.5)
    thermostat = LangevinThermostat(temperature=0.7, friction=1.0, seed=53)
    barostat = MonteCarloBarostat(pressure=0.05, temperature=0.7, interval=4, seed=59)

    base_cfg = SimulationConfig(
        dt=0.001,
        steps=13,
        sample_interval=5,
        diagnostic_interval=3,
        pressure_diagnostics=pressure_diagnostics,
        retain_diagnostics=True,
    )
    whole_events: list[ReporterEvent] = []
    whole = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=lj,
        config=base_cfg,
        thermostat=thermostat,
        barostat=barostat,
        reporters=whole_events.append,
    )

    # Split 7 + 6 through _simulate_npt + _NPTHotSegmentCarry with misaligned boundaries.
    carry = _NPTHotSegmentCarry()
    split_events: list[ReporterEvent] = []
    seg1 = _simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=lj,
        config=replace(base_cfg, steps=7, initial_step=0, initial_time=0.0),
        thermostat=thermostat,
        barostat=barostat,
        reporters=split_events.append,
        record_initial_frame=True,
        record_final_frame_always=False,
        segment_carry=carry,
    )
    seg2 = _simulate_npt(
        seg1.final_state.positions,
        seg1.final_state.velocities,
        masses=seg1.final_state.masses,
        cell=seg1.final_cell,
        force_terms=seg1.final_force_terms,
        config=replace(
            base_cfg,
            steps=6,
            initial_step=seg1.final_state.step,
            initial_time=seg1.final_state.time,
        ),
        thermostat=thermostat,
        barostat=barostat,
        reporters=split_events.append,
        record_initial_frame=False,
        record_final_frame_always=True,
        resumed_boundary=True,
        segment_carry=carry,
    )

    assert seg1.barostat_attempts + (seg2.barostat_attempts - seg1.barostat_attempts) == (
        whole.barostat_attempts
    )
    assert seg2.barostat_attempts == whole.barostat_attempts == 3
    assert seg2.barostat_accepted == whole.barostat_accepted
    assert whole.virial_measured is pressure_diagnostics
    assert whole.pressure_measured is pressure_diagnostics
    assert seg2.virial_measured is pressure_diagnostics
    assert seg2.pressure_measured is pressure_diagnostics

    np.testing.assert_array_equal(
        np.asarray(seg2.final_state.positions),
        np.asarray(whole.final_state.positions),
    )
    np.testing.assert_array_equal(
        np.asarray(seg2.final_cell.matrix),
        np.asarray(whole.final_cell.matrix),
    )

    whole_diag_events = [ev for ev in whole_events if ev.event_type == "diagnostic"]
    split_diag_events = [ev for ev in split_events if ev.event_type == "diagnostic"]
    assert [ev.step for ev in whole_diag_events] == [0, 3, 6, 9, 12, 13]
    assert [ev.step for ev in split_diag_events] == [0, 3, 6, 9, 12, 13]
    for ev_w, ev_s in zip(whole_diag_events, split_diag_events, strict=True):
        if pressure_diagnostics:
            assert ev_w.pressure is not None and ev_s.pressure is not None
            np.testing.assert_allclose(
                np.asarray(ev_s.pressure),
                np.asarray(ev_w.pressure),
                rtol=0.0,
                atol=1e-6,
            )
        else:
            assert ev_w.pressure is None and ev_s.pressure is None
            assert ev_w.virial_tensor is None and ev_s.virial_tensor is None
            assert ev_w.pressure_tensor is None and ev_s.pressure_tensor is None


def test_unmeasured_pressure_allocations_do_not_grow_with_step_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broadcast zero views use O(1) memory, avoid stacking, and leave no global MLX state."""

    positions, velocities, masses, cell = _pair_system()
    lj = LennardJonesPotential(cutoff=2.5)
    thermostat = LangevinThermostat(temperature=0.5, friction=1.0, seed=61)

    stacked_shapes: list[tuple[int, ...]] = []
    concat_shapes: list[tuple[int, ...]] = []
    orig_stack = mx.stack
    orig_concat = mx.concatenate

    def _spy_stack(arrays, *args, **kwargs):
        out = orig_stack(arrays, *args, **kwargs)
        stacked_shapes.append(tuple(out.shape))
        return out

    def _spy_concat(arrays, *args, **kwargs):
        out = orig_concat(arrays, *args, **kwargs)
        concat_shapes.append(tuple(out.shape))
        return out

    monkeypatch.setattr(mx, "stack", _spy_stack)
    monkeypatch.setattr(mx, "concatenate", _spy_concat)

    for steps in (10, 200):
        stacked_shapes.clear()
        concat_shapes.clear()
        res_nve = simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            config=SimulationConfig(
                dt=0.001,
                steps=steps,
                sample_interval=steps,
                diagnostic_interval=1,
                evaluation_interval=50,
                pressure_diagnostics=False,
                retain_sampled_frames=False,
                retain_diagnostics=True,
            ),
        )
        assert res_nve.virial_tensor.shape == (steps + 1, 3, 3)
        assert res_nve.pressure_tensor.shape == (steps + 1, 3, 3)
        assert res_nve.pressure.shape == (steps + 1,)
        assert not any(shape[-2:] == (3, 3) for shape in stacked_shapes)
        assert not any(shape[-2:] == (3, 3) for shape in concat_shapes)

    # NPT across many barostat segments never concatenates (k, 3, 3) virial/pressure chunks.
    stacked_shapes.clear()
    concat_shapes.clear()
    res_npt = simulate_npt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=lj,
        config=SimulationConfig(
            dt=0.001,
            steps=40,
            sample_interval=40,
            diagnostic_interval=2,
            pressure_diagnostics=False,
            retain_sampled_frames=False,
            retain_diagnostics=True,
        ),
        thermostat=thermostat,
        barostat=MonteCarloBarostat(pressure=0.0, temperature=0.5, interval=4, seed=67),
    )
    assert res_npt.virial_tensor.shape == (21, 3, 3)
    assert res_npt.pressure.shape == (21,)
    assert not any(shape[-2:] == (3, 3) for shape in stacked_shapes)
    assert not any(shape[-2:] == (3, 3) for shape in concat_shapes)

    # Restore mx.stack/mx.concatenate and measure exact active memory of broadcast views.
    monkeypatch.undo()
    del res_nve, res_npt
    gc.collect()
    baseline_bytes = mx.get_active_memory()

    view_bytes_by_steps: dict[int, int] = {}
    for steps in (10, 400):
        res = simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            config=SimulationConfig(
                dt=0.001,
                steps=steps,
                sample_interval=steps,
                diagnostic_interval=1,
                evaluation_interval=50,
                pressure_diagnostics=False,
                retain_sampled_frames=False,
                retain_diagnostics=True,
            ),
            thermostat=thermostat,
        )
        views = (res.virial_tensor, res.pressure_tensor, res.pressure)
        del res
        gc.collect()
        mx.eval(*views)
        view_bytes_by_steps[steps] = mx.get_active_memory() - baseline_bytes
        del views
        gc.collect()

    assert view_bytes_by_steps[10] == view_bytes_by_steps[400] <= 16
    assert mx.get_active_memory() == baseline_bytes
    assert not any(isinstance(value, mx.array) for value in vars(md_thermo).values())
    assert not any(
        isinstance(value, dict) and any(isinstance(v, mx.array) for v in value.values())
        for value in vars(md_thermo).values()
    )


def test_retain_diagnostics_false_nve_nvt_npt_stay_o1_across_step_counts() -> None:
    positions, velocities, masses, cell = _pair_system()
    lj = LennardJonesPotential(cutoff=2.5)
    thermostat = LangevinThermostat(temperature=0.5, friction=1.0, seed=71)

    for steps in (10, 120):
        cfg = SimulationConfig(
            dt=0.001,
            steps=steps,
            sample_interval=steps,
            diagnostic_interval=1,
            evaluation_interval=40,
            pressure_diagnostics=False,
            retain_sampled_frames=False,
            retain_diagnostics=False,
        )
        res_nve = simulate_nve(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            config=cfg,
        )
        res_nvt = simulate_nvt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            config=cfg,
            thermostat=thermostat,
        )
        res_npt = simulate_npt(
            positions,
            velocities,
            masses=masses,
            cell=cell,
            force_terms=lj,
            config=cfg,
            thermostat=thermostat,
            barostat=MonteCarloBarostat(pressure=0.0, temperature=0.5, interval=20, seed=73),
        )
        for res in (res_nve, res_nvt, res_npt):
            assert np.asarray(res.diagnostic_steps).tolist() == [steps]
            assert res.potential_energy.shape == (1,)
            assert res.virial_tensor.shape == (1, 3, 3)
            assert res.pressure.shape == (1,)
            assert res.potential_energy_by_term == {}
