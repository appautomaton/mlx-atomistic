"""CPU-only tests for bounded streaming mode in scripts/run_dhfr_npt_physical.py."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_atomistic.prep.runner import _pressure_atm_to_internal, run_mlx
from mlx_atomistic.units import MDUnitSystem
from scripts import run_dhfr_npt_physical as physical


class _FakeQuantity:
    def __init__(self, value, scale=1.0):
        self._value = value
        self._scale = scale

    def __mul__(self, _other):
        return self

    def __rmul__(self, _other):
        return self

    def __truediv__(self, _other):
        return self

    def value_in_unit(self, _unit):
        return self._value


class _FakeUnit:
    picoseconds = 1.0
    picosecond = 1.0
    kelvin = 1.0
    bar = 1.0
    angstrom = 1.0
    kilojoule_per_mole = 1.0


class _FakeOpenMM:
    """Lightweight deterministic OpenMM stand-in for CPU-only streaming tests."""

    def __init__(
        self,
        *,
        version: str,
        atom_count: int,
        interval: int,
        dof: int,
        pressure_bar: float,
        get_state_calls: list[tuple[bool, bool, bool]] | None = None,
        checkpoint_loads: list[tuple[int, bytes]] | None = None,
    ):
        self._version = version
        self._atom_count = atom_count
        self._interval = interval
        self._dof = dof
        self._pressure_bar = pressure_bar
        self.get_state_calls = [] if get_state_calls is None else get_state_calls
        self.checkpoint_loads = [] if checkpoint_loads is None else checkpoint_loads
        self.max_velocity_requests_per_chunk = 0
        self.version = SimpleNamespace(version=version)
        self.Platform = SimpleNamespace(getPlatformByName=lambda _name: _FakePlatform())
        self._state = {
            "step": 0,
            "box": np.diag([10.0, 10.0, 10.0]),
            "positions": np.zeros((atom_count, 3), dtype=np.float64),
            "velocities": np.zeros((atom_count, 3), dtype=np.float64),
        }
        if atom_count >= 2:
            self._state["positions"][1, 0] = 1.0
        self._active_barostat = None

    def Vec3(self, x, y, z):
        return _FakeQuantity((x, y, z))

    def MonteCarloAnisotropicBarostat(self, _p, _t, _ax, _ay, _az, interval):
        baro = _FakeBarostat(self, interval)
        self._active_barostat = baro
        return baro

    def LangevinMiddleIntegrator(self, _t, _f, _dt):
        return _FakeIntegrator(self)

    def Context(self, _system, _integrator, _platform, _props):
        return _FakeContext(self)


class _FakePlatform:
    def __init__(self, properties=None):
        self._properties = (
            {"Threads": "4", "DeterministicForces": "false"}
            if properties is None
            else dict(properties)
        )

    def getPropertyNames(self):
        return list(self._properties)

    def getPropertyValue(self, _context, name):
        if name not in self._properties:
            raise ValueError(f"unknown property: {name}")
        return self._properties[name]


class _FakeBarostat:
    def __init__(self, owner: _FakeOpenMM, interval: int):
        self._owner = owner
        self._interval = interval
        self.seed = None

    def setRandomNumberSeed(self, seed):
        self.seed = seed

    def computeCurrentPressure(self, _context):
        step = self._owner._state["step"]
        base = self._owner._pressure_bar + 0.25 * np.sin(step / 25.0)
        return _FakeQuantity(np.array([base - 0.5, base, base + 0.5], dtype=np.float64))


class _FakeIntegrator:
    def __init__(self, owner: _FakeOpenMM):
        self._owner = owner
        self.seed = None

    def setRandomNumberSeed(self, seed):
        self.seed = seed

    def getConstraintTolerance(self):
        return 1e-6

    def step(self, n):
        state = self._owner._state
        state["step"] += int(n)
        step = state["step"]
        # Deterministic box motion every barostat step so cell motion checks pass.
        scale = 1.0 + 0.002 * (step // self._owner._interval)
        state["box"] = np.diag([10.0 * scale, 10.0 * (1.0 + 0.001 * (step // 25)), 10.0])
        pos = np.zeros((self._owner._atom_count, 3), dtype=np.float64)
        pos[1, 0] = 1.0 + 1e-8 * (step // 25)
        pos[2, 2] = 0.01 * (step // 25)
        vel = np.full((self._owner._atom_count, 3), 0.1 * ((step // 25) % 5 + 1), dtype=np.float64)
        state["positions"] = pos
        state["velocities"] = vel


class _FakeState:
    def __init__(self, state_dict, dof, *, has_positions, has_velocities):
        self._step = int(state_dict["step"])
        self._box = state_dict["box"].copy()
        self._positions = state_dict["positions"].copy() if has_positions else None
        self._velocities = state_dict["velocities"].copy() if has_velocities else None
        self._dof = dof

    def getStepCount(self):
        return self._step

    def getPeriodicBoxVectors(self, asNumpy=True):
        assert asNumpy
        return _FakeQuantity(self._box.copy())

    def getPositions(self, asNumpy=True):
        assert asNumpy
        if self._positions is None:
            raise AssertionError("positions not requested")
        return _FakeQuantity(self._positions.copy())

    def getVelocities(self, asNumpy=True):
        assert asNumpy
        if self._velocities is None:
            raise AssertionError("velocities not requested")
        return _FakeQuantity(self._velocities.copy())

    def getKineticEnergy(self):
        temp = 300.0 + 0.5 * (self._step // 25)
        ke = 0.5 * self._dof * temp * physical.BOLTZMANN_CONSTANT_KJ_MOL_K
        return _FakeQuantity(float(ke))

    def getPotentialEnergy(self):
        pe = -100.0 - 0.1 * (self._step // 25)
        return _FakeQuantity(float(pe))


class _FakeContext:
    def __init__(self, owner: _FakeOpenMM):
        self._owner = owner

    def getPlatform(self):
        return SimpleNamespace(getName=lambda: "CPU")

    def setPeriodicBoxVectors(self, *_vecs):
        self._owner._state["box"] = np.diag([10.0, 10.0, 10.0])

    def setPositions(self, _pos):
        pass

    def applyConstraints(self, _tol):
        pass

    def setVelocitiesToTemperature(self, _temp, _seed):
        pass

    def applyVelocityConstraints(self, _tol):
        pass

    def getState(self, getEnergy=False, getPositions=False, getVelocities=False):
        self._owner.get_state_calls.append(
            (bool(getEnergy), bool(getPositions), bool(getVelocities))
        )
        return _FakeState(
            self._owner._state,
            self._owner._dof,
            has_positions=getPositions,
            has_velocities=getVelocities,
        )

    def createCheckpoint(self):
        payload = {
            "step": int(self._owner._state["step"]),
            "box": self._owner._state["box"].tolist(),
            "positions": self._owner._state["positions"].tolist(),
            "velocities": self._owner._state["velocities"].tolist(),
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def loadCheckpoint(self, raw_bytes):
        data = json.loads(bytes(raw_bytes).decode("utf-8"))
        self._owner._state["step"] = int(data["step"])
        self._owner._state["box"] = np.asarray(data["box"], dtype=np.float64)
        self._owner._state["positions"] = np.asarray(data["positions"], dtype=np.float64)
        self._owner._state["velocities"] = np.asarray(data["velocities"], dtype=np.float64)
        self._owner.checkpoint_loads.append((int(data["step"]), bytes(raw_bytes)))


class _FakeSystem:
    def __init__(self):
        self.forces = []

    def addForce(self, force):
        self.forces.append(force)


@pytest.fixture
def stream_inputs(monkeypatch, tmp_path):
    contract = physical.v2.load_contract()
    target = contract["target"]
    units = {
        "coordinates": "angstrom",
        "mass": "dalton",
        "energy": "kilojoule_per_mole",
        "charge": "elementary_charge",
        "time": "picosecond",
        "temperature": "kelvin",
    }
    prepared = SimpleNamespace(
        atom_count=3,
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        masses=np.array([10.0, 20.0, 30.0]),
        cell_matrix=np.diag([10.0, 10.0, 10.0]),
        metadata=SimpleNamespace(units=units),
        constraints=np.array([[0, 1]]),
        constraint_distance=np.array([1.0]),
    )
    monkeypatch.setattr(physical.v2, "load_contract", lambda: contract)
    monkeypatch.setattr(physical.v2, "implementation_inventory", lambda: [])
    monkeypatch.setattr(
        physical,
        "validate_prepared_boundary",
        lambda *_: {"manifest_fingerprint": contract["provenance"]["source_manifest_fingerprint"]},
    )
    monkeypatch.setattr(physical, "load_prepared_system", lambda _: prepared)
    digests = {
        target["pdb_asset_id"]: target["pdb_sha256"],
        target["benchmark_asset_id"]: target["vendor_benchmark_sha256"],
    }
    monkeypatch.setattr(physical, "resolve_reference_input", lambda asset_id, **_: asset_id)
    monkeypatch.setattr(physical, "_sha", lambda path: digests.get(path, "a" * 64))
    return contract, prepared, tmp_path


def _install_fake_openmm(monkeypatch, contract, *, atom_count=3, dof=5):
    created: list[_FakeOpenMM] = []

    def load_openmm():
        fake_mm = _FakeOpenMM(
            version=contract["engines"]["openmm_version"],
            atom_count=atom_count,
            interval=contract["workload"]["barostat"]["interval"],
            dof=dof,
            pressure_bar=contract["workload"]["pressure_bar"],
        )
        created.append(fake_mm)
        return SimpleNamespace(openmm=fake_mm, unit=_FakeUnit())

    monkeypatch.setattr(physical.runner._preparation._common, "_load_openmm", load_openmm)
    monkeypatch.setattr(
        physical.runner._preparation,
        "_forcefield_resources",
        lambda _api: [
            {"resource": name, "sha256": digest}
            for name, digest in contract["target"]["forcefield_resources"].items()
        ],
    )
    monkeypatch.setattr(
        physical.runner,
        "_build_openmm_system",
        lambda _contract: (None, _FakeSystem()),
    )
    monkeypatch.setattr(
        physical.runner,
        "_openmm_box",
        lambda _mm, _unit, lengths: tuple(lengths),
    )
    return created


def _make_fake_mlx_chunk_runner(
    *,
    plan,
    max_sampled_frames: list[int],
    out_values: list[object],
    fail_on_chunk: int | None = None,
    omit_pressure_tensor: bool = False,
):
    from mlx_atomistic.core import Cell
    from mlx_atomistic.md import ReporterEvent, SimulationState

    interval = int(plan["protocol"]["barostat"]["interval"])
    dt_ps = float(plan["protocol"]["dt_ps"])
    atom_count = int(plan["atom_count"])
    dof = int(plan["thermal_degrees_of_freedom"])
    target_internal = float(plan["protocol"]["pressure_bar"]) * physical.BAR_KJ_MOL_ANGSTROM3
    calls = {"count": 0}

    def run_chunk(
        *,
        prepared,
        workload,
        steps,
        sample_interval,
        diagnostic_interval,
        checkpoint_out,
        resume_checkpoint,
        reporter,
    ):
        del prepared, workload
        calls["count"] += 1
        assert diagnostic_interval == interval
        out_values.append(None)  # Caller must pass out=None in streaming mode.
        if fail_on_chunk is not None and calls["count"] == fail_on_chunk:
            # Simulate an uncommitted crash leaving a partial checkpoint behind.
            Path(checkpoint_out).write_bytes(b"corrupted-partial")
            raise RuntimeError("simulated mid-chunk crash")
        if resume_checkpoint is None:
            start_step = 0
            attempts = 0
            accepted = 0
        else:
            ckpt = json.loads(Path(resume_checkpoint).read_text())
            start_step = int(ckpt["step"])
            attempts = int(ckpt["attempts"])
            accepted = int(ckpt["accepted"])
        end_step = start_step + steps
        sampled_steps = []
        sampled_pos = []
        sampled_vel = []
        sampled_cells = []
        for step in range(start_step, end_step + 1, interval):
            k = step // interval
            scale = 1.0 + 0.002 * k
            cell = Cell(np.diag([10.0 * scale, 10.0 * (1.0 + 0.001 * k), 10.0]))
            pos = np.zeros((atom_count, 3), dtype=np.float32)
            pos[1, 0] = 1.0
            pos[2, 2] = 0.01 * k
            vel = np.full((atom_count, 3), 0.1 * (k % 5 + 1), dtype=np.float32)
            state = SimulationState(
                positions=pos,
                velocities=vel,
                masses=np.array([10.0, 20.0, 30.0], dtype=np.float32),
                forces=np.zeros_like(pos),
                step=step,
                time=step * dt_ps,
            )
            pressure_bar = float(plan["protocol"]["pressure_bar"]) + 0.25 * np.sin(step / 25.0)
            p_diag_bar = np.array([pressure_bar - 0.5, pressure_bar, pressure_bar + 0.5])
            p_tensor = (
                None
                if omit_pressure_tensor
                else np.diag(p_diag_bar * physical.BAR_KJ_MOL_ANGSTROM3)
            )
            temp = 300.0 + 0.5 * k
            ke = 0.5 * dof * temp * physical.BOLTZMANN_CONSTANT_KJ_MOL_K
            pe = -100.0 - 0.1 * k
            reporter(
                ReporterEvent(
                    ensemble="npt",
                    event_type="diagnostic",
                    step=step,
                    time=step * dt_ps,
                    state=state,
                    potential_energy=pe,
                    kinetic_energy=ke,
                    total_energy=pe + ke,
                    temperature=temp,
                    pressure_tensor=p_tensor,
                    pressure=pressure_bar * physical.BAR_KJ_MOL_ANGSTROM3,
                    constraint_max_error=1e-8 * k,
                    cell=cell,
                )
            )
            if step > start_step:
                attempts += 1
                is_accepted = 1 if (k % 2 == 0) else 0
                accepted += is_accepted
                reporter(
                    ReporterEvent(
                        ensemble="npt",
                        event_type="barostat",
                        step=step,
                        time=step * dt_ps,
                        state=state,
                        barostat={"attempt": attempts, "accepted": is_accepted, "step": step},
                        cell=cell,
                    )
                )
            if step in (start_step, end_step) or step % sample_interval == 0:
                sampled_steps.append(step)
                sampled_pos.append(pos)
                sampled_vel.append(vel)
                sampled_cells.append(np.asarray(cell.matrix, dtype=np.float64))
        max_sampled_frames.append(len(sampled_steps))
        Path(checkpoint_out).write_text(
            json.dumps({"step": end_step, "attempts": attempts, "accepted": accepted})
        )
        return SimpleNamespace(
            sampled_steps=np.asarray(sampled_steps, dtype=np.int64),
            sampled_positions=np.asarray(sampled_pos, dtype=np.float32),
            sampled_velocities=np.asarray(sampled_vel, dtype=np.float32),
            cell_history=np.asarray(sampled_cells, dtype=np.float64),
            barostat_metadata={
                "target_pressure": target_internal,
                "attempts": attempts,
                "accepted": accepted,
                "final_pme_plan_fingerprints": ["abc"],
            },
        )

    return run_chunk


def test_default_dense_mode_rejects_streaming_flags_and_keeps_v1_schema(stream_inputs):
    _, _, tmp_path = stream_inputs
    args = SimpleNamespace(
        stage="mlx",
        prepared=tmp_path,
        steps=200,
        discard_steps=100,
        seed=313,
        platform="CPU",
        threads=4,
        mode="dense",
        chunk_steps=None,
        frame_interval=None,
        resume=False,
    )
    _, _, plan = physical._inputs(args)
    assert plan["schema"] == "mlx-atomistic.dhfr-npt-physical.v1"
    assert "mode" not in plan
    assert "chunk_steps" not in plan
    assert "frame_interval" not in plan

    for extra in (
        {"chunk_steps": 50},
        {"frame_interval": 100},
        {"resume": True},
    ):
        bad = copy.copy(args)
        for k, v in extra.items():
            setattr(bad, k, v)
        with pytest.raises(ValueError, match="require --mode streaming"):
            physical._inputs(bad)

    compare_resume = copy.copy(args)
    compare_resume.stage = "compare"
    compare_resume.mode = "streaming"
    compare_resume.resume = True
    with pytest.raises(ValueError, match="only valid for simulation stage mlx"):
        physical._inputs(compare_resume)

    openmm_resume = copy.copy(args)
    openmm_resume.stage = "openmm"
    openmm_resume.mode = "streaming"
    openmm_resume.resume = True
    with pytest.raises(
        ValueError,
        match=r"ContextImpl\.cpp:458-497.*MonteCarloAnisotropicBarostatImpl",
    ):
        physical._inputs(openmm_resume)


def test_openmm_dense_vs_streaming_parity_including_non_dividing_steps(stream_inputs, monkeypatch):
    contract, prepared, tmp_path = stream_inputs
    _install_fake_openmm(monkeypatch, contract)

    # Dense run (150 steps, 7 samples: 0..150 by 25, discard through 50).
    dense_args = SimpleNamespace(
        stage="openmm",
        prepared=tmp_path,
        steps=150,
        discard_steps=50,
        seed=313,
        platform="CPU",
        threads=4,
        mode="dense",
        chunk_steps=None,
        frame_interval=None,
        resume=False,
    )
    _, _, dense_plan = physical._inputs(dense_args)
    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    physical._run_openmm(prepared, dense_plan, dense_dir, contract)
    dense_analysis, dense_series = physical._analyze(
        dense_dir, dense_plan, prepared, contract, "openmm"
    )

    # Streaming run across 3 chunks of 50 steps, sparse frame_interval=100 (frames at 0, 100, 150).
    stream_args = copy.copy(dense_args)
    stream_args.mode = "streaming"
    stream_args.chunk_steps = 50
    stream_args.frame_interval = 100
    _, _, stream_plan = physical._inputs(stream_args)
    stream_dir = tmp_path / "stream"
    stream_dir.mkdir()
    physical._run_openmm_stream(prepared, stream_plan, stream_dir, contract, resume=False)
    stream_analysis, _, _ = physical._finalize_stream(
        stream_dir, stream_plan, prepared, contract, "openmm"
    )

    assert stream_analysis == dense_analysis
    with np.load(stream_dir / "scalars.npz", allow_pickle=False) as scalars:
        meta = json.loads(np.asarray(scalars["metadata_json"], dtype=np.uint8).tobytes())
        assert meta["schema"] == "mlx-atomistic.dhfr-npt-scalars.v1"
        assert meta["frame_steps"] == [0, 100, 150]
        assert meta["has_pressure_diagonal"] is True
        assert meta["has_barostat_accepted"] is False
        assert scalars["step"].tolist() == [0, 25, 50, 75, 100, 125, 150]
        assert scalars["barostat_attempts"].tolist() == [0, 1, 2, 3, 4, 5, 6]
        assert np.all(scalars["barostat_accepted"] == -1)
        assert scalars["barostat_observed_cell_changes"].tolist() == [0, 1, 2, 3, 4, 5, 6]
        np.testing.assert_allclose(
            scalars["cell_lengths_angstrom"],
            np.linalg.norm(scalars["cell_matrix_angstrom"], axis=-1),
        )
        np.testing.assert_allclose(
            scalars["pressure_diagonal_bar"].mean(axis=1),
            scalars["pressure_bar"],
        )
    with np.load(stream_dir / "post_discard.npz", allow_pickle=False) as pd:
        for key, expected in dense_series.items():
            np.testing.assert_allclose(pd[key], expected)


def test_openmm_streaming_bounds_velocity_queries_and_checkpoints(stream_inputs, monkeypatch):
    contract, prepared, tmp_path = stream_inputs
    created = _install_fake_openmm(monkeypatch, contract)

    args = SimpleNamespace(
        stage="openmm",
        prepared=tmp_path,
        steps=2000,
        discard_steps=1000,
        seed=313,
        platform="CPU",
        threads=4,
        mode="streaming",
        chunk_steps=250,
        frame_interval=500,
        resume=False,
    )
    _, _, plan = physical._inputs(args)
    stream_dir = tmp_path / "openmm_bounded"
    stream_dir.mkdir()
    details = physical._run_openmm_stream(prepared, plan, stream_dir, contract, resume=False)
    physical._finalize_stream(stream_dir, plan, prepared, contract, "openmm")

    fake_mm = created[0]
    assert len(fake_mm.get_state_calls) == 81
    velocity_queries = sum(1 for _e, _p, v in fake_mm.get_state_calls if v)
    assert velocity_queries == 5  # Steps 0, 500, 1000, 1500, 2000 only.
    assert details["sparse_frame_count"] == 5
    assert details["scalar_step_count"] == 81
    assert not (stream_dir / "trajectory.npz").exists()
    checkpoints = list((stream_dir / "checkpoints").glob("*.chk"))
    assert len(checkpoints) == 1
    assert checkpoints[0].name == "openmm-ckpt-00002000.chk"
    with np.load(stream_dir / "scalars.npz", allow_pickle=False) as scalars:
        assert scalars["step"].shape == (81,)
        assert np.isfinite(scalars["constraint_max_error_angstrom"]).all()
        assert scalars["barostat_observed_cell_changes"][-1] == 80


def test_openmm_streaming_disallows_resume_and_records_runtime_details(stream_inputs, monkeypatch):
    contract, prepared, tmp_path = stream_inputs
    created = _install_fake_openmm(monkeypatch, contract)

    args = SimpleNamespace(
        stage="openmm",
        prepared=tmp_path,
        steps=200,
        discard_steps=100,
        seed=313,
        platform="CPU",
        threads=4,
        mode="streaming",
        chunk_steps=50,
        frame_interval=100,
        resume=False,
    )
    _, _, plan = physical._inputs(args)

    # CLI and direct runner entry points both fail closed on OpenMM --resume without loading it.
    with pytest.raises(
        ValueError,
        match=r"ContextImpl\.cpp:458-497.*MonteCarloAnisotropicBarostatImpl.*volumeScale",
    ):
        physical.main(
            [
                "--stage",
                "openmm",
                "--prepared",
                str(tmp_path),
                "--out",
                str(tmp_path / "out"),
                "--steps",
                "200",
                "--discard-steps",
                "100",
                "--mode",
                "streaming",
                "--chunk-steps",
                "50",
                "--frame-interval",
                "100",
                "--resume",
            ]
        )
    direct_dir = tmp_path / "direct_resume"
    direct_dir.mkdir()
    with pytest.raises(
        ValueError,
        match=r"ContextImpl\.cpp:458-497.*MonteCarloAnisotropicBarostatImpl.*volumeScale",
    ):
        physical._run_openmm_stream(prepared, plan, direct_dir, contract, resume=True)
    assert created == []

    # Uninterrupted streaming works in one Context and records env + DeterministicForces (unset).
    monkeypatch.delenv("OPENMM_CPU_THREADS", raising=False)
    stream_unset = tmp_path / "stream_unset"
    stream_unset.mkdir()
    details_unset = physical._run_openmm_stream(
        prepared, plan, stream_unset, contract, resume=False
    )
    assert len(created) == 1
    assert created[0].checkpoint_loads == []
    assert details_unset["resumed"] is False
    assert details_unset["properties"] == {"Threads": "4"}
    assert details_unset["openmm_cpu_threads_env"] is None
    assert details_unset["deterministic_forces"] == "false"

    # When OPENMM_CPU_THREADS is set, it is recorded without changing Context Threads.
    monkeypatch.setenv("OPENMM_CPU_THREADS", "2")
    stream_set = tmp_path / "stream_set"
    stream_set.mkdir()
    details_set = physical._run_openmm_stream(prepared, plan, stream_set, contract, resume=False)
    assert details_set["properties"] == {"Threads": "4"}
    assert details_set["openmm_cpu_threads_env"] == "2"
    assert details_set["deterministic_forces"] == "false"

    # Dense OpenMM run also records both fields without changing default properties.
    dense_dir = tmp_path / "dense_env"
    dense_dir.mkdir()
    dense_details = physical._run_openmm(prepared, plan, dense_dir, contract)
    assert dense_details["properties"] == {"Threads": "4"}
    assert dense_details["openmm_cpu_threads_env"] == "2"
    assert dense_details["deterministic_forces"] == "false"

    # Platforms without DeterministicForces (e.g. Reference) report None cleanly.
    assert physical._openmm_property_value(_FakePlatform({}), None, "DeterministicForces") is None


def test_mlx_streaming_bounded_frames_resume_and_optional_diagonal(stream_inputs):
    _, prepared, tmp_path = stream_inputs
    args = SimpleNamespace(
        stage="mlx",
        prepared=tmp_path,
        steps=1000,
        discard_steps=500,
        seed=313,
        platform="CPU",
        threads=4,
        mode="streaming",
        chunk_steps=100,
        frame_interval=100,
        resume=False,
    )
    _, _, plan = physical._inputs(args)

    # Full streaming run with bounded frame tracking.
    full_dir = tmp_path / "mlx_full"
    full_dir.mkdir()
    max_frames: list[int] = []
    out_values: list[object] = []
    cleared = {"count": 0}
    runner_fn = _make_fake_mlx_chunk_runner(
        plan=plan, max_sampled_frames=max_frames, out_values=out_values
    )
    physical._execute_mlx_stream(
        prepared,
        plan,
        full_dir,
        resume=False,
        run_chunk=runner_fn,
        clear_cache=lambda: cleared.__setitem__("count", cleared["count"] + 1),
    )
    assert len(max_frames) == 10
    assert max(max_frames) <= 2  # Never accumulates all 41 frames in RAM!
    assert all(val is None for val in out_values)
    assert cleared["count"] == 10
    assert len(list((full_dir / "checkpoints").glob("*.npz"))) == 1

    # Simulated crash on chunk 4 followed by clean resume.
    crash_dir = tmp_path / "mlx_resume"
    crash_dir.mkdir()
    crashing = _make_fake_mlx_chunk_runner(
        plan=plan, max_sampled_frames=[], out_values=[], fail_on_chunk=4
    )
    with pytest.raises(RuntimeError, match="simulated mid-chunk crash"):
        physical._execute_mlx_stream(prepared, plan, crash_dir, resume=False, run_chunk=crashing)
    recovered = _make_fake_mlx_chunk_runner(plan=plan, max_sampled_frames=[], out_values=[])
    physical._execute_mlx_stream(prepared, plan, crash_dir, resume=True, run_chunk=recovered)

    contract = physical.v2.load_contract()
    full_analysis, _, _ = physical._finalize_stream(full_dir, plan, prepared, contract, "mlx")
    resumed_analysis, _, _ = physical._finalize_stream(crash_dir, plan, prepared, contract, "mlx")
    assert resumed_analysis == full_analysis
    with (
        np.load(full_dir / "scalars.npz", allow_pickle=False) as full_s,
        np.load(crash_dir / "scalars.npz", allow_pickle=False) as res_s,
    ):
        for key in physical.SCALAR_ARRAY_KEYS:
            np.testing.assert_array_equal(res_s[key], full_s[key])
        assert res_s["step"].shape == (41,)
        assert res_s["barostat_attempts"][-1] == 40
        assert res_s["barostat_accepted"][-1] == 20

    # Optional pressure_diagonal_bar absent -> stored as NaN with has_pressure_diagonal=False.
    no_diag_dir = tmp_path / "mlx_nodiag"
    no_diag_dir.mkdir()
    no_diag = _make_fake_mlx_chunk_runner(
        plan=plan, max_sampled_frames=[], out_values=[], omit_pressure_tensor=True
    )
    physical._execute_mlx_stream(prepared, plan, no_diag_dir, resume=False, run_chunk=no_diag)
    physical._finalize_stream(no_diag_dir, plan, prepared, contract, "mlx")
    with np.load(no_diag_dir / "scalars.npz", allow_pickle=False) as s:
        meta = json.loads(np.asarray(s["metadata_json"], dtype=np.uint8).tobytes())
        assert meta["has_pressure_diagonal"] is False
        assert np.isnan(s["pressure_diagonal_bar"]).all()
        assert np.isfinite(s["pressure_bar"]).all()


def test_real_mlx_cpu_dense_vs_streaming_chunked_parity(tmp_path):
    """Run real MLX CPU simulate_npt via run_mlx in dense vs chunked streaming mode."""
    from dataclasses import replace

    # Reuse the repository's small periodic PME NPT fixture on CPU.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_checkpoint_restart as ckpt_tests

    source_prepared, common = ckpt_tests._npt_checkpoint_case("anisotropic")
    units = MDUnitSystem.from_metadata(source_prepared.metadata.units)
    pressure_bar = 1.0
    pressure_atm = (pressure_bar * physical.BAR_KJ_MOL_ANGSTROM3) / _pressure_atm_to_internal(
        1.0, units
    )
    interval = 2
    total_steps = 8
    chunk_steps = 4
    frame_interval = 4
    plan = {
        "schema": physical.STREAMING_PLAN_SCHEMA,
        "atom_count": source_prepared.atom_count,
        "total_mass_dalton": float(np.sum(source_prepared.masses, dtype=np.float64)),
        "thermal_degrees_of_freedom": 3 * source_prepared.atom_count
        - len(source_prepared.constraints)
        - 3,
        "protocol": {
            "steps": total_steps,
            "sample_interval": interval,
            "dt_ps": float(common["dt"]),
            "temperature_K": float(common["temperature"]),
            "friction_per_ps": float(common["friction"]),
            "seeds": [int(common["seed"])],
            "pressure_bar": pressure_bar,
            "constraint_max_iterations": 20,
            "barostat": {
                "interval": interval,
                "axes": list(common["barostat_axes"]),
                "max_log_volume_scale": float(common["barostat_max_log_volume_scale"]),
                "expected_attempts": total_steps // interval,
            },
        },
        "mlx_api_pressure_atm": pressure_atm,
        "bar_kj_mol_angstrom3": physical.BAR_KJ_MOL_ANGSTROM3,
        "discard_through_step": 4,
        "mode": "streaming",
        "chunk_steps": chunk_steps,
        "frame_interval": frame_interval,
    }
    prepared = replace(source_prepared)

    # Dense single-shot run (sample_interval == diagnostic_interval == interval).
    dense = run_mlx(
        prepared,
        out=tmp_path / "dense.npz",
        steps=total_steps,
        **{
            **common,
            "sample_interval": interval,
            "diagnostic_interval": interval,
            "pressure_atm": pressure_atm,
        },
    )
    assert np.asarray(dense.sampled_positions).shape[0] == 5

    # Chunked streaming run using real run_mlx + checkpoint_out/resume_checkpoint.
    stream_dir = tmp_path / "mlx_cpu_stream"
    stream_dir.mkdir()
    observed_frame_counts: list[int] = []

    def real_chunk(
        *,
        prepared,
        workload,
        steps,
        sample_interval,
        diagnostic_interval,
        checkpoint_out,
        resume_checkpoint,
        reporter,
    ):
        result = run_mlx(
            prepared,
            out=None,
            checkpoint_out=checkpoint_out,
            resume_checkpoint=resume_checkpoint,
            protocol_overrides=common["protocol_overrides"],
            steps=steps,
            sample_interval=sample_interval,
            diagnostic_interval=diagnostic_interval,
            dt=float(workload["dt_ps"]),
            temperature=float(workload["temperature_K"]),
            friction=float(workload["friction_per_ps"]),
            seed=int(workload["seeds"][0]),
            pressure_atm=float(workload["pressure_atm"]),
            barostat_interval=int(workload["barostat"]["interval"]),
            barostat_mode="anisotropic",
            barostat_axes=tuple(workload["barostat"]["axes"]),
            barostat_max_log_volume_scale=float(workload["barostat"]["max_log_volume_scale"]),
            restraint_k=0.0,
            require_production=True,
            minimize_steps=0,
            equilibration_steps=0,
            constraint_max_iterations=int(workload["constraint_max_iterations"]),
            eager_nonbonded_pair_limit=0,
            reporters=(reporter,),
        )
        observed_frame_counts.append(int(np.asarray(result.sampled_positions).shape[0]))
        return result

    manifest = physical._execute_mlx_stream(
        prepared, plan, stream_dir, resume=False, run_chunk=real_chunk
    )
    assert max(observed_frame_counts) <= 2  # Sparse frames bounded per chunk!
    assert manifest["frame_steps"] == [0, 4, 8]
    merged = physical._concatenate_chunk_scalars(stream_dir, manifest)
    assert merged["step"].tolist() == [0, 2, 4, 6, 8]
    np.testing.assert_allclose(
        merged["cell_matrix_angstrom"],
        np.asarray(dense.cell_matrix, dtype=np.float64),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        merged["potential_energy_kj_mol"],
        np.asarray(dense.potential_energy, dtype=np.float64),
        rtol=1e-5,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        merged["kinetic_energy_kj_mol"],
        np.asarray(dense.kinetic_energy, dtype=np.float64),
        rtol=1e-5,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        merged["pressure_bar"],
        np.asarray(dense.pressure, dtype=np.float64) / physical.BAR_KJ_MOL_ANGSTROM3,
        rtol=1e-4,
        atol=1e-3,
    )
    assert int(merged["barostat_attempts"][-1]) == int(dense.barostat_attempts)
    assert int(merged["barostat_accepted"][-1]) == int(dense.barostat_accepted)

    # Now test real MLX CPU mid-run crash on chunk 2 and clean resume.
    crash_dir = tmp_path / "mlx_cpu_crash"
    crash_dir.mkdir()
    attempts = {"count": 0}

    def crash_then_run(**kwargs):
        attempts["count"] += 1
        if attempts["count"] == 2:
            Path(kwargs["checkpoint_out"]).write_bytes(b"partial-uncommitted")
            raise RuntimeError("boom on chunk 2")
        return real_chunk(**kwargs)

    with pytest.raises(RuntimeError, match="boom on chunk 2"):
        physical._execute_mlx_stream(
            prepared, plan, crash_dir, resume=False, run_chunk=crash_then_run
        )
    resumed_manifest = physical._execute_mlx_stream(
        prepared, plan, crash_dir, resume=True, run_chunk=real_chunk
    )
    resumed_merged = physical._concatenate_chunk_scalars(crash_dir, resumed_manifest)
    for key in physical.SCALAR_ARRAY_KEYS:
        np.testing.assert_array_equal(resumed_merged[key], merged[key])


def test_streaming_uneven_final_chunk_and_read_scalars_faults(stream_inputs, monkeypatch):
    contract, prepared, tmp_path = stream_inputs
    _install_fake_openmm(monkeypatch, contract)

    # 150 steps with chunk_steps=100 gives uneven chunks [0, 100] and [100, 150].
    args = SimpleNamespace(
        stage="openmm",
        prepared=tmp_path,
        steps=150,
        discard_steps=50,
        seed=313,
        platform="CPU",
        threads=4,
        mode="streaming",
        chunk_steps=100,
        frame_interval=50,
        resume=False,
    )
    _, _, plan = physical._inputs(args)
    run_dir = tmp_path / "uneven"
    run_dir.mkdir()
    physical._run_openmm_stream(prepared, plan, run_dir, contract, resume=False)
    physical._finalize_stream(run_dir, plan, prepared, contract, "openmm")
    manifest = json.loads((run_dir / "stream_state.json").read_text())
    assert [(c["start_step"], c["end_step"]) for c in manifest["chunks"]] == [(0, 100), (100, 150)]
    assert manifest["frame_steps"] == [0, 50, 100, 150]

    # Exercise fail-closed MLX scalar checks (non-monotonic accepted, bad target, no pressure, gap).
    mlx_args = copy.copy(args)
    mlx_args.stage = "mlx"
    _, _, mlx_plan = physical._inputs(mlx_args)
    for fault in ("non_monotonic", "bad_target", "no_pressure", "gapped"):
        fdir = tmp_path / f"fault_{fault}"
        fdir.mkdir()
        fn = _make_fake_mlx_chunk_runner(plan=mlx_plan, max_sampled_frames=[], out_values=[])
        f_manifest = physical._execute_mlx_stream(
            prepared, mlx_plan, fdir, resume=False, run_chunk=fn
        )
        physical._finalize_stream(fdir, mlx_plan, prepared, contract, "mlx")
        chunk0 = fdir / f_manifest["chunks"][0]["scalars"]["path"]
        scalars_p = fdir / "scalars.npz"
        with np.load(chunk0, allow_pickle=False) as d0:
            c0 = {k: d0[k].copy() for k in d0.files}
        with np.load(scalars_p, allow_pickle=False) as ds:
            sc = {k: ds[k].copy() for k in ds.files}
        if fault == "non_monotonic":
            c0["barostat_accepted"][1] = 1
            c0["barostat_accepted"][2] = 0
            sc["barostat_accepted"][1] = 1
            sc["barostat_accepted"][2] = 0
        elif fault == "gapped":
            c0["step"][2] = 51
            sc["step"][2] = 51
        else:
            meta = json.loads(np.asarray(sc["metadata_json"], dtype=np.uint8).tobytes())
            if fault == "bad_target":
                meta["barostat_pressure_internal"] = 5.0e-5
            else:
                meta["pressure_diagnostics"] = False
            sc["metadata_json"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        np.savez(chunk0, **c0)
        np.savez(scalars_p, **sc)
        f_manifest["chunks"][0]["scalars"] = physical.runtime.artifact_record(
            chunk0, relative_to=fdir
        )
        with pytest.raises(ValueError):
            physical._read_streaming_scalars(fdir, mlx_plan, prepared, "mlx", f_manifest)


def test_streaming_cli_compare_and_fail_closed_integrity(stream_inputs, monkeypatch, tmp_path):
    contract, prepared, _ = stream_inputs
    _install_fake_openmm(monkeypatch, contract)

    def run_fake_mlx(prepared_arg, plan, directory, *, resume):
        runner_fn = _make_fake_mlx_chunk_runner(plan=plan, max_sampled_frames=[], out_values=[])
        manifest = physical._execute_mlx_stream(
            prepared_arg, plan, directory, resume=resume, run_chunk=runner_fn
        )
        return {
            "device": "cpu-fake",
            "mode": "streaming",
            "pme_plans": manifest["pme_plans"],
        }

    monkeypatch.setattr(physical, "_run_mlx_stream", run_fake_mlx)
    common_args = [
        "--prepared",
        str(tmp_path),
        "--out",
        str(tmp_path / "out"),
        "--steps",
        "200",
        "--discard-steps",
        "100",
        "--mode",
        "streaming",
        "--chunk-steps",
        "50",
        "--frame-interval",
        "100",
    ]
    for stage in ("mlx", "openmm", "compare"):
        assert physical.main([*common_args, "--stage", stage]) == 0

    root = tmp_path / "out" / "seed-313"
    comparison = json.loads((root / "comparison.json").read_text())
    assert comparison["mode"] == "streaming"
    assert comparison["post_discard_differences"]["pressure_bar"]["wasserstein_1"] == pytest.approx(
        0.0
    )

    # Completed run cannot be resumed again.
    with pytest.raises(FileExistsError):
        physical.main([*common_args, "--stage", "mlx", "--resume"])

    # Missing directory cannot be resumed.
    with pytest.raises(FileNotFoundError):
        physical.main(
            [
                *common_args,
                "--seed",
                "314",
                "--stage",
                "mlx",
                "--resume",
            ]
        )

    # Plan mismatch fails closed in compare mode.
    with pytest.raises(ValueError, match="mismatch"):
        physical.main(
            [
                "--prepared",
                str(tmp_path),
                "--out",
                str(tmp_path / "out"),
                "--steps",
                "200",
                "--discard-steps",
                "50",
                "--mode",
                "streaming",
                "--chunk-steps",
                "50",
                "--frame-interval",
                "100",
                "--stage",
                "compare",
            ]
        )
    with pytest.raises(ValueError, match="mismatch"):
        physical.main(
            [
                "--prepared",
                str(tmp_path),
                "--out",
                str(tmp_path / "out"),
                "--steps",
                "200",
                "--discard-steps",
                "100",
                "--mode",
                "dense",
                "--stage",
                "compare",
            ]
        )

    # Tampering with any artifact fails closed in compare mode.
    targets = [
        root / "mlx" / "scalars.npz",
        root / "mlx" / "post_discard.npz",
        root / "mlx" / "stream_state.json",
        root / "mlx" / "chunks" / "chunk-00000000-00000050.npz",
        root / "mlx" / "frames" / "frames-00000000-00000050.npz",
        root / "openmm" / "checkpoints" / "openmm-ckpt-00000200.chk",
    ]
    for target in targets:
        original = target.read_bytes()
        try:
            target.write_bytes(original + b"x")
            with pytest.raises(ValueError):
                physical.main([*common_args, "--stage", "compare"])
        finally:
            target.write_bytes(original)

    # Direct tampering with scalars.npz value even if report artifacts are re-hashed fails closed.
    scalars_path = root / "mlx" / "scalars.npz"
    with np.load(scalars_path, allow_pickle=False) as data:
        tampered = {k: data[k].copy() for k in data.files}
    tampered["pressure_bar"][0] += 5.0
    np.savez(scalars_path, **tampered)
    manifest_mlx = json.loads((root / "mlx" / "stream_state.json").read_text())
    report_mlx = json.loads((root / "mlx" / "report.json").read_text())
    report_mlx.pop("report_fingerprint")
    report_mlx["artifacts"] = physical._streaming_artifacts(root / "mlx", manifest_mlx)
    report_mlx["report_fingerprint"] = physical.payload_fingerprint(report_mlx)
    (root / "mlx" / "report.json").write_text(json.dumps(report_mlx))
    with pytest.raises(ValueError, match="disagrees with chunk files"):
        physical.main([*common_args, "--stage", "compare"])
