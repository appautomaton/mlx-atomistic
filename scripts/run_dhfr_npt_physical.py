r"""Compare sampled 5DFR NPT observables in a separate, opt-in diagnostic.

From the repository root, run stages mlx, openmm, then compare in that order.
Repeat with another --seed for independent trajectories. On macOS bound each
simulation in a separate process, for example with stage=mlx or stage=openmm::

    python3 scripts/run_ref.py scripts/run_bounded_process.py \
        --max-bytes 40000000000 --timeout-seconds 2400 \
        --trace-out "$OUT/seed-313/$stage-memory.json" -- \
        "$(python3 scripts/run_ref.py --print-python)" -m scripts.run_dhfr_npt_physical \
        --stage "$stage" --prepared results/dhfr-npt-closure/prepared --out "$OUT"

Run compare with the same plan and output root. The default window is (2.5, 5.0] ps. The
discard interval is a fixed analysis choice, with no equilibration test.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from mlx_atomistic.benchmarks import dhfr_npt_runtime as runtime
from mlx_atomistic.benchmarks import dhfr_npt_v2 as v2
from mlx_atomistic.benchmarks._reference_inputs import resolve_reference_input
from mlx_atomistic.benchmarks.dhfr_npt import payload_fingerprint, validate_prepared_boundary
from mlx_atomistic.prep.io import load_prepared_system
from mlx_atomistic.prep.runner import _pressure_atm_to_internal
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K, MDUnitSystem

try:
    from scripts import run_dhfr_npt_runtime as diagnostics
    from scripts import run_openmm_mlx_dhfr_npt as runner
except ImportError:  # Direct script execution.
    import run_dhfr_npt_runtime as diagnostics
    import run_openmm_mlx_dhfr_npt as runner

# 1 bar = 10^5 Pa, 1 angstrom^3 = 10^-30 m^3, 1 kJ = 10^3 J.
AVOGADRO = 6.02214076e23
BAR_KJ_MOL_ANGSTROM3 = 1e5 * 1e-30 * AVOGADRO / 1e3
OBSERVABLES = (
    "temperature_K",
    "pressure_bar",
    "volume_angstrom3",
    "density_g_cm3",
    "potential_energy_kj_mol",
    "kinetic_energy_kj_mol",
    "total_energy_kj_mol",
    "constraint_error_angstrom",
)
SCOPE = "Descriptive NPT diagnostic only. Equilibrium and formal v2 validation remain untested."
DENSE_PLAN_SCHEMA = "mlx-atomistic.dhfr-npt-physical.v1"
STREAMING_PLAN_SCHEMA = "mlx-atomistic.dhfr-npt-physical-streaming.v1"
SCALARS_SCHEMA = "mlx-atomistic.dhfr-npt-scalars.v1"
STREAM_STATE_SCHEMA = "mlx-atomistic.dhfr-npt-stream-state.v1"
SCALAR_ARRAY_KEYS = (
    "step",
    "time_ps",
    "cell_matrix_angstrom",
    "cell_lengths_angstrom",
    "volume_angstrom3",
    "density_g_cm3",
    "pressure_bar",
    "pressure_diagonal_bar",
    "potential_energy_kj_mol",
    "kinetic_energy_kj_mol",
    "total_energy_kj_mol",
    "temperature_K",
    "constraint_max_error_angstrom",
    "barostat_attempts",
    "barostat_accepted",
    "barostat_observed_cell_changes",
)
CELL_CHANGE_TOLERANCE_ANGSTROM = 1.0e-7
DEFAULT_STREAM_CHUNK_STEPS = 500
OPENMM_RESUME_DISABLED_REASON = (
    "OpenMM --resume is disallowed: OpenMM ContextImpl.cpp:458-497 (f7fa0c2) does not "
    "checkpoint ForceImpl private members, so MonteCarloAnisotropicBarostatImpl.h:61-62 "
    "and .cpp:56-58,129-141 silently reset adaptive volumeScale, numAttempted, and "
    "numAccepted on Context reconstruction. Run OpenMM streaming uninterrupted in one "
    "Context (MLX --resume remains supported)."
)


def _sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _atomic_write_bytes(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _encode_json_array(payload):
    return np.frombuffer(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8"),
        dtype=np.uint8,
    )


def _decode_json_array(raw):
    return json.loads(np.asarray(raw, dtype=np.uint8).tobytes().decode("utf-8"))


def _resolve_streaming_options(args, interval):
    mode = getattr(args, "mode", "dense")
    chunk_steps = getattr(args, "chunk_steps", None)
    frame_interval = getattr(args, "frame_interval", None)
    resume = bool(getattr(args, "resume", False))
    if mode == "dense":
        if chunk_steps is not None or frame_interval is not None or resume:
            raise ValueError(
                "--chunk-steps, --frame-interval, and --resume require --mode streaming"
            )
        return mode, None, None, False
    if mode != "streaming":
        raise ValueError(f"unsupported mode: {mode!r}")
    if resume and getattr(args, "stage", None) == "compare":
        raise ValueError("--resume is only valid for simulation stage mlx")
    if resume and getattr(args, "stage", None) == "openmm":
        raise ValueError(OPENMM_RESUME_DISABLED_REASON)
    if chunk_steps is None:
        if args.steps >= DEFAULT_STREAM_CHUNK_STEPS and DEFAULT_STREAM_CHUNK_STEPS % interval == 0:
            chunk_steps = DEFAULT_STREAM_CHUNK_STEPS
        else:
            chunk_steps = args.steps
    if frame_interval is None:
        frame_interval = chunk_steps
    if isinstance(chunk_steps, bool) or chunk_steps <= 0 or chunk_steps % interval:
        raise ValueError(f"--chunk-steps must be a positive multiple of {interval}")
    if isinstance(frame_interval, bool) or frame_interval <= 0 or frame_interval % interval:
        raise ValueError(f"--frame-interval must be a positive multiple of {interval}")
    return mode, int(chunk_steps), int(frame_interval), resume


def _inputs(args):
    contract = v2.load_contract()
    source = validate_prepared_boundary(args.prepared, contract)
    if source["manifest_fingerprint"] != contract["provenance"]["source_manifest_fingerprint"]:
        raise ValueError("prepared source differs from the exact 5DFR manifest")
    for name, asset_key, sha_key in (
        ("pdb", "pdb_asset_id", "pdb_sha256"),
        ("vendor_benchmark", "benchmark_asset_id", "vendor_benchmark_sha256"),
    ):
        resolved = resolve_reference_input(contract["target"][asset_key], verify_sha256=False)
        if _sha(resolved) != contract["target"][sha_key]:
            raise ValueError(f"raw source hash mismatch for {name}")
    prepared = load_prepared_system(args.prepared)
    units = MDUnitSystem.from_metadata(prepared.metadata.units)
    if units.coordinates != "angstrom" or units.mass != "dalton":
        raise ValueError("5DFR requires angstrom coordinates and dalton masses")
    protocol = copy.deepcopy(contract["workload"])
    interval = protocol["barostat"]["interval"]
    if (
        args.steps % interval
        or args.discard_steps % interval
        or not 0 <= args.discard_steps <= args.steps - 2 * interval
    ):
        raise ValueError(f"align steps and discard to {interval}, retaining at least two intervals")
    if not 0 < args.seed < 2**31 or args.threads <= 0:
        raise ValueError("use a positive signed 32-bit seed and a positive thread count")
    protocol["steps"] = args.steps
    protocol["seeds"] = [args.seed]
    protocol["barostat"]["expected_attempts"] = args.steps // interval
    mode, chunk_steps, frame_interval, _ = _resolve_streaming_options(args, interval)
    # Bind both engines to the same physical target and verify the saved MLX internal value.
    target = protocol["pressure_bar"] * BAR_KJ_MOL_ANGSTROM3
    mlx_input = target / _pressure_atm_to_internal(1.0, units)
    inventory = v2.implementation_inventory()
    for path in (Path(__file__), Path(diagnostics.__file__), Path(runner._preparation.__file__)):
        inventory.append({"path": path.name, "sha256": _sha(path)})
    plan = {
        "schema": STREAMING_PLAN_SCHEMA if mode == "streaming" else DENSE_PLAN_SCHEMA,
        "scope": SCOPE,
        "source_manifest_fingerprint": source["manifest_fingerprint"],
        "historical_contract_fingerprint": v2.contract_fingerprint(contract),
        "implementation_fingerprint": payload_fingerprint(inventory),
        "atom_count": prepared.atom_count,
        "total_mass_dalton": float(np.sum(prepared.masses, dtype=np.float64)),
        "thermal_degrees_of_freedom": 3 * prepared.atom_count - len(prepared.constraints) - 3,
        "units": prepared.metadata.units,
        "protocol": protocol,
        "mlx_api_pressure_atm": mlx_input,
        "bar_kj_mol_angstrom3": BAR_KJ_MOL_ANGSTROM3,
        "discard_through_step": args.discard_steps,
        "openmm_platform": args.platform,
        "openmm_threads": args.threads if args.platform == "CPU" else None,
    }
    if mode == "streaming":
        plan["mode"] = "streaming"
        plan["chunk_steps"] = chunk_steps
        plan["frame_interval"] = frame_interval
    return contract, prepared, plan


def _run_mlx(prepared, plan, directory):
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("the MLX diagnostic requires Metal")
    mx.set_default_device(mx.gpu)
    mx.set_default_stream(mx.new_stream(mx.gpu))
    workload = {**plan["protocol"], "pressure_atm": plan["mlx_api_pressure_atm"]}
    result = runner._run_mlx_npt(
        prepared,
        workload=workload,
        seed=workload["seeds"][0],
        out=directory / "trajectory.npz",
        checkpoint_out=directory / "checkpoint.npz",
        steps=workload["steps"],
        constraint_max_iterations=workload["constraint_max_iterations"],
    )
    mx.eval(result.final_state.positions, result.final_state.velocities, result.final_state.forces)
    return {
        "device": str(mx.default_device()),
        "version": importlib.metadata.version("mlx"),
        "pme_plans": list(result.barostat_metadata["final_pme_plan_fingerprints"]),
        "pressure_method": (
            "Mean molecular pressure from the analytic virial with cutoff crossing correction"
        ),
        "velocity_sampling": "Full-step projected BAOAB velocities",
    }


def _openmm_property_value(platform, context, name):
    if hasattr(platform, "getPropertyNames") and name not in platform.getPropertyNames():
        return None
    try:
        return platform.getPropertyValue(context, name)
    except (KeyError, ValueError):
        return None


def _run_openmm(prepared, plan, directory, contract):
    # Use the same PDB construction and PME setup as the staged validation runner.
    api = runner._preparation._common._load_openmm()
    mm, unit = api.openmm, api.unit
    if mm.version.version != contract["engines"]["openmm_version"]:
        raise ValueError("OpenMM version differs from the 5DFR contract")
    resources = runner._preparation._forcefield_resources(api)
    actual = {Path(r["resource"]).name: r["sha256"] for r in resources}
    if actual != contract["target"]["forcefield_resources"]:
        raise ValueError("OpenMM force field resource hash mismatch")
    _, system = runner._build_openmm_system(contract)
    w = plan["protocol"]
    seed = w["seeds"][0]
    dt = w["dt_ps"] * unit.picoseconds
    temperature = w["temperature_K"] * unit.kelvin
    interval = w["barostat"]["interval"]
    barostat = mm.MonteCarloAnisotropicBarostat(
        mm.Vec3(*([w["pressure_bar"]] * 3)) * unit.bar,
        temperature,
        *w["barostat"]["axes"],
        interval,
    )
    if not hasattr(barostat, "computeCurrentPressure"):
        raise RuntimeError("OpenMM anisotropic pressure diagnostics are unavailable")
    barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(
        temperature, w["friction_per_ps"] / unit.picosecond, dt
    )
    integrator.setRandomNumberSeed(seed)
    platform = mm.Platform.getPlatformByName(plan["openmm_platform"])
    props = {} if plan["openmm_threads"] is None else {"Threads": str(plan["openmm_threads"])}
    context = mm.Context(system, integrator, platform, props)
    for name, expected in props.items():
        if platform.getPropertyValue(context, name) != expected:
            raise RuntimeError(f"OpenMM did not honor {name}={expected}")
    context.setPeriodicBoxVectors(*runner._openmm_box(mm, unit, np.diag(prepared.cell_matrix)))
    context.setPositions(np.asarray(prepared.positions, dtype=np.float64) * unit.angstrom)
    context.applyConstraints(integrator.getConstraintTolerance())
    context.setVelocitiesToTemperature(temperature, seed)
    context.applyVelocityConstraints(integrator.getConstraintTolerance())
    frames = []
    for step in range(0, w["steps"] + 1, interval):
        if step:
            integrator.step(interval)
        state = context.getState(getEnergy=True, getPositions=True, getVelocities=True)
        # OpenMM evaluates finite molecular strains internally and restores the state.
        pressure = barostat.computeCurrentPressure(context).value_in_unit(unit.bar)
        frames.append(
            {
                "sampled_steps": state.getStepCount(),
                "sampled_positions": state.getPositions(asNumpy=True).value_in_unit(unit.angstrom),
                "sampled_velocities": state.getVelocities(asNumpy=True).value_in_unit(
                    unit.angstrom / unit.picosecond
                ),
                "cell_history": state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(
                    unit.angstrom
                ),
                "kinetic_energy": state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole),
                "potential_energy": state.getPotentialEnergy().value_in_unit(
                    unit.kilojoule_per_mole
                ),
                "pressure_diagonal_bar": np.asarray(pressure, dtype=np.float64),
            }
        )
        if step and step % 500 == 0:
            print(f"OpenMM step {step}/{w['steps']}", flush=True)
    runner._atomic_savez(
        directory / "trajectory.npz",
        {key: np.asarray([frame[key] for frame in frames]) for key in frames[0]},
    )
    return {
        "platform": context.getPlatform().getName(),
        "velocity_sampling": "LangevinMiddle half-step leapfrog velocities",
        "properties": props,
        "openmm_cpu_threads_env": os.environ.get("OPENMM_CPU_THREADS"),
        "deterministic_forces": _openmm_property_value(platform, context, "DeterministicForces"),
        "version": mm.version.version,
        "forcefield_sha256": actual,
        "pressure_method": "Mean of OpenMM anisotropic barostat computeCurrentPressure in bar",
        "acceptance_method": "Observed cell changes above 1e-7 angstrom per scheduled attempt",
    }


def _read_samples(path, prepared, plan, engine):
    w = plan["protocol"]
    steps = np.arange(0, w["steps"] + 1, w["sample_interval"])
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["sampled_steps"], steps):
            raise ValueError("unexpected sample schedule")
        for key in ("sampled_positions", "sampled_velocities"):
            values = data[key]
            if (
                values.shape != (steps.size, prepared.atom_count, 3)
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"invalid {key} trajectory")
            if key == "sampled_positions":
                positions = values
        cells = data["cell_history"].astype(float)
        if cells.shape != (steps.size, 3, 3) or not np.isfinite(cells).all():
            raise ValueError("invalid cell trajectory")
        volumes = np.linalg.det(cells)
        if np.any(volumes <= 0.0):
            raise ValueError("nonpositive cell volume")
        kinetic = data["kinetic_energy"].astype(float)
        potential = data["potential_energy"].astype(float)
        if engine == "mlx":
            meta = json.loads(data["metadata_json"].tobytes())
            if not meta.get("pressure_diagnostics") or not np.array_equal(
                data["diagnostic_steps"], steps
            ):
                raise ValueError("sampled MLX pressure diagnostics unavailable or misaligned")
            if not math.isclose(
                meta["barostat_pressure_internal"], w["pressure_bar"] * BAR_KJ_MOL_ANGSTROM3
            ):
                raise ValueError("MLX internal target pressure mismatch")
            pressure = data["pressure"].astype(float) / BAR_KJ_MOL_ANGSTROM3
            attempts = meta["barostat_attempts"]
            accepted = meta["barostat_accepted"]
            constraints = data["constraint_max_error"].astype(float)
        else:
            diagonal = data["pressure_diagonal_bar"]
            if diagonal.shape != (steps.size, 3):
                raise ValueError("OpenMM directional pressure unavailable")
            pressure = diagonal.mean(axis=1)
            attempts = w["steps"] // w["barostat"]["interval"]
            accepted = None
            constraints = np.asarray(
                [
                    runner._constraint_error(
                        frame, prepared.constraints, prepared.constraint_distance
                    )
                    for frame in positions
                ]
            )
    dof = plan["thermal_degrees_of_freedom"]
    samples = {
        "temperature_K": 2.0 * kinetic / (dof * BOLTZMANN_CONSTANT_KJ_MOL_K),
        "pressure_bar": pressure,
        "volume_angstrom3": volumes,
        "density_g_cm3": (plan["total_mass_dalton"] / AVOGADRO) / (volumes * 1e-24),
        "potential_energy_kj_mol": potential,
        "kinetic_energy_kj_mol": kinetic,
        "total_energy_kj_mol": potential + kinetic,
        "constraint_error_angstrom": constraints,
    }
    for key, values in samples.items():
        if values.shape != steps.shape or not np.isfinite(values).all():
            raise ValueError(f"invalid or missing samples for {key}")
    summary = diagnostics._openmm_numerical_summary(
        {**samples, "cell_matrix_angstrom": cells},
        atom_count=prepared.atom_count,
        expected_attempts=attempts,
    )
    if engine == "mlx":
        summary["barostat_accepted"] = accepted
    keep = steps > plan["discard_through_step"]
    changes = np.max(np.abs(np.diff(cells, axis=0)), axis=(1, 2)) > 1e-7
    summary["post_discard_observed_cell_changes"] = int(np.count_nonzero(changes[keep[1:]]))
    return summary, {name: series[keep] for name, series in samples.items()}


def _statistics(series):
    lower, median, upper = np.quantile(series, [0.05, 0.5, 0.95])
    first, last = np.array_split(series, 2)
    return {
        "mean": float(series.mean()),
        "sample_std": float(series.std(ddof=1)),
        "p05": float(lower),
        "median": float(median),
        "p95": float(upper),
        "second_minus_first_half_mean": float(last.mean() - first.mean()),
    }


def _differences(mlx, openmm):
    # Equal cadence and window give equally weighted empirical distributions.
    x, y = np.sort(mlx), np.sort(openmm)
    support = np.union1d(x, y)
    counts = np.searchsorted(x, support, side="right") - np.searchsorted(y, support, side="right")
    return {
        "mean_mlx_minus_openmm": float(x.mean() - y.mean()),
        "wasserstein_1": float(np.abs(x - y).mean()),
        "max_empirical_cdf_gap": float(np.abs(counts).max() / x.size),
    }


def _analyze(directory, plan, prepared, contract, engine):
    summary, series = _read_samples(directory / "trajectory.npz", prepared, plan, engine)
    interval = plan["protocol"]["sample_interval"]
    checks = diagnostics._numerical_checks(
        summary,
        contract=contract,
        expected_attempts=plan["protocol"]["barostat"]["expected_attempts"],
    )
    checks["post_discard_cell_motion"] = summary["post_discard_observed_cell_changes"] > 0
    analysis = {
        "full_trajectory": summary,
        "stability_checks": checks,
        "stability_flags": [name for name, ok in checks.items() if not ok],
        "first_retained_step": plan["discard_through_step"] + interval,
        "retained_samples": len(series["temperature_K"]),
        "post_discard": {name: _statistics(series[name]) for name in OBSERVABLES},
    }
    return analysis, series


def _artifacts(directory, engine):
    names = ["trajectory.npz", "post_discard.npz"]
    if engine == "mlx":
        names.append("checkpoint.npz")
    return [runtime.artifact_record(directory / name, relative_to=directory) for name in names]


def _compare(root, plan, prepared, contract):
    series, reports = {}, {}
    for engine in ("mlx", "openmm"):
        directory = root / engine
        report = json.loads((directory / "report.json").read_text())
        digest = report.pop("report_fingerprint")
        if (
            digest != payload_fingerprint(report)
            or report["plan"] != plan
            or report["engine"] != engine
            or report["artifacts"] != _artifacts(directory, engine)
        ):
            raise ValueError(f"{engine} report, source, schedule or artifact mismatch")
        analysis, series[engine] = _analyze(directory, plan, prepared, contract, engine)
        if analysis != report["analysis"]:
            raise ValueError(f"{engine} analysis differs from raw trajectory")
        reports[engine] = {**report, "report_fingerprint": digest}
    return {
        "scope": SCOPE,
        "evidence": "project-derived",
        "engines": reports,
        "interpretation": (
            "Seeds label independent paths. Native velocity sampling differs between integrators. "
            "Frames are autocorrelated. Distances describe marginal distributions in the "
            "retained window. Wasserstein distances use observable units. CDF gaps are "
            "dimensionless. No significance or equivalence threshold is applied."
        ),
        "post_discard_differences": {
            key: _differences(series["mlx"][key], series["openmm"][key]) for key in OBSERVABLES
        },
    }


def _stream_chunk_ranges(start_step, end_step, chunk_steps):
    ranges = []
    current = int(start_step)
    end_step = int(end_step)
    chunk_steps = int(chunk_steps)
    while current < end_step:
        nxt = min(end_step, current + chunk_steps)
        ranges.append((current, nxt))
        current = nxt
    return ranges


def _frame_steps_for_chunk(chunk_start, chunk_end, total_steps, frame_interval, *, include_start):
    start = int(chunk_start) if include_start else int(chunk_start) + 1
    return [
        step
        for step in range(start, int(chunk_end) + 1)
        if step % int(frame_interval) == 0 or step == int(total_steps)
    ]


def _expected_frame_steps_through(end_step, total_steps, frame_interval):
    return [
        step
        for step in range(0, int(end_step) + 1)
        if step % int(frame_interval) == 0 or step == int(total_steps)
    ]


def _compute_observed_cell_changes(cells, *, prev_cell=None, prev_count=0):
    cells = np.asarray(cells, dtype=np.float64)
    counts = np.empty((cells.shape[0],), dtype=np.int64)
    running = int(prev_count)
    previous = None if prev_cell is None else np.asarray(prev_cell, dtype=np.float64)
    for index in range(cells.shape[0]):
        if previous is not None:
            delta = float(np.max(np.abs(cells[index] - previous)))
            if delta > CELL_CHANGE_TOLERANCE_ANGSTROM:
                running += 1
        counts[index] = running
        previous = cells[index]
    return counts


def _verify_file_record(root, record):
    if not isinstance(record, dict):
        raise ValueError("artifact record must be an object")
    rel = record.get("path")
    if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
        raise ValueError(f"unsafe artifact path: {rel!r}")
    actual = runtime.artifact_record(Path(root) / rel, relative_to=root)
    if actual != record:
        raise ValueError(f"artifact integrity mismatch for {rel}")
    return actual


def _scalar_metadata(
    plan,
    engine,
    *,
    has_pressure_diagonal,
    has_barostat_accepted,
    frame_steps,
    pressure_diagnostics=True,
    barostat_pressure_internal=None,
    chunk_range=None,
):
    w = plan["protocol"]
    payload = {
        "schema": SCALARS_SCHEMA,
        "engine": engine,
        "seed": int(w["seeds"][0]),
        "dt_ps": float(w["dt_ps"]),
        "sample_interval": int(w["sample_interval"]),
        "barostat_interval": int(w["barostat"]["interval"]),
        "total_steps": int(w["steps"]),
        "atom_count": int(plan["atom_count"]),
        "total_mass_dalton": float(plan["total_mass_dalton"]),
        "thermal_degrees_of_freedom": int(plan["thermal_degrees_of_freedom"]),
        "target_pressure_bar": float(w["pressure_bar"]),
        "bar_kj_mol_angstrom3": float(plan["bar_kj_mol_angstrom3"]),
        "pressure_diagnostics": bool(pressure_diagnostics),
        "has_pressure_diagonal": bool(has_pressure_diagonal),
        "has_barostat_accepted": bool(has_barostat_accepted),
        "frame_interval": int(plan["frame_interval"]),
        "frame_steps": [int(s) for s in frame_steps],
    }
    if barostat_pressure_internal is not None:
        payload["barostat_pressure_internal"] = float(barostat_pressure_internal)
    if chunk_range is not None:
        payload["chunk_start_step"] = int(chunk_range[0])
        payload["chunk_end_step"] = int(chunk_range[1])
    return payload


def _build_scalar_arrays(
    *,
    steps,
    cells,
    pressure_bar,
    pressure_diagonal_bar,
    potential_energy,
    kinetic_energy,
    constraint_max_error,
    barostat_attempts,
    barostat_accepted,
    plan,
    prev_cell=None,
    prev_observed_changes=0,
):
    steps_arr = np.asarray(steps, dtype=np.int64)
    cells_arr = np.asarray(cells, dtype=np.float64)
    count = steps_arr.shape[0]
    if cells_arr.shape != (count, 3, 3) or not np.isfinite(cells_arr).all():
        raise ValueError("invalid cell_matrix_angstrom chunk")
    volumes = np.linalg.det(cells_arr)
    if np.any(volumes <= 0.0) or not np.isfinite(volumes).all():
        raise ValueError("nonpositive or nonfinite cell volume")
    lengths = np.linalg.norm(cells_arr, axis=-1)
    densities = (plan["total_mass_dalton"] / AVOGADRO) / (volumes * 1e-24)
    pressure_arr = np.asarray(pressure_bar, dtype=np.float64)
    if pressure_arr.shape != (count,) or not np.isfinite(pressure_arr).all():
        raise ValueError("invalid or nonfinite pressure_bar")
    if pressure_diagonal_bar is None:
        diag_arr = np.full((count, 3), np.nan, dtype=np.float64)
        has_diag = False
    else:
        diag_arr = np.asarray(pressure_diagonal_bar, dtype=np.float64)
        if diag_arr.shape != (count, 3):
            raise ValueError("invalid pressure_diagonal_bar shape")
        has_diag = bool(np.isfinite(diag_arr).all())
        if not has_diag:
            # Allow missing diagonal only when represented cleanly as all-NaN per row.
            row_all_nan = np.isnan(diag_arr).all(axis=1)
            row_all_finite = np.isfinite(diag_arr).all(axis=1)
            if not np.all(row_all_nan | row_all_finite):
                raise ValueError("pressure_diagonal_bar has partially nonfinite entries")
    pe_arr = np.asarray(potential_energy, dtype=np.float64)
    ke_arr = np.asarray(kinetic_energy, dtype=np.float64)
    c_err_arr = np.asarray(constraint_max_error, dtype=np.float64)
    attempts_arr = np.asarray(barostat_attempts, dtype=np.int64)
    accepted_arr = np.asarray(barostat_accepted, dtype=np.int64)
    for name, arr in (
        ("potential_energy_kj_mol", pe_arr),
        ("kinetic_energy_kj_mol", ke_arr),
        ("constraint_max_error_angstrom", c_err_arr),
    ):
        if arr.shape != (count,) or not np.isfinite(arr).all():
            raise ValueError(f"invalid or nonfinite {name}")
    if attempts_arr.shape != (count,) or accepted_arr.shape != (count,):
        raise ValueError("invalid barostat counter shape")
    dof = plan["thermal_degrees_of_freedom"]
    dt_ps = float(plan["protocol"]["dt_ps"])
    observed_changes = _compute_observed_cell_changes(
        cells_arr,
        prev_cell=prev_cell,
        prev_count=prev_observed_changes,
    )
    arrays = {
        "step": steps_arr,
        "time_ps": steps_arr.astype(np.float64) * dt_ps,
        "cell_matrix_angstrom": cells_arr,
        "cell_lengths_angstrom": lengths,
        "volume_angstrom3": volumes,
        "density_g_cm3": densities,
        "pressure_bar": pressure_arr,
        "pressure_diagonal_bar": diag_arr,
        "potential_energy_kj_mol": pe_arr,
        "kinetic_energy_kj_mol": ke_arr,
        "total_energy_kj_mol": pe_arr + ke_arr,
        "temperature_K": 2.0 * ke_arr / (dof * BOLTZMANN_CONSTANT_KJ_MOL_K),
        "constraint_max_error_angstrom": c_err_arr,
        "barostat_attempts": attempts_arr,
        "barostat_accepted": accepted_arr,
        "barostat_observed_cell_changes": observed_changes,
    }
    return arrays, has_diag


def _load_and_validate_stream_manifest(directory, plan, engine, *, require_complete):
    manifest_path = directory / "stream_state.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing streaming manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema") != STREAM_STATE_SCHEMA
        or manifest.get("engine") != engine
        or manifest.get("plan") != plan
    ):
        raise ValueError(f"{engine} stream_state.json schema, engine, or plan mismatch")
    w = plan["protocol"]
    interval = int(w["barostat"]["interval"])
    total_steps = int(w["steps"])
    frame_interval = int(plan["frame_interval"])
    chunks = manifest.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError(f"{engine} stream_state.json chunks must be a list")
    expected_start = 0
    last_step = -1
    recorded_frame_steps = []
    for entry in chunks:
        c_start = int(entry["start_step"])
        c_end = int(entry["end_step"])
        if c_start != expected_start or c_end <= c_start or c_end > total_steps:
            raise ValueError(f"{engine} stream chunks are not contiguous")
        if (c_end - c_start) % interval != 0:
            raise ValueError(f"{engine} stream chunk not aligned to barostat interval")
        _verify_file_record(directory, entry["scalars"])
        expected_chunk_frames = _frame_steps_for_chunk(
            c_start,
            c_end,
            total_steps,
            frame_interval,
            include_start=(c_start == 0),
        )
        entry_frames = entry.get("frame_steps", [])
        if entry_frames != expected_chunk_frames:
            raise ValueError(f"{engine} stream chunk frame_steps mismatch")
        if expected_chunk_frames:
            if entry.get("frames") is None:
                raise ValueError(f"{engine} stream chunk missing sparse frames artifact")
            _verify_file_record(directory, entry["frames"])
        elif entry.get("frames") is not None:
            raise ValueError(f"{engine} stream chunk carries unexpected frames artifact")
        recorded_frame_steps.extend(expected_chunk_frames)
        expected_start = c_end
        last_step = c_end
    if not chunks:
        raise ValueError(f"{engine} stream_state.json has no committed chunks")
    if int(manifest.get("last_committed_step", -1)) != last_step:
        raise ValueError(f"{engine} stream_state.json last_committed_step mismatch")
    if require_complete and (not manifest.get("completed") or last_step != total_steps):
        raise ValueError(f"{engine} stream is incomplete at step {last_step}/{total_steps}")
    if manifest.get("frame_steps") != recorded_frame_steps:
        raise ValueError(f"{engine} stream_state.json frame_steps mismatch")
    expected_frames = _expected_frame_steps_through(last_step, total_steps, frame_interval)
    if recorded_frame_steps != expected_frames:
        raise ValueError(f"{engine} stream_state.json frame schedule mismatch")
    latest_ckpt = manifest.get("latest_checkpoint")
    if not isinstance(latest_ckpt, dict) or int(latest_ckpt.get("step", -1)) != last_step:
        raise ValueError(f"{engine} stream_state.json latest_checkpoint step mismatch")
    _verify_file_record(directory, latest_ckpt["artifact"])
    last_cell = np.asarray(manifest.get("last_cell_matrix_angstrom"), dtype=np.float64)
    if last_cell.shape != (3, 3) or not np.isfinite(last_cell).all():
        raise ValueError(f"{engine} stream_state.json last_cell_matrix_angstrom invalid")
    return manifest


def _save_stream_manifest(directory, manifest, *, previous_checkpoint_rel=None):
    runtime.atomic_write_json(directory / "stream_state.json", manifest)
    if previous_checkpoint_rel is not None:
        current_rel = manifest["latest_checkpoint"]["artifact"]["path"]
        if previous_checkpoint_rel != current_rel:
            (directory / previous_checkpoint_rel).unlink(missing_ok=True)


def _write_sparse_frames_chunk(path, steps, positions, velocities, cells, dt_ps):
    runner._atomic_savez(
        path,
        {
            "step": np.asarray(steps, dtype=np.int64),
            "time_ps": np.asarray(steps, dtype=np.float64) * float(dt_ps),
            "positions_angstrom": np.asarray(positions),
            "velocities_angstrom_per_ps": np.asarray(velocities),
            "cell_matrix_angstrom": np.asarray(cells, dtype=np.float64),
        },
    )


def _make_mlx_scalar_reporter():
    diag_by_step = {}
    baro_by_step = {}

    def reporter(event):
        if event.event_type == "diagnostic":
            step = int(event.step)
            if step in diag_by_step:
                raise ValueError(f"duplicate MLX diagnostic event at step {step}")
            if event.cell is None:
                raise ValueError(f"MLX diagnostic event at step {step} missing cell")
            if (
                event.pressure is None
                or event.potential_energy is None
                or event.kinetic_energy is None
                or event.constraint_max_error is None
            ):
                raise ValueError(f"MLX diagnostic event at step {step} missing required scalar")
            cell_matrix = np.asarray(event.cell.matrix, dtype=np.float64)
            if cell_matrix.shape != (3, 3):
                raise ValueError(f"MLX diagnostic cell at step {step} has invalid shape")
            pressure_diag = None
            if event.pressure_tensor is not None:
                tensor = np.asarray(event.pressure_tensor, dtype=np.float64)
                if tensor.shape != (3, 3):
                    raise ValueError(
                        f"MLX diagnostic pressure_tensor at step {step} has invalid shape"
                    )
                pressure_diag = np.diag(tensor) / BAR_KJ_MOL_ANGSTROM3
            diag_by_step[step] = {
                "cell_matrix": cell_matrix,
                "pressure_bar": float(np.asarray(event.pressure, dtype=np.float64))
                / BAR_KJ_MOL_ANGSTROM3,
                "pressure_diagonal_bar": pressure_diag,
                "potential_energy": float(np.asarray(event.potential_energy, dtype=np.float64)),
                "kinetic_energy": float(np.asarray(event.kinetic_energy, dtype=np.float64)),
                "constraint_max_error": float(
                    np.asarray(event.constraint_max_error, dtype=np.float64)
                ),
            }
        elif event.event_type == "barostat":
            step = int(event.step)
            if step in baro_by_step:
                raise ValueError(f"duplicate MLX barostat event at step {step}")
            baro_by_step[step] = {
                "attempt": int(event.barostat["attempt"]),
                "accepted": int(event.barostat["accepted"]),
            }

    reporter.diag_by_step = diag_by_step
    reporter.baro_by_step = baro_by_step
    return reporter


def _execute_mlx_stream(
    prepared,
    plan,
    directory,
    *,
    resume,
    run_chunk,
    clear_cache=None,
):
    w = plan["protocol"]
    interval = int(w["barostat"]["interval"])
    total_steps = int(w["steps"])
    chunk_steps = int(plan["chunk_steps"])
    frame_interval = int(plan["frame_interval"])
    expected_internal_pressure = float(w["pressure_bar"]) * BAR_KJ_MOL_ANGSTROM3
    workload = {**w, "pressure_atm": plan["mlx_api_pressure_atm"]}
    if resume:
        manifest = _load_and_validate_stream_manifest(
            directory, plan, "mlx", require_complete=False
        )
        start_step = int(manifest["last_committed_step"])
        prev_ckpt_rel = manifest["latest_checkpoint"]["artifact"]["path"]
        prev_ckpt_path = directory / prev_ckpt_rel
        prev_cell = np.asarray(manifest["last_cell_matrix_angstrom"], dtype=np.float64)
        prev_observed_changes = int(manifest["barostat_observed_cell_changes"])
        prev_attempts = int(manifest["barostat_attempts"])
        prev_accepted = int(manifest["barostat_accepted"])
        elapsed_total = float(manifest.get("elapsed_seconds", 0.0))
        chunks = list(manifest["chunks"])
        all_frame_steps = list(manifest["frame_steps"])
        pme_plans = list(manifest.get("pme_plans", []))
        has_diag_global = bool(manifest.get("has_pressure_diagonal", True))
    else:
        manifest = None
        start_step = 0
        prev_ckpt_rel = None
        prev_ckpt_path = None
        prev_cell = None
        prev_observed_changes = 0
        prev_attempts = 0
        prev_accepted = 0
        elapsed_total = 0.0
        chunks = []
        all_frame_steps = []
        pme_plans = []
        has_diag_global = True

    for chunk_start, chunk_end in _stream_chunk_ranges(start_step, total_steps, chunk_steps):
        chunk_started = perf_counter()
        reporter = _make_mlx_scalar_reporter()
        ckpt_rel = f"checkpoints/ckpt-{chunk_end:08d}.npz"
        ckpt_path = directory / ckpt_rel
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        result = run_chunk(
            prepared=prepared,
            workload=workload,
            steps=chunk_end - chunk_start,
            sample_interval=frame_interval,
            diagnostic_interval=interval,
            checkpoint_out=ckpt_path,
            resume_checkpoint=prev_ckpt_path,
            reporter=reporter,
        )
        target_pressure = float(result.barostat_metadata["target_pressure"])
        if not math.isclose(target_pressure, expected_internal_pressure):
            raise ValueError("MLX streaming internal target pressure mismatch")
        expected_diag_steps = list(range(chunk_start, chunk_end + 1, interval))
        actual_diag_steps = sorted(reporter.diag_by_step)
        if actual_diag_steps != expected_diag_steps:
            raise ValueError(
                f"MLX diagnostic schedule mismatch in [{chunk_start}, {chunk_end}]"
            )
        expected_baro_steps = list(range(chunk_start + interval, chunk_end + 1, interval))
        actual_baro_steps = sorted(reporter.baro_by_step)
        if actual_baro_steps != expected_baro_steps:
            raise ValueError(f"MLX barostat schedule mismatch in [{chunk_start}, {chunk_end}]")
        if chunk_start > 0:
            boundary = reporter.diag_by_step[chunk_start]
            if not np.allclose(boundary["cell_matrix"], prev_cell, rtol=0.0, atol=1.0e-7):
                raise ValueError(f"MLX resumed boundary cell mismatch at step {chunk_start}")
            commit_steps = expected_diag_steps[1:]
        else:
            commit_steps = expected_diag_steps

        running_attempts = prev_attempts
        running_accepted = prev_accepted
        attempts_series = []
        accepted_series = []
        for step in commit_steps:
            if step in reporter.baro_by_step:
                baro = reporter.baro_by_step[step]
                running_attempts += 1
                if baro["attempt"] != running_attempts:
                    raise ValueError(f"MLX barostat attempt counter mismatch at step {step}")
                running_accepted += baro["accepted"]
            attempts_series.append(running_attempts)
            accepted_series.append(running_accepted)
        if running_attempts != int(result.barostat_metadata["attempts"]):
            raise ValueError("MLX cumulative barostat_attempts mismatch")
        if running_accepted != int(result.barostat_metadata["accepted"]):
            raise ValueError("MLX cumulative barostat_accepted mismatch")

        diag_values = [reporter.diag_by_step[step] for step in commit_steps]
        has_all_diag = all(row["pressure_diagonal_bar"] is not None for row in diag_values)
        pressure_diag_input = (
            [row["pressure_diagonal_bar"] for row in diag_values]
            if has_all_diag
            else (
                [
                    np.full((3,), np.nan, dtype=np.float64)
                    if row["pressure_diagonal_bar"] is None
                    else row["pressure_diagonal_bar"]
                    for row in diag_values
                ]
                if any(row["pressure_diagonal_bar"] is not None for row in diag_values)
                else None
            )
        )
        arrays, chunk_has_diag = _build_scalar_arrays(
            steps=commit_steps,
            cells=[row["cell_matrix"] for row in diag_values],
            pressure_bar=[row["pressure_bar"] for row in diag_values],
            pressure_diagonal_bar=pressure_diag_input,
            potential_energy=[row["potential_energy"] for row in diag_values],
            kinetic_energy=[row["kinetic_energy"] for row in diag_values],
            constraint_max_error=[row["constraint_max_error"] for row in diag_values],
            barostat_attempts=attempts_series,
            barostat_accepted=accepted_series,
            plan=plan,
            prev_cell=prev_cell,
            prev_observed_changes=prev_observed_changes,
        )
        has_diag_global = has_diag_global and chunk_has_diag

        owned_frame_steps = _frame_steps_for_chunk(
            chunk_start,
            chunk_end,
            total_steps,
            frame_interval,
            include_start=(chunk_start == 0),
        )
        frame_record = None
        if owned_frame_steps:
            sampled_steps = np.asarray(result.sampled_steps, dtype=np.int64)
            step_to_index = {int(s): idx for idx, s in enumerate(sampled_steps)}
            missing_frames = [s for s in owned_frame_steps if s not in step_to_index]
            if missing_frames:
                raise ValueError(f"MLX chunk missing expected sparse frames: {missing_frames}")
            indices = np.asarray([step_to_index[s] for s in owned_frame_steps], dtype=np.int64)
            frame_rel = f"frames/frames-{chunk_start:08d}-{chunk_end:08d}.npz"
            frame_path = directory / frame_rel
            _write_sparse_frames_chunk(
                frame_path,
                owned_frame_steps,
                np.asarray(result.sampled_positions)[indices],
                np.asarray(result.sampled_velocities)[indices],
                np.asarray(result.cell_history)[indices],
                w["dt_ps"],
            )
            frame_record = runtime.artifact_record(frame_path, relative_to=directory)

        chunk_rel = f"chunks/chunk-{chunk_start:08d}-{chunk_end:08d}.npz"
        chunk_path = directory / chunk_rel
        chunk_meta = _scalar_metadata(
            plan,
            "mlx",
            has_pressure_diagonal=chunk_has_diag,
            has_barostat_accepted=True,
            frame_steps=owned_frame_steps,
            pressure_diagnostics=True,
            barostat_pressure_internal=target_pressure,
            chunk_range=(chunk_start, chunk_end),
        )
        runner._atomic_savez(
            chunk_path,
            {**arrays, "metadata_json": _encode_json_array(chunk_meta)},
        )
        chunk_record = runtime.artifact_record(chunk_path, relative_to=directory)
        ckpt_record = runtime.artifact_record(ckpt_path, relative_to=directory)

        pme_plans = list(result.barostat_metadata.get("final_pme_plan_fingerprints", []))
        prev_cell = arrays["cell_matrix_angstrom"][-1]
        prev_observed_changes = int(arrays["barostat_observed_cell_changes"][-1])
        prev_attempts = running_attempts
        prev_accepted = running_accepted
        elapsed_total += perf_counter() - chunk_started
        all_frame_steps.extend(owned_frame_steps)
        chunks.append(
            {
                "start_step": int(chunk_start),
                "end_step": int(chunk_end),
                "scalars": chunk_record,
                "frames": frame_record,
                "frame_steps": owned_frame_steps,
            }
        )
        manifest = {
            "schema": STREAM_STATE_SCHEMA,
            "engine": "mlx",
            "plan": plan,
            "completed": chunk_end == total_steps,
            "last_committed_step": int(chunk_end),
            "last_cell_matrix_angstrom": prev_cell.tolist(),
            "barostat_attempts": prev_attempts,
            "barostat_accepted": prev_accepted,
            "barostat_observed_cell_changes": prev_observed_changes,
            "barostat_pressure_internal": target_pressure,
            "has_pressure_diagonal": has_diag_global,
            "has_barostat_accepted": True,
            "pme_plans": pme_plans,
            "elapsed_seconds": elapsed_total,
            "frame_steps": all_frame_steps,
            "chunks": chunks,
            "latest_checkpoint": {"step": int(chunk_end), "artifact": ckpt_record},
        }
        _save_stream_manifest(directory, manifest, previous_checkpoint_rel=prev_ckpt_rel)
        prev_ckpt_rel = ckpt_rel
        prev_ckpt_path = ckpt_path
        del result, reporter, diag_values, arrays
        if clear_cache is not None:
            clear_cache()
        print(f"MLX stream committed {chunk_end}/{total_steps}", flush=True)

    return manifest


def _run_mlx_stream(prepared, plan, directory, *, resume):
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("the MLX diagnostic requires Metal")
    mx.set_default_device(mx.gpu)
    mx.set_default_stream(mx.new_stream(mx.gpu))
    w = plan["protocol"]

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
        result = runner.run_mlx(
            prepared,
            out=None,
            checkpoint_out=checkpoint_out,
            resume_checkpoint=resume_checkpoint,
            protocol_overrides={
                "ensemble": "NPT",
                "proof_mode": "short_npt",
                "barostat": "anisotropic",
                "npt_barostat": True,
            },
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
            barostat_max_log_volume_scale=float(
                workload["barostat"]["max_log_volume_scale"]
            ),
            restraint_k=0.0,
            require_production=True,
            minimize_steps=0,
            equilibration_steps=0,
            constraint_max_iterations=int(workload["constraint_max_iterations"]),
            eager_nonbonded_pair_limit=0,
            reporters=(reporter,),
        )
        mx.eval(
            result.final_state.positions,
            result.final_state.velocities,
            result.final_state.forces,
        )
        return result

    manifest = _execute_mlx_stream(
        prepared,
        plan,
        directory,
        resume=resume,
        run_chunk=run_chunk,
        clear_cache=mx.clear_cache,
    )
    return {
        "device": str(mx.default_device()),
        "version": importlib.metadata.version("mlx"),
        "pme_plans": list(manifest["pme_plans"]),
        "pressure_method": (
            "Mean molecular pressure from the analytic virial with cutoff crossing correction"
        ),
        "velocity_sampling": "Full-step projected BAOAB velocities",
        "mode": "streaming",
        "chunk_steps": int(plan["chunk_steps"]),
        "frame_interval": int(plan["frame_interval"]),
        "resumed": bool(resume),
        "sparse_frame_count": len(manifest["frame_steps"]),
        "scalar_step_count": int(w["steps"]) // int(w["barostat"]["interval"]) + 1,
    }


def _run_openmm_stream(prepared, plan, directory, contract, *, resume):
    if resume:
        raise ValueError(OPENMM_RESUME_DISABLED_REASON)
    api = runner._preparation._common._load_openmm()
    mm, unit = api.openmm, api.unit
    if mm.version.version != contract["engines"]["openmm_version"]:
        raise ValueError("OpenMM version differs from the 5DFR contract")
    resources = runner._preparation._forcefield_resources(api)
    actual = {Path(r["resource"]).name: r["sha256"] for r in resources}
    if actual != contract["target"]["forcefield_resources"]:
        raise ValueError("OpenMM force field resource hash mismatch")
    _, system = runner._build_openmm_system(contract)
    w = plan["protocol"]
    seed = int(w["seeds"][0])
    dt = w["dt_ps"] * unit.picoseconds
    temperature = w["temperature_K"] * unit.kelvin
    interval = int(w["barostat"]["interval"])
    total_steps = int(w["steps"])
    chunk_steps = int(plan["chunk_steps"])
    frame_interval = int(plan["frame_interval"])
    barostat = mm.MonteCarloAnisotropicBarostat(
        mm.Vec3(*([w["pressure_bar"]] * 3)) * unit.bar,
        temperature,
        *w["barostat"]["axes"],
        interval,
    )
    if not hasattr(barostat, "computeCurrentPressure"):
        raise RuntimeError("OpenMM anisotropic pressure diagnostics are unavailable")
    barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(
        temperature, w["friction_per_ps"] / unit.picosecond, dt
    )
    integrator.setRandomNumberSeed(seed)
    platform = mm.Platform.getPlatformByName(plan["openmm_platform"])
    props = {} if plan["openmm_threads"] is None else {"Threads": str(plan["openmm_threads"])}
    context = mm.Context(system, integrator, platform, props)
    for name, expected in props.items():
        if platform.getPropertyValue(context, name) != expected:
            raise RuntimeError(f"OpenMM did not honor {name}={expected}")

    context.setPeriodicBoxVectors(*runner._openmm_box(mm, unit, np.diag(prepared.cell_matrix)))
    context.setPositions(np.asarray(prepared.positions, dtype=np.float64) * unit.angstrom)
    context.applyConstraints(integrator.getConstraintTolerance())
    context.setVelocitiesToTemperature(temperature, seed)
    context.applyVelocityConstraints(integrator.getConstraintTolerance())
    manifest = None
    start_step = 0
    prev_ckpt_rel = None
    prev_cell = None
    prev_observed_changes = 0
    prev_attempts = 0
    elapsed_total = 0.0
    chunks = []
    all_frame_steps = []

    for chunk_start, chunk_end in _stream_chunk_ranges(start_step, total_steps, chunk_steps):
        chunk_started = perf_counter()
        steps_list = []
        cells_list = []
        pressure_list = []
        pressure_diag_list = []
        pe_list = []
        ke_list = []
        constraint_err_list = []
        attempts_list = []
        frame_steps_list = []
        frame_pos_list = []
        frame_vel_list = []
        frame_cell_list = []

        step_schedule = (
            list(range(0, chunk_end + 1, interval))
            if chunk_start == 0
            else list(range(chunk_start + interval, chunk_end + 1, interval))
        )
        running_attempts = prev_attempts
        for step in step_schedule:
            if step > 0:
                integrator.step(interval)
                running_attempts += 1
            save_frame = (step % frame_interval == 0) or (step == total_steps)
            state = context.getState(getEnergy=True, getPositions=True, getVelocities=save_frame)
            observed_step = int(state.getStepCount())
            if observed_step != step:
                raise ValueError(f"OpenMM step mismatch: expected {step}, got {observed_step}")
            pressure_diag = np.asarray(
                barostat.computeCurrentPressure(context).value_in_unit(unit.bar),
                dtype=np.float64,
            )
            if pressure_diag.shape != (3,) or not np.isfinite(pressure_diag).all():
                raise ValueError(f"OpenMM pressure_diagonal_bar invalid at step {step}")
            positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            constraint_err = float(
                runner._constraint_error(
                    positions, prepared.constraints, prepared.constraint_distance
                )
            )
            steps_list.append(step)
            cells_list.append(np.asarray(cell, dtype=np.float64))
            pressure_diag_list.append(pressure_diag)
            pressure_list.append(float(pressure_diag.mean()))
            ke_list.append(float(state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)))
            pe_list.append(float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)))
            constraint_err_list.append(constraint_err)
            attempts_list.append(running_attempts)
            if save_frame:
                velocities = state.getVelocities(asNumpy=True).value_in_unit(
                    unit.angstrom / unit.picosecond
                )
                frame_steps_list.append(step)
                frame_pos_list.append(np.asarray(positions, dtype=np.float64))
                frame_vel_list.append(np.asarray(velocities, dtype=np.float64))
                frame_cell_list.append(np.asarray(cell, dtype=np.float64))
            else:
                del positions
            if step and step % 500 == 0:
                print(f"OpenMM step {step}/{total_steps}", flush=True)

        arrays, chunk_has_diag = _build_scalar_arrays(
            steps=steps_list,
            cells=cells_list,
            pressure_bar=pressure_list,
            pressure_diagonal_bar=pressure_diag_list,
            potential_energy=pe_list,
            kinetic_energy=ke_list,
            constraint_max_error=constraint_err_list,
            barostat_attempts=attempts_list,
            barostat_accepted=np.full(len(steps_list), -1, dtype=np.int64),
            plan=plan,
            prev_cell=prev_cell,
            prev_observed_changes=prev_observed_changes,
        )
        owned_frame_steps = _frame_steps_for_chunk(
            chunk_start,
            chunk_end,
            total_steps,
            frame_interval,
            include_start=(chunk_start == 0),
        )
        if frame_steps_list != owned_frame_steps:
            raise ValueError(f"OpenMM sparse frame steps mismatch in [{chunk_start}, {chunk_end}]")
        frame_record = None
        if owned_frame_steps:
            frame_rel = f"frames/frames-{chunk_start:08d}-{chunk_end:08d}.npz"
            frame_path = directory / frame_rel
            _write_sparse_frames_chunk(
                frame_path,
                frame_steps_list,
                frame_pos_list,
                frame_vel_list,
                frame_cell_list,
                w["dt_ps"],
            )
            frame_record = runtime.artifact_record(frame_path, relative_to=directory)

        chunk_rel = f"chunks/chunk-{chunk_start:08d}-{chunk_end:08d}.npz"
        chunk_path = directory / chunk_rel
        chunk_meta = _scalar_metadata(
            plan,
            "openmm",
            has_pressure_diagonal=chunk_has_diag,
            has_barostat_accepted=False,
            frame_steps=owned_frame_steps,
            pressure_diagnostics=True,
            chunk_range=(chunk_start, chunk_end),
        )
        runner._atomic_savez(
            chunk_path,
            {**arrays, "metadata_json": _encode_json_array(chunk_meta)},
        )
        chunk_record = runtime.artifact_record(chunk_path, relative_to=directory)

        ckpt_rel = f"checkpoints/openmm-ckpt-{chunk_end:08d}.chk"
        ckpt_path = directory / ckpt_rel
        _atomic_write_bytes(ckpt_path, bytes(context.createCheckpoint()))
        ckpt_record = runtime.artifact_record(ckpt_path, relative_to=directory)

        prev_cell = arrays["cell_matrix_angstrom"][-1]
        prev_observed_changes = int(arrays["barostat_observed_cell_changes"][-1])
        prev_attempts = running_attempts
        elapsed_total += perf_counter() - chunk_started
        all_frame_steps.extend(owned_frame_steps)
        chunks.append(
            {
                "start_step": int(chunk_start),
                "end_step": int(chunk_end),
                "scalars": chunk_record,
                "frames": frame_record,
                "frame_steps": owned_frame_steps,
            }
        )
        manifest = {
            "schema": STREAM_STATE_SCHEMA,
            "engine": "openmm",
            "plan": plan,
            "completed": chunk_end == total_steps,
            "last_committed_step": int(chunk_end),
            "last_cell_matrix_angstrom": prev_cell.tolist(),
            "barostat_attempts": prev_attempts,
            "barostat_accepted": None,
            "barostat_observed_cell_changes": prev_observed_changes,
            "has_pressure_diagonal": True,
            "has_barostat_accepted": False,
            "elapsed_seconds": elapsed_total,
            "frame_steps": all_frame_steps,
            "chunks": chunks,
            "latest_checkpoint": {"step": int(chunk_end), "artifact": ckpt_record},
        }
        _save_stream_manifest(directory, manifest, previous_checkpoint_rel=prev_ckpt_rel)
        prev_ckpt_rel = ckpt_rel
        del frame_pos_list, frame_vel_list, frame_cell_list, arrays
        print(f"OpenMM stream committed {chunk_end}/{total_steps}", flush=True)

    return {
        "platform": context.getPlatform().getName(),
        "velocity_sampling": "LangevinMiddle half-step leapfrog velocities",
        "properties": props,
        "openmm_cpu_threads_env": os.environ.get("OPENMM_CPU_THREADS"),
        "deterministic_forces": _openmm_property_value(platform, context, "DeterministicForces"),
        "version": mm.version.version,
        "forcefield_sha256": actual,
        "pressure_method": "Mean of OpenMM anisotropic barostat computeCurrentPressure in bar",
        "acceptance_method": "Observed cell changes above 1e-7 angstrom per scheduled attempt",
        "mode": "streaming",
        "chunk_steps": int(chunk_steps),
        "frame_interval": int(frame_interval),
        "resumed": False,
        "sparse_frame_count": len(manifest["frame_steps"]),
        "scalar_step_count": int(total_steps) // int(interval) + 1,
    }


def _concatenate_chunk_scalars(directory, manifest):
    chunks = {key: [] for key in SCALAR_ARRAY_KEYS}
    for entry in manifest["chunks"]:
        with np.load(directory / entry["scalars"]["path"], allow_pickle=False) as data:
            for key in SCALAR_ARRAY_KEYS:
                chunks[key].append(np.asarray(data[key]))
    return {key: np.concatenate(values, axis=0) for key, values in chunks.items()}


def _validate_sparse_frame_files(directory, plan, manifest):
    atom_count = int(plan["atom_count"])
    dt_ps = float(plan["protocol"]["dt_ps"])
    for entry in manifest["chunks"]:
        frame_info = entry.get("frames")
        expected_steps = entry["frame_steps"]
        if frame_info is None:
            continue
        with np.load(directory / frame_info["path"], allow_pickle=False) as data:
            steps = np.asarray(data["step"], dtype=np.int64)
            if not np.array_equal(steps, np.asarray(expected_steps, dtype=np.int64)):
                raise ValueError(f"sparse frame step mismatch in {frame_info['path']}")
            times = np.asarray(data["time_ps"], dtype=np.float64)
            if not np.allclose(times, steps.astype(np.float64) * dt_ps, rtol=0.0, atol=1.0e-12):
                raise ValueError(f"sparse frame time_ps mismatch in {frame_info['path']}")
            for key in ("positions_angstrom", "velocities_angstrom_per_ps"):
                arr = np.asarray(data[key])
                if arr.shape != (steps.size, atom_count, 3) or not np.isfinite(arr).all():
                    raise ValueError(f"invalid {key} in {frame_info['path']}")
            cells = np.asarray(data["cell_matrix_angstrom"], dtype=np.float64)
            if cells.shape != (steps.size, 3, 3) or not np.isfinite(cells).all():
                raise ValueError(f"invalid cell_matrix_angstrom in {frame_info['path']}")


def _read_streaming_scalars(directory, plan, prepared, engine, manifest):
    w = plan["protocol"]
    interval = int(w["barostat"]["interval"])
    steps = np.arange(0, int(w["steps"]) + 1, interval, dtype=np.int64)
    scalars_path = directory / "scalars.npz"
    expected_from_chunks = _concatenate_chunk_scalars(directory, manifest)
    with np.load(scalars_path, allow_pickle=False) as data:
        meta = _decode_json_array(data["metadata_json"])
        if meta.get("schema") != SCALARS_SCHEMA or meta.get("engine") != engine:
            raise ValueError(f"invalid {engine} scalars.npz schema or engine")
        if int(meta.get("seed", -1)) != int(w["seeds"][0]):
            raise ValueError(f"{engine} scalars.npz seed mismatch")
        if meta.get("frame_steps") != manifest["frame_steps"]:
            raise ValueError(f"{engine} scalars.npz frame_steps mismatch")
        if engine == "mlx":
            if not meta.get("pressure_diagnostics"):
                raise ValueError("MLX streaming pressure diagnostics unavailable")
            if not math.isclose(
                float(meta["barostat_pressure_internal"]),
                float(w["pressure_bar"]) * BAR_KJ_MOL_ANGSTROM3,
            ):
                raise ValueError("MLX streaming internal target pressure mismatch")
        arrays = {}
        for key in SCALAR_ARRAY_KEYS:
            if key not in data.files:
                raise ValueError(f"missing {key} in {engine} scalars.npz")
            arrays[key] = np.asarray(data[key])
            if not np.array_equal(
                arrays[key],
                expected_from_chunks[key],
                equal_nan=True,
            ):
                raise ValueError(f"{engine} scalars.npz key {key} disagrees with chunk files")
    if not np.array_equal(arrays["step"], steps):
        raise ValueError(f"{engine} streaming step schedule mismatch")
    if not np.allclose(
        arrays["time_ps"], steps.astype(np.float64) * float(w["dt_ps"]), rtol=0.0, atol=1.0e-12
    ):
        raise ValueError(f"{engine} streaming time_ps mismatch")
    cells = arrays["cell_matrix_angstrom"].astype(np.float64)
    if cells.shape != (steps.size, 3, 3) or not np.isfinite(cells).all():
        raise ValueError("invalid cell_matrix_angstrom trajectory")
    volumes = np.linalg.det(cells)
    if np.any(volumes <= 0.0) or not np.allclose(
        arrays["volume_angstrom3"], volumes, rtol=1.0e-12, atol=1.0e-12
    ):
        raise ValueError("invalid volume_angstrom3 trajectory")
    lengths = np.linalg.norm(cells, axis=-1)
    if not np.allclose(arrays["cell_lengths_angstrom"], lengths, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("invalid cell_lengths_angstrom trajectory")
    densities = (plan["total_mass_dalton"] / AVOGADRO) / (volumes * 1e-24)
    if not np.allclose(arrays["density_g_cm3"], densities, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("invalid density_g_cm3 trajectory")
    pe = arrays["potential_energy_kj_mol"].astype(np.float64)
    ke = arrays["kinetic_energy_kj_mol"].astype(np.float64)
    te = arrays["total_energy_kj_mol"].astype(np.float64)
    dof = plan["thermal_degrees_of_freedom"]
    temp = 2.0 * ke / (dof * BOLTZMANN_CONSTANT_KJ_MOL_K)
    if not np.allclose(te, pe + ke, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("total_energy_kj_mol mismatch")
    if not np.allclose(arrays["temperature_K"], temp, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("temperature_K mismatch")
    expected_attempts = steps // interval
    if not np.array_equal(arrays["barostat_attempts"], expected_attempts):
        raise ValueError(f"{engine} barostat_attempts schedule mismatch")
    expected_changes = _compute_observed_cell_changes(cells)
    if not np.array_equal(arrays["barostat_observed_cell_changes"], expected_changes):
        raise ValueError(f"{engine} barostat_observed_cell_changes mismatch")
    if engine == "mlx":
        accepted = arrays["barostat_accepted"]
        if (
            np.any(accepted < 0)
            or np.any(accepted > expected_attempts)
            or np.any(np.diff(accepted) < 0)
            or int(accepted[-1]) != int(manifest["barostat_accepted"])
        ):
            raise ValueError("MLX barostat_accepted counter inconsistency")
    elif not np.all(arrays["barostat_accepted"] == -1):
        raise ValueError("OpenMM barostat_accepted sentinel mismatch")
    if meta.get("has_pressure_diagonal"):
        diag = arrays["pressure_diagonal_bar"].astype(np.float64)
        if diag.shape != (steps.size, 3) or not np.isfinite(diag).all():
            raise ValueError("invalid pressure_diagonal_bar")
        if not np.allclose(
            diag.mean(axis=1),
            arrays["pressure_bar"].astype(np.float64),
            rtol=1.0e-5,
            atol=1.0e-4,
        ):
            raise ValueError("pressure_diagonal_bar mean disagrees with pressure_bar")
    _validate_sparse_frame_files(directory, plan, manifest)

    samples = {
        "temperature_K": arrays["temperature_K"].astype(np.float64),
        "pressure_bar": arrays["pressure_bar"].astype(np.float64),
        "volume_angstrom3": volumes,
        "density_g_cm3": densities,
        "potential_energy_kj_mol": pe,
        "kinetic_energy_kj_mol": ke,
        "total_energy_kj_mol": te,
        "constraint_error_angstrom": arrays["constraint_max_error_angstrom"].astype(np.float64),
    }
    for key, values in samples.items():
        if values.shape != steps.shape or not np.isfinite(values).all():
            raise ValueError(f"invalid or missing samples for {key}")
    summary = diagnostics._openmm_numerical_summary(
        {**samples, "cell_matrix_angstrom": cells},
        atom_count=prepared.atom_count,
        expected_attempts=int(expected_attempts[-1]),
    )
    if engine == "mlx":
        summary["barostat_accepted"] = int(arrays["barostat_accepted"][-1])
    keep = steps > plan["discard_through_step"]
    changes = np.max(np.abs(np.diff(cells, axis=0)), axis=(1, 2)) > CELL_CHANGE_TOLERANCE_ANGSTROM
    summary["post_discard_observed_cell_changes"] = int(np.count_nonzero(changes[keep[1:]]))
    extra = {
        "step": steps[keep],
        "time_ps": arrays["time_ps"][keep],
        "cell_matrix_angstrom": cells[keep],
        "cell_lengths_angstrom": lengths[keep],
        "pressure_diagonal_bar": arrays["pressure_diagonal_bar"][keep],
        "barostat_attempts": arrays["barostat_attempts"][keep],
        "barostat_accepted": arrays["barostat_accepted"][keep],
        "barostat_observed_cell_changes": arrays["barostat_observed_cell_changes"][keep],
    }
    return summary, {name: series[keep] for name, series in samples.items()}, extra


def _analyze_streaming(directory, plan, prepared, contract, engine, manifest):
    summary, series, extra = _read_streaming_scalars(directory, plan, prepared, engine, manifest)
    interval = plan["protocol"]["sample_interval"]
    checks = diagnostics._numerical_checks(
        summary,
        contract=contract,
        expected_attempts=plan["protocol"]["barostat"]["expected_attempts"],
    )
    checks["post_discard_cell_motion"] = summary["post_discard_observed_cell_changes"] > 0
    analysis = {
        "full_trajectory": summary,
        "stability_checks": checks,
        "stability_flags": [name for name, ok in checks.items() if not ok],
        "first_retained_step": plan["discard_through_step"] + interval,
        "retained_samples": len(series["temperature_K"]),
        "post_discard": {name: _statistics(series[name]) for name in OBSERVABLES},
    }
    return analysis, series, extra


def _streaming_artifacts(directory, manifest):
    records = [
        runtime.artifact_record(directory / "scalars.npz", relative_to=directory),
        runtime.artifact_record(directory / "post_discard.npz", relative_to=directory),
        runtime.artifact_record(directory / "stream_state.json", relative_to=directory),
        runtime.artifact_record(
            directory / manifest["latest_checkpoint"]["artifact"]["path"],
            relative_to=directory,
        ),
    ]
    for entry in manifest["chunks"]:
        records.append(
            runtime.artifact_record(directory / entry["scalars"]["path"], relative_to=directory)
        )
        if entry.get("frames") is not None:
            records.append(
                runtime.artifact_record(directory / entry["frames"]["path"], relative_to=directory)
            )
    return records


def _finalize_stream(directory, plan, prepared, contract, engine):
    manifest = _load_and_validate_stream_manifest(directory, plan, engine, require_complete=True)
    merged = _concatenate_chunk_scalars(directory, manifest)
    meta = _scalar_metadata(
        plan,
        engine,
        has_pressure_diagonal=bool(manifest.get("has_pressure_diagonal", True)),
        has_barostat_accepted=bool(manifest.get("has_barostat_accepted", engine == "mlx")),
        frame_steps=manifest["frame_steps"],
        pressure_diagnostics=True,
        barostat_pressure_internal=manifest.get("barostat_pressure_internal"),
    )
    runner._atomic_savez(
        directory / "scalars.npz",
        {**merged, "metadata_json": _encode_json_array(meta)},
    )
    analysis, series, extra = _analyze_streaming(
        directory, plan, prepared, contract, engine, manifest
    )
    runner._atomic_savez(
        directory / "post_discard.npz",
        {**extra, **series},
    )
    artifacts = _streaming_artifacts(directory, manifest)
    return analysis, artifacts, float(manifest.get("elapsed_seconds", 0.0))


def _verify_post_discard_npz(path, expected_extra, expected_series):
    with np.load(path, allow_pickle=False) as data:
        for key, expected in {**expected_extra, **expected_series}.items():
            if key not in data.files:
                raise ValueError(f"missing {key} in post_discard.npz")
            if not np.array_equal(np.asarray(data[key]), np.asarray(expected), equal_nan=True):
                raise ValueError(f"post_discard.npz mismatch for {key}")


def _compare_streaming(root, plan, prepared, contract):
    series, reports = {}, {}
    for engine in ("mlx", "openmm"):
        directory = root / engine
        report = json.loads((directory / "report.json").read_text())
        digest = report.pop("report_fingerprint")
        if (
            digest != payload_fingerprint(report)
            or report["plan"] != plan
            or report["engine"] != engine
        ):
            raise ValueError(f"{engine} report, source, schedule or artifact mismatch")
        manifest = _load_and_validate_stream_manifest(
            directory, plan, engine, require_complete=True
        )
        if report["artifacts"] != _streaming_artifacts(directory, manifest):
            raise ValueError(f"{engine} report, source, schedule or artifact mismatch")
        analysis, series[engine], extra = _analyze_streaming(
            directory, plan, prepared, contract, engine, manifest
        )
        if analysis != report["analysis"]:
            raise ValueError(f"{engine} analysis differs from raw trajectory")
        _verify_post_discard_npz(directory / "post_discard.npz", extra, series[engine])
        reports[engine] = {**report, "report_fingerprint": digest}
    return {
        "scope": SCOPE,
        "evidence": "project-derived",
        "mode": "streaming",
        "engines": reports,
        "interpretation": (
            "Seeds label independent paths. Native velocity sampling differs between integrators. "
            "Frames are autocorrelated. Distances describe marginal distributions in the "
            "retained window. Wasserstein distances use observable units. CDF gaps are "
            "dimensionless. No significance or equivalence threshold is applied."
        ),
        "post_discard_differences": {
            key: _differences(series["mlx"][key], series["openmm"][key]) for key in OBSERVABLES
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=("mlx", "openmm", "compare"), required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=313)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--discard-steps", type=int, default=2500)
    parser.add_argument("--platform", choices=("CPU", "Reference"), default="CPU")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mode", choices=("dense", "streaming"), default="dense")
    parser.add_argument("--chunk-steps", type=int, default=None)
    parser.add_argument("--frame-interval", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    contract, prepared, plan = _inputs(args)
    root = args.out / f"seed-{args.seed}"
    if args.stage == "compare":
        if args.mode == "streaming":
            report = _compare_streaming(root, plan, prepared, contract)
        else:
            report = _compare(root, plan, prepared, contract)
        destination = root / "comparison.json"
    elif args.mode == "streaming":
        directory = root / args.stage
        report_path = directory / "report.json"
        if args.resume:
            if not directory.is_dir():
                raise FileNotFoundError(f"cannot resume missing directory: {directory}")
            if report_path.exists():
                raise FileExistsError(f"completed streaming report already exists: {report_path}")
        else:
            directory.mkdir(parents=True, exist_ok=False)
        print(
            f"Starting {args.stage} (streaming), seed {args.seed}, {args.steps} steps, "
            f"chunk {plan['chunk_steps']}, frame interval {plan['frame_interval']}",
            flush=True,
        )
        if args.stage == "mlx":
            details = _run_mlx_stream(prepared, plan, directory, resume=args.resume)
        else:
            details = _run_openmm_stream(prepared, plan, directory, contract, resume=args.resume)
        analysis, artifacts, elapsed = _finalize_stream(
            directory, plan, prepared, contract, args.stage
        )
        report = {
            "engine": args.stage,
            "evidence": "project-derived",
            "plan": plan,
            "engine_details": details,
            "elapsed_seconds": elapsed,
            "artifacts": artifacts,
            "analysis": analysis,
        }
        destination = report_path
    else:
        directory = root / args.stage
        directory.mkdir(parents=True, exist_ok=False)
        started = perf_counter()
        print(f"Starting {args.stage}, seed {args.seed}, {args.steps} steps", flush=True)
        if args.stage == "mlx":
            details = _run_mlx(prepared, plan, directory)
        else:
            details = _run_openmm(prepared, plan, directory, contract)
        elapsed = perf_counter() - started
        analysis, series = _analyze(directory, plan, prepared, contract, args.stage)
        steps = np.arange(
            analysis["first_retained_step"], args.steps + 1, plan["protocol"]["sample_interval"]
        )
        runner._atomic_savez(
            directory / "post_discard.npz",
            {"step": steps, "time_ps": steps * plan["protocol"]["dt_ps"], **series},
        )
        report = {
            "engine": args.stage,
            "evidence": "project-derived",
            "plan": plan,
            "engine_details": details,
            "elapsed_seconds": elapsed,
            "artifacts": _artifacts(directory, args.stage),
            "analysis": analysis,
        }
        destination = directory / "report.json"
    report["report_fingerprint"] = payload_fingerprint(report)
    runtime.atomic_write_json(destination, report)
    if args.stage != "compare" and report["analysis"]["stability_flags"]:
        print("Stability checks flagged", report["analysis"]["stability_flags"], flush=True)
    print(destination, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
