r"""Compare sampled 5DFR NPT observables in a separate, opt-in diagnostic.

From the repository root, run stages mlx, openmm, then compare in that order.
Repeat with another --seed for independent trajectories. On macOS bound each
simulation in a separate process, for example with stage=mlx or stage=openmm::

    uv run --no-sync --with openmm==8.5.1 python scripts/run_bounded_process.py \
        --max-bytes 40000000000 --timeout-seconds 2400 \
        --trace-out "$OUT/seed-313/$stage-memory.json" -- \
        python -m scripts.run_dhfr_npt_physical --stage "$stage" \
        --prepared results/dhfr-npt-closure/prepared --out "$OUT"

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
from pathlib import Path
from time import perf_counter

import numpy as np

from mlx_atomistic.benchmarks import dhfr_npt_runtime as runtime
from mlx_atomistic.benchmarks import dhfr_npt_v2 as v2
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


def _sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _inputs(args):
    contract = v2.load_contract()
    source = validate_prepared_boundary(args.prepared, contract)
    if source["manifest_fingerprint"] != contract["provenance"]["source_manifest_fingerprint"]:
        raise ValueError("prepared source differs from the exact 5DFR manifest")
    for name in ("pdb", "vendor_benchmark"):
        if _sha(contract["target"][name + "_path"]) != contract["target"][name + "_sha256"]:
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
    # Bind both engines to the same physical target and verify the saved MLX internal value.
    target = protocol["pressure_bar"] * BAR_KJ_MOL_ANGSTROM3
    mlx_input = target / _pressure_atm_to_internal(1.0, units)
    inventory = v2.implementation_inventory()
    for path in (Path(__file__), Path(diagnostics.__file__), Path(runner._preparation.__file__)):
        inventory.append({"path": path.name, "sha256": _sha(path)})
    plan = {
        "schema": "mlx-atomistic.dhfr-npt-physical.v1",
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
    args = parser.parse_args(argv)
    contract, prepared, plan = _inputs(args)
    root = args.out / f"seed-{args.seed}"
    if args.stage == "compare":
        report = _compare(root, plan, prepared, contract)
        destination = root / "comparison.json"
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
