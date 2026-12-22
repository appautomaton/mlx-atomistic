"""Run gates R6 and R7 of the AceFF-2-RESP-1 coupling on Metal.

Gate R6 checks the forces of the dynamic arm against its energy along a real path, then
the stability of short NVE runs. Gate R7 compares the control, static and dynamic arms on
200 frames that gate R6 saved, and checks 20 of them against FP64 energies and forces.
The start frame is the archived frame of gate 8.

    uv run python scripts/run_resp1_gates.py r6 --start-frame FRAME.npz --output-dir DIR
    uv run python scripts/run_resp1_gates.py r7 --output-dir DIR

A gate stops itself after 5 minutes. Its report then says "incomplete" and has no verdict.
``--smoke`` shortens every run to test the script. Its report has no verdict either, and its
files carry the suffix ``-smoke``.
"""

from __future__ import annotations

import os

# MLX reads this once, so it must be set before the first MLX import.
os.environ["MLX_ENABLE_TF32"] = "0"

import argparse  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import run_mlmm_gate8_nve as gate8  # noqa: E402
from run_mlmm_gate8_nve import ALPHA, REAL_CUTOFF, REPO_ROOT, SOLUTE, TEMPERATURE  # noqa: E402

from mlx_atomistic.artifacts import load_prepared_mlx_artifact  # noqa: E402
from mlx_atomistic.md import (  # noqa: E402
    LangevinThermostat,
    SimulationConfig,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.mlip_weights import load_mlip_safetensors_package  # noqa: E402
from mlx_atomistic.mlmm import (  # noqa: E402
    EMBEDDING_ARMS,
    AceFFRespSoluteForceTerm,
    conformer_averaged_charges,
)
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA  # noqa: E402
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K  # noqa: E402

# The FP64 references of gate R7 are test helpers.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.helpers.mlmm_resp import direct_potential, reciprocal_potential  # noqa: E402
from tests.helpers.tensornet2_numpy_oracle import (  # noqa: E402
    tensornet2_resp_numpy_forward,
)

RESP1_DIR = REPO_ROOT / "results" / "models" / "aceff_2_resp_1" / "mlx-fp32"
CONFORMERS = REPO_ROOT / "tests" / "fixtures" / "mlip" / "aceff2-resp1-oracle.json"
START_FRAME_SHA256 = "cc7a10462617fb79deb9793cbdd5ffbc7014a109ec3b2052cfc52754418d0c03"

SCHEMA = "mlx-atomistic.resp1-gates.v1"
TIME_LIMIT_S = 300

# Gate R6, fixed before the first run.
EQUILIBRATION_STEPS = 4_000
EQUILIBRATION_SEED = 20261225
WORK_STEPS = 4_000
WORK_DT_PS = 0.00025
WORK_RATIO_RANGE = (3.0, 4.5)
# Frames of the path that also run with the charge-response force removed.
WORK_CONTROL_FRAMES = 501
NVE_STEPS = 10_000
NVE_DT_PS = 0.0005
DRIFT_LIMIT_KJ_MOL_PS = 0.1
# Gate R7 uses 100 frames from each NVE run.
FRAME_PERIOD_STEPS = 100
REFERENCE_FRAMES = 20
# Energy and force limits of gate R3. Gate R7 uses them against FP64 and for rounding.
ENERGY_LIMIT_KJ_MOL = 5.0e-3
FORCE_LIMIT_EV_ANGSTROM = 5.0e-4
# Frames within one run are correlated, so errors of the mean come from block averages.
FRAME_BLOCKS = 5


class GateTimeout(BaseException):
    """Raised by the alarm. It is no `Exception`, so no fallback can swallow it."""


# Analysis. These functions use NumPy only.


def work_energy_error(
    positions: np.ndarray,
    energies: np.ndarray,
    forces: np.ndarray,
    lengths: np.ndarray,
    *,
    stride: int,
) -> np.ndarray:
    """Return the energy change plus the work of the force after each interval.

    For a force that is minus the gradient of the energy, the sum is only the error of
    the trapezoidal rule. That error falls with the square of the interval.

    Args:
        positions: Path coordinates, shape ``(frames, atoms, 3)``.
        energies: Energy of each frame.
        forces: Force of each frame, shape ``(frames, atoms, 3)``.
        lengths: Orthorhombic box edges.
        stride: Use every ``stride``-th frame.

    Returns:
        One accumulated error for each interval.
    """

    path = np.asarray(positions[::stride], dtype=np.float64)
    force = np.asarray(forces[::stride], dtype=np.float64)
    energy = np.asarray(energies[::stride], dtype=np.float64)
    steps = np.diff(path, axis=0)
    steps -= lengths * np.round(steps / lengths)
    work = np.sum(0.5 * (force[1:] + force[:-1]) * steps, axis=(1, 2))
    return energy[1:] - energy[0] + np.cumsum(work)


def compare_strides(
    positions: np.ndarray, energies: np.ndarray, forces: np.ndarray, lengths: np.ndarray
) -> dict[str, Any]:
    """Compare the path error of consecutive frames with that of every second frame.

    Both errors are root mean squares over the same times.
    """

    fine = work_energy_error(positions, energies, forces, lengths, stride=1)[1::2]
    coarse = work_energy_error(positions, energies, forces, lengths, stride=2)
    fine_rms, coarse_rms = (float(np.sqrt(np.mean(error**2))) for error in (fine, coarse))
    return {
        "fine_rms_kj_mol": fine_rms,
        "coarse_rms_kj_mol": coarse_rms,
        "ratio": coarse_rms / fine_rms if fine_rms > 0.0 else float("nan"),
        "fine_errors_kj_mol": fine.tolist(),
        "coarse_errors_kj_mol": coarse.tolist(),
    }


def evaluate_r6(work: Mapping[str, Any], runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compare the measured values of gate R6 with the fixed limits."""

    low, high = WORK_RATIO_RANGE
    without = work["first_part_without_charge_response"]["ratio"]
    checks: dict[str, Any] = {
        "work_ratio": {
            "value": work["path"]["ratio"],
            "range": [low, high],
            "passed": bool(low <= work["path"]["ratio"] <= high),
        },
        # A test that accepts a force without the charge response would prove nothing.
        "rejects_missing_charge_response": {
            "value": without,
            "passed": bool(np.isfinite(without) and not low <= without <= high),
        },
    }
    for name, run in runs.items():
        slope = abs(run["drift_without_cutoff_steps"]["slope_kj_mol_ps"])
        checks[name] = {
            "all_finite": bool(run["all_finite"]),
            "max_solute_extent_angstrom": run["max_solute_extent_angstrom"],
            "abs_slope_without_cutoff_steps_kj_mol_ps": slope,
            "limit_kj_mol_ps": DRIFT_LIMIT_KJ_MOL_PS,
            "raw_slope_kj_mol_ps_not_judged": run["drift"]["slope_kj_mol_ps"],
            "passed": bool(
                run["all_finite"]
                and run["max_solute_extent_angstrom"] < REAL_CUTOFF
                and slope <= DRIFT_LIMIT_KJ_MOL_PS
            ),
        }
    return {"checks": checks, "passed": all(check["passed"] for check in checks.values())}


def statistics(values: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Return the mean with its block error, the standard deviation and the range."""

    data = np.asarray(values, dtype=np.float64)
    blocks = [block.mean() for block in np.array_split(data, FRAME_BLOCKS)]
    return {
        "mean": float(data.mean()),
        "block_standard_error": float(np.std(blocks, ddof=1) / np.sqrt(FRAME_BLOCKS)),
        "standard_deviation": float(data.std(ddof=1)),
        "minimum": float(data.min()),
        "maximum": float(data.max()),
    }


# Setup and simulation.


def build_arms(directory: Path, model_dir: Path) -> dict[str, Any]:
    """Build the hybrid system with one RESP-1 term for each arm.

    Args:
        directory: Empty directory for the prepared artifacts.
        model_dir: Converted AceFF-2-RESP-1 weights.

    Returns:
        The inputs of `gate8.build_systems` with one runtime system for each arm. The key
        ``direct`` holds the static and dynamic terms of the published formula.
    """

    systems = gate8.build_systems(directory, model_dir)
    # With these weights the gate 8 adapter is the mechanical RESP-1 term.
    mechanical = systems["adapter"]
    artifact = load_prepared_mlx_artifact(directory / "hybrid", require_production=True)
    fixture = json.loads(CONFORMERS.read_text(encoding="utf-8"))
    conformers = fixture["alanine_dipeptide_relaxed_with_aceff2"]["positions_angstrom"]
    static = conformer_averaged_charges(
        mechanical.model, np.asarray(conformers), SOLUTE, systems["solute_bonds"]
    )

    def term(arm: str, **options: Any) -> AceFFRespSoluteForceTerm:
        return AceFFRespSoluteForceTerm.from_artifact(
            artifact,
            mechanical.model.weights,
            mechanical.model.config,
            arm=arm,
            static_charges=static if arm == "static" else None,
            **options,
        )

    hybrid = systems["built"].pop("hybrid")
    classical = tuple(other for other in hybrid["terms"] if other is not mechanical)
    systems["arms"] = {arm: term(arm) for arm in EMBEDDING_ARMS}
    systems["direct"] = {
        arm: term(arm, include_reciprocal=False) for arm in ("static", "dynamic")
    }
    systems["static_charges"] = static
    package = load_mlip_safetensors_package(model_dir)
    state = {name: np.asarray(value, np.float64) for name, value in package.weights.items()}
    symbols = np.asarray(systems["prepared"].symbols)[SOLUTE]
    numbers = np.array([gate8.ATOMIC_NUMBERS[str(symbol)] for symbol in symbols])
    systems["oracle"] = package.config, state, numbers
    systems["classical_charges"] = np.asarray(artifact.arrays["charges"], dtype=np.float64)
    systems["cell"] = hybrid["cell"]
    for arm, resp in systems["arms"].items():
        systems["built"][arm] = {**hybrid, "terms": (*classical, resp)}
    return systems


def run_arm(
    systems: Mapping[str, Any],
    arm: str,
    label: str,
    start: tuple[np.ndarray, np.ndarray],
    config: SimulationConfig,
    *,
    thermostat: LangevinThermostat | None = None,
    reporters: Sequence[Callable[[Any], None]] = (),
) -> tuple[dict[str, Any], Any]:
    """Run one trajectory with the settings of gate 8 and record its energies.

    Returns:
        The report entry and the simulation result.
    """

    built = systems["built"][arm]
    recorder = gate8.Recorder(
        label, config.steps, config.dt, gate8._periodic_extent(systems), systems["truncation"]
    )
    arguments = {
        "masses": systems["masses"],
        "cell": built["cell"],
        "force_terms": built["terms"],
        "constraints": built["constraints"],
        "neighbor_manager": gate8.neighbor_manager(built),
        "config": config,
        "reporters": (recorder, *reporters),
    }
    started = time.perf_counter()
    if thermostat is None:
        result = simulate_nve(*start, **arguments)
    else:
        result = simulate_nvt(*start, thermostat=thermostat, **arguments)
    mx.eval(result.final_state.positions, result.final_state.velocities)
    wall = time.perf_counter() - started
    series = recorder.series
    entry = {
        "arm": arm,
        "ensemble": "NVE" if thermostat is None else "NVT",
        "dt_fs": 1000.0 * config.dt,
        "steps": config.steps,
        "length_ps": config.steps * config.dt,
        "wall_seconds": wall,
        "ms_per_step": 1000.0 * wall / config.steps,
        "neighbor_backend": result.nonbonded_report["backend"],
        "all_finite": bool(
            recorder.all_finite and np.isfinite(np.asarray(result.final_state.velocities)).all()
        ),
        "max_solute_extent_angstrom": max(series["solute_extent_angstrom"]),
        "max_constraint_error_angstrom": max(series["constraint_max_error_angstrom"]),
        "mean_temperature_k": float(np.mean(series["temperature_k"])),
        "series": series,
    }
    return entry, result


def final_state(result: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the last positions and velocities as NumPy arrays."""

    return np.array(result.final_state.positions), np.array(result.final_state.velocities)


def evaluate(term: Any, systems: Mapping[str, Any], frame: np.ndarray):
    """Return energy, forces and energy parts of one term on the current device."""

    energy, forces, parts = term.energy_forces_with_components(
        mx.array(np.asarray(frame, dtype=np.float32)), systems["cell"]
    )
    mx.eval(energy, forces, parts)
    return energy.item(), np.asarray(forces), {name: part.item() for name, part in parts.items()}


def model_charges(systems: Mapping[str, Any], frame: np.ndarray) -> np.ndarray:
    """Return the FP32 RESP-1 charges of the solute in one frame."""

    term = systems["arms"]["dynamic"]
    molecule = term._unwrapped_solute(
        mx.array(np.asarray(frame, dtype=np.float32)), mx.diag(systems["cell"].matrix)
    )
    return np.array(term.model.charges(term.length_scale * molecule))[:, -1]


def at_fixed_charges(systems: Mapping[str, Any], frame: np.ndarray, charges: np.ndarray):
    """Evaluate ``dE`` at given solute charges, without the charge-response force."""

    term = systems["arms"]["static"]
    frozen = term.static_charges
    term.static_charges = mx.array(charges)
    try:
        return evaluate(term, systems, frame)
    finally:
        term.static_charges = frozen


def measure_work(systems: Mapping[str, Any], frames: np.ndarray) -> dict[str, Any]:
    """Compare the energy change of the learned term with the work of its force.

    The last result removes the charge-response force on the first part of the path.
    """

    dynamic = systems["arms"]["dynamic"]
    energies, forces = np.zeros(len(frames)), np.zeros(frames.shape, dtype=np.float32)
    for index, frame in enumerate(frames):
        energies[index], forces[index], _ = evaluate(dynamic, systems, frame)
    count = min(WORK_CONTROL_FRAMES, len(frames))
    without = forces[:count].copy()
    for index in range(count):
        charges = model_charges(systems, frames[index])
        _, without[index], _ = at_fixed_charges(systems, frames[index], charges)
    lengths = systems["lengths"]
    return {
        "frames": len(frames),
        "learned_energy_kj_mol": statistics(energies),
        "path": compare_strides(frames, energies, forces, lengths),
        "first_part_of_path": compare_strides(
            frames[:count], energies[:count], forces[:count], lengths
        ),
        "first_part_without_charge_response": compare_strides(
            frames[:count], energies[:count], without, lengths
        ),
    }


def time_terms(
    systems: Mapping[str, Any], frame: np.ndarray, repeats: int
) -> dict[str, dict[str, float]]:
    """Return the quartiles of the time in ms of one force call for each coupling."""

    positions = mx.array(np.asarray(frame, dtype=np.float32))
    terms = {
        "mechanical": systems["adapter"],
        "static_direct": systems["direct"]["static"],
        "static_full": systems["arms"]["static"],
        "dynamic_direct": systems["direct"]["dynamic"],
        "dynamic_full": systems["arms"]["dynamic"],
    }
    times: dict[str, list[float]] = {name: [] for name in terms}
    # Alternating the terms spreads any change of the clock speed over all of them.
    for _ in range(repeats):
        for name, term in terms.items():
            started = time.perf_counter()
            mx.eval(term.energy_forces(positions, systems["cell"]))
            times[name].append(1000.0 * (time.perf_counter() - started))
    return {
        name: dict(
            zip(("lower", "median", "upper"), np.percentile(values, (25, 50, 75)), strict=True)
        )
        for name, values in times.items()
    }


def frames_path(args: argparse.Namespace) -> Path:
    """Return the file that carries the frames from gate R6 to gate R7."""

    return args.output_dir / f"gate-r6-frames{'-smoke' if args.smoke else ''}.npz"


def run_r6(systems: Mapping[str, Any], args: argparse.Namespace, report: dict[str, Any]) -> None:
    """Run both parts of gate R6 and save the frames for gate R7."""

    divisor = 20 if args.smoke else 1
    digest = gate8.sha256(args.start_frame)
    if digest != START_FRAME_SHA256:
        raise SystemExit(f"{args.start_frame} is not the archived gate 8 frame")
    report["start_frame_sha256"] = digest
    with np.load(args.start_frame) as data:
        start = data["positions"], data["velocities"]
    entry, result = run_arm(
        systems,
        "dynamic",
        "equilibrate dynamic",
        start,
        gate8.md_config(EQUILIBRATION_STEPS // divisor, NVE_DT_PS),
        thermostat=LangevinThermostat(
            temperature=TEMPERATURE, friction=gate8.FRICTION_PER_PS, seed=EQUILIBRATION_SEED
        ),
    )
    report["equilibration"] = entry
    start = final_state(result)

    # Every second step is one frame, so consecutive frames are stride 2 of the gate.
    steps = WORK_STEPS // divisor
    entry, result = run_arm(
        systems,
        "dynamic",
        "work path",
        start,
        SimulationConfig(
            steps=steps,
            dt=WORK_DT_PS,
            kinetic_energy_scale=0.01,
            force_to_acceleration_scale=100.0,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
            sample_interval=2,
            diagnostic_interval=steps,
        ),
    )
    entry["measured"] = measure_work(systems, np.array(result.sampled_positions))
    report["work"] = entry
    del result
    gate8.release_memory()
    report["runs"], frames, sources = {}, [], []
    for arm in ("control", "dynamic"):

        def keep(event: Any, arm: str = arm) -> None:
            sampled = event.step > 0 and event.step % FRAME_PERIOD_STEPS == 0
            if event.event_type == "diagnostic" and sampled:
                frames.append(np.array(event.state.positions))
                sources.append(arm)

        entry, _ = run_arm(
            systems,
            arm,
            f"NVE {arm}",
            start,
            gate8.md_config(NVE_STEPS // divisor, NVE_DT_PS),
            reporters=(keep,),
        )
        gate8.analyze_nve(entry, blocks=5 if args.smoke else gate8.BLOCKS)
        report["runs"][arm] = entry
        gate8.release_memory()
    np.savez(frames_path(args), positions=np.array(frames), source=sources)
    report["frames_sha256"] = gate8.sha256(frames_path(args))
    report["ms_per_force_call"] = time_terms(systems, start[0], 10 if args.smoke else 100)
    report["gate"] = None if args.smoke else evaluate_r6(report["work"]["measured"], report["runs"])


def fp64_embedding(
    systems: Mapping[str, Any], frame: np.ndarray
) -> dict[str, tuple[float, np.ndarray]]:
    """Return ``dE`` and its forces on all atoms in FP64 for the static and dynamic arm.

    Nothing here comes from the runtime. The charges and their response come from the
    NumPy model oracle, the potentials from plain Ewald sums, and every force from central
    differences. The potential at one atom depends only on that atom and on the other
    group, so moving a whole group differentiates all of its atoms at once.
    """

    positions = np.asarray(frame, dtype=np.float64)
    lengths = systems["lengths"]
    classical = systems["classical_charges"]
    water = np.arange(SOLUTE.size, len(positions))
    molecule = positions[SOLUTE] - positions[SOLUTE[0]]
    # The gate frames keep the solute shorter than half the box, so images are unique.
    molecule -= lengths * np.round(molecule / lengths)

    def charges_at(moved: np.ndarray) -> np.ndarray:
        return tensornet2_resp_numpy_forward(*systems["oracle"], moved)[1][:, -1]

    def potential(moved: np.ndarray, targets: np.ndarray, charges: np.ndarray) -> np.ndarray:
        arguments = (moved, lengths, targets, charges, ALPHA)
        # The cutoff drops Gaussian weights below 1e-8.
        return direct_potential(*arguments) + reciprocal_potential(*arguments, cutoff=2.5)

    def field(targets: np.ndarray, charges: np.ndarray, step: float = 1.0e-4) -> np.ndarray:
        result = np.zeros((len(targets), 3))
        for axis in range(3):
            shift = np.zeros_like(positions)
            shift[targets, axis] = step
            ahead, behind = (
                potential(positions + sign * shift, targets, charges) for sign in (1.0, -1.0)
            )
            result[:, axis] = -(ahead - behind) / (2.0 * step)
        return result

    phi = potential(positions, SOLUTE, classical)
    solute_field = field(SOLUTE, classical)
    response = np.zeros_like(molecule)
    for index in np.ndindex(molecule.shape):
        shift = np.zeros_like(molecule)
        shift[index] = 1.0e-4
        change = charges_at(molecule + shift) - charges_at(molecule - shift)
        response[index] = -(change @ phi) / 2.0e-4
    results = {}
    for arm, charges in (
        ("static", systems["static_charges"]),
        ("dynamic", charges_at(molecule)),
    ):
        difference = charges - classical[SOLUTE]
        sources = np.zeros(len(positions))
        sources[SOLUTE] = difference
        forces = np.zeros_like(positions)
        forces[SOLUTE] = difference[:, None] * solute_field
        if arm == "dynamic":
            forces[SOLUTE] += response
        forces[water] = classical[water, None] * field(water, sources)
        results[arm] = float(difference @ phi), forces
    return results


def run_r7(systems: Mapping[str, Any], args: argparse.Namespace, report: dict[str, Any]) -> None:
    """Compare all arms on the same frames and check them against FP64 references."""

    path = frames_path(args)
    report["frames_sha256"] = gate8.sha256(path)
    with np.load(path) as data:
        frames, sources = data["positions"], data["source"]
    checked = range(0, len(frames), max(1, len(frames) // REFERENCE_FRAMES))
    embeddings: dict[int, dict[str, tuple[float, np.ndarray]]] = {}
    water = np.arange(SOLUTE.size, frames.shape[1])
    exact = {"control_is_mechanical": True, "same_model_energy": True, "total_is_sum": True}
    limits = {
        "fp64_energy_kj_mol": ENERGY_LIMIT_KJ_MOL,
        "fp64_solute_force_ev_angstrom": FORCE_LIMIT_EV_ANGSTROM,
        "fp64_water_force_ev_angstrom": FORCE_LIMIT_EV_ANGSTROM,
        "fixed_charge_energy_kj_mol": ENERGY_LIMIT_KJ_MOL,
        "fixed_charge_water_force_ev_angstrom": FORCE_LIMIT_EV_ANGSTROM,
        "net_force_ev_angstrom": FORCE_LIMIT_EV_ANGSTROM,
    }
    errors = dict.fromkeys(limits, 0.0)

    def record(name: str, difference: np.ndarray | float) -> None:
        scale = EV_TO_KJ_MOL_CODATA if name.endswith("ev_angstrom") else 1.0
        # The maximum of NumPy keeps a NaN, which then fails the limit.
        errors[name] = float(np.maximum(errors[name], np.abs(difference).max() / scale))

    charges = []
    energies: dict[str, list[float]] = {}
    forces: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for index, frame in enumerate(frames):
        q = model_charges(systems, frame)
        charges.append(q)
        results = {arm: evaluate(term, systems, frame) for arm, term in systems["arms"].items()}
        for arm, term in systems["direct"].items():
            results[f"{arm}_direct"] = evaluate(term, systems, frame)
        results["fixed"] = at_fixed_charges(systems, frame, q)
        mechanical = systems["adapter"].energy_forces(mx.array(frame), systems["cell"])
        control = results["control"]
        exact["control_is_mechanical"] &= bool(
            control[0] == mechanical[0].item()
            and np.array_equal(control[1], np.asarray(mechanical[1]))
            and control[2]["embedding"] == 0.0
        )
        for total, force, parts in results.values():
            exact["same_model_energy"] &= parts["model"] == control[2]["model"]
            exact["total_is_sum"] &= total == float(
                np.float32(parts["model"]) + np.float32(parts["embedding"])
            )
            record("net_force_ev_angstrom", np.sum(force.astype(np.float64), axis=0))
        # At equal charges dE must agree, and only the solute may feel the response.
        record(
            "fixed_charge_energy_kj_mol",
            results["fixed"][2]["embedding"] - results["dynamic"][2]["embedding"],
        )
        record(
            "fixed_charge_water_force_ev_angstrom",
            results["fixed"][1][water] - results["dynamic"][1][water],
        )
        if index in checked:
            embeddings[index] = {
                arm: (results[arm][2]["embedding"], results[arm][1].astype(np.float64) - control[1])
                for arm in ("static", "dynamic")
            }
        for name in ("static", "dynamic", "static_direct", "dynamic_direct"):
            energies.setdefault(name, []).append(results[name][2]["embedding"])
        for name, first, second in (
            ("static_minus_control", "static", "control"),
            ("dynamic_minus_control", "dynamic", "control"),
            ("dynamic_minus_static", "dynamic", "static"),
            ("charge_response_in_dynamic", "dynamic", "fixed"),
            ("static_full_minus_direct", "static", "static_direct"),
            ("dynamic_full_minus_direct", "dynamic", "dynamic_direct"),
        ):
            difference = results[first][1].astype(np.float64) - results[second][1]
            for region, atoms in (("solute", SOLUTE), ("water", water)):
                row = np.mean(difference[atoms] ** 2), np.abs(difference[atoms]).max()
                forces.setdefault((name, region, str(sources[index])), []).append(row)

    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        references = pool.map(lambda index: fp64_embedding(systems, frames[index]), checked)
        for index, reference in zip(checked, references, strict=True):
            for arm, (energy, embedding_forces) in embeddings[index].items():
                difference = embedding_forces - reference[arm][1]
                record("fp64_energy_kj_mol", energy - reference[arm][0])
                record("fp64_solute_force_ev_angstrom", difference[SOLUTE])
                record("fp64_water_force_ev_angstrom", difference[water])

    report["identities"] = exact
    report["errors"] = {
        name: {"largest": value, "limit": limits[name]} for name, value in errors.items()
    }
    report["fp64_frames"] = len(checked)
    passed = all(exact.values()) and all(errors[name] <= limits[name] for name in limits)
    report["gate"] = None if args.smoke else {"passed": bool(passed)}

    # The two runs sample different ensembles, so nothing is averaged over both.
    charge_rows = np.array(charges)
    report["largest_charge_sum_error_e"] = float(
        np.abs(charge_rows.astype(np.float64).sum(axis=1)).max()
    )
    names = [str(name) for name in np.asarray(systems["prepared"].atom_names)[SOLUTE]]
    series = {name: np.array(values) for name, values in energies.items()}
    series["dynamic_minus_static"] = series["dynamic"] - series["static"]
    for arm in ("static", "dynamic"):
        series[f"{arm}_full_minus_direct"] = series[arm] - series[f"{arm}_direct"]
    report["frames_of"] = {}
    for source in sorted({str(name) for name in sources}):
        mine = sources == source
        report["frames_of"][source] = {
            "frames": int(mine.sum()),
            "dE_kj_mol": {name: statistics(values[mine]) for name, values in series.items()},
            "force_difference_kj_mol_angstrom": {
                f"{name}_{region}": {
                    "rms": float(np.sqrt(np.mean([row[0] for row in rows]))),
                    "maximum": float(np.max([row[1] for row in rows])),
                }
                for (name, region, run), rows in forces.items()
                if run == source
            },
            "largest_charge_range_e": float(np.ptp(charge_rows[mine], axis=0).max()),
            "charges_e": [
                {
                    "atom": name,
                    "classical": float(systems["classical_charges"][atom]),
                    "static": float(systems["static_charges"][atom]),
                    "dynamic": statistics(charge_rows[mine, atom]),
                }
                for atom, name in enumerate(names)
            ],
        }
    report["raw_dE_kj_mol"] = {name: values.tolist() for name, values in series.items()}
    report["raw_charges_e"] = charge_rows.tolist()


def main() -> int:
    """Run one gate and return a nonzero status without a pass."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gate", choices=("r6", "r7"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-frame", type=Path, help="archived gate 8 frame, for r6")
    parser.add_argument("--model-dir", type=Path, default=RESP1_DIR)
    parser.add_argument("--smoke", action="store_true", help="shorten every stage")
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("the gates run on Metal")
    if args.gate == "r6" and args.start_frame is None:
        parser.error("r6 needs --start-frame")
    output = args.output_dir / f"gate-{args.gate}-report{'-smoke' if args.smoke else ''}.json"
    if output.exists():
        parser.error(f"{output} exists, choose another directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def stop(signum: int, frame: Any) -> None:
        raise GateTimeout

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(TIME_LIMIT_S)
    started = time.perf_counter()
    mx.set_default_device(mx.gpu)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "gate_name": args.gate.upper(),
        "status": "incomplete",
        "gate": None,
        "smoke": args.smoke,
        "time_limit_seconds": TIME_LIMIT_S,
        "alpha_per_angstrom": ALPHA,
        "neighbor_backend": gate8.BACKEND,
        "power_before": gate8.power_state(),
    }
    try:
        report["provenance"] = gate8.provenance(args.model_dir)
        with tempfile.TemporaryDirectory() as directory:
            systems = build_arms(Path(directory), args.model_dir)
        (run_r6 if args.gate == "r6" else run_r7)(systems, args, report)
        report["status"] = "complete"
    except GateTimeout:
        report["gate"] = None
        print(f"stopped after {TIME_LIMIT_S} s, incomplete", flush=True)
    finally:
        signal.alarm(0)
        report["power_after"] = gate8.power_state()
        report["total_wall_seconds"] = time.perf_counter() - started
        gate8.write_report(output, report)
    shown = ("status", "gate", "ms_per_force_call", "identities", "errors")
    print(json.dumps({name: report[name] for name in shown if name in report}, indent=1))
    print(f"{output} after {report['total_wall_seconds']:.0f} s", flush=True)
    return 0 if args.smoke or (report["gate"] or {}).get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
