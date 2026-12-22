"""Run gate 8 of the AceFF-2.0 explicit-water plan on Metal.

The script equilibrates alanine dipeptide in 749 waters at 300 K, then runs four
20 ps NVE trajectories from one shared frame, one after another. It checks the
drift and fluctuation of the total energy against the limits locked in
``docs/mlmm-explicit-water.md`` and writes one JSON report with every recorded
energy.

    uv run python scripts/run_mlmm_gate8_nve.py --output results/mlmm-gate8/report.json

``--smoke`` shortens every stage to test the script. Its report has no verdict.
"""

from __future__ import annotations

import os

# MLX reads this once, so it must be set before the first MLX import.
os.environ["MLX_ENABLE_TF32"] = "0"

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from mlx_atomistic.artifacts import (  # noqa: E402
    build_mlx_system_from_artifact,
    load_prepared_mlx_artifact,
)
from mlx_atomistic.benchmarks.dft_runtime_contract import collect_host_provenance  # noqa: E402
from mlx_atomistic.constraints import SettleWaterConstraints  # noqa: E402
from mlx_atomistic.md import (  # noqa: E402
    LangevinThermostat,
    SimulationConfig,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.mlip_weights import load_mlip_safetensors_package  # noqa: E402
from mlx_atomistic.mlmm import (  # noqa: E402
    AceFFSoluteForceTerm,
    require_solute_within_cutoff,
)
from mlx_atomistic.neighbors import NeighborListManager  # noqa: E402
from mlx_atomistic.prep.io import save_prepared_system  # noqa: E402
from mlx_atomistic.prep.mlmm import strip_solute_internal_terms  # noqa: E402
from mlx_atomistic.prep.runner import configure_prepared_pme, initialize_velocities  # noqa: E402
from mlx_atomistic.prep.topology_import import import_amber_prmtop  # noqa: E402
from mlx_atomistic.tensornet2 import (  # noqa: E402
    EV_TO_KJ_MOL_CODATA,
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
)
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
PRMTOP = REPO_ROOT / "tests" / "fixtures" / "amber" / "alanine-dipeptide-explicit.prmtop"
INPCRD = PRMTOP.with_suffix(".inpcrd")
ACEFF2_DIR = REPO_ROOT / "results" / "models" / "aceff_2_0" / "mlx-fp32"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "mlmm-gate8" / "report.json"

SCHEMA = "mlx-atomistic.mlmm-gate8-nve.v1"
SOLUTE = np.arange(22)
ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8}
REAL_CUTOFF = 12.0
SKIN = 1.5
ALPHA = 0.28
MESH = (48, 48, 48)
ORDER = 5
# The first choice of the production runner for this kind of system.
BACKEND = "mlx_interaction32"

TEMPERATURE = 300.0
FRICTION_PER_PS = 1.0
VELOCITY_SEED = 20261221
CLASSICAL_SEED = 20261222
HYBRID_SEED = 20261223
FLOOR_SEED = 20261224
EQUILIBRATION_DT_PS = 0.0005
CLASSICAL_EQUILIBRATION_STEPS = 40_000
HYBRID_EQUILIBRATION_STEPS = 20_000
SAMPLE_PERIOD_PS = 0.005

# Locked limits of gate 8.
ISOLATED_SLOPE_LIMIT = 0.02
HYBRID_SLOPE_FLOOR = 0.05
HYBRID_SLOPE_CEILING = 0.1
FLUCTUATION_RATIO_RANGE = (3.0, 4.5)
# Block count for standard errors, fixed before the first run.
BLOCKS = 20


@dataclass(frozen=True)
class RunPlan:
    """One NVE trajectory of gate 8."""

    name: str
    system: str
    dt_ps: float
    steps: int


RUNS = (
    RunPlan("isolated_solute_0.5fs", "isolated", 0.0005, 40_000),
    RunPlan("classical_0.5fs", "classical", 0.0005, 40_000),
    RunPlan("hybrid_0.5fs", "hybrid", 0.0005, 40_000),
    RunPlan("hybrid_0.25fs", "hybrid", 0.00025, 80_000),
)


# Analysis. These functions use NumPy only.


def fit_drift(
    time_ps: Sequence[float], energy: Sequence[float], *, blocks: int = BLOCKS
) -> dict[str, float]:
    """Fit a line to an energy series and measure the scatter around it.

    Successive energies are correlated, so the ordinary error of the slope is too
    small. The standard error here comes from the scatter of block averages around
    the fitted line.

    Args:
        time_ps: Sample times.
        energy: Total energy at each time in kJ/mol.
        blocks: Number of contiguous blocks.

    Returns:
        Slope and its block standard error in kJ/mol/ps, and the root mean square
        of the detrended energy in kJ/mol.
    """

    times = np.asarray(time_ps, dtype=np.float64)
    values = np.asarray(energy, dtype=np.float64)
    if times.shape != values.shape or times.ndim != 1:
        raise ValueError("time_ps and energy must be vectors of equal length")
    if blocks < 3 or times.size < 2 * blocks:
        raise ValueError(f"{times.size} samples cannot fill {blocks} blocks")
    centered = times - times.mean()
    slope = float(centered @ (values - values.mean()) / (centered @ centered))
    residual = values - values.mean() - slope * centered
    block_times = np.array([block.mean() for block in np.array_split(centered, blocks)])
    block_means = np.array([block.mean() for block in np.array_split(residual, blocks)])
    spread = block_times - block_times.mean()
    block_slope = spread @ block_means / (spread @ spread)
    scatter = block_means - block_means.mean() - block_slope * spread
    variance = scatter @ scatter / (blocks - 2)
    return {
        "slope_kj_mol_ps": slope,
        "block_standard_error_kj_mol_ps": float(np.sqrt(variance / (spread @ spread))),
        "detrended_rms_kj_mol": float(np.sqrt(np.mean(residual**2))),
    }


def evaluate_gate(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compare the four analyzed runs with the locked limits of gate 8.

    Args:
        runs: Report entry of each run, keyed by its name in `RUNS`.

    Returns:
        Each measured value with its limit and result. ``passed`` needs all four.
    """

    isolated, classical, hybrid, hybrid_half = (runs[plan.name]["drift"] for plan in RUNS)
    finite = {name: bool(run["all_finite"]) for name, run in runs.items()}
    extents = {name: float(run["max_solute_extent_angstrom"]) for name, run in runs.items()}
    inside = {name: extent < REAL_CUTOFF for name, extent in extents.items()}
    isolated_slope = abs(isolated["slope_kj_mol_ps"])
    classical_slope = abs(classical["slope_kj_mol_ps"])
    classical_error = classical["block_standard_error_kj_mol_ps"]
    hybrid_slope = abs(hybrid["slope_kj_mol_ps"])
    baseline_limit = max(2.0 * classical_slope, 2.0 * classical_error, HYBRID_SLOPE_FLOOR)
    fluctuations = (hybrid["detrended_rms_kj_mol"], hybrid_half["detrended_rms_kj_mol"])
    ratio = fluctuations[0] / fluctuations[1] if fluctuations[1] > 0.0 else float("nan")
    low, high = FLUCTUATION_RATIO_RANGE
    checks = {
        "finite_and_inside_cutoff": {
            "all_finite": finite,
            "max_solute_extent_angstrom": extents,
            "limit_angstrom": REAL_CUTOFF,
            "passed": all(finite.values()) and all(inside.values()),
        },
        "isolated_solute_drift": {
            "abs_slope_kj_mol_ps": isolated_slope,
            "limit_kj_mol_ps": ISOLATED_SLOPE_LIMIT,
            "passed": bool(isolated_slope <= ISOLATED_SLOPE_LIMIT),
        },
        "hybrid_drift": {
            "abs_slope_kj_mol_ps": hybrid_slope,
            "block_standard_error_kj_mol_ps": hybrid["block_standard_error_kj_mol_ps"],
            "classical_abs_slope_kj_mol_ps": classical_slope,
            "classical_block_standard_error_kj_mol_ps": classical_error,
            "baseline_limit_kj_mol_ps": baseline_limit,
            "ceiling_kj_mol_ps": HYBRID_SLOPE_CEILING,
            "passed": bool(
                hybrid_slope <= baseline_limit and hybrid_slope <= HYBRID_SLOPE_CEILING
            ),
        },
        "integration_order": {
            "detrended_rms_kj_mol": {"0.5fs": fluctuations[0], "0.25fs": fluctuations[1]},
            "ratio": ratio,
            "range": [low, high],
            "passed": bool(low <= ratio <= high),
        },
    }
    return {"checks": checks, "passed": all(check["passed"] for check in checks.values())}


def remove_rounding_floor(fluctuation: float, half_step: float, floor: float) -> float | None:
    """Return the fluctuation ratio after subtracting a floor in quadrature.

    Args:
        fluctuation: Detrended energy fluctuation at the full time step.
        half_step: Detrended energy fluctuation at half the time step.
        floor: Independent noise present in both.

    Returns:
        The corrected ratio, or None when the floor explains the smaller value.
    """

    full, half = fluctuation**2 - floor**2, half_step**2 - floor**2
    return float(np.sqrt(full / half)) if full > 0.0 and half > 0.0 else None


# Setup and simulation.


class CutoffTruncation:
    """Measure the energy steps caused by the unswitched Lennard-Jones cutoff.

    The force is zero beyond the cutoff but the energy is not zero just inside it.
    Each pair that crosses the cutoff therefore changes the total energy by its
    potential at the cutoff, without any force doing work. This sum tracks those
    steps. It is reported beside the total energy and never changes a gate value.
    """

    def __init__(self, sigma: np.ndarray, epsilon: np.ndarray, lengths: np.ndarray) -> None:
        """Tabulate each pair potential at the cutoff.

        Args:
            sigma: Lennard-Jones radius of each atom in Angstrom.
            epsilon: Lennard-Jones well depth of each atom in kJ/mol.
            lengths: Orthorhombic box edges in Angstrom.
        """

        atoms = np.flatnonzero(np.asarray(epsilon) > 0.0)
        radii = np.asarray(sigma, dtype=np.float64)[atoms]
        depths = np.asarray(epsilon, dtype=np.float64)[atoms]
        sixth = (0.5 * (radii[:, None] + radii[None]) / REAL_CUTOFF) ** 6
        table = 4.0 * np.sqrt(depths[:, None] * depths[None]) * (sixth**2 - sixth)
        # Solute pairs are excluded and always inside the cutoff.
        solute = np.isin(atoms, SOLUTE)
        table[np.ix_(solute, solute)] = 0.0
        np.fill_diagonal(table, 0.0)
        self._atoms = mx.array(atoms.astype(np.int32))
        self._table = mx.array((0.5 * table).astype(np.float32))
        self._lengths = mx.array(np.asarray(lengths, dtype=np.float32))

    def __call__(self, positions: mx.array) -> float:
        """Return the summed cutoff potential of all pairs inside the cutoff."""

        local = positions[self._atoms]
        delta = local[:, None] - local[None]
        delta = delta - self._lengths * mx.round(delta / self._lengths)
        inside = mx.sum(delta * delta, axis=-1) < REAL_CUTOFF**2
        return float(mx.sum(mx.sum(mx.where(inside, self._table, 0.0), axis=1)).item())


class Recorder:
    """Collect the energies and the solute extent at every diagnostic step."""

    def __init__(self, label: str, plan_steps: int, dt_ps: float, extent, truncation) -> None:
        """Bind the per-frame measurements of one trajectory.

        Args:
            label: Name printed with the progress lines.
            plan_steps: Total number of steps.
            dt_ps: Time step in ps.
            extent: Function from NumPy positions to the largest solute distance.
            truncation: Optional `CutoffTruncation`.
        """

        self.label = label
        self.steps = plan_steps
        self.dt_ps = dt_ps
        self.extent = extent
        self.truncation = truncation
        self.all_finite = True
        self.series: dict[str, list[float]] = {}
        self._started = time.perf_counter()
        self._next_report = 0

    def __call__(self, event) -> None:
        """Record one diagnostic event from the MD loop."""

        if event.event_type != "diagnostic":
            return
        positions = np.asarray(event.state.positions)
        finite = np.isfinite(positions).all() and np.isfinite(event.state.velocities).all()
        terms = {name: float(value.item()) for name, value in event.energy_by_term.items()}
        kinetic = float(event.kinetic_energy.item())
        # The named terms include both totals and their parts, so never add them up.
        potential = float(event.potential_energy.item())
        row = {
            "time_ps": event.step * self.dt_ps,
            "total_energy_kj_mol": potential + kinetic,
            "potential_energy_kj_mol": potential,
            "kinetic_energy_kj_mol": kinetic,
            "temperature_k": float(event.temperature.item()),
            "solute_extent_angstrom": self.extent(positions),
            "constraint_max_error_angstrom": float(event.constraint_max_error.item()),
        }
        row.update({f"energy_{name}_kj_mol": value for name, value in terms.items()})
        if self.truncation is not None:
            row["cutoff_truncation_kj_mol"] = self.truncation(event.state.positions)
        self.all_finite &= bool(finite and np.isfinite(list(row.values())).all())
        for name, value in row.items():
            self.series.setdefault(name, []).append(value)
        if event.step >= self._next_report:
            self._next_report += max(1, self.steps // 10)
            print(
                f"[{self.label}] {row['time_ps']:7.3f} ps  "
                f"E {row['total_energy_kj_mol']:.3f} kJ/mol  "
                f"T {row['temperature_k']:.1f} K  "
                f"{time.perf_counter() - self._started:.0f} s",
                flush=True,
            )


def build_systems(directory: Path, model_dir: Path) -> dict[str, Any]:
    """Build the classical, hybrid and isolated systems of the plan.

    Args:
        directory: Empty directory for the prepared artifacts.
        model_dir: Converted AceFF-2.0 weights.

    Returns:
        Runtime inputs shared by all stages.
    """

    full = configure_prepared_pme(
        import_amber_prmtop(prmtop_path=PRMTOP, coords_path=INPCRD),
        cutoff=REAL_CUTOFF,
        alpha=ALPHA,
        grid_shape=MESH,
        interpolation_order=ORDER,
    )
    protocol = dict(full.metadata.protocol_metadata)
    protocol["nonbonded"] = {**protocol["nonbonded"], "dispersion_correction": True}
    full = replace(full, metadata=replace(full.metadata, protocol_metadata=protocol))
    stripped = strip_solute_internal_terms(full, SOLUTE)

    package = load_mlip_safetensors_package(model_dir)
    config = TensorNet2Config.from_mapping(package.config)
    weights = TensorNet2Weights.from_state_dict(package.weights, config)
    built = {}
    for name, prepared in (("classical", full), ("hybrid", stripped)):
        save_prepared_system(prepared, directory / name)
        artifact = load_prepared_mlx_artifact(directory / name, require_production=True)
        system, terms, constraints = build_mlx_system_from_artifact(artifact)
        # Without a bound plan the nonbonded term leaves its fast Metal route.
        terms = [
            term.bind_pme_plan(system.cell) if term.name == "nonbonded" else term
            for term in terms
        ]
        if name == "hybrid":
            adapter = AceFFSoluteForceTerm.from_artifact(artifact, weights, config)
            terms.append(adapter)
            bonds = artifact.metadata["protocol_metadata"]["mlmm"]["solute_bonds"]
        built[name] = {"terms": tuple(terms), "constraints": constraints, "cell": system.cell}
    # The solute is flexible in every run. Stripping leaves the rigid water only, so
    # the classical run uses those constraints too.
    water = built["hybrid"]["constraints"]
    if not isinstance(water, SettleWaterConstraints):
        raise RuntimeError("the stripped system must constrain rigid water only")
    built["classical"]["constraints"] = water
    symbols = np.asarray(full.symbols)[SOLUTE]
    isolated = AceFFForceTerm(
        weights,
        config,
        np.array([ATOMIC_NUMBERS[str(symbol)] for symbol in symbols]),
        coulomb_cutoff=None,
        remove_ref_energy=True,
        energy_scale=EV_TO_KJ_MOL_CODATA,
    )
    masses = np.asarray(full.masses, dtype=np.float32)
    built["isolated"] = {"terms": (isolated,), "constraints": None, "cell": None}
    lengths = np.asarray(built["hybrid"]["cell"].lengths, dtype=np.float64)
    return {
        "built": built,
        "adapter": adapter,
        "prepared": full,
        "masses": masses,
        "lengths": lengths,
        "solute_bonds": np.asarray(bonds),
        "truncation": CutoffTruncation(full.sigma, full.epsilon, lengths),
    }


def md_config(steps: int, dt_ps: float) -> SimulationConfig:
    """Return the locked MD settings with a diagnostic step every 5 fs."""

    return SimulationConfig(
        steps=steps,
        dt=dt_ps,
        kinetic_energy_scale=0.01,
        force_to_acceleration_scale=100.0,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        pressure_diagnostics=False,
        sample_interval=max(steps, 1),
        diagnostic_interval=round(SAMPLE_PERIOD_PS / dt_ps),
        retain_sampled_frames=False,
    )


def neighbor_manager(built: Mapping[str, Any]) -> NeighborListManager | None:
    """Return a fresh neighbor list manager, or None for the isolated solute."""

    if built["cell"] is None:
        return None
    (nonbonded,) = [term for term in built["terms"] if term.name == "nonbonded"]
    return NeighborListManager(
        built["cell"],
        cutoff=REAL_CUTOFF,
        skin=SKIN,
        backend=BACKEND,
        interaction32_exclusion_pairs=nonbonded._aligned_lj_exclusion_pairs,
        interaction32_one_four_pairs=nonbonded._aligned_lj_one_four_pairs,
    )


def run_stage(
    systems: Mapping[str, Any],
    kind: str,
    label: str,
    positions,
    velocities,
    *,
    steps: int,
    dt_ps: float,
    thermostat: LangevinThermostat | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run one trajectory and record its energies, time and memory.

    Args:
        systems: Result of `build_systems`.
        kind: ``classical``, ``hybrid`` or ``isolated``.
        label: Name printed with the progress lines.
        positions: Initial coordinates in Angstrom.
        velocities: Initial velocities in Angstrom/ps.
        steps: Number of steps.
        dt_ps: Time step in ps.
        thermostat: Thermostat for equilibration. None runs NVE.

    Returns:
        The report entry and the final positions and velocities.
    """

    built = systems["built"][kind]
    masses = systems["masses"] if built["cell"] is not None else systems["masses"][SOLUTE]
    extent = _isolated_extent if built["cell"] is None else _periodic_extent(systems)
    truncation = None if built["cell"] is None else systems["truncation"]
    recorder = Recorder(label, steps, dt_ps, extent, truncation)
    release_memory()
    mx.reset_peak_memory()
    active_before = mx.get_active_memory()
    power = power_state()
    arguments = {
        "masses": masses,
        "cell": built["cell"],
        "force_terms": built["terms"],
        "constraints": built["constraints"],
        "neighbor_manager": neighbor_manager(built),
        "config": md_config(steps, dt_ps),
        "reporters": recorder,
    }
    started = time.perf_counter()
    if thermostat is None:
        result = simulate_nve(positions, velocities, **arguments)
    else:
        result = simulate_nvt(positions, velocities, thermostat=thermostat, **arguments)
    mx.eval(result.final_state.positions, result.final_state.velocities)
    wall = time.perf_counter() - started
    final = (
        np.array(result.final_state.positions),
        np.array(result.final_state.velocities),
    )
    neighbor_report = result.nonbonded_report
    peak = mx.get_peak_memory()
    active_end = mx.get_active_memory()
    del result, arguments
    release_memory()
    series = recorder.series
    entry = {
        "system": kind,
        "ensemble": "NVE" if thermostat is None else "NVT",
        "atom_count": int(masses.shape[0]),
        "dt_fs": dt_ps * 1000.0,
        "steps": steps,
        "length_ps": steps * dt_ps,
        "wall_seconds": wall,
        "ms_per_step": 1000.0 * wall / steps,
        "neighbor": {
            name: neighbor_report[name]
            for name in ("backend", "representation_kind", "rebuild_count", "fallback_reason")
        },
        "memory_bytes": {
            "active_before": active_before,
            "peak": peak,
            "active_at_end": active_end,
            "active_after_release": mx.get_active_memory(),
            "cache_after_release": mx.get_cache_memory(),
        },
        "power": {"before": power, "after": power_state()},
        "all_finite": bool(recorder.all_finite and all(np.isfinite(x).all() for x in final)),
        "max_solute_extent_angstrom": max(series["solute_extent_angstrom"]),
        "max_constraint_error_angstrom": max(series["constraint_max_error_angstrom"]),
        "mean_temperature_k": float(np.mean(series["temperature_k"])),
        "series": series,
    }
    return entry, *final


def analyze_nve(entry: dict[str, Any], *, blocks: int = BLOCKS) -> None:
    """Add the drift fit, and the same fit without the cutoff steps, to a run."""

    series = entry["series"]
    times = series["time_ps"]
    total = np.asarray(series["total_energy_kj_mol"])
    entry["drift"] = fit_drift(times, total, blocks=blocks)
    if "cutoff_truncation_kj_mol" in series:
        steps = np.asarray(series["cutoff_truncation_kj_mol"])
        entry["cutoff_truncation_rms_kj_mol"] = fit_drift(times, steps, blocks=blocks)[
            "detrended_rms_kj_mol"
        ]
        entry["drift_without_cutoff_steps"] = fit_drift(times, total - steps, blocks=blocks)


def measure_rounding_floor(
    systems: Mapping[str, Any], frames: Mapping[str, np.ndarray], *, shifts: int
) -> dict[str, Any]:
    """Measure the FP32 scatter of the hybrid potential energy.

    Moving every atom by whole PME mesh cells does not change the exact energy. The
    spread over random shifts is therefore rounding in the coordinates, the pair
    sum and the mesh. Repeating one evaluation shows the part from thread order.

    Args:
        systems: Result of `build_systems`.
        frames: Named coordinates in Angstrom.
        shifts: Number of random shifts for each frame.

    Returns:
        Standard deviations in kJ/mol for each frame and their root mean square.
    """

    rng = np.random.default_rng(FLOOR_SEED)
    built, lengths = systems["built"]["hybrid"], systems["lengths"]
    spacing = lengths / np.asarray(MESH)
    zeros = mx.zeros((systems["masses"].shape[0], 3))

    def energy(positions: np.ndarray) -> float:
        # Zero steps evaluate the energy by the same route as an MD diagnostic.
        result = simulate_nve(
            mx.array(positions.astype(np.float32)),
            zeros,
            masses=systems["masses"],
            cell=built["cell"],
            force_terms=built["terms"],
            neighbor_manager=neighbor_manager(built),
            config=md_config(0, EQUILIBRATION_DT_PS),
        )
        return float(result.potential_energy[0].item())

    report: dict[str, Any] = {"shifts_per_frame": shifts, "frames": {}}
    for name, positions in frames.items():
        exact = np.asarray(positions, dtype=np.float64)
        moved = [
            energy(np.mod(exact + rng.integers(0, MESH) * spacing, lengths))
            for _ in range(shifts)
        ]
        repeated = [energy(exact) for _ in range(shifts)]
        report["frames"][name] = {
            "mesh_shift_std_kj_mol": float(np.std(moved, ddof=1)),
            "repeated_evaluation_std_kj_mol": float(np.std(repeated, ddof=1)),
        }
    spreads = [frame["mesh_shift_std_kj_mol"] for frame in report["frames"].values()]
    report["energy_std_kj_mol"] = float(np.sqrt(np.mean(np.square(spreads))))
    return report


def _periodic_extent(systems: Mapping[str, Any]):
    def extent(positions: np.ndarray) -> float:
        return require_solute_within_cutoff(
            positions,
            SOLUTE,
            systems["solute_bonds"],
            cell_lengths=systems["lengths"],
            real_cutoff=REAL_CUTOFF,
        )

    return extent


def _isolated_extent(positions: np.ndarray) -> float:
    molecule = np.asarray(positions, dtype=np.float64)
    return float(np.linalg.norm(molecule[:, None] - molecule[None], axis=-1).max())


def release_memory() -> None:
    """Free unreferenced MLX arrays and the allocator cache."""

    gc.collect()
    mx.clear_cache()


# Provenance.


def command_output(*command: str) -> str:
    """Return the output of a read-only command, or an empty string if it fails."""

    completed = subprocess.run(
        command, cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=30
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def power_state() -> dict[str, str]:
    """Return the power source and the active power mode of macOS."""

    source = command_output("pmset", "-g", "batt").splitlines()
    settings = command_output("pmset", "-g").splitlines()
    modes = [line.split()[-1] for line in settings if "powermode" in line]
    return {
        "source": source[0] if source else "",
        "powermode": modes[0] if modes else "",
        "thermal_pressure": command_output("sysctl", "-n", "kern.thermal_pressure"),
    }


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(model_dir: Path) -> dict[str, Any]:
    """Return the host, the source state and the digest of every input."""

    changed = command_output("git", "ls-files", "-m", "-o", "--exclude-standard").splitlines()
    return {
        "evidence": "project-derived",
        "command": sys.argv,
        "host": collect_host_provenance(),
        "device": {"default": str(mx.default_device()), **mx.device_info()},
        "mlx_version": mx.__version__,
        "mlx_enable_tf32": os.environ["MLX_ENABLE_TF32"],
        "git_commit": command_output("git", "rev-parse", "HEAD"),
        "uncommitted_sha256": {
            name: sha256(REPO_ROOT / name) for name in changed if (REPO_ROOT / name).is_file()
        },
        "input_sha256": {path.name: sha256(path) for path in (PRMTOP, INPCRD)},
        "model_sha256": {
            path.name: sha256(path) for path in sorted(model_dir.iterdir()) if path.is_file()
        },
    }


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    """Write the report so that an interrupted run never leaves a partial file."""

    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    """Run the protocol and return a nonzero status when a limit is missed."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=ACEFF2_DIR)
    parser.add_argument("--smoke", action="store_true", help="shorten every stage by 100 times")
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("gate 8 runs on Metal")
    if args.output.exists():
        parser.error(f"{args.output} exists, choose another path")
    mx.set_default_device(mx.gpu)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    divisor, blocks = (100, 5) if args.smoke else (1, BLOCKS)

    started = datetime.now(UTC)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "running",
        "smoke": args.smoke,
        "started_utc": started.isoformat(),
        "provenance": provenance(args.model_dir),
        "protocol": {
            "solute_atoms": SOLUTE.tolist(),
            "real_cutoff_angstrom": REAL_CUTOFF,
            "skin_angstrom": SKIN,
            "pme_alpha_per_angstrom": ALPHA,
            "pme_mesh": list(MESH),
            "pme_order": ORDER,
            "pme_plan_bound": True,
            "neighbor_backend": BACKEND,
            "kinetic_energy_scale": 0.01,
            "force_to_acceleration_scale": 100.0,
            "boltzmann_constant_kj_mol_k": BOLTZMANN_CONSTANT_KJ_MOL_K,
            "pressure_diagnostics": False,
            "water_constraints": "SETTLE",
            "solute_constraints": None,
            "hydrogen_mass_repartitioning": False,
            "aceff_coulomb_cutoff": None,
            "aceff_remove_ref_energy": True,
            "temperature_k": TEMPERATURE,
            "langevin_friction_per_ps": FRICTION_PER_PS,
            "seeds": {
                "velocities": VELOCITY_SEED,
                "classical_equilibration": CLASSICAL_SEED,
                "hybrid_equilibration": HYBRID_SEED,
                "rounding_floor": FLOOR_SEED,
            },
            "sample_period_ps": SAMPLE_PERIOD_PS,
            "standard_error_blocks": blocks,
        },
        "equilibration": {},
        "runs": {},
    }
    with tempfile.TemporaryDirectory() as directory:
        systems = build_systems(Path(directory), args.model_dir)
    prepared, masses = systems["prepared"], systems["masses"]
    report["protocol"]["box_angstrom"] = systems["lengths"].tolist()

    positions = np.asarray(prepared.positions, dtype=np.float32)
    velocities = initialize_velocities(
        prepared,
        masses,
        temperature=TEMPERATURE,
        seed=VELOCITY_SEED,
        kinetic_energy_scale=0.01,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    )
    for kind, steps, seed in (
        ("classical", CLASSICAL_EQUILIBRATION_STEPS, CLASSICAL_SEED),
        ("hybrid", HYBRID_EQUILIBRATION_STEPS, HYBRID_SEED),
    ):
        entry, positions, velocities = run_stage(
            systems,
            kind,
            f"equilibrate {kind}",
            positions,
            velocities,
            steps=steps // divisor,
            dt_ps=EQUILIBRATION_DT_PS,
            thermostat=LangevinThermostat(
                temperature=TEMPERATURE, friction=FRICTION_PER_PS, seed=seed
            ),
        )
        half = len(entry["series"]["temperature_k"]) // 2
        entry["second_half"] = {
            "mean_temperature_k": float(np.mean(entry["series"]["temperature_k"][half:])),
            "mean_potential_energy_kj_mol": float(
                np.mean(entry["series"]["potential_energy_kj_mol"][half:])
            ),
        }
        report["equilibration"][kind] = entry
        write_report(args.output, report)

    frame = args.output.with_name(f"{args.output.stem}-start-frame.npz")
    np.savez(frame, positions=positions, velocities=velocities, box=systems["lengths"])
    report["start_frame"] = {"file": frame.name, "sha256": sha256(frame)}
    # The isolated solute gets the coordinates that AceFF sees in the hybrid run.
    adapter = systems["adapter"]
    molecule = np.array(
        adapter._unwrapped_solute(mx.array(positions), mx.array(systems["lengths"], mx.float32))
    )
    starts = {
        "isolated": (molecule, velocities[SOLUTE]),
        "classical": (positions, velocities),
        "hybrid": (positions, velocities),
    }
    floor_frames = {"start": positions}
    for plan in RUNS:
        entry, final_positions, _ = run_stage(
            systems,
            plan.system,
            plan.name,
            *starts[plan.system],
            steps=plan.steps // divisor,
            dt_ps=plan.dt_ps,
        )
        analyze_nve(entry, blocks=blocks)
        report["runs"][plan.name] = entry
        if plan.system == "hybrid":
            floor_frames[f"end of {plan.name}"] = final_positions
        write_report(args.output, report)
        print(f"[{plan.name}] {json.dumps(entry['drift'])}", flush=True)

    floor = measure_rounding_floor(systems, floor_frames, shifts=8 if args.smoke else 64)
    report["rounding_floor"] = floor
    full, half = (report["runs"][plan.name] for plan in RUNS[2:])
    diagnostics: dict[str, float | None] = {
        "ratio_without_cutoff_steps": full["drift_without_cutoff_steps"]["detrended_rms_kj_mol"]
        / half["drift_without_cutoff_steps"]["detrended_rms_kj_mol"]
    }
    for name, key in (
        ("ratio_without_floor", "drift"),
        ("ratio_without_cutoff_steps_and_floor", "drift_without_cutoff_steps"),
    ):
        diagnostics[name] = remove_rounding_floor(
            full[key]["detrended_rms_kj_mol"],
            half[key]["detrended_rms_kj_mol"],
            floor["energy_std_kj_mol"],
        )
    report["fluctuation_diagnostics"] = diagnostics
    # A shortened run says nothing about the gate.
    report["gate"] = None if args.smoke else evaluate_gate(report["runs"])
    report["status"] = "complete"
    report["finished_utc"] = datetime.now(UTC).isoformat()
    report["total_wall_seconds"] = (datetime.now(UTC) - started).total_seconds()
    write_report(args.output, report)
    print(json.dumps({key: report[key] for key in ("gate", "rounding_floor")}, indent=1))
    print(json.dumps(diagnostics), flush=True)
    return 0 if args.smoke or report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
