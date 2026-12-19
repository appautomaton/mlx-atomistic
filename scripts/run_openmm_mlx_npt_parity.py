"""Run a short OpenMM-vs-MLX NPT volume sanity check on the AMBER fixture."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from openmm_mlx_parity import (
    DEFAULT_AMBER_FIXTURE,
    PMEParityConfig,
    _pme_config_payload,
    _pme_readiness,
    _with_pme_artifact_settings,
    default_amber_fixture_paths,
)

from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    SimulationConfig,
    simulate_npt,
)
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.runner import initialize_velocities
from mlx_atomistic.prep.schema import PreparedSystem
from mlx_atomistic.prep.topology_import import import_amber_prmtop
from mlx_atomistic.units import ATM_TO_KJ_PER_MOL_ANGSTROM3

REPORT_NAME = "openmm_mlx_npt_parity_report.json"
CENTER_OF_MASS_MOTION_INTERVAL = 1
OPENMM_PME_ORDER = 5
USE_DISPERSION_CORRECTION = True
# OpenMM MonteCarloBarostatImpl starts with a uniform proposal over ±1% of the volume.
INITIAL_VOLUME_FRACTION = 0.01


class _ProtocolMismatch(ValueError):
    """The reference and runtime would simulate different systems."""


@dataclass(frozen=True)
class NPTParityReport:
    """Machine-readable short NPT comparison."""

    status: str
    fixture: str
    atom_count: int
    prepared_dir: str
    prmtop_path: str
    coords_path: str
    steps: int
    seed: int
    friction_per_ps: float
    dt_ps: float
    temperature_K: float
    pressure_atm: float
    center_of_mass_motion_interval: int
    openmm_platform: str | None
    pme_config: dict[str, Any]
    pme_readiness: dict[str, Any] | None
    openmm_initial_volume_angstrom3: float | None
    openmm_final_volume_angstrom3: float | None
    mlx_initial_volume_angstrom3: float | None
    mlx_final_volume_angstrom3: float | None
    openmm_volume_ratio: float | None
    mlx_volume_ratio: float | None
    volume_ratio_abs_delta: float | None
    mlx_barostat_attempts: int
    mlx_barostat_accepted: int
    volume_ratio_tolerance: float
    passed: bool
    initial_volume_fraction: float = INITIAL_VOLUME_FRACTION
    dispersion_correction: bool = USE_DISPERSION_CORRECTION
    molecule_count: int | None = None
    constraint_count: int | None = None
    blockers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["blockers"] = list(self.blockers)
        return payload


def main() -> None:
    args = _parse_args()
    prmtop_path, coords_path = _fixture_paths(args)
    report = run_npt_parity(
        prmtop_path=prmtop_path,
        coords_path=coords_path,
        out_dir=args.out,
        fixture=args.fixture,
        platform_name=args.platform,
        steps=args.steps,
        dt_ps=args.dt,
        temperature_K=args.temperature,
        pressure_atm=args.pressure_atm,
        friction_per_ps=args.friction,
        seed=args.seed,
        volume_ratio_tolerance=args.volume_ratio_tolerance,
        pme_config=_pme_config(args),
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    if report.status == "blocked":
        raise SystemExit(2)
    if not report.passed:
        raise SystemExit(1)


def run_npt_parity(
    *,
    prmtop_path: str | Path,
    coords_path: str | Path,
    out_dir: str | Path,
    fixture: str = DEFAULT_AMBER_FIXTURE,
    platform_name: str = "Reference",
    steps: int = 10,
    dt_ps: float = 0.001,
    temperature_K: float = 300.0,
    pressure_atm: float = 1.0,
    friction_per_ps: float = 1.0,
    seed: int = 7,
    volume_ratio_tolerance: float = 0.25,
    pme_config: PMEParityConfig | None = None,
) -> NPTParityReport:
    """Compare short-run volume behavior for the same periodic AMBER fixture."""

    if pme_config is None:
        pme_config = PMEParityConfig(assignment_order=OPENMM_PME_ORDER)
    prmtop = Path(prmtop_path)
    coords = Path(coords_path)
    out = Path(out_dir)
    prepared_dir = out / "prepared"
    out.mkdir(parents=True, exist_ok=True)
    blocked = partial(
        _blocked_report,
        fixture=fixture,
        prmtop_path=prmtop,
        coords_path=coords,
        prepared_dir=prepared_dir,
        steps=steps,
        seed=seed,
        friction_per_ps=friction_per_ps,
        dt_ps=dt_ps,
        temperature_K=temperature_K,
        pressure_atm=pressure_atm,
        pme_config=pme_config,
        volume_ratio_tolerance=volume_ratio_tolerance,
    )
    if not prmtop.exists():
        return blocked(blocker=f"missing AMBER prmtop: {prmtop}")
    if not coords.exists():
        return blocked(blocker=f"missing AMBER coordinates: {coords}")
    if steps <= 0:
        return blocked(blocker="NPT comparison requires at least one integration step")
    if pme_config.assignment_order != OPENMM_PME_ORDER or not pme_config.deconvolve_assignment:
        return blocked(blocker="OpenMM PME requires order-5 assignment with deconvolution")

    prepared = _with_pme_artifact_settings(
        import_amber_prmtop(prmtop_path=prmtop, coords_path=coords),
        pme_config,
    )
    protocol = dict(prepared.metadata.protocol_metadata)
    protocol["nonbonded"] = {
        "cutoff": pme_config.real_cutoff_angstrom,
        "dispersion_correction": USE_DISPERSION_CORRECTION,
    }
    prepared = replace(prepared, metadata=replace(prepared.metadata, protocol_metadata=protocol))
    save_prepared_system(prepared, prepared_dir)
    artifact = load_prepared_mlx_artifact(prepared_dir, require_production=True)
    readiness = _pme_readiness(artifact, pme_config)
    blocked = partial(blocked, atom_count=artifact.atom_count, pme_readiness=readiness)
    if readiness is not None and readiness["status"] != "ready":
        return blocked(blocker="PME readiness blocked: " + ", ".join(readiness["blockers"]))

    system, force_terms, constraints = build_mlx_system_from_artifact(artifact)
    if system.virtual_sites is not None:
        return blocked(blocker="this AMBER NPT comparison does not support virtual sites")
    if system.molecule_ids is None or not np.array_equal(
        system.molecule_ids, prepared.molecule_ids
    ):
        return blocked(blocker="MLX molecule membership differs from the prepared system")
    molecule_count = len(np.unique(system.molecule_ids))
    runtime_pairs = [] if constraints is None else np.asarray(constraints.pairs).tolist()
    if sorted(map(sorted, runtime_pairs)) != sorted(map(sorted, prepared.constraints.tolist())):
        return blocked(blocker="MLX constraint pairs differ from the prepared system")
    unit_system = artifact.unit_system
    kinetic_energy_scale = 1.0 if unit_system is None else unit_system.kinetic_energy_scale
    force_to_acceleration_scale = (
        1.0 if unit_system is None else unit_system.force_to_acceleration_scale
    )
    boltzmann_constant = 1.0 if unit_system is None else unit_system.boltzmann_constant
    velocities = initialize_velocities(
        prepared,
        np.asarray(system.masses, dtype=np.float32),
        temperature=temperature_K,
        seed=seed,
        kinetic_energy_scale=kinetic_energy_scale,
        boltzmann_constant=boltzmann_constant,
    )
    try:
        openmm_result = _run_openmm_npt(
            prmtop_path=prmtop,
            coords_path=coords,
            prepared=prepared,
            velocities=velocities,
            pme_config=pme_config,
            platform_name=platform_name,
            steps=steps,
            dt_ps=dt_ps,
            temperature_K=temperature_K,
            pressure_atm=pressure_atm,
            friction_per_ps=friction_per_ps,
            seed=seed,
        )
    except _ProtocolMismatch as exc:
        return blocked(blocker=str(exc))
    mlx_result = simulate_npt(
        system.positions,
        velocities,
        masses=system.masses,
        cell=system.cell,
        molecule_ids=system.molecule_ids,
        force_terms=force_terms,
        constraints=constraints,
        config=SimulationConfig(
            dt=dt_ps,
            steps=steps,
            sample_interval=steps,
            diagnostic_interval=steps,
            kinetic_energy_scale=kinetic_energy_scale,
            force_to_acceleration_scale=force_to_acceleration_scale,
            boltzmann_constant=boltzmann_constant,
            pressure_diagnostics=False,
            compile_force_evaluator=False,
            center_of_mass_motion_interval=CENTER_OF_MASS_MOTION_INTERVAL,
        ),
        thermostat=LangevinThermostat(
            temperature=temperature_K,
            friction=friction_per_ps,
            seed=seed,
        ),
        barostat=MonteCarloBarostat(
            pressure=pressure_atm * ATM_TO_KJ_PER_MOL_ANGSTROM3,
            temperature=temperature_K,
            interval=steps,
            max_log_volume_scale=float(np.log1p(INITIAL_VOLUME_FRACTION)),
            seed=seed,
        ),
    )
    if mlx_result.barostat_metadata["molecule_count"] != molecule_count:
        return blocked(blocker="MLX barostat used a different molecule count")
    if mlx_result.barostat_attempts != 1:
        return blocked(blocker="expected exactly one scheduled MLX volume proposal")
    if not all(
        np.isfinite(np.asarray(values)).all()
        for values in (
            mlx_result.final_state.positions,
            mlx_result.final_state.velocities,
            mlx_result.total_energy,
        )
    ):
        return blocked(blocker="non-finite MLX NPT state")
    mlx_initial_volume = float(np.asarray(mlx_result.volume[0]))
    mlx_final_volume = float(np.asarray(mlx_result.volume[-1]))
    openmm_initial_volume = float(openmm_result["initial_volume_angstrom3"])
    openmm_final_volume = float(openmm_result["final_volume_angstrom3"])
    volumes = [mlx_initial_volume, mlx_final_volume, openmm_initial_volume, openmm_final_volume]
    if not np.isfinite(volumes).all() or min(volumes) <= 0.0:
        return blocked(blocker="invalid NPT volume")
    if not np.isclose(mlx_initial_volume, openmm_initial_volume, rtol=1e-6, atol=0):
        return blocked(blocker="initial NPT volumes differ")
    mlx_ratio = mlx_final_volume / mlx_initial_volume
    openmm_ratio = openmm_final_volume / openmm_initial_volume
    ratio_delta = abs(mlx_ratio - openmm_ratio)
    passed = bool(
        np.isfinite([mlx_ratio, openmm_ratio, ratio_delta]).all()
        and ratio_delta <= volume_ratio_tolerance
    )
    report = NPTParityReport(
        status="passed" if passed else "failed",
        fixture=fixture,
        atom_count=int(system.atom_count),
        molecule_count=molecule_count,
        constraint_count=len(runtime_pairs),
        prepared_dir=str(prepared_dir),
        prmtop_path=str(prmtop),
        coords_path=str(coords),
        steps=int(steps),
        seed=int(seed),
        friction_per_ps=float(friction_per_ps),
        dt_ps=float(dt_ps),
        temperature_K=float(temperature_K),
        pressure_atm=float(pressure_atm),
        center_of_mass_motion_interval=CENTER_OF_MASS_MOTION_INTERVAL,
        openmm_platform=str(openmm_result["platform"]),
        pme_config=_pme_config_payload(pme_config),
        pme_readiness=readiness,
        openmm_initial_volume_angstrom3=openmm_initial_volume,
        openmm_final_volume_angstrom3=openmm_final_volume,
        mlx_initial_volume_angstrom3=mlx_initial_volume,
        mlx_final_volume_angstrom3=mlx_final_volume,
        openmm_volume_ratio=float(openmm_ratio),
        mlx_volume_ratio=float(mlx_ratio),
        volume_ratio_abs_delta=float(ratio_delta),
        mlx_barostat_attempts=int(mlx_result.barostat_attempts),
        mlx_barostat_accepted=int(mlx_result.barostat_accepted),
        volume_ratio_tolerance=float(volume_ratio_tolerance),
        passed=passed,
    )
    _write_report(report, out)
    return report


def _check_molecular_protocol(
    prepared: PreparedSystem,
    molecules: tuple[tuple[int, ...], ...],
    constraints: list[tuple[int, int, float]],
) -> None:
    """Compare molecular membership and constrained pairs independent of label order."""

    groups: dict[int, list[int]] = {}
    for atom, label in enumerate(prepared.molecule_ids):
        groups.setdefault(int(label), []).append(atom)
    if sorted(groups.values()) != sorted(sorted(group) for group in molecules):
        raise _ProtocolMismatch("OpenMM and MLX molecule memberships differ")

    expected = sorted(
        (min(i, j), max(i, j), distance)
        for (i, j), distance in zip(prepared.constraints, prepared.constraint_distance, strict=True)
    )
    actual = sorted((min(i, j), max(i, j), distance) for i, j, distance in constraints)
    if len(actual) != len(expected) or any(
        (i, j) != (a, b) or not np.isclose(distance, target, rtol=1e-6, atol=1e-7)
        for (i, j, distance), (a, b, target) in zip(actual, expected, strict=True)
    ):
        raise _ProtocolMismatch("OpenMM and MLX constraint pairs or distances differ")


def _run_openmm_npt(
    *,
    prmtop_path: Path,
    coords_path: Path,
    prepared: PreparedSystem,
    velocities: np.ndarray,
    pme_config: PMEParityConfig,
    platform_name: str,
    steps: int,
    dt_ps: float,
    temperature_K: float,
    pressure_atm: float,
    friction_per_ps: float,
    seed: int,
) -> dict[str, Any]:
    import openmm as mm
    from openmm import app, unit

    prmtop = app.AmberPrmtopFile(str(prmtop_path))
    coords = app.AmberInpcrdFile(str(coords_path))
    a, b, c = (float(item) * 0.1 for item in pme_config.cell_lengths_angstrom)
    box_vectors = (
        mm.Vec3(a, 0.0, 0.0),
        mm.Vec3(0.0, b, 0.0),
        mm.Vec3(0.0, 0.0, c),
    ) * unit.nanometer
    prmtop.topology.setPeriodicBoxVectors(box_vectors)
    system = prmtop.createSystem(
        nonbondedMethod=app.PME,
        nonbondedCutoff=pme_config.real_cutoff_angstrom * 0.1 * unit.nanometer,
        # The native importer constrains bonds to H and retains their harmonic terms.
        constraints=app.HBonds,
        rigidWater=False,
        flexibleConstraints=True,
        removeCMMotion=True,
    )
    system.setDefaultPeriodicBoxVectors(*box_vectors)
    for force in system.getForces():
        if isinstance(force, mm.CMMotionRemover):
            force.setFrequency(CENTER_OF_MASS_MOTION_INTERVAL)
    (nonbonded,) = (force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
    nonbonded.setUseDispersionCorrection(USE_DISPERSION_CORRECTION)
    nonbonded.setPMEParameters(
        pme_config.alpha_per_angstrom * 10.0 / unit.nanometer,
        *pme_config.mesh_shape,
    )
    barostat = mm.MonteCarloBarostat(
        pressure_atm * unit.atmospheres,
        temperature_K * unit.kelvin,
        steps,
    )
    barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(
        temperature_K * unit.kelvin,
        friction_per_ps / unit.picosecond,
        dt_ps * unit.picoseconds,
    )
    integrator.setRandomNumberSeed(seed)
    context = mm.Context(
        system,
        integrator,
        mm.Platform.getPlatformByName(platform_name),
    )
    alpha, *mesh = nonbonded.getPMEParametersInContext(context)
    if hasattr(alpha, "value_in_unit"):
        alpha = alpha.value_in_unit(unit.nanometer**-1)
    if tuple(mesh) != pme_config.mesh_shape or not np.isclose(
        alpha / 10, pme_config.alpha_per_angstrom, rtol=1e-6, atol=0
    ):
        raise _ProtocolMismatch("OpenMM resolved a different PME grid or alpha")
    reference_constraints = []
    for index in range(system.getNumConstraints()):
        i, j, distance = system.getConstraintParameters(index)
        reference_constraints.append((i, j, distance.value_in_unit(unit.angstrom)))
    _check_molecular_protocol(prepared, context.getMolecules(), reference_constraints)
    context.setPeriodicBoxVectors(*box_vectors)
    context.setPositions(coords.positions)
    context.applyConstraints(integrator.getConstraintTolerance())
    context.setVelocities(velocities * unit.angstrom / unit.picosecond)
    context.applyVelocityConstraints(integrator.getConstraintTolerance())
    initial = context.getState()
    integrator.step(int(steps))
    final = context.getState(getPositions=True, getVelocities=True, getEnergy=True)
    if not all(
        np.isfinite(values).all()
        for values in (
            final.getPositions(asNumpy=True).value_in_unit(unit.angstrom),
            final.getVelocities(asNumpy=True).value_in_unit(unit.angstrom / unit.picosecond),
            final.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            final.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole),
        )
    ):
        raise _ProtocolMismatch("non-finite OpenMM NPT state")
    return {
        "platform": context.getPlatform().getName(),
        "initial_volume_angstrom3": _state_volume_angstrom3(initial),
        "final_volume_angstrom3": _state_volume_angstrom3(final),
    }


def _state_volume_angstrom3(state: Any) -> float:
    from openmm import unit

    return float(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3) * 1000.0)


def _blocked_report(
    *,
    fixture: str,
    prmtop_path: Path,
    coords_path: Path,
    prepared_dir: Path,
    steps: int,
    seed: int,
    friction_per_ps: float,
    dt_ps: float,
    temperature_K: float,
    pressure_atm: float,
    pme_config: PMEParityConfig,
    blocker: str,
    volume_ratio_tolerance: float,
    atom_count: int = 0,
    pme_readiness: dict[str, Any] | None = None,
) -> NPTParityReport:
    report = NPTParityReport(
        status="blocked",
        fixture=fixture,
        atom_count=int(atom_count),
        prepared_dir=str(prepared_dir),
        prmtop_path=str(prmtop_path),
        coords_path=str(coords_path),
        steps=int(steps),
        seed=int(seed),
        friction_per_ps=float(friction_per_ps),
        dt_ps=float(dt_ps),
        temperature_K=float(temperature_K),
        pressure_atm=float(pressure_atm),
        center_of_mass_motion_interval=CENTER_OF_MASS_MOTION_INTERVAL,
        openmm_platform=None,
        pme_config=_pme_config_payload(pme_config),
        pme_readiness=pme_readiness,
        openmm_initial_volume_angstrom3=None,
        openmm_final_volume_angstrom3=None,
        mlx_initial_volume_angstrom3=None,
        mlx_final_volume_angstrom3=None,
        openmm_volume_ratio=None,
        mlx_volume_ratio=None,
        volume_ratio_abs_delta=None,
        mlx_barostat_attempts=0,
        mlx_barostat_accepted=0,
        volume_ratio_tolerance=float(volume_ratio_tolerance),
        passed=False,
        blockers=(blocker,),
    )
    _write_report(report, prepared_dir.parent)
    return report


def _fixture_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.prmtop is not None or args.coords is not None:
        if args.prmtop is None or args.coords is None:
            msg = "--prmtop and --coords must be provided together"
            raise SystemExit(msg)
        return Path(args.prmtop), Path(args.coords)
    if args.fixture != DEFAULT_AMBER_FIXTURE:
        msg = (
            f"unknown fixture {args.fixture!r}; pass --prmtop and --coords for a "
            "custom AMBER fixture"
        )
        raise SystemExit(msg)
    return default_amber_fixture_paths(Path("."))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture",
        default=DEFAULT_AMBER_FIXTURE,
        help="fixture label; default uses the tracked small AMBER fixture",
    )
    parser.add_argument("--prmtop", type=Path, help="custom AMBER prmtop path")
    parser.add_argument("--coords", type=Path, help="custom AMBER inpcrd/rst7 path")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/md-engine-gap-closure/npt-parity"),
    )
    parser.add_argument("--platform", default="Reference", help="OpenMM platform name")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dt", type=float, default=0.001, help="time step in ps")
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--pressure-atm", type=float, default=1.0)
    parser.add_argument("--friction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--volume-ratio-tolerance", type=float, default=0.25)
    parser.add_argument(
        "--pme-mesh",
        default="48,48,48",
        help="PME mesh dimensions as nx,ny,nz",
    )
    parser.add_argument("--pme-alpha-per-angstrom", type=float, default=0.35)
    parser.add_argument("--pme-real-cutoff-angstrom", type=float, default=10.0)
    parser.add_argument(
        "--pme-cell-angstrom",
        default="40,40,40",
        help="orthorhombic PME box lengths as a,b,c in Angstrom",
    )
    return parser.parse_args()


def _pme_config(args: argparse.Namespace) -> PMEParityConfig:
    return PMEParityConfig(
        assignment_order=OPENMM_PME_ORDER,
        mesh_shape=_parse_triplet(args.pme_mesh, cast=int),
        alpha_per_angstrom=args.pme_alpha_per_angstrom,
        real_cutoff_angstrom=args.pme_real_cutoff_angstrom,
        cell_lengths_angstrom=_parse_triplet(args.pme_cell_angstrom, cast=float),
    )


def _parse_triplet(value: str, *, cast):
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3:
        msg = f"expected three comma-separated values, got {value!r}"
        raise SystemExit(msg)
    return tuple(cast(part) for part in parts)


def _write_report(report: NPTParityReport, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / REPORT_NAME).write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
