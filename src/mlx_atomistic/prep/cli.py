"""Command-line interface for native structure preparation, simulation, and inspection."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic.artifacts import _virtual_site_layout, artifact_readiness_report
from mlx_atomistic.core import Cell
from mlx_atomistic.io import (
    ScalarLogReporter,
    SimulationCheckpoint,
    StreamingDCDReporter,
    load_npz_trajectory,
    load_simulation_checkpoint,
    read_dcd_frames,
    write_xyz,
)
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    simulate_npt,
    simulate_nvt,
)
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.prep.builder import (
    DEFAULT_FORCEFIELD_FILES,
    XMLForceField,
    charmm_residue_to_xml,
    clean_structure,
    load_structure,
    prepare_molecule_from_file,
    prepare_molecule_from_smiles,
    prepare_pdb,
)
from mlx_atomistic.prep.io import (
    JSON_NAME,
    NPZ_ARRAY_NAMES,
    NPZ_NAME,
    OPTIONAL_NPZ_ARRAY_DEFAULTS,
    load_prepared_system,
    save_prepared_system,
    write_view_pdb,
)
from mlx_atomistic.prep.runner import (
    _preflight_trajectory_outputs,
    _pressure_atm_to_internal,
    _production_neighbor_manager,
    _protected_prepared_inputs,
    _resolve_run_neighbor_skin,
    _trajectory_notice,
    _validate_output_paths,
    build_mlx_simulation_bundle,
    run_mlx,
)
from mlx_atomistic.prep.schema import PreparedSystem, center_of_mass_motion_interval
from mlx_atomistic.virtual_sites import VirtualSiteManager

_CONSTRAINT_MAX_ITERATIONS = 20
_BIOMOLECULE_SUFFIXES = frozenset({".pdb", ".ent", ".cif", ".mmcif"})
_SMALL_MOLECULE_SUFFIXES = frozenset({".xyz", ".sdf", ".mol", ".mol2"})


@dataclass(frozen=True)
class StagedProtocolConfig:
    """Configuration for a multi-stage minimization, heating, equilibration, and production run.

    Args:
        minimize_steps: Steepest-descent or L-BFGS minimization steps before dynamics.
        heat_steps: Total NVT heating steps ramped from ``heat_start_temperature``
            to ``temperature``.
        heat_start_temperature: Starting thermostat temperature in Kelvin for heating.
        heat_stages: Number of linear temperature ramp segments during heating.
        equil_steps: Equilibration steps with progressive restraint release.
        production_steps: Unrestrained production simulation steps.
        dt: Integration timestep in picoseconds.
        temperature: Target production temperature in Kelvin.
        friction: Langevin friction coefficient in inverse picoseconds.
        ensemble: Production ensemble, either ``"nvt"`` or ``"npt"``.
        pressure_atm: Target pressure in atmospheres for NPT stages.
        barostat_interval: Step cadence between Monte Carlo barostat proposals.
        barostat_mode: Monte Carlo barostat mode (``"isotropic"``,
            ``"anisotropic"``, or ``"membrane"``).
        restraint_k: Initial positional restraint force constant in
            ``kJ/(mol*A^2)`` during heating and early equilibration.
        sample_interval: Step cadence for saving production trajectory frames.
        diagnostic_interval: Step cadence for logging scalar diagnostics.
        seed: Random seed for velocities, thermostat, and barostat.
        require_production: Enforce strict production artifact checks when ``True``.
    """

    minimize_steps: int = 200
    heat_steps: int = 500
    heat_start_temperature: float = 50.0
    heat_stages: int = 5
    equil_steps: int = 500
    production_steps: int = 1000
    dt: float = 0.002
    temperature: float = 300.0
    friction: float = 1.0
    ensemble: str = "nvt"
    pressure_atm: float = 1.0
    barostat_interval: int = 25
    barostat_mode: str = "isotropic"
    restraint_k: float = 5.0
    sample_interval: int = 50
    diagnostic_interval: int = 50
    seed: int = 7
    require_production: bool = True


@dataclass(frozen=True)
class StagedProtocolResult:
    """In-memory result returned by `run_staged_protocol`.

    Args:
        summary: JSON-serializable summary of completed stages and explicit
            output paths.
        production_result: Final production simulation result object.
        final_prepared: Updated `PreparedSystem` snapshot with final production
            positions, velocities, and periodic cell.
        checkpoint: Optional in-memory `SimulationCheckpoint` captured at the
            end of production.
    """

    summary: dict[str, Any]
    production_result: Any
    final_prepared: PreparedSystem
    checkpoint: SimulationCheckpoint | None = None


def _parse_variant_spec(spec: str) -> tuple[tuple[str, int] | tuple[str, int, str], str]:
    """Parse ``CHAIN:RESID=VARIANT`` or ``CHAIN:RESID:ICODE=VARIANT``."""

    if "=" not in spec or ":" not in spec:
        msg = f"invalid residue variant {spec!r}, expected CHAIN:RESID=VARIANT"
        raise ValueError(msg)
    lhs, variant = spec.split("=", 1)
    parts = lhs.split(":")
    if len(parts) == 2:
        chain_id, resid_raw = parts
        return (chain_id.strip(), int(resid_raw.strip())), variant.strip().upper()
    if len(parts) == 3:
        chain_id, resid_raw, icode = parts
        return (chain_id.strip(), int(resid_raw.strip()), icode.strip()), variant.strip().upper()
    msg = f"invalid residue variant {spec!r}, expected CHAIN:RESID=VARIANT"
    raise ValueError(msg)


def _select_device(device: str | None) -> None:
    if device is None:
        return
    normalized = device.strip().lower()
    if normalized == "cpu":
        mx.set_default_device(mx.cpu)
    elif normalized in {"gpu", "metal"}:
        mx.set_default_device(mx.gpu)
    else:
        msg = f"unsupported device {device!r}, expected 'cpu' or 'gpu'"
        raise ValueError(msg)


def _cell_from_prepared(prepared: PreparedSystem) -> Cell | None:
    if prepared.cell_matrix.size == 9:
        return Cell(prepared.cell_matrix)
    if prepared.cell_lengths.size == 3:
        return Cell.orthorhombic(prepared.cell_lengths.tolist())
    return None


def _stage_neighbor_manager(
    bundle: Any,
    *,
    require_production: bool,
    fixed_cell: bool = True,
):
    return _production_neighbor_manager(
        bundle.system,
        bundle.force_terms,
        require_production=require_production,
        fixed_cell=fixed_cell,
        neighbor_skin=_resolve_run_neighbor_skin(None, bundle.force_terms),
    )


def _production_protocol(ensemble: str, barostat_mode: str) -> dict[str, Any]:
    """Override all ensemble controls together, including stale source barostats."""
    npt = ensemble == "npt"
    return {
        "ensemble": ensemble.upper(),
        "proof_mode": f"short_{ensemble}",
        "barostat": barostat_mode if npt else False,
        "npt_barostat": npt,
        "membrane_barostat": npt and barostat_mode == "membrane",
    }


def run_staged_protocol(
    prepared: str | Path | PreparedSystem,
    *,
    config: StagedProtocolConfig,
    npz_out: str | Path | None = None,
    dcd_out: str | Path | None = None,
    thermo_log_out: str | Path | None = None,
    checkpoint_out: str | Path | None = None,
    topology_out: str | Path | None = None,
    equilibrated_out: str | Path | None = None,
    summary_out: str | Path | None = None,
    retain_sampled_frames: bool | None = None,
    retain_diagnostics: bool | None = None,
    max_trajectory_bytes: int | None = None,
    dcd_flush_interval: int = 32,
    log_flush_interval: int = 32,
) -> StagedProtocolResult:
    """Execute a staged minimize, heat, equilibrate, and production MD workflow.

    Runs completely in memory with zero filesystem writes unless explicit output
    paths are supplied.

    Args:
        prepared: Prepared system directory, JSON file, or in-memory
            `PreparedSystem`.
        config: Staged protocol parameters.
        npz_out: Optional path for writing the production ``.npz`` trajectory.
        dcd_out: Optional path for streamed production DCD coordinates.
        thermo_log_out: Optional path for streamed CSV/JSONL scalar
            thermodynamic logs across stages.
        checkpoint_out: Optional path for saving the final production
            checkpoint.
        topology_out: Optional path for writing a ``view.pdb`` topology
            snapshot.
        equilibrated_out: Optional directory for a copy of the equilibrated
            `PreparedSystem`. Production always uses the live in-memory object.
        summary_out: Optional path for writing the JSON stage summary.
        retain_sampled_frames: Retain production frames in memory. Defaults to
            ``True`` when ``npz_out`` is given and ``False`` otherwise.
        retain_diagnostics: Retain full production diagnostic histories in
            memory. Defaults to ``True`` when ``npz_out`` or retained frames are
            requested, and ``False`` otherwise.
        max_trajectory_bytes: Optional upper byte budget checked before running
            when ``npz_out`` or ``dcd_out`` is requested.
        dcd_flush_interval: Frame cadence for updating DCD headers and flushing
            streamed coordinates. Defaults to ``32``.
        log_flush_interval: Record cadence for flushing the scalar
            thermodynamic log. Defaults to ``32``.

    Returns:
        `StagedProtocolResult` containing the stage summary, production result,
        updated `PreparedSystem`, and live in-memory checkpoint.
    """

    ensemble = config.ensemble.strip().lower()
    if ensemble not in {"nvt", "npt"}:
        msg = f"unsupported ensemble {config.ensemble!r}, expected 'nvt' or 'npt'"
        raise ValueError(msg)
    if min(
        config.minimize_steps, config.heat_steps, config.equil_steps, config.production_steps
    ) < 0:
        raise ValueError("stage step counts must be non-negative")
    if config.sample_interval <= 0:
        msg = "sample_interval must be positive"
        raise ValueError(msg)
    if config.diagnostic_interval <= 0:
        msg = "diagnostic_interval must be positive"
        raise ValueError(msg)
    if dcd_flush_interval <= 0:
        msg = "dcd_flush_interval must be positive"
        raise ValueError(msg)
    if log_flush_interval <= 0:
        msg = "log_flush_interval must be positive"
        raise ValueError(msg)

    effective_retain_frames = (
        (npz_out is not None) if retain_sampled_frames is None else bool(retain_sampled_frames)
    )
    effective_retain_diagnostics = (
        (npz_out is not None or effective_retain_frames)
        if retain_diagnostics is None
        else bool(retain_diagnostics)
    )
    if npz_out is not None and not effective_retain_frames:
        msg = "npz_out requires retain_sampled_frames=True"
        raise ValueError(msg)

    if isinstance(prepared, (str, Path)):
        prepared_path: Path | None = Path(prepared)
        prepared_system = load_prepared_system(prepared_path)
    else:
        prepared_path = None
        prepared_system = prepared

    cmm_interval = center_of_mass_motion_interval(prepared_system.metadata.protocol_metadata)
    has_cell = prepared_system.cell_lengths.size == 3 or prepared_system.cell_matrix.size == 9
    if ensemble == "npt" and not has_cell:
        msg = "NPT ensemble requires a periodic system with a 3D unit cell"
        raise ValueError(msg)

    input_base = (
        (prepared_path.parent if prepared_path.is_file() else prepared_path)
        if prepared_path is not None
        else None
    )
    eq_dir = None if equilibrated_out is None else Path(equilibrated_out)
    staged_outputs: dict[str, str | Path | None] = {
        "topology_out": topology_out,
        "dcd_out": dcd_out,
        "thermo_log_out": thermo_log_out,
        "npz_out": npz_out,
        "checkpoint_out": checkpoint_out,
        "summary_out": summary_out,
    }
    staged_reserved_dirs: dict[str, str | Path | None] = {}
    if input_base is not None:
        staged_reserved_dirs["prepared_dir"] = input_base
    if eq_dir is not None:
        staged_reserved_dirs["equilibrated_out"] = eq_dir
        staged_outputs["equilibrated_prepared_json"] = eq_dir / JSON_NAME
        staged_outputs["equilibrated_prepared_npz"] = eq_dir / NPZ_NAME
    _validate_output_paths(
        staged_outputs,
        protected_inputs=_protected_prepared_inputs(
            prepared_path,
            base_dir=input_base,
            metadata=prepared_system.metadata.to_json_dict(),
        ),
        reserved_dirs=staged_reserved_dirs or None,
    )
    # Integration and trajectory rows are real atoms in their original relative
    # order. Prepared arrays also contain massless sites, possibly interleaved.
    n_real = prepared_system.atom_count - len(prepared_system.virtual_site_parent_atoms)
    inverse = (
        _virtual_site_layout(vars(prepared_system))["inverse"]
        if n_real != prepared_system.atom_count
        else None
    )

    def stage_state(
        prepared: PreparedSystem,
        positions: mx.array,
        sites: VirtualSiteManager | None,
        *,
        velocities: mx.array | None = None,
        new_cell: Cell | None = None,
        reset_reference: bool = False,
    ) -> PreparedSystem:
        if inverse is not None:
            if sites is None or sites.n_real_atoms != n_real:
                raise ValueError("prepared and simulated virtual sites disagree")
            cell = new_cell if new_cell is not None else _cell_from_prepared(prepared)
            positions = np.asarray(sites.extend_positions(positions, cell=cell))[inverse]
            if velocities is not None:
                # Prepared TIP4P sites are linear combinations of parent atoms.
                # Velocities use the same weights without wrapping.
                velocities = np.asarray(sites.extend_positions(velocities))[inverse]
        pos = np.asarray(positions, dtype=np.float32)
        updates = {"positions": pos}
        if velocities is not None:
            updates["velocities"] = np.asarray(velocities, dtype=np.float32)
        if reset_reference:
            updates["reference_positions"] = pos.copy()
        if new_cell is not None:
            updates["cell_lengths"] = np.asarray(new_cell.lengths, dtype=np.float32)
            updates["cell_matrix"] = np.asarray(new_cell.matrix, dtype=np.float32)
        return replace(prepared, **updates)

    npz_budget = None
    dcd_stride = None
    if npz_out is not None or dcd_out is not None:
        npz_budget, dcd_stride = _preflight_trajectory_outputs(
            max_trajectory_bytes=max_trajectory_bytes,
            n_atoms=n_real,
            start_step=0,
            steps=config.production_steps,
            sample_interval=config.sample_interval,
            diagnostic_interval=config.diagnostic_interval,
            has_cell=has_cell,
            dcd_requested=dcd_out is not None,
            npz_requested=npz_out is not None,
        )

    if topology_out is not None:
        topology_path = Path(topology_out)
        topology_path.parent.mkdir(parents=True, exist_ok=True)
        write_view_pdb(topology_path, prepared_system)

    thermo_reporter: ScalarLogReporter | None = (
        ScalarLogReporter(
            thermo_log_out,
            flush_interval=log_flush_interval,
            include_stage=True,
        )
        if thermo_log_out is not None
        else None
    )
    stage_reporters = None if thermo_reporter is None else (thermo_reporter,)

    stages_summary: list[dict[str, Any]] = []
    current_prepared = prepared_system
    captured_outputs: dict[str, Any] = {}
    try:
        # Stage 1: energy minimization.
        if config.minimize_steps > 0:
            bundle = build_mlx_simulation_bundle(
                current_prepared,
                require_production=config.require_production,
                restraint_k=config.restraint_k,
                constraint_max_iterations=_CONSTRAINT_MAX_ITERATIONS,
            )
            nbr = _stage_neighbor_manager(
                bundle,
                require_production=config.require_production,
                fixed_cell=True,
            )
            min_res = minimize_energy(
                bundle.system.positions,
                bundle.force_terms,
                cell=bundle.system.cell,
                virtual_sites=bundle.system.virtual_sites,
                max_steps=config.minimize_steps,
                neighbor_manager=nbr,
            )
            min_pos = min_res.positions
            if bundle.constraints is not None:
                min_pos, _ = bundle.constraints.apply_positions(
                    min_pos,
                    bundle.system.masses,
                    bundle.system.cell,
                )
            current_prepared = stage_state(
                current_prepared,
                min_pos,
                bundle.system.virtual_sites,
                velocities=mx.zeros_like(min_pos) if min_res.steps else None,
                reset_reference=True,
            )
            stages_summary.append(
                {
                    "stage": "minimize",
                    "steps": int(min_res.steps),
                    "converged": bool(min_res.converged),
                    "final_energy": float(np.asarray(min_res.energy)),
                }
            )

        # Stage 2: restrained NVT heating ramp.
        if config.heat_steps > 0:
            n_ramps = min(max(1, int(config.heat_stages)), int(config.heat_steps))
            steps_per_ramp = config.heat_steps // n_ramps
            temps = np.linspace(
                float(config.heat_start_temperature),
                float(config.temperature),
                max(2, n_ramps),
            )[-n_ramps:]
            bundle = build_mlx_simulation_bundle(
                current_prepared,
                require_production=config.require_production,
                restraint_k=config.restraint_k,
                constraint_max_iterations=_CONSTRAINT_MAX_ITERATIONS,
            )
            nbr = _stage_neighbor_manager(
                bundle,
                require_production=config.require_production,
                fixed_cell=True,
            )
            pos = bundle.system.positions
            vel = mx.zeros_like(pos)
            for idx, ramp_temp in enumerate(temps):
                if thermo_reporter is not None:
                    thermo_reporter.set_stage(f"heat_{idx + 1}")
                ramp_steps = (
                    config.heat_steps - steps_per_ramp * (n_ramps - 1)
                    if idx == n_ramps - 1
                    else steps_per_ramp
                )
                sim_cfg = bundle.simulation_config(
                    dt=config.dt,
                    steps=ramp_steps,
                    sample_interval=max(1, ramp_steps),
                    diagnostic_interval=max(1, min(config.diagnostic_interval, ramp_steps)),
                    pressure_diagnostics=False,
                    center_of_mass_motion_interval=cmm_interval,
                    retain_sampled_frames=False,
                    retain_diagnostics=False,
                )
                heat_res = simulate_nvt(
                    pos,
                    vel,
                    masses=bundle.system.masses,
                    cell=bundle.system.cell,
                    force_terms=bundle.force_terms,
                    neighbor_manager=nbr,
                    config=sim_cfg,
                    thermostat=LangevinThermostat(
                        temperature=float(ramp_temp),
                        friction=config.friction,
                        seed=config.seed + idx + 1,
                    ),
                    constraints=bundle.constraints,
                    reporters=stage_reporters,
                )
                pos = heat_res.final_state.positions
                vel = heat_res.final_state.velocities
            current_prepared = stage_state(
                current_prepared, pos, bundle.system.virtual_sites, velocities=vel
            )
            stages_summary.append(
                {
                    "stage": "heat",
                    "steps": int(config.heat_steps),
                    "start_temperature_k": float(temps[0]),
                    "end_temperature_k": float(config.temperature),
                    "restraint_k": float(config.restraint_k),
                }
            )

        # Stage 3: progressive-release equilibration.
        if config.equil_steps > 0:
            full_scales = (1.0, 0.25, 0.0) if config.restraint_k > 0.0 else (0.0,)
            release_scales = full_scales[-min(len(full_scales), int(config.equil_steps)) :]
            n_eq = len(release_scales)
            per_eq = config.equil_steps // n_eq
            for idx, scale in enumerate(release_scales):
                eq_steps = (
                    config.equil_steps - per_eq * (n_eq - 1) if idx == n_eq - 1 else per_eq
                )
                stage_k = float(config.restraint_k) * float(scale)
                bundle = build_mlx_simulation_bundle(
                    current_prepared,
                    require_production=config.require_production,
                    restraint_k=stage_k,
                    constraint_max_iterations=_CONSTRAINT_MAX_ITERATIONS,
                )
                use_npt_stage = ensemble == "npt" and bundle.system.cell is not None
                nbr = _stage_neighbor_manager(
                    bundle,
                    require_production=config.require_production,
                    fixed_cell=not use_npt_stage,
                )
                if thermo_reporter is not None:
                    thermo_reporter.set_stage(f"equil_{idx + 1}")
                vel_in = bundle.system.velocities
                sim_cfg = bundle.simulation_config(
                    dt=config.dt,
                    steps=eq_steps,
                    sample_interval=max(1, eq_steps),
                    diagnostic_interval=max(1, min(config.diagnostic_interval, eq_steps)),
                    pressure_diagnostics=False,
                    center_of_mass_motion_interval=cmm_interval,
                    retain_sampled_frames=False,
                    retain_diagnostics=False,
                )
                if use_npt_stage:
                    pressure_internal = _pressure_atm_to_internal(
                        config.pressure_atm,
                        bundle.unit_system,
                    )
                    eq_res = simulate_npt(
                        bundle.system.positions,
                        vel_in,
                        masses=bundle.system.masses,
                        cell=bundle.system.cell,
                        force_terms=bundle.force_terms,
                        neighbor_manager=nbr,
                        config=sim_cfg,
                        thermostat=LangevinThermostat(
                            temperature=config.temperature,
                            friction=config.friction,
                            seed=config.seed + 100 + idx,
                        ),
                        barostat=MonteCarloBarostat(
                            pressure=pressure_internal,
                            temperature=config.temperature,
                            interval=max(1, min(config.barostat_interval, eq_steps)),
                            seed=config.seed + 200 + idx,
                            mode=config.barostat_mode,
                        ),
                        constraints=bundle.constraints,
                        molecule_ids=bundle.system.molecule_ids,
                        reporters=stage_reporters,
                    )
                else:
                    eq_res = simulate_nvt(
                        bundle.system.positions,
                        vel_in,
                        masses=bundle.system.masses,
                        cell=bundle.system.cell,
                        force_terms=bundle.force_terms,
                        neighbor_manager=nbr,
                        config=sim_cfg,
                        thermostat=LangevinThermostat(
                            temperature=config.temperature,
                            friction=config.friction,
                            seed=config.seed + 100 + idx,
                        ),
                        constraints=bundle.constraints,
                        reporters=stage_reporters,
                    )
                current_prepared = stage_state(
                    current_prepared,
                    eq_res.final_state.positions,
                    bundle.system.virtual_sites,
                    velocities=eq_res.final_state.velocities,
                    new_cell=eq_res.final_cell if use_npt_stage else None,
                )
            stages_summary.append(
                {
                    "stage": "equilibrate",
                    "steps": int(config.equil_steps),
                    "ensemble": ensemble,
                    "restraint_release_scales": list(release_scales),
                }
            )

        # Stage 4: unrestrained production with optional streaming sinks.
        if eq_dir is not None:
            save_prepared_system(current_prepared, eq_dir)
        prod_cell = _cell_from_prepared(current_prepared)
        protocol_overrides = _production_protocol(ensemble, config.barostat_mode)
        if thermo_reporter is not None:
            thermo_reporter.set_stage("production")
        with ExitStack() as stack:
            prod_reporters: list[Any] = []
            dcd_reporter: StreamingDCDReporter | None = None
            if dcd_out is not None:
                dcd_reporter = stack.enter_context(
                    StreamingDCDReporter(
                        dcd_out,
                        dt=config.dt,
                        cell=prod_cell,
                        flush_interval=dcd_flush_interval,
                        n_atoms=n_real,
                        nsavc=dcd_stride,
                    )
                )
                prod_reporters.append(dcd_reporter)
            if thermo_reporter is not None:
                prod_reporters.append(thermo_reporter)
            prod_res = run_mlx(
                current_prepared,
                out=npz_out,
                max_trajectory_bytes=npz_budget,
                retain_sampled_frames=effective_retain_frames,
                retain_diagnostics=effective_retain_diagnostics,
                steps=config.production_steps,
                sample_interval=config.sample_interval,
                diagnostic_interval=config.diagnostic_interval,
                dt=config.dt,
                temperature=config.temperature,
                friction=config.friction,
                seed=config.seed + 1000,
                pressure_atm=config.pressure_atm,
                barostat_interval=config.barostat_interval,
                barostat_mode=config.barostat_mode if ensemble == "npt" else None,
                rescale_initial_velocities=not (
                    config.heat_steps or config.equil_steps or np.any(current_prepared.velocities)
                ),
                constraint_max_iterations=_CONSTRAINT_MAX_ITERATIONS,
                restraint_k=0.0,
                require_production=config.require_production,
                minimize_steps=0,
                equilibration_steps=0,
                protocol_overrides=protocol_overrides,
                reporters=tuple(prod_reporters) if prod_reporters else None,
                checkpoint_out=checkpoint_out,
                _capture_outputs=captured_outputs,
            )
            prod_frames = 0 if dcd_reporter is None else int(dcd_reporter.frame_count)
        final_step = int(prod_res.final_state.step)
        stages_summary.append(
            {
                "stage": "production",
                "steps": int(config.production_steps),
                "ensemble": ensemble,
                "final_step": final_step,
                "dcd_frames": prod_frames,
            }
        )
        final_prepared = stage_state(
            current_prepared,
            prod_res.final_state.positions,
            captured_outputs.get("virtual_sites"),
            velocities=prod_res.final_state.velocities,
            new_cell=getattr(prod_res, "final_cell", None),
        )
    finally:
        if thermo_reporter is not None:
            thermo_reporter.close()

    summary = {
        "prepared": None if prepared_path is None else str(prepared_path),
        "topology_out": None if topology_out is None else str(Path(topology_out)),
        "dcd_out": None if dcd_out is None else str(Path(dcd_out)),
        "thermo_log_out": None if thermo_log_out is None else str(Path(thermo_log_out)),
        "npz_out": None if npz_out is None else str(Path(npz_out)),
        "equilibrated_out": None if eq_dir is None else str(eq_dir),
        "checkpoint_out": None if checkpoint_out is None else str(Path(checkpoint_out)),
        "summary_out": None if summary_out is None else str(Path(summary_out)),
        "stages": stages_summary,
    }
    if summary_out is not None:
        summary_path = Path(summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return StagedProtocolResult(
        summary=summary,
        production_result=prod_res,
        final_prepared=final_prepared,
        checkpoint=captured_outputs.get("checkpoint"),
    )


def _cmd_prep(args: argparse.Namespace) -> dict[str, Any]:
    if args.smiles is not None:
        mol = prepare_molecule_from_smiles(
            args.smiles,
            seed=args.seed,
            optimize=not args.no_optimize_smiles,
        )
        out_path = Path(args.out)
        if out_path.suffix.lower() == ".xyz":
            write_xyz(out_path, mol.symbols, mol.positions, comment=f"smiles={args.smiles}")
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            write_xyz(
                out_path / "molecule.xyz",
                mol.symbols,
                mol.positions,
                comment=f"smiles={args.smiles}",
            )
            (out_path / "molecule.json").write_text(
                json.dumps(
                    {
                        "name": mol.name,
                        "smiles": args.smiles,
                        "atom_count": mol.atom_count,
                        "total_charge": mol.total_charge,
                        "symbols": list(mol.symbols),
                        "atomic_numbers": mol.atomic_numbers.tolist(),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        return {
            "mode": "smiles",
            "smiles": args.smiles,
            "atom_count": mol.atom_count,
            "total_charge": mol.total_charge,
            "out": str(out_path),
        }

    if args.input is None:
        msg = "provide an input structure path or --smiles"
        raise ValueError(msg)
    input_path = Path(args.input)
    suffix = input_path.suffix.lower()

    if suffix in _SMALL_MOLECULE_SUFFIXES or args.molecule:
        mol = prepare_molecule_from_file(input_path, total_charge=args.charge)
        out_path = Path(args.out)
        if out_path.suffix.lower() == ".xyz":
            write_xyz(out_path, mol.symbols, mol.positions, comment=f"source={input_path.name}")
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            write_xyz(
                out_path / "molecule.xyz",
                mol.symbols,
                mol.positions,
                comment=f"source={input_path.name}",
            )
            (out_path / "molecule.json").write_text(
                json.dumps(
                    {
                        "name": mol.name,
                        "source": str(input_path),
                        "atom_count": mol.atom_count,
                        "total_charge": mol.total_charge,
                        "symbols": list(mol.symbols),
                        "atomic_numbers": mol.atomic_numbers.tolist(),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        return {
            "mode": "molecule",
            "source": str(input_path),
            "atom_count": mol.atom_count,
            "total_charge": mol.total_charge,
            "out": str(out_path),
        }

    if suffix not in _BIOMOLECULE_SUFFIXES:
        msg = f"unsupported input suffix {suffix!r}, expected PDB, mmCIF, XYZ, SDF, or MOL2"
        raise ValueError(msg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ff_files: list[str | Path] = list(args.ff) if args.ff else list(DEFAULT_FORCEFIELD_FILES)
    if args.charmm_str:
        if not args.ff:
            msg = (
                "--charmm-str cannot be combined with the default AMBER force field. "
                "Pass explicit CHARMM XML file(s) with --ff"
            )
            raise ValueError(msg)
        res_names = args.charmm_residue or []
        if not res_names:
            msg = "--charmm-str requires at least one --charmm-residue name"
            raise ValueError(msg)
        custom_xml = out_dir / "custom_charmm_residues.xml"
        charmm_residue_to_xml(
            args.charmm_str,
            res_names,
            prm_paths=args.charmm_prm or None,
            output_path=custom_xml,
        )
        ff_files.append(custom_xml)

    variants = dict(_parse_variant_spec(spec) for spec in (args.variant or ()))
    chains = [c.strip() for c in args.chains.split(",") if c.strip()] if args.chains else None
    box_lengths = (
        [float(v.strip()) for v in args.box.split(",")] if args.box is not None else None
    )

    prepared: PreparedSystem = prepare_pdb(
        input_path,
        forcefield_files=ff_files,
        chains=chains,
        ph=args.ph,
        residue_variants=variants or None,
        keep_water=args.keep_water,
        buried_water_cutoff=args.buried_water_cutoff,
        keep_heterogens=set(args.keep_heterogen) if args.keep_heterogen else None,
        strip_heterogens=set(args.strip_heterogen) if args.strip_heterogen else None,
        cap_termini=args.cap_termini,
        rebuild_missing_atoms=not args.no_rebuild_missing_atoms,
        solvate=not args.no_solvate,
        padding=args.padding,
        box_lengths=box_lengths,
        box_shape=args.box_shape,
        ionic_strength_m=args.ionic_strength,
        neutralize=not args.no_neutralize,
        nonbonded_cutoff=args.cutoff,
        pme_order=args.pme_order,
        background_policy=args.background_policy,
        constraints=None if args.constraints == "none" else args.constraints,
        hmr=args.hmr,
        relax_steps=args.relax_steps,
        seed=args.seed,
    )
    save_prepared_system(prepared, out_dir, write_pdb=True)
    return {
        "mode": "biomolecule",
        "source": str(input_path),
        "out": str(out_dir),
        "atom_count": prepared.atom_count,
        "water_atoms": int(np.count_nonzero(prepared.water_mask)),
        "ion_atoms": int(np.count_nonzero(prepared.ion_mask)),
        "net_charge": float(np.sum(np.asarray(prepared.charges, dtype=np.float64))),
        "cell_lengths": (
            prepared.cell_lengths.tolist() if prepared.cell_lengths.size == 3 else None
        ),
        "constraints": int(prepared.constraints.shape[0]),
        "forcefield_files": [str(item) for item in ff_files],
        "builder_summary": prepared.metadata.source.get("builder_summary", {}),
    }


def _cmd_run(args: argparse.Namespace) -> dict[str, Any]:
    _select_device(args.device)
    if args.dcd_flush_interval <= 0:
        msg = "dcd_flush_interval must be positive"
        raise ValueError(msg)
    if args.log_flush_interval <= 0:
        msg = "log_flush_interval must be positive"
        raise ValueError(msg)
    prepared_dir = Path(args.prepared)
    if args.staged or args.protocol_json is not None:
        if args.resume_checkpoint is not None:
            msg = (
                "--resume-checkpoint is not supported with --staged or --protocol-json. "
                "Resume a direct run instead"
            )
            raise ValueError(msg)
        if args.protocol_json is not None:
            raw_cfg = json.loads(Path(args.protocol_json).read_text(encoding="utf-8"))
            cfg = StagedProtocolConfig(**raw_cfg)
        else:
            defaults = StagedProtocolConfig()
            diag_interval = (
                args.sample_interval
                if args.diagnostic_interval is None
                else args.diagnostic_interval
            )
            cfg = StagedProtocolConfig(
                minimize_steps=(
                    defaults.minimize_steps
                    if args.minimize_steps is None
                    else args.minimize_steps
                ),
                heat_steps=args.heat_steps,
                heat_start_temperature=args.heat_start_temp,
                heat_stages=args.heat_stages,
                equil_steps=(
                    defaults.equil_steps if args.equil_steps is None else args.equil_steps
                ),
                production_steps=args.steps,
                dt=args.dt,
                temperature=args.temperature,
                friction=args.friction,
                ensemble=args.ensemble,
                pressure_atm=args.pressure_atm,
                barostat_interval=args.barostat_interval,
                barostat_mode=args.barostat_mode,
                restraint_k=defaults.restraint_k if args.restraint_k is None else args.restraint_k,
                sample_interval=args.sample_interval,
                diagnostic_interval=diag_interval,
                seed=args.seed,
                require_production=not args.allow_nonproduction,
            )
        staged_result = run_staged_protocol(
            prepared_dir,
            config=cfg,
            npz_out=args.out,
            dcd_out=args.dcd_out,
            thermo_log_out=args.thermo_log_out,
            checkpoint_out=args.checkpoint_out,
            topology_out=args.topology_out,
            equilibrated_out=args.equilibrated_out,
            summary_out=args.summary_out,
            max_trajectory_bytes=args.max_trajectory_bytes,
            dcd_flush_interval=args.dcd_flush_interval,
            log_flush_interval=args.log_flush_interval,
        )
        return staged_result.summary

    if args.equilibrated_out is not None:
        msg = "--equilibrated-out is only supported with --staged or --protocol-json"
        raise ValueError(msg)
    if args.summary_out is not None:
        msg = "--summary-out is only supported with --staged or --protocol-json"
        raise ValueError(msg)

    ensemble = args.ensemble.strip().lower()
    protocol_overrides = _production_protocol(ensemble, args.barostat_mode)
    out_npz = None if args.out is None else Path(args.out)
    res = run_mlx(
        prepared_dir,
        out=out_npz,
        dcd_out=args.dcd_out,
        topology_out=args.topology_out,
        thermo_log_out=args.thermo_log_out,
        dcd_flush_interval=args.dcd_flush_interval,
        thermo_log_flush_interval=args.log_flush_interval,
        max_trajectory_bytes=args.max_trajectory_bytes,
        steps=args.steps,
        sample_interval=args.sample_interval,
        diagnostic_interval=args.diagnostic_interval,
        dt=args.dt,
        temperature=args.temperature,
        friction=args.friction,
        seed=args.seed,
        pressure_atm=args.pressure_atm,
        barostat_interval=args.barostat_interval,
        barostat_mode=args.barostat_mode if ensemble == "npt" else None,
        restraint_k=0.0 if args.restraint_k is None else args.restraint_k,
        require_production=not args.allow_nonproduction,
        minimize_steps=0 if args.minimize_steps is None else args.minimize_steps,
        equilibration_steps=0 if args.equil_steps is None else args.equil_steps,
        protocol_overrides=protocol_overrides,
        checkpoint_out=args.checkpoint_out,
        resume_checkpoint=args.resume_checkpoint,
    )

    final_state = res.final_state
    return {
        "prepared_dir": str(prepared_dir),
        "ensemble": ensemble,
        "steps": int(args.steps),
        "final_step": int(final_state.step),
        "final_time_ps": float(final_state.time),
        "out": None if out_npz is None else str(out_npz),
        "dcd_out": None if args.dcd_out is None else str(args.dcd_out),
        "topology_out": None if args.topology_out is None else str(args.topology_out),
        "thermo_log_out": None if args.thermo_log_out is None else str(args.thermo_log_out),
        "checkpoint_out": None if args.checkpoint_out is None else str(args.checkpoint_out),
    }


def _cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    target = Path(args.target)
    if target.is_dir() or target.name == JSON_NAME:
        prepared = load_prepared_system(target)
        metadata = prepared.metadata.to_json_dict()
        arrays = {
            name: np.asarray(getattr(prepared, name))
            for name in (*NPZ_ARRAY_NAMES, *OPTIONAL_NPZ_ARRAY_DEFAULTS)
        }
        readiness = artifact_readiness_report(
            metadata,
            require_production=True,
            arrays=arrays,
        )
        return {
            "kind": "prepared_system",
            "path": str(target),
            "atom_count": prepared.atom_count,
            "water_atoms": int(np.count_nonzero(prepared.water_mask)),
            "ion_atoms": int(np.count_nonzero(prepared.ion_mask)),
            "ligand_atoms": int(np.count_nonzero(prepared.ligand_mask)),
            "receptor_atoms": int(np.count_nonzero(prepared.receptor_mask)),
            "net_charge": float(np.sum(np.asarray(prepared.charges, dtype=np.float64))),
            "cell_lengths": (
                prepared.cell_lengths.tolist() if prepared.cell_lengths.size == 3 else None
            ),
            "bonds": int(prepared.bonds.shape[0]),
            "angles": int(prepared.angles.shape[0]),
            "dihedrals": int(prepared.dihedrals.shape[0]),
            "impropers": int(prepared.impropers.shape[0]),
            "constraints": int(prepared.constraints.shape[0]),
            "cmap_terms": int(prepared.charmm_cmap_terms.shape[0]),
            "nbfix_type_pairs": int(prepared.nbfix_type_pairs.shape[0]),
            "parameter_source": prepared.metadata.parameter_source,
            "readiness_status": readiness.status,
            "production_ready": len(readiness.blockers) == 0,
            "blockers": list(readiness.blockers),
        }

    suffix = target.suffix.lower()
    if suffix in _BIOMOLECULE_SUFFIXES:
        raw = load_structure(target)
        cleaned = clean_structure(raw, rebuild_missing_atoms=False)
        disulfide_dists: dict[tuple[tuple[str, int, str], tuple[str, int, str]], float | None] = {}
        for link in cleaned.covalent_links:
            if link.kind == "disulfide":
                key_a = (link.atom1[0], link.atom1[1], link.atom1[2])
                key_b = (link.atom2[0], link.atom2[1], link.atom2[2])
                disulfide_dists[(key_a, key_b)] = link.distance
                disulfide_dists[(key_b, key_a)] = link.distance
        disulfide_entries: list[dict[str, Any]] = []
        for res_a, res_b in cleaned.disulfides:
            dist = disulfide_dists.get((res_a, res_b))
            disulfide_entries.append(
                {
                    "a": list(res_a),
                    "b": list(res_b),
                    "distance_a": None if dist is None else round(float(dist), 3),
                }
            )
        return {
            "kind": "biomolecule_structure",
            "path": str(target),
            "chain_ids": [chain.chain_id for chain in raw.chains],
            "raw_atoms": raw.atom_count,
            "cleaned_atoms": cleaned.structure.atom_count,
            "removed_altlocs": cleaned.removed_altlocs,
            "disulfides": disulfide_entries,
            "missing_loops": [
                {
                    "chain": loop.chain_id,
                    "before_resid": loop.before_resid,
                    "after_resid": loop.after_resid,
                    "c_n_distance_a": round(float(loop.c_n_distance), 3),
                    "missing_residue_count_estimate": loop.missing_residue_count_estimate,
                }
                for loop in cleaned.missing_loops
            ],
            "missing_heavy_residues": len(cleaned.missing_atoms.missing_by_residue),
            "box_lengths": None if raw.box_lengths is None else raw.box_lengths.tolist(),
        }

    if suffix in _SMALL_MOLECULE_SUFFIXES:
        mol = prepare_molecule_from_file(target)
        return {
            "kind": "molecule_structure",
            "path": str(target),
            "name": mol.name,
            "atom_count": mol.atom_count,
            "total_charge": mol.total_charge,
            "elements": sorted(set(mol.symbols)),
            "bond_count": int(mol.bonds.shape[0]),
        }

    if suffix == ".dcd":
        dcd = read_dcd_frames(target)
        return {
            "kind": "dcd_trajectory",
            "path": str(target),
            "n_frames": dcd.n_frames,
            "n_atoms": dcd.n_atoms,
            "dt": dcd.dt,
            "istart": dcd.istart,
            "nsavc": dcd.nsavc,
            "has_unit_cell": dcd.unit_cell_lengths is not None,
            "first_cell": (
                None if dcd.unit_cell_lengths is None else dcd.unit_cell_lengths[0].tolist()
            ),
        }

    if suffix == ".npz":
        try:
            traj = load_npz_trajectory(target)
            return {
                "kind": "npz_trajectory",
                "path": str(target),
                "n_frames": int(traj.sampled_positions.shape[0]),
                "n_atoms": int(traj.sampled_positions.shape[1]),
                "steps": traj.sampled_steps.tolist(),
                "final_potential_energy": (
                    float(traj.potential_energy[-1]) if traj.potential_energy.size else None
                ),
            }
        except Exception:
            ckpt = load_simulation_checkpoint(target)
            return {
                "kind": "simulation_checkpoint",
                "path": str(target),
                "n_atoms": int(ckpt.positions.shape[0]),
                "step": int(ckpt.step),
                "time_ps": float(ckpt.time),
                "force_terms": list(ckpt.force_terms),
            }

    if suffix == ".xml":
        ff = XMLForceField(target)
        return {
            "kind": "forcefield_xml",
            "path": str(target),
            "atom_types": len(ff.atom_types),
            "residues": len(ff.residues),
            "patches": len(ff.patches),
            "nbfix_pairs": len(ff.nbfix_pairs),
            "cmap_maps": len(ff.cmap_maps),
        }

    msg = f"unsupported inspection target {target}"
    raise ValueError(msg)


def _format_human_summary(payload: dict[str, Any]) -> str:
    lines = []
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, sort_keys=True)
        else:
            rendered = str(value)
        lines.append(f"{key}: {rendered}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``mlx-atomistic`` CLI argument parser.

    Returns:
        Configured `argparse.ArgumentParser` with ``prep``, ``run``, and
        ``inspect`` subcommands.
    """

    parser = argparse.ArgumentParser(
        prog="mlx-atomistic",
        description="Apple Silicon-native atomistic preparation, simulation, and inspection CLI.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep_p = subparsers.add_parser(
        "prep",
        help="Prepare a raw PDB, mmCIF, XYZ, SDF, MOL2, or SMILES input without OpenMM.",
    )
    prep_p.add_argument("input", nargs="?", default=None, help="Input structure file path.")
    prep_p.add_argument("--smiles", default=None, help="SMILES string for 3D molecule build.")
    prep_p.add_argument("-o", "--out", required=True, help="Output directory or file path.")
    prep_p.add_argument(
        "--ff",
        action="append",
        default=None,
        help="OpenMM-format force-field XML path or bundled name (repeatable).",
    )
    prep_p.add_argument("--chains", default=None, help="Comma-separated chain IDs to retain.")
    prep_p.add_argument("--ph", type=float, default=7.4, help="Target pH for protonation.")
    prep_p.add_argument(
        "--variant",
        action="append",
        default=None,
        help="Explicit residue protonation override CHAIN:RESID=VARIANT (repeatable).",
    )
    prep_p.add_argument(
        "--keep-water",
        choices=("none", "all", "buried"),
        default="none",
        help="Crystal water retention policy.",
    )
    prep_p.add_argument(
        "--buried-water-cutoff",
        type=float,
        default=4.0,
        help="Distance cutoff in Angstrom for --keep-water buried.",
    )
    prep_p.add_argument("--keep-heterogen", action="append", default=None)
    prep_p.add_argument("--strip-heterogen", action="append", default=None)
    prep_p.add_argument("--cap-termini", action="store_true", help="Cap termini with ACE/NME.")
    prep_p.add_argument("--no-rebuild-missing-atoms", action="store_true")
    prep_p.add_argument("--no-solvate", action="store_true", help="Skip solvation and ionization.")
    prep_p.add_argument("--padding", type=float, default=10.0, help="Water padding in Angstrom.")
    prep_p.add_argument("--box", default=None, help="Explicit box lengths Lx,Ly,Lz in Angstrom.")
    prep_p.add_argument(
        "--box-shape",
        choices=("orthorhombic", "cubic"),
        default="orthorhombic",
    )
    prep_p.add_argument("--ionic-strength", type=float, default=0.15, help="Salt molarity (M).")
    prep_p.add_argument("--no-neutralize", action="store_true")
    prep_p.add_argument(
        "--background-policy",
        choices=("reject_non_neutral", "uniform_neutralizing_plasma"),
        default="reject_non_neutral",
        help="PME net-charge handling policy.",
    )
    prep_p.add_argument("--cutoff", type=float, default=9.0, help="Nonbonded cutoff in Angstrom.")
    prep_p.add_argument("--pme-order", type=int, choices=(2, 4, 5), default=5)
    prep_p.add_argument(
        "--constraints",
        choices=("hbonds", "allbonds", "none"),
        default="hbonds",
    )
    prep_p.add_argument("--hmr", action="store_true", help="Enable hydrogen mass repartitioning.")
    prep_p.add_argument("--relax-steps", type=int, default=0, help="Optional L-BFGS clash steps.")
    prep_p.add_argument("--seed", type=int, default=7)
    prep_p.add_argument(
        "--charge",
        type=int,
        default=None,
        help="Optional explicit total charge override for small molecules.",
    )
    prep_p.add_argument("--molecule", action="store_true", help="Force zero-FF molecule import.")
    prep_p.add_argument("--no-optimize-smiles", action="store_true")
    prep_p.add_argument("--charmm-str", action="append", default=None)
    prep_p.add_argument("--charmm-prm", action="append", default=None)
    prep_p.add_argument("--charmm-residue", action="append", default=None)

    run_p = subparsers.add_parser(
        "run",
        help="Run direct or staged MD on a prepared artifact directory.",
    )
    run_p.add_argument("prepared", help="Prepared system directory.")
    run_p.add_argument("-o", "--out", default=None, help="Optional output .npz trajectory path.")
    run_p.add_argument("--ensemble", choices=("nvt", "npt"), default="nvt")
    run_p.add_argument("--steps", type=int, default=1000, help="Production step count.")
    run_p.add_argument("--dt", type=float, default=0.002, help="Timestep in picoseconds.")
    run_p.add_argument("--temperature", type=float, default=300.0, help="Temperature in Kelvin.")
    run_p.add_argument("--friction", type=float, default=1.0, help="Langevin friction (1/ps).")
    run_p.add_argument("--pressure-atm", type=float, default=1.0, help="Pressure in atm for NPT.")
    run_p.add_argument("--barostat-interval", type=int, default=25)
    run_p.add_argument(
        "--barostat-mode",
        choices=("isotropic", "anisotropic", "membrane"),
        default="isotropic",
    )
    run_p.add_argument("--sample-interval", type=int, default=50)
    run_p.add_argument("--diagnostic-interval", type=int, default=None)
    run_p.add_argument(
        "--minimize-steps",
        type=int,
        default=None,
        help="Minimization steps (defaults to 200 for --staged, 0 otherwise).",
    )
    run_p.add_argument(
        "--equil-steps",
        type=int,
        default=None,
        help="Equilibration steps (defaults to 500 for --staged, 0 otherwise).",
    )
    run_p.add_argument(
        "--restraint-k",
        type=float,
        default=None,
        help="Positional restraint force constant (defaults to 5.0 for --staged, 0.0 otherwise).",
    )
    run_p.add_argument("--seed", type=int, default=7)
    run_p.add_argument("--dcd-out", default=None, help="Streamed DCD trajectory output path.")
    run_p.add_argument("--topology-out", default=None, help="Optional view.pdb topology path.")
    run_p.add_argument("--thermo-log-out", default=None, help="CSV scalar log output path.")
    run_p.add_argument(
        "--equilibrated-out",
        default=None,
        help="Optional directory to persist equilibrated prepared system (--staged only).",
    )
    run_p.add_argument(
        "--summary-out",
        default=None,
        help="Optional JSON summary output path (--staged only).",
    )
    run_p.add_argument(
        "--max-trajectory-bytes",
        type=int,
        default=None,
        help="Optional hard byte budget checked before exporting trajectories.",
    )
    run_p.add_argument(
        "--dcd-flush-interval",
        type=int,
        default=32,
        help="Flush and update DCD headers every N streamed frames (default: 32).",
    )
    run_p.add_argument(
        "--log-flush-interval",
        type=int,
        default=32,
        help="Flush scalar thermodynamic logs every N diagnostic rows (default: 32).",
    )
    run_p.add_argument("--checkpoint-out", default=None)
    run_p.add_argument("--resume-checkpoint", default=None)
    run_p.add_argument("--device", choices=("cpu", "gpu"), default=None)
    run_p.add_argument("--allow-nonproduction", action="store_true")
    run_p.add_argument(
        "--staged",
        action="store_true",
        help="Run minimize -> restrained heat -> equilibrate -> production stages.",
    )
    run_p.add_argument("--heat-steps", type=int, default=500)
    run_p.add_argument("--heat-start-temp", type=float, default=50.0)
    run_p.add_argument("--heat-stages", type=int, default=5)
    run_p.add_argument("--protocol-json", default=None, help="JSON config for staged protocol.")

    inspect_p = subparsers.add_parser(
        "inspect",
        help="Inspect a prepared artifact, PDB/mmCIF, small molecule, DCD, NPZ, or FF XML.",
    )
    inspect_p.add_argument("target", help="Path to inspect.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``mlx-atomistic`` command-line tool.

    Args:
        argv: Optional sequence of CLI argument strings. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (``0`` on success).
    """

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "prep":
        payload = _cmd_prep(args)
    elif args.command == "run":
        token = _trajectory_notice.set(sys.stderr)
        try:
            payload = _cmd_run(args)
        finally:
            _trajectory_notice.reset(token)
    elif args.command == "inspect":
        payload = _cmd_inspect(args)
    else:
        msg = f"unknown command {args.command!r}"
        raise ValueError(msg)

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_human_summary(payload))
    return 0


__all__ = [
    "StagedProtocolConfig",
    "StagedProtocolResult",
    "build_parser",
    "main",
    "run_staged_protocol",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
