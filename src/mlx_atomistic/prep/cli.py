"""Command-line interface for native structure preparation, simulation, and inspection."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic.artifacts import artifact_readiness_report
from mlx_atomistic.io import (
    StreamingDCDReporter,
    load_npz_trajectory,
    load_simulation_checkpoint,
    read_dcd_frames,
    write_xyz,
)
from mlx_atomistic.md import (
    LangevinThermostat,
    MonteCarloBarostat,
    ReporterEvent,
    simulate_npt,
    simulate_nvt,
)
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.neighbors import NeighborListManager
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
    _pressure_atm_to_internal,
    _protected_prepared_inputs,
    _validate_output_paths,
    build_mlx_simulation_bundle,
    run_mlx,
)
from mlx_atomistic.prep.schema import PreparedSystem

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


class _CSVThermoReporter:
    """Lightweight CSV scalar reporter for CLI staged runs."""

    FIELDS = (
        "stage",
        "step",
        "time",
        "ensemble",
        "potential_energy",
        "kinetic_energy",
        "total_energy",
        "temperature",
        "pressure",
        "volume",
        "constraint_max_error",
    )

    def __init__(self, path: Path, *, flush_interval: int = 1) -> None:
        if flush_interval < 1:
            msg = "flush_interval must be a positive integer"
            raise ValueError(msg)
        self._path = path
        self._stage = "production"
        self._flush_interval = int(flush_interval)
        self._record_count = 0
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self._path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=list(self.FIELDS))
        self._writer.writeheader()
        self._handle.flush()

    def set_stage(self, stage: str) -> None:
        self._stage = stage

    def __call__(self, event: ReporterEvent) -> None:
        if event.event_type != "diagnostic":
            return

        def _val(item: Any) -> float | None:
            if item is None:
                return None
            arr = np.asarray(item)
            return float(arr.item()) if arr.shape == () else None

        volume = None if event.cell is None else _val(event.cell.volume)
        self._writer.writerow(
            {
                "stage": self._stage,
                "step": int(event.step),
                "time": float(event.time),
                "ensemble": str(event.ensemble),
                "potential_energy": _val(event.potential_energy),
                "kinetic_energy": _val(event.kinetic_energy),
                "total_energy": _val(event.total_energy),
                "temperature": _val(event.temperature),
                "pressure": _val(event.pressure),
                "volume": volume,
                "constraint_max_error": _val(event.constraint_max_error),
            }
        )
        self._record_count += 1
        if self._record_count % self._flush_interval == 0:
            self._handle.flush()

    def flush(self) -> None:
        self._handle.flush()

    def close(self) -> None:
        try:
            self._handle.flush()
        finally:
            self._handle.close()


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


def _build_stage_neighbor_manager(
    bundle: Any,
    *,
    fixed_cell: bool = True,
) -> NeighborListManager | None:
    if bundle.system.cell is None:
        return None
    cutoffs = [
        float(term.cutoff)
        for term in bundle.force_terms
        if getattr(term, "cutoff", None) is not None
    ]
    if not cutoffs:
        return None
    cutoff = cutoffs[0]
    single_cutoff = all(np.isclose(value, cutoff, rtol=1e-6, atol=1e-7) for value in cutoffs[1:])
    if not single_cutoff:
        cutoff = max(cutoffs)
    skin = 3.5 if cutoff >= 10.0 else 2.0
    if not bundle.system.cell.is_orthorhombic:
        return NeighborListManager(
            bundle.system.cell,
            cutoff=cutoff,
            skin=skin,
            backend="periodic_cell_list",
        )
    pme_terms = [
        t for t in bundle.force_terms if getattr(t, "electrostatics", None) == "pme"
    ]
    pme_term = pme_terms[0] if len(pme_terms) == 1 else None
    is_gpu = "gpu" in str(mx.default_device()).lower()
    min_box = float(np.min(np.asarray(bundle.system.cell.lengths, dtype=np.float32)))
    box_margin = 1.0 if fixed_cell else 1.10
    n_atoms = int(bundle.system.positions.shape[0])
    if (
        is_gpu
        and single_cutoff
        and pme_term is not None
        and getattr(pme_term, "pme_plan", None) is not None
        and n_atoms >= 2_000
        and 6.0 <= cutoff <= 15.0
        and 2.0 * (cutoff + skin) * box_margin < min_box - 1.0e-4
        and getattr(pme_term, "_aligned_lj_exclusion_pairs", None) is not None
        and getattr(pme_term, "_aligned_lj_one_four_pairs", None) is not None
        and int(getattr(getattr(pme_term, "topology", None), "n_atoms", 0)) == n_atoms
        and int(getattr(pme_term, "nbfix_pairs", np.empty((0, 2))).shape[0]) == 0
    ):
        return NeighborListManager(
            bundle.system.cell,
            cutoff=cutoff,
            skin=skin,
            backend="mlx_interaction32",
            displacement_check_backend="mlx_scalar",
            interaction32_exclusion_pairs=pme_term._aligned_lj_exclusion_pairs,
            interaction32_one_four_pairs=pme_term._aligned_lj_one_four_pairs,
        )
    return NeighborListManager(
        bundle.system.cell,
        cutoff=cutoff,
        skin=skin,
        backend="mlx_cell_pairs",
    )


def run_staged_protocol(
    prepared_dir: str | Path,
    *,
    config: StagedProtocolConfig,
    out_dir: str | Path,
    dcd_out: str | Path | None = None,
    thermo_log_out: str | Path | None = None,
    checkpoint_out: str | Path | None = None,
    save_npz: bool = True,
    save_equilibrated_prepared: bool = True,
    dcd_flush_interval: int = 32,
    log_flush_interval: int = 32,
) -> dict[str, Any]:
    """Execute a staged minimize, heat, equilibrate, and production MD workflow.

    Args:
        prepared_dir: Directory containing ``prepared_system.json`` and
            ``prepared_system.npz``.
        config: Staged protocol parameters.
        out_dir: Output directory for stage summaries, trajectory, and ``view.pdb``.
        dcd_out: Optional path for streamed production DCD coordinates.
            Defaults to ``<out_dir>/production.dcd``.
        thermo_log_out: Optional path for CSV scalar thermodynamic log.
            Defaults to ``<out_dir>/thermo.csv``.
        checkpoint_out: Optional path for saving the final production checkpoint.
        save_npz: Write ``<out_dir>/production.npz`` when ``True``. Defaults to
            ``True``.
        save_equilibrated_prepared: Persist the intermediate
            ``<out_dir>/equilibrated_prepared`` directory between equilibration
            and production when ``True``. Defaults to ``True``.
        dcd_flush_interval: Frame cadence for updating DCD headers and flushing
            streamed coordinates. Defaults to ``32``.
        log_flush_interval: Record cadence for flushing the CSV thermodynamic
            log. Defaults to ``32``.

    Returns:
        Summary dictionary describing every completed stage and output artifact.
    """

    ensemble = config.ensemble.strip().lower()
    if ensemble not in {"nvt", "npt"}:
        msg = f"unsupported ensemble {config.ensemble!r}, expected 'nvt' or 'npt'"
        raise ValueError(msg)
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

    prepared_path = Path(prepared_dir)
    prepared = load_prepared_system(prepared_path)
    if ensemble == "npt" and prepared.cell_lengths.size != 3:
        msg = "NPT ensemble requires a periodic system with a 3D unit cell"
        raise ValueError(msg)

    target_dir = Path(out_dir)
    input_base = prepared_path.parent if prepared_path.is_file() else prepared_path
    view_pdb = target_dir / "view.pdb"
    dcd_path = target_dir / "production.dcd" if dcd_out is None else Path(dcd_out)
    log_path = target_dir / "thermo.csv" if thermo_log_out is None else Path(thermo_log_out)
    prod_npz_path = (target_dir / "production.npz") if save_npz else None
    summary_path = target_dir / "staged_run_summary.json"
    staged_outputs: dict[str, str | Path | None] = {
        "view_pdb": view_pdb,
        "dcd_out": dcd_path,
        "thermo_log_out": log_path,
        "out": prod_npz_path,
        "checkpoint_out": checkpoint_out,
        "staged_run_summary": summary_path,
    }
    staged_reserved_dirs: dict[str, str | Path | None] = {
        "prepared_dir": input_base,
        "out_dir": target_dir,
    }
    if save_equilibrated_prepared:
        eq_dir = target_dir / "equilibrated_prepared"
        staged_reserved_dirs["equilibrated_prepared_dir"] = eq_dir
        staged_outputs["equilibrated_prepared_json"] = eq_dir / JSON_NAME
        staged_outputs["equilibrated_prepared_npz"] = eq_dir / NPZ_NAME
    _validate_output_paths(
        staged_outputs,
        protected_inputs=_protected_prepared_inputs(
            prepared_path,
            base_dir=input_base,
            metadata=prepared.metadata.to_json_dict(),
        ),
        reserved_dirs=staged_reserved_dirs,
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    write_view_pdb(view_pdb, prepared)
    thermo_reporter = _CSVThermoReporter(log_path, flush_interval=log_flush_interval)

    stages_summary: list[dict[str, Any]] = []
    current_prepared = prepared
    try:
        # Stage 1: energy minimization.
        if config.minimize_steps > 0:
            bundle = build_mlx_simulation_bundle(
                current_prepared,
                require_production=config.require_production,
                restraint_k=config.restraint_k,
            )
            nbr = _build_stage_neighbor_manager(bundle)
            min_res = minimize_energy(
                bundle.system.positions,
                bundle.force_terms,
                cell=bundle.system.cell,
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
            pos_np = np.asarray(min_pos, dtype=np.float32)
            current_prepared = replace(
                current_prepared,
                positions=pos_np,
                reference_positions=pos_np.copy(),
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
        current_velocities: np.ndarray | None = None
        if config.heat_steps > 0:
            n_ramps = min(max(1, int(config.heat_stages)), int(config.heat_steps))
            steps_per_ramp = config.heat_steps // n_ramps
            temps = np.linspace(
                float(config.heat_start_temperature),
                float(config.temperature),
                n_ramps,
            )
            bundle = build_mlx_simulation_bundle(
                current_prepared,
                require_production=config.require_production,
                restraint_k=config.restraint_k,
            )
            nbr = _build_stage_neighbor_manager(bundle)
            pos = bundle.system.positions
            vel = mx.zeros_like(pos)
            for idx, ramp_temp in enumerate(temps):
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
                    retain_sampled_frames=False,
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
                    reporters=(thermo_reporter,),
                )
                pos = heat_res.final_state.positions
                vel = heat_res.final_state.velocities
            pos_np = np.asarray(pos, dtype=np.float32)
            current_velocities = np.asarray(vel, dtype=np.float32)
            current_prepared = replace(
                current_prepared,
                positions=pos_np,
                velocities=current_velocities,
            )
            stages_summary.append(
                {
                    "stage": "heat",
                    "steps": int(config.heat_steps),
                    "start_temperature_k": float(config.heat_start_temperature),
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
                )
                use_npt_stage = ensemble == "npt" and bundle.system.cell is not None
                nbr = _build_stage_neighbor_manager(bundle, fixed_cell=not use_npt_stage)
                thermo_reporter.set_stage(f"equil_{idx + 1}")
                vel_in = (
                    mx.array(current_velocities, dtype=mx.float32)
                    if current_velocities is not None
                    else mx.zeros_like(bundle.system.positions)
                )
                sim_cfg = bundle.simulation_config(
                    dt=config.dt,
                    steps=eq_steps,
                    sample_interval=max(1, eq_steps),
                    diagnostic_interval=max(1, min(config.diagnostic_interval, eq_steps)),
                    pressure_diagnostics=False,
                    retain_sampled_frames=False,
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
                        reporters=(thermo_reporter,),
                    )
                    eq_pos = np.asarray(eq_res.final_state.positions, dtype=np.float32)
                    current_velocities = np.asarray(eq_res.final_state.velocities, dtype=np.float32)
                    final_lengths = np.asarray(eq_res.final_cell.lengths, dtype=np.float32)
                    current_prepared = replace(
                        current_prepared,
                        positions=eq_pos,
                        velocities=current_velocities,
                        cell_lengths=final_lengths,
                        cell_matrix=np.diag(final_lengths).astype(np.float32),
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
                        reporters=(thermo_reporter,),
                    )
                    eq_pos = np.asarray(eq_res.final_state.positions, dtype=np.float32)
                    current_velocities = np.asarray(eq_res.final_state.velocities, dtype=np.float32)
                    current_prepared = replace(
                        current_prepared,
                        positions=eq_pos,
                        velocities=current_velocities,
                    )
            stages_summary.append(
                {
                    "stage": "equilibrate",
                    "steps": int(config.equil_steps),
                    "ensemble": ensemble,
                    "restraint_release_scales": list(release_scales),
                }
            )

        # Stage 4: unrestrained production with streaming DCD.
        prod_dir: Path | None = None
        prod_input: Path | PreparedSystem
        if save_equilibrated_prepared:
            prod_dir = target_dir / "equilibrated_prepared"
            save_prepared_system(current_prepared, prod_dir)
            prod_input = prod_dir
        else:
            prod_input = current_prepared
        protocol_overrides = (
            {
                "ensemble": "NPT",
                "proof_mode": "short_npt",
                "barostat": config.barostat_mode,
                "npt_barostat": True,
            }
            if ensemble == "npt" and current_prepared.cell_lengths.size == 3
            else None
        )
        thermo_reporter.set_stage("production")
        prod_cell = None
        if current_prepared.cell_lengths.size == 3:
            from mlx_atomistic.core import Cell

            prod_cell = Cell.orthorhombic(current_prepared.cell_lengths.tolist())
        with StreamingDCDReporter(
            dcd_path,
            dt=config.dt,
            cell=prod_cell,
            flush_interval=dcd_flush_interval,
            n_atoms=current_prepared.atom_count,
            nsavc=config.sample_interval,
        ) as dcd_reporter:
            prod_res = run_mlx(
                prod_input,
                out=prod_npz_path,
                save_npz=save_npz,
                retain_sampled_frames=save_npz,
                steps=config.production_steps,
                sample_interval=config.sample_interval,
                diagnostic_interval=config.diagnostic_interval,
                dt=config.dt,
                temperature=config.temperature,
                friction=config.friction,
                seed=config.seed + 1000,
                pressure_atm=config.pressure_atm,
                barostat_interval=config.barostat_interval,
                barostat_mode=config.barostat_mode if protocol_overrides is not None else None,
                restraint_k=0.0,
                require_production=config.require_production,
                minimize_steps=0,
                equilibration_steps=0,
                protocol_overrides=protocol_overrides,
                reporters=(dcd_reporter, thermo_reporter),
                checkpoint_out=checkpoint_out,
            )
            prod_frames = dcd_reporter.frame_count
        final_step = int(prod_res.final_state.step)
        stages_summary.append(
            {
                "stage": "production",
                "steps": int(config.production_steps),
                "ensemble": ensemble,
                "final_step": final_step,
                "dcd_frames": int(prod_frames),
            }
        )
    finally:
        thermo_reporter.close()

    summary = {
        "prepared_dir": str(prepared_path),
        "out_dir": str(target_dir),
        "view_pdb": str(view_pdb),
        "dcd_out": str(dcd_path),
        "thermo_log_out": str(log_path),
        "trajectory_npz": None if prod_npz_path is None else str(prod_npz_path),
        "equilibrated_prepared_dir": None if prod_dir is None else str(prod_dir),
        "checkpoint_out": None if checkpoint_out is None else str(checkpoint_out),
        "stages": stages_summary,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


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
        out_dir = Path(args.out) if args.out is not None else prepared_dir / "staged_run"
        return run_staged_protocol(
            prepared_dir,
            config=cfg,
            out_dir=out_dir,
            dcd_out=args.dcd_out,
            thermo_log_out=args.thermo_log_out,
            checkpoint_out=args.checkpoint_out,
            save_npz=not args.no_npz,
            save_equilibrated_prepared=not args.no_equilibrated_prepared,
            dcd_flush_interval=args.dcd_flush_interval,
            log_flush_interval=args.log_flush_interval,
        )

    if args.no_equilibrated_prepared:
        msg = "--no-equilibrated-prepared is only supported with --staged or --protocol-json"
        raise ValueError(msg)

    ensemble = args.ensemble.strip().lower()
    protocol_overrides = (
        {
            "ensemble": "NPT",
            "proof_mode": "short_npt",
            "barostat": args.barostat_mode,
            "npt_barostat": True,
        }
        if ensemble == "npt"
        else None
    )
    if args.no_npz:
        if args.out is not None:
            msg = "--out cannot be combined with --no-npz in direct run mode"
            raise ValueError(msg)
        if args.dcd_out is None and args.thermo_log_out is None and args.checkpoint_out is None:
            msg = (
                "--no-npz requires at least one output sink "
                "(--dcd-out, --thermo-log-out, or --checkpoint-out)"
            )
            raise ValueError(msg)
        out_npz: Path | None = None
        save_npz = False
        retain_frames = False
    else:
        out_npz = Path(args.out) if args.out is not None else prepared_dir / "trajectory.npz"
        save_npz = True
        retain_frames = True
    res = run_mlx(
        prepared_dir,
        out=out_npz,
        save_npz=save_npz,
        retain_sampled_frames=retain_frames,
        dcd_out=args.dcd_out,
        thermo_log_out=args.thermo_log_out,
        dcd_flush_interval=args.dcd_flush_interval,
        thermo_log_flush_interval=args.log_flush_interval,
        steps=args.steps,
        sample_interval=args.sample_interval,
        diagnostic_interval=args.diagnostic_interval,
        dt=args.dt,
        temperature=args.temperature,
        friction=args.friction,
        seed=args.seed,
        pressure_atm=args.pressure_atm,
        barostat_interval=args.barostat_interval,
        barostat_mode=args.barostat_mode if protocol_overrides is not None else None,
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
    run_p.add_argument("-o", "--out", default=None, help="Output .npz path or staged output dir.")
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
    run_p.add_argument("--thermo-log-out", default=None, help="CSV scalar log output path.")
    run_p.add_argument(
        "--no-npz",
        action="store_true",
        help="Skip writing a .npz trajectory archive.",
    )
    run_p.add_argument(
        "--no-equilibrated-prepared",
        action="store_true",
        help="Skip writing the intermediate equilibrated_prepared directory in staged runs.",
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
        payload = _cmd_run(args)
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
    "build_parser",
    "main",
    "run_staged_protocol",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
