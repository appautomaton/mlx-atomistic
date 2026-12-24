"""High-level native zero-OpenMM biomolecular preparation pipeline."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from mlx_atomistic.forcefields import HarmonicBondPotential
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.builder._protonation import add_hydrogens
from mlx_atomistic.prep.builder._solvate import BoxShape, solvate_and_ionize
from mlx_atomistic.prep.builder._structure import (
    WaterRetentionMode,
    clean_structure,
    load_structure,
)
from mlx_atomistic.prep.builder._xml_ff import XMLForceField
from mlx_atomistic.prep.runner import build_mlx_simulation_bundle
from mlx_atomistic.prep.schema import PreparedSystem

DEFAULT_FORCEFIELD_FILES: tuple[str, ...] = (
    "amber14/protein.ff14SB.xml",
    "amber14/tip3p.xml",
)


def prepare_pdb(
    pdb_path: str | Path,
    *,
    forcefield_files: Sequence[str | Path] | None = None,
    chains: Sequence[str] | None = None,
    ph: float = 7.4,
    residue_variants: Mapping[tuple[str, int] | tuple[str, int, str], str] | None = None,
    keep_water: WaterRetentionMode = "none",
    buried_water_cutoff: float = 4.0,
    keep_heterogens: Collection[str] | None = None,
    strip_heterogens: Collection[str] | None = None,
    cap_termini: bool = False,
    rebuild_missing_atoms: bool = True,
    solvate: bool = True,
    padding: float = 10.0,
    box_lengths: Sequence[float] | None = None,
    box_shape: BoxShape = "orthorhombic",
    ionic_strength_m: float = 0.15,
    neutralize: bool = True,
    nonbonded_cutoff: float = 9.0,
    pme_order: int = 5,
    ewald_error_tolerance: float = 5.0e-4,
    background_policy: str = "reject_non_neutral",
    constraints: str | None = "hbonds",
    rigid_water: bool = True,
    hmr: bool = False,
    hmr_hydrogen_mass: float = 3.0,
    relax_steps: int = 0,
    seed: int = 7,
    use_gemmi: bool | None = None,
) -> PreparedSystem:
    """Prepare a PDB or mmCIF structure natively without OpenMM into a ``PreparedSystem``.

    Args:
        pdb_path: Input ``.pdb``, ``.ent``, ``.cif``, or ``.mmcif`` structure path.
        forcefield_files: Sequence of OpenMM-format XML force-field files or
            bundled names. Defaults to ``("amber14/protein.ff14SB.xml",
            "amber14/tip3p.xml")``.
        chains: Optional subset of chain IDs to retain.
        ph: Target solution pH for default protonation states.
        residue_variants: Optional explicit variant mapping keyed by
            ``(chain_id, resid)`` or ``(chain_id, resid, insertion_code)``.
        keep_water: Crystal water retention mode (``"none"``, ``"all"``, or
            ``"buried"``).
        buried_water_cutoff: Distance cutoff in Angstrom for ``keep_water="buried"``.
        keep_heterogens: Optional whitelist of non-water heterogen residue names.
        strip_heterogens: Optional blacklist of heterogen residue names to strip.
        cap_termini: If ``True``, cap open termini and chain breaks with ``ACE``
            and ``NME``.
        rebuild_missing_atoms: If ``True``, reconstruct missing heavy sidechain
            atoms and missing C-terminal ``OXT``.
        solvate: If ``True``, solvate in periodic TIP3P water and add counterions
            and salt to ``ionic_strength_m``.
        padding: Periodic box padding in Angstrom when ``solvate=True`` and
            ``box_lengths`` is ``None``.
        box_lengths: Optional explicit orthorhombic box dimensions in Angstrom.
        box_shape: ``"orthorhombic"`` or ``"cubic"`` box shape when using ``padding``.
        ionic_strength_m: Target salt concentration in molar (mol/L).
        neutralize: If ``True``, add counterions to reach net zero charge.
        nonbonded_cutoff: Nonbonded cutoff radius in Angstrom.
        pme_order: B-spline PME assignment order (2, 4, or 5).
        ewald_error_tolerance: Ewald direct-space error tolerance.
        background_policy: PME non-neutral charge policy.
        constraints: Bond constraint mode (``"hbonds"``, ``"allbonds"``, or ``"none"``).
        rigid_water: If ``True``, apply SETTLE-compatible rigid water constraints.
        hmr: If ``True``, apply hydrogen mass repartitioning to solute hydrogens.
        hmr_hydrogen_mass: Target repartitioned hydrogen mass in Dalton.
        relax_steps: Optional native L-BFGS clash-relaxation step count.
        seed: Deterministic random seed for solvent ion placement.
        use_gemmi: Optional gemmi parser control passed to ``load_structure``.

    Returns:
        Validated production ``PreparedSystem`` ready for ``run_mlx`` or saving.
    """

    if relax_steps < 0:
        msg = f"relax_steps must be non-negative, got {relax_steps}"
        raise ValueError(msg)

    ff_specs = DEFAULT_FORCEFIELD_FILES if forcefield_files is None else tuple(forcefield_files)
    ff = XMLForceField(*ff_specs)

    raw = load_structure(pdb_path, use_gemmi=use_gemmi)
    cleaned = clean_structure(
        raw,
        chains=chains,
        keep_water=keep_water,
        buried_water_cutoff=buried_water_cutoff,
        keep_heterogens=keep_heterogens,
        strip_heterogens=strip_heterogens,
        cap_termini=cap_termini,
        rebuild_missing_atoms=rebuild_missing_atoms,
    )
    protonated = add_hydrogens(
        cleaned.structure,
        ph=ph,
        residue_variants=residue_variants,
        custom_templates=ff.residues,
    )

    if solvate:
        built = solvate_and_ionize(
            protonated,
            padding=padding,
            box_lengths=box_lengths,
            box_shape=box_shape,
            ionic_strength_m=ionic_strength_m,
            neutralize=neutralize,
            forcefield=ff,
            seed=seed,
        )
    else:
        built = protonated
        if box_lengths is not None:
            arr = np.asarray(box_lengths, dtype=np.float64)
            if arr.shape != (3,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
                msg = "box_lengths must contain three finite positive numbers"
                raise ValueError(msg)
            built.box_lengths = arr
            built.box_matrix = np.diag(arr)
        else:
            built.box_lengths = None
            built.box_matrix = None

    prepared = ff.create_prepared_system(
        built,
        constraints=constraints,
        rigid_water=rigid_water,
        nonbonded_cutoff=nonbonded_cutoff,
        pme_order=pme_order,
        ewald_error_tolerance=ewald_error_tolerance,
        background_policy=background_policy,
        hmr=hmr,
        hmr_hydrogen_mass=hmr_hydrogen_mass,
    )

    source_meta = dict(prepared.metadata.source)
    source_meta["builder_summary"] = {
        "removed_altlocs": cleaned.removed_altlocs,
        "kept_waters": cleaned.kept_waters,
        "removed_waters": cleaned.removed_waters,
        "disulfide_count": len(cleaned.disulfides),
        "missing_loop_count": len(cleaned.missing_loops),
        "rebuilt_heavy_residue_count": len(cleaned.missing_atoms.rebuilt_by_residue),
        "rebuilt_oxt_count": len(cleaned.missing_atoms.rebuilt_oxt),
        "capped_termini_count": len(cleaned.capped_termini),
        "solvated": bool(solvate),
        "relax_steps": int(relax_steps),
    }
    prepared = replace(
        prepared,
        metadata=replace(prepared.metadata, source=source_meta),
    )

    if relax_steps > 0:
        bundle = build_mlx_simulation_bundle(prepared, require_production=False)
        min_terms = list(bundle.force_terms)
        if prepared.constraints.shape[0] > 0:
            # Hold constrained distances (H-bonds and rigid waters) stiff during L-BFGS.
            min_terms.append(
                HarmonicBondPotential(
                    prepared.constraints,
                    k=np.full((prepared.constraints.shape[0],), 5000.0, dtype=np.float32),
                    length=prepared.constraint_distance,
                    name="constraint_relax_penalty",
                )
            )
        neighbor_manager = (
            NeighborListManager(
                cell=bundle.system.cell,
                cutoff=float(nonbonded_cutoff),
                skin=2.0,
                backend="periodic_cell_list",
            )
            if bundle.system.cell is not None
            else None
        )
        relaxed = minimize_energy(
            bundle.system.positions,
            min_terms,
            cell=bundle.system.cell,
            max_steps=int(relax_steps),
            neighbor_manager=neighbor_manager,
            method="l-bfgs",
        )
        final_pos = relaxed.positions
        if bundle.constraints is not None:
            final_pos, _ = bundle.constraints.apply_positions(
                final_pos,
                bundle.system.masses,
                bundle.system.cell,
            )
        final_np = np.asarray(final_pos, dtype=np.float32)
        prepared = replace(
            prepared,
            positions=final_np,
            reference_positions=final_np.copy(),
        )
        prepared.validate()

    return prepared
