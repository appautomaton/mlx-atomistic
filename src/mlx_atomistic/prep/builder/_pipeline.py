"""High-level native zero-OpenMM biomolecular preparation pipeline."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from mlx_atomistic._bioemu2_features import LETTER_TO_RESNAME, validate_protein_sequence
from mlx_atomistic.forcefields import HarmonicBondPotential
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.builder._chemistry import CANONICAL_HEAVY_ATOMS
from mlx_atomistic.prep.builder._protonation import add_hydrogens
from mlx_atomistic.prep.builder._solvate import BoxShape, solvate_and_ionize
from mlx_atomistic.prep.builder._structure import (
    AtomRecord,
    Chain,
    Residue,
    Structure,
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

# Standard AlphaFold / wwPDB 37 heavy-atom slot order for per-residue coordinates.
ATOM37_NAMES: tuple[str, ...] = (
    "N",
    "CA",
    "C",
    "CB",
    "O",
    "CG",
    "CG1",
    "CG2",
    "OG",
    "OG1",
    "SG",
    "CD",
    "CD1",
    "CD2",
    "ND1",
    "ND2",
    "OD1",
    "OD2",
    "SD",
    "CE",
    "CE1",
    "CE2",
    "CE3",
    "NE",
    "NE1",
    "NE2",
    "OE1",
    "OE2",
    "CH2",
    "NH1",
    "NH2",
    "OH",
    "CZ",
    "CZ2",
    "CZ3",
    "NZ",
    "OXT",
)
_ATOM37_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(ATOM37_NAMES)}
BACKBONE_ATOM_NAMES: tuple[str, ...] = ("N", "CA", "C", "O")
BioEmu2AtomLayout = Literal["auto", "heavy", "atom37", "backbone"]
_VALID_BIOEMU2_LAYOUTS = frozenset({"auto", "heavy", "atom37", "backbone"})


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
    if solvate:
        source_meta["solvation"] = built.metadata["solvation"]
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
                backend="auto",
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
            from mlx_atomistic.constraints import _require_valid_distances

            final_pos, error = bundle.constraints.apply_positions(
                final_pos,
                bundle.system.masses,
                bundle.system.cell,
            )
            _require_valid_distances(
                bundle.constraints, final_pos, bundle.system.cell,
                label="minimized prepared system", error=error,
            )
        final_np = np.asarray(final_pos, dtype=np.float32)
        prepared = replace(
            prepared,
            positions=final_np,
            reference_positions=final_np.copy(),
        )
        prepared.validate()

    return prepared


def _coerce_bool_mask(raw_mask: object, expected_shape: tuple[int, ...]) -> np.ndarray:
    """Validate an atom validity mask and convert it to a boolean array."""

    arr = np.asarray(raw_mask)
    if arr.ndim == len(expected_shape) + 1 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != expected_shape:
        msg = f"atom_mask must have shape {expected_shape}, got {arr.shape}"
        raise ValueError(msg)
    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.number):
        if not np.all(np.isfinite(arr)):
            raise ValueError("atom_mask values must be finite")
        return arr > 0.5
    msg = f"atom_mask must have boolean or numeric dtype, got {arr.dtype}"
    raise ValueError(msg)


def _resolve_bioemu2_layout(
    coords: np.ndarray,
    seq_len: int,
    atom_layout: str,
) -> tuple[str, np.ndarray]:
    """Resolve explicit or automatic BioEmu-2 coordinate layout and squeeze batch 1."""

    if atom_layout not in _VALID_BIOEMU2_LAYOUTS:
        supported = ", ".join(sorted(_VALID_BIOEMU2_LAYOUTS))
        msg = f"Unsupported atom_layout {atom_layout!r}. Expected one of: {supported}."
        raise ValueError(msg)

    if atom_layout == "atom37":
        squeezed = coords[0] if coords.ndim == 4 and coords.shape[0] == 1 else coords
        if squeezed.shape != (seq_len, 37, 3):
            msg = (
                f"atom_layout='atom37' requires shape ({seq_len}, 37, 3) or "
                f"(1, {seq_len}, 37, 3), got {coords.shape}"
            )
            raise ValueError(msg)
        return "atom37", squeezed

    if atom_layout == "backbone":
        squeezed = coords[0] if coords.ndim == 4 and coords.shape[0] == 1 else coords
        if squeezed.shape != (seq_len, 4, 3):
            msg = (
                f"atom_layout='backbone' requires shape ({seq_len}, 4, 3) or "
                f"(1, {seq_len}, 4, 3), got {coords.shape}"
            )
            raise ValueError(msg)
        return "backbone", squeezed

    if atom_layout == "heavy":
        squeezed = coords[0] if coords.ndim == 3 and coords.shape[0] == 1 else coords
        if squeezed.ndim != 2 or squeezed.shape[1] != 3:
            msg = (
                "atom_layout='heavy' requires shape (N, 3) or (1, N, 3), "
                f"got {coords.shape}"
            )
            raise ValueError(msg)
        return "heavy", squeezed

    # Automatic dispatch based on rank and shape.
    if coords.ndim == 4 and coords.shape[0] == 1:
        if coords.shape[1:] == (seq_len, 37, 3):
            return "atom37", coords[0]
        if coords.shape[1:] == (seq_len, 4, 3):
            return "backbone", coords[0]
    elif coords.ndim == 3:
        if coords.shape == (seq_len, 37, 3):
            return "atom37", coords
        if coords.shape == (seq_len, 4, 3):
            return "backbone", coords
        if coords.shape[0] == 1 and coords.shape[2] == 3:
            return "heavy", coords[0]
    elif coords.ndim == 2 and coords.shape[1] == 3:
        return "heavy", coords

    msg = (
        f"Cannot infer atom_layout for sequence length {seq_len} from "
        f"atom_positions shape {coords.shape}. Pass atom_layout explicitly."
    )
    raise ValueError(msg)


def bioemu2_sample_to_structure(
    sequence: str,
    atom_positions: np.ndarray | Sequence[Any],
    *,
    atom_mask: np.ndarray | Sequence[Any] | None = None,
    chain_id: str = "A",
    atom_layout: BioEmu2AtomLayout = "auto",
    start_resid: int = 1,
    infer_bonds: bool = True,
) -> Structure:
    """Convert BioEmu-2 sampled coordinates into a native builder ``Structure``.

    Supports BioEmu-2 flat heavy-atom arrays ``(N, 3)`` or ``(N_pad, 3)``,
    AlphaFold-style ``atom37`` arrays ``(L, 37, 3)``, and backbone-only
    ``(L, 4, 3)`` arrays with ``(N, CA, C, O)`` per residue.

    Args:
        sequence: Canonical single-chain one-letter amino acid sequence.
        atom_positions: Sampled Cartesian coordinates in Angstrom matching
            ``atom_layout``.
        atom_mask: Optional boolean or 0/1 validity mask aligned with
            ``atom_positions`` (without the trailing Cartesian axis).
        chain_id: Single printable ASCII chain identifier. Defaults to ``"A"``.
        atom_layout: Coordinate layout, one of ``"auto"``, ``"heavy"``,
            ``"atom37"``, or ``"backbone"``.
        start_resid: Starting 1-based residue number. Defaults to ``1``.
        infer_bonds: If ``True``, populate covalent bonds via
            ``Structure.infer_bonds()``.

    Returns:
        Populated ``Structure`` with canonical three-letter residue names,
        heavy atoms, sequential serials, and optional inferred covalent bonds.

    Raises:
        ValueError: If ``sequence``, ``chain_id``, ``start_resid``,
            ``atom_layout``, ``atom_positions``, or ``atom_mask`` is invalid or
            contains non-finite coordinates.
    """

    clean_seq = validate_protein_sequence(sequence)
    if not isinstance(chain_id, str) or len(chain_id) != 1 or not (32 <= ord(chain_id) <= 126):
        msg = f"chain_id must be a single printable ASCII character, got {chain_id!r}"
        raise ValueError(msg)
    if (
        isinstance(start_resid, (bool, np.bool_))
        or not isinstance(start_resid, (int, np.integer))
        or int(start_resid) < 1
    ):
        msg = f"start_resid must be an integer >= 1, got {start_resid!r}"
        raise ValueError(msg)
    resid_offset = int(start_resid)

    raw_coords = np.asarray(atom_positions, dtype=np.float64)
    resolved_layout, coords = _resolve_bioemu2_layout(raw_coords, len(clean_seq), atom_layout)
    res_names = [LETTER_TO_RESNAME[letter] for letter in clean_seq]
    residues: list[Residue] = []

    if resolved_layout == "atom37":
        mask = None if atom_mask is None else _coerce_bool_mask(atom_mask, (len(clean_seq), 37))
        for res_idx, res_name in enumerate(res_names):
            candidates = list(CANONICAL_HEAVY_ATOMS[res_name])
            if (
                res_idx == len(res_names) - 1
                and mask is not None
                and bool(mask[res_idx, _ATOM37_INDEX["OXT"]])
            ):
                candidates.append("OXT")
            atoms: list[AtomRecord] = []
            for atom_name in candidates:
                slot = _ATOM37_INDEX[atom_name]
                if mask is not None and not bool(mask[res_idx, slot]):
                    continue
                xyz = coords[res_idx, slot]
                if not np.all(np.isfinite(xyz)):
                    msg = f"Non-finite coordinate at residue {res_idx + 1} atom {atom_name!r}"
                    raise ValueError(msg)
                atoms.append(AtomRecord(name=atom_name, element=atom_name[0], position=xyz))
            if not atoms:
                msg = f"Residue {res_idx + 1} ({res_name}) has no valid atoms in atom_mask"
                raise ValueError(msg)
            residues.append(
                Residue(
                    name=res_name,
                    resid=resid_offset + res_idx,
                    chain_id=chain_id,
                    atoms=atoms,
                )
            )
    elif resolved_layout == "backbone":
        mask = None if atom_mask is None else _coerce_bool_mask(atom_mask, (len(clean_seq), 4))
        for res_idx, res_name in enumerate(res_names):
            atoms = []
            for slot, atom_name in enumerate(BACKBONE_ATOM_NAMES):
                if mask is not None and not bool(mask[res_idx, slot]):
                    continue
                xyz = coords[res_idx, slot]
                if not np.all(np.isfinite(xyz)):
                    msg = f"Non-finite coordinate at residue {res_idx + 1} atom {atom_name!r}"
                    raise ValueError(msg)
                atoms.append(AtomRecord(name=atom_name, element=atom_name[0], position=xyz))
            if not atoms:
                msg = f"Residue {res_idx + 1} ({res_name}) has no valid atoms in atom_mask"
                raise ValueError(msg)
            residues.append(
                Residue(
                    name=res_name,
                    resid=resid_offset + res_idx,
                    chain_id=chain_id,
                    atoms=atoms,
                )
            )
    else:
        expected_atoms = sum(len(CANONICAL_HEAVY_ATOMS[res_name]) for res_name in res_names)
        if atom_mask is not None:
            mask = _coerce_bool_mask(atom_mask, (coords.shape[0],))
            real_count = int(np.count_nonzero(mask))
            if real_count != expected_atoms:
                msg = (
                    f"atom_mask selects {real_count} atoms, expected {expected_atoms} "
                    f"heavy atoms for sequence of length {len(clean_seq)}"
                )
                raise ValueError(msg)
            real_coords = coords[mask]
        else:
            if coords.shape[0] < expected_atoms:
                msg = (
                    f"Expected at least {expected_atoms} heavy atoms for sequence of length "
                    f"{len(clean_seq)}, got {coords.shape[0]}"
                )
                raise ValueError(msg)
            real_coords = coords[:expected_atoms]

        if not np.all(np.isfinite(real_coords)):
            raise ValueError("BioEmu-2 heavy-atom coordinates must be finite")

        offset = 0
        for res_idx, res_name in enumerate(res_names):
            atom_names = CANONICAL_HEAVY_ATOMS[res_name]
            atoms = [
                AtomRecord(
                    name=atom_name,
                    element=atom_name[0],
                    position=real_coords[offset + local_idx],
                )
                for local_idx, atom_name in enumerate(atom_names)
            ]
            offset += len(atom_names)
            residues.append(
                Residue(
                    name=res_name,
                    resid=resid_offset + res_idx,
                    chain_id=chain_id,
                    atoms=atoms,
                )
            )

    structure = Structure(
        chains=[Chain(chain_id=chain_id, residues=residues)],
        metadata={
            "source": "bioemu2",
            "sequence": clean_seq,
            "atom_layout": resolved_layout,
        },
    )
    structure.renumber_serials()
    if infer_bonds:
        structure.infer_bonds()
    return structure


def write_bioemu2_pdb(
    sequence: str,
    atom_positions: np.ndarray | Sequence[Any],
    output_path: str | Path,
    *,
    atom_mask: np.ndarray | Sequence[Any] | None = None,
    chain_id: str = "A",
    atom_layout: BioEmu2AtomLayout = "auto",
    start_resid: int = 1,
    title: str = "BIOEMU2 MLX SAMPLE",
) -> Path:
    """Write a BioEmu-2 sampled conformation atomically to a clean PDB file.

    The output PDB can be inspected directly or passed into ``prepare_pdb(...)``
    for missing-atom reconstruction, protonation, solvation, and MD preparation.

    Args:
        sequence: Canonical single-chain one-letter amino acid sequence.
        atom_positions: Sampled Cartesian coordinates in Angstrom matching
            ``atom_layout``.
        output_path: Destination ``.pdb`` file path.
        atom_mask: Optional boolean or 0/1 validity mask aligned with
            ``atom_positions``.
        chain_id: Single printable ASCII chain identifier. Defaults to ``"A"``.
        atom_layout: Coordinate layout, one of ``"auto"``, ``"heavy"``,
            ``"atom37"``, or ``"backbone"``.
        start_resid: Starting 1-based residue number. Defaults to ``1``.
        title: Optional title text written to the PDB ``TITLE`` record.

    Returns:
        Destination ``Path`` after atomic replacement.

    Raises:
        ValueError: If coordinates are invalid, non-finite, or outside PDB
            ``%8.3f`` fixed-column bounds ``[-999.999, 9999.999]``.
    """

    structure = bioemu2_sample_to_structure(
        sequence,
        atom_positions,
        atom_mask=atom_mask,
        chain_id=chain_id,
        atom_layout=atom_layout,
        start_resid=start_resid,
        infer_bonds=False,
    )
    positions = structure.positions()
    if np.any(positions < -999.999) or np.any(positions > 9999.999):
        raise ValueError(
            "Coordinates exceed fixed-column PDB %8.3f bounds [-999.999, 9999.999]."
        )

    clean_title = " ".join(title.splitlines()).strip()
    body = structure.to_pdb_string()
    pdb_text = f"TITLE     {clean_title[:70]:<70}\n{body}" if clean_title else body

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(pdb_text)
            handle.flush()
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return dest
