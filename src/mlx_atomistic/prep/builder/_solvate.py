"""Native periodic TIP3P solvator and ionizer using scipy cKDTree."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from mlx_atomistic.prep.builder._chemistry import ION_FORMAL_CHARGES, normalize_element
from mlx_atomistic.prep.builder._structure import AtomRecord, Chain, Residue, Structure
from mlx_atomistic.prep.builder._xml_ff import (
    BUNDLED_FF_DATA_DIR,
    XMLForceField,
    infer_residue_net_charges,
)

BoxShape = Literal["orthorhombic", "cubic"]
WATER_MOLARITY_M = 55.5


@lru_cache(maxsize=1)
def _load_tip3p_water_tile() -> tuple[np.ndarray, float]:
    """Load the bundled equilibrated 216-molecule TIP3P cubic water tile."""

    tile_path = BUNDLED_FF_DATA_DIR / "tip3p_box_216.json"
    if not tile_path.exists():
        msg = f"bundled TIP3P water box not found: {tile_path}"
        raise FileNotFoundError(msg)
    payload = json.loads(tile_path.read_text(encoding="utf-8"))
    positions = np.asarray(payload["positions_angstrom"], dtype=np.float64)
    box_length = float(payload["box_length_angstrom"])
    return positions, box_length


def _wrap_periodic(coords: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Wrap coordinates strictly into [0, box) avoiding IEEE-754 mod(-eps, L) == L."""

    wrapped = np.mod(coords, box[None, :])
    wrapped[wrapped >= box[None, :]] = 0.0
    wrapped[wrapped == 0.0] = 0.0
    return wrapped


def _periodic_distance(p1: np.ndarray, p2: np.ndarray, box: np.ndarray) -> float:
    delta = p1 - p2
    delta -= np.round(delta / box) * box
    return float(np.linalg.norm(delta))


def _choose_unused_chain_id(existing: set[str], preferred: Sequence[str]) -> str:
    for cid in preferred:
        if cid not in existing:
            return cid
    for code in range(ord("A"), ord("Z") + 1):
        ch = chr(code)
        if ch not in existing:
            return ch
    idx = 1
    while f"S{idx}" in existing:
        idx += 1
    return f"S{idx}"


def _tile_waters_for_box(
    box_lengths: np.ndarray,
    *,
    seam_cutoff: float = 2.4,
) -> np.ndarray:
    """Tile the 216-water TIP3P cube across box_lengths and cull periodic seam clashes."""

    tile_coords, tile_len = _load_tip3p_water_tile()
    n_tile_waters = tile_coords.shape[0] // 3
    tile_reshaped = tile_coords.reshape((n_tile_waters, 3, 3))

    nx = max(1, int(math.ceil(float(box_lengths[0]) / tile_len)))
    ny = max(1, int(math.ceil(float(box_lengths[1]) / tile_len)))
    nz = max(1, int(math.ceil(float(box_lengths[2]) / tile_len)))

    blocks: list[np.ndarray] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                offset = np.array([ix * tile_len, iy * tile_len, iz * tile_len], dtype=np.float64)
                shifted = tile_reshaped + offset[None, None, :]
                oxy = shifted[:, 0, :]
                inside = (
                    (oxy[:, 0] >= 0.0)
                    & (oxy[:, 0] < box_lengths[0])
                    & (oxy[:, 1] >= 0.0)
                    & (oxy[:, 1] < box_lengths[1])
                    & (oxy[:, 2] >= 0.0)
                    & (oxy[:, 2] < box_lengths[2])
                )
                if np.any(inside):
                    blocks.append(shifted[inside])

    if not blocks:
        return np.empty((0, 3, 3), dtype=np.float64)
    waters = np.concatenate(blocks, axis=0)

    # Cull water-water overlaps introduced where tiled cubes wrap across box boundaries.
    oxy_all = _wrap_periodic(waters[:, 0, :], box_lengths)
    tree = cKDTree(oxy_all, boxsize=box_lengths)
    clashing_pairs = tree.query_pairs(r=seam_cutoff)
    if not clashing_pairs:
        return waters

    keep = np.ones((waters.shape[0],), dtype=bool)
    for i, j in sorted(clashing_pairs):
        if keep[i] and keep[j]:
            # Drop the water closer to the upper periodic boundary.
            dist_hi_i = float(np.min(box_lengths - oxy_all[i]))
            dist_hi_j = float(np.min(box_lengths - oxy_all[j]))
            if dist_hi_i < dist_hi_j:
                keep[i] = False
            else:
                keep[j] = False
    return waters[keep]


def solvate_and_ionize(
    structure: Structure,
    *,
    padding: float = 10.0,
    box_lengths: Sequence[float] | None = None,
    box_shape: BoxShape = "orthorhombic",
    ionic_strength_m: float = 0.15,
    neutralize: bool = True,
    positive_ion: str = "NA",
    negative_ion: str = "CL",
    min_water_solute_distance: float = 2.4,
    min_ion_solute_distance: float = 5.0,
    min_ion_ion_distance: float = 5.0,
    water_model: str = "tip3p",
    forcefield: XMLForceField | None = None,
    solute_charge: float | None = None,
    seed: int = 7,
) -> Structure:
    """Solvate a structure in a periodic TIP3P water box and add neutralizing and salt ions.

    Args:
        structure: Solute ``Structure`` (typically all-atom after ``add_hydrogens``).
        padding: Solvent padding in Angstrom added on each side of the solute
            bounding box when ``box_lengths`` is ``None``.
        box_lengths: Optional explicit orthorhombic box dimensions ``(Lx, Ly, Lz)``
            in Angstrom.
        box_shape: ``"orthorhombic"`` (default) or ``"cubic"`` when deriving
            dimensions from ``padding``.
        ionic_strength_m: Target bulk salt concentration in mol/L (molar).
        neutralize: If ``True``, add counterions to achieve zero net charge.
        positive_ion: Positive ion residue name (for example ``"NA"`` or ``"K"``).
        negative_ion: Negative ion residue name (for example ``"CL"``).
        min_water_solute_distance: Minimum distance in Angstrom between placed
            water oxygen atoms and any existing solute atom.
        min_ion_solute_distance: Preferred minimum distance in Angstrom between
            placed ions and any solute atom.
        min_ion_ion_distance: Preferred minimum distance in Angstrom between pairs
            of placed ions.
        water_model: Solvent model name. Currently ``"tip3p"`` is supported.
        forcefield: Optional ``XMLForceField`` used to compute exact solute net
            charge prior to counterion placement.
        solute_charge: Optional explicit net solute charge in elementary charge
            units, overriding template/formal-charge lookup.
        seed: Deterministic random seed for ion placement.

    Returns:
        New solvated and ionized periodic ``Structure`` with ``box_lengths``,
        ``box_matrix``, and updated ``bonds``. The solvation metadata records
        the requested salt concentration and actual ion counts separately.
        Placement clearances include all original atoms, even retained waters
        and ions. Distances refer to the centered structure before relaxation.
    """

    if water_model.strip().lower() != "tip3p":
        msg = f"unsupported water_model {water_model!r}, expected 'tip3p'"
        raise ValueError(msg)
    if box_shape not in {"orthorhombic", "cubic"}:
        msg = f"unsupported box_shape {box_shape!r}, expected 'orthorhombic' or 'cubic'"
        raise ValueError(msg)
    if ionic_strength_m < 0.0 or not math.isfinite(ionic_strength_m):
        msg = "ionic_strength_m must be finite and non-negative"
        raise ValueError(msg)

    work = structure.copy()
    if not work.bonds:
        work.infer_bonds()

    solute_pos = work.positions()
    if solute_pos.shape[0] == 0:
        msg = "cannot solvate an empty Structure"
        raise ValueError(msg)

    min_xyz = np.min(solute_pos, axis=0)
    max_xyz = np.max(solute_pos, axis=0)
    extent = max_xyz - min_xyz

    if box_lengths is not None:
        lengths = np.asarray(box_lengths, dtype=np.float64)
        if lengths.shape != (3,) or not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
            msg = "box_lengths must contain three finite positive numbers"
            raise ValueError(msg)
    else:
        if padding <= 0.0 or not math.isfinite(padding):
            msg = "padding must be finite and positive"
            raise ValueError(msg)
        raw = np.maximum(extent + 2.0 * float(padding), max(12.0, 2.0 * float(padding)))
        if box_shape == "cubic":
            side = float(np.max(raw))
            lengths = np.array([side, side, side], dtype=np.float64)
        else:
            lengths = raw

    # Center solute inside [0, Lx) x [0, Ly) x [0, Lz).
    center_shift = 0.5 * lengths - 0.5 * (min_xyz + max_xyz)
    for chain in work.chains:
        for res in chain.residues:
            for atom in res.atoms:
                atom.position = atom.position + center_shift

    shifted_solute_pos = work.positions()
    solute_wrapped = _wrap_periodic(shifted_solute_pos, lengths)
    solute_tree = cKDTree(solute_wrapped, boxsize=lengths)

    # Tile equilibrated TIP3P cube and cull solute clashes.
    waters = _tile_waters_for_box(lengths, seam_cutoff=min(2.4, min_water_solute_distance))
    if waters.shape[0] > 0:
        oxy_wrapped = _wrap_periodic(waters[:, 0, :], lengths)
        o_dists, _ = solute_tree.query(oxy_wrapped)
        keep_mask = o_dists >= float(min_water_solute_distance)
        # Also verify water hydrogens do not overlap solute atoms closely.
        if np.any(keep_mask):
            h_cutoff = max(1.5, 0.7 * float(min_water_solute_distance))
            h1_wrapped = _wrap_periodic(waters[keep_mask, 1, :], lengths)
            h2_wrapped = _wrap_periodic(waters[keep_mask, 2, :], lengths)
            h1_dists, _ = solute_tree.query(h1_wrapped)
            h2_dists, _ = solute_tree.query(h2_wrapped)
            kept_indices = np.flatnonzero(keep_mask)
            keep_mask[kept_indices] = (h1_dists >= h_cutoff) & (h2_dists >= h_cutoff)
        waters = waters[keep_mask]

    # Determine required counterions and salt pairs.
    pos_name = positive_ion.strip().upper()
    neg_name = negative_ion.strip().upper()
    if pos_name not in ION_FORMAL_CHARGES:
        msg = f"unknown positive_ion {pos_name!r}, expected a known ion name"
        raise ValueError(msg)
    if neg_name not in ION_FORMAL_CHARGES:
        msg = f"unknown negative_ion {neg_name!r}, expected a known ion name"
        raise ValueError(msg)
    q_pos = float(ION_FORMAL_CHARGES[pos_name])
    q_neg = float(ION_FORMAL_CHARGES[neg_name])
    if q_pos <= 0.0 or q_neg >= 0.0:
        msg = f"invalid ion charges for positive_ion={pos_name!r}, negative_ion={neg_name!r}"
        raise ValueError(msg)
    q_pos_int = int(round(q_pos))
    q_neg_abs = int(round(abs(q_neg)))

    net_charge = (
        float(solute_charge)
        if solute_charge is not None
        else infer_residue_net_charges(work, forcefield=forcefield)
    )
    q_int = int(round(net_charge))

    n_pos_neutral = 0
    n_neg_neutral = 0
    if neutralize:
        if q_int < 0:
            if abs(q_int) % q_pos_int != 0:
                msg = f"cannot neutralize net charge {q_int} using cation {pos_name} (+{q_pos:g})"
                raise ValueError(msg)
            n_pos_neutral = abs(q_int) // q_pos_int
        elif q_int > 0:
            if q_int % q_neg_abs != 0:
                msg = f"cannot neutralize net charge {q_int} using anion {neg_name} ({q_neg:g})"
                raise ValueError(msg)
            n_neg_neutral = q_int // q_neg_abs

    # Use charge-neutral stoichiometric formula units for multivalent salts (e.g. MgCl2).
    gcd_q = math.gcd(q_pos_int, q_neg_abs)
    pos_per_unit = q_neg_abs // gcd_q
    neg_per_unit = q_pos_int // gcd_q
    ions_per_unit = pos_per_unit + neg_per_unit

    n_salt_units = 0
    if ionic_strength_m > 0.0 and waters.shape[0] > 0:
        # Match OpenMM solvent-based molarity: N_salt = round(N_water * M / 55.5).
        n_salt_units = int(round(waters.shape[0] * float(ionic_strength_m) / WATER_MOLARITY_M))
        max_units = max(0, (waters.shape[0] - n_pos_neutral - n_neg_neutral) // ions_per_unit)
        n_salt_units = min(n_salt_units, max_units)

    n_pos_total = n_pos_neutral + n_salt_units * pos_per_unit
    n_neg_total = n_neg_neutral + n_salt_units * neg_per_unit
    n_ions_total = n_pos_total + n_neg_total

    if n_ions_total > waters.shape[0]:
        msg = (
            f"not enough solvent molecules ({waters.shape[0]}) to place {n_ions_total} ions. "
            "Increase padding or box_lengths."
        )
        raise ValueError(msg)

    # Greedily replace distant waters with ions respecting solute and ion-ion clearances.
    rng = np.random.default_rng(seed)
    chosen_water_indices: list[int] = []
    placements = []
    if n_ions_total > 0:
        oxy_wrapped = _wrap_periodic(waters[:, 0, :], lengths)
        solute_dists, nearest_input = solute_tree.query(oxy_wrapped)

        placed_positions: list[np.ndarray] = []
        used_water: set[int] = set()

        # Progressive relaxation thresholds ensure success in both large and compact boxes.
        relax_schedule = (
            (float(min_ion_solute_distance), float(min_ion_ion_distance)),
            (
                max(min_water_solute_distance + 0.5, 0.7 * float(min_ion_solute_distance)),
                0.7 * float(min_ion_ion_distance),
            ),
            (float(min_water_solute_distance), 2.5),
            (0.0, 0.0),
        )
        for sol_cut, ion_cut in relax_schedule:
            if len(chosen_water_indices) >= n_ions_total:
                break
            eligible = [
                int(i)
                for i in np.flatnonzero(solute_dists >= sol_cut).tolist()
                if int(i) not in used_water
            ]
            rng.shuffle(eligible)
            for cand in eligible:
                if len(chosen_water_indices) >= n_ions_total:
                    break
                pos = oxy_wrapped[cand]
                if ion_cut > 0.0 and any(
                    _periodic_distance(pos, prev, lengths) < ion_cut for prev in placed_positions
                ):
                    continue
                used_water.add(cand)
                chosen_water_indices.append(cand)
                placements.append(
                    {
                        "water_candidate_index": cand,
                        "initial_position_angstrom": pos.tolist(),
                        "nearest_input_atom_index": int(nearest_input[cand]),
                        "nearest_input_atom_angstrom": float(solute_dists[cand]),
                        "input_atom_cutoff_angstrom": float(sol_cut),
                        "ion_cutoff_angstrom": float(ion_cut),
                    }
                )
                placed_positions.append(pos)

    replaced_set = set(chosen_water_indices)
    pos_ion_coords = [waters[idx, 0, :].copy() for idx in chosen_water_indices[:n_pos_total]]
    neg_ion_coords = [
        waters[idx, 0, :].copy()
        for idx in chosen_water_indices[n_pos_total : n_pos_total + n_neg_total]
    ]
    kept_water_mask = np.ones((waters.shape[0],), dtype=bool)
    if replaced_set:
        kept_water_mask[list(replaced_set)] = False
    kept_waters = waters[kept_water_mask]

    # Append kept waters and ions cleanly, updating bonds in O(N_waters) time.
    existing_chain_ids = {c.chain_id for c in work.chains}
    base_atom_count = work.atom_count
    new_bonds = list(work.bonds)

    if kept_waters.shape[0] > 0:
        water_cid = _choose_unused_chain_id(existing_chain_ids, ("W", "S", "X"))
        existing_chain_ids.add(water_cid)
        water_residues: list[Residue] = []
        cursor = base_atom_count
        for w_idx in range(kept_waters.shape[0]):
            o_xyz = kept_waters[w_idx, 0, :]
            h1_xyz = kept_waters[w_idx, 1, :]
            h2_xyz = kept_waters[w_idx, 2, :]
            water_residues.append(
                Residue(
                    name="HOH",
                    resid=w_idx + 1,
                    insertion_code="",
                    chain_id=water_cid,
                    atoms=[
                        AtomRecord(name="O", element="O", position=o_xyz, is_hetatm=True),
                        AtomRecord(name="H1", element="H", position=h1_xyz, is_hetatm=True),
                        AtomRecord(name="H2", element="H", position=h2_xyz, is_hetatm=True),
                    ],
                    is_hetatm=True,
                )
            )
            new_bonds.append((cursor, cursor + 1))
            new_bonds.append((cursor, cursor + 2))
            cursor += 3
        work.chains.append(Chain(chain_id=water_cid, residues=water_residues))

    if pos_ion_coords or neg_ion_coords:
        ion_cid = _choose_unused_chain_id(existing_chain_ids, ("I", "J", "Z"))
        existing_chain_ids.add(ion_cid)
        ion_residues: list[Residue] = []
        pos_elem = normalize_element("", pos_name, pos_name)
        neg_elem = normalize_element("", neg_name, neg_name)
        rid = 1
        for xyz in pos_ion_coords:
            ion_residues.append(
                Residue(
                    name=pos_name,
                    resid=rid,
                    insertion_code="",
                    chain_id=ion_cid,
                    atoms=[
                        AtomRecord(
                            name=pos_name,
                            element=pos_elem,
                            position=xyz,
                            is_hetatm=True,
                            formal_charge=int(round(q_pos)),
                        )
                    ],
                    is_hetatm=True,
                )
            )
            rid += 1
        for xyz in neg_ion_coords:
            ion_residues.append(
                Residue(
                    name=neg_name,
                    resid=rid,
                    insertion_code="",
                    chain_id=ion_cid,
                    atoms=[
                        AtomRecord(
                            name=neg_name,
                            element=neg_elem,
                            position=xyz,
                            is_hetatm=True,
                            formal_charge=int(round(q_neg)),
                        )
                    ],
                    is_hetatm=True,
                )
            )
            rid += 1
        for placement, ion in zip(placements, ion_residues, strict=True):
            placement.update(ion=ion.name, chain_id=ion.chain_id, residue_id=ion.resid)
        work.chains.append(Chain(chain_id=ion_cid, residues=ion_residues))

    work.box_lengths = lengths.copy()
    work.box_matrix = np.diag(lengths).astype(np.float64)
    work.bonds = sorted(set(new_bonds))
    work.renumber_serials()
    work.metadata["solvation"] = {
        "seed": int(seed) if isinstance(seed, (int, np.integer)) else None,
        "ion_placements": placements,
        "solute_translation_angstrom": center_shift.tolist(),
        "water_model": water_model,
        "added_waters": int(kept_waters.shape[0]),
        "added_positive_ions": n_pos_total,
        "added_negative_ions": n_neg_total,
        "added_salt_units": n_salt_units,
        "neutralizing_positive_ions": n_pos_neutral,
        "neutralizing_negative_ions": n_neg_neutral,
        "positive_ion": pos_name,
        "negative_ion": neg_name,
        "ionic_strength_m": float(ionic_strength_m),
        "box_lengths": [float(v) for v in lengths.tolist()],
    }
    return work
