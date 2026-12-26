"""Read-only contact checks on a prepared molecular structure."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from mlx_atomistic.prep.schema import PreparedSystem


def audit_pocket_environment(
    prepared: PreparedSystem,
    anchor_indices: Sequence[int],
    *,
    radius_angstrom: float = 8.0,
) -> dict[str, object]:
    """Report ions, nearby water oxygens and explicit polar hydrogens in one frame.

    A close ion warrants inspection, especially when surrounded by protein.
    Distance alone cannot establish a binding site or justify removal. Water
    indices identify sites in this frame only. Report N/O/S-H terms up to
    1.5 angstrom in equilibrium length, without inferring protonation from pH.

    Args:
        prepared: Prepared system with angstrom coordinates and explicit water
            and ion masks. Supports nonperiodic and axis-aligned orthorhombic cells.
        anchor_indices: Zero-based solute atom indices defining the pocket.
            Distances include hydrogens if they are supplied.
        radius_angstrom: Inclusive contact radius for both pocket membership
            and the receptor heavy-atom count around each ion.

    Returns:
        A JSON-compatible report in prepared-system atom order. All ions are
        reported so callers can compare the pocket to the bulk distribution.
        Native placement records, when present, identify the original source
        structure. They need a mapping if a later step renumbered or replicated it.
    """
    prepared.validate()
    units = prepared.metadata.units
    if units.get("coordinates", units.get("length")) != "angstrom":
        raise ValueError("Pocket contacts require angstrom coordinates")
    if units.get("charge") != "elementary_charge":
        raise ValueError("Pocket contacts require charges in elementary_charge units")
    if (
        isinstance(radius_angstrom, (bool, np.bool_))
        or not isinstance(radius_angstrom, (int, float, np.integer, np.floating))
        or not 0 < radius_angstrom < np.inf
    ):
        raise ValueError("radius_angstrom must be finite and positive")
    radius = float(radius_angstrom)
    anchors = np.asarray(anchor_indices)
    n = prepared.atom_count
    if (
        anchors.ndim != 1
        or not anchors.size
        or anchors.dtype.kind not in "iu"
        or np.any(anchors < 0)
        or np.any(anchors >= n)
        or len(np.unique(anchors)) != len(anchors)
    ):
        raise ValueError("Expected distinct, nonempty, zero-based anchor indices")
    ions = np.asarray(prepared.ion_mask)
    waters = np.asarray(prepared.water_mask)
    receptor = np.asarray(prepared.receptor_mask)
    if any(mask.shape != (n,) or mask.dtype.kind != "b" for mask in (ions, waters, receptor)):
        raise ValueError("Explicit boolean ion, water and receptor masks are required")
    solvent = ions | waters
    if np.any(ions & waters) or np.any(solvent & receptor) or solvent[anchors].any():
        raise ValueError("Ion, water and solute selections must be disjoint")
    xyz = np.asarray(prepared.positions, dtype=np.float64)
    if not all(np.isfinite(a).all() for a in (xyz, prepared.charges, prepared.masses)):
        raise ValueError("Positions, charges and masses must be finite")
    lengths = np.asarray(prepared.cell_lengths, dtype=np.float64)
    matrix = np.asarray(prepared.cell_matrix, dtype=np.float64)
    if matrix.size:
        lengths = np.diag(matrix)
        if not np.array_equal(matrix, np.diag(lengths)):
            raise ValueError("Expected an axis-aligned orthorhombic or nonperiodic cell")
    box = None
    if lengths.size:
        if not np.all(np.isfinite(lengths) & (lengths > 0)):
            raise ValueError("Cell lengths must be positive and finite")
        box = lengths
        from mlx_atomistic.prep.builder._solvate import _wrap_periodic

        xyz = _wrap_periodic(xyz, box)

    # Query only distances to the closest anchor. Avoid an atoms-by-atoms matrix.
    distances, nearest = cKDTree(xyz[anchors], boxsize=box).query(xyz)
    nearby = distances <= radius
    symbols = np.char.upper(np.asarray(prepared.symbols, dtype=str))
    hydrogen = np.isin(symbols, ("H", "D", "T"))
    heavy = receptor & ~hydrogen & (np.asarray(prepared.masses) > 0)
    heavy_tree = cKDTree(xyz[heavy], boxsize=box)

    def contact(i: int) -> dict[str, object]:
        anchor = int(anchors[nearest[i]])
        return {
            "index": int(i),
            "chain": str(prepared.chain_ids[i]),
            "residue_id": int(prepared.residue_ids[i]),
            "residue_name": str(prepared.residue_names[i]),
            "atom_name": str(prepared.atom_names[i]),
            "nearest_anchor": anchor,
            "nearest_anchor_name": str(prepared.atom_names[anchor]),
            "distance_angstrom": float(distances[i]),
        }

    polar = nearby & ~solvent & np.isin(symbols, ("N", "O", "S"))
    pairs: set[tuple[int, int]] = set()
    # Older CHARMM imports include Urey-Bradley 1-3 distances in bonds.
    # Use the force-field target length, not a distorted instantaneous distance.
    for edges, targets in (
        (prepared.bonds, prepared.bond_length),
        (prepared.constraints, prepared.constraint_distance),
    ):
        short = (targets > 0) & (targets <= 1.5)
        for first, second in (edges.T, edges[:, ::-1].T):
            keep = short & polar[first] & hydrogen[second] & ~solvent[second]
            pairs.update(zip(first[keep].tolist(), second[keep].tolist(), strict=True))
    return {
        "anchor_indices": anchors.tolist(),
        "radius_angstrom": radius,
        "cell_lengths_angstrom": None if box is None else box.tolist(),
        "system_charge_e": float(np.sum(prepared.charges, dtype=np.float64)),
        "solvation": deepcopy(prepared.metadata.source.get("solvation")),
        "ions": [
            {
                **contact(i),
                "charge_e": float(prepared.charges[i]),
                "near_pocket": bool(nearby[i]),
                "receptor_heavy_count": int(
                    heavy_tree.query_ball_point(xyz[i], radius, return_length=True)
                ),
            }
            for i in np.flatnonzero(ions)
        ],
        "water_oxygens": [
            contact(i) for i in np.flatnonzero(waters & nearby & (symbols == "O"))
        ],
        "polar_hydrogens": [
            {**contact(i), "hydrogen_index": h, "hydrogen_name": str(prepared.atom_names[h])}
            for i, h in sorted(pairs)
        ],
    }
