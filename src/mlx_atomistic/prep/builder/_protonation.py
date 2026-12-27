"""Deterministic pH protonation, HIS tautomer selection, and clash-free H placement."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from mlx_atomistic.prep.builder._chemistry import (
    CAP_RESIDUES,
    HEAVY_BONDS_BY_RESIDUE,
    SIDECHAIN_HYDROGENS,
    TIP3P_HOH_ANGLE_RAD,
    TIP3P_OH_DISTANCE_A,
    VARIANT_TO_CANONICAL,
    canonical_amino_acid,
    is_ion_residue,
    is_protein_residue,
    is_water_residue,
    nerf_place,
    orthonormal_frame,
)
from mlx_atomistic.prep.builder._structure import (
    AtomRecord,
    Residue,
    ResidueKey,
    Structure,
    _normalize_identity,
)

# Standard solution model pKa values for canonical amino acid side chains.
MODEL_PKA: dict[str, float] = {
    "ASP": 3.9,
    "GLU": 4.2,
    "HIS": 6.0,
    "CYS": 8.3,
    "LYS": 10.5,
    "ARG": 12.5,
}

# Normalize CHARMM and AMBER protonation variant aliases to AMBER/OpenMM standard names.
VARIANT_ALIASES: dict[str, str] = {
    "HSD": "HID",
    "HSE": "HIE",
    "HSP": "HIP",
    "ASPP": "ASH",
    "GLUP": "GLH",
    "LSN": "LYN",
    "CYT": "CYM",
}

_EXPLICIT_VARIANT_NAMES: frozenset[str] = frozenset({
    "HID", "HIE", "HIP", "ASH", "GLH", "LYN", "CYX", "CYM", "ARN",
})

_TETRAHEDRAL_ANGLE_DEG = 109.47122063449069


def _normalize_variant(name: str) -> str:
    upper = name.strip().upper()
    return VARIANT_ALIASES.get(upper, upper)


def _lookup_variant_override(
    residue: Residue,
    residue_variants: Mapping[tuple[str, int] | tuple[str, int, str], str] | None,
) -> str | None:
    if not residue_variants:
        return None
    full_key = (residue.chain_id, int(residue.resid), residue.insertion_code)
    if full_key in residue_variants:
        return _normalize_variant(residue_variants[full_key])
    short_key = (residue.chain_id, int(residue.resid))
    if short_key in residue_variants:
        return _normalize_variant(residue_variants[short_key])
    return None


def _unit_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return vec / norm


def _place_sp2_1(
    parent: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    bond_len: float,
) -> np.ndarray:
    u1 = _unit_vector(n1 - parent)
    u2 = _unit_vector(n2 - parent)
    direction = -(u1 + u2)
    if float(np.linalg.norm(direction)) < 1e-8:
        u, _, _ = orthonormal_frame(u1)
        direction = u
    else:
        direction = direction / np.linalg.norm(direction)
    return parent + bond_len * direction


def _place_sp3_1(
    parent: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    n3: np.ndarray,
    bond_len: float,
) -> np.ndarray:
    u1 = _unit_vector(n1 - parent)
    u2 = _unit_vector(n2 - parent)
    u3 = _unit_vector(n3 - parent)
    direction = -(u1 + u2 + u3)
    if float(np.linalg.norm(direction)) < 1e-8:
        direction = np.cross(u1, u2)
        if float(np.linalg.norm(direction)) < 1e-8:
            direction, _, _ = orthonormal_frame(u1)
        else:
            direction = direction / np.linalg.norm(direction)
    else:
        direction = direction / np.linalg.norm(direction)
    return parent + bond_len * direction


def _place_sp3_2(
    parent: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    bond_len: float,
) -> tuple[np.ndarray, np.ndarray]:
    u1 = _unit_vector(n1 - parent)
    u2 = _unit_vector(n2 - parent)
    bis = -(u1 + u2)
    if float(np.linalg.norm(bis)) < 1e-8:
        bis, perp, _ = orthonormal_frame(u1)
    else:
        bis = bis / np.linalg.norm(bis)
        perp = np.cross(u1, u2)
        if float(np.linalg.norm(perp)) < 1e-8:
            perp, _, _ = orthonormal_frame(bis)
        else:
            perp = perp / np.linalg.norm(perp)
    half_tet = math.radians(0.5 * _TETRAHEDRAL_ANGLE_DEG)
    h1 = parent + bond_len * (math.cos(half_tet) * bis + math.sin(half_tet) * perp)
    h2 = parent + bond_len * (math.cos(half_tet) * bis - math.sin(half_tet) * perp)
    return h1, h2


def _min_clearance(
    candidates: list[np.ndarray],
    heavy_tree: cKDTree | None,
    heavy_coords: np.ndarray,
    exclude_indices: set[int],
) -> float:
    if heavy_tree is None or heavy_coords.shape[0] == 0:
        return 10.0
    worst = 10.0
    for pos in candidates:
        neighbors = heavy_tree.query_ball_point(pos, r=3.2)
        for idx in neighbors:
            if idx in exclude_indices:
                continue
            dist = float(np.linalg.norm(heavy_coords[idx] - pos))
            if dist < worst:
                worst = dist
    return worst


def _place_sp3_3(
    parent: np.ndarray,
    n1: np.ndarray,
    ref_atom: np.ndarray,
    bond_len: float,
    heavy_tree: cKDTree | None,
    heavy_coords: np.ndarray,
    exclude_indices: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Prefer staggered dihedral (60 deg) and rotate in 15 deg steps to avoid clashes.
    best_score = -1e9
    best_triple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    for offset in (60.0, 45.0, 75.0, 30.0, 90.0, 15.0, 105.0, 0.0):
        h1 = nerf_place(ref_atom, n1, parent, bond_len, _TETRAHEDRAL_ANGLE_DEG, offset)
        h2 = nerf_place(ref_atom, n1, parent, bond_len, _TETRAHEDRAL_ANGLE_DEG, offset + 120.0)
        h3 = nerf_place(ref_atom, n1, parent, bond_len, _TETRAHEDRAL_ANGLE_DEG, offset + 240.0)
        clearance = _min_clearance([h1, h2, h3], heavy_tree, heavy_coords, exclude_indices)
        # Small preference for staggered (60 deg) when clearance is already ample.
        stagger_bonus = 0.05 * math.cos(math.radians(3.0 * (offset - 60.0)))
        score = min(clearance, 2.5) + stagger_bonus
        if score > best_score:
            best_score = score
            best_triple = (h1, h2, h3)
    assert best_triple is not None
    return best_triple


def _place_sp3_2_rot(
    parent: np.ndarray,
    n1: np.ndarray,
    ref_atom: np.ndarray,
    bond_len: float,
    heavy_tree: cKDTree | None,
    heavy_coords: np.ndarray,
    exclude_indices: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    best_score = -1e9
    best_pair: tuple[np.ndarray, np.ndarray] | None = None
    for offset in range(0, 360, 20):
        h1 = nerf_place(ref_atom, n1, parent, bond_len, _TETRAHEDRAL_ANGLE_DEG, float(offset))
        h2 = nerf_place(
            ref_atom, n1, parent, bond_len, _TETRAHEDRAL_ANGLE_DEG, float(offset) + 120.0
        )
        clearance = _min_clearance([h1, h2], heavy_tree, heavy_coords, exclude_indices)
        if clearance > best_score:
            best_score = clearance
            best_pair = (h1, h2)
    assert best_pair is not None
    return best_pair


def _place_sp2_2(
    parent: np.ndarray,
    n1: np.ndarray,
    ref_atom: np.ndarray,
    bond_len: float,
) -> tuple[np.ndarray, np.ndarray]:
    h1 = nerf_place(ref_atom, n1, parent, bond_len, 120.0, 0.0)
    h2 = nerf_place(ref_atom, n1, parent, bond_len, 120.0, 180.0)
    return h1, h2


def _place_rot_1(
    parent: np.ndarray,
    n1: np.ndarray,
    ref_atom: np.ndarray,
    bond_len: float,
    angle_deg: float,
    dihedral_grid: tuple[float, ...],
    heavy_tree: cKDTree | None,
    heavy_coords: np.ndarray,
    heavy_elements: list[str],
    exclude_indices: set[int],
) -> np.ndarray:
    best_score = -1e9
    best_pos: np.ndarray | None = None
    for phi in dihedral_grid:
        pos = nerf_place(ref_atom, n1, parent, bond_len, angle_deg, phi)
        clearance = _min_clearance([pos], heavy_tree, heavy_coords, exclude_indices)
        # Add mild H-bond orientation reward when pointing at a polar acceptor without clash.
        hb_bonus = 0.0
        if heavy_tree is not None and clearance > 1.5:
            d_vec = _unit_vector(pos - parent)
            for idx in heavy_tree.query_ball_point(parent, r=3.5):
                if idx in exclude_indices:
                    continue
                if heavy_elements[idx] not in {"O", "N", "S"}:
                    continue
                to_acc = heavy_coords[idx] - pos
                dist_ha = float(np.linalg.norm(to_acc))
                if 1.55 <= dist_ha <= 2.7:
                    cos_ang = float(np.dot(d_vec, to_acc / dist_ha))
                    if cos_ang > 0.5:
                        hb_bonus = max(hb_bonus, 0.4 * cos_ang)
        score = min(clearance, 2.4) + hb_bonus
        if score > best_score:
            best_score = score
            best_pos = pos
    assert best_pos is not None
    return best_pos


def _place_water_hydrogens(
    oxygen: np.ndarray,
    heavy_tree: cKDTree | None,
    heavy_coords: np.ndarray,
    exclude_indices: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    half_angle = 0.5 * TIP3P_HOH_ANGLE_RAD
    dx = TIP3P_OH_DISTANCE_A * math.sin(half_angle)
    dy = TIP3P_OH_DISTANCE_A * math.cos(half_angle)
    h1_base = np.array([dx, dy, 0.0], dtype=np.float64)
    h2_base = np.array([-dx, dy, 0.0], dtype=np.float64)
    best_score = -1e9
    best_pair: tuple[np.ndarray, np.ndarray] = (oxygen + h1_base, oxygen + h2_base)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for k in range(24):
        y = 1.0 - (2.0 * (k + 0.5)) / 24.0
        radius = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * k
        axis = np.array([math.cos(theta) * radius, y, math.sin(theta) * radius], dtype=np.float64)
        u, v, w = orthonormal_frame(axis)
        h1 = oxygen + h1_base[0] * u + h1_base[1] * w + h1_base[2] * v
        h2 = oxygen + h2_base[0] * u + h2_base[1] * w + h2_base[2] * v
        clearance = _min_clearance([h1, h2], heavy_tree, heavy_coords, exclude_indices)
        if clearance > best_score:
            best_score = clearance
            best_pair = (h1, h2)
    return best_pair


def _select_his_tautomer(
    residue: Residue,
    *,
    ph: float,
    heavy_tree: cKDTree | None,
    heavy_coords: np.ndarray,
    heavy_elements: list[str],
    res_heavy_indices: set[int],
) -> str:
    """Select HIP, HID, or HIE using pH and local H-bond geometry."""

    if ph < MODEL_PKA["HIS"]:
        return "HIP"

    amap = residue.atom_map()
    required = ("CG", "ND1", "CE1", "NE2", "CD2")
    if not all(name in amap for name in required) or heavy_tree is None:
        return "HIE"

    nd1 = amap["ND1"].position
    ne2 = amap["NE2"].position
    cg = amap["CG"].position
    ce1 = amap["CE1"].position
    cd2 = amap["CD2"].position

    p_hd1 = _place_sp2_1(nd1, cg, ce1, 1.010)
    p_he2 = _place_sp2_1(ne2, ce1, cd2, 1.010)

    def _score_site(n_pos: np.ndarray, h_pos: np.ndarray) -> float:
        nh_dir = _unit_vector(h_pos - n_pos)
        score = 0.0
        for idx in heavy_tree.query_ball_point(n_pos, r=4.0):
            if idx in res_heavy_indices:
                continue
            q_pos = heavy_coords[idx]
            d_hq = float(np.linalg.norm(q_pos - h_pos))
            elem = heavy_elements[idx]
            if elem in {"O", "N", "S"}:
                if d_hq < 1.45:
                    score -= 10.0 * (1.45 - d_hq) ** 2
                    continue
                d_nq = float(np.linalg.norm(q_pos - n_pos))
                if 2.4 <= d_nq <= 3.6:
                    to_q = q_pos - h_pos
                    cos_ang = float(np.dot(nh_dir, to_q / max(d_hq, 1e-8)))
                    if cos_ang > 0.5:
                        weight = 2.0 if elem == "O" else 1.2
                        score += weight * cos_ang
            elif d_hq < 2.0:
                score -= 10.0 * (2.0 - d_hq) ** 2
        return score

    score_nd1 = _score_site(nd1, p_hd1)
    score_ne2 = _score_site(ne2, p_he2)
    if score_nd1 > score_ne2 + 1e-3:
        return "HID"
    return "HIE"


def _choose_protonation_name(
    residue: Residue,
    *,
    ph: float,
    residue_variants: Mapping[tuple[str, int] | tuple[str, int, str], str] | None,
    disulfide_keys: set[ResidueKey],
    heavy_tree: cKDTree | None,
    heavy_coords: np.ndarray,
    heavy_elements: list[str],
    res_heavy_indices: set[int],
) -> str:
    override = _lookup_variant_override(residue, residue_variants)
    if override is not None:
        return override

    upper = _normalize_variant(residue.name)
    if residue.key in disulfide_keys or upper == "CYX":
        return "CYX"
    if upper in _EXPLICIT_VARIANT_NAMES:
        return upper

    canon = canonical_amino_acid(upper)
    if canon is None:
        return residue.name

    if canon == "ASP":
        return "ASH" if ph < MODEL_PKA["ASP"] else "ASP"
    if canon == "GLU":
        return "GLH" if ph < MODEL_PKA["GLU"] else "GLU"
    if canon == "LYS":
        return "LYN" if ph > MODEL_PKA["LYS"] else "LYS"
    if canon == "CYS":
        return "CYM" if ph > MODEL_PKA["CYS"] else "CYS"
    if canon == "ARG":
        return "ARN" if ph > MODEL_PKA["ARG"] else "ARG"
    if canon == "HIS":
        return _select_his_tautomer(
            residue,
            ph=ph,
            heavy_tree=heavy_tree,
            heavy_coords=heavy_coords,
            heavy_elements=heavy_elements,
            res_heavy_indices=res_heavy_indices,
        )
    return canon


def _heavy_neighbors_in_residue(
    residue: Residue,
    canon: str | None,
) -> dict[str, list[str]]:
    res_upper = residue.name.strip().upper()
    key = res_upper if res_upper in HEAVY_BONDS_BY_RESIDUE else canon
    amap = residue.atom_map()
    adj: dict[str, list[str]] = {name: [] for name, atom in amap.items() if atom.element != "H"}
    if key is not None and key in HEAVY_BONDS_BY_RESIDUE:
        for a1, a2 in HEAVY_BONDS_BY_RESIDUE[key]:
            if a1 in adj and a2 in adj:
                adj[a1].append(a2)
                adj[a2].append(a1)
    if "C" in adj:
        for cterm_o in ("OXT", "OT1", "OT2"):
            if cterm_o in adj:
                adj["C"].append(cterm_o)
                adj[cterm_o].append("C")
    return adj


def _find_reference_atom(
    parent_name: str,
    neighbor_name: str,
    adj: dict[str, list[str]],
    amap: dict[str, AtomRecord],
) -> np.ndarray:
    """Pick a deterministic second-shell heavy atom bonded to neighbor_name."""

    for cand in adj.get(neighbor_name, ()):
        if cand != parent_name and cand in amap:
            return amap[cand].position
    # Fallback synthetic non-collinear reference.
    parent_pos = amap[parent_name].position
    n_pos = amap[neighbor_name].position
    u, _, _ = orthonormal_frame(parent_pos - n_pos)
    return n_pos + u


def _add_custom_template_hydrogens(
    residue: Residue,
    template: Any,
    *,
    heavy_tree: cKDTree | None,
    heavy_coords: np.ndarray,
    heavy_elements: list[str],
    res_heavy_indices: set[int],
) -> None:
    """Place missing hydrogens on a custom residue using an XML residue template."""

    amap = residue.atom_map()
    tmpl_atoms = {a.name: a for a in template.atoms}
    # Build heavy-heavy adjacency and missing H list per heavy parent from template.
    heavy_adj: dict[str, list[str]] = {
        name: [] for name, atom in amap.items() if atom.element != "H"
    }
    missing_h_by_parent: dict[str, list[str]] = {}
    for a1_idx, a2_idx in template.bonds:
        n1 = template.atoms[a1_idx].name
        n2 = template.atoms[a2_idx].name
        e1 = template.atoms[a1_idx].element
        e2 = template.atoms[a2_idx].element
        if e1 != "H" and e2 != "H":
            if n1 in heavy_adj and n2 in heavy_adj:
                heavy_adj[n1].append(n2)
                heavy_adj[n2].append(n1)
        elif e1 == "H" and e2 != "H":
            if n2 in amap and n1 not in amap:
                missing_h_by_parent.setdefault(n2, []).append(n1)
        elif e2 == "H" and e1 != "H" and n1 in amap and n2 not in amap:
            missing_h_by_parent.setdefault(n1, []).append(n2)

    bond_len_by_elem = {"N": 1.01, "O": 0.96, "S": 1.34}
    for parent_name, h_names in missing_h_by_parent.items():
        parent_atom = amap[parent_name]
        p_pos = parent_atom.position
        p_elem = (
            tmpl_atoms[parent_name].element if parent_name in tmpl_atoms else parent_atom.element
        )
        bond_len = bond_len_by_elem.get(p_elem, 1.09)
        nbrs = [amap[n].position for n in heavy_adj.get(parent_name, ()) if n in amap]
        n_h = len(h_names)
        placed_custom: list[tuple[str, np.ndarray]] = []
        if n_h == 1 and len(nbrs) >= 3:
            placed_custom.append(
                (h_names[0], _place_sp3_1(p_pos, nbrs[0], nbrs[1], nbrs[2], bond_len))
            )
        elif n_h == 1 and len(nbrs) == 2:
            placed_custom.append((h_names[0], _place_sp2_1(p_pos, nbrs[0], nbrs[1], bond_len)))
        elif n_h == 1 and len(nbrs) == 1:
            ref = _find_reference_atom(parent_name, heavy_adj[parent_name][0], heavy_adj, amap)
            pos = _place_rot_1(
                p_pos,
                nbrs[0],
                ref,
                bond_len,
                109.5,
                tuple(float(a) for a in range(0, 360, 20)),
                heavy_tree,
                heavy_coords,
                heavy_elements,
                res_heavy_indices,
            )
            placed_custom.append((h_names[0], pos))
        elif n_h == 2 and len(nbrs) >= 2:
            h1, h2 = _place_sp3_2(p_pos, nbrs[0], nbrs[1], bond_len)
            placed_custom.extend([(h_names[0], h1), (h_names[1], h2)])
        elif n_h == 2 and len(nbrs) == 1:
            ref = _find_reference_atom(parent_name, heavy_adj[parent_name][0], heavy_adj, amap)
            h1, h2 = _place_sp2_2(p_pos, nbrs[0], ref, bond_len)
            placed_custom.extend([(h_names[0], h1), (h_names[1], h2)])
        elif n_h == 3 and len(nbrs) >= 1:
            ref = _find_reference_atom(parent_name, heavy_adj[parent_name][0], heavy_adj, amap)
            h1, h2, h3 = _place_sp3_3(
                p_pos, nbrs[0], ref, bond_len, heavy_tree, heavy_coords, res_heavy_indices
            )
            placed_custom.extend(zip(h_names, (h1, h2, h3), strict=True))
        for hname, hpos in placed_custom:
            residue.atoms.append(
                AtomRecord(name=hname, element="H", position=hpos, is_hetatm=residue.is_hetatm)
            )


def add_hydrogens(
    structure: Structure,
    *,
    ph: float = 7.4,
    residue_variants: Mapping[tuple[str, int] | tuple[str, int, str], str] | None = None,
    keep_existing_hydrogens: bool = False,
    custom_templates: Mapping[str, Any] | None = None,
    peptide_bond_cutoff: float = 2.0,
) -> Structure:
    """Assign protonation states and place hydrogens geometrically with clash avoidance.

    Args:
        structure: Input cleaned ``Structure``.
        ph: Target solution pH for default titratable side-chain states.
        residue_variants: Optional explicit variant overrides keyed by
            ``(chain_id, resid)`` or ``(chain_id, resid, insertion_code)``,
            such as ``{("A", 221): "GLH"}``.
        keep_existing_hydrogens: If ``False`` (default), existing hydrogens are
            replaced deterministically. If ``True``, existing hydrogens are kept
            and only missing hydrogens are added.
        custom_templates: Optional mapping of residue name to XML residue
            template object for custom non-standard residues.
        peptide_bond_cutoff: Maximum ``C-N`` distance in Angstrom considered
            bonded across consecutive residues.

    Returns:
        New all-atom ``Structure`` with updated residue variant names, placed
        hydrogen coordinates, and inferred covalent bonds.
    """

    work = _normalize_identity(structure.copy())

    # Strip existing hydrogens unless caller requests preserving them.
    if not keep_existing_hydrogens:
        for chain in work.chains:
            for residue in chain.residues:
                residue.atoms = [atom for atom in residue.atoms if atom.element != "H"]

    # Build global heavy-atom spatial index and per-residue index sets keyed by
    # sequential residue index (never residue.key, so >9,999 wrapped waters never collide).
    heavy_coords_list: list[np.ndarray] = []
    heavy_elements: list[str] = []
    flat_residues: list[Residue] = []
    res_heavy_indices: list[set[int]] = []
    chain_res_indices: list[list[int]] = []
    for chain in work.chains:
        c_indices: list[int] = []
        for residue in chain.residues:
            r_idx = len(flat_residues)
            flat_residues.append(residue)
            c_indices.append(r_idx)
            idx_set: set[int] = set()
            for atom in residue.atoms:
                if atom.element != "H":
                    idx_set.add(len(heavy_coords_list))
                    heavy_coords_list.append(atom.position)
                    heavy_elements.append(atom.element)
            res_heavy_indices.append(idx_set)
        chain_res_indices.append(c_indices)

    heavy_coords = (
        np.asarray(heavy_coords_list, dtype=np.float64)
        if heavy_coords_list
        else np.empty((0, 3), dtype=np.float64)
    )
    heavy_tree = cKDTree(heavy_coords) if heavy_coords.shape[0] > 0 else None

    # Track disulfide residues and inter-residue cross-links bonded to backbone N.
    disulfide_keys: set[ResidueKey] = set()
    external_n_partner_pos: dict[int, np.ndarray] = {}
    res_idx_by_key: dict[ResidueKey, int] = {}
    for r_idx, res in enumerate(flat_residues):
        if not is_water_residue(res.name):
            res_idx_by_key.setdefault(res.key, r_idx)
    for r_idx, res in enumerate(flat_residues):
        res_idx_by_key.setdefault(res.key, r_idx)

    for link in work.cross_links:
        rk1, an1 = link.atom1[:3], link.atom1[3]
        rk2, an2 = link.atom2[:3], link.atom2[3]
        if link.kind == "disulfide":
            disulfide_keys.add(rk1)
            disulfide_keys.add(rk2)
        if rk1 in res_idx_by_key and rk2 in res_idx_by_key:
            idx1 = res_idx_by_key[rk1]
            idx2 = res_idx_by_key[rk2]
            a1 = flat_residues[idx1].get_atom(an1)
            a2 = flat_residues[idx2].get_atom(an2)
            if a1 is not None and a2 is not None:
                if an1 == "N":
                    external_n_partner_pos[idx1] = a2.position
                if an2 == "N":
                    external_n_partner_pos[idx2] = a1.position

    # Detect consecutive peptide C -> N links within each chain.
    for chain, c_indices in zip(work.chains, chain_res_indices, strict=True):
        for pos in range(len(chain.residues) - 1):
            res_prev = chain.residues[pos]
            res_curr = chain.residues[pos + 1]
            c_prev = res_prev.get_atom("C")
            n_curr = res_curr.get_atom("N")
            if (
                c_prev is not None
                and n_curr is not None
                and float(np.linalg.norm(c_prev.position - n_curr.position)) <= peptide_bond_cutoff
            ):
                external_n_partner_pos[c_indices[pos + 1]] = c_prev.position

    # Assign protonation variants and build hydrogens residue by residue.
    for r_idx, residue in enumerate(flat_residues):
        res_upper = residue.name.strip().upper()
        if is_ion_residue(res_upper):
            continue

        if is_water_residue(res_upper):
            existing_h = [a for a in residue.atoms if a.element == "H"]
            oxy = residue.get_atom("O") or next(
                (a for a in residue.atoms if a.element == "O"),
                None,
            )
            if oxy is not None and len(existing_h) == 0:
                h1_pos, h2_pos = _place_water_hydrogens(
                    oxy.position,
                    heavy_tree,
                    heavy_coords,
                    res_heavy_indices[r_idx],
                )
                residue.atoms.append(
                    AtomRecord(
                        name="H1", element="H", position=h1_pos, is_hetatm=residue.is_hetatm
                    )
                )
                residue.atoms.append(
                    AtomRecord(
                        name="H2", element="H", position=h2_pos, is_hetatm=residue.is_hetatm
                    )
                )
            continue

        if not is_protein_residue(res_upper):
            if custom_templates and res_upper in custom_templates:
                _add_custom_template_hydrogens(
                    residue,
                    custom_templates[res_upper],
                    heavy_tree=heavy_tree,
                    heavy_coords=heavy_coords,
                    heavy_elements=heavy_elements,
                    res_heavy_indices=res_heavy_indices[r_idx],
                )
            continue

        if res_upper in CAP_RESIDUES:
            variant_name = res_upper
            canon = None
        else:
            variant_name = _choose_protonation_name(
                residue,
                ph=ph,
                residue_variants=residue_variants,
                disulfide_keys=disulfide_keys,
                heavy_tree=heavy_tree,
                heavy_coords=heavy_coords,
                heavy_elements=heavy_elements,
                res_heavy_indices=res_heavy_indices[r_idx],
            )
            residue.name = variant_name
            residue.variant = variant_name
            canon = VARIANT_TO_CANONICAL.get(variant_name, canonical_amino_acid(variant_name))

        amap = residue.atom_map()
        adj = _heavy_neighbors_in_residue(residue, canon)
        excl = res_heavy_indices[r_idx]

        # Step A: Backbone nitrogen hydrogens (amide H or N-terminal NH3+/NH2+).
        if variant_name != "ACE" and "N" in amap:
            n_pos = amap["N"].position
            prev_c_pos = external_n_partner_pos.get(r_idx)
            if variant_name == "NME":
                if "H" not in amap and "CH3" in amap:
                    partner = (
                        prev_c_pos
                        if prev_c_pos is not None
                        else n_pos + np.array([-1.33, 0.0, 0.0])
                    )
                    h_pos = _place_sp2_1(n_pos, partner, amap["CH3"].position, 1.010)
                    residue.atoms.append(AtomRecord(name="H", element="H", position=h_pos))
                    amap["H"] = residue.atoms[-1]
            elif prev_c_pos is not None:
                # Internal or C-terminal residue: single amide H (except PRO).
                if canon != "PRO" and "H" not in amap and "CA" in amap:
                    h_pos = _place_sp2_1(n_pos, prev_c_pos, amap["CA"].position, 1.010)
                    residue.atoms.append(AtomRecord(name="H", element="H", position=h_pos))
                    amap["H"] = residue.atoms[-1]
            else:
                # Uncapped N-terminus.
                if canon == "PRO":
                    if "CA" in amap and "CD" in amap and not ({"H2", "H3"}.issubset(amap)):
                        h2, h3 = _place_sp3_2(
                            n_pos, amap["CA"].position, amap["CD"].position, 1.010
                        )
                        for hname, hpos in (("H2", h2), ("H3", h3)):
                            if hname not in amap:
                                atom = AtomRecord(name=hname, element="H", position=hpos)
                                residue.atoms.append(atom)
                                amap[hname] = atom
                elif "CA" in amap and not ({"H1", "H2", "H3"}.issubset(amap)):
                    ref = (
                        amap["C"].position
                        if "C" in amap
                        else _find_reference_atom("N", "CA", adj, amap)
                    )
                    h1, h2, h3 = _place_sp3_3(
                        n_pos, amap["CA"].position, ref, 1.010, heavy_tree, heavy_coords, excl
                    )
                    for hname, hpos in (("H1", h1), ("H2", h2), ("H3", h3)):
                        if hname not in amap:
                            atom = AtomRecord(name=hname, element="H", position=hpos)
                            residue.atoms.append(atom)
                            amap[hname] = atom

        # Step B: Sidechain and alpha-carbon hydrogens.
        h_groups = SIDECHAIN_HYDROGENS.get(variant_name, ())
        for parent_name, h_names, bond_len, geom_kind in h_groups:
            if parent_name not in amap:
                continue
            if all(hname in amap for hname in h_names):
                continue
            parent_pos = amap[parent_name].position
            nbr_names = [n for n in adj.get(parent_name, ()) if n in amap]
            nbr_positions = [amap[n].position for n in nbr_names]

            placed: list[tuple[str, np.ndarray]] = []
            if geom_kind == "sp3_1" and len(nbr_positions) >= 3:
                pos = _place_sp3_1(
                    parent_pos, nbr_positions[0], nbr_positions[1], nbr_positions[2], bond_len
                )
                placed.append((h_names[0], pos))
            elif geom_kind == "sp3_2" and len(nbr_positions) >= 2:
                h1, h2 = _place_sp3_2(parent_pos, nbr_positions[0], nbr_positions[1], bond_len)
                placed.extend([(h_names[0], h1), (h_names[1], h2)])
            elif geom_kind == "sp3_3" and len(nbr_positions) >= 1:
                ref = _find_reference_atom(parent_name, nbr_names[0], adj, amap)
                h1, h2, h3 = _place_sp3_3(
                    parent_pos, nbr_positions[0], ref, bond_len, heavy_tree, heavy_coords, excl
                )
                placed.extend([(h_names[0], h1), (h_names[1], h2), (h_names[2], h3)])
            elif geom_kind == "sp3_2_rot" and len(nbr_positions) >= 1:
                ref = _find_reference_atom(parent_name, nbr_names[0], adj, amap)
                h1, h2 = _place_sp3_2_rot(
                    parent_pos, nbr_positions[0], ref, bond_len, heavy_tree, heavy_coords, excl
                )
                placed.extend([(h_names[0], h1), (h_names[1], h2)])
            elif geom_kind == "sp2_1" and len(nbr_positions) >= 2:
                pos = _place_sp2_1(parent_pos, nbr_positions[0], nbr_positions[1], bond_len)
                placed.append((h_names[0], pos))
            elif geom_kind == "sp2_2" and len(nbr_positions) >= 1:
                ref = _find_reference_atom(parent_name, nbr_names[0], adj, amap)
                h1, h2 = _place_sp2_2(parent_pos, nbr_positions[0], ref, bond_len)
                placed.extend([(h_names[0], h1), (h_names[1], h2)])
            elif geom_kind == "rot_1" and len(nbr_positions) >= 1:
                ref = _find_reference_atom(parent_name, nbr_names[0], adj, amap)
                if variant_name in {"ASH", "GLH"}:
                    # Carboxylic acid OH prefers planar syn/anti orientation.
                    angle = 113.0
                    grid = (0.0, 180.0, 15.0, -15.0, 165.0, -165.0)
                elif parent_name == "SG":
                    angle = 96.0
                    grid = tuple(float(a) for a in range(0, 360, 15))
                else:
                    angle = 109.5
                    grid = tuple(float(a) for a in range(0, 360, 15))
                pos = _place_rot_1(
                    parent_pos,
                    nbr_positions[0],
                    ref,
                    bond_len,
                    angle,
                    grid,
                    heavy_tree,
                    heavy_coords,
                    heavy_elements,
                    excl,
                )
                placed.append((h_names[0], pos))

            for hname, hpos in placed:
                if hname not in amap:
                    atom = AtomRecord(name=hname, element="H", position=hpos)
                    residue.atoms.append(atom)
                    amap[hname] = atom

    work.renumber_serials()
    work.bonds = []
    work.infer_bonds(peptide_bond_cutoff=peptide_bond_cutoff)
    return work
