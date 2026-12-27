"""Deterministic CPU unit tests for paired chromophore-protein variants and nested QM regions."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from mlx_atomistic.prep.builder._chemistry import (
    HEAVY_INTERNAL_COORDS,
    dihedral_iupac_deg,
    nerf_place,
)
from mlx_atomistic.prep.builder._protonation import add_hydrogens
from mlx_atomistic.prep.builder._structure import AtomRecord, Chain, CrossLink, Residue, Structure
from mlx_atomistic.prep.paired_variants import (
    LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM,
    MVENUS_7PNN_CHAIN_A_MAP,
    NestedQMRegionSpec,
    ResidueNumberMap,
    _intra_residue_nonbonded_backbone_pairs,
    audit_chromophore_linkages,
    build_paired_point_variant,
    enumerate_pocket_protonation_states,
    extract_nested_qm_regions,
    parse_point_mutation,
)
from mlx_atomistic.qc.embedding import nuclear_mm_repulsion_energy
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM


def _build_canonical_residue(
    name: str,
    resid: int,
    origin: tuple[float, float, float],
    *,
    chain_id: str = "A",
    n_pos: np.ndarray | None = None,
    ca_pos: np.ndarray | None = None,
    c_pos: np.ndarray | None = None,
    o_pos: np.ndarray | None = None,
    add_backbone_h: bool = True,
) -> Residue:
    """Build one canonical heavy-atom residue with optional backbone H and HA."""

    base = np.asarray(origin, dtype=np.float64)
    p_n = base + np.array([0.0, 0.0, 0.0]) if n_pos is None else np.asarray(n_pos, dtype=np.float64)
    p_ca = (
        base + np.array([1.458, 0.0, 0.0])
        if ca_pos is None
        else np.asarray(ca_pos, dtype=np.float64)
    )
    p_c = (
        nerf_place(p_n + np.array([0.0, 1.0, 0.0]), p_n, p_ca, 1.525, 111.2, 180.0)
        if c_pos is None
        else np.asarray(c_pos, dtype=np.float64)
    )
    p_o = (
        nerf_place(p_n, p_ca, p_c, 1.231, 120.8, 180.0)
        if o_pos is None
        else np.asarray(o_pos, dtype=np.float64)
    )

    coords: dict[str, np.ndarray] = {"N": p_n, "CA": p_ca, "C": p_c, "O": p_o}
    atoms = [
        AtomRecord(name="N", element="N", position=p_n),
        AtomRecord(name="CA", element="C", position=p_ca),
        AtomRecord(name="C", element="C", position=p_c),
        AtomRecord(name="O", element="O", position=p_o),
    ]
    if add_backbone_h:
        p_h = nerf_place(p_c, p_ca, p_n, 1.01, 118.0, 0.0)
        atoms.append(AtomRecord(name="H", element="H", position=p_h))
        if name != "GLY":
            p_ha = nerf_place(p_c, p_n, p_ca, 1.09, 109.5, 122.5)
            atoms.append(AtomRecord(name="HA", element="H", position=p_ha))

    canon = "HIS" if name in {"HID", "HIE", "HIP"} else ("GLU" if name == "GLH" else name)
    for aname, elem, p1, p2, p3, length, angle, dihed in HEAVY_INTERNAL_COORDS[canon]:
        pos = nerf_place(coords[p1], coords[p2], coords[p3], length, angle, dihed)
        coords[aname] = pos
        atoms.append(AtomRecord(name=aname, element=elem, position=pos))

    return Residue(name=name, resid=resid, chain_id=chain_id, atoms=atoms, is_hetatm=False)


def _build_water_residue(
    resid: int,
    o_pos: tuple[float, float, float],
    *,
    h1_offset: tuple[float, float, float] = (0.757, 0.586, 0.0),
    h2_offset: tuple[float, float, float] = (-0.757, 0.586, 0.0),
    chain_id: str = "A",
) -> Residue:
    """Build a TIP3P-like water residue with explicit O, H1, and H2 coordinates."""

    p_o = np.asarray(o_pos, dtype=np.float64)
    p_h1 = p_o + np.asarray(h1_offset, dtype=np.float64)
    p_h2 = p_o + np.asarray(h2_offset, dtype=np.float64)
    return Residue(
        name="HOH",
        resid=resid,
        chain_id=chain_id,
        atoms=[
            AtomRecord(name="O", element="O", position=p_o, is_hetatm=True),
            AtomRecord(name="H1", element="H", position=p_h1, is_hetatm=True),
            AtomRecord(name="H2", element="H", position=p_h2, is_hetatm=True),
        ],
        is_hetatm=True,
    )


def _build_cr2_residue(
    upstream_res: Residue,
    *,
    resid: int = 66,
    chain_id: str = "A",
    include_hydrogens: bool = False,
) -> tuple[Residue, Residue]:
    """Build a planar anionic CR2 chromophore covalently linked to upstream and downstream."""

    up_map = upstream_res.atom_map()
    up_ca = up_map["CA"].position
    up_c = up_map["C"].position
    up_o = up_map["O"].position

    # Place CR2 N1 at a canonical 1.335 A trans peptide bond from upstream C.
    n1 = nerf_place(up_o, up_ca, up_c, 1.335, 116.6, 180.0)
    ca1 = nerf_place(up_ca, up_c, n1, 1.458, 121.9, 180.0)
    c1 = nerf_place(up_c, n1, ca1, 1.500, 112.0, 180.0)

    # Build the planar imidazolinone and phenolate rings in the XY plane around c1.
    e_x = (c1 - ca1) / np.linalg.norm(c1 - ca1)
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e_y = np.cross(e_z, e_x)
    e_y /= np.linalg.norm(e_y)

    def _xy(dx: float, dy: float) -> np.ndarray:
        return c1 + dx * e_x + dy * e_y

    n2 = _xy(0.75, 1.08)
    ca2 = _xy(2.05, 0.72)
    c2 = _xy(2.08, -0.68)
    o2 = _xy(3.15, -1.32)
    n3 = _xy(0.78, -1.10)
    ca3 = _xy(0.45, -2.50)
    c3 = _xy(1.65, -3.35)
    o3 = _xy(2.78, -2.90)

    # Methine bridge and phenolate ring pointing along (+e_x, +e_y).
    cb2 = _xy(3.22, 1.42)
    cg2 = _xy(4.52, 0.85)
    cd1 = _xy(5.68, 1.63)
    cd2 = _xy(4.65, -0.54)
    ce1 = _xy(6.95, 1.04)
    ce2 = _xy(5.92, -1.13)
    cz = _xy(7.08, -0.34)
    oh = _xy(8.30, -0.92)

    atoms: list[AtomRecord] = [
        AtomRecord(name="N1", element="N", position=n1, is_hetatm=True),
        AtomRecord(name="CA1", element="C", position=ca1, is_hetatm=True),
        AtomRecord(name="C1", element="C", position=c1, is_hetatm=True),
        AtomRecord(name="N2", element="N", position=n2, is_hetatm=True),
        AtomRecord(name="CA2", element="C", position=ca2, is_hetatm=True),
        AtomRecord(name="C2", element="C", position=c2, is_hetatm=True),
        AtomRecord(name="O2", element="O", position=o2, is_hetatm=True),
        AtomRecord(name="N3", element="N", position=n3, is_hetatm=True),
        AtomRecord(name="CA3", element="C", position=ca3, is_hetatm=True),
        AtomRecord(name="C3", element="C", position=c3, is_hetatm=True),
        AtomRecord(name="O3", element="O", position=o3, is_hetatm=True),
        AtomRecord(name="CB2", element="C", position=cb2, is_hetatm=True),
        AtomRecord(name="CG2", element="C", position=cg2, is_hetatm=True),
        AtomRecord(name="CD1", element="C", position=cd1, is_hetatm=True),
        AtomRecord(name="CD2", element="C", position=cd2, is_hetatm=True),
        AtomRecord(name="CE1", element="C", position=ce1, is_hetatm=True),
        AtomRecord(name="CE2", element="C", position=ce2, is_hetatm=True),
        AtomRecord(name="CZ", element="C", position=cz, is_hetatm=True),
        AtomRecord(name="OH", element="O", position=oh, is_hetatm=True),
    ]

    if include_hydrogens:
        def _unit(vec: np.ndarray) -> np.ndarray:
            return vec / np.linalg.norm(vec)

        atoms.extend(
            [
                AtomRecord(
                    name="HN1",
                    element="H",
                    position=n1 + 1.01 * _unit((n1 - up_c) + (n1 - ca1)),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HA11",
                    element="H",
                    position=ca1 + 1.09 * _unit(0.7 * e_z - 0.7 * e_y),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HA12",
                    element="H",
                    position=ca1 + 1.09 * _unit(-0.7 * e_z - 0.7 * e_y),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HA31",
                    element="H",
                    position=ca3 + 1.09 * _unit(0.7 * e_z - 0.7 * e_x),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HA32",
                    element="H",
                    position=ca3 + 1.09 * _unit(-0.7 * e_z - 0.7 * e_x),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HB2",
                    element="H",
                    position=cb2 + 1.08 * _unit((cb2 - ca2) + (cb2 - cg2)),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HD1",
                    element="H",
                    position=cd1 + 1.08 * _unit((cd1 - cg2) + (cd1 - ce1)),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HD2",
                    element="H",
                    position=cd2 + 1.08 * _unit((cd2 - cg2) + (cd2 - ce2)),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HE1",
                    element="H",
                    position=ce1 + 1.08 * _unit((ce1 - cd1) + (ce1 - cz)),
                    is_hetatm=True,
                ),
                AtomRecord(
                    name="HE2",
                    element="H",
                    position=ce2 + 1.08 * _unit((ce2 - cd2) + (ce2 - cz)),
                    is_hetatm=True,
                ),
            ]
        )

    cr2_res = Residue(
        name="CR2",
        resid=resid,
        chain_id=chain_id,
        atoms=atoms,
        is_hetatm=True,
    )

    # Downstream flanking residue A67 covalently bonded to CR2 C3 at 1.335 A.
    down_n = nerf_place(o3, ca3, c3, 1.335, 116.6, 180.0)
    down_ca = nerf_place(ca3, c3, down_n, 1.458, 121.9, 180.0)
    down_c = nerf_place(c3, down_n, down_ca, 1.525, 111.2, 180.0)
    down_o = nerf_place(down_n, down_ca, down_c, 1.231, 120.8, 180.0)
    down_res = _build_canonical_residue(
        "LEU",
        resid + 1,
        (0.0, 0.0, 0.0),
        chain_id=chain_id,
        n_pos=down_n,
        ca_pos=down_ca,
        c_pos=down_c,
        o_pos=down_o,
    )
    return cr2_res, down_res


def _rotation_aligning(src_unit: np.ndarray, dst_unit: np.ndarray) -> np.ndarray:
    """Return a 3x3 proper rotation matrix mapping unit vector src_unit to dst_unit."""

    v = np.cross(src_unit, dst_unit)
    c = float(np.dot(src_unit, dst_unit))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        ref = np.array([1.0, 0.0, 0.0]) if abs(src_unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(src_unit, ref)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    k = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - c) / (s * s))


def _build_mini_7pnn_pocket(*, include_cr2_hydrogens: bool = False) -> Structure:
    """Construct a synthetic 1.43-A-like mini-7PNN chain A chromophore pocket."""

    # N-terminal ACE cap at A64 and upstream flanking ALA65.
    res_65 = _build_canonical_residue("ALA", 65, (0.0, 0.0, 0.0))
    amap_65 = res_65.atom_map()
    ace_c = nerf_place(
        amap_65["C"].position, amap_65["CA"].position, amap_65["N"].position, 1.335, 121.7, -135.0
    )
    ace_o = nerf_place(amap_65["CA"].position, amap_65["N"].position, ace_c, 1.229, 122.9, 0.0)
    ace_ch3 = nerf_place(
        amap_65["CA"].position, amap_65["N"].position, ace_c, 1.522, 116.6, 180.0
    )
    res_64_ace = Residue(
        name="ACE",
        resid=64,
        chain_id="A",
        atoms=[
            AtomRecord(name="CH3", element="C", position=ace_ch3),
            AtomRecord(name="C", element="C", position=ace_c),
            AtomRecord(name="O", element="O", position=ace_o),
        ],
    )

    res_66_cr2, res_67 = _build_cr2_residue(
        res_65, resid=66, include_hydrogens=include_cr2_hydrogens
    )
    cr2_oh = res_66_cr2.get_atom("OH").position
    cr2_cz = res_66_cr2.get_atom("CZ").position
    phenolate_out = cr2_oh - cr2_cz
    phenolate_out /= np.linalg.norm(phenolate_out)

    # Orient His147 outward along the phenolate CZ -> OH axis so that when mutated to Ser147:
    # - chi1 = -60 deg points Ser OG inward to 2.80 A from CR2 OH (ideal H-bond, zero clash)
    # - chi1 = 180 deg points into clear pocket space (zero clash, no H-bond)
    # - chi1 = +60 deg clashes directly with pocket wall residue Ala149 CB (1.60 A overlap)
    his_ref = _build_canonical_residue("HIS", 147, (0.0, 0.0, 0.0))
    his_amap = his_ref.atom_map()
    ser_cb_local = nerf_place(
        his_amap["C"].position,
        his_amap["N"].position,
        his_amap["CA"].position,
        1.530,
        110.5,
        -122.5,
    )
    ser_og_m60_local = nerf_place(
        his_amap["N"].position, his_amap["CA"].position, ser_cb_local, 1.417, 110.8, -60.0
    )
    ser_og_p60_local = nerf_place(
        his_amap["N"].position, his_amap["CA"].position, ser_cb_local, 1.417, 110.8, 60.0
    )
    cb_to_og_m60 = ser_og_m60_local - ser_cb_local
    cb_to_og_m60 /= np.linalg.norm(cb_to_og_m60)
    rot_his = _rotation_aligning(cb_to_og_m60, -phenolate_out)
    og_m60_rot = rot_his @ ser_og_m60_local
    his_shift = (cr2_oh + 2.80 * phenolate_out) - og_m60_rot
    res_147_his = _build_canonical_residue(
        "HIS",
        147,
        (0.0, 0.0, 0.0),
        n_pos=rot_his @ his_amap["N"].position + his_shift,
        ca_pos=rot_his @ his_amap["CA"].position + his_shift,
        c_pos=rot_his @ his_amap["C"].position + his_shift,
        o_pos=rot_his @ his_amap["O"].position + his_shift,
    )

    # Orient pocket wall residue Ala149 so its CB sits 1.60 A beyond Ser147 OG(+60) along
    # CB -> OG(+60) and its backbone points further away from Ser147 (clash only with chi1=+60).
    og_p60_world = rot_his @ ser_og_p60_local + his_shift
    cb_world = rot_his @ ser_cb_local + his_shift
    clash_dir = og_p60_world - cb_world
    clash_dir /= np.linalg.norm(clash_dir)
    blocker_cb_target = og_p60_world + 1.60 * clash_dir

    ala_ref = _build_canonical_residue("ALA", 149, (0.0, 0.0, 0.0))
    ala_amap = ala_ref.atom_map()
    ala_cb_to_ca = ala_amap["CA"].position - ala_amap["CB"].position
    ala_cb_to_ca /= np.linalg.norm(ala_cb_to_ca)
    rot_ala = _rotation_aligning(ala_cb_to_ca, clash_dir)
    ala_shift = blocker_cb_target - (rot_ala @ ala_amap["CB"].position)
    res_149_ala = _build_canonical_residue(
        "ALA",
        149,
        (0.0, 0.0, 0.0),
        n_pos=rot_ala @ ala_amap["N"].position + ala_shift,
        ca_pos=rot_ala @ ala_amap["CA"].position + ala_shift,
        c_pos=rot_ala @ ala_amap["C"].position + ala_shift,
        o_pos=rot_ala @ ala_amap["O"].position + ala_shift,
    )

    # First- and second-shell pocket residues well separated from each other and from CR2.
    res_93_gln = _build_canonical_residue("GLN", 93, (-6.5, 5.5, 4.5))
    res_95_arg = _build_canonical_residue("ARG", 95, (2.0, 6.8, -4.5))
    res_202_tyr = _build_canonical_residue("TYR", 202, (5.5, -6.5, -5.0))
    res_204_ser = _build_canonical_residue("SER", 204, (-6.5, -6.5, 5.5))
    res_221_glu = _build_canonical_residue("GLU", 221, (-3.0, -7.2, -5.5))

    # C-terminal NME cap attached to Glu221.
    glu_amap = res_221_glu.atom_map()
    nme_n = nerf_place(
        glu_amap["O"].position, glu_amap["CA"].position, glu_amap["C"].position, 1.335, 116.6, 180.0
    )
    nme_ch3 = nerf_place(
        glu_amap["CA"].position, glu_amap["C"].position, nme_n, 1.449, 121.9, 180.0
    )
    res_222_nme = Residue(
        name="NME",
        resid=222,
        chain_id="A",
        atoms=[
            AtomRecord(name="N", element="N", position=nme_n),
            AtomRecord(name="CH3", element="C", position=nme_ch3),
        ],
    )

    # Crystal waters:
    # - HOH434: conserved pocket water near CR2 phenolate OH
    # - HOH502: proton-transfer water included in Q2
    # - HOH501: boundary water with O inside a 9.5 A cutoff and both H outside
    # - HOH503: boundary water with H1 inside a 9.5 A cutoff and O, H2 outside
    # - HOH600: distant bulk water at ~25 A outside the cutoff
    w_434 = _build_water_residue(434, tuple((cr2_oh + np.array([2.9, 2.2, -1.8])).tolist()))
    w_502 = _build_water_residue(502, tuple((cr2_oh + np.array([-3.0, 3.5, 3.8])).tolist()))
    w_501 = _build_water_residue(
        501,
        tuple((cr2_oh + np.array([9.2, 0.0, 0.0])).tolist()),
        h1_offset=(0.757, 0.586, 0.0),
        h2_offset=(0.757, -0.586, 0.0),
    )
    w_503 = _build_water_residue(
        503,
        tuple((cr2_oh + np.array([0.0, 9.9, 0.0])).tolist()),
        h1_offset=(0.0, -0.957, 0.0),
        h2_offset=(0.757, 0.586, 0.0),
    )
    w_600 = _build_water_residue(600, tuple((cr2_oh + np.array([25.0, 0.0, 0.0])).tolist()))

    chain_a = Chain(
        chain_id="A",
        residues=[
            res_64_ace,
            res_65,
            res_66_cr2,
            res_67,
            res_93_gln,
            res_95_arg,
            res_147_his,
            res_149_ala,
            res_202_tyr,
            res_204_ser,
            res_221_glu,
            res_222_nme,
            w_434,
            w_502,
            w_501,
            w_503,
            w_600,
        ],
    )
    cross_links = [
        CrossLink(
            atom1=("A", 65, "", "C"),
            atom2=("A", 66, "", "N1"),
            kind="covalent",
        ),
        CrossLink(
            atom1=("A", 66, "", "C3"),
            atom2=("A", 67, "", "N"),
            kind="covalent",
        ),
    ]
    structure = Structure(chains=[chain_a], cross_links=cross_links)
    structure.renumber_serials()
    structure.infer_bonds()
    return structure


def _assign_synthetic_mm_charges(structure: Structure) -> np.ndarray:
    """Assign realistic partial charges summing cleanly to formal residue charges."""

    charges: list[float] = []
    for chain in structure.chains:
        for res in chain.residues:
            rname = res.name.strip().upper()
            n_res = len(res.atoms)
            if rname == "CR2":
                # Anionic CR2 chromophore: exact net charge -1.0 e.
                q = np.zeros(n_res, dtype=np.float64)
                for idx, atom in enumerate(res.atoms):
                    if atom.name == "OH":
                        q[idx] = -0.80
                    elif atom.name == "O2":
                        q[idx] = -0.50
                    elif atom.name == "O3":
                        q[idx] = -0.40
                    elif atom.name in {"N1", "N2", "N3"}:
                        q[idx] = -0.30
                    elif atom.element == "H":
                        q[idx] = 0.12
                    else:
                        q[idx] = 0.10
                q += (-1.0 - math.fsum(q.tolist())) / float(n_res)
                charges.extend(q.tolist())
            elif rname == "HOH":
                for atom in res.atoms:
                    charges.append(-0.834 if atom.element == "O" else 0.417)
            else:
                target_q = 0.0
                if rname == "ARG":
                    target_q = 1.0
                elif rname == "GLU":
                    target_q = -1.0
                elif rname == "HIP":
                    target_q = 1.0
                q = np.zeros(n_res, dtype=np.float64)
                for idx, atom in enumerate(res.atoms):
                    if atom.name == "N":
                        q[idx] = -0.40
                    elif atom.name == "CA":
                        q[idx] = 0.15
                    elif atom.name == "C":
                        q[idx] = 0.55
                    elif atom.name == "O":
                        q[idx] = -0.55
                    elif atom.element == "H":
                        q[idx] = 0.14
                    elif atom.element == "O":
                        q[idx] = -0.45
                    elif atom.element == "N":
                        q[idx] = -0.30
                    else:
                        q[idx] = 0.05
                q += (target_q - math.fsum(q.tolist())) / float(n_res)
                charges.extend(q.tolist())
    return np.asarray(charges, dtype=np.float64)


def _structure_to_frame(
    structure: Structure,
) -> tuple[
    np.ndarray,
    list[str],
    list[str],
    list[tuple[str, int, str]],
    list[str],
    np.ndarray,
    list[tuple[int, int]],
]:
    """Extract flat frame arrays from an all-atom Structure."""

    positions = structure.positions()
    elements: list[str] = []
    names: list[str] = []
    res_keys: list[tuple[str, int, str]] = []
    res_names: list[str] = []
    for _, _, residue, atom in structure.iter_atoms_with_context():
        elements.append(atom.element)
        names.append(atom.name)
        res_keys.append(residue.key)
        res_names.append(residue.name)
    mm_charges = _assign_synthetic_mm_charges(structure)
    bonds = list(structure.bonds)
    return positions, elements, names, res_keys, res_names, mm_charges, bonds


def test_parse_mutation_and_7pnn_residue_number_map() -> None:
    assert MVENUS_7PNN_CHAIN_A_MAP == {96: 95, 148: 147, 203: 202, 205: 204, 222: 221}

    m1 = parse_point_mutation("H148S")
    assert m1.wt_aa3 == "HIS"
    assert m1.conventional_resid == 148
    assert m1.target_aa3 == "SER"
    assert m1.chain_id is None

    m2 = parse_point_mutation("A:H148S")
    assert m2.chain_id == "A"
    assert m2.wt_aa3 == "HIS"
    assert m2.target_aa3 == "SER"

    m3 = parse_point_mutation("T203Y")
    assert (m3.wt_aa3, m3.conventional_resid, m3.target_aa3) == ("THR", 203, "TYR")

    m4 = parse_point_mutation("A:HIS148SER")
    assert (m4.chain_id, m4.wt_aa3, m4.conventional_resid, m4.target_aa3) == (
        "A",
        "HIS",
        148,
        "SER",
    )

    for bad in ("", "   ", "H148X", "X148S", "148S", ":H148S", "H148"):
        with pytest.raises(ValueError):
            parse_point_mutation(bad)

    pocket = _build_mini_7pnn_pocket()
    num_map = ResidueNumberMap(
        overrides=MVENUS_7PNN_CHAIN_A_MAP,
        offset=-1,
        offset_start_resid=90,
        chain_id="A",
    )
    assert num_map.to_author_resid(148) == 147
    assert num_map.to_author_resid(94) == 93
    assert num_map.to_author_resid(66) == 66

    resolved = num_map.resolve_residue(pocket, "H148S", chromophore_resname="CR2")
    assert resolved.key == ("A", 147, "")

    # Protonation variant labels on His147 are accepted as canonical HIS.
    for variant_name in ("HID", "HIE", "HIP", "HSD", "HSE", "HSP"):
        copy_struct = pocket.copy()
        res_147 = next(r for r in copy_struct.residues() if r.resid == 147)
        res_147.name = variant_name
        assert num_map.resolve_residue(copy_struct, "H148S").key == ("A", 147, "")

    # Mismatched wild-type amino acid fails closed.
    with pytest.raises(ValueError, match="wild-type mismatch"):
        num_map.resolve_residue(pocket, "Y148S", chromophore_resname="CR2")

    # Strict map fails closed for unlisted conventional residue numbers.
    strict_map = ResidueNumberMap(overrides=MVENUS_7PNN_CHAIN_A_MAP, strict=True)
    with pytest.raises(ValueError, match="absent from strict"):
        strict_map.to_author_resid(94)


def test_audit_chromophore_linkages_and_failure_modes() -> None:
    pocket = _build_mini_7pnn_pocket()
    report = audit_chromophore_linkages(pocket, chromophore_resname="CR2", chain_id="A")
    assert report.linkages_intact is True
    assert report.chromophore_key == ("A", 66, "")
    assert report.upstream_residue_key == ("A", 65, "")
    assert report.downstream_residue_key == ("A", 67, "")
    assert report.upstream_link_atoms == ("C", "N1")
    assert report.downstream_link_atoms == ("C3", "N")
    assert report.upstream_bond_length_angstrom == pytest.approx(1.335, abs=1e-3)
    assert report.downstream_bond_length_angstrom == pytest.approx(1.335, abs=1e-3)
    assert report.n_terminal_cap == "ACE"
    assert report.c_terminal_cap == "NME"
    assert report.terminal_cap_keys == (("A", 64, ""), ("A", 222, ""))
    assert dict(report.missing_heavy_atoms) == {}

    # Missing canonical heavy atom is recorded in the audit report.
    incomplete = pocket.copy()
    tyr_res = next(r for r in incomplete.residues() if r.resid == 202)
    tyr_res.atoms = [a for a in tyr_res.atoms if a.name != "OH"]
    rep_incomplete = audit_chromophore_linkages(incomplete)
    assert rep_incomplete.missing_heavy_atoms[("A", 202, "")] == ("OH",)

    # Custom chromophore code using standard N/C atom names succeeds.
    custom = pocket.copy()
    cr2_res = next(r for r in custom.residues() if r.resid == 66)
    cr2_res.name = "CRO"
    cr2_res.get_atom("N1").name = "N"
    cr2_res.get_atom("C3").name = "C"
    rep_custom = audit_chromophore_linkages(custom, chromophore_resname="CRO")
    assert rep_custom.upstream_link_atoms == ("C", "N")
    assert rep_custom.downstream_link_atoms == ("C", "N")

    # Broken upstream peptide bond fails closed.
    broken_up = pocket.copy()
    next(r for r in broken_up.residues() if r.resid == 65).get_atom("C").position += np.array(
        [0.0, 0.0, 2.5]
    )
    with pytest.raises(ValueError, match="broken upstream chromophore peptide bond"):
        audit_chromophore_linkages(broken_up)

    # Broken downstream peptide bond fails closed.
    broken_down = pocket.copy()
    next(r for r in broken_down.residues() if r.resid == 67).get_atom("N").position += np.array(
        [0.0, 0.0, 2.5]
    )
    with pytest.raises(ValueError, match="broken downstream chromophore peptide bond"):
        audit_chromophore_linkages(broken_down)

    # Duplicate chromophore residue fails closed.
    dup = pocket.copy()
    dup.chains[0].residues.append(
        Residue(name="CR2", resid=300, chain_id="A", atoms=[], is_hetatm=True)
    )
    with pytest.raises(ValueError, match="expected exactly 1"):
        audit_chromophore_linkages(dup)


def test_paired_h148s_variant_backbone_identity_and_rotamer_ranking() -> None:
    parent = _build_mini_7pnn_pocket()
    parent_positions_before = parent.positions().copy()

    bundle = build_paired_point_variant(
        parent,
        "H148S",
        residue_map=MVENUS_7PNN_CHAIN_A_MAP,
        chain_id="A",
        chromophore_resname="CR2",
        candidate_chi1_deg=(60.0, 180.0, -60.0),
    )

    # Input parent structure stays completely untouched.
    np.testing.assert_array_equal(parent.positions(), parent_positions_before)
    assert next(r for r in parent.residues() if r.resid == 147).name == "HIS"

    assert bundle.resolved_residue_key == ("A", 147, "")
    assert bundle.mutation.wt_aa3 == "HIS"
    assert bundle.mutation.target_aa3 == "SER"
    assert bundle.parent_chromophore_audit is not None
    assert bundle.variant_chromophore_audit is not None
    assert bundle.parent_chromophore_audit.linkages_intact is True
    assert bundle.variant_chromophore_audit.linkages_intact is True
    assert bundle.variant_chromophore_audit.upstream_bond_length_angstrom == pytest.approx(
        bundle.parent_chromophore_audit.upstream_bond_length_angstrom, abs=1e-12
    )
    assert bundle.variant_chromophore_audit.downstream_bond_length_angstrom == pytest.approx(
        bundle.parent_chromophore_audit.downstream_bond_length_angstrom, abs=1e-12
    )

    # Backbone atoms (N, CA, C, O, H, HA) on residue 147 are bitwise identical.
    parent_147 = next(r for r in bundle.parent.residues() if r.resid == 147).atom_map()
    variant_147 = next(r for r in bundle.variant.residues() if r.resid == 147).atom_map()
    assert {"N", "CA", "C", "O", "H", "HA"}.issubset(bundle.preserved_backbone_atoms)
    for bb_name in bundle.preserved_backbone_atoms:
        np.testing.assert_array_equal(parent_147[bb_name].position, variant_147[bb_name].position)
    assert set(variant_147) == {"N", "CA", "C", "O", "H", "HA", "CB", "OG"}

    # Rotamer ranking: clash-free H-bonding (-60 deg) #1, clash-free (180 deg) #2, clashed (+60) #3.
    assert len(bundle.rotamer_proposals) == 3
    best, middle, worst = bundle.rotamer_proposals
    assert bundle.selected_rotamer == best
    assert best.chi_angles_deg == (-60.0,)
    assert best.steric_clash_score == 0.0
    assert best.hbond_candidate_count >= 1
    assert middle.chi_angles_deg == (180.0,)
    assert middle.steric_clash_score == 0.0
    assert worst.chi_angles_deg == (60.0,)
    assert worst.steric_clash_score > 1.0
    assert worst.min_nonbonded_distance_angstrom == pytest.approx(1.60, abs=1e-3)

    # Verify exact IUPAC chi1 angle and canonical CB-OG bond length for every proposal.
    for proposal in bundle.rotamer_proposals:
        amap = next(r for r in proposal.structure.residues() if r.resid == 147).atom_map()
        measured_chi1 = dihedral_iupac_deg(
            amap["N"].position, amap["CA"].position, amap["CB"].position, amap["OG"].position
        )
        expected_chi1 = proposal.chi_angles_deg[0]
        diff = ((measured_chi1 - expected_chi1 + 180.0) % 360.0) - 180.0
        assert abs(diff) < 1e-9
        cb_og = float(np.linalg.norm(amap["OG"].position - amap["CB"].position))
        assert cb_og == pytest.approx(1.417, abs=1e-9)

    # Rejects mismatched wild-type assertion, direct chromophore mutations, and broken CR2 bonds.
    with pytest.raises(ValueError, match="wild-type mismatch"):
        build_paired_point_variant(parent, "Y148S", residue_map=MVENUS_7PNN_CHAIN_A_MAP)
    with pytest.raises(ValueError, match="chromophore"):
        build_paired_point_variant(parent, "Y66F", residue_map=MVENUS_7PNN_CHAIN_A_MAP)

    broken_parent = parent.copy()
    next(r for r in broken_parent.residues() if r.resid == 65).get_atom("C").position += np.array(
        [0.0, 0.0, 2.0]
    )
    with pytest.raises(ValueError, match="broken upstream chromophore peptide bond"):
        build_paired_point_variant(broken_parent, "H148S", residue_map=MVENUS_7PNN_CHAIN_A_MAP)

    # All-atom HIE parent strips old His side-chain hydrogens while preserving backbone H and HA.
    all_atom_parent = add_hydrogens(
        parent,
        residue_variants={("A", 147): "HIE", ("A", 221): "GLH"},
        keep_existing_hydrogens=True,
    )
    hie_bundle = build_paired_point_variant(
        all_atom_parent,
        "H148S",
        residue_map=MVENUS_7PNN_CHAIN_A_MAP,
        candidate_chi1_deg=(-60.0, 60.0, 180.0),
    )
    hie_parent_147 = next(r for r in hie_bundle.parent.residues() if r.resid == 147).atom_map()
    hie_variant_147 = next(r for r in hie_bundle.variant.residues() if r.resid == 147).atom_map()
    assert "HD2" not in hie_variant_147
    assert "HE2" not in hie_variant_147
    assert {"N", "CA", "C", "O", "HA", "CB", "OG"}.issubset(hie_variant_147)
    for bb_name in hie_bundle.preserved_backbone_atoms:
        np.testing.assert_array_equal(
            hie_parent_147[bb_name].position, hie_variant_147[bb_name].position
        )

    # Mutating a flanking residue preserves the covalent peptide linkage into CR2.
    flank_bundle = build_paired_point_variant(parent, "A65V", chromophore_resname="CR2")
    assert flank_bundle.variant_chromophore_audit is not None
    assert flank_bundle.variant_chromophore_audit.linkages_intact is True
    assert flank_bundle.variant_chromophore_audit.upstream_bond_length_angstrom == pytest.approx(
        1.335, abs=1e-3
    )


def test_paired_variant_chi1_chi2_and_zero_chi_targets() -> None:
    parent = _build_mini_7pnn_pocket()

    # Two-torsion target (Ser204 -> Tyr204 via conventional S205Y).
    tyr_bundle = build_paired_point_variant(
        parent,
        "A:S205Y",
        residue_map=MVENUS_7PNN_CHAIN_A_MAP,
        candidate_chi1_deg=(-60.0, 180.0),
        candidate_chi2_deg=(90.0, 0.0),
    )
    assert len(tyr_bundle.rotamer_proposals) == 4
    for proposal in tyr_bundle.rotamer_proposals:
        amap = next(r for r in proposal.structure.residues() if r.resid == 204).atom_map()
        chi1 = dihedral_iupac_deg(
            amap["N"].position, amap["CA"].position, amap["CB"].position, amap["CG"].position
        )
        chi2 = dihedral_iupac_deg(
            amap["CA"].position, amap["CB"].position, amap["CG"].position, amap["CD1"].position
        )
        d1 = ((chi1 - proposal.chi_angles_deg[0] + 180.0) % 360.0) - 180.0
        d2 = ((chi2 - proposal.chi_angles_deg[1] + 180.0) % 360.0) - 180.0
        assert abs(d1) < 1e-9
        assert abs(d2) < 1e-9

    # Zero-torsion targets (GLY and ALA) emit one deterministic proposal.
    gly_bundle = build_paired_point_variant(
        parent,
        "H148G",
        residue_map=MVENUS_7PNN_CHAIN_A_MAP,
    )
    assert len(gly_bundle.rotamer_proposals) == 1
    assert gly_bundle.selected_rotamer.chi_angles_deg == ()


@pytest.mark.parametrize(
    ("mutation", "branches", "sign"),
    [("S205I", ("CG1", "CG2"), 1), ("S205T", ("OG1", "CG2"), 1), ("S205V", ("CG1", "CG2"), -1)],
)
def test_every_rotamer_of_a_branched_target_has_the_natural_handedness(
    mutation, branches, sign
) -> None:
    # The signs come from observed ILE, THR and VAL residues in PDB entry 1GB1.
    bundle = build_paired_point_variant(
        _build_mini_7pnn_pocket(), mutation, residue_map=MVENUS_7PNN_CHAIN_A_MAP
    )
    assert len(bundle.rotamer_proposals) == (9 if mutation == "S205I" else 3)
    for proposal in bundle.rotamer_proposals:
        amap = next(r for r in proposal.structure.residues() if r.resid == 204).atom_map()
        center = amap["CB"].position
        volume = np.linalg.det([amap[n].position - center for n in ("CA", *branches)])
        assert 2.5 < sign * volume < 2.8


def test_paired_variant_single_template_cloning_isolation_and_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rotamer enumeration builds the mutated template once and keeps all proposals isolated."""

    parent = _build_mini_7pnn_pocket()
    parent.box_lengths = np.array([40.0, 40.0, 40.0], dtype=np.float64)
    parent.box_matrix = np.diag([40.0, 40.0, 40.0])
    parent.metadata = {"tag": "parent", "nested": [1, 2]}
    parent.cross_links.append(
        CrossLink(atom1=("A", 147, "", "NE2"), atom2=("A", 202, "", "OH"), kind="drop_sc")
    )
    parent.cross_links.append(
        CrossLink(atom1=("A", 147, "", "CA"), atom2=("A", 202, "", "CA"), kind="keep_bb")
    )
    parent.renumber_serials()
    parent.infer_bonds()

    copy_calls = 0
    renumber_calls = 0
    infer_calls = 0
    orig_copy = Structure.copy
    orig_renumber = Structure.renumber_serials
    orig_infer = Structure.infer_bonds

    def _spy_copy(self: Structure) -> Structure:
        nonlocal copy_calls
        copy_calls += 1
        return orig_copy(self)

    def _spy_renumber(self: Structure) -> None:
        nonlocal renumber_calls
        renumber_calls += 1
        orig_renumber(self)

    def _spy_infer(self: Structure, *args, **kwargs):
        nonlocal infer_calls
        infer_calls += 1
        return orig_infer(self, *args, **kwargs)

    monkeypatch.setattr(Structure, "copy", _spy_copy)
    monkeypatch.setattr(Structure, "renumber_serials", _spy_renumber)
    monkeypatch.setattr(Structure, "infer_bonds", _spy_infer)

    _intra_residue_nonbonded_backbone_pairs.cache_clear()
    bundle = build_paired_point_variant(
        parent,
        "A:H148Y",
        residue_map=MVENUS_7PNN_CHAIN_A_MAP,
        candidate_chi1_deg=(-60.0, 60.0, 180.0),
        candidate_chi2_deg=(90.0, 0.0),
    )

    assert len(bundle.rotamer_proposals) == 6
    # Only one deepcopy (parent_copy) and one renumber_serials + infer_bonds across 6 rotamers.
    assert copy_calls == 1
    assert renumber_calls == 1
    assert infer_calls == 1

    # @lru_cache hits across all remaining rotamers of the same residue type.
    cache_info = _intra_residue_nonbonded_backbone_pairs.cache_info()
    assert cache_info.misses == 1
    assert cache_info.hits == 5

    # Restore spies before running ground-truth reference verification on every proposal.
    monkeypatch.setattr(Structure, "copy", orig_copy)
    monkeypatch.setattr(Structure, "renumber_serials", orig_renumber)
    monkeypatch.setattr(Structure, "infer_bonds", orig_infer)

    for proposal in bundle.rotamer_proposals:
        assert all(link.kind != "drop_sc" for link in proposal.structure.cross_links)
        assert any(link.kind == "keep_bb" for link in proposal.structure.cross_links)
        ref = proposal.structure.copy()
        ref.renumber_serials()
        ref.bonds = []
        ref.infer_bonds()
        assert proposal.structure.bonds == ref.bonds
        assert [a.serial for a in proposal.structure.atoms()] == [a.serial for a in ref.atoms()]

    # Mutating one proposal does not leak into sibling proposals or parent.
    other = bundle.rotamer_proposals[1].structure
    other_pos_before = other.positions().copy()
    chosen = bundle.rotamer_proposals[0].structure
    chosen.chains[0].residues[0].atoms[0].position[0] += 50.0
    chosen.bonds.append((999, 1000))
    chosen.metadata["nested"].append(3)
    assert chosen.box_lengths is not None and other.box_lengths is not None
    chosen.box_lengths[0] += 5.0

    np.testing.assert_array_equal(other.positions(), other_pos_before)
    assert (999, 1000) not in other.bonds
    assert other.metadata["nested"] == [1, 2]
    assert other.box_lengths[0] == 40.0
    assert bundle.parent.metadata["nested"] == [1, 2]


def test_enumerate_pocket_protonation_states_matrix_and_validation() -> None:
    pocket = _build_mini_7pnn_pocket()
    candidates = enumerate_pocket_protonation_states(
        pocket,
        {
            ("A", 221): ("GLU", "GLH"),
            ("A", 147): ("HID", "HIE", "HIP"),
        },
    )
    assert len(candidates) == 6

    expected = [
        ("A:147=HID,A:221=GLU", 0, -1),
        ("A:147=HID,A:221=GLH", 1, 0),
        ("A:147=HIE,A:221=GLU", 0, -1),
        ("A:147=HIE,A:221=GLH", 1, 0),
        ("A:147=HIP,A:221=GLU", 1, 0),
        ("A:147=HIP,A:221=GLH", 2, 1),
    ]
    observed = [
        (c.provenance_tag, c.net_formal_charge_delta, c.pocket_formal_charge) for c in candidates
    ]
    assert observed == expected

    # Applying a candidate returns a deep copy without mutating the input pocket.
    hie_glh = next(c for c in candidates if c.provenance_tag == "A:147=HIE,A:221=GLH")
    labeled = hie_glh.apply_to_structure(pocket)
    assert next(r for r in labeled.residues() if r.resid == 147).name == "HIE"
    assert next(r for r in labeled.residues() if r.resid == 221).name == "GLH"
    assert next(r for r in pocket.residues() if r.resid == 147).name == "HIS"
    assert next(r for r in pocket.residues() if r.resid == 221).name == "GLU"

    # CHARMM aliases normalize cleanly to AMBER/OpenMM variant names.
    charmm = enumerate_pocket_protonation_states(
        pocket,
        {("A", 147): ("HSD", "HSE", "HSP"), ("A", 221): ("GLUP",)},
    )
    assert [c.provenance_tag for c in charmm] == [
        "A:147=HID,A:221=GLH",
        "A:147=HIE,A:221=GLH",
        "A:147=HIP,A:221=GLH",
    ]

    # Validation rejects incompatible states, duplicate normalized aliases, and bare strings.
    with pytest.raises(ValueError, match="incompatible"):
        enumerate_pocket_protonation_states(pocket, {("A", 147): ("GLH",)})
    with pytest.raises(ValueError, match="duplicate normalized"):
        enumerate_pocket_protonation_states(pocket, {("A", 147): ("HID", "HSD")})
    with pytest.raises(ValueError, match="bare string"):
        enumerate_pocket_protonation_states(pocket, {("A", 147): "HID"})
    with pytest.raises(ValueError, match="not found"):
        enumerate_pocket_protonation_states(pocket, {("A", 999): ("HID",)})


def test_extract_nested_qm_regions_identical_frame_link_atoms_and_whole_waters() -> None:
    base_pocket = _build_mini_7pnn_pocket(include_cr2_hydrogens=True)
    all_atom = add_hydrogens(
        base_pocket,
        residue_variants={("A", 147): "HIE", ("A", 221): "GLH"},
        keep_existing_hydrogens=True,
    )
    # Re-add explicit covalent links for CR2 if any bond indices shifted after H addition.
    all_atom.infer_bonds()

    positions, elements, names, res_keys, res_names, mm_charges, bonds = _structure_to_frame(
        all_atom
    )

    backbone_exclude = {"N", "CA", "C", "O", "H", "H1", "H2", "H3", "HA", "OXT", "OT1", "OT2"}

    def _res_indices(resid: int, *, sidechain_only: bool = False) -> list[int]:
        out: list[int] = []
        for idx, (rk, aname) in enumerate(zip(res_keys, names, strict=True)):
            if rk == ("A", resid, "") and (not sidechain_only or aname not in backbone_exclude):
                out.append(idx)
        return out

    q0_idx = _res_indices(66)
    q1_idx = sorted(
        set(q0_idx)
        | set(_res_indices(202, sidechain_only=True))
        | set(_res_indices(147, sidechain_only=True))
        | set(_res_indices(95, sidechain_only=True))
        | set(_res_indices(221, sidechain_only=True))
        | set(_res_indices(434))
    )
    q2_idx = sorted(
        set(q1_idx)
        | set(_res_indices(204, sidechain_only=True))
        | set(_res_indices(93, sidechain_only=True))
        | set(_res_indices(502))
    )

    specs = (
        NestedQMRegionSpec(name="Q0", atom_indices=tuple(q0_idx), charge=-1, spin=0),
        NestedQMRegionSpec(name="Q1", atom_indices=tuple(q1_idx), charge=0, spin=0),
        NestedQMRegionSpec(name="Q2", atom_indices=tuple(q2_idx), charge=0, spin=0),
    )

    # Use a 9.5 A cutoff anchored on core Q0 so HOH501 and HOH503 straddle the boundary
    # while HOH600 (25 A away) stays outside.
    cutoff_bohr = 9.5 / BOHR_TO_ANGSTROM
    q0, q1, q2 = extract_nested_qm_regions(
        positions,
        elements,
        names,
        res_keys,
        res_names,
        mm_charges,
        bonds,
        specs,
        cutoff_bohr=cutoff_bohr,
        charge_scheme="shift",
        anchor_mode="core",
        imaging_convention="unwrapped_same_frame",
    )

    # Strict nested set inclusion Q0 subset Q1 subset Q2.
    assert set(q0.qm_atom_indices) < set(q1.qm_atom_indices) < set(q2.qm_atom_indices)
    assert [r.name for r in (q0, q1, q2)] == ["Q0", "Q1", "Q2"]

    # Check exact cut counts: Q0 has 2 peptide cuts, Q1 adds 4 CA-CB cuts, Q2 adds 2 CA-CB cuts.
    assert len(q0.cut_bonds) == 2
    assert len(q1.cut_bonds) == 6
    assert len(q2.cut_bonds) == 8

    # Verify deterministic link-hydrogen geometry along qm_atom -> mm_host unit vectors.
    for region in (q0, q1, q2):
        assert region.imaging_convention == "unwrapped_same_frame"
        assert region.qm_system.n_atoms == len(region.qm_atom_indices) + len(region.cut_bonds)
        assert abs(region.charge_conservation_residual) < 1e-12
        assert region.zeroed_host_charge_sum == 0.0
        assert (
            abs(
                (region.total_mm_pool_charge + region.excluded_qm_charge_sum)
                - region.total_frame_charge
            )
            < 1e-12
        )

        # Zero QM atoms leak into the MM pool or EmbeddingShell.
        assert set(region.qm_atom_indices).isdisjoint(region.mm_pool_frame_indices)
        assert set(region.qm_atom_indices).isdisjoint(region.selected_mm_frame_indices)

        # Selected EmbeddingShell coordinates match exact Bohr conversion of selected frame rows.
        expected_mm_bohr = positions[list(region.selected_mm_frame_indices)] / BOHR_TO_ANGSTROM
        np.testing.assert_allclose(
            region.embedding_shell.field.coords_bohr, expected_mm_bohr, atol=1e-12, rtol=0.0
        )
        assert region.mm_shell_net_charge == pytest.approx(
            region.embedding_shell.net_charge, abs=1e-15
        )
        assert region.point_charge_field == region.embedding_shell.field

        # Every cut bond has an exact collinear link H at C-H (1.09 A) or N-H (1.01 A),
        # and the cut MM host atom carries exact 0.0 charge in the MM pool.
        mm_pool_charge_by_frame = {
            frame_idx: float(region.embedding_shell.field.charges[sel_pos])
            for sel_pos, frame_idx in enumerate(region.selected_mm_frame_indices)
        }
        for link_i, detail in enumerate(region.cut_bond_details):
            qm_pos = positions[detail.qm_atom_index]
            mm_pos = positions[detail.mm_host_index]
            unit_vec = (mm_pos - qm_pos) / np.linalg.norm(mm_pos - qm_pos)
            expected_len = LINK_HYDROGEN_BOND_LENGTHS_ANGSTROM[detail.qm_element]
            expected_pos = qm_pos + expected_len * unit_vec
            np.testing.assert_allclose(
                region.link_atom_positions_angstrom[link_i], expected_pos, atol=1e-12
            )
            np.testing.assert_allclose(
                detail.link_position_angstrom, expected_pos, atol=1e-12
            )
            qm_link_bohr = region.qm_system.positions_bohr[len(region.qm_atom_indices) + link_i]
            np.testing.assert_allclose(
                qm_link_bohr, expected_pos / BOHR_TO_ANGSTROM, atol=1e-12
            )
            assert mm_pool_charge_by_frame[detail.mm_host_index] == 0.0
            assert len(detail.redistributed_mm_indices) > 0

        # Ready-to-run QC tuple works directly with native nuclear-MM Coulomb repulsion.
        qm_sys, pc_field, shell = region.as_qc_inputs()
        e_nuc_mm = nuclear_mm_repulsion_energy(qm_sys, pc_field)
        assert math.isfinite(e_nuc_mm)
        assert shell is region.embedding_shell

        # Boundary waters HOH501 and HOH503 stay completely whole (all 3 atoms kept),
        # while distant HOH600 is completely excluded.
        selected_set = set(region.selected_mm_frame_indices)
        for boundary_resid in (501, 503):
            w_atoms = _res_indices(boundary_resid)
            assert len(w_atoms) == 3
            assert set(w_atoms).issubset(selected_set)
        assert set(_res_indices(600)).isdisjoint(selected_set)

    # Q0's link distances verify both N-H (1.01 A) and C-H (1.09 A) cuts.
    q0_link_lengths = sorted(d.link_distance_angstrom for d in q0.cut_bond_details)
    assert q0_link_lengths == [1.01, 1.09]

    # Full-frame cutoff proves exact charge conservation between QM + MM shell and full frame,
    # and per-group charge conservation for every shifted MM group.
    full_q0, full_q1, full_q2 = extract_nested_qm_regions(
        positions,
        elements,
        names,
        res_keys,
        res_names,
        mm_charges,
        bonds,
        specs,
        cutoff_angstrom=100.0,
        charge_scheme="shift",
    )
    for region in (full_q0, full_q1, full_q2):
        assert (
            abs(
                (region.mm_shell_net_charge + region.excluded_qm_charge_sum)
                - region.total_frame_charge
            )
            < 1e-12
        )
        qm_set = set(region.qm_atom_indices)
        orig_by_res: dict[tuple[str, int, str], float] = {}
        for idx, rk in enumerate(res_keys):
            if idx not in qm_set:
                orig_by_res[rk] = orig_by_res.get(rk, 0.0) + float(mm_charges[idx])
        post_by_res: dict[tuple[str, int, str], float] = {}
        for sel_pos, frame_idx in enumerate(region.selected_mm_frame_indices):
            rk = res_keys[frame_idx]
            post_by_res[rk] = post_by_res.get(rk, 0.0) + float(
                region.embedding_shell.field.charges[sel_pos]
            )
        assert set(orig_by_res) == set(post_by_res)
        for rk in orig_by_res:
            assert abs(orig_by_res[rk] - post_by_res[rk]) < 1e-12

    # required_groups retains distant HOH600 whole and cleanly ignores HOH434 once promoted to Q1.
    unique_res_order: list[tuple[str, int, str]] = []
    for rk in res_keys:
        if not unique_res_order or unique_res_order[-1] != rk:
            unique_res_order.append(rk)
    group_434 = unique_res_order.index(("A", 434, ""))
    group_600 = unique_res_order.index(("A", 600, ""))
    req_q0, req_q1, req_q2 = extract_nested_qm_regions(
        positions,
        elements,
        names,
        res_keys,
        res_names,
        mm_charges,
        bonds,
        specs,
        cutoff_bohr=cutoff_bohr,
        required_groups=(group_434, group_600),
        anchor_mode="core",
    )
    assert set(_res_indices(600)).issubset(set(req_q0.selected_mm_frame_indices))
    assert set(_res_indices(600)).issubset(set(req_q1.selected_mm_frame_indices))
    assert set(_res_indices(600)).issubset(set(req_q2.selected_mm_frame_indices))
    assert set(_res_indices(434)).issubset(set(req_q0.selected_mm_frame_indices))
    assert set(_res_indices(434)).isdisjoint(set(req_q1.selected_mm_frame_indices))

    # Omitting charge infers exact integer charge (-1) for anionic CR2 Q0.
    (inferred_q0,) = extract_nested_qm_regions(
        positions,
        elements,
        names,
        res_keys,
        res_names,
        mm_charges,
        bonds,
        (NestedQMRegionSpec(name="Q0", atom_indices=tuple(q0_idx), charge=None, spin=0),),
        cutoff_bohr=cutoff_bohr,
    )
    assert inferred_q0.qm_system.charge == -1

    # zero_host scheme accounts for dropped host charges explicitly to < 1e-12 e.
    (zero_q0,) = extract_nested_qm_regions(
        positions,
        elements,
        names,
        res_keys,
        res_names,
        mm_charges,
        bonds,
        (specs[0],),
        cutoff_angstrom=100.0,
        charge_scheme="zero_host",
    )
    assert abs(zero_q0.charge_conservation_residual) < 1e-12
    assert (
        abs(
            (
                zero_q0.mm_shell_net_charge
                + zero_q0.excluded_qm_charge_sum
                + zero_q0.zeroed_host_charge_sum
            )
            - zero_q0.total_frame_charge
        )
        < 1e-12
    )
    assert all(d.redistributed_mm_indices == () for d in zero_q0.cut_bond_details)

    # Returned arrays and dataclasses are immutable.
    with pytest.raises(ValueError, match="read-only"):
        q0.link_atom_positions_angstrom[0, 0] = 0.0
    with pytest.raises(FrozenInstanceError):
        q0.name = "mutated"  # type: ignore[misc]


def test_extract_nested_qm_regions_rejects_invalid_nesting_and_boundaries() -> None:
    positions = np.array(
        [
            [0.0, 0.0, 0.0],  # 0: C (Q0)
            [1.09, 0.0, 0.0],  # 1: H (Q0)
            [1.54, 0.0, 0.0],  # 2: C (MM host)
            [3.00, 0.0, 0.0],  # 3: C (MM receiver)
            [4.09, 0.0, 0.0],  # 4: H (MM receiver)
        ],
        dtype=np.float64,
    )
    elements = ["C", "H", "C", "C", "H"]
    names = ["C1", "H1", "C2", "C3", "H3"]
    res_keys = [("A", 1, ""), ("A", 1, ""), ("A", 2, ""), ("A", 2, ""), ("A", 2, "")]
    res_names = ["CR2", "CR2", "ALA", "ALA", "ALA"]
    mm_charges = np.array([-0.2, 0.2, 0.3, -0.4, 0.1], dtype=np.float64)
    bonds = [(0, 1), (0, 2), (2, 3), (3, 4)]

    # Non-strict nesting (equal sets) fails closed.
    same_specs = (
        NestedQMRegionSpec(name="Q0", atom_indices=(0, 1), charge=0),
        NestedQMRegionSpec(name="Q1", atom_indices=(0, 1), charge=0),
    )
    with pytest.raises(ValueError, match="strict set inclusion"):
        extract_nested_qm_regions(
            positions, elements, names, res_keys, res_names, mm_charges, bonds, same_specs
        )

    # Disjoint or non-subset outer region fails closed.
    bad_nest = (
        NestedQMRegionSpec(name="Q0", atom_indices=(0, 1), charge=0),
        NestedQMRegionSpec(name="Q1", atom_indices=(0, 2, 3), charge=0),
    )
    with pytest.raises(ValueError, match="strict set inclusion"):
        extract_nested_qm_regions(
            positions, elements, names, res_keys, res_names, mm_charges, bonds, bad_nest
        )

    # Cutting a bond to a hydrogen atom fails closed.
    h_cut = (NestedQMRegionSpec(name="Q0", atom_indices=(0,), charge=0),)
    with pytest.raises(ValueError, match="hydrogen"):
        extract_nested_qm_regions(
            positions, elements, names, res_keys, res_names, mm_charges, bonds, h_cut
        )

    # Shifting host charge when the MM host is the only atom in its group fails closed.
    isolated_host_groups = [0, 0, 1, 2, 2]
    with pytest.raises(ValueError, match="no remaining non-host MM atoms"):
        extract_nested_qm_regions(
            positions,
            elements,
            names,
            res_keys,
            res_names,
            mm_charges,
            bonds,
            (NestedQMRegionSpec(name="Q0", atom_indices=(0, 1), charge=0),),
            group_ids=isolated_host_groups,
            charge_scheme="shift",
        )

    # Omitting charge when excluded MM charge is non-integer fails closed.
    non_int_charges = np.array([-0.25, 0.0, 0.3, -0.15, 0.1], dtype=np.float64)
    with pytest.raises(ValueError, match="deviates from nearest integer"):
        extract_nested_qm_regions(
            positions,
            elements,
            names,
            res_keys,
            res_names,
            non_int_charges,
            bonds,
            (NestedQMRegionSpec(name="Q0", atom_indices=(0, 1), charge=None),),
        )

    # Conflicting cutoff arguments and invalid charge_scheme fail closed.
    with pytest.raises(ValueError, match="at most one"):
        extract_nested_qm_regions(
            positions,
            elements,
            names,
            res_keys,
            res_names,
            mm_charges,
            bonds,
            (NestedQMRegionSpec(name="Q0", atom_indices=(0, 1), charge=0),),
            cutoff_bohr=10.0,
            cutoff_angstrom=5.0,
        )
    with pytest.raises(ValueError, match="charge_scheme"):
        extract_nested_qm_regions(
            positions,
            elements,
            names,
            res_keys,
            res_names,
            mm_charges,
            bonds,
            (NestedQMRegionSpec(name="Q0", atom_indices=(0, 1), charge=0),),
            charge_scheme="invalid",  # type: ignore[arg-type]
        )
