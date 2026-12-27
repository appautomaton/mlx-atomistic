"""Pure-Python PDB and mmCIF structure parser, auditor, and cleaner."""

from __future__ import annotations

import copy
import importlib.util
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import groupby
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.spatial import cKDTree

from mlx_atomistic.prep._parsing import format_pdb_field_hybrid36, parse_pdb_int_hybrid36
from mlx_atomistic.prep.builder._chemistry import (
    CANONICAL_HEAVY_ATOMS,
    CAP_RESIDUES,
    HEAVY_BONDS_BY_RESIDUE,
    HEAVY_INTERNAL_COORDS,
    canonical_amino_acid,
    covalent_radius_from_symbol,
    dihedral_iupac_deg,
    is_ion_residue,
    is_protein_residue,
    is_water_residue,
    nerf_place,
    normalize_element,
)
from mlx_atomistic.prep.prepare import MissingPrepDependencyError

# CHARMM spelling of the ILE delta methyl. All tables here use the PDB spelling.
_ILE_PDB_NAMES = {"CD": "CD1", "HD1": "HD11", "HD2": "HD12", "HD3": "HD13"}

_WATER_OH_CUTOFF = 1.35

WaterRetentionMode = Literal["none", "all", "buried"]
ResidueKey = tuple[str, int, str]
AtomKey = tuple[str, int, str, str]


@dataclass
class AtomRecord:
    """Single atom record in a biomolecular structure."""

    name: str
    element: str
    position: np.ndarray
    serial: int = 0
    altloc: str = ""
    occupancy: float = 1.0
    b_factor: float = 0.0
    is_hetatm: bool = False
    formal_charge: int = 0

    def __post_init__(self) -> None:
        self.name = self.name.strip()
        self.element = normalize_element(self.element, self.name)
        self.position = np.asarray(self.position, dtype=np.float64).reshape((3,))
        self.altloc = self.altloc.strip()


@dataclass
class Residue:
    """Residue containing an ordered list of atoms."""

    name: str
    resid: int
    insertion_code: str = ""
    chain_id: str = "A"
    atoms: list[AtomRecord] = field(default_factory=list)
    is_hetatm: bool = False
    variant: str | None = None

    @property
    def key(self) -> ResidueKey:
        """Return unique (chain_id, resid, insertion_code) identifier."""

        return (self.chain_id, int(self.resid), self.insertion_code)

    def atom_map(self) -> dict[str, AtomRecord]:
        """Return a name-to-atom mapping for the residue."""

        return {atom.name: atom for atom in self.atoms}

    def get_atom(self, name: str) -> AtomRecord | None:
        """Return the first atom with the requested name, or None."""

        for atom in self.atoms:
            if atom.name == name:
                return atom
        return None


@dataclass
class Chain:
    """Biomolecular chain holding ordered residues."""

    chain_id: str
    residues: list[Residue] = field(default_factory=list)


@dataclass(frozen=True)
class CrossLink:
    """Explicit or detected covalent bond between two residue atoms."""

    atom1: AtomKey
    atom2: AtomKey
    kind: str = "link"
    distance: float | None = None


@dataclass
class Structure:
    """Mutable biomolecular structure with chains, box geometry, and bonds."""

    chains: list[Chain] = field(default_factory=list)
    box_lengths: np.ndarray | None = None
    box_matrix: np.ndarray | None = None
    cross_links: list[CrossLink] = field(default_factory=list)
    bonds: list[tuple[int, int]] = field(default_factory=list)
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def residues(self) -> list[Residue]:
        """Return all residues in chain and residue order."""

        out: list[Residue] = []
        for chain in self.chains:
            out.extend(chain.residues)
        return out

    def atoms(self) -> list[AtomRecord]:
        """Return all atoms in flat chain, residue, and atom order."""

        out: list[AtomRecord] = []
        for chain in self.chains:
            for residue in chain.residues:
                out.extend(residue.atoms)
        return out

    def iter_atoms_with_context(self) -> list[tuple[int, Chain, Residue, AtomRecord]]:
        """Return (global_index, chain, residue, atom) tuples."""

        out: list[tuple[int, Chain, Residue, AtomRecord]] = []
        idx = 0
        for chain in self.chains:
            for residue in chain.residues:
                for atom in residue.atoms:
                    out.append((idx, chain, residue, atom))
                    idx += 1
        return out

    @property
    def atom_count(self) -> int:
        """Total number of atoms across all chains."""

        return sum(len(res.atoms) for chain in self.chains for res in chain.residues)

    @property
    def residue_count(self) -> int:
        """Total number of residues across all chains."""

        return sum(len(chain.residues) for chain in self.chains)

    def positions(self) -> np.ndarray:
        """Return (n_atoms, 3) float64 coordinate array in Angstrom."""

        all_atoms = self.atoms()
        if not all_atoms:
            return np.empty((0, 3), dtype=np.float64)
        return np.asarray([atom.position for atom in all_atoms], dtype=np.float64)

    def copy(self) -> Structure:
        """Return a deep copy of the structure."""

        return copy.deepcopy(self)

    def renumber_serials(self) -> None:
        """Assign contiguous 1-based serial numbers to all atoms."""

        serial = 1
        for chain in self.chains:
            for residue in chain.residues:
                for atom in residue.atoms:
                    atom.serial = serial
                    serial += 1

    def infer_bonds(self, *, peptide_bond_cutoff: float = 2.0) -> list[tuple[int, int]]:
        """Infer and store the full covalent bond list as sorted (i, j) pairs."""

        bond_set: set[tuple[int, int]] = set()
        atom_key_to_index: dict[AtomKey, int] = {}
        residue_slices: list[
            tuple[Chain, Residue, dict[str, int], list[tuple[int, AtomRecord]]]
        ] = []

        global_idx = 0
        for chain in self.chains:
            for residue in chain.residues:
                name_to_idx: dict[str, int] = {}
                res_atoms: list[tuple[int, AtomRecord]] = []
                for atom in residue.atoms:
                    name_to_idx[atom.name] = global_idx
                    res_atoms.append((global_idx, atom))
                    global_idx += 1
                residue_slices.append((chain, residue, name_to_idx, res_atoms))

        # Two-pass cross-link atom lookup: non-water atoms take priority over wrapped waters.
        for pass_water in (False, True):
            for chain, residue, _, res_atoms in residue_slices:
                if is_water_residue(residue.name) != pass_water:
                    continue
                for idx, atom in res_atoms:
                    akey = (chain.chain_id, residue.resid, residue.insertion_code, atom.name)
                    atom_key_to_index.setdefault(akey, idx)

        def _add(i: int, j: int) -> None:
            if i != j:
                bond_set.add((min(i, j), max(i, j)))

        # Keep valid explicit bonds that still fit inside current atom count.
        n_atoms = global_idx
        for i, j in self.bonds:
            if 0 <= i < n_atoms and 0 <= j < n_atoms and i != j:
                _add(i, j)

        # Intra-residue covalent bonds.
        for _, residue, name_to_idx, res_atoms in residue_slices:
            res_upper = residue.name.strip().upper()
            canon = canonical_amino_acid(res_upper)
            if is_ion_residue(res_upper):
                continue
            if is_water_residue(res_upper):
                oxy_indices = [idx for idx, a in res_atoms if a.element == "O"]
                hyd_indices = [idx for idx, a in res_atoms if a.element == "H"]
                for o_idx in oxy_indices:
                    o_pos = self._atom_pos_from_slice(res_atoms, o_idx)
                    for h_idx in hyd_indices:
                        h_pos = self._atom_pos_from_slice(res_atoms, h_idx)
                        if float(np.linalg.norm(o_pos - h_pos)) <= _WATER_OH_CUTOFF:
                            _add(o_idx, h_idx)
                continue

            if res_upper in CAP_RESIDUES or canon is not None:
                template_key = res_upper if res_upper in HEAVY_BONDS_BY_RESIDUE else canon
                if template_key is not None and template_key in HEAVY_BONDS_BY_RESIDUE:
                    for a1, a2 in HEAVY_BONDS_BY_RESIDUE[template_key]:
                        if a1 in name_to_idx and a2 in name_to_idx:
                            _add(name_to_idx[a1], name_to_idx[a2])
                if "C" in name_to_idx:
                    for cterm_o in ("OXT", "OT1", "OT2"):
                        if cterm_o in name_to_idx:
                            _add(name_to_idx["C"], name_to_idx[cterm_o])
                # Bond each hydrogen to its nearest heavy atom in the same residue.
                heavy = [(idx, a) for idx, a in res_atoms if a.element != "H"]
                hyds = [(idx, a) for idx, a in res_atoms if a.element == "H"]
                if heavy and hyds:
                    heavy_xyz = np.asarray([a.position for _, a in heavy], dtype=np.float64)
                    for h_idx, h_atom in hyds:
                        dists = np.linalg.norm(heavy_xyz - h_atom.position, axis=1)
                        nearest = int(np.argmin(dists))
                        if float(dists[nearest]) <= 1.55:
                            _add(h_idx, heavy[nearest][0])
                continue

            # Generic heterogen or modified residue: distance-based covalent detection.
            m = len(res_atoms)
            if m > 1:
                xyz = np.asarray([a.position for _, a in res_atoms], dtype=np.float64)
                radii = np.asarray(
                    [covalent_radius_from_symbol(a.element) for _, a in res_atoms],
                    dtype=np.float64,
                )
                for a_pos in range(m):
                    idx_a, atom_a = res_atoms[a_pos]
                    for b_pos in range(a_pos + 1, m):
                        idx_b, atom_b = res_atoms[b_pos]
                        if atom_a.element == "H" and atom_b.element == "H":
                            continue
                        dist = float(np.linalg.norm(xyz[a_pos] - xyz[b_pos]))
                        cutoff = 1.22 * float(radii[a_pos] + radii[b_pos])
                        if 0.4 <= dist <= cutoff:
                            _add(idx_a, idx_b)

        # Inter-residue peptide bonds within each chain.
        cursor = 0
        for chain in self.chains:
            n_res = len(chain.residues)
            chain_slices = residue_slices[cursor : cursor + n_res]
            cursor += n_res
            for pos in range(n_res - 1):
                _, res_a, map_a, atoms_a = chain_slices[pos]
                _, res_b, map_b, atoms_b = chain_slices[pos + 1]
                if is_water_residue(res_a.name) or is_water_residue(res_b.name):
                    continue
                if is_ion_residue(res_a.name) or is_ion_residue(res_b.name):
                    continue
                c_idx = map_a.get("C")
                n_idx = map_b.get("N")
                if c_idx is not None and n_idx is not None:
                    c_pos = self._atom_pos_from_slice(atoms_a, c_idx)
                    n_pos = self._atom_pos_from_slice(atoms_b, n_idx)
                    if float(np.linalg.norm(c_pos - n_pos)) <= peptide_bond_cutoff:
                        _add(c_idx, n_idx)

        # Explicit and detected cross-links (disulfides, LINK, modified-residue links).
        for link in self.cross_links:
            idx1 = atom_key_to_index.get(link.atom1)
            idx2 = atom_key_to_index.get(link.atom2)
            if idx1 is not None and idx2 is not None:
                _add(idx1, idx2)

        self.bonds = sorted(bond_set)
        return self.bonds

    @staticmethod
    def _atom_pos_from_slice(
        res_atoms: Sequence[tuple[int, AtomRecord]],
        target_idx: int,
    ) -> np.ndarray:
        for idx, atom in res_atoms:
            if idx == target_idx:
                return atom.position
        msg = f"atom index {target_idx} not found in residue slice"
        raise KeyError(msg)

    def to_pdb_string(self) -> str:
        """Serialize the structure to a PDB-formatted string."""

        lines: list[str] = []
        if self.box_lengths is not None and len(self.box_lengths) == 3:
            lx, ly, lz = (float(v) for v in self.box_lengths)
            lines.append(
                f"CRYST1{lx:9.3f}{ly:9.3f}{lz:9.3f}  90.00  90.00  90.00 P 1           1"
            )
        serial = 1
        for chain in self.chains:
            for residue in chain.residues:
                rec = "HETATM" if residue.is_hetatm else "ATOM  "
                raw_name = residue.name.strip()
                resname_field = (
                    f"{raw_name[:4]:<4s}" if len(raw_name) >= 4 else f"{raw_name[:3]:>3s} "
                )
                chain_char = (chain.chain_id or "A")[0]
                resid_str = format_pdb_field_hybrid36(int(residue.resid), 4)
                icode = (residue.insertion_code or " ")[0]
                for atom in residue.atoms:
                    ser_str = format_pdb_field_hybrid36(serial, 5)
                    aname = atom.name[:4]
                    aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
                    x, y, z = (float(v) for v in atom.position)
                    elem = atom.element[:2].upper().rjust(2)
                    lines.append(
                        f"{rec}{ser_str} {aname_fmt} {resname_field}"
                        f"{chain_char}{resid_str}{icode}   "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}{atom.occupancy:6.2f}{atom.b_factor:6.2f}"
                        f"          {elem}"
                    )
                    serial += 1
            lines.append("TER")
        lines.append("END")
        return "\n".join(lines) + "\n"

    def write_pdb(self, path: str | Path) -> None:
        """Write the structure to a PDB file."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_pdb_string(), encoding="utf-8")


@dataclass(frozen=True)
class MissingAtomsReport:
    """Audit of missing and reconstructed heavy atoms."""

    missing_by_residue: dict[ResidueKey, list[str]] = field(default_factory=dict)
    rebuilt_by_residue: dict[ResidueKey, list[str]] = field(default_factory=dict)
    missing_oxt: list[ResidueKey] = field(default_factory=list)
    rebuilt_oxt: list[ResidueKey] = field(default_factory=list)


@dataclass(frozen=True)
class MissingLoop:
    """Detected chain break or missing internal loop between consecutive residues."""

    chain_id: str
    before_resid: int
    after_resid: int
    before_resname: str
    after_resname: str
    c_n_distance: float
    missing_residue_count_estimate: int


@dataclass(frozen=True)
class CleanStructureResult:
    """Output of `clean_structure` with full structural diagnostics."""

    structure: Structure
    missing_atoms: MissingAtomsReport
    missing_loops: list[MissingLoop]
    disulfides: list[tuple[ResidueKey, ResidueKey]]
    covalent_links: list[CrossLink]
    removed_altlocs: int
    kept_waters: int
    removed_waters: int
    removed_heterogens: list[str]
    capped_termini: list[ResidueKey]


def _cell_matrix_from_parameters(
    a: float,
    b: float,
    c: float,
    alpha_deg: float,
    beta_deg: float,
    gamma_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (lengths, row-vector cell_matrix) from crystallographic unit cell."""

    lengths = np.asarray([a, b, c], dtype=np.float64)
    if (
        abs(alpha_deg - 90.0) < 1e-4
        and abs(beta_deg - 90.0) < 1e-4
        and abs(gamma_deg - 90.0) < 1e-4
    ):
        return lengths, np.diag(lengths)
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    gamma = math.radians(gamma_deg)
    cos_a = math.cos(alpha)
    cos_b = math.cos(beta)
    cos_g = math.cos(gamma)
    sin_g = math.sin(gamma)
    va = np.array([a, 0.0, 0.0], dtype=np.float64)
    vb = np.array([b * cos_g, b * sin_g, 0.0], dtype=np.float64)
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = max(0.0, c * c - cx * cx - cy * cy)
    vc = np.array([cx, cy, math.sqrt(cz_sq)], dtype=np.float64)
    return lengths, np.vstack([va, vb, vc])


def _parse_formal_charge(raw: str) -> int:
    text = raw.strip()
    if not text:
        return 0
    if text[-1] in {"+", "-"} and text[:-1].isdigit():
        sign = 1 if text[-1] == "+" else -1
        return sign * int(text[:-1])
    if text[0] in {"+", "-"} and text[1:].isdigit():
        return int(text)
    try:
        return int(text)
    except ValueError:
        return 0


def _parse_pdb(path: Path, *, model_index: int = 0) -> Structure:
    """Parse a PDB file purely in Python."""

    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    box_lengths: np.ndarray | None = None
    box_matrix: np.ndarray | None = None
    cross_links: list[CrossLink] = []
    conect_pairs: list[tuple[int, int]] = []

    chains_order: list[str] = []
    chains_map: dict[str, Chain] = {}
    serial_to_index: dict[int, int] = {}

    saw_model = False
    done_target_model = False
    current_model = -1
    atom_counter = 0

    current_residue: Residue | None = None
    current_res_sig: tuple[str, int, str, str, bool] | None = None
    active_blank_chain: str | None = None
    last_atom_was_blank_chain = False
    explicit_chain_ids: set[str] = set()
    for raw_l in lines:
        r_tag = raw_l[:6].strip()
        if r_tag in {"ATOM", "HETATM"} and len(raw_l) >= 22:
            cid_raw = raw_l[21:22].strip()
            if cid_raw:
                explicit_chain_ids.add(cid_raw)

    def _next_blank_chain_id() -> str:
        for code in range(ord("A"), ord("Z") + 1):
            cand = chr(code)
            if cand not in chains_map and cand not in explicit_chain_ids:
                return cand
        idx = 1
        while f"C{idx}" in chains_map or f"C{idx}" in explicit_chain_ids:
            idx += 1
        return f"C{idx}"

    for line in lines:
        rec = line[:6].strip()
        if rec == "CRYST1" and len(line) >= 54:
            try:
                a = float(line[6:15])
                b = float(line[15:24])
                c = float(line[24:33])
                alpha = float(line[33:40])
                beta = float(line[40:47])
                gamma = float(line[47:54])
                if a > 1.0 and b > 1.0 and c > 1.0:
                    box_lengths, box_matrix = _cell_matrix_from_parameters(
                        a, b, c, alpha, beta, gamma
                    )
            except ValueError:
                pass
            continue

        if rec == "SSBOND" and len(line) >= 35:
            try:
                c1 = line[15:16].strip() or "A"
                r1 = int(line[17:21].strip())
                ic1 = line[21:22].strip()
                c2 = line[29:30].strip() or "A"
                r2 = int(line[31:35].strip())
                ic2 = line[35:36].strip() if len(line) > 35 else ""
                cross_links.append(
                    CrossLink(
                        atom1=(c1, r1, ic1, "SG"),
                        atom2=(c2, r2, ic2, "SG"),
                        kind="disulfide",
                    )
                )
            except ValueError:
                pass
            continue

        if rec == "LINK" and len(line) >= 56:
            try:
                a1 = line[12:16].strip()
                c1 = line[21:22].strip() or "A"
                r1 = int(line[22:26].strip())
                ic1 = line[26:27].strip()
                a2 = line[42:46].strip()
                c2 = line[51:52].strip() or "A"
                r2 = int(line[52:56].strip())
                ic2 = line[56:57].strip() if len(line) > 56 else ""
                dist = None
                if len(line) >= 78:
                    try:
                        dist = float(line[73:78].strip())
                    except ValueError:
                        dist = None
                cross_links.append(
                    CrossLink(
                        atom1=(c1, r1, ic1, a1),
                        atom2=(c2, r2, ic2, a2),
                        kind="link",
                        distance=dist,
                    )
                )
            except ValueError:
                pass
            continue

        if rec == "MODEL":
            saw_model = True
            current_model += 1
            current_residue = None
            current_res_sig = None
            continue
        if rec == "ENDMDL":
            if saw_model and current_model == model_index:
                done_target_model = True
            current_residue = None
            current_res_sig = None
            continue

        if rec == "CONECT" and len(line) >= 16:
            try:
                src = parse_pdb_int_hybrid36(line[6:11])
            except ValueError:
                continue
            for start in (11, 16, 21, 26):
                chunk = line[start : start + 5].strip()
                if chunk:
                    try:
                        dst = parse_pdb_int_hybrid36(line[start : start + 5])
                        conect_pairs.append((src, dst))
                    except ValueError:
                        pass
            continue

        if done_target_model or (saw_model and current_model != model_index):
            continue

        if rec == "TER":
            current_residue = None
            current_res_sig = None
            if last_atom_was_blank_chain:
                active_blank_chain = None
                last_atom_was_blank_chain = False
            continue

        if rec not in {"ATOM", "HETATM"} or len(line) < 54:
            continue

        try:
            serial = parse_pdb_int_hybrid36(line[6:11])
        except ValueError:
            serial = atom_counter + 1
        atom_name = line[12:16].strip()
        altloc = line[16:17].strip()
        resname = line[17:21].strip()
        raw_chain_id = line[21:22].strip()
        if raw_chain_id:
            chain_id = raw_chain_id
            last_atom_was_blank_chain = False
        else:
            if active_blank_chain is None:
                active_blank_chain = _next_blank_chain_id()
            chain_id = active_blank_chain
            last_atom_was_blank_chain = True
        try:
            resid = parse_pdb_int_hybrid36(line[22:26])
        except ValueError:
            resid = 0
        icode = line[26:27].strip()
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        occupancy = 1.0
        if len(line) >= 60 and line[54:60].strip():
            try:
                occupancy = float(line[54:60])
            except ValueError:
                occupancy = 1.0
        b_factor = 0.0
        if len(line) >= 66 and line[60:66].strip():
            try:
                b_factor = float(line[60:66])
            except ValueError:
                b_factor = 0.0
        raw_elem = line[76:78].strip() if len(line) >= 78 else ""
        charge_str = line[78:80].strip() if len(line) >= 80 else ""
        element = normalize_element(raw_elem, atom_name, resname)
        is_hetatm = rec == "HETATM"

        if chain_id not in chains_map:
            chains_order.append(chain_id)
            chains_map[chain_id] = Chain(chain_id=chain_id)

        res_sig = (chain_id, resid, icode, resname, is_hetatm)
        if current_residue is None or current_res_sig != res_sig:
            current_residue = Residue(
                name=resname,
                resid=resid,
                insertion_code=icode,
                chain_id=chain_id,
                is_hetatm=is_hetatm,
            )
            current_res_sig = res_sig
            chains_map[chain_id].residues.append(current_residue)
        residue = current_residue

        atom = AtomRecord(
            name=atom_name,
            element=element,
            position=np.array([x, y, z], dtype=np.float64),
            serial=serial,
            altloc=altloc,
            occupancy=occupancy,
            b_factor=b_factor,
            is_hetatm=is_hetatm,
            formal_charge=_parse_formal_charge(charge_str),
        )
        residue.atoms.append(atom)
        serial_to_index.setdefault(serial, atom_counter)
        atom_counter += 1

    if saw_model and current_model < model_index:
        msg = f"model_index={model_index} out of range for PDB file {path}"
        raise IndexError(msg)

    explicit_bonds: list[tuple[int, int]] = []
    seen_bonds: set[tuple[int, int]] = set()
    for src, dst in conect_pairs:
        idx1 = serial_to_index.get(src)
        idx2 = serial_to_index.get(dst)
        if idx1 is not None and idx2 is not None and idx1 != idx2:
            pair = (min(idx1, idx2), max(idx1, idx2))
            if pair not in seen_bonds:
                seen_bonds.add(pair)
                explicit_bonds.append(pair)

    return Structure(
        chains=[chains_map[cid] for cid in chains_order],
        box_lengths=box_lengths,
        box_matrix=box_matrix,
        cross_links=cross_links,
        bonds=explicit_bonds,
        source_path=str(path),
        metadata={"format": "pdb", "parser": "native_python"},
    )


def _tokenize_mmcif(text: str) -> list[str]:
    """Tokenize an mmCIF file according to STAR/CIF quoting rules."""

    tokens: list[str] = []
    lines = text.splitlines()
    n_lines = len(lines)
    idx = 0
    while idx < n_lines:
        line = lines[idx]
        if line.startswith(";"):
            block = [line[1:]]
            idx += 1
            while idx < n_lines and not lines[idx].startswith(";"):
                block.append(lines[idx])
                idx += 1
            tokens.append("\n".join(block).strip())
            idx += 1
            continue

        pos = 0
        length = len(line)
        while pos < length:
            ch = line[pos]
            if ch in {" ", "\t", "\r"}:
                pos += 1
                continue
            if ch == "#":
                break
            if ch in {"'", '"'}:
                quote = ch
                pos += 1
                start = pos
                while pos < length:
                    if line[pos] == quote and (
                        pos + 1 == length or line[pos + 1] in {" ", "\t", "\r"}
                    ):
                        break
                    pos += 1
                tokens.append(line[start:pos])
                pos += 1
                continue
            start = pos
            while pos < length and line[pos] not in {" ", "\t", "\r"}:
                pos += 1
            tokens.append(line[start:pos])
        idx += 1
    return tokens


def _parse_mmcif_tables(
    text: str,
) -> tuple[dict[str, str], dict[str, tuple[list[str], list[list[str]]]]]:
    """Extract single-value items and loop_ tables from mmCIF text."""

    tokens = _tokenize_mmcif(text)
    scalars: dict[str, str] = {}
    loops: dict[str, tuple[list[str], list[list[str]]]] = {}
    n_tok = len(tokens)
    pos = 0
    while pos < n_tok:
        tok = tokens[pos]
        if tok.lower() == "loop_":
            pos += 1
            columns: list[str] = []
            while pos < n_tok and tokens[pos].startswith("_"):
                columns.append(tokens[pos])
                pos += 1
            if not columns:
                continue
            n_cols = len(columns)
            rows: list[list[str]] = []
            while pos < n_tok:
                cur = tokens[pos]
                cur_low = cur.lower()
                if (
                    cur.startswith("_")
                    or cur_low in {"loop_", "stop_"}
                    or cur_low.startswith(("data_", "save_"))
                ):
                    break
                if pos + n_cols > n_tok:
                    break
                rows.append(tokens[pos : pos + n_cols])
                pos += n_cols
            category = columns[0].split(".", 1)[0]
            loops[category] = (columns, rows)
            continue
        if tok.startswith("_") and pos + 1 < n_tok:
            scalars[tok] = tokens[pos + 1]
            pos += 2
            continue
        pos += 1
    return scalars, loops


def _cif_clean(value: str) -> str:
    return "" if value in {".", "?"} else value.strip()


def _parse_mmcif(path: Path, *, model_index: int = 0) -> Structure:
    """Parse an mmCIF file purely in Python."""

    text = path.read_text(encoding="utf-8", errors="replace")
    scalars, loops = _parse_mmcif_tables(text)

    box_lengths: np.ndarray | None = None
    box_matrix: np.ndarray | None = None
    try:
        a_s = _cif_clean(scalars.get("_cell.length_a", ""))
        b_s = _cif_clean(scalars.get("_cell.length_b", ""))
        c_s = _cif_clean(scalars.get("_cell.length_c", ""))
        if a_s and b_s and c_s:
            a, b, c = float(a_s), float(b_s), float(c_s)
            alpha = float(_cif_clean(scalars.get("_cell.angle_alpha", "90.0")) or "90.0")
            beta = float(_cif_clean(scalars.get("_cell.angle_beta", "90.0")) or "90.0")
            gamma = float(_cif_clean(scalars.get("_cell.angle_gamma", "90.0")) or "90.0")
            if a > 1.0 and b > 1.0 and c > 1.0:
                box_lengths, box_matrix = _cell_matrix_from_parameters(
                    a, b, c, alpha, beta, gamma
                )
    except ValueError:
        pass

    cross_links: list[CrossLink] = []
    if "_struct_conn" in loops:
        cols, rows = loops["_struct_conn"]
        col_idx = {name: i for i, name in enumerate(cols)}

        def _sc(row: list[str], *names: str, default: str = "") -> str:
            for nm in names:
                if nm in col_idx:
                    val = _cif_clean(row[col_idx[nm]])
                    if val:
                        return val
            return default

        for row in rows:
            conn_type = _sc(row, "_struct_conn.conn_type_id").lower()
            if conn_type not in {"disulf", "covale"}:
                continue
            try:
                c1 = _sc(
                    row,
                    "_struct_conn.ptnr1_auth_asym_id",
                    "_struct_conn.ptnr1_label_asym_id",
                    default="A",
                )
                r1 = int(
                    _sc(
                        row,
                        "_struct_conn.ptnr1_auth_seq_id",
                        "_struct_conn.ptnr1_label_seq_id",
                    )
                )
                ic1 = _sc(row, "_struct_conn.pdbx_ptnr1_PDB_ins_code")
                a1 = _sc(
                    row,
                    "_struct_conn.ptnr1_auth_atom_id",
                    "_struct_conn.ptnr1_label_atom_id",
                )
                c2 = _sc(
                    row,
                    "_struct_conn.ptnr2_auth_asym_id",
                    "_struct_conn.ptnr2_label_asym_id",
                    default="A",
                )
                r2 = int(
                    _sc(
                        row,
                        "_struct_conn.ptnr2_auth_seq_id",
                        "_struct_conn.ptnr2_label_seq_id",
                    )
                )
                ic2 = _sc(row, "_struct_conn.pdbx_ptnr2_PDB_ins_code")
                a2 = _sc(
                    row,
                    "_struct_conn.ptnr2_auth_atom_id",
                    "_struct_conn.ptnr2_label_atom_id",
                )
                kind = "disulfide" if conn_type == "disulf" else "link"
                cross_links.append(
                    CrossLink(atom1=(c1, r1, ic1, a1), atom2=(c2, r2, ic2, a2), kind=kind)
                )
            except (KeyError, ValueError):
                continue

    if "_atom_site" not in loops:
        msg = f"mmCIF file {path} contains no _atom_site loop"
        raise ValueError(msg)

    cols, rows = loops["_atom_site"]
    col_idx = {name: i for i, name in enumerate(cols)}

    def _get(row: list[str], *candidates: str, default: str = "") -> str:
        for name in candidates:
            if name in col_idx:
                val = _cif_clean(row[col_idx[name]])
                if val:
                    return val
        return default

    # Determine available model numbers in order.
    seen_models: list[str] = []
    if "_atom_site.pdbx_PDB_model_num" in col_idx:
        m_col = col_idx["_atom_site.pdbx_PDB_model_num"]
        for row in rows:
            m_val = _cif_clean(row[m_col]) or "1"
            if m_val not in seen_models:
                seen_models.append(m_val)
        if model_index >= len(seen_models):
            msg = f"model_index={model_index} out of range for mmCIF file {path}"
            raise IndexError(msg)
        target_model = seen_models[model_index]
    else:
        if model_index != 0:
            msg = f"model_index={model_index} out of range for mmCIF file {path}"
            raise IndexError(msg)
        target_model = None

    chains_order: list[str] = []
    chains_map: dict[str, Chain] = {}
    residue_maps: dict[str, dict[tuple[ResidueKey, str], Residue]] = {}

    for row_num, row in enumerate(rows, start=1):
        if target_model is not None:
            m_val = _get(row, "_atom_site.pdbx_PDB_model_num", default="1")
            if m_val != target_model:
                continue
        group_pdb = _get(row, "_atom_site.group_PDB", default="ATOM").upper()
        is_hetatm = group_pdb == "HETATM"
        serial_s = _get(row, "_atom_site.id", default=str(row_num))
        try:
            serial = int(serial_s)
        except ValueError:
            serial = row_num
        atom_name = _get(row, "_atom_site.auth_atom_id", "_atom_site.label_atom_id")
        altloc = _get(row, "_atom_site.label_alt_id", default="")
        resname = _get(row, "_atom_site.auth_comp_id", "_atom_site.label_comp_id")
        chain_id = _get(row, "_atom_site.auth_asym_id", "_atom_site.label_asym_id", default="A")
        resid_s = _get(row, "_atom_site.auth_seq_id", "_atom_site.label_seq_id", default="0")
        try:
            resid = int(resid_s)
        except ValueError:
            resid = 0
        icode = _get(row, "_atom_site.pdbx_PDB_ins_code", default="")
        x = float(_get(row, "_atom_site.Cartn_x", default="0.0"))
        y = float(_get(row, "_atom_site.Cartn_y", default="0.0"))
        z = float(_get(row, "_atom_site.Cartn_z", default="0.0"))
        occ_s = _get(row, "_atom_site.occupancy", default="1.0")
        b_s = _get(row, "_atom_site.B_iso_or_equiv", default="0.0")
        raw_elem = _get(row, "_atom_site.type_symbol", default="")
        charge_s = _get(row, "_atom_site.pdbx_formal_charge", default="0")

        if chain_id not in chains_map:
            chains_order.append(chain_id)
            chains_map[chain_id] = Chain(chain_id=chain_id)
            residue_maps[chain_id] = {}

        # Alternates with different residue names share one key. Do not mix their atoms.
        res_key = ((chain_id, resid, icode), resname)
        residue = residue_maps[chain_id].get(res_key)
        if residue is None:
            residue = Residue(
                name=resname,
                resid=resid,
                insertion_code=icode,
                chain_id=chain_id,
                is_hetatm=is_hetatm,
            )
            residue_maps[chain_id][res_key] = residue
            chains_map[chain_id].residues.append(residue)

        residue.atoms.append(
            AtomRecord(
                name=atom_name,
                element=normalize_element(raw_elem, atom_name, resname),
                position=np.array([x, y, z], dtype=np.float64),
                serial=serial,
                altloc=altloc,
                occupancy=float(occ_s) if occ_s else 1.0,
                b_factor=float(b_s) if b_s else 0.0,
                is_hetatm=is_hetatm,
                formal_charge=_parse_formal_charge(charge_s),
            )
        )

    return Structure(
        chains=[chains_map[cid] for cid in chains_order],
        box_lengths=box_lengths,
        box_matrix=box_matrix,
        cross_links=cross_links,
        source_path=str(path),
        metadata={"format": "mmcif", "parser": "native_python"},
    )


def _load_structure_gemmi(path: Path, *, model_index: int = 0) -> Structure:
    """Optional fast-path parser using gemmi when installed."""

    import gemmi

    st = gemmi.read_structure(str(path))
    if model_index < 0 or model_index >= len(st):
        msg = f"model_index={model_index} out of range for structure {path}"
        raise IndexError(msg)
    model = st[model_index]

    box_lengths: np.ndarray | None = None
    box_matrix: np.ndarray | None = None
    if st.cell.is_crystal() and st.cell.a > 1.0 and st.cell.b > 1.0 and st.cell.c > 1.0:
        box_lengths, box_matrix = _cell_matrix_from_parameters(
            float(st.cell.a),
            float(st.cell.b),
            float(st.cell.c),
            float(st.cell.alpha),
            float(st.cell.beta),
            float(st.cell.gamma),
        )

    cross_links: list[CrossLink] = []
    for conn in st.connections:
        p1 = conn.partner1
        p2 = conn.partner2
        kind = "disulfide" if conn.type == gemmi.ConnectionType.Disulf else "link"
        ic1 = "" if p1.res_id.seqid.icode in {" ", "\x00"} else p1.res_id.seqid.icode
        ic2 = "" if p2.res_id.seqid.icode in {" ", "\x00"} else p2.res_id.seqid.icode
        cross_links.append(
            CrossLink(
                atom1=(p1.chain_name or "A", int(p1.res_id.seqid.num), ic1, p1.atom_name.strip()),
                atom2=(p2.chain_name or "A", int(p2.res_id.seqid.num), ic2, p2.atom_name.strip()),
                kind=kind,
            )
        )

    chains: list[Chain] = []
    for g_chain in model:
        cid = g_chain.name.strip() or "A"
        residues: list[Residue] = []
        for g_res in g_chain:
            icode = "" if g_res.seqid.icode in {" ", "\x00"} else g_res.seqid.icode
            is_het = g_res.het_flag == "H"
            atoms: list[AtomRecord] = []
            for g_atom in g_res:
                alt = "" if g_atom.altloc in {" ", "\x00"} else g_atom.altloc
                atoms.append(
                    AtomRecord(
                        name=g_atom.name.strip(),
                        element=normalize_element(g_atom.element.name, g_atom.name, g_res.name),
                        position=np.array(
                            [g_atom.pos.x, g_atom.pos.y, g_atom.pos.z],
                            dtype=np.float64,
                        ),
                        serial=int(g_atom.serial),
                        altloc=alt,
                        occupancy=float(g_atom.occ),
                        b_factor=float(g_atom.b_iso),
                        is_hetatm=is_het,
                        formal_charge=int(g_atom.charge),
                    )
                )
            residues.append(
                Residue(
                    name=g_res.name.strip(),
                    resid=int(g_res.seqid.num),
                    insertion_code=icode,
                    chain_id=cid,
                    atoms=atoms,
                    is_hetatm=is_het,
                )
            )
        chains.append(Chain(chain_id=cid, residues=residues))

    return Structure(
        chains=chains,
        box_lengths=box_lengths,
        box_matrix=box_matrix,
        cross_links=cross_links,
        source_path=str(path),
        metadata={"format": path.suffix.lower().lstrip("."), "parser": "gemmi"},
    )


def _separate_solvent(residue: Residue) -> list[Residue]:
    """Split a record that repeats an atom name into its water molecules or ions.

    Files can give many waters one number, for example ``****`` or a missing
    mmCIF number. A new molecule starts where a name repeats at one alternate
    location with another position. The atom order does not change.
    """

    if not (is_water_residue(residue.name) or is_ion_residue(residue.name)):
        return [residue]
    molecules: list[list[AtomRecord]] = []
    seen: dict[tuple[str, str], np.ndarray] = {}
    for atom in residue.atoms:
        first = seen.get((atom.name, atom.altloc))
        if not molecules or (first is not None and not np.array_equal(first, atom.position)):
            molecules.append([])
            seen = {}
        molecules[-1].append(atom)
        seen.setdefault((atom.name, atom.altloc), atom.position)
    if len(molecules) < 2:
        return [residue]
    return [replace(residue, atoms=atoms) for atoms in molecules]


def _normalize_identity(structure: Structure) -> Structure:
    """Give one ILE methyl name and one record per solvent molecule, in place."""

    for chain in structure.chains:
        chain.residues = [part for res in chain.residues for part in _separate_solvent(res)]
        for residue in chain.residues:
            if canonical_amino_acid(residue.name) == "ILE":
                for atom in residue.atoms:
                    atom.name = _ILE_PDB_NAMES.get(atom.name, atom.name)
    return structure


def load_structure(
    path: str | Path,
    *,
    model_index: int = 0,
    use_gemmi: bool | None = None,
) -> Structure:
    """Load a PDB or mmCIF structure using pure Python or an optional gemmi fast path.

    The CHARMM name ``CD`` of the isoleucine methyl carbon becomes the PDB name
    ``CD1``, together with its hydrogens. Waters and ions that share one residue
    number become separate residues with that number. Other names and numbers
    stay as written.

    Args:
        path: Path to a ``.pdb``, ``.ent``, ``.cif``, or ``.mmcif`` file.
        model_index: Zero-based model index for multi-model structures.
        use_gemmi: ``True`` requires gemmi, ``False`` forces the pure-Python
            parser, and ``None`` uses gemmi when available.

    Returns:
        Parsed ``Structure`` instance.
    """

    file_path = Path(path)
    if not file_path.exists():
        msg = f"structure file not found: {file_path}"
        raise FileNotFoundError(msg)
    if model_index < 0:
        msg = f"model_index must be non-negative, got {model_index}"
        raise ValueError(msg)

    gemmi_available = importlib.util.find_spec("gemmi") is not None
    if use_gemmi is True:
        if not gemmi_available:
            msg = "gemmi is required when use_gemmi=True"
            raise MissingPrepDependencyError(msg)
        return _normalize_identity(_load_structure_gemmi(file_path, model_index=model_index))
    if use_gemmi is None and gemmi_available:
        try:
            return _normalize_identity(
                _load_structure_gemmi(file_path, model_index=model_index)
            )
        except Exception:
            pass

    suffix = file_path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        return _normalize_identity(_parse_mmcif(file_path, model_index=model_index))
    return _normalize_identity(_parse_pdb(file_path, model_index=model_index))


def _select_alternate_residues(chain: Chain) -> tuple[int, dict[ResidueKey, Residue]]:
    """Keep one residue at each site that lists alternates with different names.

    Such a site is a run of residues with one key in which every atom carries an
    alternate location and no location belongs to two names. Other residues that
    share a key, such as waters after the numbers wrap, stay separate. The name
    of the alternate with the highest mean occupancy is kept.

    Returns:
        Number of removed atoms and the kept residue at each reduced site.
    """

    kept: list[Residue] = []
    reduced: dict[ResidueKey, Residue] = {}
    removed = 0
    for key, run in groupby(chain.residues, key=lambda residue: residue.key):
        candidates = list(run)
        occupancies: dict[tuple[str, str], list[float]] = {}
        for residue in candidates:
            for atom in residue.atoms:
                occupancies.setdefault((atom.altloc, residue.name), []).append(atom.occupancy)
        altlocs = {altloc for altloc, _ in occupancies}
        names = {name for _, name in occupancies}
        if len(names) < 2 or "" in altlocs or len(altlocs) != len(occupancies):
            kept.extend(candidates)
            continue

        def _rank(item: tuple[tuple[str, str], list[float]]) -> tuple[float, bool, str]:
            (altloc, _), values = item
            return (-float(np.mean(values)), altloc != "A", altloc)

        (_, name), _ = min(occupancies.items(), key=_rank)
        # Interleaved records split one alternate into several pieces.
        pieces = [residue for residue in candidates if residue.name == name]
        selected = pieces[0]
        selected.atoms = [atom for piece in pieces for atom in piece.atoms]
        removed += sum(map(len, occupancies.values())) - len(selected.atoms)
        reduced[key] = selected
        kept.append(selected)
    chain.residues = kept
    return removed, reduced


def _identity_conflict(residue: Residue) -> str | None:
    """Say why the atoms of one record do not describe one molecule."""

    seen: dict[tuple[str, str], np.ndarray] = {}
    for atom in residue.atoms:
        first = seen.setdefault((atom.name, atom.altloc), atom.position)
        if first is not atom.position and not np.array_equal(first, atom.position):
            return (
                f"gives two positions for atom {atom.name} at one alternate location. "
                "Check for one atom under two names"
            )
    if is_water_residue(residue.name):
        locations = {(a.name, a.altloc) for a in residue.atoms if a.element == "O"}
        altlocs = sorted(altloc for _, altloc in locations)
        if not altlocs or len(set(altlocs)) < len(altlocs) or (altlocs[0] == "" and altlocs[1:]):
            return "is a water without exactly one oxygen at each alternate location"
    return None


def _shared_number_conflict(molecules: Sequence[Residue]) -> str | None:
    """Say why solvent molecules with one residue number cannot be told apart."""

    if len({frozenset(atom.altloc for atom in mol.atoms) for mol in molecules}) > 1:
        return "shares its number with solvent that has other alternate locations"
    for molecule in molecules:
        oxygens = [atom.position for atom in molecule.atoms if atom.element == "O"]
        for atom in molecule.atoms:
            if atom.element == "H" and not any(
                np.linalg.norm(atom.position - oxygen) <= _WATER_OH_CUTOFF for oxygen in oxygens
            ):
                return f"shares its number, and its atom {atom.name} belongs to another water"
    return None


def _identity_conflicts(chain: Chain) -> dict[int, str]:
    """Return an error message for each ambiguous residue, by ``id`` of the residue."""

    conflicts: dict[int, str] = {}
    for key, run in groupby(chain.residues, key=lambda residue: residue.key):
        residues = list(run)
        solvent = [r for r in residues if is_water_residue(r.name) or is_ion_residue(r.name)]
        shared = _shared_number_conflict(solvent) if len(solvent) > 1 else None
        reasons = {id(molecule): shared for molecule in solvent}
        for residue in residues:
            reason = _identity_conflict(residue) or reasons.get(id(residue))
            if reason is not None:
                conflicts[id(residue)] = f"residue {residue.name} {key} {reason}"
    return conflicts


def _resolve_altlocs(residue: Residue) -> int:
    """Resolve alternate conformations in place and return removed atom count."""

    grouped: dict[str, list[AtomRecord]] = {}
    name_order: list[str] = []
    for atom in residue.atoms:
        if atom.name not in grouped:
            name_order.append(atom.name)
            grouped[atom.name] = []
        grouped[atom.name].append(atom)

    # Determine preferred altloc for the residue from atoms that have multiple altlocs.
    altloc_scores: dict[str, list[float]] = {}
    for candidates in grouped.values():
        if len(candidates) > 1:
            for cand in candidates:
                altloc_scores.setdefault(cand.altloc, []).append(cand.occupancy)

    preferred_altloc: str | None = None
    if altloc_scores:
        def _alt_rank(item: tuple[str, list[float]]) -> tuple[float, int, str]:
            alt, occs = item
            mean_occ = float(np.mean(occs))
            is_primary = 0 if alt in {"", "A"} else 1
            return (-mean_occ, is_primary, alt)

        preferred_altloc = min(altloc_scores.items(), key=_alt_rank)[0]

    kept: list[AtomRecord] = []
    removed = 0
    for name in name_order:
        candidates = grouped[name]
        if len(candidates) == 1:
            atom = candidates[0]
            atom.altloc = ""
            kept.append(atom)
            continue

        chosen: AtomRecord | None = None
        if preferred_altloc is not None:
            for cand in candidates:
                if cand.altloc == preferred_altloc:
                    chosen = cand
                    break
        if chosen is None:
            chosen = min(
                candidates,
                key=lambda a: (-a.occupancy, 0 if a.altloc in {"", "A"} else 1, a.altloc),
            )
        chosen.altloc = ""
        kept.append(chosen)
        removed += len(candidates) - 1

    residue.atoms = kept
    return removed


def _observed_branch_turn_deg(
    canon: str, frame: tuple[str, str, str], present: Mapping[str, AtomRecord]
) -> float:
    """Return how far a branch that is already present is turned from its table angle."""

    for sibling, _, p1, p2, p3, _, _, table_deg in HEAVY_INTERNAL_COORDS[canon]:
        if (p1, p2, p3) == frame and sibling in present:
            points = (present[name].position for name in (*frame, sibling))
            return dihedral_iupac_deg(*points) - table_deg
    return 0.0


def _carboxylate_partner(
    ca_pos: np.ndarray, c_pos: np.ndarray, oxygen: np.ndarray
) -> np.ndarray | None:
    """Mirror one carboxylate oxygen about the CA-C axis, or return None for a flat angle."""

    v_ca_c = c_pos - ca_pos
    ca_c_norm = float(np.linalg.norm(v_ca_c))
    if ca_c_norm <= 1e-8:
        return None
    axis = v_ca_c / ca_c_norm
    v_c_o = oxygen - c_pos
    reflected = 2.0 * float(np.dot(v_c_o, axis)) * axis - v_c_o
    ref_norm = float(np.linalg.norm(reflected))
    return None if ref_norm <= 1e-8 else c_pos + reflected / ref_norm * 1.25


def _rebuild_missing_heavy_atoms(
    residue: Residue,
    *,
    is_c_terminus: bool,
    rebuild: bool,
    acyl_partner: np.ndarray | None = None,
) -> tuple[list[str], list[str], bool, bool]:
    """Audit and optionally rebuild missing heavy atoms and C-terminal OXT.

    ``acyl_partner`` is the position of the atom bonded to the carbonyl carbon in
    the next residue. It fixes the plane of a missing oxygen.
    """

    canon = canonical_amino_acid(residue.name)
    if canon is None or canon not in CANONICAL_HEAVY_ATOMS:
        return [], [], False, False

    present = {atom.name: atom for atom in residue.atoms}
    has_charmm_cterm_oxygens = "OT1" in present or "OT2" in present
    expected = CANONICAL_HEAVY_ATOMS[canon]
    missing = [
        name
        for name in expected
        if name not in present and not (name == "O" and has_charmm_cterm_oxygens)
    ]
    rebuilt: list[str] = []

    if rebuild and missing:
        # Rebuild backbone O if N, CA, C exist.
        if "O" in missing and {"N", "CA", "C"}.issubset(present):
            ca_pos, c_pos = present["CA"].position, present["C"].position
            o_pos = None
            if acyl_partner is None and "OXT" in present:
                o_pos = _carboxylate_partner(ca_pos, c_pos, present["OXT"].position)
            if o_pos is None:
                # The oxygen lies opposite the bonded partner. A free end has no such
                # plane, and any rotation about CA-C is allowed.
                reference = present["N"].position if acyl_partner is None else acyl_partner
                o_pos = nerf_place(reference, ca_pos, c_pos, 1.231, 120.8, 180.0)
            o_atom = AtomRecord(name="O", element="O", position=o_pos)
            residue.atoms.append(o_atom)
            present["O"] = o_atom
            rebuilt.append("O")

        # Rebuild missing sidechain heavy atoms in topological order. A branch keeps its
        # table angle relative to an observed one on the same center, in any rotamer.
        for name, elem, p1, p2, p3, length, angle_deg, dihed_deg in HEAVY_INTERNAL_COORDS.get(
            canon, ()
        ):
            if name in present:
                continue
            if p1 in present and p2 in present and p3 in present:
                pos = nerf_place(
                    present[p1].position,
                    present[p2].position,
                    present[p3].position,
                    length,
                    angle_deg,
                    dihed_deg + _observed_branch_turn_deg(canon, (p1, p2, p3), present),
                )
                atom = AtomRecord(name=name, element=elem, position=pos)
                residue.atoms.append(atom)
                present[name] = atom
                rebuilt.append(name)

    missing_oxt = False
    rebuilt_oxt = False
    if is_c_terminus and "OXT" not in present and "OT2" not in present:
        missing_oxt = True
        ref_o_atom = present.get("O") or present.get("OT1")
        if rebuild and "CA" in present and "C" in present and ref_o_atom is not None:
            oxt_pos = _carboxylate_partner(
                present["CA"].position, present["C"].position, ref_o_atom.position
            )
            if oxt_pos is not None:
                residue.atoms.append(AtomRecord(name="OXT", element="O", position=oxt_pos))
                rebuilt_oxt = True

    return missing, rebuilt, missing_oxt, rebuilt_oxt


def _build_ace_cap(target_res: Residue, chain_id: str, cap_resid: int) -> Residue:
    """Build an N-terminal ACE cap bonded to target_res N in trans geometry."""

    amap = target_res.atom_map()
    n_pos = amap["N"].position
    ca_pos = amap["CA"].position
    c_pos = amap["C"].position if "C" in amap else ca_pos + np.array([1.5, 0.0, 0.0])

    c_ace = nerf_place(c_pos, ca_pos, n_pos, 1.335, 121.7, -135.0)
    o_ace = nerf_place(ca_pos, n_pos, c_ace, 1.229, 122.9, 0.0)
    ch3_ace = nerf_place(ca_pos, n_pos, c_ace, 1.522, 116.6, 180.0)
    return Residue(
        name="ACE",
        resid=cap_resid,
        insertion_code="",
        chain_id=chain_id,
        atoms=[
            AtomRecord(name="CH3", element="C", position=ch3_ace),
            AtomRecord(name="C", element="C", position=c_ace),
            AtomRecord(name="O", element="O", position=o_ace),
        ],
        is_hetatm=False,
    )


def _build_nme_cap(target_res: Residue, chain_id: str, cap_resid: int) -> Residue:
    """Build a C-terminal NME cap bonded to target_res C in trans geometry."""

    amap = target_res.atom_map()
    ca_pos = amap["CA"].position
    c_pos = amap["C"].position
    o_pos = amap["O"].position if "O" in amap else c_pos + np.array([0.0, 1.23, 0.0])

    n_nme = nerf_place(o_pos, ca_pos, c_pos, 1.335, 116.6, 180.0)
    ch3_nme = nerf_place(ca_pos, c_pos, n_nme, 1.449, 121.9, 180.0)
    return Residue(
        name="NME",
        resid=cap_resid,
        insertion_code="",
        chain_id=chain_id,
        atoms=[
            AtomRecord(name="N", element="N", position=n_nme),
            AtomRecord(name="CH3", element="C", position=ch3_nme),
        ],
        is_hetatm=False,
    )


def clean_structure(
    structure: Structure,
    *,
    chains: Sequence[str] | None = None,
    keep_water: WaterRetentionMode = "none",
    buried_water_cutoff: float = 4.0,
    keep_heterogens: Collection[str] | None = None,
    strip_heterogens: Collection[str] | None = None,
    cap_termini: bool = False,
    rebuild_missing_atoms: bool = True,
    detect_disulfides: bool = True,
    disulfide_cutoff: float = 2.5,
    peptide_bond_cutoff: float = 2.0,
) -> CleanStructureResult:
    """Clean, audit, and repair a biomolecular structure without OpenMM.

    One conformation stays at each site with alternate locations, chosen by the
    highest mean occupancy. This includes sites whose alternates have different
    residue names. ``removed_altlocs`` counts the removed atoms.

    Args:
        structure: Input parsed ``Structure``.
        chains: Optional chain IDs to retain. ``None`` keeps all chains.
        keep_water: Water retention policy: ``"none"``, ``"all"``, or ``"buried"``.
        buried_water_cutoff: Maximum O-to-protein heavy-atom distance in Angstrom
            when ``keep_water="buried"``.
        keep_heterogens: Optional whitelist of non-water heterogen residue names
            to retain. Covalently linked modified residues stay retained unless
            listed in ``strip_heterogens``.
        strip_heterogens: Optional blacklist of heterogen residue names to remove.
        cap_termini: If ``True``, add ``ACE`` and ``NME`` caps at open polymer
            termini and chain breaks.
        rebuild_missing_atoms: If ``True``, rebuild missing heavy sidechain atoms
            and missing C-terminal ``OXT`` deterministically.
        detect_disulfides: If ``True``, detect ``SG-SG`` disulfides within
            ``disulfide_cutoff`` and rename bonded ``CYS`` residues to ``CYX``.
        disulfide_cutoff: Maximum ``SG-SG`` distance in Angstrom for disulfides.
        peptide_bond_cutoff: Maximum ``C-N`` distance in Angstrom for an unbroken
            peptide bond.

    Returns:
        ``CleanStructureResult`` with the cleaned structure and diagnostic tables.

    Raises:
        ValueError: If ``keep_water`` is unknown, if a retained residue gives two
            positions for one atom, or if retained waters or ions that share one
            number cannot be told apart.
    """

    if keep_water not in {"none", "all", "buried"}:
        msg = f"unsupported keep_water policy {keep_water!r}, expected 'none', 'all', or 'buried'"
        raise ValueError(msg)

    work = _normalize_identity(structure.copy())
    selected_chains = set(chains) if chains is not None else None
    if selected_chains is not None:
        work.chains = [c for c in work.chains if c.chain_id in selected_chains]

    # Step 1: Select one residue name at each site, then resolve its conformations.
    removed_altlocs = 0
    reduced_sites: dict[ResidueKey, Residue] = {}
    conflicts: dict[int, str] = {}
    for chain in work.chains:
        removed, reduced = _select_alternate_residues(chain)
        removed_altlocs += removed
        reduced_sites.update(reduced)
        conflicts.update(_identity_conflicts(chain))
        for residue in chain.residues:
            removed_altlocs += _resolve_altlocs(residue)
    # A link to an atom of a removed alternate must not reach the kept residue.
    work.cross_links = [
        link
        for link in work.cross_links
        if all(
            atom[:3] not in reduced_sites or reduced_sites[atom[:3]].get_atom(atom[3]) is not None
            for atom in (link.atom1, link.atom2)
        )
    ]

    # Step 2: Detect explicit LINK records and covalent inter-residue links to
    # modified residues (such as chromophores like CR2).
    retained_res_keys: dict[ResidueKey, Residue] = {
        res.key: res for chain in work.chains for res in chain.residues
    }
    covalent_links: list[CrossLink] = []
    seen_link_pairs: set[tuple[AtomKey, AtomKey]] = set()

    def _record_link(a1: AtomKey, a2: AtomKey, kind: str, dist: float | None = None) -> None:
        canon_pair = (a1, a2) if a1 <= a2 else (a2, a1)
        if canon_pair not in seen_link_pairs:
            seen_link_pairs.add(canon_pair)
            covalent_links.append(CrossLink(atom1=a1, atom2=a2, kind=kind, distance=dist))

    for link in work.cross_links:
        rk1 = link.atom1[:3]
        rk2 = link.atom2[:3]
        if rk1 in retained_res_keys and rk2 in retained_res_keys and rk1 != rk2:
            _record_link(link.atom1, link.atom2, link.kind, link.distance)

    # Identify covalently linked non-standard residues by inter-residue distance.
    protein_heavy_xyz: list[np.ndarray] = []
    protein_heavy_keys: list[AtomKey] = []
    het_heavy_xyz: list[np.ndarray] = []
    het_heavy_keys: list[AtomKey] = []
    for chain in work.chains:
        for res in chain.residues:
            if is_water_residue(res.name) or is_ion_residue(res.name):
                continue
            if is_protein_residue(res.name):
                for atom in res.atoms:
                    if atom.element != "H":
                        protein_heavy_xyz.append(atom.position)
                        protein_heavy_keys.append(
                            (chain.chain_id, res.resid, res.insertion_code, atom.name)
                        )
            else:
                for atom in res.atoms:
                    if atom.element != "H":
                        het_heavy_xyz.append(atom.position)
                        het_heavy_keys.append(
                            (chain.chain_id, res.resid, res.insertion_code, atom.name)
                        )

    if protein_heavy_xyz and het_heavy_xyz:
        prot_tree = cKDTree(np.asarray(protein_heavy_xyz, dtype=np.float64))
        het_arr = np.asarray(het_heavy_xyz, dtype=np.float64)
        hits = prot_tree.query_ball_point(het_arr, r=1.85)
        for h_i, p_indices in enumerate(hits):
            for p_i in p_indices:
                dist = float(np.linalg.norm(het_arr[h_i] - protein_heavy_xyz[p_i]))
                if 0.8 <= dist <= 1.85:
                    _record_link(protein_heavy_keys[p_i], het_heavy_keys[h_i], "covalent", dist)

    covalently_linked_res_keys: set[ResidueKey] = set()
    for link in covalent_links:
        covalently_linked_res_keys.add(link.atom1[:3])
        covalently_linked_res_keys.add(link.atom2[:3])

    # Step 3: Filter waters and heterogens.
    keep_het_set = (
        {name.strip().upper() for name in keep_heterogens}
        if keep_heterogens is not None
        else None
    )
    strip_het_set = (
        {name.strip().upper() for name in strip_heterogens}
        if strip_heterogens is not None
        else set()
    )

    prot_tree_water = (
        cKDTree(np.asarray(protein_heavy_xyz, dtype=np.float64))
        if protein_heavy_xyz
        else None
    )
    kept_waters = 0
    removed_waters = 0
    removed_heterogens: list[str] = []

    for chain in work.chains:
        new_residues: list[Residue] = []
        for res in chain.residues:
            res_upper = res.name.strip().upper()
            if is_water_residue(res_upper):
                if keep_water == "none":
                    removed_waters += 1
                    continue
                if keep_water == "all":
                    kept_waters += 1
                    new_residues.append(res)
                    continue
                # keep_water == "buried"
                oxy = res.get_atom("O") or next((a for a in res.atoms if a.element == "O"), None)
                if oxy is not None and prot_tree_water is not None:
                    min_dist, _ = prot_tree_water.query(oxy.position)
                    if float(min_dist) <= buried_water_cutoff:
                        kept_waters += 1
                        new_residues.append(res)
                        continue
                removed_waters += 1
                continue

            if is_protein_residue(res_upper):
                new_residues.append(res)
                continue

            # Heterogen or modified residue.
            if res_upper in strip_het_set:
                removed_heterogens.append(res.name)
                continue
            is_linked_mod = res.key in covalently_linked_res_keys
            if keep_het_set is not None and res_upper not in keep_het_set and not is_linked_mod:
                removed_heterogens.append(res.name)
                continue
            new_residues.append(res)
        chain.residues = new_residues
    work.chains = [c for c in work.chains if c.residues]
    # Report an ambiguous residue only when it stays in the model.
    for res in work.residues():
        if id(res) in conflicts:
            raise ValueError(conflicts[id(res)])

    # Step 4: Detect disulfides and mark bonded cysteines as CYX.
    disulfides: list[tuple[ResidueKey, ResidueKey]] = []
    if detect_disulfides:
        cys_sg: list[tuple[Residue, np.ndarray]] = []
        res_by_key: dict[ResidueKey, Residue] = {}
        for chain in work.chains:
            for res in chain.residues:
                if not is_water_residue(res.name):
                    res_by_key.setdefault(res.key, res)
        for chain in work.chains:
            for res in chain.residues:
                res_by_key.setdefault(res.key, res)
        for chain in work.chains:
            for res in chain.residues:
                if canonical_amino_acid(res.name) == "CYS":
                    sg = res.get_atom("SG")
                    if sg is not None:
                        cys_sg.append((res, sg.position))

        paired_keys: set[tuple[ResidueKey, ResidueKey]] = set()
        # Honor explicit SSBOND links first.
        for link in list(covalent_links):
            if link.kind == "disulfide":
                rk1, rk2 = link.atom1[:3], link.atom2[:3]
                if rk1 in res_by_key and rk2 in res_by_key and rk1 != rk2:
                    pair = (rk1, rk2) if rk1 < rk2 else (rk2, rk1)
                    if pair not in paired_keys:
                        paired_keys.add(pair)
                        res_by_key[rk1].name = "CYX"
                        res_by_key[rk2].name = "CYX"
                        disulfides.append(pair)

        if len(cys_sg) >= 2:
            sg_coords = np.asarray([pos for _, pos in cys_sg], dtype=np.float64)
            sg_tree = cKDTree(sg_coords)
            for i, j in sorted(sg_tree.query_pairs(r=disulfide_cutoff)):
                res_i, pos_i = cys_sg[i]
                res_j, pos_j = cys_sg[j]
                if res_i.key == res_j.key:
                    continue
                pair = (res_i.key, res_j.key) if res_i.key < res_j.key else (res_j.key, res_i.key)
                if pair not in paired_keys:
                    paired_keys.add(pair)
                    res_i.name = "CYX"
                    res_j.name = "CYX"
                    disulfides.append(pair)
                    dist = float(np.linalg.norm(pos_i - pos_j))
                    _record_link(
                        (*res_i.key, "SG"),
                        (*res_j.key, "SG"),
                        "disulfide",
                        dist,
                    )

    # Filter cross-links to retained residues.
    final_keys = {res.key for chain in work.chains for res in chain.residues}
    covalent_links = [
        link
        for link in covalent_links
        if link.atom1[:3] in final_keys and link.atom2[:3] in final_keys
    ]
    work.cross_links = list(covalent_links)

    # Helper set of backbone-linked residue pairs (excluding sidechain disulfides).
    linked_res_pairs: set[tuple[ResidueKey, ResidueKey]] = set()
    for link in covalent_links:
        if link.kind == "disulfide":
            continue
        rk1, rk2 = link.atom1[:3], link.atom2[:3]
        linked_res_pairs.add((rk1, rk2))
        linked_res_pairs.add((rk2, rk1))

    # Atoms linked to a carbonyl carbon by a record or by the search above.
    solute_residues: dict[ResidueKey, Residue] = {}
    for res in work.residues():
        if not is_water_residue(res.name):
            solute_residues.setdefault(res.key, res)
    linked_acyl_atoms: dict[ResidueKey, AtomRecord] = {}
    for link in covalent_links:
        for carbon, partner in ((link.atom1, link.atom2), (link.atom2, link.atom1)):
            partner_residue = solute_residues.get(partner[:3])
            atom = None if partner_residue is None else partner_residue.get_atom(partner[3])
            if carbon[3] == "C" and atom is not None:
                linked_acyl_atoms[carbon[:3]] = atom

    # Step 5: Detect polymer segments, chain breaks (missing loops), audit/rebuild
    # missing heavy atoms, and optionally cap termini.
    missing_by_res: dict[ResidueKey, list[str]] = {}
    rebuilt_by_res: dict[ResidueKey, list[str]] = {}
    missing_oxt: list[ResidueKey] = []
    rebuilt_oxt: list[ResidueKey] = []
    missing_loops: list[MissingLoop] = []
    capped_termini: list[ResidueKey] = []

    for chain in work.chains:
        polymer_indices = [
            i
            for i, res in enumerate(chain.residues)
            if not is_water_residue(res.name)
            and not is_ion_residue(res.name)
            and (is_protein_residue(res.name) or res.key in covalently_linked_res_keys)
        ]
        if not polymer_indices:
            continue

        # Identify chain breaks between consecutive polymer residues.
        break_after_idx: set[int] = set()
        for pos in range(len(polymer_indices) - 1):
            idx_a = polymer_indices[pos]
            idx_b = polymer_indices[pos + 1]
            res_a = chain.residues[idx_a]
            res_b = chain.residues[idx_b]
            if (res_a.key, res_b.key) in linked_res_pairs:
                continue
            atom_c = res_a.get_atom("C")
            atom_n = res_b.get_atom("N")
            if atom_c is not None and atom_n is not None:
                cn_dist = float(np.linalg.norm(atom_c.position - atom_n.position))
                if cn_dist <= peptide_bond_cutoff:
                    continue
            else:
                cn_dist = float("inf")
            break_after_idx.add(idx_a)
            gap_est = max(0, int(res_b.resid) - int(res_a.resid) - 1)
            missing_loops.append(
                MissingLoop(
                    chain_id=chain.chain_id,
                    before_resid=res_a.resid,
                    after_resid=res_b.resid,
                    before_resname=res_a.name,
                    after_resname=res_b.name,
                    c_n_distance=cn_dist,
                    missing_residue_count_estimate=gap_est,
                )
            )

        # Build contiguous polymer segments for termini audit and capping.
        segments: list[list[int]] = []
        current_seg: list[int] = []
        for idx in polymer_indices:
            current_seg.append(idx)
            if idx in break_after_idx:
                segments.append(current_seg)
                current_seg = []
        if current_seg:
            segments.append(current_seg)

        c_term_indices: set[int] = set()
        n_term_indices: set[int] = set()
        for seg in segments:
            first_res = chain.residues[seg[0]]
            last_res = chain.residues[seg[-1]]
            if first_res.name.upper() not in CAP_RESIDUES:
                n_term_indices.add(seg[0])
            if last_res.name.upper() not in CAP_RESIDUES:
                c_term_indices.add(seg[-1])

        # Audit and rebuild missing heavy atoms (and OXT when not capping C-terminus).
        for pos, idx in enumerate(polymer_indices):
            res = chain.residues[idx]
            needs_oxt = (idx in c_term_indices) and not cap_termini
            # The next residue counts only when it is within bonding distance.
            carbonyl = res.get_atom("C")
            neighbors = [linked_acyl_atoms.get(res.key)]
            if pos + 1 < len(polymer_indices):
                neighbors.append(chain.residues[polymer_indices[pos + 1]].get_atom("N"))
            acyl_partner = next(
                (
                    atom.position
                    for atom in neighbors
                    if atom is not None
                    and carbonyl is not None
                    and np.linalg.norm(atom.position - carbonyl.position) <= peptide_bond_cutoff
                ),
                None,
            )
            miss, reb, m_oxt, r_oxt = _rebuild_missing_heavy_atoms(
                res,
                is_c_terminus=needs_oxt,
                rebuild=rebuild_missing_atoms,
                acyl_partner=acyl_partner,
            )
            if miss:
                missing_by_res[res.key] = miss
            if reb:
                rebuilt_by_res[res.key] = reb
            if m_oxt:
                missing_oxt.append(res.key)
            if r_oxt:
                rebuilt_oxt.append(res.key)

        # Optional ACE / NME terminal capping around open termini and chain breaks.
        if cap_termini:
            rebuilt_residues: list[Residue] = []
            used_resids = {r.resid for r in chain.residues}
            for idx, res in enumerate(chain.residues):
                if (
                    idx in n_term_indices
                    and res.get_atom("N") is not None
                    and res.get_atom("CA") is not None
                ):
                    cap_id = res.resid - 1
                    while cap_id in used_resids:
                        cap_id -= 1
                    used_resids.add(cap_id)
                    ace = _build_ace_cap(res, chain.chain_id, cap_id)
                    rebuilt_residues.append(ace)
                    capped_termini.append(ace.key)

                if idx in c_term_indices:
                    res.atoms = [a for a in res.atoms if a.name not in {"OXT", "OT2"}]
                    if res.get_atom("O") is None:
                        ot1 = res.get_atom("OT1")
                        if ot1 is not None:
                            ot1.name = "O"
                rebuilt_residues.append(res)

                if (
                    idx in c_term_indices
                    and res.get_atom("C") is not None
                    and res.get_atom("CA") is not None
                ):
                    cap_id = res.resid + 1
                    while cap_id in used_resids:
                        cap_id += 1
                    used_resids.add(cap_id)
                    nme = _build_nme_cap(res, chain.chain_id, cap_id)
                    rebuilt_residues.append(nme)
                    capped_termini.append(nme.key)
            chain.residues = rebuilt_residues

    work.renumber_serials()
    work.bonds = []
    work.infer_bonds(peptide_bond_cutoff=peptide_bond_cutoff)

    report = MissingAtomsReport(
        missing_by_residue=missing_by_res,
        rebuilt_by_residue=rebuilt_by_res,
        missing_oxt=missing_oxt,
        rebuilt_oxt=rebuilt_oxt,
    )
    return CleanStructureResult(
        structure=work,
        missing_atoms=report,
        missing_loops=missing_loops,
        disulfides=disulfides,
        covalent_links=covalent_links,
        removed_altlocs=removed_altlocs,
        kept_waters=kept_waters,
        removed_waters=removed_waters,
        removed_heterogens=removed_heterogens,
        capped_termini=capped_termini,
    )


def extract_residue_keys(residues: Iterable[Residue]) -> list[ResidueKey]:
    """Return ordered ResidueKey identifiers for an iterable of residues."""

    return [res.key for res in residues]
