"""Small-molecule and general-structure importers for zero-FF MLIP and QC workflows."""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mlx_atomistic.core import Atoms
from mlx_atomistic.prep.builder._chemistry import (
    atomic_mass_from_symbol,
    atomic_number_from_symbol,
    normalize_element,
)
from mlx_atomistic.prep.builder._structure import load_structure
from mlx_atomistic.prep.prepare import MissingPrepDependencyError

if TYPE_CHECKING:
    from mlx_atomistic.qc.molecule import MolecularSystem

# V2000 atom-block charge code mapping (MDL CTfile specification).
_SDF_V2000_CHARGE_CODE: dict[int, int] = {
    0: 0,
    1: 3,
    2: 2,
    3: 1,
    4: 0,
    5: -1,
    6: -2,
    7: -3,
}

_MOL2_BOND_ORDER: dict[str, float] = {
    "1": 1.0,
    "2": 2.0,
    "3": 3.0,
    "ar": 1.5,
    "am": 1.5,
    "du": 1.0,
    "un": 1.0,
}


@dataclass(frozen=True)
class MoleculeInput:
    """Lightweight molecular geometry container for MLIP, QC, and MD workflows."""

    symbols: tuple[str, ...]
    atomic_numbers: np.ndarray
    positions: np.ndarray
    masses: np.ndarray
    bonds: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int32))
    bond_orders: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float32))
    total_charge: int = 0
    spin: int = 0
    atom_names: tuple[str, ...] = ()
    name: str = ""
    source_path: str | None = None

    def __post_init__(self) -> None:
        n_atoms = len(self.symbols)
        if n_atoms == 0:
            msg = "MoleculeInput must contain at least one atom"
            raise ValueError(msg)
        z = np.asarray(self.atomic_numbers, dtype=np.int32)
        pos = np.asarray(self.positions, dtype=np.float64)
        masses = np.asarray(self.masses, dtype=np.float64)
        bonds = np.asarray(self.bonds, dtype=np.int32)
        if bonds.size == 0:
            bonds = np.empty((0, 2), dtype=np.int32)
        orders = np.asarray(self.bond_orders, dtype=np.float32)
        if orders.size == 0 and bonds.shape[0] > 0:
            orders = np.ones((bonds.shape[0],), dtype=np.float32)

        if z.shape != (n_atoms,):
            msg = f"atomic_numbers must have shape ({n_atoms},)"
            raise ValueError(msg)
        if pos.shape != (n_atoms, 3):
            msg = f"positions must have shape ({n_atoms}, 3)"
            raise ValueError(msg)
        if masses.shape != (n_atoms,):
            msg = f"masses must have shape ({n_atoms},)"
            raise ValueError(msg)
        if bonds.ndim != 2 or bonds.shape[1] != 2:
            msg = "bonds must have shape (n_bonds, 2)"
            raise ValueError(msg)
        if orders.shape != (bonds.shape[0],):
            msg = f"bond_orders must have shape ({bonds.shape[0]},)"
            raise ValueError(msg)

        names = self.atom_names
        if not names:
            names = tuple(f"{sym}{idx + 1}" for idx, sym in enumerate(self.symbols))
        object.__setattr__(self, "atomic_numbers", z)
        object.__setattr__(self, "positions", pos)
        object.__setattr__(self, "masses", masses)
        object.__setattr__(self, "bonds", bonds)
        object.__setattr__(self, "bond_orders", orders)
        object.__setattr__(self, "atom_names", tuple(names))

    @property
    def atom_count(self) -> int:
        """Number of atoms in the molecule."""

        return len(self.symbols)

    def to_atoms(self) -> Atoms:
        """Convert to an ``mlx_atomistic.core.Atoms`` instance in Angstrom and Dalton."""

        return Atoms.from_sequences(
            self.symbols,
            self.positions.astype(np.float32),
            masses=self.masses.astype(np.float32),
        )

    def to_molecular_system(
        self,
        *,
        charge: int | None = None,
        spin: int | None = None,
    ) -> MolecularSystem:
        """Convert to an ``mlx_atomistic.qc.molecule.MolecularSystem`` in Bohr."""

        from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem

        return MolecularSystem(
            symbols=self.symbols,
            atomic_numbers=tuple(int(z) for z in self.atomic_numbers.tolist()),
            positions_bohr=self.positions / BOHR_TO_ANGSTROM,
            charge=self.total_charge if charge is None else int(charge),
            spin=self.spin if spin is None else int(spin),
        )

    def to_mlip_inputs(
        self,
        *,
        active_indices: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Return keyword arrays ready for ``MLIPForceTerm`` and MLIP inference."""

        active = (
            np.arange(self.atom_count, dtype=np.int32)
            if active_indices is None
            else np.asarray(active_indices, dtype=np.int32)
        )
        return {
            "atomic_numbers": self.atomic_numbers.copy(),
            "positions": self.positions.astype(np.float32),
            "total_charge": int(self.total_charge),
            "active_indices": active,
        }


def _build_molecule(
    *,
    symbols: Sequence[str],
    positions: np.ndarray,
    bonds: Sequence[tuple[int, int]] = (),
    bond_orders: Sequence[float] = (),
    total_charge: int = 0,
    spin: int = 0,
    atom_names: Sequence[str] = (),
    name: str = "",
    source_path: str | None = None,
) -> MoleculeInput:
    norm_symbols = tuple(normalize_element(sym) for sym in symbols)
    atomic_numbers = np.asarray(
        [atomic_number_from_symbol(sym) for sym in norm_symbols],
        dtype=np.int32,
    )
    masses = np.asarray(
        [atomic_mass_from_symbol(sym) for sym in norm_symbols],
        dtype=np.float64,
    )
    bond_arr = (
        np.asarray(bonds, dtype=np.int32).reshape((-1, 2))
        if bonds
        else np.empty((0, 2), dtype=np.int32)
    )
    order_arr = (
        np.asarray(bond_orders, dtype=np.float32)
        if bond_orders
        else np.ones((bond_arr.shape[0],), dtype=np.float32)
    )
    return MoleculeInput(
        symbols=norm_symbols,
        atomic_numbers=atomic_numbers,
        positions=np.asarray(positions, dtype=np.float64),
        masses=masses,
        bonds=bond_arr,
        bond_orders=order_arr,
        total_charge=int(total_charge),
        spin=int(spin),
        atom_names=tuple(atom_names),
        name=name,
        source_path=source_path,
    )


def _parse_xyz(path: Path, *, total_charge: int | None, spin: int) -> MoleculeInput:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        msg = f"malformed XYZ file {path}: expected at least 3 lines"
        raise ValueError(msg)
    try:
        n_atoms = int(lines[0].strip())
    except ValueError as exc:
        msg = f"malformed XYZ atom count in {path}: {lines[0]!r}"
        raise ValueError(msg) from exc
    if n_atoms <= 0:
        msg = f"XYZ file {path} must contain at least one atom"
        raise ValueError(msg)
    comment = lines[1].strip()
    symbols: list[str] = []
    coords: list[list[float]] = []
    for raw in lines[2:]:
        stripped = raw.strip()
        if not stripped:
            continue
        toks = stripped.split()
        if len(toks) < 4:
            msg = f"malformed XYZ coordinate line in {path}: {raw!r}"
            raise ValueError(msg)
        sym = toks[0]
        if sym.isdigit():
            from mlx_atomistic.prep.builder._chemistry import Z_TO_SYMBOL

            sym = Z_TO_SYMBOL[int(sym)]
        symbols.append(sym)
        coords.append([float(toks[1]), float(toks[2]), float(toks[3])])
        if len(symbols) == n_atoms:
            break
    if len(symbols) != n_atoms:
        msg = f"XYZ file {path} declared {n_atoms} atoms but found {len(symbols)}"
        raise ValueError(msg)
    return _build_molecule(
        symbols=symbols,
        positions=np.asarray(coords, dtype=np.float64),
        total_charge=0 if total_charge is None else int(total_charge),
        spin=spin,
        name=comment or path.stem,
        source_path=str(path),
    )


def _parse_sdf_or_mol(path: Path, *, total_charge: int | None, spin: int) -> MoleculeInput:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 4:
        msg = f"malformed SDF/MOL file {path}: fewer than 4 header lines"
        raise ValueError(msg)
    mol_name = lines[0].strip() or path.stem
    counts_line = lines[3]

    if "V3000" in counts_line.upper():
        return _parse_sdf_v3000(lines, path, mol_name, total_charge=total_charge, spin=spin)

    # V2000 fixed-width counts line (3-char atom count, 3-char bond count).
    try:
        n_atoms = int(counts_line[0:3].strip())
        n_bonds = int(counts_line[3:6].strip())
    except ValueError as exc:
        msg = f"malformed V2000 counts line in {path}: {counts_line!r}"
        raise ValueError(msg) from exc

    if len(lines) < 4 + n_atoms + n_bonds:
        msg = f"truncated V2000 CTAB in {path}"
        raise ValueError(msg)

    symbols: list[str] = []
    coords: list[list[float]] = []
    atom_charges: list[int] = []
    for idx in range(n_atoms):
        line = lines[4 + idx]
        x = float(line[0:10].strip())
        y = float(line[10:20].strip())
        z = float(line[20:30].strip())
        sym = line[31:34].strip() if len(line) >= 34 else line.split()[3]
        chg_code = 0
        if len(line) >= 39 and line[36:39].strip():
            try:
                chg_code = int(line[36:39].strip())
            except ValueError:
                chg_code = 0
        symbols.append(sym)
        coords.append([x, y, z])
        atom_charges.append(_SDF_V2000_CHARGE_CODE.get(chg_code, 0))

    bonds: list[tuple[int, int]] = []
    orders: list[float] = []
    bond_start = 4 + n_atoms
    for idx in range(n_bonds):
        line = lines[bond_start + idx]
        a1 = int(line[0:3].strip()) - 1
        a2 = int(line[3:6].strip()) - 1
        btype = int(line[6:9].strip())
        order = 1.5 if btype == 4 else float(btype)
        bonds.append((min(a1, a2), max(a1, a2)))
        orders.append(order)

    # Parse M  CHG overrides (which supersede atom-block charge codes per MDL spec).
    m_chg_found = False
    m_chg_map: dict[int, int] = {}
    for line in lines[bond_start + n_bonds :]:
        if line.startswith("M  END") or line.startswith("$$$$"):
            break
        if line.startswith("M  CHG"):
            toks = line[6:].split()
            if toks:
                count = int(toks[0])
                for pair_idx in range(count):
                    a_idx = int(toks[1 + 2 * pair_idx]) - 1
                    q_val = int(toks[2 + 2 * pair_idx])
                    m_chg_map[a_idx] = q_val
                m_chg_found = True

    parsed_charge = sum(m_chg_map.values()) if m_chg_found else sum(atom_charges)
    return _build_molecule(
        symbols=symbols,
        positions=np.asarray(coords, dtype=np.float64),
        bonds=bonds,
        bond_orders=orders,
        total_charge=parsed_charge if total_charge is None else int(total_charge),
        spin=spin,
        name=mol_name,
        source_path=str(path),
    )


def _parse_sdf_v3000(
    lines: Sequence[str],
    path: Path,
    mol_name: str,
    *,
    total_charge: int | None,
    spin: int,
) -> MoleculeInput:
    symbols: list[str] = []
    coords: list[list[float]] = []
    atom_id_to_idx: dict[int, int] = {}
    parsed_charge = 0
    bonds: list[tuple[int, int]] = []
    orders: list[float] = []

    section: str | None = None
    for raw in lines:
        if raw.startswith("M  END") or raw.startswith("$$$$"):
            break
        if not raw.startswith("M  V30 "):
            continue
        body = raw[7:].strip()
        if body == "BEGIN ATOM":
            section = "ATOM"
            continue
        if body == "END ATOM":
            section = None
            continue
        if body == "BEGIN BOND":
            section = "BOND"
            continue
        if body == "END BOND":
            section = None
            continue
        toks = body.split()
        if section == "ATOM" and len(toks) >= 5:
            atom_id = int(toks[0])
            sym = toks[1]
            x, y, z = float(toks[2]), float(toks[3]), float(toks[4])
            atom_id_to_idx[atom_id] = len(symbols)
            symbols.append(sym)
            coords.append([x, y, z])
            for tok in toks[5:]:
                if tok.startswith("CHG="):
                    parsed_charge += int(tok.split("=", 1)[1])
        elif section == "BOND" and len(toks) >= 4:
            btype = int(toks[1])
            a1 = atom_id_to_idx[int(toks[2])]
            a2 = atom_id_to_idx[int(toks[3])]
            bonds.append((min(a1, a2), max(a1, a2)))
            orders.append(1.5 if btype == 4 else float(btype))

    if not symbols:
        msg = f"V3000 SDF/MOL file {path} contains no atoms"
        raise ValueError(msg)
    return _build_molecule(
        symbols=symbols,
        positions=np.asarray(coords, dtype=np.float64),
        bonds=bonds,
        bond_orders=orders,
        total_charge=parsed_charge if total_charge is None else int(total_charge),
        spin=spin,
        name=mol_name,
        source_path=str(path),
    )


def _parse_mol2(path: Path, *, total_charge: int | None, spin: int) -> MoleculeInput:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    section: str | None = None
    mol_name = path.stem
    mol_header_seen = False

    symbols: list[str] = []
    atom_names: list[str] = []
    coords: list[list[float]] = []
    atom_id_to_idx: dict[int, int] = {}
    partial_charges: list[float] = []
    bonds: list[tuple[int, int]] = []
    orders: list[float] = []

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("@<TRIPOS>"):
            section = stripped[9:].upper()
            continue
        if section == "MOLECULE" and not mol_header_seen:
            mol_name = stripped
            mol_header_seen = True
            continue
        if section == "ATOM":
            toks = stripped.split()
            if len(toks) < 6:
                continue
            atom_id = int(toks[0])
            aname = toks[1]
            x, y, z = float(toks[2]), float(toks[3]), float(toks[4])
            sybyl = toks[5].split(".", 1)[0]
            elem = normalize_element(sybyl, aname)
            atom_id_to_idx[atom_id] = len(symbols)
            symbols.append(elem)
            atom_names.append(aname)
            coords.append([x, y, z])
            if len(toks) >= 9:
                with contextlib.suppress(ValueError):
                    partial_charges.append(float(toks[8]))
        elif section == "BOND":
            toks = stripped.split()
            if len(toks) < 4:
                continue
            a1 = atom_id_to_idx[int(toks[1])]
            a2 = atom_id_to_idx[int(toks[2])]
            btype = toks[3].lower()
            bonds.append((min(a1, a2), max(a1, a2)))
            orders.append(_MOL2_BOND_ORDER.get(btype, 1.0))

    if not symbols:
        msg = f"MOL2 file {path} contains no @<TRIPOS>ATOM records"
        raise ValueError(msg)

    inferred_charge = int(round(sum(partial_charges))) if partial_charges else 0
    return _build_molecule(
        symbols=symbols,
        positions=np.asarray(coords, dtype=np.float64),
        bonds=bonds,
        bond_orders=orders,
        total_charge=inferred_charge if total_charge is None else int(total_charge),
        spin=spin,
        atom_names=atom_names,
        name=mol_name,
        source_path=str(path),
    )


def _parse_pdb_or_cif_molecule(
    path: Path,
    *,
    total_charge: int | None,
    spin: int,
) -> MoleculeInput:
    structure = load_structure(path, use_gemmi=False)
    structure.infer_bonds()
    atoms = structure.atoms()
    if not atoms:
        msg = f"structure file {path} contains no atoms"
        raise ValueError(msg)
    inferred_charge = sum(a.formal_charge for a in atoms)
    return _build_molecule(
        symbols=[a.element for a in atoms],
        positions=structure.positions(),
        bonds=structure.bonds,
        total_charge=inferred_charge if total_charge is None else int(total_charge),
        spin=spin,
        atom_names=[a.name for a in atoms],
        name=path.stem,
        source_path=str(path),
    )


def prepare_molecule_from_file(
    path: str | Path,
    *,
    total_charge: int | None = None,
    spin: int = 0,
) -> MoleculeInput:
    """Import a small molecule or general structure from XYZ, SDF, MOL, MOL2, PDB, or mmCIF.

    Args:
        path: Path to a ``.xyz``, ``.sdf``, ``.mol``, ``.mol2``, ``.pdb``,
            ``.ent``, ``.cif``, or ``.mmcif`` file.
        total_charge: Optional explicit integer net charge. When ``None``, the
            importer uses parsed formal or partial charges when present and
            defaults to ``0``.
        spin: Spin excess ``N_alpha - N_beta`` for downstream QC conversion.

    Returns:
        ``MoleculeInput`` containing canonical elements, atomic numbers, Angstrom
        coordinates, masses, bonds, and charge.
    """

    file_path = Path(path)
    if not file_path.exists():
        msg = f"molecule file not found: {file_path}"
        raise FileNotFoundError(msg)
    suffix = file_path.suffix.lower()
    if suffix == ".xyz":
        return _parse_xyz(file_path, total_charge=total_charge, spin=spin)
    if suffix in {".sdf", ".mol"}:
        return _parse_sdf_or_mol(file_path, total_charge=total_charge, spin=spin)
    if suffix == ".mol2":
        return _parse_mol2(file_path, total_charge=total_charge, spin=spin)
    if suffix in {".pdb", ".ent", ".cif", ".mmcif"}:
        return _parse_pdb_or_cif_molecule(file_path, total_charge=total_charge, spin=spin)
    msg = (
        f"unsupported molecule file extension {suffix!r} for {file_path}, "
        "expected .xyz, .sdf, .mol, .mol2, .pdb, .cif, or .mmcif"
    )
    raise ValueError(msg)


def prepare_molecule_from_smiles(
    smiles: str,
    *,
    seed: int = 7,
    optimize: bool = True,
    spin: int = 0,
) -> MoleculeInput:
    """Generate a 3D ``MoleculeInput`` from a SMILES string using optional RDKit.

    Args:
        smiles: SMILES string describing the molecule.
        seed: Deterministic random seed for 3D conformer embedding.
        optimize: If ``True``, relax the embedded 3D conformer with MMFF94 (or
            UFF fallback).
        spin: Spin excess ``N_alpha - N_beta`` for downstream QC conversion.

    Returns:
        3D all-atom ``MoleculeInput`` in Angstrom.

    Raises:
        MissingPrepDependencyError: If ``rdkit`` is not installed.
        ValueError: If ``smiles`` cannot be parsed or embedded in 3D.
    """

    if importlib.util.find_spec("rdkit") is None:
        msg = (
            "prepare_molecule_from_smiles requires optional dependency 'rdkit'. "
            "Install the 'prep' extra or import a 3D file with prepare_molecule_from_file()."
        )
        raise MissingPrepDependencyError(msg)

    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"RDKit failed to parse SMILES string: {smiles!r}"
        raise ValueError(msg)
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        status = AllChem.EmbedMolecule(mol_h, randomSeed=int(seed), useRandomCoords=True)
    if status != 0:
        msg = f"RDKit failed to generate a 3D conformer for SMILES: {smiles!r}"
        raise ValueError(msg)
    if optimize:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h)
        else:
            AllChem.UFFOptimizeMolecule(mol_h)

    conf = mol_h.GetConformer()
    symbols = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
    coords = np.asarray(
        [
            [
                conf.GetAtomPosition(i).x,
                conf.GetAtomPosition(i).y,
                conf.GetAtomPosition(i).z,
            ]
            for i in range(mol_h.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    bonds: list[tuple[int, int]] = []
    orders: list[float] = []
    for bond in mol_h.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bonds.append((min(i, j), max(i, j)))
        orders.append(float(bond.GetBondTypeAsDouble()))

    return _build_molecule(
        symbols=symbols,
        positions=coords,
        bonds=bonds,
        bond_orders=orders,
        total_charge=int(Chem.GetFormalCharge(mol_h)),
        spin=spin,
        name=smiles,
    )
