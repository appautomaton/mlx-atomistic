"""Small-molecule and general-structure importers for zero-FF MLIP and QC workflows."""

from __future__ import annotations

import contextlib
import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import islice, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from mlx_atomistic.core import Atoms
from mlx_atomistic.prep.builder._chemistry import (
    SYMBOL_TO_Z,
    Z_TO_SYMBOL,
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


def _require_integer(value: object, name: str) -> int:
    """Return an integer that was given as one, by the rule of `MolecularSystem`."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer, got {value!r}"
        raise ValueError(msg)
    return int(value)


def _bond_array(bonds: object) -> np.ndarray:
    """Return bond indices as int32, or raise if that would change what the caller wrote."""

    try:
        # NumPy turns a truth value next to integers into 0 or 1, so look at the items first.
        # An array with a numeric type cannot hide one.
        raw = bonds if isinstance(bonds, np.ndarray) else np.asarray(bonds, dtype=object)
        if raw.size == 0:
            return np.empty((0, 2), dtype=np.int32)
        has_truth_value = raw.dtype == np.bool_ or (
            raw.dtype == object and any(isinstance(item, (bool, np.bool_)) for item in raw.flat)
        )
        with np.errstate(invalid="ignore"):
            indices = raw.astype(np.int32)
        is_exact = not has_truth_value and np.array_equal(indices, raw)
    except (OverflowError, TypeError, ValueError):
        is_exact = False
    if not is_exact:
        msg = "bonds must contain pairs of integer atom indices"
        raise ValueError(msg)
    return indices


@dataclass(frozen=True)
class MoleculeInput:
    """Lightweight molecular geometry container for MLIP, QC, and MD workflows.

    Args:
        symbols: Tuple of canonical chemical element symbols.
        atomic_numbers: Integer atomic numbers with shape ``(n_atoms,)``.
        positions: Cartesian coordinates in Angstrom with shape ``(n_atoms, 3)``.
        masses: Atomic masses in Dalton with shape ``(n_atoms,)``.
        bonds: Optional covalent bond index pairs with shape ``(n_bonds, 2)``, counted from
            zero. Whole numbers stored as floats are accepted here, fractions and booleans
            are not.
        bond_orders: Optional floating-point bond orders with shape ``(n_bonds,)``. Every
            order is 1 if they are omitted.
        total_charge: Net integer molecular charge in elementary charge units.
        spin: Spin multiplicity offset ``2S`` (number of unpaired electrons), an integer.
        atom_names: Optional per-atom label strings.
        name: Human-readable molecule title.
        source_path: Optional path to the originating structure file.

    Raises:
        ValueError: If an array has the wrong shape, if the charge or spin is not an integer,
            or if a bond index is a fraction or a boolean. None of them is ever rounded.
    """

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
        bonds = _bond_array(self.bonds)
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
        for name in ("total_charge", "spin"):
            object.__setattr__(self, name, _require_integer(getattr(self, name), name))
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
        """Convert to an ``mlx_atomistic.qc.molecule.MolecularSystem`` in Bohr.

        Args:
            charge: Optional net integer charge override. Defaults to ``self.total_charge``.
            spin: Optional unpaired-electron count ``2S`` override. Defaults to ``self.spin``.

        Returns:
            ``MolecularSystem`` with coordinates converted to Bohr.

        Raises:
            ValueError: If the charge or spin is not an integer, or if they do not fit the
                number of electrons.
        """

        from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem

        return MolecularSystem(
            symbols=self.symbols,
            atomic_numbers=tuple(int(z) for z in self.atomic_numbers.tolist()),
            positions_bohr=self.positions / BOHR_TO_ANGSTROM,
            charge=self.total_charge if charge is None else charge,
            spin=self.spin if spin is None else spin,
        )

    def moving_atoms(self, dihedral: Sequence[int]) -> tuple[int, ...]:
        """Return the atoms that have to turn together when a dihedral angle changes.

        For the atoms ``(a, b, c, d)``, this cuts the bond between ``b`` and ``c`` and follows
        ``bonds`` from ``c``. Every atom reached moves with ``d``, including side branches and
        hydrogen atoms. The axis atom ``c`` itself is left out, and so are atoms without a
        connection to it. Pass the result and the same four indices to `rotate_to_dihedral`,
        which then keeps every bond length.

        The result follows the bonds as given. They must be complete and use the atom order of
        ``positions``. XYZ files have no bonds, and those of PDB and mmCIF files are inferred.
        A bond of order 1 does not have to be rotatable, because 1 is also the default of a
        bond without a stated order. Whether the rotation makes sense for this charge, spin
        and stereochemistry is up to the caller.

        Args:
            dihedral: Indices of the four different atoms ``(a, b, c, d)``, counted from zero.
                Each must be bonded to the next.

        Returns:
            Atom indices in ascending order. ``d`` is always one of them.

        Raises:
            ValueError: If the four indices are invalid, one of the three bonds is missing, the
                central bond is not single or belongs to a ring, or ``bonds`` contains an
                impossible or repeated bond.
        """

        n_atoms = self.atom_count
        # Five items are enough to see that there are too many.
        atoms = tuple(_require_integer(index, "dihedral") for index in islice(dihedral, 5))
        if len(atoms) != 4 or len(set(atoms)) != 4 or not all(0 <= i < n_atoms for i in atoms):
            msg = f"dihedral must name four different atoms from 0 to {n_atoms - 1}, got {atoms}"
            raise ValueError(msg)
        neighbors: list[set[int]] = [set() for _ in range(n_atoms)]
        central_order = None
        for (i, j), order in zip(self.bonds.tolist(), self.bond_orders.tolist(), strict=True):
            if not (0 <= i < n_atoms and 0 <= j < n_atoms) or i == j:
                msg = f"bond ({i}, {j}) does not join two of the {n_atoms} atoms"
                raise ValueError(msg)
            if j in neighbors[i]:
                msg = f"bond ({i}, {j}) is listed more than once"
                raise ValueError(msg)
            neighbors[i].add(j)
            neighbors[j].add(i)
            if {i, j} == {atoms[1], atoms[2]}:
                central_order = order
        for i, j in pairwise(atoms):
            if j not in neighbors[i]:
                msg = f"atoms {i} and {j} of the dihedral {atoms} are not bonded"
                raise ValueError(msg)
        if central_order != 1.0:
            msg = f"the central bond {atoms[1:3]} has order {central_order}, not 1"
            raise ValueError(msg)

        _, fixed_axis, turning_axis, _ = atoms
        neighbors[turning_axis].remove(fixed_axis)
        reached = {turning_axis}
        pending = [turning_axis]
        while pending:
            found = neighbors[pending.pop()] - reached
            reached |= found
            pending.extend(found)
        if fixed_axis in reached:
            msg = f"the central bond {atoms[1:3]} belongs to a ring, so its sides cannot turn"
            raise ValueError(msg)
        reached.remove(turning_axis)
        return tuple(index for index in range(n_atoms) if index in reached)

    def to_mlip_inputs(
        self,
        *,
        active_indices: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Return keyword arrays ready for ``MLIPForceTerm`` and MLIP inference.

        Args:
            active_indices: Optional subset of atom indices defining the MLIP
                active region. Defaults to all atoms in the molecule.

        Returns:
            Dictionary with ``atomic_numbers``, ``positions``, ``total_charge``,
            and ``active_indices``.
        """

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


_MOL2_DUMMY_TYPES: frozenset[str] = frozenset({"du", "lp", "any", "het", "hev", "hal", "*"})
_GAFF_LEADING_ORGANIC: dict[str, str] = {
    "c": "C",
    "n": "N",
    "o": "O",
    "h": "H",
    "s": "S",
    "p": "P",
}
_MDL_BOND_ORDER: dict[int, float] = {
    1: 1.0,
    2: 2.0,
    3: 3.0,
    4: 1.5,
    5: 1.5,
    6: 1.5,
    7: 1.5,
    8: 1.0,
    9: 1.0,
    10: 1.0,
}


def _strict_element_symbol(token: str, *, context: str) -> str:
    """Validate an explicit element token strictly against the periodic table."""

    cleaned = token.strip()
    if not cleaned or not cleaned.isalpha():
        msg = f"unsupported or malformed element symbol {token!r} in {context}"
        raise ValueError(msg)
    upper = cleaned.upper()
    if upper == "D":
        return "H"
    if upper in SYMBOL_TO_Z:
        return Z_TO_SYMBOL[SYMBOL_TO_Z[upper]]
    msg = f"unknown or dummy element symbol {token!r} in {context}"
    raise ValueError(msg)


def _resolve_mol2_element(atom_type: str, atom_name: str, *, context: str) -> str:
    """Resolve a SYBYL or GAFF/GAFF2 MOL2 atom type to a canonical element symbol."""

    raw = atom_type.strip()
    if not raw:
        msg = f"empty MOL2 atom type for atom {atom_name!r} in {context}"
        raise ValueError(msg)
    lower = raw.lower()
    if lower in _MOL2_DUMMY_TYPES or lower.split(".", 1)[0] in _MOL2_DUMMY_TYPES:
        msg = f"unsupported dummy or pseudo MOL2 atom type {atom_type!r} in {context}"
        raise ValueError(msg)

    # Standard dotted SYBYL types (e.g. C.ar, N.am, O.co2, Co.oh, Fe.oh).
    if "." in raw:
        prefix = raw.split(".", 1)[0]
        return _strict_element_symbol(prefix, context=context)

    # Properly capitalized element symbols (e.g. Ca, Cl, Br, Fe, Na, Zn, C, H).
    if raw[0].isupper() and (len(raw) == 1 or raw[1:].islower()):
        upper = raw.upper()
        if upper == "D":
            return "H"
        if upper in SYMBOL_TO_Z:
            return Z_TO_SYMBOL[SYMBOL_TO_Z[upper]]

    # Explicit lowercase 2-letter halogens used in GAFF/GAFF2.
    if lower == "cl":
        return "Cl"
    if lower == "br":
        return "Br"

    # Lowercase GAFF/GAFF2 atom types (ca, os, ho, hs, nb, nd, ne, nh, no, cf, cu, c3, ...).
    if raw.islower():
        if len(raw) == 1:
            return _strict_element_symbol(raw, context=context)
        if raw[0] in _GAFF_LEADING_ORGANIC:
            return _GAFF_LEADING_ORGANIC[raw[0]]
        if raw.upper() in SYMBOL_TO_Z:
            return Z_TO_SYMBOL[SYMBOL_TO_Z[raw.upper()]]

    # All-uppercase element tokens without dots (e.g. CL, BR, FE, NA).
    if raw.isupper():
        return _strict_element_symbol(raw, context=context)

    msg = f"unrecognized MOL2 atom type {atom_type!r} for atom {atom_name!r} in {context}"
    raise ValueError(msg)


def _mdl_bond_order(btype: int, *, context: str) -> float:
    """Convert an MDL CTfile bond type integer to a floating-point bond order."""

    if btype not in _MDL_BOND_ORDER:
        msg = f"unsupported MDL bond type {btype} in {context}"
        raise ValueError(msg)
    return _MDL_BOND_ORDER[btype]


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
    strict_elements: bool = False,
) -> MoleculeInput:
    context = source_path or name or "molecule"
    norm_symbols = tuple(
        _strict_element_symbol(sym, context=context) if strict_elements else normalize_element(sym)
        for sym in symbols
    )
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
        total_charge=total_charge,
        spin=spin,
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
            z_num = int(sym)
            if z_num not in Z_TO_SYMBOL:
                msg = f"unsupported atomic number {z_num} in XYZ file {path}"
                raise ValueError(msg)
            sym = Z_TO_SYMBOL[z_num]
        else:
            sym = _strict_element_symbol(sym, context=str(path))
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
        total_charge=0 if total_charge is None else total_charge,
        spin=spin,
        name=comment or path.stem,
        source_path=str(path),
        strict_elements=True,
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
    return _parse_sdf_v2000(lines, path, mol_name, total_charge=total_charge, spin=spin)


def _parse_sdf_v2000(
    lines: Sequence[str],
    path: Path | None,
    mol_name: str,
    *,
    total_charge: int | None,
    spin: int,
) -> MoleculeInput:
    # Text that was never in a file has no path.
    source = "the V2000 record" if path is None else str(path)
    counts_line = lines[3]
    # V2000 fixed-width counts line (3-char atom count, 3-char bond count).
    try:
        n_atoms = int(counts_line[0:3].strip())
        n_bonds = int(counts_line[3:6].strip())
    except ValueError as exc:
        msg = f"malformed V2000 counts line in {source}: {counts_line!r}"
        raise ValueError(msg) from exc

    if len(lines) < 4 + n_atoms + n_bonds:
        msg = f"truncated V2000 CTAB in {source}"
        raise ValueError(msg)

    symbols: list[str] = []
    coords: list[list[float]] = []
    atom_charges: list[int] = []
    for idx in range(n_atoms):
        line = lines[4 + idx]
        x = float(line[0:10].strip())
        y = float(line[10:20].strip())
        z = float(line[20:30].strip())
        sym_raw = line[31:34].strip() if len(line) >= 34 else line.split()[3]
        sym = _strict_element_symbol(sym_raw, context=source)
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
        if not (0 <= a1 < n_atoms and 0 <= a2 < n_atoms) or a1 == a2:
            msg = f"V2000 bond indices ({a1 + 1}, {a2 + 1}) out of range for {n_atoms} atoms"
            raise ValueError(msg)
        btype = int(line[6:9].strip())
        order = _mdl_bond_order(btype, context=source)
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
                if len(toks) < 1 + 2 * count:
                    msg = f"truncated M  CHG record in {source}: {line!r}"
                    raise ValueError(msg)
                for pair_idx in range(count):
                    a_idx = int(toks[1 + 2 * pair_idx]) - 1
                    if not (0 <= a_idx < n_atoms):
                        msg = f"M  CHG atom index {a_idx + 1} out of range for {n_atoms} atoms"
                        raise ValueError(msg)
                    q_val = int(toks[2 + 2 * pair_idx])
                    m_chg_map[a_idx] = q_val
                m_chg_found = True

    parsed_charge = sum(m_chg_map.values()) if m_chg_found else sum(atom_charges)
    return _build_molecule(
        symbols=symbols,
        positions=np.asarray(coords, dtype=np.float64),
        bonds=bonds,
        bond_orders=orders,
        total_charge=parsed_charge if total_charge is None else total_charge,
        spin=spin,
        name=mol_name,
        source_path=None if path is None else source,
        strict_elements=True,
    )


def _join_v3000_lines(lines: Sequence[str]) -> list[str]:
    """Assemble logical V3000 records, joining trailing '-' continuation lines."""

    records: list[str] = []
    pending: list[str] = []
    for raw in lines:
        if raw.startswith("M  END") or raw.startswith("$$$$"):
            break
        if not raw.startswith("M  V30 "):
            continue
        fragment = raw[7:].rstrip("\r\n")
        stripped_right = fragment.rstrip()
        if stripped_right.endswith("-"):
            pending.append(stripped_right[:-1])
        else:
            if pending:
                pending.append(fragment)
                records.append("".join(pending).strip())
                pending.clear()
            else:
                records.append(fragment.strip())
    if pending:
        records.append("".join(pending).strip())
    return records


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
    for body in _join_v3000_lines(lines):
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
            sym = _strict_element_symbol(toks[1], context=str(path))
            x, y, z = float(toks[2]), float(toks[3]), float(toks[4])
            atom_id_to_idx[atom_id] = len(symbols)
            symbols.append(sym)
            coords.append([x, y, z])
            for tok in toks[5:]:
                if tok.startswith("CHG="):
                    parsed_charge += int(tok.split("=", 1)[1])
        elif section == "BOND" and len(toks) >= 4:
            btype = int(toks[1])
            id1 = int(toks[2])
            id2 = int(toks[3])
            if id1 not in atom_id_to_idx or id2 not in atom_id_to_idx or id1 == id2:
                msg = f"V3000 bond references invalid atom IDs ({id1}, {id2}) in {path}"
                raise ValueError(msg)
            a1 = atom_id_to_idx[id1]
            a2 = atom_id_to_idx[id2]
            bonds.append((min(a1, a2), max(a1, a2)))
            orders.append(_mdl_bond_order(btype, context=str(path)))

    if not symbols:
        msg = f"V3000 SDF/MOL file {path} contains no atoms"
        raise ValueError(msg)
    return _build_molecule(
        symbols=symbols,
        positions=np.asarray(coords, dtype=np.float64),
        bonds=bonds,
        bond_orders=orders,
        total_charge=parsed_charge if total_charge is None else total_charge,
        spin=spin,
        name=mol_name,
        source_path=str(path),
        strict_elements=True,
    )


def _parse_mol2(path: Path, *, total_charge: int | None, spin: int) -> MoleculeInput:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    section: str | None = None
    mol_name = path.stem
    mol_header_seen = False
    mol_record_count = 0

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
            next_section = stripped[9:].upper()
            if next_section == "MOLECULE":
                mol_record_count += 1
                if mol_record_count > 1:
                    break
            section = next_section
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
            elem = _resolve_mol2_element(toks[5], aname, context=str(path))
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
            id1 = int(toks[1])
            id2 = int(toks[2])
            if id1 not in atom_id_to_idx or id2 not in atom_id_to_idx or id1 == id2:
                msg = f"MOL2 bond references invalid atom IDs ({id1}, {id2}) in {path}"
                raise ValueError(msg)
            a1 = atom_id_to_idx[id1]
            a2 = atom_id_to_idx[id2]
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
        total_charge=inferred_charge if total_charge is None else total_charge,
        spin=spin,
        atom_names=atom_names,
        name=mol_name,
        source_path=str(path),
        strict_elements=True,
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
        total_charge=inferred_charge if total_charge is None else total_charge,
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

    The result describes a geometry with a net charge. It does not say which atom
    carries a charge or how a stereo bond points, so it cannot tell such molecules
    apart. Use `read_molfile_record` when that matters. An SDF file with several
    records gives only the first one.

    Args:
        path: Path to a ``.xyz``, ``.sdf``, ``.mol``, ``.mol2``, ``.pdb``,
            ``.ent``, ``.cif``, or ``.mmcif`` file.
        total_charge: Optional explicit integer net charge. When ``None``, the
            importer uses parsed formal or partial charges when present and
            defaults to ``0``.
        spin: Integer spin excess ``N_alpha - N_beta`` for downstream QC conversion.

    Returns:
        ``MoleculeInput`` containing canonical elements, atomic numbers, Angstrom
        coordinates, masses, bonds, and charge.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is malformed or has an unsupported type, or if the charge or
            spin is not an integer.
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
        spin: Integer spin excess ``N_alpha - N_beta`` for downstream QC conversion.

    Returns:
        3D all-atom ``MoleculeInput`` in Angstrom.

    Raises:
        MissingPrepDependencyError: If ``rdkit`` is not installed.
        ValueError: If ``spin`` is not an integer, or if ``smiles`` cannot be parsed or
            embedded in 3D.
    """

    # Embedding can take long, so a wrong spin is refused first.
    spin = _require_integer(spin, "spin")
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
