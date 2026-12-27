"""Atom-resolved charges and directed stereo bonds from one V2000 molfile record.

The geometry importer keeps a net charge and undirected bonds. Two molecules that differ
only in where a charge sits or how a wedge points then look the same. This reader keeps what
the record states about each atom and bond, and it lists what it cannot interpret.

It reads annotations. It does not perceive chirality, count implicit hydrogens or decide
whether two drawings show the same molecule.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from mlx_atomistic.prep.builder._molecules import (
    _SDF_V2000_CHARGE_CODE,
    MoleculeInput,
    _parse_sdf_v2000,
)

BondStereo = Literal["unmarked", "up", "down", "either"]

# The stereo codes that the format defines for single and double bonds.
_STEREO_BY_BOND_TYPE: dict[int, dict[int, BondStereo]] = {
    1: {0: "unmarked", 1: "up", 4: "either", 6: "down"},
    2: {0: "unmarked", 3: "either"},
}
_UNMARKED_ONLY: dict[int, BondStereo] = {0: "unmarked"}

# Atom fields with a meaning that no attribute of the record carries, with their columns.
_UNREAD_ATOM_FIELDS: tuple[tuple[str, int, int], ...] = (
    ("mass difference", 34, 36),
    ("query hydrogen count", 42, 45),
    ("query stereo care", 45, 48),
    ("query H0 designator", 51, 54),
)


@dataclass(frozen=True)
class MolfileBond:
    """One bond as its record states it.

    Attributes:
        begin: Zero-based index of the first atom. The narrow end of a wedge is here.
        end: Zero-based index of the second atom.
        bond_type: Bond type code of the file format, where 1, 2 and 3 are single, double
            and triple.
        stereo: ``"up"`` or ``"down"`` for a wedge, seen from ``begin``. ``"either"`` states
            that the configuration is unknown. ``"unmarked"`` means that the file says
            nothing, which does not rule out a stereocenter or a cis or trans double bond.
    """

    begin: int
    end: int
    bond_type: int
    stereo: BondStereo


@dataclass(frozen=True, eq=False)
class MolfileRecord:
    """What one V2000 record states about its atoms and bonds, in source order.

    Entry ``i`` of every per-atom value describes atom ``i + 1`` of the file, and entry ``k``
    of ``bonds`` describes row ``k`` of ``molecule.bonds``. Compare records with
    `comparison_key`, because ``==`` only tests for the same object.

    Attributes:
        molecule: The geometry that `prepare_molecule_from_file` reads from the same text,
            with read-only arrays. Its net charge is the sum of ``formal_charges``.
        formal_charges: Formal charge of each atom.
        valences: Valence that the file states for each atom, including implicit hydrogens,
            or ``None`` where it states none.
        bonds: Bonds with their stated direction.
        chiral_flag: Chiral flag of the counts line. Programs use it differently, so it is
            kept and not interpreted.
        unresolved: Reasons why the record is incomplete or ambiguous. Each names an unknown
            configuration or a feature that this reader does not interpret, such as an
            isotope.
    """

    molecule: MoleculeInput
    formal_charges: tuple[int, ...]
    valences: tuple[int | None, ...]
    bonds: tuple[MolfileBond, ...]
    chiral_flag: bool
    unresolved: tuple[str, ...]

    def comparison_key(self, atom_order: Sequence[int] | None = None) -> tuple[object, ...]:
        """Return a hashable value for finding records that state the same thing.

        Equal keys mean the same elements, charges, valences, bonds, stereo marks, chiral
        flag and coordinates. Coordinates belong to the key because a wedge or an unmarked
        double bond has no meaning without them. Different keys do not prove different
        molecules. One molecule can have many drawings and conformers.

        Args:
            atom_order: Source atom index to use for each position of the key. Pass it to
                compare records that list the same atoms in another order. Defaults to the
                source order.

        Returns:
            Nested tuple that does not depend on the order in which the bonds are listed.

        Raises:
            ValueError: If the record has ``unresolved`` entries, or if ``atom_order`` holds
                anything but integers or does not name every atom exactly once.
        """

        if self.unresolved:
            msg = f"cannot compare an ambiguous record: {'; '.join(self.unresolved)}"
            raise ValueError(msg)
        n_atoms = len(self.formal_charges)
        order = list(range(n_atoms) if atom_order is None else atom_order)
        # A fraction, truth value or digit string is a mistake, even if it converts to an index.
        if not all(
            isinstance(index, (int, np.integer)) and not isinstance(index, bool) for index in order
        ):
            msg = "atom_order must hold integer atom indices"
            raise ValueError(msg)
        if sorted(order) != list(range(n_atoms)):
            msg = f"atom_order must name each of the {n_atoms} atoms exactly once"
            raise ValueError(msg)
        position = {source: index for index, source in enumerate(order)}
        coordinates = self.molecule.positions.tolist()
        atoms = tuple(
            (
                self.molecule.symbols[source],
                self.formal_charges[source],
                self.valences[source],
                *coordinates[source],
            )
            for source in order
        )
        bonds = []
        for bond in self.bonds:
            ends = position[bond.begin], position[bond.end]
            # Only a stereo mark gives the order of the two atoms a meaning.
            if bond.stereo == "unmarked":
                ends = min(ends), max(ends)
            bonds.append((*ends, bond.bond_type, bond.stereo))
        return atoms, tuple(sorted(bonds)), self.chiral_flag


def _integer(line: str, start: int, stop: int, owner: str) -> int:
    """Read one fixed-width field. A blank or missing field means zero."""
    text = line[start:stop].strip()
    if not text:
        return 0
    try:
        return int(text)
    except ValueError as exc:
        msg = f"{owner}: expected an integer in columns {start + 1} to {stop}, got {text!r}"
        raise ValueError(msg) from exc


def _record_end(lines: Sequence[str], properties_start: int) -> int:
    """Find the ``M  END`` line and check that the text holds exactly one record."""
    end = next(
        (
            index
            for index in range(properties_start, len(lines))
            if lines[index].startswith(("M  END", "$$$$"))
        ),
        None,
    )
    if end is None or lines[end].startswith("$$$$"):
        msg = "the V2000 record has no 'M  END' line, so property lines may be missing"
        raise ValueError(msg)
    rest = [line for line in lines[end + 1 :] if line.strip()]
    delimiter = next((i for i, line in enumerate(rest) if line.startswith("$$$$")), len(rest))
    if rest[delimiter + 1 :] or (delimiter and not rest[0].startswith(">")):
        msg = "expected the text of one record, split an SDF file after each '$$$$' line"
        raise ValueError(msg)
    return end


def _read_charge_lines(properties: Sequence[str], n_atoms: int) -> dict[int, int] | None:
    """Return the charges stated by ``M  CHG`` lines, or ``None`` without such a line."""
    charges: dict[int, int] | None = None
    for line in properties:
        if not line.startswith("M  CHG"):
            continue
        charges = {} if charges is None else charges
        try:
            count, *values = map(int, line[6:].split())
        except ValueError as exc:
            msg = f"malformed charge line {line!r}"
            raise ValueError(msg) from exc
        if len(values) != 2 * count:
            msg = f"charge line {line!r} does not hold {count} pairs"
            raise ValueError(msg)
        for number, charge in zip(values[::2], values[1::2], strict=True):
            if not 1 <= number <= n_atoms:
                msg = f"charge line names atom {number}, but the record has {n_atoms} atoms"
                raise ValueError(msg)
            if charges.setdefault(number - 1, charge) != charge:
                msg = f"charge lines give atom {number} two different charges"
                raise ValueError(msg)
    return charges


def _read_bonds(
    lines: Sequence[str], n_atoms: int, unresolved: list[str]
) -> tuple[MolfileBond, ...]:
    bonds: list[MolfileBond] = []
    seen: set[frozenset[int]] = set()
    for number, line in enumerate(lines, 1):
        owner = f"bond {number}"
        first, second, bond_type, stereo_code = (
            _integer(line, start, start + 3, owner) for start in (0, 3, 6, 9)
        )
        if not (1 <= first <= n_atoms and 1 <= second <= n_atoms) or first == second:
            msg = f"{owner} joins atoms {first} and {second} of a record with {n_atoms} atoms"
            raise ValueError(msg)
        if frozenset((first, second)) in seen:
            msg = f"{owner} repeats the bond between atoms {first} and {second}"
            raise ValueError(msg)
        seen.add(frozenset((first, second)))
        stereo = _STEREO_BY_BOND_TYPE.get(bond_type, _UNMARKED_ONLY).get(stereo_code)
        if stereo is None:
            msg = f"{owner} has stereo code {stereo_code}, undefined for bond type {bond_type}"
            raise ValueError(msg)
        if stereo == "either":
            unresolved.append(f"{owner} between atoms {first} and {second} has unknown stereo")
        if bond_type not in (1, 2, 3):
            unresolved.append(f"{owner} has type {bond_type}, not single, double or triple")
        if _integer(line, 15, 18, owner):
            unresolved.append(f"{owner} has a query ring topology")
        bonds.append(MolfileBond(first - 1, second - 1, bond_type, stereo))
    return tuple(bonds)


def read_molfile_record(text: str) -> MolfileRecord:
    """Read the charges, stereo bonds and geometry of one V2000 molfile record.

    The text is one MOL file or one record of an SDF file. V3000 is not supported. Isotopes,
    radicals, aromatic and query bonds, unknown stereo and every property line other than
    ``M  CHG`` are listed in ``unresolved``. So is an atom parity that neither a stereo bond
    nor 3D coordinates explain. Reaction fields and SDF data items do not affect the molecule
    and are ignored.

    Args:
        text: Complete text of one record, with its three header lines.

    Returns:
        The stated annotations with the geometry of the same record.

    Raises:
        ValueError: If the text is not one complete V2000 record, or if a field is malformed
            or contradicts another one.
    """

    lines = text.splitlines()
    if len(lines) < 4 or lines[3][33:39].strip() != "V2000":
        found = lines[3] if len(lines) > 3 else ""
        msg = f"expected a V2000 counts line after three header lines, got {found!r}"
        raise ValueError(msg)
    n_atoms, n_bonds, chiral_code = (
        _integer(lines[3], start, start + 3, "counts line") for start in (0, 3, 12)
    )
    if n_atoms < 1 or n_bonds < 0 or chiral_code not in (0, 1):
        msg = f"unsupported V2000 counts line {lines[3]!r}"
        raise ValueError(msg)
    bond_start = 4 + n_atoms
    properties_start = bond_start + n_bonds
    end = _record_end(lines, properties_start)

    unresolved: list[str] = []
    bonds = _read_bonds(lines[bond_start:properties_start], n_atoms, unresolved)

    charges: list[int] = []
    parities: list[int] = []
    valences: list[int | None] = []
    for number, line in enumerate(lines[4:bond_start], 1):
        owner = f"atom {number}"
        if len(line) < 32:
            msg = f"{owner} has an incomplete line {line!r}"
            raise ValueError(msg)
        charge_code, parity, valence = (
            _integer(line, start, start + 3, owner) for start in (36, 39, 48)
        )
        if (
            charge_code not in _SDF_V2000_CHARGE_CODE
            or not 0 <= parity <= 3
            or not 0 <= valence <= 15
        ):
            msg = f"{owner} has an undefined charge, parity or valence code: {line!r}"
            raise ValueError(msg)
        charges.append(_SDF_V2000_CHARGE_CODE[charge_code])
        parities.append(parity)
        # The format writes an unmarked valence as 0 and a valence of zero as 15.
        valences.append({0: None, 15: 0}.get(valence, valence))
        if charge_code == 4:
            unresolved.append(f"{owner} is a radical")
        if line[31:34].strip().upper() == "D":
            unresolved.append(f"{owner} is deuterium")
        unresolved.extend(
            f"{owner} has a {name}"
            for name, start, stop in _UNREAD_ATOM_FIELDS
            if _integer(line, start, stop, owner)
        )

    properties = lines[properties_start:end]
    stated_charges = _read_charge_lines(properties, n_atoms)
    if stated_charges is not None:
        # Charge lines replace every charge in the atom block.
        charges = [stated_charges.get(index, 0) for index in range(n_atoms)]
    elif any(charges) and any(line.startswith("M  RAD") for line in properties):
        msg = "a radical line cancels the atom-block charges and no charge line restates them"
        raise ValueError(msg)
    unresolved.extend(
        f"property line {line.strip()!r} is not interpreted"
        for line in properties
        if line.strip() and not line.startswith("M  CHG")
    )

    molecule = _parse_sdf_v2000(lines, None, lines[0].strip(), total_charge=None, spin=0)
    if not np.isfinite(molecule.positions).all():
        msg = "the V2000 record has a coordinate that is not finite"
        raise ValueError(msg)
    # A parity repeats what a stereo bond or 3D coordinates show. Alone it depends on the atom
    # numbering, and code 3 leaves the configuration open.
    marked_atoms = {bond.begin for bond in bonds if bond.stereo != "unmarked"}
    is_flat = not molecule.positions[:, 2].any()
    unresolved.extend(
        f"atom {index + 1} has stereo parity {parity} without a stereo bond"
        for index, parity in enumerate(parities)
        if index not in marked_atoms and (parity == 3 or (parity and is_flat))
    )
    for array in (
        molecule.atomic_numbers,
        molecule.positions,
        molecule.masses,
        molecule.bonds,
        molecule.bond_orders,
    ):
        array.setflags(write=False)
    return MolfileRecord(
        molecule=molecule,
        formal_charges=tuple(charges),
        valences=tuple(valences),
        bonds=bonds,
        chiral_flag=bool(chiral_code),
        unresolved=tuple(unresolved),
    )
