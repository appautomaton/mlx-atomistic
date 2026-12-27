"""Charges, stereo bonds and refusals of the V2000 record reader."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.prep import (
    MolfileBond,
    MolfileRecord,
    prepare_molecule_from_file,
    read_molfile_record,
)

# A flat drawing of CHFClBr. The narrow end of the C-F wedge is at the carbon.
HALOMETHANE = (
    ("C", 0.0, 0.0),
    ("F", 0.0, 1.4),
    ("Cl", 1.7, -0.5),
    ("Br", -1.9, -0.5),
    ("H", 0.0, -1.1),
)
HALOMETHANE_BONDS = ((1, 2, 1, 1), (1, 3, 1, 0), (1, 4, 1, 0), (1, 5, 1, 0))
# Glycine without hydrogens: N-C-C(=O)-O.
GLYCINE = (("N", 0.0, 0.0), ("C", 1.4, 0.0), ("C", 2.1, 1.2), ("O", 1.5, 2.3), ("O", 3.4, 1.2))
GLYCINE_BONDS = ((1, 2, 1, 0), (2, 3, 1, 0), (3, 4, 2, 0), (3, 5, 1, 0))
ZWITTERION = "M  CHG  2   1   1   5  -1"


def _text(atoms, bonds, *properties, codes=None, chiral=0) -> str:
    """Write one record. ``codes`` maps an atom number to its fields after the symbol."""
    lines = ["title", "", "", f"{len(atoms):3}{len(bonds):3}  0  0{chiral:3}" + " " * 18 + " V2000"]
    for number, (symbol, x, y, *z) in enumerate(atoms, 1):
        tail = (codes or {}).get(number, " 0  0  0  0  0  0")
        lines.append(f"{x:10.4f}{y:10.4f}{z[0] if z else 0.0:10.4f} {symbol:3}{tail}")
    lines += ["".join(f"{value:3}" for value in bond) for bond in bonds]
    return "\n".join([*lines, *properties, "M  END", ""])


def _with_first_bond(*bond):
    return bond, *HALOMETHANE_BONDS[1:]


def _legacy(tmp_path: Path, text: str):
    path = tmp_path / "molecule.sdf"
    path.write_text(text)
    return prepare_molecule_from_file(path)


def _same_geometry(first, second) -> bool:
    return all(
        np.array_equal(getattr(first, field.name), getattr(second, field.name))
        for field in fields(first)
        if field.name != "source_path"
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            _text(HALOMETHANE, HALOMETHANE_BONDS),
            _text(HALOMETHANE, _with_first_bond(1, 2, 1, 6)),
        ),
        (_text(GLYCINE, GLYCINE_BONDS), _text(GLYCINE, GLYCINE_BONDS, ZWITTERION)),
    ],
    ids=["opposite-wedge", "zwitterion"],
)
def test_records_that_share_a_geometry_input_stay_distinct(tmp_path, first, second):
    assert _same_geometry(_legacy(tmp_path, first), _legacy(tmp_path, second))
    records = read_molfile_record(first), read_molfile_record(second)
    assert records[0].comparison_key() != records[1].comparison_key()
    assert records[0].comparison_key() == read_molfile_record(first).comparison_key()


def test_charges_and_bond_directions_belong_to_the_atoms_of_the_file(tmp_path):
    zwitterion = read_molfile_record(_text(GLYCINE, GLYCINE_BONDS, ZWITTERION))
    assert zwitterion.formal_charges == (1, 0, 0, 0, -1)
    assert zwitterion.molecule.total_charge == 0
    assert zwitterion.unresolved == ()

    cation = _text(GLYCINE, GLYCINE_BONDS, "M  CHG  1   1   1")
    assert read_molfile_record(cation).formal_charges == (1, 0, 0, 0, 0)
    assert read_molfile_record(cation).molecule.total_charge == 1
    assert _legacy(tmp_path, cation).total_charge == 1

    # The file may list the narrow end second in the sorted order of the geometry input.
    record = read_molfile_record(
        _text(HALOMETHANE[::-1], ((5, 4, 1, 6), (3, 5, 1, 0), (2, 5, 1, 0), (1, 5, 1, 0)), chiral=1)
    )
    assert record.bonds[0] == MolfileBond(begin=4, end=3, bond_type=1, stereo="down")
    assert record.molecule.bonds[0].tolist() == [3, 4]
    assert record.molecule.symbols[record.bonds[0].begin] == "C"
    assert record.chiral_flag


def test_atom_block_codes_are_read_and_charge_lines_replace_them():
    codes = {number: f" 0{number:3}  0" for number in (1, 2, 3, 5)}
    assert read_molfile_record(_text(GLYCINE, (), codes=codes)).formal_charges == (3, 2, 1, 0, -1)
    codes = {1: " 0  6  0", 2: " 0  7  0", 3: " 0  0  0  0  0  4", 4: " 0  0  0  0  0 15"}
    record = read_molfile_record(_text(GLYCINE, (), codes=codes))
    assert record.formal_charges == (-2, -3, 0, 0, 0)
    assert record.valences == (None, None, 4, 0, None)
    lines = "M  CHG  1   3   1", "M  CHG  1   5  -1"
    record = read_molfile_record(_text(GLYCINE, (), *lines, codes=codes))
    assert record.formal_charges == (0, 0, 1, 0, -1)
    assert record.molecule.total_charge == 0


def test_the_key_keeps_wedge_direction_and_ignores_the_bond_list_order():
    key = read_molfile_record(_text(HALOMETHANE, HALOMETHANE_BONDS)).comparison_key()

    def key_of(bonds, **options):
        return read_molfile_record(_text(HALOMETHANE, bonds, **options)).comparison_key()

    assert key_of(HALOMETHANE_BONDS[::-1]) == key
    assert key_of((HALOMETHANE_BONDS[0], (3, 1, 1, 0), *HALOMETHANE_BONDS[2:])) == key
    assert key_of(_with_first_bond(2, 1, 1, 1)) != key
    assert key_of(_with_first_bond(1, 2, 1, 0)) != key
    assert key_of(HALOMETHANE_BONDS, chiral=1) != key
    assert key_of(HALOMETHANE_BONDS, codes={1: " 0  0  0  0  0  4"}) != key
    # The mirror image of a drawing with the same wedge shows the other stereoisomer.
    mirrored = tuple((symbol, -x, y) for symbol, x, y in HALOMETHANE)
    assert read_molfile_record(_text(mirrored, HALOMETHANE_BONDS)).comparison_key() != key


def test_a_known_atom_mapping_connects_files_with_another_atom_order():
    original = read_molfile_record(_text(HALOMETHANE, HALOMETHANE_BONDS, "M  CHG  1   2  -1"))
    # Atom k of the second file is atom listed[k] of the first one.
    listed = [3, 0, 4, 1, 2]
    number = {source: index + 1 for index, source in enumerate(listed)}
    bonds = [(number[i - 1], number[j - 1], *codes) for i, j, *codes in HALOMETHANE_BONDS]
    shuffled = read_molfile_record(
        _text([HALOMETHANE[i] for i in listed], bonds, f"M  CHG  1 {number[1]:3}  -1")
    )
    assert shuffled.comparison_key() != original.comparison_key()
    assert shuffled.comparison_key() == original.comparison_key(listed)
    assert shuffled.comparison_key(np.argsort(listed)) == original.comparison_key()
    assert shuffled.comparison_key(listed) != original.comparison_key()
    for order in ([0, 1, 2, 3], [0, 1, 2, 3, 3], [1, 2, 3, 4, 5], [0, 1, 2, 3, -1]):
        with pytest.raises(ValueError, match="each of the 5 atoms exactly once"):
            original.comparison_key(order)


@pytest.mark.parametrize(
    "order",
    [
        [0.8, 1.2, 2, 3, 4],
        [0.0, 1, 2, 3, 4],
        np.arange(5.0),
        [False, True, 2, 3, 4],
        [np.False_, np.True_, 2, 3, 4],
        "01234",
        ["0", "1", "2", "3", "4"],
        [None, 1, 2, 3, 4],
    ],
    ids=repr,
)
def test_an_atom_mapping_is_never_converted_to_integers(order):
    record = read_molfile_record(_text(HALOMETHANE, HALOMETHANE_BONDS))
    for integers in (range(5), np.arange(5), [np.int32(0), 1, np.uint8(2), 3, 4]):
        assert record.comparison_key(integers) == record.comparison_key()
    with pytest.raises(ValueError, match="integer atom indices"):
        record.comparison_key(order)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (_text(HALOMETHANE, _with_first_bond(1, 2, 1, 4)), "atoms 1 and 2 has unknown stereo"),
        (_text(GLYCINE, ((1, 2, 2, 3),)), "atoms 1 and 2 has unknown stereo"),
        (_text(GLYCINE, ((1, 2, 4, 0),)), "bond 1 has type 4"),
        (_text(GLYCINE, ((1, 2, 1, 0, 0, 1),)), "ring topology"),
        (_text(GLYCINE, (), "M  ISO  1   2  13"), "'M  ISO  1   2  13' is not interpreted"),
        (_text(GLYCINE, (), "M  RAD  1   2   2"), "'M  RAD  1   2   2' is not interpreted"),
        (_text(GLYCINE, (), "A    2", "label"), "'label' is not interpreted"),
        (_text((("D", 0.0, 0.0), ("H", 0.7, 0.0)), ()), "atom 1 is deuterium"),
        (_text(GLYCINE, (), codes={2: " 1  0  0"}), "atom 2 has a mass difference"),
        (_text(GLYCINE, (), codes={2: " 0  4  0"}), "atom 2 is a radical"),
        (_text(GLYCINE, (), codes={2: " 0  0  0  1"}), "atom 2 has a query hydrogen count"),
        (_text(HALOMETHANE, (), codes={1: " 0  0  1"}), "atom 1 has stereo parity 1"),
        (_text(((*HALOMETHANE[0], 1.0),), (), codes={1: " 0  0  3"}), "atom 1 has stereo parity 3"),
    ],
)
def test_an_ambiguous_record_is_readable_and_refuses_comparison(tmp_path, text, reason):
    record = read_molfile_record(text)
    assert any(reason in entry for entry in record.unresolved)
    assert _same_geometry(record.molecule, _legacy(tmp_path, text))
    with pytest.raises(ValueError, match="cannot compare an ambiguous record"):
        record.comparison_key()


def test_a_parity_adds_nothing_to_a_wedge_or_to_3d_coordinates():
    codes = {1: " 0  0  1"}
    assert read_molfile_record(_text(HALOMETHANE, HALOMETHANE_BONDS, codes=codes)).unresolved == ()
    raised = (*HALOMETHANE[:4], ("H", 0.0, -0.4, 1.0))
    unmarked = _with_first_bond(1, 2, 1, 0)
    assert read_molfile_record(_text(raised, unmarked, codes=codes)).unresolved == ()


GOOD = _text(GLYCINE, GLYCINE_BONDS, ZWITTERION)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (_text(GLYCINE, ((1, 6, 1, 0),)), "joins atoms 1 and 6"),
        (_text(GLYCINE, ((0, 1, 1, 0),)), "joins atoms 0 and 1"),
        (_text(GLYCINE, ((2, 2, 1, 0),)), "joins atoms 2 and 2"),
        (_text(GLYCINE, ((1, 2, 1, 1), (2, 1, 1, 6))), "repeats the bond"),
        (_text(GLYCINE, ((1, 2, 1, 2),)), "stereo code 2"),
        (_text(GLYCINE, ((1, 2, 2, 1),)), "stereo code 1, undefined for bond type 2"),
        (_text(GLYCINE, (), "M  CHG  1   6   1"), "names atom 6"),
        (_text(GLYCINE, (), "M  CHG  1   0   1"), "names atom 0"),
        (_text(GLYCINE, (), "M  CHG  2   1   1"), "does not hold 2 pairs"),
        (_text(GLYCINE, (), "M  CHG"), "malformed charge line"),
        (_text(GLYCINE, (), "M  CHG  1   1  +x"), "malformed charge line"),
        (_text(GLYCINE, (), "M  CHG  2   1   1   1  -1"), "two different charges"),
        (_text(GLYCINE, (), "M  RAD  1   2   2", codes={1: " 0  3  0"}), "radical line cancels"),
        (_text(GLYCINE, (), codes={1: " 0  8  0"}), "undefined charge"),
        (_text(GLYCINE, (), codes={1: " 0  x  0"}), "atom 1: expected an integer"),
        (_text((("Xx", 0.0, 0.0),), ()), "element"),
        (_text((("C", float("nan"), 0.0),), ()), "not finite"),
        (GOOD.replace("M  END\n", ""), "no 'M  END' line"),
        (GOOD.replace("M  END\n", "$$$$\n"), "no 'M  END' line"),
        (GOOD + "$$$$\n" + GOOD, "text of one record"),
        (GOOD + GOOD, "text of one record"),
        (GOOD.replace("V2000", "V3000"), "expected a V2000 counts line"),
        (GOOD.replace(" V2000", ""), "expected a V2000 counts line"),
        (GOOD.removeprefix("title\n"), "expected a V2000 counts line"),
        ("", "expected a V2000 counts line"),
    ],
)
def test_an_invalid_record_is_refused_and_the_next_one_is_read(text, reason):
    before = read_molfile_record(GOOD).comparison_key()
    with pytest.raises(ValueError, match=reason):
        read_molfile_record(text)
    after = read_molfile_record(GOOD + "> <ID>\n42\n\n$$$$\n")
    assert after.comparison_key() == before


def test_the_molecule_of_a_record_serves_the_existing_consumers(tmp_path):
    text = _text((("O", 0.0, 0.0), ("H", 0.96, 0.0)), ((2, 1, 1, 0),), "M  CHG  1   1  -1")
    record = read_molfile_record(text)
    legacy = _legacy(tmp_path, text)
    assert isinstance(record, MolfileRecord)
    assert _same_geometry(record.molecule, legacy)
    assert record.molecule.source_path is None

    # The stated net charge is the default, and an explicit charge still replaces it.
    for molecule in (record.molecule, legacy):
        assert molecule.to_molecular_system().charge == -1
        assert molecule.to_molecular_system(charge=1).charge == 1
        assert molecule.to_mlip_inputs()["total_charge"] == -1
        assert molecule.to_atoms().count == 2
    np.testing.assert_array_equal(
        record.molecule.to_molecular_system().positions_bohr,
        legacy.to_molecular_system().positions_bohr,
    )
    with pytest.raises(ValueError, match="read-only"):
        record.molecule.positions[0, 0] = 1.0


@pytest.mark.parametrize(
    "smiles",
    [
        "C[C@H]([NH3+])C(=O)[O-]",
        "CC(=O)O[C@H](CC(=O)[O-])C[N+](C)(C)C",
        "CC1(C)S[C@@H]2[C@H](NC(=O)[C@H](N)c3ccc(O)cc3)C(=O)N2[C@H]1C(=O)O",
    ],
    ids=["alanine", "acetylcarnitine", "amoxicillin"],
)
def test_records_written_by_rdkit_keep_their_charges_and_stereocenters(smiles):
    chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import rdDepictor

    molecule = chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(molecule)
    record = read_molfile_record(chem.MolToMolBlock(molecule))
    assert record.unresolved == ()
    assert record.formal_charges == tuple(atom.GetFormalCharge() for atom in molecule.GetAtoms())
    wedges = {bond.begin for bond in record.bonds if bond.stereo in ("up", "down")}
    assert wedges == {index for index, _ in chem.FindMolChiralCenters(molecule)}


def test_rdkit_sees_different_molecules_where_the_records_differ():
    chem = pytest.importorskip("rdkit.Chem")

    def smiles(bonds):
        return chem.MolToSmiles(chem.MolFromMolBlock(_text(HALOMETHANE, bonds)))

    up, down, reversed_wedge = (
        smiles(_with_first_bond(*bond)) for bond in ((1, 2, 1, 1), (1, 2, 1, 6), (2, 1, 1, 1))
    )
    assert "@" in up and "@" in down and up != down
    assert "@" not in reversed_wedge
